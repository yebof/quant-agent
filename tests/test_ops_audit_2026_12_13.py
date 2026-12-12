"""Regression tests for the 2026-12-13 ops audit group.

#12  wrapper pre-flight + notifier sentinel (pre-python failures alert)
#28b session lock: dead owner PID / pre-boot lock are stale
#29  notifier timeout tuple, narrow retry, token redaction
#30  pricing cache: unique tmp per writer; no refresh for no-LLM modes
#25  agent prompt dumps demoted to DEBUG; compact Result line
#41  checkpoint prune + evening replay gzip (+ transparent .gz loader)
#3   backup: WAL-safe copy, integrity check, rotation, staleness warning
#42  utcnow replacements stay naive UTC
#37  daily_pnl gap self-heal from portfolio_history closes
"""
from __future__ import annotations

import gzip
import json
import logging
import os
import sqlite3
import subprocess
import threading
import time
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "scripts" / "run_if_et_window.sh"
DAILY_RUNNER = REPO / "scripts" / "run_daily_export.sh"


# ===========================================================================
# #12 / #28b — wrapper
# ===========================================================================

def _write_executable(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(0o755)


def _wrapper_env(tmp_path: Path, python_body: str | None, *, hour="10", minute="00",
                 date_="2026-12-14") -> dict:
    project_root = tmp_path / "project"
    project_root.mkdir(exist_ok=True)
    (project_root / ".env").write_text("")
    timeout_bin = tmp_path / "timeout"
    python_bin = tmp_path / "fake-python"
    curl_log = tmp_path / "curl.log"
    _write_executable(timeout_bin, "#!/bin/bash\nshift 2\nexec \"$@\"\n")
    if python_body is not None:
        _write_executable(python_bin, f"#!/bin/bash\n{python_body}\n")
    _write_executable(tmp_path / "curl", f"#!/bin/bash\necho \"$@\" >> {curl_log}\nexit 0\n")
    return os.environ | {
        "PROJECT_ROOT_OVERRIDE": str(project_root),
        "PYTHON_OVERRIDE": str(python_bin),
        "TIMEOUT_OVERRIDE": str(timeout_bin),
        "LAST_RUN_DIR_OVERRIDE": str(tmp_path / "cache"),
        "ET_DOW_OVERRIDE": "1",
        "ET_HOUR_OVERRIDE": hour,
        "ET_MIN_OVERRIDE": minute,
        "ET_DATE_OVERRIDE": date_,
        "NOW_UNIX_OVERRIDE": str(int(time.time())),
        "TELEGRAM_BOT_TOKEN": "123:tok",
        "TELEGRAM_CHAT_ID": "42",
        "HEALTHCHECKS_URL": "https://hc-ping.example/uuid-1",
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
    }


def _run(env, mode, script=WRAPPER):
    return subprocess.run(["bash", str(script), mode], env=env,
                          capture_output=True, text=True, check=False)


def _pushes(tmp_path: Path) -> list[str]:
    log = tmp_path / "curl.log"
    if not log.exists():
        return []
    return [line for line in log.read_text().splitlines() if "sendMessage" in line]


def test_wrapper_preflight_missing_interpreter_alerts_once_per_day(tmp_path):
    env = _wrapper_env(tmp_path, None)  # no fake-python written → missing
    r1 = _run(env, "intra_check")
    assert r1.returncode == 127
    pushes = _pushes(tmp_path)
    assert len(pushes) == 1 and "interpreter missing" in pushes[0]
    assert "https://hc-ping.example/uuid-1/fail" in (tmp_path / "curl.log").read_text()
    # Second tick the same ET day: still exits 127, but no second push.
    r2 = _run(env, "intra_check")
    assert r2.returncode == 127
    assert len(_pushes(tmp_path)) == 1
    # Next ET day: pushes again.
    env["ET_DATE_OVERRIDE"] = "2026-12-15"
    _run(env, "intra_check")
    assert len(_pushes(tmp_path)) == 2


def test_wrapper_preflight_dangling_symlink_is_missing(tmp_path):
    env = _wrapper_env(tmp_path, None)
    link = tmp_path / "dangling-python"
    link.symlink_to(tmp_path / "does-not-exist")
    env["PYTHON_OVERRIDE"] = str(link)
    assert _run(env, "intra_check").returncode == 127
    assert len(_pushes(tmp_path)) == 1


def test_wrapper_pushes_when_python_dies_before_notifier(tmp_path):
    """exit 1 WITHOUT the sentinel = ImportError/SyntaxError before main.py
    built its notifier: python pushed nothing, so the wrapper must."""
    env = _wrapper_env(tmp_path, "exit 1", hour="13", minute="30")
    r = _run(env, "midday")
    assert r.returncode == 1
    pushes = _pushes(tmp_path)
    assert len(pushes) == 1 and "BEFORE STARTUP" in pushes[0]
    # rate-limited: a retry tick the same day does not push again
    _run(env, "midday")
    assert len(_pushes(tmp_path)) == 1


def test_wrapper_pushes_on_127_from_timeout_without_sentinel(tmp_path):
    env = _wrapper_env(tmp_path, "exit 127")
    r = _run(env, "intra_check")
    assert r.returncode == 127
    assert len(_pushes(tmp_path)) == 1


def test_wrapper_silent_when_sentinel_written(tmp_path):
    env = _wrapper_env(tmp_path, 'touch "$QUANT_AGENT_NOTIFIER_SENTINEL"\nexit 1')
    assert _run(env, "intra_check").returncode == 1
    assert _pushes(tmp_path) == []
    # sentinel is per-run and cleaned up afterwards
    assert not list((tmp_path / "cache").glob("notifier-up.*"))


def test_wrapper_kill_push_unchanged_and_partial_silent(tmp_path):
    env = _wrapper_env(tmp_path, "exit 124")
    assert _run(env, "intra_check").returncode == 124
    assert any("KILLED" in p for p in _pushes(tmp_path))
    sub = tmp_path / "partial"
    sub.mkdir()
    env3 = _wrapper_env(sub, "exit 3", hour="08", minute="30")
    assert _run(env3, "earnings_preprocess").returncode == 0
    assert _pushes(sub) == []


def test_wrapper_exports_sentinel_path_to_python(tmp_path):
    seen = tmp_path / "seen.txt"
    env = _wrapper_env(tmp_path, f'echo "$QUANT_AGENT_NOTIFIER_SENTINEL" > {seen}\nexit 0')
    assert _run(env, "intra_check").returncode == 0
    path = seen.read_text().strip()
    assert path.startswith(str(tmp_path / "cache" / "notifier-up.intra_check."))


def _held_lock(tmp_path: Path, owner: str) -> Path:
    lock_dir = tmp_path / "cache" / "active-session.lock"
    lock_dir.mkdir(parents=True)
    (lock_dir / "owner").write_text(owner)
    return lock_dir


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def test_lock_with_dead_owner_pid_is_stale(tmp_path):
    marker = tmp_path / "ran.txt"
    env = _wrapper_env(tmp_path, f"echo run >> {marker}\nexit 0", hour="13", minute="30")
    now = int(env["NOW_UNIX_OVERRIDE"])
    _held_lock(tmp_path, f"morning 2026-12-14 {now - 60} {_dead_pid()}")
    r = _run(env, "midday")
    assert r.returncode == 0, r.stderr
    assert marker.exists(), r.stderr
    assert "not alive" in r.stderr


def test_lock_written_before_boot_is_stale_even_if_pid_alive(tmp_path):
    marker = tmp_path / "ran.txt"
    env = _wrapper_env(tmp_path, f"echo run >> {marker}\nexit 0", hour="13", minute="30")
    now = int(env["NOW_UNIX_OVERRIDE"])
    _held_lock(tmp_path, f"morning 2026-12-14 {now - 60} {os.getpid()} old-boot-uuid")
    env["BOOT_ID_OVERRIDE"] = "new-boot-uuid"
    r = _run(env, "midday")
    assert marker.exists(), r.stderr
    assert "before current boot" in r.stderr


def test_lock_same_boot_id_live_pid_blocks_despite_clock_step(tmp_path):
    """Same boot_id + live PID = live lock, whatever the clock did: an NTP
    step after boot must not make a held lock look pre-boot (the old
    mtime-vs-btime rule could)."""
    marker = tmp_path / "ran.txt"
    env = _wrapper_env(tmp_path, f"echo run >> {marker}\nexit 0", hour="13", minute="30")
    now = int(env["NOW_UNIX_OVERRIDE"])
    lock_dir = _held_lock(tmp_path, f"morning 2026-12-14 {now - 60} {os.getpid()} boot-a")
    os.utime(lock_dir / "owner", (now - 10 * 86400, now - 10 * 86400))   # mtime "before boot"
    env["BOOT_ID_OVERRIDE"] = "boot-a"
    r = _run(env, "midday")
    assert r.returncode == 0
    assert not marker.exists(), r.stderr
    assert "another quant-agent session is active" in r.stderr


def test_lock_without_boot_id_falls_back_to_pid_and_age(tmp_path):
    """Owner files from the previous wrapper (4 fields) or a host without
    /proc boot_id skip the boot rule entirely."""
    marker = tmp_path / "ran.txt"
    env = _wrapper_env(tmp_path, f"echo run >> {marker}\nexit 0", hour="13", minute="30")
    now = int(env["NOW_UNIX_OVERRIDE"])
    _held_lock(tmp_path, f"morning 2026-12-14 {now - 60} {os.getpid()}")
    env["BOOT_ID_OVERRIDE"] = "boot-b"
    r = _run(env, "midday")
    assert not marker.exists(), r.stderr
    sub = tmp_path / "nob"
    sub.mkdir()
    env2 = _wrapper_env(sub, f"echo run >> {marker}\nexit 0", hour="13", minute="30")
    env2["BOOT_ID_OVERRIDE"] = ""
    _held_lock(sub, f"morning 2026-12-14 {now - 60} {os.getpid()} boot-a")
    r2 = _run(env2, "midday")
    assert not marker.exists(), r2.stderr


def test_acquired_lock_records_current_boot_id(tmp_path):
    seen = tmp_path / "owner.txt"
    lock_owner = tmp_path / "cache" / "active-session.lock" / "owner"
    env = _wrapper_env(tmp_path, f"cat {lock_owner} > {seen}\nexit 0", hour="13", minute="30")
    env["BOOT_ID_OVERRIDE"] = "boot-xyz"
    assert _run(env, "midday").returncode == 0
    fields = seen.read_text().split()
    assert fields[0] == "midday" and fields[-1] == "boot-xyz" and len(fields) == 5


def test_lock_with_live_owner_still_blocks(tmp_path):
    marker = tmp_path / "ran.txt"
    env = _wrapper_env(tmp_path, f"echo run >> {marker}\nexit 0", hour="13", minute="30")
    now = int(env["NOW_UNIX_OVERRIDE"])
    lock_dir = _held_lock(tmp_path, f"morning 2026-12-14 {now - 60} {os.getpid()}")
    r = _run(env, "midday")
    assert r.returncode == 0
    assert not marker.exists()
    assert "another quant-agent session is active" in r.stderr
    assert (lock_dir / "owner").exists()


def test_lock_age_rule_still_applies(tmp_path):
    marker = tmp_path / "ran.txt"
    env = _wrapper_env(tmp_path, f"echo run >> {marker}\nexit 0", hour="13", minute="30")
    now = int(env["NOW_UNIX_OVERRIDE"])
    _held_lock(tmp_path, f"morning 2026-12-14 {now - 4000} {os.getpid()}")
    r = _run(env, "midday")
    assert marker.exists(), r.stderr
    assert "s old" in r.stderr


def test_intra_check_still_bypasses_dead_or_live_lock(tmp_path):
    marker = tmp_path / "ran.txt"
    env = _wrapper_env(tmp_path, f"echo run >> {marker}\nexit 0")
    lock_dir = _held_lock(tmp_path, f"morning 2026-12-14 1 {_dead_pid()}")
    owner = (lock_dir / "owner").read_text()
    assert _run(env, "intra_check").returncode == 0
    assert marker.exists()
    assert (lock_dir / "owner").read_text() == owner   # untouched


def test_daily_runner_preflight_missing_interpreter(tmp_path):
    env = _wrapper_env(tmp_path, None)
    r = subprocess.run(["bash", str(DAILY_RUNNER)], env=env,
                       capture_output=True, text=True, check=False)
    assert r.returncode == 127
    pushes = _pushes(tmp_path)
    assert len(pushes) == 1 and "interpreter missing" in pushes[0]


# ===========================================================================
# main.py — sentinel, pricing skip, compact Result line
# ===========================================================================

def _run_main(monkeypatch, mode, result):
    import main as main_mod
    pipeline = MagicMock()
    for attr in ("run_intra_check", "run_morning", "run_daily", "run_evening"):
        getattr(pipeline, attr).return_value = result
    refresh = MagicMock()
    monkeypatch.setattr(main_mod, "load_config", lambda *a, **k: MagicMock())
    monkeypatch.setattr(main_mod, "refresh_pricing", refresh)
    monkeypatch.setattr(main_mod, "TradingPipeline", lambda *a, **k: pipeline)
    monkeypatch.setattr(main_mod, "TelegramNotifier", lambda: MagicMock())
    monkeypatch.setattr(main_mod, "format_session_result", lambda *a, **k: None)
    monkeypatch.setattr("sys.argv", ["main.py", "--mode", mode])
    try:
        main_mod.main()
    except SystemExit:
        pass
    return refresh


def test_main_writes_notifier_sentinel(tmp_path, monkeypatch):
    sentinel = tmp_path / "notifier-up.x"
    monkeypatch.setenv("QUANT_AGENT_NOTIFIER_SENTINEL", str(sentinel))
    _run_main(monkeypatch, "intra_check", {"status": "ok", "run_id": "r"})
    assert sentinel.exists()


def test_main_sentinel_failure_never_fails_session(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_AGENT_NOTIFIER_SENTINEL", str(tmp_path / "no" / "such" / "dir" / "s"))
    _run_main(monkeypatch, "intra_check", {"status": "ok", "run_id": "r"})


@pytest.mark.parametrize("mode,expected", [
    ("intra_check", False), ("daily", False), ("morning", True), ("evening", True),
])
def test_main_skips_pricing_refresh_for_no_llm_modes(monkeypatch, mode, expected):
    refresh = _run_main(monkeypatch, mode, {"status": "ok", "run_id": "r"})
    assert refresh.called is expected


def test_result_summary_is_compact():
    import main as main_mod
    big = {"status": "analyzed", "run_id": "evening-1", "analysis": {"x": "y" * 50_000},
           "missing_sessions": ["midday"], "total_value": 100.5, "auto_meta": None,
           "flag": True}
    out = main_mod._result_summary(big)
    assert "status='analyzed'" in out and "run_id='evening-1'" in out
    assert "analysis=1" in out and "missing_sessions=1" in out and "total_value=100.5" in out
    assert len(out) < 300
    assert main_mod._result_summary(None) == "None"


def test_result_summary_keeps_short_error_and_reason():
    import main as main_mod
    out = main_mod._result_summary({
        "status": "broker_error", "run_id": None,
        "error": "trading calendar unavailable\n(alpaca 500)",
        "summary_text": "dropped " * 100,
    })
    assert "error='trading calendar unavailable (alpaca 500)'" in out
    assert "dropped" not in out
    long = main_mod._result_summary({"status": "skipped", "reason": "x" * 5000})
    assert "reason='" + "x" * 200 + "…'" in long
    assert len(long) < 300


# ===========================================================================
# #29 notifier
# ===========================================================================

@pytest.fixture
def notifier(monkeypatch):
    from src.notifier import TelegramNotifier
    monkeypatch.delenv("TELEGRAM_DISABLED", raising=False)
    return TelegramNotifier(token="123456:AA-secret_tok", chat_id="42")


def _resp(status=200, body=None, headers=None):
    r = MagicMock()
    r.status_code = status
    r.json.return_value = body or {}
    r.headers = headers or {}
    if status >= 400:
        r.raise_for_status.side_effect = requests.HTTPError(
            f"{status} Error for url: https://api.telegram.org/bot123456:AA-secret_tok/sendMessage"
        )
    else:
        r.raise_for_status.return_value = None
    return r


def test_notifier_retries_once_on_connection_error(notifier):
    with patch("src.notifier.requests.post") as post, patch("src.notifier.time.sleep") as sleep:
        post.side_effect = [requests.ConnectionError("reset"), _resp(200)]
        assert notifier.send("hi") is True
    assert post.call_count == 2
    sleep.assert_called_once()


def test_notifier_does_not_retry_read_timeout(notifier):
    with patch("src.notifier.requests.post") as post, patch("src.notifier.time.sleep"):
        post.side_effect = requests.ReadTimeout("Read timed out. (read timeout=20.0)")
        assert notifier.send("hi") is False
    assert post.call_count == 1


def test_notifier_retries_429_with_retry_after(notifier):
    with patch("src.notifier.requests.post") as post, patch("src.notifier.time.sleep") as sleep:
        post.side_effect = [_resp(429, {"parameters": {"retry_after": 3}}), _resp(200)]
        assert notifier.send("hi") is True
    assert post.call_count == 2
    sleep.assert_called_once_with(3.0)


def test_notifier_no_retry_when_retry_after_exceeds_cap(notifier):
    with patch("src.notifier.requests.post") as post, patch("src.notifier.time.sleep"):
        post.return_value = _resp(429, {"parameters": {"retry_after": 600}})
        assert notifier.send("hi") is False
    assert post.call_count == 1


def test_notifier_retries_5xx_once_then_gives_up(notifier):
    with patch("src.notifier.requests.post") as post, patch("src.notifier.time.sleep"):
        post.return_value = _resp(502)
        assert notifier.send("hi") is False
    assert post.call_count == 2


def test_notifier_no_retry_on_4xx(notifier):
    with patch("src.notifier.requests.post") as post, patch("src.notifier.time.sleep"):
        post.return_value = _resp(401)
        assert notifier.send("hi") is False
    assert post.call_count == 1


def test_notifier_redacts_token_in_send_and_send_document(notifier, caplog):
    caplog.set_level(logging.DEBUG, logger="src.notifier")
    with patch("src.notifier.requests.post") as post, patch("src.notifier.time.sleep"):
        post.return_value = _resp(400)
        assert notifier.send("hi") is False
        assert notifier.send_document(b"a,b\n", "x.csv") is False
    text = caplog.text
    assert "secret_tok" not in text and "123456:" not in text
    assert "bot<redacted>" in text
    assert "Telegram notify failed" in text and "send_document failed" in text


def test_notifier_uses_connect_read_timeout_tuple(notifier):
    with patch("src.notifier.requests.post") as post:
        post.return_value = _resp(200)
        notifier.send("hi")
        notifier.send_document(b"x", "x.csv")
    assert post.call_args_list[0].kwargs["timeout"] == (5.0, 20.0)
    assert post.call_args_list[1].kwargs["timeout"][0] == 5.0


def test_notifier_never_raises_even_if_sleep_explodes(notifier):
    with patch("src.notifier.requests.post") as post, \
            patch("src.notifier.time.sleep", side_effect=RuntimeError("boom")):
        post.side_effect = requests.ConnectionError("x")
        assert notifier.send("hi") is False


# ===========================================================================
# #30 cost_table — concurrent cache writers
# ===========================================================================

def test_pricing_cache_two_concurrent_writers(tmp_path, monkeypatch, caplog):
    from src import cost_table
    cache = tmp_path / "pricing_cache.json"
    monkeypatch.setattr(cost_table, "_CACHE_PATH", cache)
    payload_a = {"model-a": {"input_cost_per_token": 1e-6, "pad": "a" * 20_000}}
    payload_b = {"model-b": {"input_cost_per_token": 2e-6, "pad": "b" * 20_000}}
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def writer(payload):
        try:
            barrier.wait()
            for _ in range(50):
                cost_table._write_cache_atomic(payload)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(p,)) for p in (payload_a, payload_b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert json.loads(cache.read_text()) in (payload_a, payload_b)
    assert [p.name for p in tmp_path.iterdir()] == ["pricing_cache.json"]   # no tmp debris


def test_pricing_cache_tmp_removed_on_failure(tmp_path, monkeypatch):
    from src import cost_table
    cache = tmp_path / "pricing_cache.json"
    monkeypatch.setattr(cost_table, "_CACHE_PATH", cache)
    with patch("src.cost_table.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            cost_table._write_cache_atomic({"x": 1})
    assert list(tmp_path.iterdir()) == []


# ===========================================================================
# #25 base agent log volume
# ===========================================================================

def _make_agent():
    from src.agents.base import BaseAgent

    class Echo(BaseAgent):
        @property
        def name(self):
            return "echo_agent"

        @property
        def system_prompt(self):
            return "sys"

        def build_user_message(self, **kwargs):
            return kwargs["msg"]

    return Echo(model="claude-opus-5-5", api_key="k")


def test_agent_prompt_and_output_dumps_are_debug_only(caplog):
    agent = _make_agent()
    secret_prompt = "PROMPT-BODY-" + "x" * 500
    with patch.object(agent, "_call_anthropic", return_value=("OUTPUT-BODY-xyz", 10, 5, "end_turn")):
        caplog.set_level(logging.INFO, logger="src.agents.base")
        agent.run(msg=secret_prompt)
    info_text = "\n".join(r.getMessage() for r in caplog.records if r.levelno >= logging.INFO)
    assert "PROMPT-BODY-" not in info_text and "OUTPUT-BODY-" not in info_text
    assert f"input: {len(secret_prompt)} chars sha1=" in info_text
    assert "output: 15 chars sha1=" in info_text

    caplog.clear()
    with patch.object(agent, "_call_anthropic", return_value=("OUTPUT-BODY-xyz", 10, 5, "end_turn")):
        caplog.set_level(logging.DEBUG, logger="src.agents.base")
        agent.run(msg=secret_prompt)
    assert "PROMPT-BODY-" in caplog.text and "OUTPUT-BODY-xyz" in caplog.text


def test_agent_final_failure_logs_input_pointer_at_warning(caplog, monkeypatch):
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "1")
    agent = _make_agent()
    agent._fallback_model = None
    caplog.set_level(logging.INFO, logger="src.agents.base")
    with patch.object(agent, "_call_anthropic", side_effect=ValueError("bad request")):
        with pytest.raises(ValueError):
            agent.run(msg="Z" * 1234)
    warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("FAILED after retries + failover" in w and "1234 chars" in w and "sha1=" in w
               for w in warns), warns


# ===========================================================================
# #41 housekeeping
# ===========================================================================

def test_prune_checkpoints_keeps_recent_and_today(tmp_path):
    from src.housekeeping import prune_checkpoints
    today = date(2026, 12, 14)
    names = {
        "2026-11-01-morning.json": False,   # old → deleted
        "2026-11-30-morning.json": True,    # exactly 14 days → kept
        "2026-12-10-morning.json": True,
        "2026-12-14-morning.json": True,    # today
        "notes.json": True,                 # unrecognised
        "2026-11-01-morning.status": False,     # write_status sidecar
        "2026-11-01-morning.json.tmp": False,   # killed mid-write
        "2026-12-14-morning.status": True,      # today
        "2026-11-01-morning.txt": True,         # unrecognised suffix
    }
    for n in names:
        (tmp_path / n).write_text("{}")
    assert prune_checkpoints(tmp_path, today, keep_days=14) == 3
    for n, kept in names.items():
        assert (tmp_path / n).exists() is kept, n
    # today's file survives even with keep_days=0
    assert prune_checkpoints(tmp_path, today, keep_days=0) == 2
    assert (tmp_path / "2026-12-14-morning.json").exists()
    assert (tmp_path / "2026-12-14-morning.status").exists()


def test_gzip_old_evening_replays_and_transparent_load(tmp_path):
    from src.housekeeping import gzip_old_evening_replays, load_evening_replay
    today = date(2026, 12, 14)
    old = {"schema_version": 1, "date": "2026-10-01", "kwargs": {"x": "ü"}}
    new = {"schema_version": 1, "date": "2026-12-10", "kwargs": {}}
    (tmp_path / "2026-10-01.json").write_text(json.dumps(old, ensure_ascii=False))
    (tmp_path / "2026-12-10.json").write_text(json.dumps(new))
    assert gzip_old_evening_replays(tmp_path, today, older_than_days=30) == 1
    assert not (tmp_path / "2026-10-01.json").exists()
    assert (tmp_path / "2026-10-01.json.gz").exists()
    assert (tmp_path / "2026-12-10.json").exists()
    assert load_evening_replay(tmp_path, "2026-10-01") == old
    assert load_evening_replay(tmp_path, "2026-12-10") == new
    assert load_evening_replay(tmp_path, "2020-01-01") is None
    assert not list(tmp_path.glob("*.tmp"))
    # idempotent
    assert gzip_old_evening_replays(tmp_path, today, older_than_days=30) == 0


def test_pipeline_prune_artifact_stores_uses_relative_data_dirs(tmp_path, monkeypatch):
    """tests run with cwd=tmp_path (conftest) — the relative data/ paths the
    pipeline uses must resolve there, and failures must be swallowed."""
    from src.pipeline import TradingPipeline
    from src.trading_calendar import et_today
    monkeypatch.setenv("QUANT_AGENT_GZIP_EVENING_REPLAYS", "1")
    today = et_today()
    ck = tmp_path / "data" / "checkpoints"
    rp = tmp_path / "data" / "evening_replays"
    ck.mkdir(parents=True)
    rp.mkdir(parents=True)
    old_day = (today - timedelta(days=40)).isoformat()
    (ck / f"{old_day}-morning.json").write_text("{}")
    (ck / f"{today.isoformat()}-morning.json").write_text("{}")
    (rp / f"{old_day}.json").write_text("{}")
    TradingPipeline._prune_artifact_stores(MagicMock())
    assert not (ck / f"{old_day}-morning.json").exists()
    assert (ck / f"{today.isoformat()}-morning.json").exists()
    assert (rp / f"{old_day}.json.gz").exists()
    with patch("src.housekeeping.prune_checkpoints", side_effect=RuntimeError("x")):
        TradingPipeline._prune_artifact_stores(MagicMock())   # never raises


def test_pipeline_leaves_plain_replays_alone_unless_gzip_enabled(tmp_path, monkeypatch):
    """Out-of-repo paper scripts read data/evening_replays/<date>.json
    directly — compression must be opt-in, and the default keeps the plain
    file (checkpoint pruning still runs)."""
    from src.pipeline import TradingPipeline
    from src.trading_calendar import et_today
    today = et_today()
    ck = tmp_path / "data" / "checkpoints"
    rp = tmp_path / "data" / "evening_replays"
    ck.mkdir(parents=True)
    rp.mkdir(parents=True)
    old_day = (today - timedelta(days=200)).isoformat()
    (ck / f"{old_day}-morning.json").write_text("{}")
    (rp / f"{old_day}.json").write_text("{}")
    for value in (None, "", "0", "false"):
        if value is None:
            monkeypatch.delenv("QUANT_AGENT_GZIP_EVENING_REPLAYS", raising=False)
        else:
            monkeypatch.setenv("QUANT_AGENT_GZIP_EVENING_REPLAYS", value)
        TradingPipeline._prune_artifact_stores(MagicMock())
        assert (rp / f"{old_day}.json").exists(), value
        assert not (rp / f"{old_day}.json.gz").exists(), value
    assert not (ck / f"{old_day}-morning.json").exists()


# ===========================================================================
# #3 backup
# ===========================================================================

def _make_wal_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, symbol TEXT)")
    conn.executemany("INSERT INTO trades (symbol) VALUES (?)", [("AAPL",), ("MSFT",)])
    conn.commit()
    return conn


def test_backup_database_is_wal_safe_and_checked(tmp_path):
    from src.backup import backup_database
    db = tmp_path / "quant_agent.db"
    live = _make_wal_db(db)   # keep the writer open: data still in the -wal file
    live.execute("INSERT INTO trades (symbol) VALUES ('NVDA')")
    live.commit()
    dest = tmp_path / "out" / "quant_agent-20261214.db"
    backup_database(db, dest)
    copy = sqlite3.connect(str(dest))
    assert [r[0] for r in copy.execute("SELECT symbol FROM trades ORDER BY id")] == [
        "AAPL", "MSFT", "NVDA"]
    assert copy.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    copy.close()
    live.close()
    assert not list((tmp_path / "out").glob("*.tmp"))


def test_backup_database_missing_db_raises(tmp_path):
    from src.backup import BackupError, backup_database
    with pytest.raises(BackupError):
        backup_database(tmp_path / "nope.db", tmp_path / "x.db")


def test_rotate_keeps_newest_and_ignores_foreign_files(tmp_path):
    from src.backup import rotate
    for i in range(20):
        d = date(2026, 11, 1) + timedelta(days=i)
        (tmp_path / f"quant_agent-{d:%Y%m%d}.db").write_text("x")
    (tmp_path / "README").write_text("keep me")
    removed = rotate(tmp_path, keep=14)
    assert len(removed) == 6
    left = sorted(p.name for p in tmp_path.iterdir() if p.name != "README")
    assert left[0] == "quant_agent-20261107.db" and left[-1] == "quant_agent-20261120.db"
    assert (tmp_path / "README").exists()


def test_run_backup_end_to_end_weekly_and_mirror(tmp_path):
    from src.backup import run_backup
    root = tmp_path / "repo"
    data = root / "data"
    (data / "earnings" / "AAPL").mkdir(parents=True)
    (data / "evolution").mkdir(parents=True)
    _make_wal_db(data / "quant_agent.db").close()
    (data / "earnings" / "AAPL" / "10-Q_2026-10-30.html").write_text("<html>" * 100)
    (data / "earnings" / "AAPL" / "analysis_10-Q_2026-10-30.md").write_text("analysis")
    (data / "earnings" / "manifest.json").write_text("{}")
    (data / "evolution" / "proposed.json").write_text("{}")
    (data / "pricing_cache.json").write_text("{}")
    out = tmp_path / "backups"

    s1 = run_backup(root, out, date(2026, 12, 14))      # Monday
    assert (out / "daily" / "quant_agent-20261214.db").exists()
    assert s1["weekly_copy"] and (out / "weekly" / "quant_agent-20261214.db").exists()
    files = out / "files"
    assert (files / "earnings" / "AAPL" / "analysis_10-Q_2026-10-30.md").exists()
    assert (files / "earnings" / "manifest.json").exists()
    assert (files / "evolution" / "proposed.json").exists()
    assert not (files / "earnings" / "AAPL" / "10-Q_2026-10-30.html").exists()
    assert not (files / "pricing_cache.json").exists()

    s2 = run_backup(root, out, date(2026, 12, 15))      # same ISO week
    assert s2["weekly_copy"] is None
    assert s2["files_copied"] == 0                      # unchanged → nothing copied
    # pruned in production → still present in the backup (no --delete)
    (data / "evolution" / "proposed.json").unlink()
    run_backup(root, out, date(2026, 12, 16))
    assert (files / "evolution" / "proposed.json").exists()


def test_backup_staleness_warning(tmp_path):
    from src.backup import backup_staleness_warning
    out = tmp_path / "b"
    assert "no DB backup found" in backup_staleness_warning(out)
    (out / "daily").mkdir(parents=True)
    f = out / "daily" / "quant_agent-20261214.db"
    f.write_text("x")
    now = time.time()
    os.utime(f, (now - 3600, now - 3600))
    assert backup_staleness_warning(out, now=now) is None
    os.utime(f, (now - 72 * 3600, now - 72 * 3600))
    assert "72h old" in backup_staleness_warning(out, now=now)


def test_resolve_backup_dir_env_override(tmp_path):
    from src.backup import resolve_backup_dir
    assert resolve_backup_dir({"QUANT_AGENT_BACKUP_DIR": str(tmp_path)}) == tmp_path


def test_read_dotenv_value_handles_export_quotes_and_absence(tmp_path):
    from src.backup import read_dotenv_value
    env = tmp_path / ".env"
    env.write_text(
        "# comment\n"
        "export OPENAI_API_KEY=sk-secret\n"
        "QUANT_AGENT_BACKUP_DIR=/first\n"
        "export QUANT_AGENT_BACKUP_DIR=\"/srv/backups qa\"\n"
        "QUANT_AGENT_BACKUP_DIRX=/nope\n"
    )
    assert read_dotenv_value(env, "QUANT_AGENT_BACKUP_DIR") == "/srv/backups qa"
    assert read_dotenv_value(env, "MISSING") is None
    assert read_dotenv_value(tmp_path / "absent.env", "QUANT_AGENT_BACKUP_DIR") is None


def test_backup_script_uses_dotenv_backup_dir(tmp_path):
    """The timer has no EnvironmentFile; an override set only in .env (which
    the evening staleness check sees via the wrapper) must still steer the
    copies, or the evening push reports a permanent false STALE."""
    root = tmp_path / "repo"
    (root / "data").mkdir(parents=True)
    _make_wal_db(root / "data" / "quant_agent.db").close()
    target = tmp_path / "from-dotenv"
    (root / ".env").write_text(f"export QUANT_AGENT_BACKUP_DIR='{target}'\n")
    env = {k: v for k, v in os.environ.items() if k != "QUANT_AGENT_BACKUP_DIR"}
    r = subprocess.run(
        ["python3", str(REPO / "scripts" / "backup_db.py"), "--project-root", str(root)],
        capture_output=True, text=True, check=False, env=env,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["backup_dir"] == str(target)
    assert any(target.rglob("*.db"))
    # an explicit environment value still wins over .env
    other = tmp_path / "from-env"
    r2 = subprocess.run(
        ["python3", str(REPO / "scripts" / "backup_db.py"), "--project-root", str(root)],
        capture_output=True, text=True, check=False,
        env=env | {"QUANT_AGENT_BACKUP_DIR": str(other)},
    )
    assert r2.returncode == 0, r2.stderr
    assert json.loads(r2.stdout)["backup_dir"] == str(other)


def test_backup_script_cli_runs(tmp_path):
    root = tmp_path / "repo"
    (root / "data").mkdir(parents=True)
    _make_wal_db(root / "data" / "quant_agent.db").close()
    out = tmp_path / "b"
    r = subprocess.run(
        ["python3", str(REPO / "scripts" / "backup_db.py"),
         "--project-root", str(root), "--backup-dir", str(out)],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["db_bytes"] > 0
    r2 = subprocess.run(
        ["python3", str(REPO / "scripts" / "backup_db.py"),
         "--project-root", str(tmp_path / "missing"), "--backup-dir", str(out)],
        capture_output=True, text=True, check=False,
    )
    assert r2.returncode == 1 and "FAILED" in r2.stderr


def test_backup_timer_outside_every_session_window():
    from src.trading_calendar import SESSION_WINDOWS
    timer = (REPO / "scripts" / "systemd" / "quant-agent-backup.timer").read_text()
    assert "OnCalendar=Mon..Sat 23:30 America/New_York" in timer
    minute = 23 * 60 + 30
    for lo, hi in SESSION_WINDOWS.values():
        assert not (lo <= minute <= hi)


def test_evening_push_renders_backup_warning_only_when_present():
    from src.notifier import format_session_result
    base = {"status": "analyzed", "run_id": "evening-x", "total_value": 100_000.0,
            "daily_pnl": 0.0, "daily_return_pct": 0.0, "analysis": None}
    quiet = format_session_result("evening", dict(base, backup_warning=None), 1.0) or ""
    assert "BACKUP" not in quiet
    loud = format_session_result("evening", dict(base, backup_warning="newest DB backup is 72h old (/b)"), 1.0)
    assert "💾 BACKUP STALE: newest DB backup is 72h old" in loud


# ===========================================================================
# #42 utcnow replacements
# ===========================================================================

def test_run_context_started_at_is_naive_utc_without_deprecation():
    from src.pipeline_context import RunContext
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        ctx = RunContext(run_id="r", session="morning")
    assert ctx.started_at.tzinfo is None
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    assert abs((now_utc - ctx.started_at).total_seconds()) < 5


def test_trade_calibration_no_utcnow_deprecation(tmp_path):
    from src.storage.db import Database
    db = Database(str(tmp_path / "t.db"))
    db.initialize()
    db.insert_trade("AAPL", "BUY", 10, 100.0, "r", "run-1")
    db.insert_trade("AAPL", "SELL", 10, 110.0, "r", "run-2")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out = db.compute_trade_calibration(lookback_days=45)
    assert isinstance(out, dict)


def test_gitignore_covers_operator_leftovers():
    text = (REPO / ".gitignore").read_text()
    for pattern in ("/.venv.broken*/", "/pitch-deck/", ".env.bak*"):
        assert pattern in text


# ===========================================================================
# #37 daily_pnl gap self-heal
# ===========================================================================

@pytest.fixture
def real_db(tmp_path):
    from src.storage.db import Database
    db = Database(str(tmp_path / "pnl.db"))
    db.initialize()
    return db


def test_insert_missing_daily_pnl_fills_gap_only(real_db):
    real_db.insert_daily_pnl("2026-06-05", 100_000.0, 10.0, 0.01, equity_close=100_000.0)
    assert real_db.insert_missing_daily_pnl("2026-06-08", 100_500.0, 500.0, 0.5, 100_500.0) is True
    # existing row never overwritten
    assert real_db.insert_missing_daily_pnl("2026-06-05", 1.0, 1.0, 1.0, 1.0) is False
    rows = {r["date"]: r for r in real_db.get_daily_pnl(limit=10)}
    assert rows["2026-06-05"]["total_value"] == 100_000.0
    assert rows["2026-06-08"]["daily_pnl"] == 500.0
    # no earlier row → nothing prepended (fresh install / pre-deployment history)
    assert real_db.insert_missing_daily_pnl("2026-01-02", 1.0, 1.0, 1.0, 1.0) is False


def test_evening_backfills_missing_trading_day_rows(real_db):
    from tests.test_bugfixes import _evening_pipeline_with_closes
    from src.trading_calendar import session_date_key
    today = session_date_key()
    real_db.insert_daily_pnl("2026-06-05", 100_000.0, 0.0, 0.0, equity_close=100_000.0)
    closes = [
        ("2026-06-05", 100_000.0),
        ("2026-06-08", 101_000.0),          # missing → inserted
        ("2026-06-09", float("nan")),       # invalid → skipped
        ("2026-06-10", 102_000.0),          # prior invalid → skipped (no pnl basis)
        ("2026-06-11", 101_490.0),          # missing → inserted vs 06-10
        (today, 999_999.0),                 # today → never via this path
    ]
    pipeline = _evening_pipeline_with_closes(closes)
    pipeline.db.insert_missing_daily_pnl.side_effect = real_db.insert_missing_daily_pnl
    pipeline.run_evening()
    rows = {r["date"]: r for r in real_db.get_daily_pnl(limit=50)}
    assert rows["2026-06-08"]["daily_pnl"] == pytest.approx(1_000.0)
    assert rows["2026-06-08"]["daily_return_pct"] == pytest.approx(1.0)
    assert rows["2026-06-08"]["equity_close"] == 101_000.0
    assert "2026-06-09" not in rows and "2026-06-10" not in rows
    assert rows["2026-06-11"]["daily_pnl"] == pytest.approx(-510.0)
    inserted_dates = [c.kwargs["date"] for c in pipeline.db.insert_missing_daily_pnl.call_args_list]
    assert today not in inserted_dates
