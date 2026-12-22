"""src/util/session_lock.py — the wrapper's cross-mode lock, from python.

The lock has to be interchangeable with scripts/run_if_et_window.sh, so the
wrapper itself is run against a lock python holds, and its own owner file is
the reference for the format.
"""
import os
import re
import subprocess
from pathlib import Path

import pytest

from src.util.session_lock import SessionLock, SessionLockHeld, lock_dir, session_done_today

WRAPPER = Path(__file__).resolve().parents[1] / "scripts" / "run_if_et_window.sh"


def _run_wrapper(tmp_path, cache, python_body):
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    (project / ".env").write_text("")
    fake = tmp_path / "fake-python"
    fake.write_text("#!/bin/bash\n" + python_body)
    fake.chmod(0o755)
    timeout = tmp_path / "timeout"
    timeout.write_text('#!/bin/bash\nshift 2\nexec "$@"\n')
    timeout.chmod(0o755)
    env = os.environ | {
        "PROJECT_ROOT_OVERRIDE": str(project), "PYTHON_OVERRIDE": str(fake),
        "TIMEOUT_OVERRIDE": str(timeout), "LAST_RUN_DIR_OVERRIDE": str(cache),
        "ET_DOW_OVERRIDE": "2", "ET_HOUR_OVERRIDE": "17", "ET_MIN_OVERRIDE": "00",
        "HEALTHCHECKS_URL": "", "TELEGRAM_DISABLED": "1",
    }
    return subprocess.run(["bash", str(WRAPPER), "earnings_catchup"], env=env,
                          capture_output=True, text=True, check=False)


def test_owner_file_has_the_wrappers_own_format(tmp_path):
    cache = tmp_path / "cache"
    seen = tmp_path / "seen"
    out = _run_wrapper(tmp_path, cache, f'cp "{lock_dir(cache)}/owner" "{seen}"\nexit 0\n')
    assert out.returncode == 0 and not lock_dir(cache).exists()
    lock = SessionLock("reanalyze_unread_filings", cache)
    with lock:
        ours = (lock_dir(cache) / "owner").read_text()
    pattern = r"\S+ \d{4}-\d\d-\d\d \d+ \d+ [0-9a-f-]*\n"
    assert re.fullmatch(pattern, seen.read_text()) and re.fullmatch(pattern, ours)
    assert ours.split()[3] == str(os.getpid())
    assert ours.split()[4:] == seen.read_text().split()[4:]      # same boot id


def test_wrapper_skips_while_python_holds_the_lock_and_runs_after(tmp_path):
    cache = tmp_path / "cache"
    ran = tmp_path / "ran"
    with SessionLock("reanalyze_unread_filings", cache):
        out = _run_wrapper(tmp_path, cache, f'touch "{ran}"\nexit 0\n')
        assert out.returncode == 0 and not ran.exists()
        assert "another quant-agent session is active (reanalyze_unread_filings" in out.stderr
        assert lock_dir(cache).exists()              # not stolen as stale
    assert not lock_dir(cache).exists()
    _run_wrapper(tmp_path, cache, f'touch "{ran}"\nexit 0\n')
    assert ran.exists()


def test_refuses_an_existing_lock_and_leaves_it_alone(tmp_path):
    lock_dir(tmp_path).mkdir(parents=True)
    owner = lock_dir(tmp_path) / "owner"
    owner.write_text("morning 2026-12-22 1 2 x\n")
    with pytest.raises(SessionLockHeld, match="morning 2026-12-22"):
        SessionLock("x", tmp_path).acquire()
    assert owner.read_text() == "morning 2026-12-22 1 2 x\n"


def test_release_on_exception_but_never_someone_elses_lock(tmp_path):
    with pytest.raises(SystemExit):
        with SessionLock("x", tmp_path):
            raise SystemExit(1)
    assert not lock_dir(tmp_path).exists()

    lock = SessionLock("x", tmp_path)
    lock.acquire()
    # The wrapper reclaimed it as >1800s old and a session now owns it.
    (lock_dir(tmp_path) / "owner").write_text("evening 2026-12-22 1 2 x\n")
    assert not lock.still_owned()
    lock.release()
    assert (lock_dir(tmp_path) / "owner").exists()


def test_session_done_today_reads_the_wrappers_marker(tmp_path):
    (tmp_path / "last-close").write_text("2026-12-22 1766437200\n")
    assert session_done_today("close", "2026-12-22", tmp_path)
    assert not session_done_today("close", "2026-12-23", tmp_path)
    assert not session_done_today("evening", "2026-12-22", tmp_path)
