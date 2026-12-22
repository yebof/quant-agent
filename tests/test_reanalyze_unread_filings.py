"""scripts/reanalyze_unread_filings.py — one-off re-read of UNREAD filings.

The LLM call is stubbed at BaseAgent._execute, so prompts, prior-analysis
context, validation, the markdown writer and the manifest are the real ones.
"""
import importlib.util
import json
import os
import signal
import sqlite3
import sys
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest

from src.agents.base import AgentResult
from src.agents.earnings_analyst import EarningsAnalystAgent
from src.data.earnings import EarningsDataProvider, EarningsReport, FilingInfo
from src.pipeline import TradingPipeline
from src.storage.db import Database

_spec = importlib.util.spec_from_file_location(
    "reanalyze_unread_filings",
    Path(__file__).resolve().parents[1] / "scripts" / "reanalyze_unread_filings.py")
script = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = script
_spec.loader.exec_module(script)

ET = ZoneInfo("America/New_York")
SATURDAY = datetime(2026, 12, 19, 12, 0, tzinfo=ET)
DATE = "2026-10-29"
UNSOURCED = "[UNSOURCED:truncated]"

GOOD_HTML = (
    "<html><body><p>Consolidated Statements of Operations</p><p>(Unaudited)</p>"
    "<p>(in millions, except per share amounts)</p><p>Three Months Ended September 30,</p>"
    + "".join(f"<table><tr><td>{name}</td><td>$</td><td>{n:,}</td><td>{n - 7:,}</td></tr></table>"
              for name, n in [("Net revenue", 9807), ("Operating expenses", 4100),
                              ("Income taxes", 1200), ("Total costs", 5300),
                              ("Interest", 1100), ("Other", 1050), ("Net income", 4507)])
    + "<p>Item 2. Management's Discussion and Analysis of Financial Condition</p><p>"
    + "Revenue grew because volumes and pricing improved in every region. " * 90
    + "</p></body></html>")
# A lease note: dense in numbers, but no income statement (WMB's old read).
NOTE_HTML = ("<html><body><p>Leases</p>" + "".join(
    f"<p>Lease payments due in year {i} of the arrangement</p><p>$</p><p>{1000 + i:,}</p>"
    for i in range(400)) + "</body></html>")


def _analysis(symbol, form="10-Q", date=DATE, revenue="$9,807M", eps="$4.96"):
    return {
        "symbol": symbol, "form_type": form, "filing_date": date,
        "revenue": {"total": revenue, "yoy_growth": "14%", "segments": []},
        "profitability": {"gross_margin": "n/a", "operating_margin": "58%", "net_margin": "46%",
                          "eps": eps},
        "cash_flow": {"operating_cash_flow": "$5,000M", "capex": "$100M",
                      "free_cash_flow": "$4,900M"},
        "balance_sheet": {"cash": "$9,000M", "total_debt": "$18,000M", "debt_to_equity": "2.3"},
        "guidance": "none given", "data_quality": "sections truncated by the extractor",
        "investment_implications": {
            "sentiment": "bullish", "conviction": "medium", "key_thesis": "volumes",
            "reasoning_chain": {k: "text" for k in (
                "fundamental_quality", "growth_trajectory", "valuation_context",
                "strategic_risks", "management_execution")}},
    }


class StubAgent(EarningsAnalystAgent):
    """Real agent, canned completion. `calls` holds the user messages."""

    def __init__(self, cost=0.25, broken=(), raises=(), on_call=None, unread=()):
        super().__init__(api_key="k", model="claude-opus-5-5")
        self.cost, self.broken, self.raises = cost, set(broken), set(raises)
        self.unread, self.on_call = set(unread), on_call
        self.calls, self._mutex = [], threading.Lock()

    def _execute(self, user_message):
        head = next(ln for ln in user_message.splitlines() if ln.startswith("## Filing: "))
        _, _, symbol, form, _, date = head.split()
        with self._mutex:
            self.calls.append(user_message)
        if self.on_call:
            self.on_call(symbol)
        if symbol in self.raises:
            raise RuntimeError("provider down")
        a = _analysis(symbol, form, date.rstrip(")"))
        if symbol in self.unread:
            a["revenue"]["total"] = a["profitability"]["eps"] = UNSOURCED
        raw = "sorry" if symbol in self.broken else json.dumps(a)
        return AgentResult(raw_text=raw, tokens_used=30, model=self.model,
                           user_message=user_message, input_tokens=20, output_tokens=10,
                           cost_usd=self.cost, cache_write_tokens=3, cache_read_tokens=4)


def _add_filing(symbol, html=GOOD_HTML, date=DATE, form="10-Q", unread=True, prior=True):
    """What production holds: html + analysis on disk, confirmed in the manifest."""
    provider = EarningsDataProvider()
    writer = StubAgent()
    folder = Path("data/earnings") / symbol
    folder.mkdir(parents=True, exist_ok=True)
    html_path = f"data/earnings/{symbol}/{form}_{date}.html"
    Path(html_path).write_text(html)
    value = UNSOURCED if unread else "$1"
    report = EarningsReport(symbol, form, date, html_path,
                            f"data/earnings/{symbol}/analysis_{form}_{date}.md", "", True)
    writer._save_analysis(report.analysis_path, report,
                          _analysis(symbol, form, date, revenue=value, eps=value))
    if prior:
        old = EarningsReport(symbol, form, "2026-07-30", "x.html",
                             f"data/earnings/{symbol}/analysis_{form}_2026-07-30.md", "", True)
        a = _analysis(symbol, form, "2026-07-30")
        a["guidance"] = f"PRIOR-QUARTER-{symbol}"
        writer._save_analysis(old.analysis_path, old, a)
    provider.confirm_filing(report)
    return report


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "t")
    monkeypatch.chdir(tmp_path)
    Path("data").mkdir()
    db = Database("data/quant_agent.db")
    db.initialize()
    db.close()
    _add_filing("MA")
    _add_filing("OKAY", unread=False)
    return tmp_path


def _config(*symbols):
    return SimpleNamespace(
        trading=SimpleNamespace(universe=list(symbols) or ["MA", "OKAY", "SPY"]),
        storage=SimpleNamespace(db_path="data/quant_agent.db"),
        llm=SimpleNamespace(earnings_analyst_model="claude-opus-5-5"))


def _run(root, *flags, agent=None, now=SATURDAY, config=None):
    return script.run(["--project-root", str(root), *flags], agent=agent,
                      config=config or _config(), now=lambda: now, cache_dir=root / "cache")


def _tree(root):
    return {str(p.relative_to(root)): p.read_bytes()
            for p in root.rglob("*") if p.is_file() and not p.name.endswith(("-wal", "-shm"))}


def _logs():
    conn = sqlite3.connect("data/quant_agent.db")
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM agent_logs ORDER BY id")]
    conn.close()
    return rows


def _manifest():
    return json.loads(Path("data/earnings/manifest.json").read_text())


BACKUP = "data/earnings/MA/unread_backup_analysis_10-Q_2026-10-29.md"


def test_dry_run_is_the_default_and_touches_nothing(root, capsys):
    before = _tree(root)
    agent = StubAgent()
    assert _run(root, agent=agent) == 0
    assert _tree(root) == before and agent.calls == []
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "MA" in out and "OKAY" not in out


def test_apply_writes_exactly_what_run_earnings_preprocess_writes(root, tmp_path, monkeypatch):
    before = _manifest()
    assert _run(root, "--apply", agent=StubAgent()) == 0
    ours = (_logs()[0], _manifest(), Path("data/earnings/MA").joinpath(
        f"analysis_10-Q_{DATE}.md").read_text())

    # Same filing through the production session, in a second data dir.
    other = tmp_path / "other"
    (other / "data").mkdir(parents=True)
    monkeypatch.chdir(other)
    Database("data/quant_agent.db").initialize()
    ref = _add_filing("MA")
    provider = EarningsDataProvider()
    ref.text_excerpt = provider._extract_text(ref.filing_path)
    provider.check_and_fetch = lambda universe: [ref]
    pipeline = TradingPipeline.__new__(TradingPipeline)
    pipeline.db = Database("data/quant_agent.db")
    pipeline.db.initialize()
    pipeline.broker = MagicMock()
    pipeline.broker.is_trading_day.return_value = True
    pipeline.earnings_provider, pipeline.earnings_analyst = provider, StubAgent()
    pipeline.config = MagicMock()
    pipeline.config.trading.universe = ["MA"]
    assert pipeline.run_earnings_preprocess()["confirmed"] == 1
    theirs = (_logs()[0], _manifest(), Path(ref.analysis_path).read_text())

    volatile = {"id", "timestamp", "run_id"}
    assert ({k: v for k, v in ours[0].items() if k not in volatile}
            == {k: v for k, v in theirs[0].items() if k not in volatile})
    assert ours[0]["run_id"].startswith("earnings_preprocess-")
    assert ours[1]["MA_10-Q"] == theirs[1]["MA_10-Q"] and ours[2] == theirs[2]
    assert ours[1] == before                       # original date, form, shape, no strikes


def test_prior_quarter_is_the_context_never_the_backup(root):
    agent = StubAgent()
    _run(root, "--apply", agent=agent)
    assert "PRIOR-QUARTER-MA" in agent.calls[0]
    assert "(analysis_10-Q_2026-07-30.md" in agent.calls[0]
    assert "=== FINANCIAL STATEMENTS ===" in agent.calls[0]


def test_next_session_sees_a_cached_filing_not_a_new_one(root):
    _run(root, "--apply", agent=StubAgent())
    provider = EarningsDataProvider()
    provider._get_cik = lambda s: "1"
    provider._download_filing = MagicMock(side_effect=AssertionError("re-download"))
    for recent in ([FilingInfo("MA", "10-Q", DATE, "acc", "doc.htm")], []):
        provider._get_recent_filings = lambda cik, s, r=recent: r
        report = provider._check_symbol("MA")
        assert report.is_new is False and report.analysis_path.endswith(f"analysis_10-Q_{DATE}.md")
        assert StubAgent().analyze_reports([report])[0]["analysis"]["revenue"]["total"] == "$9,807M"


def test_old_analysis_is_kept_and_a_rerun_does_nothing(root, capsys):
    old = Path(f"data/earnings/MA/analysis_10-Q_{DATE}.md").read_bytes()
    _run(root, "--apply", agent=StubAgent())
    assert Path(BACKUP).read_bytes() == old
    after, again = _tree(root), StubAgent()
    assert _run(root, "--apply", agent=again) == 0
    assert again.calls == [] and _tree(root) == after


def test_still_unread_after_a_good_run_is_not_paid_for_twice(root, capsys):
    _run(root, "--apply", agent=StubAgent(unread={"MA"}))
    old_backup, again = Path(BACKUP).read_bytes(), StubAgent()
    assert _run(root, "--apply", agent=again) == 0
    assert again.calls == [] and Path(BACKUP).read_bytes() == old_backup
    assert "already re-analysed" in capsys.readouterr().out


@pytest.mark.parametrize("kw", [{"broken": {"MA"}}, {"raises": {"MA"}}])
def test_a_failure_costs_no_strike_and_leaves_the_old_analysis(root, kw):
    before = _tree(root)
    assert _run(root, "--apply", agent=StubAgent(**kw)) == 1
    after = _tree(root)
    assert {k: v for k, v in after.items() if k.startswith("data/earnings")} == {
        k: v for k, v in before.items() if k.startswith("data/earnings")}
    assert _run(root, "--apply", agent=StubAgent()) == 0          # retried by a rerun
    assert Path(BACKUP).exists()


def test_filing_without_a_statement_is_skipped_and_reported(root, capsys):
    _add_filing("WMB", html=NOTE_HTML)
    agent = StubAgent()
    assert _run(root, "--apply", agent=agent, config=_config("MA", "WMB")) == 0
    assert len(agent.calls) == 1
    assert "WMB" in capsys.readouterr().out.split("skipped")[1]


def test_manifest_on_another_filing_or_with_strikes_is_left_alone(root, capsys):
    _add_filing("BUSY")
    _add_filing("NEWER")
    m = _manifest()
    m["BUSY_10-Q"]["failed_attempts"] = 1
    m["NEWER_10-Q"]["filing_date"] = "2026-12-01"
    Path("data/earnings/manifest.json").write_text(json.dumps(m))
    agent = StubAgent()
    _run(root, "--apply", agent=agent, config=_config("BUSY", "NEWER"))
    assert agent.calls == [] and _manifest() == m


def test_a_newer_filing_confirmed_meanwhile_is_not_overwritten(root):
    def _session_confirms(symbol):
        m = _manifest()
        m["MA_10-Q"]["filing_date"] = "2026-12-20"
        Path("data/earnings/manifest.json").write_text(json.dumps(m))
    _run(root, "--apply", agent=StubAgent(on_call=_session_confirms))
    assert _manifest()["MA_10-Q"]["filing_date"] == "2026-12-20"


@pytest.mark.parametrize("cost,limit,expected", [(1.0, "3.5", 3), (0.25, "1.0", 3), (0.25, "8", 6)])
def test_spend_never_passes_max_cost(root, cost, limit, expected, capsys):
    names = [f"S{i}" for i in range(6)]
    for s in names:
        _add_filing(s)
    agent = StubAgent(cost=cost)
    rc = _run(root, "--apply", "--max-cost", limit, agent=agent, config=_config(*names))
    assert len(agent.calls) == expected and expected * cost <= float(limit)
    assert rc == (0 if expected == 6 else 3)
    if expected < 6:
        assert "max-cost" in capsys.readouterr().out
        rest = StubAgent()
        assert _run(root, "--apply", agent=rest, config=_config(*names)) == 0
        assert len(rest.calls) == 6 - expected


def test_unknown_and_failed_calls_are_charged_too(root):
    names = [f"S{i}" for i in range(6)]
    for s in names:
        _add_filing(s)
    agent = StubAgent(cost=None, raises=set(names))
    _run(root, "--apply", "--max-cost", "1.1", agent=agent, config=_config(*names))
    assert len(agent.calls) == 3                 # 3 x the $0.35 reserve


# ---------------------------------------------------------- windows and locking

def _at(hour, minute=0, day=22):
    return datetime(2026, 12, day, hour, minute, tzinfo=ET)


@pytest.mark.parametrize("now", [
    _at(8, 30), _at(10), _at(12, 30), _at(13, 30), _at(15, 45), _at(17), _at(20, 30),
    _at(7, 55),                                   # a window is about to open
])
def test_refuses_inside_every_session_window(root, now, capsys):
    before, agent = _tree(root), StubAgent()
    assert _run(root, "--apply", agent=agent, now=now) == 2
    assert agent.calls == [] and _tree(root) == before
    assert "REFUSED" in capsys.readouterr().err


@pytest.mark.parametrize("now", [_at(23), _at(3), SATURDAY])
def test_runs_outside_the_windows_without_the_lock(root, now):
    assert _run(root, "--apply", agent=StubAgent(), now=now) == 0


def test_hold_session_lock_allows_a_window_and_holds_the_lock(root):
    lock = root / "cache" / "active-session.lock"
    owner = []
    agent = StubAgent(on_call=lambda s: owner.append((lock / "owner").read_text()))
    assert _run(root, "--apply", "--hold-session-lock", agent=agent, now=_at(17)) == 0
    assert owner[0].split()[0] == "reanalyze_unread_filings"
    assert owner[0].split()[3] == str(os.getpid())
    assert not lock.exists()


def test_hold_session_lock_never_starves_a_session_that_has_not_run(root):
    """close has one or two ticks a day: holding the lock at 15:35 loses it."""
    assert _run(root, "--apply", "--hold-session-lock", agent=StubAgent(), now=_at(15, 35)) == 2
    assert not (root / "cache" / "active-session.lock").exists()
    (root / "cache").mkdir(exist_ok=True)
    (root / "cache" / "last-close").write_text("2026-12-22 1766435700\n")
    assert _run(root, "--apply", "--hold-session-lock", agent=StubAgent(), now=_at(15, 35)) == 0


@pytest.mark.parametrize("flags", [[], ["--hold-session-lock"]])
def test_refuses_while_a_session_holds_the_lock(root, flags):
    lock = root / "cache" / "active-session.lock"
    lock.mkdir(parents=True)
    (lock / "owner").write_text("evening 2026-12-22 1 2 x\n")
    agent = StubAgent()
    assert _run(root, "--apply", *flags, agent=agent) == 2
    assert agent.calls == [] and (lock / "owner").read_text() == "evening 2026-12-22 1 2 x\n"


def test_lock_released_when_the_run_blows_up(root, monkeypatch):
    monkeypatch.setattr(script, "find_targets", MagicMock(side_effect=RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        _run(root, "--apply", "--hold-session-lock", agent=StubAgent(), now=_at(17))
    assert not (root / "cache" / "active-session.lock").exists()


def test_sigterm_commits_the_batch_in_flight_then_stops(root):
    names = [f"S{i}" for i in range(5)]
    for s in names:
        _add_filing(s)
    agent = StubAgent(on_call=lambda s: s == "S0" and os.kill(os.getpid(), signal.SIGTERM))
    previous = signal.getsignal(signal.SIGTERM)
    rc = _run(root, "--apply", "--hold-session-lock", agent=agent, now=_at(17),
              config=_config(*names))
    assert rc == 3 and len(agent.calls) == 3 and len(_logs()) == 3
    assert not (root / "cache" / "active-session.lock").exists()
    assert signal.getsignal(signal.SIGTERM) is previous


def test_stops_before_a_window_that_opens_mid_run(root):
    names = [f"S{i}" for i in range(5)]
    for s in names:
        _add_filing(s)
    clock = iter([_at(7, 40), _at(7, 40), _at(7, 51)])
    agent = StubAgent()
    rc = script.run(["--project-root", str(root), "--apply"], agent=agent, config=_config(*names),
                    now=lambda: next(clock), cache_dir=root / "cache")
    assert rc == 3 and len(agent.calls) == 3
