"""Missed-opportunity feedback loop (audit 2026-12 #20).

Flags the evening review raised since 9/23 did about -6.6pp vs SPY over the
next 20 days, yet the PM was told to "take a fresh look before it runs
further away". The L3d block now (a) uses neutral wording, (b) separates
up-move flags from value_entry_missed dip-buy flags, and (c) attaches the
realized move since the first flag (absolute and vs SPY) from bars the
morning already fetched.
"""
import json
import re
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.agents.portfolio_manager import PortfolioManagerAgent
from src.models import OHLCV
from src.pipeline import TradingPipeline

ROOT = Path(__file__).resolve().parent.parent


def _pipeline(rows):
    p = TradingPipeline.__new__(TradingPipeline)
    p.db = MagicMock()
    p.db.get_recent_insights.return_value = rows
    return p


def _row(d, misses):
    return {"date": d, "missed_opportunities_json": json.dumps(misses)}


def _bars(closes_by_date: dict[str, float]) -> list[OHLCV]:
    return [
        OHLCV(date=date.fromisoformat(d), open=c, high=c, low=c, close=c, volume=1)
        for d, c in sorted(closes_by_date.items())
    ]


ROWS = [
    _row("2026-12-10", [
        {"miss_category": "trend_timing_miss", "symbol": "SNDK",
         "theme_if_any": "", "lesson": "chased"},
        {"miss_category": "value_entry_missed", "symbol": "ORCL",
         "theme_if_any": "", "lesson": "dip"},
    ]),
    _row("2026-12-01", [
        {"miss_category": "theme_blindspot", "symbol": "SNDK",
         "theme_if_any": "", "lesson": "older"},
        {"miss_category": "value_entry_missed", "symbol": "ORCL",
         "theme_if_any": "", "lesson": "older dip"},
    ]),
]


def test_up_and_dip_flags_reported_separately():
    out = _pipeline(ROWS)._build_recent_missed_lessons()
    up, dip = out.split("Dip-buy misses")
    assert up.startswith("Up-move misses")
    assert "SNDK" in up and "ORCL" not in up
    assert "ORCL" in dip and "SNDK" not in dip


def test_realized_move_since_first_flag_vs_spy():
    bars = {
        # First SNDK flag 12/01 close 100 → latest 90: -10.0%.
        "SNDK": _bars({"2026-11-28": 95, "2026-12-01": 100, "2026-12-11": 90}),
        # ORCL 12/01 close 200 → 210: +5.0%.
        "ORCL": _bars({"2026-12-01": 200, "2026-12-11": 210}),
        # SPY 12/01 500 → 510: +2.0%.
        "SPY": _bars({"2026-12-01": 500, "2026-12-11": 510}),
    }
    out = _pipeline(ROWS)._build_recent_missed_lessons(symbols_bars=bars)
    assert "SNDK -10.0% (-12.0pp vs SPY) since 2026-12-01" in out
    assert "ORCL +5.0% (+3.0pp vs SPY) since 2026-12-01" in out


def test_realized_move_omitted_without_bars():
    """Top-mover names outside the universe have no bars: no fetch, no
    outcome, the line still renders."""
    out = _pipeline(ROWS)._build_recent_missed_lessons(symbols_bars={})
    assert "SNDK" in out
    assert "realized since first flag" not in out


def test_realized_move_uses_flag_date_close_not_later_bar():
    """A flag on a non-trading day anchors to the last close before it."""
    bars = {
        "SNDK": _bars({"2026-11-28": 80, "2026-12-02": 100, "2026-12-11": 88}),
        "SPY": _bars({"2026-11-28": 500, "2026-12-02": 505, "2026-12-11": 500}),
    }
    out = _pipeline(ROWS)._build_recent_missed_lessons(symbols_bars=bars)
    # 11/28 close 80 → 88 = +10.0%; SPY 500 → 500 = 0.
    assert "SNDK +10.0% (+10.0pp vs SPY) since 2026-12-01" in out


def test_pm_missed_section_wording_is_neutral():
    with patch("anthropic.Anthropic"):
        agent = PortfolioManagerAgent(api_key="t", model="claude-opus-4-6")
        msg = agent.build_user_message(
            analyses=[], positions=[], macro_analysis=None,
            cash_balance=1000.0, total_value=1000.0,
            recent_missed_lessons="Up-move misses (...):\n- SNDK: 2 days",
        )
    assert "flagged as misses" in msg       # PM prompt P5 sleeve refers to it
    assert "before it runs further away" not in msg
    assert "Recurrence alone is not a buy signal" in msg
    assert "today's Tech/News" in msg


def test_pipeline_stage_passes_morning_bars():
    src = (ROOT / "src/pipeline_stages.py").read_text()
    assert re.search(
        r"_build_recent_missed_lessons\(\s*symbols_bars=getattr\(ctx, \"symbols_bars\"",
        src,
    )


def test_evening_q3_learning_requires_current_tech_buy():
    """The live-applied Q3 learning promoted any 3+-times flag to a
    TAKE/WAIT suggestion; a TAKE now requires a current Tech buy. The
    entry must stay a valid editor entry (format, hash, length, words)."""
    from src.evolution.prompt_editor import _ENTRY_RE, _hash_text
    import yaml
    text = (ROOT / "config/prompts/evening_analyst.md").read_text()
    learnings = text.split("## Learnings (system-evolved)", 1)[1]
    entries = [m for m in (_ENTRY_RE.match(l) for l in learnings.splitlines()) if m]
    q3 = [m for m in entries if "3+ evenings" in m.group("text")]
    assert len(q3) == 1
    m = q3[0]
    body = m.group("text")
    assert "TAKE only if" in body and "buy/strong_buy" in body
    assert "Repetition alone is not a buy signal" in body
    assert m.group("hash") == _hash_text(body)
    evo = yaml.safe_load((ROOT / "config/settings.yaml").read_text())["evolution"]
    assert len(body) <= evo["max_learning_chars"]
    for w in evo["prohibited_words"]:
        assert not re.search(rf"\b{re.escape(w)}\b", body, re.I), w
