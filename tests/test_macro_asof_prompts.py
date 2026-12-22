"""Evening and the position reviewer must see how old the FRED numbers are.

2026-12-16 evening read the 12-15 VIX close (25.4, undated) as "VIX rising on
an up day" while VIX had actually fallen to 23.77 that session."""

from unittest.mock import patch

import pytest

SUMMARY = {
    "vix": {"current": 25.4, "trend": "rising", "as_of": "2026-12-15",
            "staleness_days": 1, "cadence": "daily", "source": "fred"},
    "credit_spread": {"current_bps": 360, "change_30d_bps": 12, "as_of": "2026-12-14",
                      "staleness_days": 2, "cadence": "daily", "source": "fred"},
    "intraday": {
        "source": "yfinance intraday (not FRED close)",
        "vix": {"last": 23.75, "prior_close": 25.41,
                "as_of": "2026-12-16 16:10 ET", "is_today": True},
        "us10y": None,
    },
}


def _evening(macro_summary):
    from src.agents.evening_analyst import EveningAnalystAgent
    with patch("anthropic.Anthropic"):
        agent = EveningAnalystAgent(api_key="t", model="claude-opus-4-6")
    return agent.build_user_message(
        positions=[], macro_summary=macro_summary, total_value=1.0,
        daily_pnl=0.0, daily_return_pct=0.0)


def _reviewer(macro_summary):
    from src.agents.position_reviewer import PositionReviewerAgent
    with patch("anthropic.Anthropic"):
        agent = PositionReviewerAgent(api_key="t", model="claude-opus-4-6")
    return agent.build_user_message(
        positions=[], macro_summary=macro_summary, cash_balance=0.0, total_value=1.0)


@pytest.mark.parametrize("render", [_evening, _reviewer])
def test_vix_carries_its_date_and_the_same_day_print(render):
    msg = render(SUMMARY)
    assert ("- VIX: 25.4 (as of 2026-12-15, 1 bd old — fresh) — FRED close, "
            "trend up to that date: rising") in msg
    assert "- VIX last: 23.75 (5-min bar 2026-12-16 16:10 ET; prior session last 25.41)" in msg


def test_reviewer_hy_oas_carries_its_date():
    assert ("- HY OAS: 360bps (as of 2026-12-14, 2 bd old — fresh) (30d Δ: 12bps)"
            in _reviewer(SUMMARY))


@pytest.mark.parametrize("render", [_evening, _reviewer])
def test_undated_or_missing_values_say_so(render):
    # frozen replay inputs from before as-of dates existed
    assert "- VIX: 18.0 (as-of date unknown)" in render({"vix": {"current": 18.0}})
    for empty in ({}, {"vix": {"current": None, "staleness_days": None}}):
        msg = render(empty)
        assert "- VIX: N/A (no data" in msg
        assert "None" not in msg.split("- VIX: ")[1].split("\n")[0]
        assert "- VIX last" not in msg


def test_same_day_print_failure_is_labelled():
    summary = {**SUMMARY, "intraday": {"vix": None, "us10y": None}}
    assert "- VIX last: unavailable today" in _evening(summary)
