"""Re-rendering stored (pre-2026-12) macro inputs for replay.

scripts/replay_decision.py feeds stored input_message unchanged; the old
macro inputs had no daily freshness and "(stale Nd)" monthly tags, so a
plain replay measures the new prompt on the OLD format. These tests pin
the rewrite that makes the replay meaningful.
"""
import json
from datetime import date

import pandas as pd

from src.replay import diff_macro
from src.replay_macro import rerender_macro_input

RUN_DATE = date(2026, 12, 11)  # Friday

_REST = """

## Yesterday's Macro State (for shift detection)
- Date: 2026-12-10
- Regime: transitional
- Confidence: low

## Trading Universe
AAPL, MSFT

Walk through the 6-step reasoning chain, then emit the full JSON schema."""


def _old_message(vix_header="", vix_current="20.73", us2y="4.78", infl_tag=" (stale 29d)"):
    return f"""## Current Macro Indicators

### VIX (CBOE Volatility Index){vix_header}
- Current: {vix_current}
- 5-day Average: 21.19
- Trend: rising

### Treasury Yields
- 2-Year: {us2y}%
- 10-Year: 4.92%
- 2Y-10Y Spread: 0.14%
- Inverted: False

### Fed Funds Rate (DFF, daily)
- Current: 3.89%
- 30-day change: 0.01

### Inflation{infl_tag}
- Headline CPI YoY: 3.73% (MoM: -0.08%)
- Core CPI YoY: 2.93% (MoM: 0.24%)
- PCE YoY: 3.84%

### Unemployment (UNRATE) (stale 29d)
- Current: 4.0%
- Change 3m: -0.1pp
- Change 12m: -0.5pp

### HY Credit Spread (BAMLH0A0HYM2)
- Current: 376.0bps
- 30-day change: 46.0bps{_REST}"""


def test_rerender_puts_current_format_on_every_header_and_keeps_the_rest():
    r = rerender_macro_input(_old_message(), RUN_DATE)
    assert r.changed
    msg = r.message
    assert "(stale " not in msg
    assert "### VIX (CBOE Volatility Index) (as of 2026-12-09, 2 bd old — fresh)" in msg
    assert "### Treasury Yields (as of 2026-12-09, 2 bd old — fresh)" in msg
    assert "### Inflation (Nov 2026 print — current release, fresh)" in msg
    assert "### Unemployment (UNRATE) (Nov 2026 print — current release, fresh)" in msg
    assert "### HY Credit Spread (BAMLH0A0HYM2) (as of 2026-12-09" in msg
    assert "Same-day market snapshot" in msg and "unavailable today" in msg
    # values byte-identical
    for line in ("- Current: 20.73", "- 2-Year: 4.78%", "- Inverted: False",
                 "- Headline CPI YoY: 3.73% (MoM: -0.08%)", "- Current: 376.0bps",
                 "- Change 12m: -0.5pp", "- 30-day change: 0.01"):
        assert line in msg, line
    assert msg.endswith(_REST)
    assert r.methods["vix"] == "assumed"
    assert r.methods["inflation"] == "old-tag"
    assert r.macro_summary["inflation"]["obs_month"] == "2026-11"
    assert r.macro_summary["inflation"]["release_current"] is True


def test_rerender_dates_daily_values_against_fred_history():
    idx = pd.bdate_range("2026-12-01", "2026-12-11")
    vix = pd.Series([19.0] * len(idx), index=idx)
    vix[pd.Timestamp("2026-12-08")] = 20.73   # the stored value
    vix[pd.Timestamp("2026-12-11")] = 20.73   # run day itself: not visible at 09:30
    hy = pd.Series([3.70] * len(idx), index=idx)
    hy[pd.Timestamp("2026-12-10")] = 3.76     # 376.0 bps
    r = rerender_macro_input(_old_message(), RUN_DATE,
                             history={"VIXCLS": vix, "BAMLH0A0HYM2": hy})
    assert r.methods["vix"] == "fred-match"
    assert r.macro_summary["vix"]["as_of"] == "2026-12-08"
    assert r.macro_summary["vix"]["staleness_days"] == 3
    assert "### VIX (CBOE Volatility Index) (as of 2026-12-08, 3 bd old — STALE)" in r.message
    assert r.methods["credit_spread"] == "fred-match"
    assert r.macro_summary["credit_spread"]["as_of"] == "2026-12-10"


def test_rerender_inverts_old_daily_stale_tag():
    r = rerender_macro_input(_old_message(vix_header=" (stale 5d)"), RUN_DATE)
    assert r.methods["vix"] == "old-tag"
    assert r.macro_summary["vix"]["as_of"] == "2026-12-04"
    assert "5 bd old — STALE" in r.message


def test_rerender_null_and_partial_blocks():
    r = rerender_macro_input(_old_message(vix_current="None", us2y="None"), RUN_DATE)
    assert "### VIX (CBOE Volatility Index) (no data" in r.message
    assert "STALE: 2-Year missing, curve unreadable" in r.message
    assert r.macro_summary["treasury"]["partial"] is True


def test_rerender_leaves_current_format_and_foreign_messages_alone():
    first = rerender_macro_input(_old_message(), RUN_DATE)
    again = rerender_macro_input(first.message, RUN_DATE)
    assert not again.changed and again.message == first.message
    other = rerender_macro_input("## Something else\nhello", RUN_DATE)
    assert not other.changed and other.message == "## Something else\nhello"


def _resp(regime, confidence, shift=False, reason=""):
    return "```json\n" + json.dumps({
        "reasoning_chain": {
            "volatility_analysis": "a", "yield_curve_analysis": "b",
            "monetary_policy_analysis": "c", "inflation_labor_credit": "d",
            "cross_signal_synthesis": "e", "sector_implications": "f",
        },
        "regime": regime, "confidence": confidence, "equity_outlook": "neutral",
        "regime_shift": shift, "shift_reason": reason,
        "position_guidance": {"target_invested_pct": 50, "cash_recommendation_pct": 50,
                              "reasoning": "x"},
        "summary": "s",
    }) + "\n```"


def test_diff_macro_applies_current_gates_to_the_rerendered_summary():
    stale = rerender_macro_input(_old_message(vix_header=" (stale 5d)"), RUN_DATE)
    # Only VIX stale → confidence is floored low by code, shift survives
    # (treasury/DFF/HY are fresh daily series).
    d = diff_macro(_resp("transitional", "low"),
                   _resp("risk-off", "medium", True, "HY +46bps and curve"),
                   stale.macro_summary)
    assert d["materially_different"]
    assert d["new"] == {"regime": "risk-off", "confidence": "low",
                        "equity_outlook": "neutral", "regime_shift": True}
    assert set(d["changed"]) == {"regime", "regime_shift"}


def test_diff_macro_without_summary_compares_raw_calls():
    d = diff_macro(_resp("transitional", "low"), _resp("transitional", "low"))
    assert not d["materially_different"]
    assert d["old"]["regime"] == "transitional"
    bad = diff_macro("not json", _resp("neutral", "medium"))
    assert bad["old"] is None and bad["materially_different"]
