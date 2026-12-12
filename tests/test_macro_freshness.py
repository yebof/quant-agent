"""2026-12 audit (macro group): freshness visibility + reachable gates,
same-day intraday snapshot, bounded FRED retry + last-good cache.

Context: macro regime sat at 'transitional' / confidence 'low' on 93/93
runs because (1) staleness for fresh daily series was never rendered,
(2) the <= 1 bd fresh gate was unreachable for VIX/DGS10 at 09:30 ET,
(3) monthly CPI/UNRATE always read 23-73 bd "stale" by observation month.
"""
import json
import logging
import socket
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.agents.macro_analyst import MacroAnalystAgent, freshness_label
from src.data import macro as macro_mod
from src.data.macro import (
    DAILY_FRESH_MAX_BD,
    MacroDataProvider,
    indicator_freshness,
)
from src.models import MacroAnalysis

TODAY = date(2026, 12, 11)  # Friday


@pytest.fixture(autouse=True)
def _pin_today():
    with patch("src.data.macro.et_today", return_value=TODAY):
        yield


@pytest.fixture(autouse=True)
def _no_sleep():
    with patch("src.data.macro._retry_sleep") as s:
        yield s


def _provider(fred: MagicMock, cache_path=None) -> MacroDataProvider:
    with patch("src.data.macro.Fred", return_value=fred):
        return MacroDataProvider(api_key="k", cache_path=cache_path)


def _daily(values, end="2026-12-09"):
    return pd.Series(values, index=pd.bdate_range(end=end, periods=len(values)))


def _monthly(n, last="2026-11-01", base=300.0, step=0.75):
    idx = pd.date_range(end=last, periods=n, freq="MS")
    return pd.Series([base + i * step for i in range(n)], index=idx)


# ---------------------------------------------------------------------------
# Data layer: as_of / staleness / monthly release status
# ---------------------------------------------------------------------------

def test_daily_indicator_carries_as_of_and_business_day_staleness():
    fred = MagicMock()
    fred.get_series.return_value = _daily([20.1, 21.83, 22.0, 21.5, 20.733333])
    vix = _provider(fred).get_vix()
    assert vix["as_of"] == "2026-12-09"
    assert vix["staleness_days"] == 2  # Wed obs at Fri morning = T-2
    assert vix["cadence"] == "daily"
    assert vix["source"] == "fred"
    # mean_5d rounded to 2 decimals (was a raw float with 15 digits)
    assert vix["mean_5d"] == round((20.1 + 21.83 + 22.0 + 21.5 + 20.733333) / 5, 2)
    assert indicator_freshness("vix", vix) == "fresh"


def test_monthly_cpi_released_yesterday_is_current_not_29d_stale():
    """The 12/11 morning input called the November CPI (released 12/10)
    'stale 29d'. Observation-month staleness is still exposed (honest),
    but release_current marks it as the current print."""
    fred = MagicMock()
    fred.get_series.side_effect = lambda sid, **kw: _monthly(14, last="2026-11-01")
    infl = _provider(fred).get_inflation()
    assert infl["obs_month"] == "2026-11"
    assert infl["as_of"] == "2026-11-01"
    assert infl["staleness_days"] > 20
    assert infl["release_current"] is True
    assert infl["release_age_bd"] == 8  # business days Dec 1 (Tue) .. Dec 11 (exclusive)
    assert infl["cadence"] == "monthly"
    assert infl["pce_obs_month"] == "2026-11"
    assert indicator_freshness("inflation", infl) == "fresh"


def test_monthly_series_overdue_release_is_stale():
    fred = MagicMock()
    fred.get_series.return_value = _monthly(14, last="2026-09-01", base=4.0, step=0.0)
    une = _provider(fred).get_unemployment()
    assert une["obs_month"] == "2026-09"
    assert une["release_current"] is False  # Oct + Nov prints both overdue
    assert indicator_freshness("unemployment", une) == "stale"


def test_treasury_freshness_follows_the_older_leg():
    fred = MagicMock()
    fred.get_series.side_effect = lambda sid, **kw: (
        _daily([4.1, 4.2], end="2026-12-07") if sid == "DGS2"
        else _daily([4.3, 4.35], end="2026-12-10")
    )
    t = _provider(fred).get_treasury_yields()
    assert t["as_of"] == "2026-12-07"
    assert t["staleness_days"] == 4
    assert indicator_freshness("treasury", t) == "stale"


def test_empty_series_still_carries_freshness_keys():
    fred = MagicMock()
    fred.get_series.return_value = pd.Series(dtype=float)
    p = _provider(fred)
    for d in (p.get_vix(), p.get_fed_funds_rate(), p.get_credit_spread(),
              p.get_inflation(), p.get_unemployment()):
        assert d["staleness_days"] is None
        assert d["as_of"] is None
        assert "cadence" in d


@pytest.mark.parametrize("key,d,expected", [
    ("vix", {"staleness_days": 0}, "fresh"),
    ("vix", {"staleness_days": DAILY_FRESH_MAX_BD}, "fresh"),
    ("vix", {"staleness_days": DAILY_FRESH_MAX_BD + 1}, "stale"),
    ("vix", {"staleness_days": None}, "missing"),
    ("vix", None, "missing"),
    ("vix", {"staleness_days": 1, "source": "cache"}, "stale"),
    ("inflation", {"staleness_days": 29, "cadence": "monthly", "release_current": True}, "fresh"),
    ("inflation", {"staleness_days": 60, "cadence": "monthly", "release_current": False}, "stale"),
    ("inflation", {"staleness_days": 29, "cadence": "monthly", "release_current": True,
                   "source": "cache"}, "stale"),
    # legacy dict without release_current → daily threshold
    ("unemployment", {"staleness_days": 15}, "stale"),
    ("unemployment", {"staleness_days": 1}, "fresh"),
])
def test_indicator_freshness_definitions(key, d, expected):
    assert indicator_freshness(key, d) == expected


# ---------------------------------------------------------------------------
# FRED retry / budget / cache
# ---------------------------------------------------------------------------

def test_transient_valueerror_is_retried_then_succeeds(_no_sleep):
    fred = MagicMock()
    good = _daily([4.0, 4.1])
    fred.get_series.side_effect = [ValueError("Internal Server Error"), good]
    prev = socket.getdefaulttimeout()
    out = _provider(fred)._safe_get_series("DFF")
    assert out is good
    assert fred.get_series.call_count == 2
    assert _no_sleep.call_count == 1
    slept = _no_sleep.call_args[0][0]
    assert 1.0 <= slept <= 2.0
    assert socket.getdefaulttimeout() == prev


def test_parse_error_is_retried_at_most_twice():
    fred = MagicMock()
    fred.get_series.side_effect = ET.ParseError("syntax error: line 1, column 0")
    out = _provider(fred)._safe_get_series("DGS2")
    assert out.empty
    assert fred.get_series.call_count == 3  # 1 + 2 extra attempts


@pytest.mark.parametrize("exc", [
    TimeoutError("The read operation timed out"),
    socket.timeout("timed out"),
    ValueError("Bad Request.  The value for variable api_key is not registered."),
])
def test_timeouts_and_4xx_are_not_retried(exc):
    fred = MagicMock()
    fred.get_series.side_effect = exc
    out = _provider(fred)._safe_get_series("VIXCLS")
    assert out.empty
    assert fred.get_series.call_count == 1


def test_summary_wall_time_budget_skips_network_once_exhausted(tmp_path):
    fred = MagicMock()
    fred.get_series.return_value = _daily([18.0] * 5)
    p = _provider(fred, cache_path=tmp_path / "c.json")
    with patch.object(macro_mod, "_FRED_SUMMARY_BUDGET_S", -1.0):
        summary = p.get_macro_summary()
    assert fred.get_series.call_count == 0
    assert summary["vix"]["current"] is None
    assert p._deadline is None  # reset after the summary


def test_last_good_cache_is_labelled_stale_fallback(tmp_path):
    cache = tmp_path / "macro" / "series_cache.json"
    fred = MagicMock()
    fred.get_series.return_value = _daily([20.0, 21.0, 22.0, 23.0, 24.0], end="2026-12-10")
    p = _provider(fred, cache_path=cache)
    ok = p.get_vix()
    assert ok["source"] == "fred" and ok["current"] == 24.0
    assert cache.exists()

    fred.get_series.side_effect = ValueError("None")
    fred.get_series.return_value = None
    p._series_source = {}
    fell_back = p.get_vix()
    assert fell_back["current"] == 24.0
    assert fell_back["source"] == "cache"
    assert fell_back["as_of"] == "2026-12-10"   # real observation date
    assert fell_back["staleness_days"] == 1
    assert indicator_freshness("vix", fell_back) == "stale"
    assert "cached last-good" in freshness_label("vix", fell_back)


def test_old_cache_entry_is_ignored(tmp_path):
    cache = tmp_path / "series_cache.json"
    cache.write_text(json.dumps({"VIXCLS": {
        "saved_on": "2026-11-01", "obs": {"2026-10-30": 17.0},
    }}))
    fred = MagicMock()
    fred.get_series.side_effect = ValueError("None")
    out = _provider(fred, cache_path=cache)._safe_get_series("VIXCLS")
    assert out.empty


def test_cache_disabled_with_none_path():
    fred = MagicMock()
    fred.get_series.return_value = _daily([1.0, 2.0])
    p = _provider(fred, cache_path=None)
    p._safe_get_series("DFF")
    assert not Path("data/macro/series_cache.json").exists()


# ---------------------------------------------------------------------------
# Intraday snapshot (yfinance)
# ---------------------------------------------------------------------------

def _intraday_df(values_by_day: dict[str, list[float]], tz="America/New_York"):
    idx, vals = [], []
    for day, vs in values_by_day.items():
        start = pd.Timestamp(f"{day} 09:30", tz=tz)
        for i, v in enumerate(vs):
            idx.append(start + pd.Timedelta(minutes=5 * i))
            vals.append(v)
    return pd.DataFrame({"Close": vals}, index=pd.DatetimeIndex(idx))


def test_intraday_snapshot_vix_and_tnx():
    frames = {
        "^VIX": _intraday_df({"2026-12-10": [25.0, 26.23], "2026-12-11": [26.5, 27.1]}),
        # ^TNX quoted x10 → scaled to percent
        "^TNX": _intraday_df({"2026-12-10": [42.0, 42.2], "2026-12-11": [42.5]}),
    }
    fake_yf = MagicMock()
    fake_yf.Ticker.side_effect = lambda sym: MagicMock(
        history=MagicMock(return_value=frames[sym]))
    with patch.object(macro_mod, "yf", fake_yf):
        snap = _provider(MagicMock()).get_intraday_snapshot()
    assert "not FRED" in snap["source"]
    assert snap["vix"]["last"] == 27.1
    assert snap["vix"]["prior_close"] == 26.23
    assert snap["vix"]["as_of"] == "2026-12-11 09:35 ET"
    assert snap["vix"]["is_today"] is True
    assert snap["us10y"]["last"] == pytest.approx(4.25)
    assert snap["us10y"]["prior_close"] == pytest.approx(4.22)


def test_intraday_snapshot_degrades_to_none_on_error_and_timeout():
    def _slow(*a, **k):
        time.sleep(1.0)
        return _intraday_df({"2026-12-11": [20.0]})

    fake_yf = MagicMock()
    fake_yf.Ticker.side_effect = lambda sym: MagicMock(history=MagicMock(
        side_effect=RuntimeError("boom") if sym == "^VIX" else _slow))
    t0 = time.monotonic()
    with patch.object(macro_mod, "yf", fake_yf), \
            patch.object(macro_mod, "_INTRADAY_TIMEOUT_S", 0.1):
        snap = _provider(MagicMock()).get_intraday_snapshot()
    assert snap["vix"] is None
    assert snap["us10y"] is None
    assert time.monotonic() - t0 < 0.9  # did not wait for the stalled fetch


def test_macro_summary_intraday_is_opt_in():
    fred = MagicMock()
    fred.get_series.return_value = _daily([18.0] * 5)
    fake_yf = MagicMock()
    fake_yf.Ticker.side_effect = RuntimeError("no network")
    with patch.object(macro_mod, "yf", fake_yf):
        p = _provider(fred)
        assert "intraday" not in p.get_macro_summary()
        assert fake_yf.Ticker.call_count == 0
        s = p.get_macro_summary(include_intraday=True)
    assert s["intraday"]["vix"] is None and s["intraday"]["us10y"] is None


# ---------------------------------------------------------------------------
# Agent rendering
# ---------------------------------------------------------------------------

def _realistic_morning_summary(**overrides) -> dict:
    """Shape of a normal 09:30 ET morning after this fix: daily series at
    T-1/T-2, monthly prints current."""
    s = {
        "vix": {"current": 20.73, "mean_5d": 21.4, "trend": "falling",
                "as_of": "2026-12-09", "staleness_days": 2, "cadence": "daily", "source": "fred"},
        "treasury": {"us2y": 3.6, "us10y": 4.1, "spread_2_10": 0.5, "inverted": False,
                     "as_of": "2026-12-09", "staleness_days": 2, "cadence": "daily", "source": "fred"},
        "fed_funds_rate": {"current": 4.14, "change_30d": 0.25,
                           "as_of": "2026-12-10", "staleness_days": 1, "cadence": "daily", "source": "fred"},
        "inflation": {"headline_cpi_yoy": 2.9, "headline_cpi_mom": -0.08, "core_cpi_yoy": 3.0,
                      "core_cpi_mom": 0.2, "pce_yoy": 2.7, "pce_obs_month": "2026-10",
                      "as_of": "2026-11-01", "staleness_days": 29, "cadence": "monthly",
                      "source": "fred", "obs_month": "2026-11", "release_age_bd": 9,
                      "release_current": True},
        "unemployment": {"current": 4.5, "change_3m": 0.1, "change_12m": 0.3,
                         "as_of": "2026-11-01", "staleness_days": 29, "cadence": "monthly",
                         "source": "fred", "obs_month": "2026-11", "release_age_bd": 9,
                         "release_current": True},
        "credit_spread": {"current_bps": 330.0, "change_30d_bps": 46.0,
                          "as_of": "2026-12-09", "staleness_days": 2, "cadence": "daily", "source": "fred"},
    }
    s.update(overrides)
    return s


def _msg(summary: dict) -> str:
    agent = MacroAnalystAgent(api_key="test", model="claude-opus-5-5")
    return agent.build_user_message(macro_summary=summary, universe=["SPY"])


def test_every_indicator_renders_freshness():
    msg = _msg(_realistic_morning_summary())
    assert "### VIX (CBOE Volatility Index) (as of 2026-12-09, 2 bd old — fresh)" in msg
    assert "### Treasury Yields (as of 2026-12-09, 2 bd old — fresh)" in msg
    assert "### Fed Funds Rate (DFF, daily) (as of 2026-12-10, 1 bd old — fresh)" in msg
    assert "### Inflation (Nov 2026 print — current release, fresh)" in msg
    assert "### Unemployment (UNRATE) (Nov 2026 print — current release, fresh)" in msg
    assert "### HY Credit Spread (BAMLH0A0HYM2) (as of 2026-12-09, 2 bd old — fresh)" in msg
    assert "PCE YoY: 2.7% (Oct 2026 print)" in msg
    assert "stale 29d" not in msg
    # no intraday key → no intraday section
    assert "intraday" not in msg


def test_stale_missing_and_overdue_labels():
    summary = _realistic_morning_summary(
        vix={"current": None, "mean_5d": None, "trend": "unknown", "as_of": None,
             "staleness_days": None, "cadence": "daily", "source": "error"},
        credit_spread={"current_bps": 330.0, "change_30d_bps": 1.0, "as_of": "2026-12-04",
                       "staleness_days": 5, "cadence": "daily", "source": "fred"},
        unemployment={"current": 4.4, "as_of": "2026-09-01", "staleness_days": 73,
                      "cadence": "monthly", "source": "fred", "obs_month": "2026-09",
                      "release_age_bd": 51, "release_current": False},
    )
    msg = _msg(summary)
    assert "### VIX (CBOE Volatility Index) (no data — FRED fetch failed; treat as null)" in msg
    assert "(as of 2026-12-04, 5 bd old — STALE)" in msg
    assert "(Sep 2026 print — STALE: next release overdue, 51 bd since month end)" in msg


def test_intraday_section_is_labelled_and_degrades():
    summary = _realistic_morning_summary(intraday={
        "source": "yfinance intraday (not FRED close)",
        "vix": {"last": 26.4, "prior_close": 26.23, "as_of": "2026-12-11 09:35 ET",
                "is_today": True},
        "us10y": None,
    })
    msg = _msg(summary)
    assert "intraday (yfinance), NOT FRED close" in msg
    assert "- VIX last: 26.4 (5-min bar 2026-12-11 09:35 ET; prior session last 26.23)" in msg
    assert "- 10-Year yield last (^TNX): unavailable today — rely on the FRED close above" in msg


# ---------------------------------------------------------------------------
# Code-side gates
# ---------------------------------------------------------------------------

def _analysis(confidence="medium", regime_shift=False, shift_reason=""):
    return MacroAnalysis(**{
        "reasoning_chain": {
            "volatility_analysis": "a", "yield_curve_analysis": "b",
            "monetary_policy_analysis": "c", "inflation_labor_credit": "d",
            "cross_signal_synthesis": "e", "sector_implications": "f",
        },
        "regime": "risk-off", "confidence": confidence, "equity_outlook": "bearish",
        "regime_shift": regime_shift, "shift_reason": shift_reason,
        "position_guidance": {"target_invested_pct": 35, "cash_recommendation_pct": 65,
                              "reasoning": "x"},
        "summary": "s",
    })


def test_realistic_morning_allows_medium_and_regime_shift():
    """The 12/11 case: daily series at T-1/T-2 + current monthly prints.
    Under the old gates confidence was forced low and the shift cleared
    ('0 indicators fresh'); now both pass through."""
    out = MacroAnalystAgent._apply_sanity_checks(
        _analysis("medium", True, "HY OAS +46bps/30d and VIX 20.7 rising"),
        _realistic_morning_summary(),
    )
    assert out.confidence == "medium"
    assert out.regime_shift is True
    assert out.shift_reason


def test_high_survives_when_all_fresh():
    out = MacroAnalystAgent._apply_sanity_checks(
        _analysis("high"), _realistic_morning_summary(),
    )
    assert out.confidence == "high"


def test_cached_indicator_forces_low(caplog):
    summary = _realistic_morning_summary()
    summary["vix"] = {**summary["vix"], "source": "cache"}
    with caplog.at_level(logging.WARNING):
        out = MacroAnalystAgent._apply_sanity_checks(_analysis("medium"), summary)
    assert out.confidence == "low"
    assert any("vix=stale" in r.message for r in caplog.records)


def test_daily_three_bd_old_is_stale_for_confidence():
    summary = _realistic_morning_summary()
    summary["credit_spread"] = {**summary["credit_spread"], "staleness_days": 3}
    out = MacroAnalystAgent._apply_sanity_checks(_analysis("medium"), summary)
    assert out.confidence == "low"


def test_shift_needs_a_fresh_daily_series_not_just_monthly_prints():
    stale = {"staleness_days": 6, "cadence": "daily", "source": "fred", "as_of": "2026-12-03"}
    summary = _realistic_morning_summary(
        vix={**stale}, treasury={**stale}, fed_funds_rate={**stale}, credit_spread={**stale},
    )
    out = MacroAnalystAgent._apply_sanity_checks(
        _analysis("low", True, "CPI dipped"), summary,
    )
    assert out.regime_shift is False
    assert out.shift_reason == ""


def test_shift_with_two_fresh_daily_series_passes():
    stale = {"staleness_days": 6, "cadence": "daily", "source": "fred", "as_of": "2026-12-03"}
    summary = _realistic_morning_summary(
        treasury={**stale}, fed_funds_rate={**stale},
        inflation={**_realistic_morning_summary()["inflation"], "release_current": False},
        unemployment={**_realistic_morning_summary()["unemployment"], "release_current": False},
    )
    out = MacroAnalystAgent._apply_sanity_checks(
        _analysis("low", True, "VIX and HY both moved"), summary,
    )
    assert out.regime_shift is True


# ---------------------------------------------------------------------------
# Prompt ↔ code consistency
# ---------------------------------------------------------------------------

def test_prompt_states_the_same_freshness_rules_as_code():
    prompt = (Path(__file__).parent.parent / "config" / "prompts" / "macro_analyst.md").read_text()
    assert DAILY_FRESH_MAX_BD == 2
    assert "more than 2 business days old" in prompt
    assert "daily series > 2 business days old" in prompt
    assert "current release" in prompt
    assert "at least one of them a daily market series" in prompt
    assert "intraday" in prompt and "NOT a FRED close" in prompt
    # the old unreachable / contradictory gates are gone
    assert "staleness_days ≤ 1" not in prompt
    assert "staleness_days > 3" not in prompt
    assert "staleness ≤ 3 days" not in prompt
    lowered = prompt.lower()
    assert "step by step" not in lowered
    assert "show your reasoning" not in lowered


# ---------------------------------------------------------------------------
# Review follow-ups: holiday-aware business days, partial treasury block
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("run_day,latest,expected_bd", [
    # Fri after Thanksgiving 2026 (11/26): Tue 11/24 close is the newest
    # VIX FRED can have at 09:30 — 2 bd, not 3.
    (date(2026, 11, 27), "2026-11-24", 2),
    # Mon 11/30: Wed 11/25 close — 2 bd (Thanksgiving excluded).
    (date(2026, 11, 30), "2026-11-25", 2),
    # Tue after Columbus Day (bond holiday 10/12): Thu 10/8 DGS10.
    (date(2026, 10, 13), "2026-10-08", 2),
    # Ordinary Friday, no holiday: unchanged.
    (date(2026, 12, 11), "2026-12-09", 2),
])
def test_daily_staleness_skips_market_holidays(run_day, latest, expected_bd):
    fred = MagicMock()
    fred.get_series.return_value = _daily([18.0, 19.0, 20.0, 21.0, 22.0], end=latest)
    with patch("src.data.macro.et_today", return_value=run_day):
        vix = _provider(fred).get_vix()
    assert vix["as_of"] == latest
    assert vix["staleness_days"] == expected_bd
    assert indicator_freshness("vix", vix) == "fresh"
    assert "fresh" in freshness_label("vix", vix)


def test_holiday_mornings_do_not_force_low_or_block_shift():
    """All four daily series at the newest possible print on 11/27/2026 →
    fresh, so the confidence floor and shift gate do not fire."""
    fred = MagicMock()

    def series(sid, **kw):
        if sid in ("CPIAUCSL", "CPILFESL", "PCEPI", "UNRATE"):
            return _monthly(30, last="2026-10-01")
        return _daily([4.0, 4.1, 4.2, 4.3, 4.4], end="2026-11-24")

    fred.get_series.side_effect = series
    with patch("src.data.macro.et_today", return_value=date(2026, 11, 27)):
        summary = _provider(fred).get_macro_summary()
    for key in ("vix", "treasury", "fed_funds_rate", "credit_spread"):
        assert indicator_freshness(key, summary[key]) == "fresh", key
    out = MacroAnalystAgent._apply_sanity_checks(
        _analysis("medium", True, "VIX and HY OAS both moved"), summary)
    assert out.regime_shift is True
    assert out.confidence == "medium"


def test_treasury_with_one_missing_leg_is_partial_and_stale():
    fred = MagicMock()

    def series(sid, **kw):
        if sid == "DGS2":
            raise ValueError("None")
        return _daily([4.3, 4.35], end="2026-12-10")

    fred.get_series.side_effect = series
    t = _provider(fred, cache_path=None).get_treasury_yields()
    assert t["us2y"] is None and t["spread_2_10"] is None
    assert t["staleness_days"] == 1          # the 10Y leg alone would be fresh
    assert t["partial"] is True
    assert t["missing_legs"] == ["2-Year"]
    assert indicator_freshness("treasury", t) == "stale"
    label = freshness_label("treasury", t)
    assert "STALE: 2-Year missing" in label and "fresh" not in label


def test_partial_treasury_cannot_satisfy_shift_gate():
    """Partial treasury + one fresh VIX: only ONE fresh indicator, so the
    partial curve cannot be the second one that unlocks a shift, and it
    forces confidence low."""
    summary = {
        "vix": {"staleness_days": 2, "cadence": "daily", "source": "fred"},
        "treasury": {"staleness_days": 1, "cadence": "daily", "source": "fred",
                     "partial": True, "missing_legs": ["2-Year"]},
        "fed_funds_rate": {"staleness_days": 5, "cadence": "daily"},
        "inflation": None,
        "unemployment": None,
        "credit_spread": {"staleness_days": 6, "cadence": "daily"},
    }
    out = MacroAnalystAgent._apply_sanity_checks(
        _analysis("high", True, "curve and VIX"), summary)
    assert out.confidence == "low"
    assert out.regime_shift is False


def test_both_treasury_legs_missing_is_missing_not_partial():
    fred = MagicMock()
    fred.get_series.return_value = pd.Series(dtype=float)
    t = _provider(fred).get_treasury_yields()
    assert "partial" not in t
    assert indicator_freshness("treasury", t) == "missing"
