"""Week-1 follow-up: a missing newest daily bar must not pass as current.

2026-10-22: yfinance returned the 10-21 row as NaN for all 156 symbols, the
NaN scrub dropped it, and the whole universe was analysed on 10-20 closes
with data_status["tech"] == "ok".
"""
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.data.market import MarketDataProvider
from src.models import OHLCV

TODAY = date(2026, 10, 22)
SESSIONS = [d.date() for d in pd.bdate_range(end="2026-10-21", periods=40)]


def _frame(nan_dates=(), dates=SESSIONS):
    df = pd.DataFrame(
        {c: [100.0] * len(dates) for c in ("Open", "High", "Low", "Close")}
        | {"Volume": [1000.0] * len(dates)},
        index=pd.DatetimeIndex(dates),
    )
    for d in nan_dates:
        df.loc[pd.Timestamp(d)] = np.nan
    return df


def _alpaca(dates=SESSIONS, px=101.0):
    return [OHLCV(date=d, open=px, high=px, low=px, close=px, volume=2000)
            for d in dates]


def _get(provider, frame):
    with patch("src.data.market.yf.download", return_value=frame), \
            patch("src.data.market.et_today", return_value=TODAY):
        return provider.get_ohlcv("AMT", 120)


def test_nan_newest_bar_is_filled_from_fallback():
    fb = MagicMock(return_value=_alpaca())
    p = MarketDataProvider(fallback_bars=fb)
    bars = _get(p, _frame(nan_dates=[SESSIONS[-1]]))
    assert bars[-1].date == SESSIONS[-1]
    # One source for the whole series: no splice between two price bases.
    assert {b.close for b in bars} == {101.0}
    fb.assert_called_once_with("AMT", 120)
    assert p.stale_symbols == set()


def test_nan_hole_inside_last_20_rows_is_filled_but_older_hole_is_not():
    fb = MagicMock(return_value=_alpaca())
    p = MarketDataProvider(fallback_bars=fb)
    bars = _get(p, _frame(nan_dates=[SESSIONS[-12]]))
    assert SESSIONS[-12] in {b.date for b in bars}

    fb.reset_mock()
    bars = _get(p, _frame(nan_dates=[SESSIONS[-30]]))
    fb.assert_not_called()
    assert len(bars) == 39


def test_absent_newest_row_is_detected_from_the_calendar_once():
    """The row is not NaN, it is simply not there."""
    fb = MagicMock(return_value=_alpaca())
    p = MarketDataProvider(fallback_bars=fb)
    prev = MagicMock(return_value=SESSIONS[-1])
    p.set_previous_session_fn(prev)
    frame = _frame(dates=SESSIONS[:-1])
    assert _get(p, frame)[-1].date == SESSIONS[-1]
    _get(p, frame)
    assert prev.call_count == 1        # one calendar lookup per day


def test_unknown_calendar_leaves_clean_bars_alone_and_is_asked_once():
    fb = MagicMock(return_value=_alpaca())
    p = MarketDataProvider(fallback_bars=fb)
    prev = MagicMock(return_value=None)
    p.set_previous_session_fn(prev)
    for _ in range(3):
        assert len(_get(p, _frame(dates=SESSIONS[:-1]))) == 39
    fb.assert_not_called()
    assert prev.call_count == 1


def test_nan_row_on_a_holiday_is_not_a_missing_session():
    fb = MagicMock(return_value=_alpaca())
    p = MarketDataProvider(fallback_bars=fb)
    p.set_previous_session_fn(lambda: SESSIONS[-2])
    assert len(_get(p, _frame(nan_dates=[SESSIONS[-1]]))) == 39
    fb.assert_not_called()
    assert p.stale_symbols == set()


def test_empty_fallback_keeps_yfinance_bars_and_marks_stale():
    fb = MagicMock(return_value=[])
    p = MarketDataProvider(fallback_bars=fb)
    bars = _get(p, _frame(nan_dates=[SESSIONS[-1]]))
    assert len(bars) == 39 and bars[-1].date == SESSIONS[-2]
    assert fb.call_count == 1
    assert p.stale_symbols == {"AMT"}
    # A later good fetch clears the mark.
    _get(p, _frame())
    assert p.stale_symbols == set()


def test_short_or_equally_stale_fallback_is_not_used():
    # Truncated history would distort MA50 / ATR.
    p = MarketDataProvider(fallback_bars=lambda s, d: _alpaca(SESSIONS[-3:]))
    assert len(_get(p, _frame(nan_dates=[SESSIONS[-1]]))) == 39
    assert p.stale_symbols == {"AMT"}
    # Alpaca lacks the bar too.
    p = MarketDataProvider(fallback_bars=lambda s, d: _alpaca(SESSIONS[:-1]))
    bars = _get(p, _frame(nan_dates=[SESSIONS[-1]]))
    assert bars[-1].close == 100.0
    assert p.stale_symbols == {"AMT"}


def test_hanging_fallback_cannot_eat_the_session():
    """156 symbols x 30s HTTP timeout would outlive the 20-min wrapper."""
    clock = [0.0]

    def _slow(sym, days):
        clock[0] += 50.0
        return []

    fb = MagicMock(side_effect=_slow)
    p = MarketDataProvider(fallback_bars=fb)
    with patch("src.data.market.time.monotonic", side_effect=lambda: clock[0]):
        for _ in range(10):
            assert len(_get(p, _frame(nan_dates=[SESSIONS[-1]]))) == 39
    assert fb.call_count == 3          # 150s spent, budget 120s


def test_fallback_only_series_is_checked_for_the_newest_bar_too():
    """yfinance down (empty, timed out or all NaN): Alpaca answers alone, and
    bars without the previous session must not pass as current."""
    for frame in (pd.DataFrame(), None, _frame(nan_dates=SESSIONS)):
        fb = MagicMock(return_value=_alpaca(SESSIONS[:-1]))
        p = MarketDataProvider(fallback_bars=fb)
        p.set_previous_session_fn(lambda: SESSIONS[-1])
        assert len(_get(p, frame)) == 39
        assert p.stale_symbols == {"AMT"}
        assert fb.call_count == 1
        # A current answer clears the mark.
        fb.return_value = _alpaca()
        _get(p, frame)
        assert p.stale_symbols == set()


# ---- broker side ---------------------------------------------------------

def _broker():
    from src.execution.broker import AlpacaBroker
    b = AlpacaBroker.__new__(AlpacaBroker)
    b.client = MagicMock()
    b._data_client = MagicMock()
    b._data_client.get_stock_bars.return_value = SimpleNamespace(data={})
    b._trading_day_cache = {}
    return b


def test_get_bars_adjusted_flag_requests_split_and_dividend_adjustment():
    from alpaca.data.enums import Adjustment
    b = _broker()
    b.get_bars("AMT", 10, adjusted=True)
    assert b._data_client.get_stock_bars.call_args[0][0].adjustment == Adjustment.ALL
    # Raw stays the default: P&L and tape grades compare with fill prices.
    b.get_bars("AMT", 10)
    assert b._data_client.get_stock_bars.call_args[0][0].adjustment != Adjustment.ALL


def test_previous_trading_day_skips_holidays_and_reports_unknown():
    b = _broker()
    b.client.get_calendar.return_value = [
        SimpleNamespace(date=date(2026, 12, 23)), SimpleNamespace(date=date(2026, 12, 24)),
    ]
    assert b.previous_trading_day(date(2026, 12, 28)) == date(2026, 12, 24)
    b.client.get_calendar.side_effect = RuntimeError("500")
    with patch("time.sleep"):
        assert b.previous_trading_day(date(2026, 12, 28)) is None


# ---- data_status ---------------------------------------------------------

def _run_research(stale, universe, analyses=True):
    from src.agents.base import AgentResult
    from src.pipeline_context import RunContext
    from src.pipeline_stages import MorningResearchStage

    cfg = MagicMock()
    cfg.trading.universe = universe
    cfg.trading.lookback_days = 60
    market = MagicMock()
    market.get_ohlcv.return_value = _alpaca()
    market.stale_symbols = stale
    market.get_valuation_metrics.return_value = {}
    macro = MagicMock()
    macro.analyze.side_effect = RuntimeError("n/a")
    tech = MagicMock()
    tech.analyze_batch.return_value = (
        {"NVDA": MagicMock(symbol="NVDA", rating="neutral")} if analyses else {},
        AgentResult(raw_text="{}", tokens_used=1, model="t", user_message="x"),
    )
    tech_store = MagicMock()
    tech_store.compute_ages.return_value = {}
    stage = MorningResearchStage(
        config=cfg, db=MagicMock(), market=market, macro=MagicMock(),
        news_provider=MagicMock(), news_store=MagicMock(), macro_store=MagicMock(),
        tech_store=tech_store, earnings_provider=MagicMock(), macro_analyst=macro,
        news_analyst=MagicMock(), tech_analyst=tech, earnings_analyst=MagicMock(),
        has_actionable_signal_fn=lambda *a, **k: True,
        run_news_update_fn=lambda *a, **k: None,
        load_earnings_analyses_fn=lambda *a, **k: ([], []),
    )
    ctx = RunContext.start("morning")
    ctx.positions = []
    return stage.run(ctx)


UNIVERSE = [f"S{i}" for i in range(20)]


def test_tech_is_stale_when_a_large_share_lacks_the_newest_bar():
    ctx = _run_research(set(UNIVERSE[:5]), UNIVERSE)
    assert ctx.data_status["tech"] == "stale"
    # Degraded, not blocked: the ratings still reach the PM.
    assert len(ctx.analyses) == 1


def test_tech_stays_ok_when_only_a_few_symbols_lack_it():
    assert _run_research(set(UNIVERSE[:2]), UNIVERSE).data_status["tech"] == "ok"


def test_stale_mark_outside_the_universe_is_ignored():
    ctx = _run_research({f"X{i}" for i in range(20)}, UNIVERSE)
    assert ctx.data_status["tech"] == "ok"


def test_stale_tech_reaches_notifier_and_checkpoint(tmp_path):
    from src.notifier import format_session_result
    msg = format_session_result("morning", {
        "status": "executed", "orders": [], "run_id": "r",
        "data_status": {"macro": "ok", "tech": "stale"},
    }, 1.0)
    assert "degraded: tech" in msg


def test_stale_tech_alone_raises_the_rm_advisory():
    """Every rating in the plan rests on it, so one stale source is enough;
    a single failed macro/news/earnings source still is not."""
    from src.pipeline_stages import _is_data_degraded
    assert _is_data_degraded({"tech": "stale", "macro": "ok"})
    assert not _is_data_degraded({"tech": "ok", "macro": "failed"})
    assert _is_data_degraded({"news": "failed", "macro": "failed"})


def test_evening_repair_covers_todays_bar_and_keeps_the_day_cache():
    """include_today (evening table) and the freshness repair were written
    separately: today's NaN row must be refilled WITH today's bar, and the
    calendar cache must stay keyed on today."""
    dates = SESSIONS + [TODAY]
    fb = MagicMock(return_value=_alpaca(dates))
    p = MarketDataProvider(fallback_bars=fb)
    prev = MagicMock(return_value=SESSIONS[-1])
    p.set_previous_session_fn(prev)
    with patch("src.data.market.yf.download",
               return_value=_frame(nan_dates=[TODAY], dates=dates)), \
            patch("src.data.market.et_today", return_value=TODAY):
        bars = p.get_ohlcv("AMT", 120, include_today=True)
        p.get_ohlcv("AMT", 120)
    assert bars[-1].date == TODAY
    assert fb.call_args_list[0].kwargs == {"include_today": True}
    assert prev.call_count == 1
