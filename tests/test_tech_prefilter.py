"""Tech pre-filter: names far outside a band, or after a big move, are sent.

2026-12-18: MRVL closed 13.7% of band width ABOVE its upper band and was
dropped, because the test asked for closeness to the band with abs().
"""
from datetime import date, timedelta

import pytest

from src.models import OHLCV, TechnicalIndicators
from src.pipeline import TradingPipeline


def _bars(closes):
    return [OHLCV(date=date(2026, 12, 1) + timedelta(days=i), open=c, high=c,
                  low=c, close=c, volume=1000) for i, c in enumerate(closes)]


def _ind(**kw):
    """MRVL-like: mid RSI, wide MACD histogram, wide MA spread. No rule but
    the ones under test can fire."""
    base = dict(symbol="MRVL", rsi_14=58.6, bb_upper=170.4, bb_lower=124.4,
                macd_hist=5.0, atr_14=6.0, ma_20=147.0, ma_50=130.0,
                volume_change_pct=5.0)
    return TechnicalIndicators(**(base | kw))


def _sent(closes, **kw):
    return TradingPipeline._has_actionable_signal_fn(_ind(**kw), "MRVL", _bars(closes), [])


FLAT = [147.0] * 5


@pytest.mark.parametrize("close,expected", [
    (176.7, True),     # MRVL 12-18: well above the upper band
    (166.0, True),     # within 10% of band width below it
    (118.0, True),     # well below the lower band
    (128.0, True),
    (147.0, False),    # mid-band
])
def test_band_test_is_one_sided(close, expected):
    # Flat into the last bar's level so the 5-day rule stays silent.
    assert _sent([close] * 6) is expected


@pytest.mark.parametrize("last,expected", [
    (147.0 * 1.081, True), (147.0 * 0.919, True),
    (147.0 * 1.07, False), (147.0 * 0.93, False),
])
def test_large_five_day_move_is_sent_from_inside_the_band(last, expected):
    # Bands wide enough that no band rule fires.
    assert _sent([147.0] + FLAT[:4] + [last], bb_upper=220.0, bb_lower=80.0) is expected


def test_five_day_move_needs_six_bars_and_ignores_older_moves():
    wide = dict(bb_upper=220.0, bb_lower=80.0)
    assert _sent([130.0, 147.0, 147.0, 147.0, 147.0], **wide) is False
    assert _sent([100.0] + [147.0] * 6, **wide) is False


def test_five_day_move_works_without_bands():
    assert _sent([100.0] * 5 + [120.0], bb_upper=None, bb_lower=None) is True
