"""Week-1 follow-up fixes, ops group (2026-12-22)."""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.execution.cash_sweep import CashSweeper
from src.models import PortfolioDecision, Position, ReasoningChain, TradeDecision
from src.pipeline import TradingPipeline
from src.pipeline_context import RunContext
from src.pipeline_stages import ExecutionStage
from src.trading_calendar import ET


# ---------------------------------------------------------------------------
# (1) funding-sell wait
# ---------------------------------------------------------------------------

def _pm_rc():
    return ReasoningChain(**{k: "x" for k, f in ReasoningChain.model_fields.items()
                             if f.is_required()})


def test_funding_sell_wait_covers_the_slowest_observed_fill():
    """2026-12-21: the SGOV sell took 101s from creation to fill; the code
    stopped waiting at 45s and skipped the dependent buy."""
    from src.execution.cash_sweep import FUNDING_SELL_WAIT_S
    assert 101.0 < FUNDING_SELL_WAIT_S <= 150.0


def _funded_buy_stage(monkeypatch, *, wait_s, live):
    """ExecutionStage on a name whose price_map entry (100.0) comes from the
    broker positions read BEFORE the funding wait; `live` is the quote after."""
    import src.pipeline_stages as ps
    clock = {"t": 1_000.0}
    monkeypatch.setattr(ps.time, "monotonic", lambda: clock["t"])
    pipeline = MagicMock()
    sweeper = CashSweeper(pipeline=pipeline)

    def _fund(ctx, planned):
        clock["t"] += wait_s
        return 0.0

    sweeper.fund_buys = _fund
    pipeline._sweeper = lambda: sweeper
    pipeline._core_beta = lambda: None
    pipeline.broker.get_latest_price.return_value = live
    pipeline.broker.submit_order.return_value = {"id": "b", "status": "accepted"}
    pipeline._refresh_account_state.return_value = (
        {"cash": 50_000.0, "portfolio_value": 100_000.0}, [], {"NVDA": 100.0},
    )
    pipeline.risk_engine.check_daily_loss.return_value = None
    pipeline._order_accepted.return_value = True
    ctx = RunContext.start("morning")
    ctx.cash, ctx.total_value, ctx.last_equity = 50_000.0, 100_000.0, 100_000.0
    ctx.positions = []
    ctx.portfolio_decision = PortfolioDecision(
        reasoning_chain=_pm_rc(), portfolio_view="t",
        decisions=[TradeDecision(action="BUY", symbol="NVDA", allocation_pct=5.0,
                                 entry_price=100.0, stop_loss=95.0,
                                 take_profit=115.0, reasoning="r")],
    )
    ctx.symbols_bars = {}
    ExecutionStage(pipeline=pipeline).run(ctx)
    return pipeline.broker.submit_order.call_args.kwargs


def test_long_funding_wait_refreshes_buy_prices(monkeypatch):
    kw = _funded_buy_stage(monkeypatch, wait_s=101.0, live=101.0)
    assert kw["reference_price"] == 101.0
    assert kw["limit_price"] == 101.25


def test_short_funding_wait_keeps_the_fresh_price_map(monkeypatch):
    kw = _funded_buy_stage(monkeypatch, wait_s=5.0, live=101.0)
    assert kw["reference_price"] == 100.0


@pytest.mark.parametrize("live", [None, 0.0])
def test_long_funding_wait_keeps_old_price_when_quote_unavailable(monkeypatch, live):
    kw = _funded_buy_stage(monkeypatch, wait_s=101.0, live=live)
    assert kw["reference_price"] == 100.0


# ---------------------------------------------------------------------------
# (2) intra_check stands down after an early close
# ---------------------------------------------------------------------------

HALF_DAY_CLOSE = datetime(2026, 12, 24, 13, 0, tzinfo=ET)


def _intra_pipeline(monkeypatch, *, now, session_close):
    """Account 5% below last close: the breaker fires whenever it is reached."""
    p = TradingPipeline.__new__(TradingPipeline)
    p.broker = MagicMock()
    p.db = MagicMock()
    p.risk_engine = MagicMock()
    p.risk_engine.check_daily_loss.return_value = SimpleNamespace(message="-5%")
    p.broker.is_trading_day.return_value = True
    if isinstance(session_close, Exception):
        p.broker.get_session_close.side_effect = session_close
    else:
        p.broker.get_session_close.return_value = session_close
    p.broker.get_account.return_value = {
        "cash": 0.0, "portfolio_value": 95_000.0, "last_equity": 100_000.0}
    p.broker.get_positions.return_value = [Position(
        symbol="NVDA", qty=10, avg_entry=100, current_price=95,
        market_value=950, unrealized_pnl=-50, sector="Technology")]
    p.db.has_pending_action_for_symbol.return_value = False
    for m in ("_drain_pending_protection_restores", "_reconcile_stop_coverage",
              "_reconcile_orphan_pending_submits", "_reconcile_fills",
              "_finalize_pending_protections"):
        setattr(p, m, MagicMock())
    p._submit_protected_sell = MagicMock(return_value=({"id": "s"}, {"order_id": "s"}))
    monkeypatch.setattr("src.pipeline.et_now", lambda: now)
    return p


@pytest.mark.parametrize("now", [
    HALF_DAY_CLOSE, HALF_DAY_CLOSE.replace(hour=15, minute=30),
])
def test_intra_check_stands_down_after_early_close(monkeypatch, now):
    p = _intra_pipeline(monkeypatch, now=now, session_close=HALF_DAY_CLOSE)
    r = p.run_intra_check()
    assert r["status"] == "early_close"
    p._submit_protected_sell.assert_not_called()
    p.broker.cancel_open_entry_orders.assert_not_called()
    # the protection upkeep still ran on this tick
    p._drain_pending_protection_restores.assert_called_once()
    p._reconcile_stop_coverage.assert_called_once()
    p._reconcile_orphan_pending_submits.assert_called_once()


@pytest.mark.parametrize("now,session_close", [
    (HALF_DAY_CLOSE.replace(hour=12, minute=59), HALF_DAY_CLOSE),   # still open
    (HALF_DAY_CLOSE.replace(hour=14), None),                        # lookup failed
    (HALF_DAY_CLOSE.replace(hour=14), RuntimeError("calendar 500")),
    (HALF_DAY_CLOSE.replace(hour=14), "13:00"),                     # unusable value
])
def test_intra_breaker_stays_armed_when_open_or_calendar_unknown(
        monkeypatch, now, session_close):
    p = _intra_pipeline(monkeypatch, now=now, session_close=session_close)
    r = p.run_intra_check()
    assert r["status"] == "emergency_sold"
    p._submit_protected_sell.assert_called_once()


def test_intra_early_close_is_silent_but_midday_early_close_is_not():
    from src.notifier import format_session_result
    result = {"status": "early_close", "run_id": "intra_check-x"}
    assert format_session_result("intra_check", result, 1.0) is None
    assert format_session_result("midday", {**result, "orders": []}, 1.0) is not None
