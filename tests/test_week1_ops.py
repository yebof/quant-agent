"""Week-1 follow-up fixes, ops group (2026-12-22)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.execution.cash_sweep import CashSweeper
from src.models import PortfolioDecision, Position, ReasoningChain, TradeDecision
from src.pipeline_context import RunContext
from src.pipeline_stages import ExecutionStage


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
