"""Audit 2026-12, execution group (#1, #5, #7, #11, #32).

#1  protected SELL waits for the stop cancels to SETTLE before the live-qty
    re-read and the submit (Alpaca keeps shares held_for_orders until the
    cancel is terminal — 5/20 morning protected SELLs were rejected 40310000).
#5  adds to held names are dropped in the constructor (wash-trade reject vs
    the resting GTC stop-limit: 27/27 adds rejected since 2026-07-16).
#7  single-name BUY limit padded off the last trade (42% of entries were
    cancelled unfilled by the 15s protection wait).
#11 R/R is always gated at the executable (padded) price; the RM sees the
    executable R/R next to TA's.
#32 T-bill / sleeve funding sells converge before cash is re-read; freed is
    the actual fill; an unconverged T-bill sell reduces the sleeve's need.
"""
from __future__ import annotations

import logging
import time as _real_time

_ORIG_SLEEP = _real_time.sleep
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.execution.broker import AlpacaBroker
from src.models import (
    PortfolioDecision, Position, ReasoningChain, TargetPosition, TechAnalysisResult,
    TechReasoningChain, TradeDecision,
)
from src.pipeline import TradingPipeline
from src.pipeline_context import RunContext
from src.pipeline_stages import ExecutionStage
from src.portfolio_constructor import ConstructorConfig, PortfolioConstructor


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _order(status, filled_qty=0.0):
    return SimpleNamespace(status=status, filled_qty=filled_qty)


def _settle_broker(statuses_by_id):
    """MagicMock broker whose wait_for_cancels_settled is the REAL method,
    polling a mock client that replays a per-id status script (the last
    entry repeats — e.g. a stop that stays pending_cancel forever)."""
    broker = MagicMock()
    broker._CANCEL_SETTLED_STATES = AlpacaBroker._CANCEL_SETTLED_STATES
    broker.wait_for_cancels_settled = types.MethodType(
        AlpacaBroker.wait_for_cancels_settled, broker,
    )
    scripts = {k: list(v) for k, v in statuses_by_id.items()}

    def _get(oid):
        script = scripts[oid]
        item = script.pop(0) if len(script) > 1 else script[0]
        broker.events.append(("poll", oid, item.status))
        return item

    broker.events = []
    broker.client.get_order_by_id.side_effect = _get
    return broker


@pytest.fixture
def fast_sleep(monkeypatch):
    monkeypatch.setattr("src.execution.broker.time.sleep",
                        lambda s: _ORIG_SLEEP(0.001))


SPEC = {"id": "stop-1", "qty": 17.0, "stop_price": 90.0, "limit_price": 87.3}


def _protected_pipeline(broker, live_qty=17.0):
    p = TradingPipeline.__new__(TradingPipeline)
    p.broker = broker
    p.db = MagicMock()
    p.db.insert_pending_protection_restore.return_value = 7
    broker.snapshot_protective_stops.return_value = (True, [dict(SPEC)])
    broker.cancel_snapshotted_stops.return_value = True
    broker.get_position_qty.side_effect = (
        lambda sym: broker.events.append(("reread", sym)) or float(live_qty)
    )
    broker.submit_order.side_effect = (
        lambda **kw: broker.events.append(("submit", kw["qty"]))
        or {"id": "sell-1", "status": "accepted"}
    )
    broker._restore_stop_orders.return_value = (1, [])
    return p


def _sell(p, qty=17.0):
    return p._submit_protected_sell(
        symbol="GME", qty=qty, limit_price=95.0, reference_price=96.0,
        position_qty_before_sell=17.0, label="PARTIAL_SELL",
    )


# ---------------------------------------------------------------------------
# #1 broker.wait_for_cancels_settled
# ---------------------------------------------------------------------------

def test_wait_for_cancels_settled_polls_through_pending_cancel(fast_sleep):
    broker = _settle_broker({"s1": [_order("pending_cancel")] * 3 + [_order("canceled")]})
    settled, outcomes = broker.wait_for_cancels_settled("GME", ["s1"], timeout_seconds=5)
    assert settled is True
    assert outcomes == {"s1": {"status": "canceled", "filled_qty": 0.0}}
    assert broker.client.get_order_by_id.call_count == 4


def test_wait_for_cancels_settled_times_out_when_still_pending(fast_sleep):
    broker = _settle_broker({"s1": [_order("pending_cancel")]})
    settled, outcomes = broker.wait_for_cancels_settled("GME", ["s1"], timeout_seconds=0.05)
    assert settled is False and outcomes == {}


def test_wait_for_cancels_settled_poll_error_never_fails_open(fast_sleep):
    broker = MagicMock()
    broker._CANCEL_SETTLED_STATES = AlpacaBroker._CANCEL_SETTLED_STATES
    broker.client.get_order_by_id.side_effect = RuntimeError("500")
    settled, _ = AlpacaBroker.wait_for_cancels_settled(
        broker, "GME", ["s1"], timeout_seconds=0.03,
    )
    assert settled is False


def test_wait_for_cancels_settled_reports_stop_fill(fast_sleep):
    broker = _settle_broker({"s1": [_order("pending_cancel"), _order("filled", 17)]})
    settled, outcomes = broker.wait_for_cancels_settled("GME", ["s1"], timeout_seconds=5)
    assert settled and outcomes["s1"] == {"status": "filled", "filled_qty": 17.0}


# ---------------------------------------------------------------------------
# #1 pipeline._submit_protected_sell
# ---------------------------------------------------------------------------

def test_protected_sell_waits_for_settle_before_reread_and_submit(fast_sleep):
    broker = _settle_broker({"stop-1": [_order("pending_cancel")] * 3 + [_order("canceled")]})
    p = _protected_pipeline(broker)
    out = _sell(p)
    assert out is not None
    kinds = [e[0] for e in broker.events]
    assert kinds == ["poll", "poll", "poll", "poll", "reread", "submit"]
    assert out[1]["specs"] == [SPEC]
    broker._restore_stop_orders.assert_not_called()


def test_protected_sell_timeout_does_not_submit_or_restore_and_keeps_wal(fast_sleep, caplog):
    broker = _settle_broker({"stop-1": [_order("pending_cancel")]})
    p = _protected_pipeline(broker)
    p._STOP_CANCEL_SETTLE_TIMEOUT_S = 0.05
    with caplog.at_level(logging.ERROR):
        assert _sell(p) is None
    broker.submit_order.assert_not_called()
    broker.get_position_qty.assert_not_called()
    broker._restore_stop_orders.assert_not_called()
    p.db.delete_pending_protection_restore.assert_not_called()   # drain restores it
    assert any("pending_cancel" in r.getMessage() for r in caplog.records
               if r.levelno >= logging.ERROR)


def test_timeout_rewrites_wal_row_when_write_ahead_insert_had_failed(fast_sleep):
    broker = _settle_broker({"stop-1": [_order("pending_cancel")]})
    p = _protected_pipeline(broker)
    p._STOP_CANCEL_SETTLE_TIMEOUT_S = 0.05
    p.db.insert_pending_protection_restore.side_effect = [RuntimeError("locked"), 9]
    assert _sell(p) is None
    assert p.db.insert_pending_protection_restore.call_count == 2
    broker.submit_order.assert_not_called()


def test_stop_filled_while_pending_cancel_skips_sell_no_short(fast_sleep):
    """The stop triggered during pending_cancel and sold all 17 shares: the
    post-settle re-read sees 0 → no SELL (it would open a short)."""
    broker = _settle_broker({"stop-1": [_order("pending_cancel"), _order("filled", 17)]})
    p = _protected_pipeline(broker, live_qty=0.0)
    assert _sell(p) is None
    broker.submit_order.assert_not_called()
    p.db.delete_pending_protection_restore.assert_called_once_with(7)


def test_stop_partially_filled_while_pending_cancel_clamps_and_narrows_specs(fast_sleep):
    broker = _settle_broker({"stop-1": [_order("pending_cancel"), _order("canceled", 7)]})
    p = _protected_pipeline(broker, live_qty=10.0)
    out = _sell(p)
    assert out is not None
    assert broker.submit_order.call_args.kwargs["qty"] == 10.0
    order, prot = out
    assert prot["position_qty_before_sell"] == 10.0
    assert prot["specs"] == [{**SPEC, "qty": 10.0}]
    import json
    row_id, specs_json = p.db.update_pending_protection_restore_specs.call_args.args
    assert row_id == 7 and json.loads(specs_json) == [{**SPEC, "qty": 10.0}]


def test_full_stop_fill_with_failed_reread_does_not_sell_into_flat(fast_sleep):
    """Review of #1: the settle wait reports the stop SOLD all 17 shares, then
    the live re-read fails — falling back to the snapshot would SELL 17 into a
    flat position and open a short. Use snapshot − stop fills instead."""
    broker = _settle_broker({"stop-1": [_order("pending_cancel"), _order("filled", 17)]})
    p = _protected_pipeline(broker)
    broker.get_position_qty.side_effect = RuntimeError("502")
    assert _sell(p) is None
    broker.submit_order.assert_not_called()
    broker._restore_stop_orders.assert_not_called()
    # WAL row left for the drain to reconcile against the live position
    p.db.delete_pending_protection_restore.assert_not_called()


def test_partial_stop_fill_with_failed_reread_clamps_to_snapshot_minus_fill(fast_sleep):
    broker = _settle_broker({"stop-1": [_order("pending_cancel"), _order("canceled", 7)]})
    p = _protected_pipeline(broker)
    broker.get_position_qty.side_effect = lambda sym: None
    out = _sell(p)
    assert out is not None
    assert broker.submit_order.call_args.kwargs["qty"] == 10.0
    assert out[1]["position_qty_before_sell"] == 10.0
    assert out[1]["specs"] == [{**SPEC, "qty": 10.0}]
    p.db.update_pending_protection_restore.assert_called_once_with(
        7, position_qty_before_sell=10.0,
    )


def test_failed_reread_without_stop_fill_still_uses_snapshot(fast_sleep):
    broker = _settle_broker({"stop-1": [_order("canceled")]})
    p = _protected_pipeline(broker)
    broker.get_position_qty.side_effect = RuntimeError("502")
    out = _sell(p)
    assert out is not None
    assert broker.submit_order.call_args.kwargs["qty"] == 17.0


def test_rejected_sell_restores_only_after_settle_check(fast_sleep):
    broker = _settle_broker({"stop-1": [_order("pending_cancel"), _order("canceled")]})
    p = _protected_pipeline(broker)
    broker.submit_order.side_effect = (
        lambda **kw: broker.events.append(("submit", kw["qty"]))
        or {"id": "sell-1", "status": "rejected"}
    )
    broker._restore_stop_orders.side_effect = (
        lambda *a, **k: broker.events.append(("restore",)) or (1, [])
    )
    assert _sell(p) is None
    kinds = [e[0] for e in broker.events]
    # settle (2 polls) → re-read → submit (rejected) → settle re-check → restore
    assert kinds == ["poll", "poll", "reread", "submit", "poll", "restore"]
    broker._restore_stop_orders.assert_called_once_with(
        "GME", [SPEC], check_idempotency=False,
    )
    p.db.delete_pending_protection_restore.assert_not_called()


def test_rejected_sell_skips_inline_restore_when_cancels_unsettled():
    broker = MagicMock()
    p = _protected_pipeline(broker)
    broker.events = []
    broker.submit_order.side_effect = None
    broker.submit_order.return_value = {"id": "sell-1", "status": "rejected"}
    p._settle_stop_cancels = MagicMock(side_effect=[(True, [SPEC], 0.0), (False, [SPEC], 0.0)])
    assert _sell(p) is None
    broker._restore_stop_orders.assert_not_called()


def test_submit_raise_restores_after_settle(fast_sleep):
    broker = _settle_broker({"stop-1": [_order("canceled")]})
    p = _protected_pipeline(broker)
    broker.submit_order.side_effect = RuntimeError("boom")
    assert _sell(p) is None
    broker._restore_stop_orders.assert_called_once()


# ---------------------------------------------------------------------------
# #5 adds disabled
# ---------------------------------------------------------------------------

def _tech(symbol="NVDA", entry=100.0, stop=95.0, target=115.0):
    return TechAnalysisResult(
        symbol=symbol, rating="buy", entry_price=entry, stop_loss=stop,
        reference_target=target, reasoning="r",
        reasoning_chain=TechReasoningChain(trend="t", momentum="m", volatility="v",
                                           volume="vo", support_resistance="s"),
    )


def test_constructor_drops_add_on_held_symbol_and_keeps_hold(caplog):
    held = Position(symbol="NVDA", qty=60, avg_entry=90, current_price=100,
                    market_value=6_000, unrealized_pnl=600, sector="Technology")
    with caplog.at_level(logging.WARNING):
        out = PortfolioConstructor().construct_orders(
            targets=[TargetPosition(symbol="NVDA", target_weight_pct=8.5,
                                    conviction="high", thesis="winner")],
            positions=[held], analyses=[_tech()], total_value=100_000,
            price_map={"NVDA": 100.0},
        )
    assert [d.action for d in out] == ["HOLD"]
    assert any("add path disabled" in r.getMessage() and "wash trade" in r.getMessage()
               for r in caplog.records)


def test_constructor_new_entry_and_sliver_unaffected_by_add_disable():
    c = PortfolioConstructor()
    out = c.construct_orders(
        targets=[TargetPosition(symbol="NVDA", target_weight_pct=5.0,
                                conviction="medium", thesis="new")],
        positions=[], analyses=[_tech()], total_value=100_000, price_map={"NVDA": 100.0},
    )
    assert out[0].action == "BUY" and out[0].allocation_pct == 5.0
    assert ConstructorConfig().adds_enabled is False


def test_pm_prompt_says_adds_are_disabled():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "config/prompts/portfolio_manager.md").read_text()
    assert "Adds are currently disabled" in text
    assert "current_weight + 2.5 for an ADD" not in text
    assert "Every NEW position opens at a flat 5%" in text   # entries unchanged
    # Review: no residual teaching of adds outside Step 5 (worked example,
    # sizing-flag table, sleeve wording) — LLMs imitate worked examples.
    assert "add to 6.5%" not in text
    assert "+2.5pp adds" not in text
    assert "toe-hold you can add to" not in text
    assert text.count("adds are disabled") + text.count("Adds are currently disabled") >= 4


# ---------------------------------------------------------------------------
# #7 / #11 ExecutionStage BUY pricing + executable R/R gate
# ---------------------------------------------------------------------------

def _pm_rc():
    return ReasoningChain(macro_filter="x", news_check="x", earnings_check="x",
                          signal_conflicts="x", sizing_logic="x",
                          portfolio_balance="x", cash_target="x")


def _buy_stage(decision, *, market=100.0, pad=None):
    pipeline = MagicMock()
    if pad is not None:
        pipeline.config.trading.entry_limit_pad = pad
    pipeline.broker.get_latest_price.return_value = market
    pipeline.broker.submit_order.return_value = {"id": "buy-1", "status": "accepted",
                                                 "pending_stop_price": decision.stop_loss}
    pipeline._refresh_account_state.return_value = (
        {"cash": 50_000.0, "portfolio_value": 100_000.0}, [], {},
    )
    pipeline.risk_engine.check_daily_loss.return_value = None
    pipeline._order_accepted.return_value = True
    ctx = RunContext.start("morning")
    ctx.cash, ctx.total_value, ctx.last_equity = 50_000.0, 100_000.0, 100_000.0
    ctx.positions = []
    ctx.portfolio_decision = PortfolioDecision(
        reasoning_chain=_pm_rc(), decisions=[decision], portfolio_view="t",
    )
    ctx.symbols_bars = {}
    ExecutionStage(pipeline=pipeline).run(ctx)
    return pipeline


def _buy(entry=100.0, stop=95.0, target=115.0, alloc=5.0, **kw):
    return TradeDecision(action="BUY", symbol="NVDA", allocation_pct=alloc,
                         entry_price=entry, stop_loss=stop, take_profit=target,
                         reasoning="r", **kw)


def test_buy_limit_is_padded_off_last_trade_and_sized_from_it():
    p = _buy_stage(_buy())
    kw = p.broker.submit_order.call_args.kwargs
    assert kw["limit_price"] == 100.25
    assert kw["qty"] == int(5_000 / 100.25)
    # protection-first wait/cancel path unchanged
    p.broker.place_entry_protection.assert_called_once()
    assert p.broker.place_entry_protection.call_args.kwargs["order_id"] == "buy-1"


def test_buy_limit_pad_uses_entry_when_above_market_and_is_configurable():
    p = _buy_stage(_buy(entry=101.0))
    assert p.broker.submit_order.call_args.kwargs["limit_price"] == 101.25
    p2 = _buy_stage(_buy(), pad=0.001)
    assert p2.broker.submit_order.call_args.kwargs["limit_price"] == 100.1


def test_padded_limit_still_bound_by_5pct_deviation_guard():
    # entry 4.9% above market passes the entry guard, but the PADDED limit
    # (105.16) is >5% above market → skip.
    p = _buy_stage(_buy(entry=104.9, stop=95.0, target=130.0))
    p.broker.submit_order.assert_not_called()


def test_trading_config_entry_pad_default_and_bounds():
    from pydantic import ValidationError
    from src.config import TradingConfig
    sched = {"morning": "09:30", "midday": "13:00", "evening": "20:00"}
    cfg = TradingConfig(universe=["SPY"], lookback_days=10, schedule=sched)
    assert cfg.entry_limit_pad == 0.0025
    with pytest.raises(ValidationError):
        TradingConfig(universe=["SPY"], lookback_days=10, schedule=sched, entry_limit_pad=0.05)


def test_rr_gate_runs_even_when_execution_did_not_move_geometry(caplog):
    """JNJ 2026-11-16 shape: entry == market, TA's stop/target from the prior
    close give R/R 0.85 at the executable price → skip (used to execute
    because geometry_changed was False)."""
    d = _buy(entry=289.48, stop=276.0, target=301.0, rr_ta=1.56)
    with caplog.at_level(logging.WARNING):
        p = _buy_stage(d, market=289.48)
    p.broker.submit_order.assert_not_called()
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "R/R at executable price" in msg and "TA R/R 1.56" in msg


def test_rr_gate_uses_padded_price_and_passes_healthy_setup():
    # (115 - 100.25) / (100.25 - 95) = 2.81 → executes
    p = _buy_stage(_buy())
    p.broker.submit_order.assert_called_once()
    # borderline: R/R 1.21 at market 100 but 1.15 at the padded 100.25 → skip
    p2 = _buy_stage(_buy(stop=95.0, target=106.05))
    p2.broker.submit_order.assert_not_called()


def test_constructor_puts_executable_and_ta_rr_on_decision():
    analysis = _tech("JNJ", entry=285.75, stop=276.0, target=301.0)
    assert analysis.risk_reward == 1.56
    out = PortfolioConstructor().construct_orders(
        targets=[TargetPosition(symbol="JNJ", target_weight_pct=5.0,
                                conviction="medium", thesis="t")],
        positions=[], analyses=[analysis], total_value=100_000,
        price_map={"JNJ": 289.48},
    )
    d = out[0]
    assert d.action == "BUY" and d.entry_price == 289.48
    assert d.stop_loss == 276.0 and d.take_profit == 301.0   # never "repaired"
    # R/R at the PADDED limit execution will gate on: 289.48 × 1.0025 = 290.20
    # → (301 − 290.20) / (290.20 − 276) = 0.76 (0.85 unpadded).
    assert d.rr_executable == 0.76 and d.rr_ta == 1.56
    unpadded = PortfolioConstructor(ConstructorConfig(entry_limit_pad=0.0)).construct_orders(
        targets=[TargetPosition(symbol="JNJ", target_weight_pct=5.0,
                                conviction="medium", thesis="t")],
        positions=[], analyses=[analysis], total_value=100_000,
        price_map={"JNJ": 289.48},
    )[0]
    assert unpadded.rr_executable == 0.85


def _construct_one(analysis, price_map, cfg=None):
    return PortfolioConstructor(cfg).construct_orders(
        targets=[TargetPosition(symbol=analysis.symbol, target_weight_pct=5.0,
                                conviction="medium", thesis="t")],
        positions=[], analyses=[analysis], total_value=100_000, price_map=price_map,
    )


def test_constructor_rr_matches_execution_gate_number():
    """Review of #11: the RM must see the R/R the execution gate computes
    (padded limit), not the unpadded market — 1.21 shown vs 1.15 gated."""
    analysis = _tech("NVDA", entry=100.0, stop=95.0, target=106.30)
    d = _construct_one(analysis, {"NVDA": 100.0})[0]
    # (106.30 − 100.25) / (100.25 − 95) = 1.152…
    assert d.rr_executable == 1.15
    p = _buy_stage(d, market=100.0)      # same number → skipped by the 1.2 floor
    p.broker.submit_order.assert_not_called()


def test_constructor_rr_none_when_priced_from_ta_entry_fallback():
    d = _construct_one(_tech("NVDA", entry=100.0, stop=95.0, target=115.0), {})[0]
    assert d.action == "BUY" and d.entry_price == 100.0
    assert d.rr_executable is None      # TA's entry is not an executable price


def test_constructor_drops_buy_when_price_gapped_past_ta_target(caplog):
    """Review of #11 (probe: TA entry 100 / stop 98 / target 103): at market
    103.5 a fresh 2R target (114.5) used to be synthesized → R/R 2.00 passed
    the gate a smaller gap (102.5 → R/R 0.11) failed. A spent setup is
    dropped, never repaired by moving the target."""
    analysis = _tech("NVDA", entry=100.0, stop=98.0, target=103.0)
    with caplog.at_level(logging.WARNING):
        out = _construct_one(analysis, {"NVDA": 103.5})
    assert out == []
    assert any("already reached TA's target" in r.getMessage() for r in caplog.records)
    # at exactly the target, same
    assert _construct_one(analysis, {"NVDA": 103.0}) == []
    # smaller gap: TA's target kept, execution gate rejects it
    d = _construct_one(analysis, {"NVDA": 102.5})[0]
    assert d.take_profit == 103.0 and d.rr_executable < 1.2
    _buy_stage(d, market=102.5).broker.submit_order.assert_not_called()


def test_constructor_still_synthesizes_target_when_ta_gave_none():
    analysis = _tech("NVDA", entry=100.0, stop=95.0, target=None)
    d = _construct_one(analysis, {"NVDA": 100.0})[0]
    assert d.action == "BUY" and d.take_profit == 110.0   # 2× the 5% stop gap


def test_constructor_pad_default_matches_execution_default():
    from src.pipeline_stages import _DEFAULT_ENTRY_LIMIT_PAD
    from src.config import TradingConfig
    assert ConstructorConfig().entry_limit_pad == _DEFAULT_ENTRY_LIMIT_PAD
    assert TradingConfig.model_fields["entry_limit_pad"].default == _DEFAULT_ENTRY_LIMIT_PAD


def test_risk_manager_trade_line_shows_executable_vs_ta_rr():
    from src.agents.risk_manager import RiskManagerAgent
    agent = RiskManagerAgent.__new__(RiskManagerAgent)
    d = _buy(entry=289.48, stop=276.0, target=301.0, rr_executable=0.85, rr_ta=1.56)
    sell = TradeDecision(action="SELL", symbol="GME", allocation_pct=50,
                         entry_price=0, stop_loss=0, take_profit=0, reasoning="trim")
    msg = agent.build_user_message(
        portfolio_decision=PortfolioDecision(reasoning_chain=_pm_rc(),
                                             decisions=[d, sell], portfolio_view="v"),
        positions=[], macro_summary={}, rule_violations=[],
    )
    assert "R/R 0.85 (executable) vs TA 1.56" in msg
    sell_line = next(line for line in msg.splitlines() if "SELL GME" in line)
    assert "(executable)" not in sell_line


# ---------------------------------------------------------------------------
# #32 funding sells converge before cash is read
# ---------------------------------------------------------------------------

from src.config import CashSweepConfig, CoreBetaConfig, RiskConfig  # noqa: E402
from src.execution.cash_sweep import (  # noqa: E402
    FUNDING_SELL_WAIT_S, CashSweeper, settle_funding_sell,
)
from src.execution.core_beta import CoreBetaSleeve  # noqa: E402

SGOV = Position(symbol="SGOV", qty=200, avg_entry=100.5, current_price=100.6,
                market_value=20_120, unrealized_pnl=20, sector="Unknown")
SPY = Position(symbol="SPY", qty=100, avg_entry=500, current_price=520,
               market_value=52_000, unrealized_pnl=2_000, sector="Unknown")
NVDA = Position(symbol="NVDA", qty=10, avg_entry=900, current_price=950,
                market_value=9_500, unrealized_pnl=500, sector="Technology")


def _vehicle_pipeline():
    p = TradingPipeline.__new__(TradingPipeline)
    p.config = SimpleNamespace(
        core_beta=CoreBetaConfig(enabled=True, symbol="SPY"),
        cash_sweep=CashSweepConfig(enabled=True, symbol="SGOV", reserve_pct=1.0,
                                   min_order_usd=500),
        risk=RiskConfig(max_position_pct=20, max_total_position_pct=90,
                        max_daily_loss_pct=3, max_sector_pct=40,
                        require_stop_loss=True, allow_margin=False),
    )
    p.broker = MagicMock()
    p.db = MagicMock()
    p.cash_sweeper = CashSweeper(pipeline=p)
    p.core_beta_sleeve = CoreBetaSleeve(pipeline=p)
    p._submit_protected_sell = MagicMock(return_value=(
        {"id": "sell-1", "status": "accepted"}, {"order_id": "sell-1"},
    ))
    p._finalize_pending_protections = MagicMock()
    p.broker.get_account.return_value = {"cash": 1_000.0, "portfolio_value": 100_000.0}
    p.broker.get_positions.return_value = [SGOV, NVDA]
    return p


def _vctx(positions, cash):
    ctx = RunContext(run_id="run-x", session="morning")
    ctx.positions, ctx.cash, ctx.total_value, ctx.last_equity = positions, cash, 100_000.0, 100_000.0
    return ctx


def test_settle_funding_sell_counts_actual_fill():
    p = _vehicle_pipeline()
    p.broker.wait_for_order_terminal.return_value = "filled"
    p.broker.get_order_fill_info.return_value = {
        "status": "filled", "filled_qty": 50.0, "filled_avg_price": 100.54}
    freed, pending = settle_funding_sell(p, order_id="o", symbol="SGOV", qty=50,
                                         est_price=100.6, limit_price=100.5, context="t")
    assert freed == pytest.approx(50 * 100.54) and pending == 0.0
    p.broker.wait_for_order_terminal.assert_called_once_with("o", timeout_seconds=FUNDING_SELL_WAIT_S)


def test_sweep_fund_buys_non_terminal_reports_pending_not_freed():
    """2026-10-15: the SGOV sell filled at 38s, after the 15s wait; fund_buys
    claimed ~$5.7k freed while cash had not moved."""
    p = _vehicle_pipeline()
    p.broker.wait_for_order_terminal.return_value = "new"
    p.broker.get_order_fill_info.return_value = {
        "status": "new", "filled_qty": 0.0, "filled_avg_price": 0.0}
    ctx = _vctx([SGOV, NVDA], 1_000.0)
    freed = p.cash_sweeper.fund_buys(ctx, 5_000.0)
    qty = p._submit_protected_sell.call_args.kwargs["qty"]
    limit = p._submit_protected_sell.call_args.kwargs["limit_price"]
    assert freed == 0.0
    assert p.cash_sweeper.last_funding_pending == pytest.approx(qty * limit)
    p.broker.wait_for_order_terminal.assert_called_once_with("sell-1", timeout_seconds=FUNDING_SELL_WAIT_S)
    assert p._finalize_pending_protections.call_args.kwargs["wait"] is False
    assert ctx.cash == 1_000.0          # broker truth, no invented cash


def test_sweep_fund_buys_partial_fill_counts_filled_part_and_pending_rest():
    p = _vehicle_pipeline()
    p.broker.wait_for_order_terminal.return_value = "partially_filled"
    p.broker.get_order_fill_info.return_value = {
        "status": "partially_filled", "filled_qty": 20.0, "filled_avg_price": 100.5}
    freed = p.cash_sweeper.fund_buys(_vctx([SGOV, NVDA], 1_000.0), 5_000.0)
    qty = p._submit_protected_sell.call_args.kwargs["qty"]
    limit = p._submit_protected_sell.call_args.kwargs["limit_price"]
    assert freed == pytest.approx(20 * 100.5)
    assert p.cash_sweeper.last_funding_pending == pytest.approx((qty - 20) * limit)


def test_core_fund_buys_does_not_sell_sleeve_for_cash_tbills_already_cover():
    p = _vehicle_pipeline()
    ctx = _vctx([SPY, NVDA], 1_000.0)
    # need = 5,000 + 50 − 1,000 = 4,050; open SGOV sell ≈ 5,725 pending
    assert p.core_beta_sleeve.fund_buys(ctx, 5_000.0, pending_proceeds=5_725.0) == 0.0
    p._submit_protected_sell.assert_not_called()
    assert getattr(p.core_beta_sleeve, "_funding_run_id", None) is None


def test_core_fund_buys_sells_only_the_remaining_shortfall_from_actual_fill():
    p = _vehicle_pipeline()
    p._submit_protected_sell.return_value = ({"id": "s1", "status": "accepted"}, {"order_id": "s1"})
    p.broker.wait_for_order_terminal.return_value = "filled"
    p.broker.get_order_fill_info.return_value = {
        "status": "filled", "filled_qty": 18.0, "filled_avg_price": 519.0}
    ctx = _vctx([SPY, NVDA], 1_000.0)
    freed = p.core_beta_sleeve.fund_buys(ctx, 15_000.0, pending_proceeds=5_000.0)
    # need = 15,000 + 150 − 1,000 − 5,000 = 9,150 → ceil(9150/520) = 18 sh
    assert p._submit_protected_sell.call_args.kwargs["qty"] == 18
    assert freed == pytest.approx(18 * 519.0)
    p.broker.wait_for_order_terminal.assert_called_once_with("s1", timeout_seconds=FUNDING_SELL_WAIT_S)


def test_execution_stage_hands_unconverged_sweep_proceeds_to_core_beta():
    pipeline = MagicMock()
    sweeper = CashSweeper(pipeline=pipeline)
    core = CoreBetaSleeve(pipeline=pipeline)

    def _sweep_fund(ctx, planned):
        sweeper.last_funding_pending = 5_725.0
        return 0.0

    sweeper.fund_buys = _sweep_fund
    core.fund_buys = MagicMock(return_value=0.0)
    pipeline._sweeper = lambda: sweeper
    pipeline._core_beta = lambda: core
    pipeline.broker.get_latest_price.return_value = 100.0
    pipeline.broker.submit_order.return_value = {"id": "b", "status": "accepted"}
    pipeline._refresh_account_state.return_value = (
        {"cash": 50_000.0, "portfolio_value": 100_000.0}, [], {},
    )
    pipeline.risk_engine.check_daily_loss.return_value = None
    pipeline._order_accepted.return_value = True
    ctx = RunContext.start("morning")
    ctx.cash, ctx.total_value, ctx.last_equity = 50_000.0, 100_000.0, 100_000.0
    ctx.positions = []
    ctx.portfolio_decision = PortfolioDecision(
        reasoning_chain=_pm_rc(), decisions=[_buy()], portfolio_view="t",
    )
    ctx.symbols_bars = {}
    ExecutionStage(pipeline=pipeline).run(ctx)
    assert core.fund_buys.call_args.kwargs["pending_proceeds"] == 5_725.0
