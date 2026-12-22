"""Cash-sweep vehicle change SGOV → BOXX (2026-12-22).

Alpaca paper credited 1 of the 5 SGOV distributions due, so the sweep earned
~0%. BOXX accumulates in price. The holding is moved by the bookends:
`cash_sweep.legacy_symbols` stays rule-managed cash everywhere, is sold first,
and only broker-confirmed cash is parked into the new vehicle.

The FakeBroker below is seeded like production (780 SGOV + 36 SPY + $1,307)
and runs on a fake clock, so waits are measured rather than slept.
"""
import itertools
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.config import CashSweepConfig, CoreBetaConfig, RiskConfig, load_config
from src.execution.cash_sweep import FUNDING_SELL_WAIT_S, CashSweeper
from src.execution.core_beta import CoreBetaSleeve
from src.models import Position, PortfolioDecision, ReasoningChain, TradeDecision
from src.pipeline import TradingPipeline
from src.pipeline_context import RunContext, _utcnow_naive
from src.pipeline_stages import ExecutionStage
from src.risk.rules import RiskRuleEngine
from src.storage.db import Database

ROOT = Path(__file__).resolve().parent.parent
PRICES = {"SGOV": 100.31, "BOXX": 119.53, "SPY": 726.28, "KO": 70.0}
_OPEN = ("new", "partially_filled")


class FakeBroker:
    """Cash/position/order book on a fake clock.

    `fills[(symbol, side)]`: "instant" (default) | ("delay", seconds) |
    ("partial", fraction) | "never" | "reject".
    """

    def __init__(self, positions, cash, fills=None):
        self.now = 0.0
        self.cash = float(cash)
        self.pos = {s: float(q) for s, q in positions.items()}
        self.prices = dict(PRICES)
        self.fills = dict(fills or {})
        self.orders: dict[str, dict] = {}
        self._ids = itertools.count(1)
        self.last_equity = self.equity()
        self.min_cash = self.cash
        self.client = SimpleNamespace(cancel_order_by_id=self._cancel)

    # --- fake mechanics ---
    def equity(self):
        return self.cash + sum(q * self.prices[s] for s, q in self.pos.items())

    def _fill(self, o, upto):
        qty = upto - o["filled_qty"]
        if qty <= 0:
            return
        sign = 1 if o["side"] == "buy" else -1
        self.pos[o["symbol"]] = self.pos.get(o["symbol"], 0.0) + sign * qty
        assert self.pos[o["symbol"]] >= -1e-9, "opened a short"
        if self.pos[o["symbol"]] <= 1e-9:
            del self.pos[o["symbol"]]
        self.cash -= sign * qty * self.prices[o["symbol"]]
        self.min_cash = min(self.min_cash, self.cash)
        o["filled_qty"] = upto
        o["status"] = "filled" if upto >= o["qty"] else "partially_filled"

    def _settle(self):
        for o in self.orders.values():
            if o["status"] not in _OPEN:
                continue
            rule = o["rule"]
            if rule == "instant":
                self._fill(o, o["qty"])
            elif rule[0] == "delay" and self.now >= o["t"] + rule[1]:
                self._fill(o, o["qty"])
            elif rule[0] == "partial":
                self._fill(o, float(int(o["qty"] * rule[1])))

    def _cancel(self, oid):
        self._settle()
        if self.orders[oid]["status"] in _OPEN:
            self.orders[oid]["status"] = "canceled"

    def end_of_day(self):
        self._settle()
        for o in self.orders.values():
            if o["status"] in _OPEN:
                o["status"] = "expired"
        self.last_equity = self.equity()

    def working(self, side=None):
        self._settle()
        return [o for o in self.orders.values()
                if o["status"] in _OPEN and side in (None, o["side"])]

    def log(self, symbol=None, side=None):
        return [o for o in self.orders.values()
                if symbol in (None, o["symbol"]) and side in (None, o["side"])]

    # --- broker API ---
    def submit_order(self, symbol, qty, side, limit_price=None, stop_loss_price=None,
                     take_profit_price=None, reference_price=None):
        self._settle()
        if side == "sell":
            held = sum(o["qty"] - o["filled_qty"] for o in self.working("sell")
                       if o["symbol"] == symbol)
            if qty > self.pos.get(symbol, 0.0) - held + 1e-9:
                raise RuntimeError("40310000 insufficient qty available")
        rule = self.fills.get((symbol, side), "instant")
        if rule == "reject":
            return {"id": None, "status": "rejected", "symbol": symbol}
        oid = f"o{next(self._ids)}"
        self.orders[oid] = dict(id=oid, symbol=symbol, side=side, qty=float(qty), t=self.now,
                                filled_qty=0.0, status="new", rule=rule, limit=limit_price)
        self._settle()
        return {"id": oid, "status": "accepted", "symbol": symbol, "qty": qty, "side": side}

    def wait_for_order_terminal(self, oid, timeout_seconds=15.0, poll_interval=1.0):
        deadline = self.now + timeout_seconds
        while True:
            self._settle()
            if self.orders[oid]["status"] not in _OPEN or self.now >= deadline:
                return self.orders[oid]["status"]
            self.now += poll_interval

    def get_order_fill_info(self, oid):
        self._settle()
        o = self.orders[oid]
        return {"status": o["status"], "filled_qty": o["filled_qty"],
                "filled_avg_price": self.prices[o["symbol"]] if o["filled_qty"] else 0.0,
                "filled_at": None}

    def list_recent_orders(self, symbol, side, after):
        self._settle()
        return [{k: o[k] for k in ("id", "symbol", "side", "qty", "status")}
                for o in self.log(symbol, side)]

    def open_buy_notional(self):
        return sum((o["qty"] - o["filled_qty"]) * o["limit"] for o in self.working("buy"))

    def get_account(self):
        self._settle()
        return {"cash": self.cash, "portfolio_value": self.equity(),
                "last_equity": self.last_equity}

    def get_positions(self):
        self._settle()
        return [Position(symbol=s, qty=q, avg_entry=self.prices[s], current_price=self.prices[s],
                         market_value=q * self.prices[s], unrealized_pnl=0.0, sector="Unknown")
                for s, q in self.pos.items()]

    def get_position_qty(self, symbol):
        self._settle()
        return self.pos.get(symbol, 0.0)

    def get_latest_price(self, symbol):
        return self.prices.get(symbol)

    def cancel_open_entry_orders(self, symbol=None):
        hits = [o for o in self.working("buy") if symbol in (None, o["symbol"])]
        for o in hits:
            self._cancel(o["id"])
        return len(hits)

    def snapshot_protective_stops(self, symbol):
        return True, []

    def place_entry_protection(self, symbol, order_id, stop_price, *, requested_qty=None):
        if self.wait_for_order_terminal(order_id) in _OPEN:
            self._cancel(order_id)
        return None


def _snap(regime="transitional", target=55.0):
    today = date.today()
    return [{"date": (today - timedelta(days=i)).isoformat(), "regime": regime,
             "position_guidance": {"target_invested_pct": target}} for i in (0, 1)]


@pytest.fixture
def make(tmp_path, monkeypatch):
    def _make(fills=None, positions=None, cash=1_307.0, regime="transitional"):
        p = TradingPipeline.__new__(TradingPipeline)
        p.config = SimpleNamespace(
            cash_sweep=CashSweepConfig(enabled=True, symbol="BOXX", legacy_symbols=["SGOV"]),
            core_beta=CoreBetaConfig(enabled=True, symbol="SPY"),
            risk=RiskConfig(max_position_pct=20, max_total_position_pct=90,
                            max_daily_loss_pct=3, max_sector_pct=40,
                            require_stop_loss=True, allow_margin=False),
            trading=SimpleNamespace(entry_limit_pad=0.0025),
        )
        p.broker = FakeBroker(positions or {"SGOV": 780, "SPY": 36}, cash, fills)
        monkeypatch.setattr("time.monotonic", lambda: p.broker.now)
        p.db = Database(str(tmp_path / "t.db"))
        p.db.initialize()
        p.cash_sweeper = CashSweeper(pipeline=p)
        p.core_beta_sleeve = CoreBetaSleeve(pipeline=p)
        p.core_beta_sleeve._pipeline_today = lambda: date.today()
        p.risk_engine = RiskRuleEngine(p.config.risk)
        p.macro_store = MagicMock()
        snaps = _snap(regime)
        p.macro_store.load_last_state.return_value = snaps[0]
        p.macro_store.load_history.return_value = list(reversed(snaps))
        p._compute_recent_performance = lambda eq: {"in_drawdown": False}
        p._session_close_or_none = lambda: None
        return p
    return _make


def _ctx(p, session="morning"):
    ctx = RunContext.start(session)
    acct = p.broker.get_account()
    ctx.positions = p.broker.get_positions()
    ctx.cash, ctx.total_value = acct["cash"], acct["portfolio_value"]
    ctx.last_equity = acct["last_equity"]
    return ctx


def _session(p, session="morning", buys=()):
    """ExecutionStage (when there are BUYs) + bookends, as run_morning does."""
    ctx = _ctx(p, session)
    if buys:
        chain = ReasoningChain(**{k: "x" for k, f in ReasoningChain.model_fields.items()
                                  if f.is_required()})
        ctx.portfolio_decision = PortfolioDecision(
            reasoning_chain=chain, portfolio_view="t", decisions=list(buys))
        ctx.symbols_bars = {}
        ExecutionStage(pipeline=p).run(ctx)
    orders = p._run_session_bookends(ctx, context=session)
    p._reconcile_fills()
    assert p.broker.min_cash >= 0, "spent unconfirmed cash"
    return orders


def _buy_ko(alloc=5.0):
    return TradeDecision(action="BUY", symbol="KO", allocation_pct=alloc, entry_price=70.0,
                         stop_loss=66.0, take_profit=80.0, reasoning="t")


# ---------- config + registration ----------

def test_production_config_uses_boxx_with_sgov_legacy(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "ALPACA_API_KEY",
              "ALPACA_SECRET_KEY", "FRED_API_KEY"):
        monkeypatch.setenv(k, "x")
    cfg = load_config(ROOT / "config/settings.yaml").cash_sweep
    assert cfg.symbol == "BOXX" and cfg.legacy_symbols == ["SGOV"]


def test_legacy_symbols_normalised_and_never_contain_the_vehicle():
    cfg = CashSweepConfig(symbol="boxx", legacy_symbols=[" sgov ", "BOXX", "SGOV", ""])
    assert cfg.legacy_symbols == ["SGOV"]


def test_both_vehicles_registered_where_symbols_are_special_cased():
    from src.data.earnings import ETFS
    from src.execution.broker import _ETF_SECTORS
    from src.notifier import _SWEEP_SYMBOLS
    for sym in ("SGOV", "BOXX"):
        assert sym in ETFS and _ETF_SECTORS[sym] == "Broad" and sym in _SWEEP_SYMBOLS
        assert sym in TradingPipeline._SLEEVE_DEFAULT_SYMBOLS


def test_prompts_name_both_vehicles_and_do_not_say_tbills():
    pm = (ROOT / "config/prompts/portfolio_manager.md").read_text()
    rv = (ROOT / "config/prompts/position_reviewer.md").read_text()
    for text in (pm, rv):
        assert "BOXX" in text and "SGOV" in text
    assert "T-bill" not in pm


# ---------- both vehicles are cash everywhere ----------

def test_both_vehicles_hidden_and_counted_as_cash(make):
    p = make(positions={"SGOV": 300, "BOXX": 400, "SPY": 36, "KO": 10})
    pos = p.broker.get_positions()
    investable, parked = p.cash_sweeper.split_positions(pos)
    assert [x.symbol for x in investable] == ["SPY", "KO"]
    assert [x.symbol for x in parked] == ["SGOV", "BOXX"]     # legacy first
    assert p.cash_sweeper.parked_value(pos) == pytest.approx(300 * 100.31 + 400 * 119.53)
    # hard filter: a BUY only the two vehicles together can pay for
    total = p.broker.equity()
    allowed, _, blocked = p._filter_hard_risk_decisions(
        [_buy_ko(15.0)], [x for x in pos if x.symbol != "SPY"], total_value=total,
        daily_pnl=0.0, baseline=total, cash=0.0)
    assert [d.symbol for d in allowed] == ["KO"], blocked
    assert p.core_beta_sleeve.singles_pct(pos, total) == pytest.approx(700 / total * 100)


def test_exempt_from_stop_coverage_take_profit_and_missed_ops(make):
    p = make(positions={"SGOV": 300, "BOXX": 400})
    p.db = MagicMock()
    p.db.get_pending_protection_restores.return_value = []
    p.db.get_trades.return_value = []
    assert p._reconcile_stop_coverage() == []
    hot = [x.model_copy(update={"unrealized_pnl": x.market_value})
           for x in p.broker.get_positions()]
    assert p._auto_take_profit(hot, "run-x") == []
    assert {"SGOV", "BOXX", "SPY"} <= p._missed_ops_held_set(5, set())
    assert {"SGOV", "BOXX", "SPY"} <= p._sleeve_symbols()


def test_emergency_rows_of_either_vehicle_stay_out_of_grading(make):
    p = make()
    for sym in ("SGOV", "BOXX", "KO"):
        p.db.insert_trade(symbol=sym, action="EMERGENCY_SELL", qty=1, price=PRICES[sym],
                          reasoning="breach", run_id="r", broker_order_id=f"b-{sym}",
                          fill_status="filled")
    assert [r["symbol"] for r in p._build_recent_sells_for_grading(5)] == ["KO"]


def test_force_delever_sells_legacy_then_vehicle_then_core(make):
    p = make(positions={"KO": 10, "SPY": 36, "BOXX": 10, "SGOV": 10}, cash=-20_000.0)
    p._force_delever(_ctx(p))
    assert [o["symbol"] for o in p.broker.log(side="sell")] == ["SGOV", "BOXX", "SPY"]
    actions = {t["symbol"]: t["action"] for t in p.db.get_trades(limit=10)}
    assert actions["SGOV"] == actions["BOXX"] == "SWEEP_SELL"


def test_emergency_liquidation_sells_both(make):
    p = make(positions={"SGOV": 300, "BOXX": 400})
    p._midday_emergency_liquidate(
        p.broker.get_positions(), SimpleNamespace(message="breach"), "run-x")
    assert p.broker.pos == {}


# ---------- evening note ----------

def test_note_ex_dividend_wording_only_for_the_distributing_symbol(make):
    p = make()
    def held(sym, drop):
        return Position(symbol=sym, qty=100, avg_entry=100, current_price=100,
                        market_value=10_000, unrealized_pnl=0,
                        unrealized_intraday_pnl=drop, sector="Broad")
    assert "ex-dividend" not in p.cash_sweeper.note([held("BOXX", -30.0)])
    both = p.cash_sweeper.note([held("SGOV", -30.0), held("BOXX", 2.0)])
    assert "ex-dividend" in both and "Cash sweep (BOXX" in both and "SGOV" in both


def test_note_legacy_appears_only_while_held_or_traded_today(make):
    p = make()
    assert "SGOV" not in p.cash_sweeper.note([], fills_line=lambda s: "")
    out = p.cash_sweeper.note(
        [], fills_line=lambda s: " Today the rules sold 780 sh" if s == "SGOV" else "")
    assert "SGOV" in out and "sold 780 sh" in out


# ---------- migration ----------

def test_quiet_morning_moves_the_whole_holding(make):
    p = make()
    orders = _session(p)
    assert "SGOV" not in p.broker.pos
    assert p.broker.pos["SPY"] == 36                       # inside the band
    # 780 × 100.31 + 1,307 − 1% reserve → 657 sh at the 119.65 limit
    assert p.broker.pos["BOXX"] == pytest.approx(657, abs=2)
    assert [o["action"] for o in orders] == ["SWEEP_SELL", "SWEEP_BUY"]
    rows = {(t["symbol"], t["action"], t["fill_status"]) for t in p.db.get_trades(limit=10)}
    assert rows == {("SGOV", "SWEEP_SELL", "filled"), ("BOXX", "SWEEP_BUY", "filled")}
    # second session: nothing left to do
    p.broker.end_of_day()
    assert _session(p) == []


def test_slow_fill_inside_the_wait_completes_in_one_session(make):
    p = make({("SGOV", "sell"): ("delay", 101)})
    _session(p)
    assert "SGOV" not in p.broker.pos and p.broker.pos["BOXX"] > 640
    assert 101 <= p.broker.now <= FUNDING_SELL_WAIT_S


def test_unfilled_sell_is_not_spent_nor_duplicated_and_finishes_later(make):
    p = make({("SGOV", "sell"): ("delay", 600)})
    _session(p)
    assert p.broker.pos["SGOV"] == 780 and "BOXX" not in p.broker.pos
    t0 = p.broker.now
    _session(p, "midday")                                  # order still working
    assert len(p.broker.log("SGOV", "sell")) == 1
    assert p.broker.now == t0, "an open order must not be waited on again"
    p.broker.now += 600
    _session(p, "close")
    assert "SGOV" not in p.broker.pos and p.broker.pos["BOXX"] > 640
    assert len(p.broker.log("SGOV", "sell")) == 1


def test_partial_fill_parks_only_confirmed_cash_and_finishes_next_day(make):
    p = make({("SGOV", "sell"): ("partial", 0.4)})
    _session(p)
    assert p.broker.pos["SGOV"] == 468
    assert p.broker.pos["BOXX"] * 119.53 < 312 * 100.31 + 1_307
    assert p.broker.pos["BOXX"] > 250
    p.broker.end_of_day()                                  # DAY remainder expires
    p.broker.fills.clear()
    _session(p)
    assert "SGOV" not in p.broker.pos and p.broker.pos["BOXX"] > 640


def test_rejected_sell_leaves_the_holding_and_retries(make):
    p = make({("SGOV", "sell"): "reject"})
    assert _session(p) == []
    assert p.broker.pos == {"SGOV": 780, "SPY": 36}
    p.broker.fills.clear()
    _session(p)
    assert "SGOV" not in p.broker.pos and p.broker.pos["BOXX"] > 640


def test_rejected_boxx_buy_leaves_cash_and_retries(make):
    p = make({("BOXX", "buy"): "reject"})
    _session(p)
    assert "SGOV" not in p.broker.pos and p.broker.cash > 78_000
    p.broker.fills.clear()
    _session(p)
    assert p.broker.pos["BOXX"] > 640


def test_no_migration_on_a_breach_day(make):
    p = make()
    p.broker.last_equity = p.broker.equity() / 0.96        # −4%
    assert _session(p) == []
    assert p.broker.orders == {}


@pytest.mark.parametrize("breakage", ["orders", "price", "late"])
def test_migration_does_not_start_when_unsafe(make, breakage):
    p = make()
    ctx = _ctx(p)
    if breakage == "orders":
        p.broker.list_recent_orders = lambda *a: None      # open orders unknowable
    elif breakage == "price":
        p.broker.prices["BOXX"] = None                     # nothing to park into
    else:
        ctx.started_at = _utcnow_naive() - timedelta(seconds=800)
    assert p.cash_sweeper.migrate_legacy(ctx) == []
    assert p.broker.orders == {}


def test_core_sleeve_gets_first_call_on_migrated_cash(make):
    """Risk-on: the sleeve is ~30pp under target. It buys from the confirmed
    SGOV cash first; only the rest is parked in BOXX."""
    p = make(regime="risk-on")
    orders = _session(p)
    assert [(o["action"], o["symbol"]) for o in orders] == [
        ("SWEEP_SELL", "SGOV"), ("CORE_BETA_BUY", "SPY"), ("SWEEP_BUY", "BOXX")]
    assert "SGOV" not in p.broker.pos


# ---------- morning with an approved single-name BUY ----------

def test_buy_is_funded_from_legacy_and_the_rest_moves(make):
    p = make()
    _session(p, buys=[_buy_ko()])
    assert p.broker.pos["KO"] > 70 and p.broker.pos["SPY"] == 36
    assert "SGOV" not in p.broker.pos and p.broker.pos["BOXX"] > 590
    assert p.broker.log("BOXX", "sell") == []


def test_buy_falls_back_to_boxx_when_the_legacy_sell_is_still_working(make):
    """Day 2 with yesterday-style leftovers: SGOV order open, BOXX held."""
    p = make({("SGOV", "sell"): ("delay", 10_000)}, positions={"SGOV": 100, "BOXX": 500})
    p.cash_sweeper.migrate_legacy(_ctx(p))
    _session(p, buys=[_buy_ko()])
    assert p.broker.pos["KO"] == 50       # the full 5%
    assert len(p.broker.log("SGOV", "sell")) == 1


def test_funding_uses_legacy_first_then_boxx_in_one_wait(make):
    p = make({("SGOV", "sell"): ("delay", 100), ("BOXX", "sell"): ("delay", 100)},
             positions={"SGOV": 20, "BOXX": 500})
    ctx = _ctx(p)
    freed = p.cash_sweeper.fund_buys(ctx, 10_000.0)
    sells = p.broker.log(side="sell")
    assert [o["symbol"] for o in sells] == ["SGOV", "BOXX"] and sells[0]["qty"] == 20
    assert ctx.cash >= 10_000 and freed == pytest.approx(ctx.cash - 1_307, abs=1)
    assert p.broker.now <= FUNDING_SELL_WAIT_S


@pytest.mark.parametrize("fill", ["never", ("partial", 0.1), ("delay", 130)])
def test_worst_case_session_wait_fits_the_kill(make, fill):
    """Slowest morning since 2026-10-19 was 11.1 min; the wrapper kills at 20."""
    slow = {k: fill for k in (("SGOV", "sell"), ("BOXX", "sell"), ("SPY", "sell"))}
    p = make(slow if fill != "never" else {k: ("delay", 1e9) for k in slow},
             positions={"SGOV": 50, "BOXX": 50, "SPY": 60}, regime="risk-on")
    _session(p, buys=[_buy_ko(15.0)])
    assert p.broker.now <= 3 * FUNDING_SELL_WAIT_S + 60
    assert 11.1 * 60 + p.broker.now < 1200


def test_reviewer_never_sees_vehicle_rows_after_an_emergency_sale(make):
    """A breach tick sells the vehicles too; when a single name's -1% limit
    missed and the tape recovered, the next review listed "EMERGENCY_SELL
    SGOV" among the system actions and in "Symbols sold earlier today"."""
    from src.agents.position_reviewer import PositionReviewerAgent
    p = make(positions={"KO": 50})
    p.broker.is_trading_day = lambda *a: True
    p.broker.get_session_close = lambda *a: None
    for sym in ("SGOV", "BOXX", "SPY", "NEE"):
        p.db.insert_trade(symbol=sym, action="EMERGENCY_SELL", qty=1, price=100.0,
                          reasoning="breach", run_id="r", broker_order_id=f"b-{sym}",
                          fill_status="filled")
    for name in ("macro", "position_reviewer"):
        setattr(p, name, MagicMock())
    p.macro.get_macro_summary.return_value = {}
    for name, value in (
        ("_drain_pending_protection_restores", None), ("_reconcile_stop_coverage", []),
        ("_reconcile_orphan_pending_submits", None), ("_sync_broker_stop_exits", None),
        ("_reconcile_fills", None), ("_handle_ex_dividends", []), ("_run_news_update", None),
        ("_load_earnings_analyses", (None, [])), ("_build_position_facts", {}),
        ("_build_weekly_narrative", ""), ("_build_macro_trajectory", ""),
        ("_build_active_state_changes", ""),
    ):
        setattr(p, name, MagicMock(return_value=value))
    p.position_reviewer.review.side_effect = RuntimeError("stop here")
    with pytest.raises(RuntimeError, match="stop here"):
        p.run_position_review("close")
    kwargs = p.position_reviewer.review.call_args.kwargs
    prompt = PositionReviewerAgent.build_user_message(MagicMock(), **{
        **kwargs, "macro_analysis": None})
    assert "EMERGENCY_SELL NEE" in prompt                  # real names still shown
    assert kwargs["already_trimmed_today"] == {"NEE"}
    rows = [l for l in prompt.splitlines() if "EMERGENCY_SELL" in l or "sold earlier" in l]
    assert not [l for l in rows if any(v in l for v in ("SGOV", "BOXX", "SPY"))]
