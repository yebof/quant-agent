"""Week-1 follow-up fixes, ops group (2026-12-22)."""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.config import CashSweepConfig, CoreBetaConfig
from src.evolution.quarterly_digest import build_quarterly_digest
from src.execution.cash_sweep import CashSweeper
from src.execution.core_beta import CoreBetaSleeve
from src.models import (
    PortfolioDecision, Position, ReasoningChain, TargetPosition, TechAnalysisResult,
    TechReasoningChain, TradeDecision,
)
from src.pipeline import TradingPipeline
from src.pipeline_context import RunContext
from src.pipeline_stages import ExecutionStage
from src.portfolio_constructor import ConstructorConfig, PortfolioConstructor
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


# ---------------------------------------------------------------------------
# (3) half days: morning owns the ex-dividend stop shift
# ---------------------------------------------------------------------------

def _pos(symbol, qty=10):
    return Position(symbol=symbol, qty=qty, avg_entry=100, current_price=110,
                    market_value=1_100, unrealized_pnl=100, sector="Unknown")


def _bookend_pipeline(session_close):
    p = TradingPipeline.__new__(TradingPipeline)
    p.config = SimpleNamespace(
        core_beta=CoreBetaConfig(enabled=True, symbol="SPY"),
        cash_sweep=CashSweepConfig(enabled=True, symbol="SGOV", reserve_pct=1.0,
                                   min_order_usd=500),
    )
    p.broker = MagicMock()
    p.db = MagicMock()
    p.cash_sweeper = CashSweeper(pipeline=p)
    p.core_beta_sleeve = CoreBetaSleeve(pipeline=p)
    p.cash_sweeper.park_excess = MagicMock(return_value=None)
    p._rebalance_core_beta = MagicMock(return_value=[])
    if isinstance(session_close, Exception):
        p.broker.get_session_close.side_effect = session_close
    else:
        p.broker.get_session_close.return_value = session_close
    p.broker.get_positions.return_value = [_pos("KO"), _pos("SPY"), _pos("SGOV")]
    p._handle_ex_dividends = MagicMock(
        return_value=[{"id": "t", "symbol": "KO", "action": "TRAIL_STOP"}])
    return p


def _bookend_ctx():
    ctx = RunContext(run_id="run-x", session="morning")
    ctx.positions = []          # stale: KO was bought by this very session
    return ctx


def test_half_day_morning_shifts_stops_for_next_session_ex_div():
    p = _bookend_pipeline(HALF_DAY_CLOSE)
    orders = p._run_session_bookends(_bookend_ctx(), context="morning")
    (positions, run_id), _ = p._handle_ex_dividends.call_args
    assert [x.symbol for x in positions] == ["KO"]      # fresh read, vehicles out
    assert run_id == "run-x"
    assert [o["action"] for o in orders] == ["TRAIL_STOP"]


@pytest.mark.parametrize("session_close", [
    datetime(2026, 12, 23, 16, 0, tzinfo=ET), None, RuntimeError("calendar 500"),
])
def test_full_or_unknown_day_leaves_ex_div_to_midday(session_close):
    p = _bookend_pipeline(session_close)
    assert p._run_session_bookends(_bookend_ctx(), context="morning") == []
    p._handle_ex_dividends.assert_not_called()


def test_midday_and_close_bookends_do_not_repeat_the_ex_div_pass():
    p = _bookend_pipeline(HALF_DAY_CLOSE)
    p._run_session_bookends(_bookend_ctx(), context="midday")
    p._handle_ex_dividends.assert_not_called()


@pytest.mark.parametrize("breaker", ["positions", "handler"])
def test_half_day_ex_div_failure_never_fails_the_morning(breaker):
    p = _bookend_pipeline(HALF_DAY_CLOSE)
    if breaker == "positions":
        p.broker.get_positions.side_effect = RuntimeError("alpaca 500")
    else:
        p._handle_ex_dividends.side_effect = RuntimeError("yfinance")
    assert p._run_session_bookends(_bookend_ctx(), context="morning") == []


def test_half_day_no_data_morning_still_shifts_stops(monkeypatch):
    p = _bookend_pipeline(HALF_DAY_CLOSE)
    p.broker.is_trading_day.return_value = True
    p.broker.get_account.return_value = {
        "cash": 1_000.0, "portfolio_value": 10_000.0, "last_equity": 10_000.0}
    p.risk_engine = MagicMock()
    p.risk_engine.check_daily_loss.return_value = None
    p.morning_research_stage = MagicMock()
    p.morning_research_stage.run.side_effect = (
        lambda ctx: setattr(ctx, "analyses", []))
    for m in ("_drain_pending_protection_restores", "_reconcile_orphan_pending_submits",
              "_sync_broker_stop_exits", "_reconcile_fills"):
        setattr(p, m, MagicMock())
    p._reconcile_stop_coverage = MagicMock(return_value=[])
    p._force_delever = MagicMock(return_value=[])
    p._cover_unintended_shorts = MagicMock(return_value=[])
    r = p.run_morning()
    assert r["status"] == "no_data"
    assert [o["action"] for o in r["orders"]] == ["TRAIL_STOP"]


# ---------------------------------------------------------------------------
# (4) quarterly digest
# ---------------------------------------------------------------------------

def _digest_db(insights=(), pnl=()):
    db = MagicMock()
    db.get_recent_insights.return_value = sorted(
        insights, key=lambda r: r["date"], reverse=True)
    db.get_daily_pnl.return_value = sorted(
        pnl, key=lambda r: r["date"], reverse=True)
    db.get_recent_agent_outputs.return_value = []
    db.compute_trade_calibration.return_value = {}
    return db


def _grades(day, *grades):
    return {"date": day, "buy_grades_json": json.dumps([
        {"symbol": s, "buy_date": bd, "grade": g, "loss_root_cause": cause,
         "pct_move_since_buy": pct, "market_relative_move_pct": rel}
        for s, bd, g, cause, pct, rel in grades])}


# The real Q4-to-date rows: one JNJ buy re-graded on four evenings, one MA buy.
Q4_ROWS = [
    _grades("2026-11-17", ("JNJ", "2026-11-16", "wrong", "greed_top_chasing", -3.53, -2.63)),
    _grades("2026-11-18", ("JNJ", "2026-11-16", "wrong", "greed_top_chasing", -5.61, -4.42)),
    _grades("2026-11-19", ("JNJ", "2026-11-16", "wrong", "greed_top_chasing", -7.51, -4.09)),
    _grades("2026-11-20", ("JNJ", "2026-11-16", "wrong", "systemic_drawdown", -6.23, -0.01)),
    _grades("2026-12-15", ("MA", "2026-12-10", "wrong", "macro_warning_ignored", -4.85, -2.85)),
]
Q3_ROWS = [
    _grades("2026-07-30", ("SQQQ", "2026-07-29", "wrong", "macro_warning_ignored", -5.52, None)),
    _grades("2026-07-31", ("SQQQ", "2026-07-29", "wrong", "macro_warning_ignored", -5.37, None)),
    _grades("2026-08-03", ("SQQQ", "2026-07-29", "wrong", "macro_warning_ignored", -11.25, None)),
    _grades("2026-09-01", ("CCJ", "2026-08-28", "wrong", "greed_top_chasing", -8.53, None)),
    _grades("2026-09-02", ("CCJ", "2026-08-28", "wrong", "greed_top_chasing", -8.38, None)),
]
Q4_END = date(2026, 12, 31)


def test_loss_patterns_count_each_buy_once_with_its_latest_grade():
    lp = build_quarterly_digest(_digest_db(Q4_ROWS), None, period_end=Q4_END)["loss_patterns"]
    assert lp["total_wrong_buys"] == 2
    assert lp["alpha_destruction_pct"] == -2.86
    assert "greed_top_chasing" not in lp["by_cause"]
    assert lp["by_cause"]["systemic_drawdown"]["symbols"] == ["JNJ"]


def test_loss_patterns_drop_a_buy_later_regraded_as_fine():
    rows = [
        _grades("2026-11-17", ("KO", "2026-11-16", "wrong", "timing_mistake", -3.0, -2.0)),
        _grades("2026-11-19", ("KO", "2026-11-16", "correct", None, 2.0, 1.0)),
    ]
    lp = build_quarterly_digest(_digest_db(rows), None, period_end=Q4_END)["loss_patterns"]
    assert lp["total_wrong_buys"] == 0 and lp["by_cause"] == {}


def test_loss_patterns_keep_two_buys_of_one_symbol_apart():
    rows = [
        _grades("2026-11-17", ("KO", "2026-11-16", "wrong", "timing_mistake", -3.0, -2.0)),
        _grades("2026-12-02", ("KO", "2026-12-01", "wrong", "timing_mistake", -4.0, -1.0)),
        # undated rows: one evening's repeat of the same symbol is one buy
        _grades("2026-12-03", ("PEP", None, "wrong", "timing_mistake", -1.0, -1.0)),
        _grades("2026-12-04", ("PEP", None, "wrong", "timing_mistake", -2.0, -2.0)),
    ]
    lp = build_quarterly_digest(_digest_db(rows), None, period_end=Q4_END)["loss_patterns"]
    assert lp["total_wrong_buys"] == 3
    assert lp["alpha_destruction_pct"] == -5.0


def _stored_q3():
    return {"period": "2026-Q3", "period_start": "2026-07-02", "period_end": "2026-09-30",
            "loss_patterns": {"by_cause": {"macro_warning_ignored": {"count": 3},
                                           "greed_top_chasing": {"count": 2}},
                              "total_wrong_buys": 5},
            "missed_themes": {"by_theme": {"nuclear": {"occurrences": 3}}}}


def test_corrigibility_recounts_the_previous_quarter_the_same_way():
    prev = _stored_q3()
    trend = build_quarterly_digest(
        _digest_db(Q4_ROWS + Q3_ROWS), None, period_end=Q4_END, prev_digest=prev,
    )["corrigibility_trend"]
    assert trend["loss_causes_improved"] == ["greed_top_chasing: 1→0"]
    assert trend["loss_causes_stable"] == ["macro_warning_ignored: 1"]
    assert trend["loss_causes_worsened"] == ["systemic_drawdown: 0→1"]
    assert trend["themes_resolved"] == ["nuclear"]      # rest of prev still used
    assert prev == _stored_q3()                          # caller's dict untouched


def test_corrigibility_uses_stored_counts_when_the_db_lost_that_quarter():
    trend = build_quarterly_digest(
        _digest_db(Q4_ROWS), None, period_end=Q4_END, prev_digest=_stored_q3(),
    )["corrigibility_trend"]
    assert "greed_top_chasing: 2→0" in trend["loss_causes_improved"]


@pytest.mark.parametrize("period_end,start,span", [
    (date(2026, 12, 31), "2026-10-01", 91),
    (date(2026, 9, 30), "2026-07-01", 91),
    (date(2026, 3, 31), "2026-01-01", 89),
])
def test_digest_defaults_to_the_calendar_quarter(period_end, start, span):
    db = _digest_db()
    d = build_quarterly_digest(db, None, period_end=period_end)
    assert (d["period_start"], d["lookback_days"]) == (start, span)
    db.compute_trade_calibration.assert_called_once_with(lookback_days=span)


def test_digest_lookback_days_stays_an_explicit_override():
    d = build_quarterly_digest(_digest_db(), None, period_end=Q4_END, lookback_days=30)
    assert (d["period_start"], d["lookback_days"]) == ("2026-12-01", 30)


def _pnl(day, total, close=None, pnl=0.0):
    return {"date": day, "total_value": total, "equity_close": close,
            "daily_pnl": pnl, "daily_return_pct": 0.0}


Q4_PNL = [
    _pnl("2026-09-30", 105_429.16, 105_336.36),
    _pnl("2026-10-01", 105_153.43, 105_077.65),
    _pnl("2026-10-02", 105_372.22, 105_285.85),
    _pnl("2026-12-21", 105_870.51, 105_874.00),
]
SPY_CLOSES = [(date(2026, 9, 29), 760.0), (date(2026, 9, 30), 762.63),
              (date(2026, 10, 2), 769.64), (date(2026, 12, 21), 731.48)]


def _spy_market(closes=SPY_CLOSES):
    m = MagicMock()
    m.get_unadjusted_closes.side_effect = (
        lambda sym, start, end: [c for c in closes if start <= c[0] <= end])
    return m


def test_period_performance_is_measured_from_the_prior_quarter_close():
    perf = build_quarterly_digest(
        _digest_db(pnl=Q4_PNL), _spy_market(), period_end=Q4_END)["period_performance"]
    assert perf["n_days"] == 3                           # baseline day not counted
    assert perf["total_return_pct"] == 0.51              # equity_close at both ends
    assert perf["spy_return_pct"] == -4.08
    assert perf["alpha_vs_spy_pct"] == 4.59
    assert perf["max_drawdown_pct"] == -0.25             # peak starts at 09-30


def test_period_performance_never_mixes_nav_fields_across_the_two_ends():
    """On 12-31 itself the last row has no equity_close yet."""
    pnl = Q4_PNL[:-1] + [_pnl("2026-12-31", 105_870.51)]
    perf = build_quarterly_digest(
        _digest_db(pnl=pnl), None, period_end=Q4_END)["period_performance"]
    assert perf["total_return_pct"] == round((105_870.51 / 105_429.16 - 1) * 100, 2)


def test_period_performance_without_a_prior_row_starts_both_series_in_window():
    perf = build_quarterly_digest(
        _digest_db(pnl=Q4_PNL[2:]), _spy_market(), period_end=Q4_END)["period_performance"]
    assert perf["total_return_pct"] == 0.56              # 10-02 → 12-21
    assert perf["spy_return_pct"] == -4.96               # same span


def test_meta_run_uses_the_calendar_quarter(monkeypatch, tmp_path):
    seen = {}

    def _fake(db, market, **kw):
        seen.update(kw)
        raise RuntimeError("stop here")

    monkeypatch.setattr("src.evolution.quarterly_digest.build_quarterly_digest", _fake)
    monkeypatch.delenv("EVOLUTION_APPLY_SAVED", raising=False)
    p = TradingPipeline.__new__(TradingPipeline)
    p.db = p.market = MagicMock()
    with pytest.raises(RuntimeError, match="stop here"):
        p.run_quarterly_meta_reflection(
            force=True, period_end=Q4_END, evolution_root=str(tmp_path))
    assert seen["lookback_days"] is None


# ---------------------------------------------------------------------------
# (5) trailing returns: rows[0] and the last_equity argument are one session
# ---------------------------------------------------------------------------

def test_recent_performance_spans_exactly_five_and_twenty_sessions():
    """Callers pass last_equity (prior close) before today's row exists."""
    p = TradingPipeline.__new__(TradingPipeline)
    p.db = MagicMock()
    # rows[0] = prior session; each session back is 1,000 lower
    p.db.get_daily_pnl.return_value = [
        {"date": f"d-{i}", "total_value": 100_000.0 - 1_000.0 * i} for i in range(25)]
    perf = p._compute_recent_performance(100_000.0)
    assert perf["rolling_5d_pct"] == round(5_000 / 95_000 * 100, 2)
    assert perf["rolling_20d_pct"] == round(20_000 / 80_000 * 100, 2)


# ---------------------------------------------------------------------------
# (6) news tracker describes situations, never positions
# ---------------------------------------------------------------------------

PROMPTS = Path(__file__).resolve().parent.parent / "config" / "prompts"


def test_news_prompt_forbids_position_advice_in_tracker_and_briefing():
    """2026-12-07..21: 'Keep core SH/PSQ hedge' was copied forward daily while
    the book held no inverse ETF."""
    text = (PROMPTS / "news_analyst.md").read_text()
    tracker = text.split("**Tracker discipline", 1)[1].split("\n### ", 1)[0]
    assert "never a position or an instruction" in tracker
    assert "Rewrite any previous value that breaks this rule" in tracker
    briefing = text.split("## PM Briefing Rules", 1)[1].split("\n## ", 1)[0]
    assert "You do not see the portfolio" in briefing
    assert "favoured over" in briefing


def test_news_user_message_does_not_ask_to_copy_position_advice():
    """The per-run instruction must not contradict the rewrite rule."""
    from src.agents.news_analyst import NewsAnalystAgent
    agent = NewsAnalystAgent.__new__(NewsAnalystAgent)
    msg = agent.build_user_message(
        news_text="n", universe=["NVDA"],
        previous_narrative={"key_state_tracker": {"x": "Keep core SH/PSQ hedge"}},
    )
    header = next(l for l in msg.splitlines() if "Previous Macro Narrative" in l)
    assert "verbatim" in header
    assert "rewrite any that give an instruction or imply a holding" in header


# ---------------------------------------------------------------------------
# (7) long-only: no new BUY of a name Tech rates sell
# ---------------------------------------------------------------------------

def _construct(rating, *, held_pct=0.0, target_pct=5.0, adds_enabled=False):
    # A sell carries its stop above entry; with price already above that stop
    # and no target, neither the stop check nor "setup spent" catches the BUY.
    bearish = rating in ("sell", "strong_sell")
    analysis = TechAnalysisResult(
        symbol="DE", rating=rating, conviction="high",
        entry_price=90.0 if bearish else 100.0, stop_loss=95.0,
        reference_target=None if bearish else 115.0, reasoning="r",
        reasoning_chain=TechReasoningChain(trend="t", momentum="m", volatility="v",
                                           volume="v", support_resistance="s"))
    positions = [] if not held_pct else [Position(
        symbol="DE", qty=held_pct * 10, avg_entry=100, current_price=100,
        market_value=held_pct * 1_000, unrealized_pnl=0, sector="Industrials")]
    return PortfolioConstructor(ConstructorConfig(adds_enabled=adds_enabled)).construct_orders(
        targets=[TargetPosition(symbol="DE", target_weight_pct=target_pct,
                                conviction="high", thesis="Open a flat short")],
        positions=positions, analyses=[analysis], total_value=100_000,
        price_map={"DE": 100.0})


@pytest.mark.parametrize("rating", ["sell", "strong_sell"])
def test_constructor_drops_new_buy_of_a_tech_sell_name(rating, caplog):
    """2026-10-09: PM wrote 'Open a flat short' on DE as a +5% target."""
    assert _construct(rating) == []
    assert any("long-only" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("rating", ["buy", "neutral"])
def test_constructor_still_opens_other_ratings(rating):
    assert [d.action for d in _construct(rating)] == ["BUY"]


def test_tech_sell_guard_leaves_held_names_alone():
    assert [d.action for d in _construct("sell", held_pct=5.0, target_pct=2.0)] == ["SELL"]
    assert [d.action for d in _construct("sell", held_pct=5.0, target_pct=0.0)] == ["SELL"]
    assert [d.action for d in _construct("sell", held_pct=5.0, target_pct=8.0,
                                         adds_enabled=True)] == ["BUY"]


def test_pm_prompt_says_the_book_is_long_only():
    text = " ".join((PROMPTS / "portfolio_manager.md").read_text().split())
    assert "The book is long-only" in text
    assert "a positive `target_weight_pct` always means BUY" in text
