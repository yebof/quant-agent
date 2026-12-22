"""The entry's own exit condition (thesis_invalid_if) must survive storage and
reach PM, evening and the position reviewer uncut (MA, 2026-12-10..15: the
condition was cut at 500 chars, fired three closes in a row, and no agent
was ever shown it)."""

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest

from src.models import Position, TargetPosition, TechAnalysisResult, TechReasoningChain
from src.pipeline import TradingPipeline
from src.portfolio_constructor import PortfolioConstructor
from src.storage.db import Database

CONDITION = (
    "Daily close below 666 (rising MA20 / breakout base), MACD histogram "
    "negative for 2 consecutive closes, or HY OAS above 400bps"
)
LONG_THESIS = "Fresh base breakout to 20-day highs in a rising MA stack. " * 12


def _buy(thesis=LONG_THESIS, invalid=CONDITION, catalyst=""):
    rc = TechReasoningChain(trend="x", momentum="x", volatility="x",
                            volume="x", support_resistance="x")
    analysis = TechAnalysisResult(
        symbol="MA", rating="buy", entry_price=100, stop_loss=95,
        reference_target=115, reasoning="t", reasoning_chain=rc,
    )
    out = PortfolioConstructor().construct_orders(
        targets=[TargetPosition(symbol="MA", target_weight_pct=5.0, thesis=thesis,
                                thesis_invalid_if=invalid, catalyst=catalyst)],
        positions=[], analyses=[analysis], total_value=100_000,
        price_map={"MA": 100.0},
    )
    assert out[0].action == "BUY"
    return out[0].reasoning


def _position(symbol="MA"):
    return Position(symbol=symbol, qty=7, avg_entry=672.8, current_price=656.65,
                    market_value=4596.55, unrealized_pnl=-113.0,
                    sector="Financial Services")


def _agent(cls):
    with patch("anthropic.Anthropic"):
        return cls(api_key="test", model="claude-opus-4-6")


def _pipeline(tmp_path, reasoning, days_ago=4):
    p = TradingPipeline.__new__(TradingPipeline)
    p.config = MagicMock()
    p.db = Database(str(tmp_path / "t.db"))
    p.db.initialize()
    p.db.insert_trade("MA", "BUY", 7, 672.8, reasoning, "run-1", stop_loss=652.0,
                      take_profit=710.0, broker_order_id="b1", fill_status="filled")
    when = (date.today() - timedelta(days=days_ago)).isoformat()
    p.db.conn.execute("UPDATE trades SET timestamp = ?", (f"{when} 14:39:13",))
    p.db.conn.commit()
    p.broker = MagicMock()
    p.broker.get_current_stop_price.return_value = 660.0
    p._atr_for_symbol = MagicMock(return_value=None)
    p.tech_store = MagicMock()
    p.tech_store.get_history.return_value = []
    return p, when


# --- storage ---------------------------------------------------------------

def test_constructor_keeps_the_condition_of_a_long_thesis():
    reasoning = _buy(catalyst="Investor day")
    assert CONDITION in reasoning
    assert "Fresh base breakout" in reasoning
    assert len(reasoning) <= 1200


def test_split_reads_back_what_the_constructor_wrote():
    from src.util.entry_reasoning import split_entry_reasoning
    condition, thesis = split_entry_reasoning(
        _buy(thesis="Breakout", invalid="Close < 50 | or\nMACD flips", catalyst="CPI"))
    assert condition == "Close < 50 / or MACD flips"
    assert thesis == "Breakout (catalyst: CPI)"
    assert split_entry_reasoning(_buy(thesis="Breakout", invalid="")) == (None, "Breakout")


@pytest.mark.parametrize("stored, condition, thesis", [
    # complete old row, nested parens (trades.id 484)
    ("Staples breakout. (invalid if: Daily close below the 86.83 swing low (10/19))",
     "Daily close below the 86.83 swing low (10/19)", "Staples breakout."),
    # old row with a catalyst suffix
    ("Breakout. (invalid if: Close below MA50) (catalyst: CPI)",
     "Close below MA50", "Breakout. (catalyst: CPI)"),
    # old row clipped inside the condition by the 500-char cap (trades.id 504)
    ("Flag above MA20. (invalid if: MACD histogram turns negative for 2 c",
     "MACD histogram turns negative for 2 c [cut off when stored]", "Flag above MA20."),
    # condition lost completely (trades.id 521)
    ("Pre-committed skip ceiling: about $679 executable entry; abov", None,
     "Pre-committed skip ceiling: about $679 executable entry; abov"),
    ("", None, ""),
    (None, None, ""),
])
def test_split_reads_old_rows(stored, condition, thesis):
    from src.util.entry_reasoning import split_entry_reasoning
    assert split_entry_reasoning(stored) == (condition, thesis)


# --- PM --------------------------------------------------------------------

def _pm_message(history):
    from src.agents.portfolio_manager import PortfolioManagerAgent
    return _agent(PortfolioManagerAgent).build_user_message(
        analyses=[], positions=[_position()], macro_analysis=None,
        cash_balance=5000.0, total_value=100_000.0, position_history=history)


def test_pm_sees_the_condition_uncut(tmp_path):
    p, when = _pipeline(tmp_path, _buy())
    msg = _pm_message(p._build_position_history([_position()]))
    assert f"Exit condition (thesis_invalid_if, set {when}): {CONDITION}" in msg
    assert "Fresh base breakout" in msg


def test_pm_sees_the_condition_of_an_old_row(tmp_path):
    p, when = _pipeline(tmp_path, f"Old thesis. (invalid if: {CONDITION})")
    msg = _pm_message(p._build_position_history([_position()]))
    assert f"Exit condition (thesis_invalid_if, set {when}): {CONDITION}" in msg
    assert '"Old thesis."' in msg


def test_pm_is_told_when_no_condition_was_recorded(tmp_path):
    p, _ = _pipeline(tmp_path, "Old thesis, cut before the condi")
    msg = _pm_message(p._build_position_history([_position()]))
    assert "Exit condition (thesis_invalid_if): not recorded for this entry" in msg


# --- evening ---------------------------------------------------------------

def test_evening_thesis_health_renders_the_condition_uncut(tmp_path):
    from src.agents.evening_analyst import _fmt_thesis_health
    p, when = _pipeline(tmp_path, _buy())
    p.earnings_provider = MagicMock(manifest={})
    p.market = MagicMock()
    p.market.get_valuation_metrics.return_value = {}
    for helper in ("_thesis_tech_trajectory_map", "_thesis_news_events_map",
                   "_missed_ops_earnings_signal", "_missed_ops_macro_sector_map"):
        setattr(p, helper, MagicMock(return_value={}))
    p._fundamentals_digest_if_no_filings = MagicMock(return_value=None)
    text = _fmt_thesis_health(p._build_thesis_health_context([_position()]))
    assert f"Exit condition (thesis_invalid_if, set {when}): {CONDITION}" in text
    assert "Entry thesis: Fresh base breakout" in text


def test_evening_buy_grading_line_still_quotes_the_thesis():
    from src.agents.evening_analyst import EveningAnalystAgent
    msg = _agent(EveningAnalystAgent).build_user_message(
        positions=[], macro_summary={}, total_value=1.0, daily_pnl=0.0,
        daily_return_pct=0.0,
        recent_buys=[{"symbol": "MA", "buy_date": "2026-12-10", "buy_price": 672.8,
                      "current_price": 656.6, "pct_move_since_buy": -2.4,
                      "reasoning": _buy()}])
    assert 'reason at entry: "Fresh base breakout' in msg


# --- position reviewer -----------------------------------------------------

def _review_message(p, morning_trades=()):
    from src.agents.position_reviewer import PositionReviewerAgent
    morning_trades = list(morning_trades)
    facts = p._build_position_facts([_position()], morning_trades, 100_000.0, None)
    return _agent(PositionReviewerAgent).build_user_message(
        positions=[_position()], macro_summary={}, cash_balance=0.0,
        total_value=100_000.0, session_type="close",
        morning_trades=morning_trades, position_facts=facts)


@pytest.mark.parametrize("old_format", [False, True])
def test_reviewer_sees_thesis_and_condition_of_an_earlier_buy(tmp_path, old_format):
    reasoning = f"{LONG_THESIS[:200]} (invalid if: {CONDITION})" if old_format else _buy()
    p, when = _pipeline(tmp_path, reasoning)
    msg = _review_message(p)
    assert f"Entry thesis (bought {when}): Fresh base breakout" in msg
    assert f"Exit condition (thesis_invalid_if, set {when}): {CONDITION}" in msg
    assert "Entry thesis: (unavailable" not in msg
    # the trailed broker stop wins over the old BUY row's 652.00
    assert "Hard stop (broker): $660.00" in msg


def test_reviewer_sees_the_condition_of_todays_buy(tmp_path):
    p, _ = _pipeline(tmp_path, _buy(), days_ago=0)
    row = p.db.get_symbol_last_buy("MA")
    msg = _review_message(p, [row])
    assert "Entry thesis: Fresh base breakout" in msg
    assert CONDITION in msg


def test_reviewer_keeps_unavailable_text_without_a_buy_row(tmp_path):
    p, _ = _pipeline(tmp_path, _buy())
    p.db.conn.execute("DELETE FROM trades")
    msg = _review_message(p)
    assert "Entry thesis: (unavailable" in msg
    assert "Exit condition" not in msg
