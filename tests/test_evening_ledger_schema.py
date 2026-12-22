"""Audit 2026-12 group "evening-ledger-schema".

  #6   schema near-misses coerce instead of dropping whole reports/entries
       (exact values from the production journal)
  #13  broker-triggered stop fills with no trades row → broker_stop_exits,
       counted as FIFO exits; TRAIL_STOP exits dated by broker fill time
  #14  evening sees stops that filled today / recently (no false
       "ledger dropped the position" alarm)
  #24  evening per-position today's P&L, SGOV sweep note, deterministic
       P&L reconciliation line
  #23  reporting benchmark = SPY PRICE return (daily CSV + quarterly digest)
  #34  deterministic SELL tape grade drives the reviewer's miss-rate tilt
  #28a dead-man's check is early-close aware

No network / Alpaca / LLM / Telegram: broker and market are mocks, the DB
is a temp-file SQLite.
"""
import json
import logging
import sqlite3
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.models import (
    BuyGrade, MacroAnalysis, MissedOpportunity, NewsIntelligenceReport,
    OHLCV, Position, SellGrade,
)
from src.pipeline import TradingPipeline
from src.storage.db import Database
from src.trading_calendar import ET, et_today


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _db(tmp_path) -> Database:
    d = Database(str(tmp_path / "t.db"))
    d.initialize()
    return d


def _utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")


def _ago(days: float) -> str:
    return _utc(datetime.now(timezone.utc) - timedelta(days=days))


def _today_utc(hour_et: int = 10) -> str:
    """A naive-UTC timestamp inside today's ET trading day."""
    start = datetime.combine(et_today(), datetime.min.time(), tzinfo=ET)
    return _utc(start + timedelta(hours=hour_et))


def _add_trade(db: Database, symbol, action, qty, price, ts, *, oid=None,
               fill_status="filled", fill_qty=None, fill_price=None, fill_at=None):
    db.conn.execute(
        "INSERT INTO trades (symbol, action, qty, price, reasoning, run_id, "
        "timestamp, broker_order_id, fill_status, fill_qty, fill_price, fill_at) "
        "VALUES (?, ?, ?, ?, '', 'r', ?, ?, ?, ?, ?, ?)",
        (symbol, action, qty, price, ts, oid, fill_status, fill_qty, fill_price, fill_at),
    )
    db.conn.commit()


def _bare_pipeline(db=None) -> TradingPipeline:
    p = TradingPipeline.__new__(TradingPipeline)
    p.broker = MagicMock()
    p.db = db if db is not None else MagicMock()
    p.config = MagicMock()
    return p


def _bar(d: date, close: float, rng: float = 2.0) -> OHLCV:
    return OHLCV(date=d, open=close, high=close + rng / 2, low=close - rng / 2,
                 close=close, volume=1_000_000)


# ---------------------------------------------------------------------------
# #6 — schema robustness with the exact logged values
# ---------------------------------------------------------------------------

def _macro_payload(**over) -> dict:
    payload = {
        "reasoning_chain": {
            "volatility_analysis": "VIX 15", "yield_curve_analysis": "2s10s +40bp",
            "monetary_policy_analysis": "Fed on hold", "inflation_labor_credit": "CPI 2.8%",
            "cross_signal_synthesis": "benign", "sector_implications": "tech ok",
        },
        "regime": "risk-on", "confidence": "medium", "equity_outlook": "bullish",
        "position_guidance": {
            "target_invested_pct": 80, "cash_recommendation_pct": 20,
            "reasoning": "Credit tight and vol low support staying invested.",
        },
        "alignment_with_news": "aligned",
    }
    payload.update(over)
    return payload


def test_macro_missing_summary_builds_fallback(caplog):
    """11/12 and 12/08: complete JSON, only the trailing `summary` missing —
    used to discard the whole macro read."""
    with caplog.at_level(logging.WARNING, logger="src.models"):
        m = MacroAnalysis(**_macro_payload())
    assert m.regime == "risk-on"
    assert "risk-on" in m.summary and "bullish" in m.summary
    assert "Credit tight" in m.summary
    assert any("missing summary" in r.message for r in caplog.records)


def test_macro_empty_summary_uses_structured_fields_only():
    """Blank summary + no guidance reasoning: the fallback is the structured
    line only — shift_reason is NOT used (sanity checks may clear it after
    construction)."""
    payload = _macro_payload(summary="  ", shift_reason="Curve re-steepened")
    payload["position_guidance"]["reasoning"] = ""
    m = MacroAnalysis(**payload)
    assert "Curve re-steepened" not in m.summary
    assert m.summary.startswith("Regime risk-on, equity outlook bullish")


def test_macro_explicit_summary_preserved():
    m = MacroAnalysis(**_macro_payload(summary="Constructive tape."))
    assert m.summary == "Constructive tape."


def _news_payload(sentiment) -> dict:
    return {
        "macro_narrative": {
            "last_updated": "2026-10-01", "era_themes": ["AI capex"],
            "current_regime": "late-cycle expansion",
        },
        "pm_briefing": "brief", "market_sentiment": sentiment, "confidence": "medium",
    }


@pytest.mark.parametrize("raw,expected", [
    ("cautiously bullish", "bullish"),
    ("cautiously_bullish", "bullish"),
    ("Cautiously-Bearish", "bearish"),
    ("neutral-to-bearish", "neutral"),     # a hedge is NOT a bearish call
    ("neutral-to-bullish", "neutral"),
    ("neutral-to-defensive", "neutral"),
    ("mixed_bearish_close", "neutral"),
    ("mixed", "neutral"),
    ("euphoric", "neutral"),
    ("BULLISH", "bullish"),
    ("bearish", "bearish"),
])
def test_news_market_sentiment_normalizer(raw, expected):
    r = NewsIntelligenceReport(**_news_payload(raw))
    assert r.market_sentiment == expected


def test_news_market_sentiment_non_string_still_rejected():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        NewsIntelligenceReport(**_news_payload(None))


@pytest.mark.parametrize("raw", [None, "", "none", "n/a", "tactical", "NONE"])
def test_missed_opportunity_theme_durability_coerces_to_unknown(raw):
    m = MissedOpportunity(
        symbol="NBIS", move_pct=11.0, miss_category="noise_rally",
        theme_durability=raw, lesson="no signal",
    )
    assert m.theme_durability == "unknown"


def test_missed_opportunity_theme_durability_valid_value_kept():
    m = MissedOpportunity(
        symbol="VST", move_pct=12.0, miss_category="theme_blindspot",
        theme_if_any="power", theme_durability="Multi_Year_Secular",
        lesson="power theme uncovered",
    )
    assert m.theme_durability == "multi_year_secular"


@pytest.mark.parametrize("raw", ["already_in_universe", None, ""])
def test_missed_opportunity_universe_rec_coerces_to_no_and_clears_reason(raw):
    m = MissedOpportunity(
        symbol="MU", move_pct=14.0, miss_category="trend_timing_miss",
        theme_if_any="AI memory", lesson="trend visible, no entry",
        universe_addition_recommendation=raw,
        universe_addition_reason="Already tracked in the 156-name universe. " * 15,
    )
    assert m.universe_addition_recommendation == "no"
    assert m.universe_addition_reason == ""


def test_missed_opportunity_watch_with_reason_kept():
    m = MissedOpportunity(
        symbol="RKLB", move_pct=20.0, miss_category="theme_blindspot",
        theme_if_any="space", lesson="theme uncovered",
        universe_addition_recommendation="Watch",
        universe_addition_reason="3x volume, 4-day sustain",
    )
    assert m.universe_addition_recommendation == "watch"


def test_evening_drop_filter_keeps_coerced_entries():
    from src.agents.evening_analyst import EveningAnalystAgent
    parsed = {"missed_opportunities": [
        {"symbol": "MU", "move_pct": 14.0, "miss_category": "trend_timing_miss",
         "theme_if_any": "AI memory", "theme_durability": None,
         "lesson": "trend visible", "universe_addition_recommendation": "already_in_universe"},
        {"symbol": "XYZ", "move_pct": 9.0, "miss_category": "noise_rally",
         "theme_durability": "none", "lesson": "noise"},
    ]}
    out = EveningAnalystAgent._drop_invalid_missed_opportunities(parsed)
    assert [m["symbol"] for m in out["missed_opportunities"]] == ["MU", "XYZ"]


@pytest.mark.parametrize("raw,expected", [
    ("+0.08%", 0.08), ("-1.50%", -1.5), (" 2.3 ", 2.3), ("+1.2pp", 1.2),
    ("n/a", None), ("", None), (None, None), (0.4, 0.4), (-3, -3.0),
])
def test_buy_grade_market_relative_parses_strings(raw, expected):
    g = BuyGrade(
        symbol="NVDA", buy_date="2026-10-01", buy_price=100, current_price=101,
        pct_move_since_buy=1.0, grade="correct", reason="ok",
        market_relative_move_pct=raw,
    )
    assert g.market_relative_move_pct == expected


# ---------------------------------------------------------------------------
# #13 — broker_stop_exits table, fill_at column, FIFO calibration
# ---------------------------------------------------------------------------

def test_migration_adds_fill_at_and_broker_stop_exits_to_old_db(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE trades (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, "
        "action TEXT NOT NULL, qty REAL NOT NULL, price REAL NOT NULL, reasoning TEXT, "
        "run_id TEXT, timestamp TEXT NOT NULL DEFAULT (datetime('now')))"
    )
    conn.commit()
    conn.close()
    db = Database(str(path))
    db.initialize()
    cols = {r[1] for r in db.conn.execute("PRAGMA table_info(trades)")}
    assert "fill_at" in cols
    tables = {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "broker_stop_exits" in tables


def test_insert_broker_stop_exit_idempotent_and_refuses_ledger_ids(tmp_path):
    db = _db(tmp_path)
    _add_trade(db, "XLP", "TRAIL_STOP", 61, 89.5, _ago(6), oid="in-ledger")
    kw = dict(symbol="GME", qty=81, fill_price=26.25, filled_at=_ago(1), order_type="stop_limit")
    assert db.insert_broker_stop_exit(broker_order_id="a948", **kw) is True
    assert db.insert_broker_stop_exit(broker_order_id="a948", **kw) is False
    assert db.insert_broker_stop_exit(broker_order_id="in-ledger", **kw) is False
    assert db.count_broker_stop_exits() == 1
    assert db.known_trade_order_ids(["in-ledger", "nope"]) == {"in-ledger"}


def test_calibration_closes_lot_on_broker_stop_exit_nee_regrade(tmp_path):
    """NEE: BUY 40 @89.81 stopped out by an unlogged GTC stop @87.38, then
    re-bought @81.60 and sold in two pieces. Without the stop exit, the
    re-entry's sales FIFO-matched the stale @89.81 lot."""
    db = _db(tmp_path)
    _add_trade(db, "NEE", "BUY", 40, 89.81, _ago(40), oid="b1")
    _add_trade(db, "NEE", "BUY", 40, 81.60, _ago(20), oid="b2")
    _add_trade(db, "NEE", "PARTIAL_SELL(80%)", 32, 87.39, _ago(10), oid="s1")
    _add_trade(db, "NEE", "SELL", 8, 87.0, _ago(5), oid="s2")
    # Without the broker stop fill: both exits hit the stale lot → n=2 → {}.
    assert db.compute_trade_calibration(lookback_days=45) == {}
    db.insert_broker_stop_exit(
        broker_order_id="stop-nee", symbol="NEE", qty=40, fill_price=87.38,
        filled_at=_ago(30), order_type="stop_limit",
    )
    cal = db.compute_trade_calibration(lookback_days=45)
    assert cal["n"] == 3
    # stop −2.7% (loss); both re-entry exits +6-7% (wins)
    assert cal["win_rate_pct"] == pytest.approx(66.7, abs=0.1)


def test_calibration_does_not_double_count_stop_exit_already_in_trades(tmp_path):
    db = _db(tmp_path)
    for i, sym in enumerate(("AAA", "BBB", "CCC")):
        _add_trade(db, sym, "BUY", 10, 100, _ago(20 + i), oid=f"b{i}")
        _add_trade(db, sym, "SELL", 10, 110, _ago(5 + i), oid=f"s{i}")
    # A broker_stop_exits row whose id later showed up in trades.
    db.conn.execute(
        "INSERT INTO broker_stop_exits (broker_order_id, symbol, qty, fill_price, filled_at) "
        "VALUES ('s0', 'AAA', 10, 110, ?)", (_ago(5),))
    db.conn.commit()
    assert db.compute_trade_calibration(lookback_days=45)["n"] == 3
    assert db.get_broker_stop_exits() == []


def test_calibration_dates_trail_stop_by_broker_fill_time(tmp_path):
    """A TRAIL_STOP placed 60d ago that the broker filled 2d ago is a
    RECENT exit (inside a 45d window), with hold measured to the fill."""
    db = _db(tmp_path)
    _add_trade(db, "XLP", "BUY", 61, 87.33, _ago(70), oid="b0")
    _add_trade(db, "XLP", "TRAIL_STOP", 61, 89.5, _ago(60), oid="t0",
               fill_qty=61, fill_price=89.97, fill_at=_ago(2))
    for i, sym in enumerate(("AAA", "BBB")):
        _add_trade(db, sym, "BUY", 10, 100, _ago(20 + i), oid=f"b{i + 1}")
        _add_trade(db, sym, "SELL", 10, 110, _ago(5 + i), oid=f"s{i + 1}")
    cal = db.compute_trade_calibration(lookback_days=45)
    assert cal["n"] == 3
    # hold days: XLP 68, AAA/BBB 15 each → mean ≈ 32.7
    assert cal["avg_hold_days"] == pytest.approx((68 + 15 + 15) / 3, abs=1.0)


def test_update_trade_fill_stores_fill_at_and_today_by_fill_time(tmp_path):
    db = _db(tmp_path)
    _add_trade(db, "XLP", "TRAIL_STOP", 61, 89.5, _ago(6), oid="t-xlp",
               fill_status="submitted")
    fill_ts = _today_utc(10)
    db.update_trade_fill("t-xlp", "filled", 61, 89.97, fill_at=fill_ts)
    row = db.get_trades(symbol="XLP")[0]
    assert row["fill_at"] == fill_ts
    assert db.get_trades(today_only=True, executed_only=True) == []
    today = db.get_trades(today_only=True, executed_only=True, by_fill_time=True)
    assert [t["symbol"] for t in today] == ["XLP"]
    # None keeps the stored value (COALESCE)
    db.update_trade_fill("t-xlp", "filled", 61, 89.97, fill_at=None)
    assert db.get_trades(symbol="XLP")[0]["fill_at"] == fill_ts


def test_reconcile_fills_passes_broker_filled_at(tmp_path):
    db = _db(tmp_path)
    _add_trade(db, "XLP", "TRAIL_STOP", 61, 89.5, _ago(6), oid="t-xlp",
               fill_status="submitted")
    p = _bare_pipeline(db)
    p.broker.get_order_fill_info.return_value = {
        "status": "filled", "filled_qty": 61.0, "filled_avg_price": 89.97,
        "filled_at": "2026-12-10 15:01:37",
    }
    p._reconcile_fills()
    row = db.get_trades(symbol="XLP")[0]
    assert row["fill_status"] == "filled"
    assert row["fill_at"] == "2026-12-10 15:01:37"


def _order(oid, symbol, *, side="sell", status="filled", qty=10, px=50.0,
           filled_at=None, order_type="stop_limit", legs=None):
    return SimpleNamespace(
        id=oid, symbol=symbol, side=SimpleNamespace(value=side),
        status=SimpleNamespace(value=status), filled_qty=str(qty),
        filled_avg_price=str(px), order_type=SimpleNamespace(value=order_type),
        filled_at=filled_at, legs=legs,
    )


@patch("src.execution.broker.TradingClient")
def test_broker_list_filled_sell_orders_flattens_and_filters(mock_tc_cls):
    from src.execution.broker import AlpacaBroker
    client = MagicMock()
    mock_tc_cls.return_value = client
    t = datetime(2026, 12, 10, 10, 1, 37, tzinfo=ET)
    leg = _order("leg1", "META", qty=7, px=696.11, filled_at=t)
    client.get_orders.return_value = [
        _order("p1", "META", side="buy", px=723.26, filled_at=t, order_type="limit", legs=[leg]),
        _order("o2", "BRK.B", qty=3, px=480.0, filled_at=t),
        _order("o3", "GME", status="canceled", filled_at=None),
        _order("o4", "XLP", qty=0, filled_at=t),
    ]
    b = AlpacaBroker(api_key="k", secret_key="s", paper=True)
    out = b.list_filled_sell_orders(datetime(2026, 9, 1, tzinfo=timezone.utc))
    assert [o["order_id"] for o in out] == ["leg1", "o2"]
    assert out[1]["symbol"] == "BRK-B"
    assert out[0]["filled_at"] == "2026-12-10 15:01:37"   # ET → naive UTC
    assert out[0]["order_type"] == "stop_limit"
    req = client.get_orders.call_args.kwargs["filter"]
    assert str(getattr(req.status, "value", req.status)) == "closed"
    client.get_orders.side_effect = RuntimeError("500")
    assert b.list_filled_sell_orders(datetime.now(timezone.utc)) is None


@patch("src.execution.broker.TradingClient")
def test_broker_get_order_fill_info_reports_filled_at(mock_tc_cls):
    from src.execution.broker import AlpacaBroker
    client = MagicMock()
    mock_tc_cls.return_value = client
    client.get_order_by_id.return_value = _order(
        "eb2f27fa-0000-4000-8000-000000000000", "XLP", qty=61, px=89.97,
        filled_at=datetime(2026, 12, 10, 15, 1, 37, tzinfo=timezone.utc),
    )
    b = AlpacaBroker(api_key="k", secret_key="s", paper=True)
    info = b.get_order_fill_info("eb2f27fa-0000-4000-8000-000000000000")
    assert info["filled_at"] == "2026-12-10 15:01:37"


def test_sync_broker_stop_exits_records_only_unlogged_non_sleeve(tmp_path):
    db = _db(tmp_path)
    _add_trade(db, "XLP", "TRAIL_STOP", 61, 89.5, _ago(6), oid="t-xlp")
    p = _bare_pipeline(db)
    ts = _ago(1)
    p.broker.list_filled_sell_orders.return_value = [
        {"order_id": "t-xlp", "symbol": "XLP", "qty": 61, "fill_price": 89.97,
         "filled_at": ts, "order_type": "stop_limit"},
        {"order_id": "gme1", "symbol": "GME", "qty": 81, "fill_price": 26.25,
         "filled_at": ts, "order_type": "stop_limit"},
        {"order_id": "sg1", "symbol": "SGOV", "qty": 100, "fill_price": 100.4,
         "filled_at": ts, "order_type": "limit"},
        {"order_id": "spy1", "symbol": "SPY", "qty": 5, "fill_price": 700.0,
         "filled_at": ts, "order_type": "stop_limit"},
        # a legacy discretionary SELL whose trades row has no broker id
        {"order_id": "legacy-mkt", "symbol": "NVDA", "qty": 5, "fill_price": 900.0,
         "filled_at": ts, "order_type": "market"},
    ]
    assert p._sync_broker_stop_exits() == 1
    # the in-ledger TRAIL_STOP gets its broker fill time back-filled
    assert db.get_trades(symbol="XLP")[0]["fill_at"] == ts
    rows = db.get_broker_stop_exits()
    assert [(r["broker_order_id"], r["symbol"]) for r in rows] == [("gme1", "GME")]
    # first run (empty table) sweeps a year; afterwards 95 days
    first_after = p.broker.list_filled_sell_orders.call_args_list[0].args[0]
    assert (datetime.now(timezone.utc) - first_after).days >= 364
    # second pass: XLP already dated → no per-order UPDATE issued
    with patch.object(db, "backfill_fill_at", wraps=db.backfill_fill_at) as bf:
        assert p._sync_broker_stop_exits() == 0      # idempotent
    bf.assert_not_called()
    second_after = p.broker.list_filled_sell_orders.call_args_list[1].args[0]
    assert (datetime.now(timezone.utc) - second_after).days == 95
    # broker query failure → 0, no exception
    p.broker.list_filled_sell_orders.return_value = None
    assert p._sync_broker_stop_exits() == 0
    p.broker.list_filled_sell_orders.side_effect = RuntimeError("boom")
    assert p._sync_broker_stop_exits() == 0


def test_order_ids_missing_fill_at_selects_only_filled_undated_rows(tmp_path):
    db = _db(tmp_path)
    _add_trade(db, "A", "SELL", 1, 10.0, _ago(3), oid="undated")
    _add_trade(db, "B", "SELL", 1, 10.0, _ago(3), oid="dated", fill_at=_ago(3))
    _add_trade(db, "C", "SELL", 1, 10.0, _ago(3), oid="open",
               fill_status="submitted")
    assert db.order_ids_missing_fill_at(
        ["undated", "dated", "open", "absent", None]) == {"undated"}
    assert db.order_ids_missing_fill_at([]) == set()


# ---------------------------------------------------------------------------
# #14 — evening stop-exit feed
# ---------------------------------------------------------------------------

def test_evening_stop_exit_feed_covers_late_trail_stop_and_unlogged_stop(tmp_path):
    db = _db(tmp_path)
    _add_trade(db, "XLP", "BUY", 61, 87.33, _ago(9), oid="b-xlp")
    _add_trade(db, "XLP", "TRAIL_STOP", 61, 89.5, _ago(6), oid="t-xlp",
               fill_qty=61, fill_price=89.97, fill_at=_today_utc(10))
    _add_trade(db, "GME", "BUY", 81, 25.0, _ago(8), oid="b-gme")
    db.insert_broker_stop_exit(broker_order_id="gme1", symbol="GME", qty=81,
                               fill_price=26.25, filled_at=_ago(2), order_type="stop_limit")
    db.insert_broker_stop_exit(broker_order_id="old1", symbol="MCD", qty=18,
                               fill_price=300.0, filled_at=_ago(20), order_type="stop_limit")
    db.insert_broker_stop_exit(broker_order_id="sg1", symbol="SGOV", qty=1,
                               fill_price=100.0, filled_at=_today_utc(11), order_type="limit")
    p = _bare_pipeline(db)
    rows = p._build_stop_exits_for_evening(lookback_days=5)
    by_sym = {r["symbol"]: r for r in rows}
    assert set(by_sym) == {"XLP", "GME"}
    assert by_sym["XLP"]["is_today"] is True
    assert by_sym["XLP"]["realized_pct"] == pytest.approx(3.02, abs=0.01)
    assert by_sym["XLP"]["source"].startswith("trailing stop")
    assert by_sym["GME"]["is_today"] is False
    assert by_sym["GME"]["entry_price"] == 25.0
    assert by_sym["GME"]["source"].startswith("broker stop_limit")


def test_evening_message_renders_stop_exits_and_explains_them():
    from src.agents.evening_analyst import EveningAnalystAgent
    agent = EveningAnalystAgent.__new__(EveningAnalystAgent)
    msg = agent.build_user_message(
        positions=[], macro_summary={}, total_value=100_000.0,
        daily_pnl=-123.45, daily_return_pct=-0.12,
        stop_exits=[{
            "symbol": "XLP", "qty": 61.0, "fill_price": 89.97, "entry_price": 87.33,
            "realized_pct": 3.02, "is_today": True, "fill_date_et": "2026-12-10",
            "source": "trailing stop (TRAIL_STOP)",
        }],
    )
    assert "### Stop exits filled today / recent (broker-triggered)" in msg
    assert "TODAY XLP: 61 sh stopped out @ $89.97" in msg
    assert "realized +3.02%" in msg
    assert "normal stop-out" in msg
    empty = agent.build_user_message(
        positions=[], macro_summary={}, total_value=1.0, daily_pnl=0.0,
        daily_return_pct=0.0,
    )
    assert "(none in the last few sessions)" in empty


def test_recent_sells_for_grading_still_excludes_trail_stops(tmp_path):
    """Stop exits are shown, not graded as discretionary SELLs."""
    db = _db(tmp_path)
    _add_trade(db, "XLP", "TRAIL_STOP", 61, 89.5, _today_utc(9), oid="t-xlp",
               fill_qty=61, fill_price=89.97, fill_at=_today_utc(10))
    p = _bare_pipeline(db)
    p.broker.get_latest_price.return_value = 90.0
    assert p._build_recent_sells_for_grading(lookback_days=2) == []


# ---------------------------------------------------------------------------
# #24 — per-position today's P&L, sweep note, reconciliation line
# ---------------------------------------------------------------------------

def test_evening_positions_show_intraday_pnl_and_sweep_note():
    from src.agents.evening_analyst import EveningAnalystAgent
    agent = EveningAnalystAgent.__new__(EveningAnalystAgent)
    ma = Position(symbol="MA", qty=7, avg_entry=600, current_price=661.33,
                  market_value=4629.31, unrealized_pnl=429.31,
                  unrealized_intraday_pnl=45.0, sector="Financial Services")
    msg = agent.build_user_message(
        positions=[ma], macro_summary={}, total_value=105_000.0,
        daily_pnl=-120.0, daily_return_pct=-0.11,
        sweep_note="Cash sweep (SGOV, rule-managed, counted as cash, NOT yours to trade): $82,853",
        pnl_reconciliation="P&L reconciliation (deterministic): residual $-2.00",
    )
    assert "Today: $+45.00 (+0.98%)" in msg
    assert "- [rule-managed] Cash sweep (SGOV" in msg
    assert "P&L reconciliation (deterministic)" in msg
    # SGOV is never a holdings row
    assert "- SGOV:" not in msg


def _sweep_pipeline():
    from src.config import CashSweepConfig
    from src.execution.cash_sweep import CashSweeper
    p = TradingPipeline.__new__(TradingPipeline)
    p.config = SimpleNamespace(cash_sweep=CashSweepConfig(enabled=True, symbol="SGOV"))
    p.broker = MagicMock()
    p.db = MagicMock()
    p.cash_sweeper = CashSweeper(pipeline=p)
    return p


def test_cash_sweep_note_flags_ex_dividend_drop():
    p = _sweep_pipeline()
    sgov = Position(symbol="SGOV", qty=816, avg_entry=100.5, current_price=100.41,
                    market_value=81_934.56, unrealized_pnl=-73.0,
                    unrealized_intraday_pnl=-249.0, sector="Unknown")
    note = p.cash_sweeper.note([sgov])
    assert note.startswith("Cash sweep (SGOV, rule-managed, counted as cash, NOT yours to trade)")
    assert "$81,935" in note and "today's P&L $-249.00 (-0.30%)" in note
    assert "ex-dividend" in note
    # Alpaca paper credited 1 of 5 SGOV distributions: the drop is not
    # "paid in cash separately", it is a NAV loss until a credit shows up.
    assert "paid in cash separately" not in note and "not a trading loss" not in note
    assert "not a trading decision" in note
    assert "NOT credited" in note and "real NAV loss" in note
    flat = sgov.model_copy(update={"unrealized_intraday_pnl": 8.0})
    assert "ex-dividend" not in p.cash_sweeper.note([flat])
    assert "currently empty" in p.cash_sweeper.note([])


def test_core_beta_note_includes_intraday_pnl():
    from src.config import CoreBetaConfig
    from src.execution.core_beta import CoreBetaSleeve
    p = TradingPipeline.__new__(TradingPipeline)
    p.config = SimpleNamespace(core_beta=CoreBetaConfig(enabled=True))
    p.core_beta_sleeve = CoreBetaSleeve(pipeline=p)
    spy = Position(symbol="SPY", qty=24, avg_entry=690, current_price=739.16,
                   market_value=17_739.84, unrealized_pnl=1179.84,
                   unrealized_intraday_pnl=168.72, sector="Broad")
    note = p.core_beta_sleeve.note([spy], 105_000.0)
    assert "today's P&L $+168.72" in note


def test_pnl_reconciliation_sums_positions_and_todays_exits(tmp_path):
    db = _db(tmp_path)
    # an exit today (vs prior close 100 → +2/sh × 10)
    _add_trade(db, "NEE", "SELL", 10, 102.0, _today_utc(10), oid="s1")
    p = _bare_pipeline(db)
    yday = et_today() - timedelta(days=1)
    p.broker.get_bars.return_value = [_bar(yday - timedelta(days=1), 99.0),
                                      _bar(yday, 100.0), _bar(et_today(), 103.0)]
    positions = [
        SimpleNamespace(symbol="SGOV", unrealized_intraday_pnl=-249.0),
        SimpleNamespace(symbol="SPY", unrealized_intraday_pnl=169.0),
        SimpleNamespace(symbol="XLP", unrealized_intraday_pnl=-41.0),
    ]
    line = p._build_pnl_reconciliation(positions, -123.45, [])
    # held −121 + realized +20 = −101; residual −22.45
    assert "$-121.00" in line and "$+20.00" in line and "$-101.00" in line
    assert "residual $-22.45 (post-close marks / dividends / fees)" in line


def _dec21(tmp_path):
    """12-21: 24 SPY held, 12 more bought @ 730.7167 (prior close 727.39,
    last 731.48); 89 SGOV sold @ 100.29. Broker intraday = 36 x 4.09."""
    db = _db(tmp_path)
    _add_trade(db, "SPY", "CORE_BETA_BUY", 12, 731.44, _today_utc(13), oid="c1",
               fill_qty=12, fill_price=730.716667)
    p = _bare_pipeline(db)
    yday = et_today() - timedelta(days=1)
    closes = {"SPY": 727.39, "SGOV": 100.29, "MA": 600.0, "NEE": 70.0}
    p.broker.get_bars.side_effect = lambda sym, lookback_days=10: (
        [_bar(yday, closes[sym])] if sym in closes else [])
    spy = Position(symbol="SPY", qty=36, avg_entry=710, current_price=731.48,
                   market_value=26_333.28, unrealized_pnl=773.0,
                   unrealized_intraday_pnl=147.24, sector="Broad")
    sgov = Position(symbol="SGOV", qty=780, avg_entry=100.3, current_price=100.295,
                    market_value=78_230.1, unrealized_pnl=-4.0,
                    unrealized_intraday_pnl=3.90, sector="Unknown")
    return db, p, [spy, sgov]


def test_pnl_reconciliation_nets_out_same_day_buys(tmp_path):
    _, p, positions = _dec21(tmp_path)
    line = p._build_pnl_reconciliation(positions, 111.22, [])
    # 24 x 4.09 + 12 x (731.48 - 730.716667) + 3.90 = 111.22 → nothing left over
    assert "$+111.22" in line and "$+151.14" not in line
    assert "residual $+0.00" in line or "residual $-0.00" in line


def test_pnl_reconciliation_same_day_round_trip(tmp_path):
    """Bought 10 NEE @ 71, sold them @ 72 (prior close 70): made $10, not the
    $20 the exit alone shows against the prior close."""
    db, p, _ = _dec21(tmp_path)
    db.conn.execute("DELETE FROM trades")
    _add_trade(db, "NEE", "BUY", 10, 71.0, _today_utc(10), oid="b", fill_qty=10, fill_price=71.0)
    _add_trade(db, "NEE", "SELL", 10, 72.0, _today_utc(12), oid="s", fill_qty=10, fill_price=72.0)
    line = p._build_pnl_reconciliation([], 10.0, [])
    assert "residual $+0.00" in line


def test_pnl_reconciliation_counts_unpriced_buys(tmp_path):
    db, p, positions = _dec21(tmp_path)
    p.broker.get_bars.side_effect = None
    p.broker.get_bars.return_value = []
    line = p._build_pnl_reconciliation(positions, 111.22, [])
    assert "1 buy(s) had no prior close" in line


def test_positions_today_pnl_excludes_move_before_todays_buy(tmp_path):
    db, p, positions = _dec21(tmp_path)
    _add_trade(db, "MA", "BUY", 7, 610.0, _today_utc(10), oid="b", fill_qty=7, fill_price=612.0)
    ma = Position(symbol="MA", qty=7, avg_entry=612, current_price=615,
                  market_value=4305.0, unrealized_pnl=21.0,
                  unrealized_intraday_pnl=105.0, sector="Financial Services")
    out = {x.symbol: x for x in p._net_out_todays_buys([*positions, ma])}
    assert out["SPY"].unrealized_intraday_pnl == pytest.approx(107.32, abs=0.01)
    assert out["MA"].unrealized_intraday_pnl == pytest.approx(21.0)
    assert out["SGOV"].unrealized_intraday_pnl == 3.90
    assert positions[0].unrealized_intraday_pnl == 147.24      # broker truth untouched
    # bought 10, only 4 still held → only those 4 are corrected
    _add_trade(db, "NEE", "BUY", 10, 71.0, _today_utc(10), oid="n", fill_qty=10, fill_price=71.0)
    nee = ma.model_copy(update={"symbol": "NEE", "qty": 4, "unrealized_intraday_pnl": 8.0})
    assert p._net_out_todays_buys([nee])[0].unrealized_intraday_pnl == 4.0


def test_rule_managed_fills_line(tmp_path):
    db, p, _ = _dec21(tmp_path)
    assert p._rule_managed_fills_line("SPY") == (
        " Today the rules bought 12 sh @ $730.72 (rule-driven, not a decision to grade).")
    assert p._rule_managed_fills_line("SGOV") == ""
    # sweep churn is netted into one figure
    _add_trade(db, "SGOV", "SWEEP_SELL", 89, 100.3, _today_utc(9), oid="w1",
               fill_qty=89, fill_price=100.29)
    _add_trade(db, "SGOV", "SWEEP_BUY", 20, 100.3, _today_utc(15), oid="w2",
               fill_qty=20, fill_price=100.31)
    assert "sold 69 sh net" in p._rule_managed_fills_line("SGOV")


def test_reviewer_sleeve_note_starts_at_todays_fill_price(tmp_path):
    """The close reviewer reads the same sleeve note hours after a midday
    sleeve buy: +$107.32 earned, not the broker's +$147.24."""
    from src.config import CoreBetaConfig
    from src.execution.core_beta import CoreBetaSleeve
    db, p, positions = _dec21(tmp_path)
    p.core_beta_sleeve = CoreBetaSleeve(pipeline=p)
    p.config.core_beta = CoreBetaConfig(enabled=True)
    p.config.cash_sweep = None
    ma = Position(symbol="MA", qty=7, avg_entry=600, current_price=615,
                  market_value=4305.0, unrealized_pnl=105.0,
                  unrealized_intraday_pnl=5.0, sector="Financial Services")
    p.broker.is_trading_day.return_value = True
    p.broker.get_session_close.return_value = None
    p.broker.get_account.return_value = {
        "cash": 1_000.0, "portfolio_value": 105_870.0, "last_equity": 105_759.0}
    p.broker.get_positions.return_value = [positions[0], ma]
    p.risk_engine = MagicMock()
    p.risk_engine.check_daily_loss.return_value = None
    for name in ("macro", "macro_store", "position_reviewer"):
        setattr(p, name, MagicMock())
    p.macro_store.load_last_state.return_value = None
    for name, value in (
        ("_drain_pending_protection_restores", None),
        ("_reconcile_orphan_pending_submits", None), ("_reconcile_stop_coverage", []),
        ("_sync_broker_stop_exits", None), ("_reconcile_fills", None),
        ("_force_delever", []), ("_cover_unintended_shorts", []),
        ("_auto_take_profit", []), ("_handle_ex_dividends", []),
        ("_run_news_update", None), ("_load_earnings_analyses", (None, [])),
        ("_midday_execute_llm_actions", []), ("_rebalance_core_beta", []),
        ("_build_position_facts", {}),
    ):
        setattr(p, name, MagicMock(return_value=value))
    p.position_reviewer.review.side_effect = RuntimeError("stop here")
    try:
        p.run_position_review("close")
    except RuntimeError:
        pass
    note = p.position_reviewer.review.call_args.kwargs["core_beta_note"]
    assert "today's P&L $+107.3" in note
    assert "Today the rules" not in note        # that line is evening-only


def test_run_evening_tells_llm_what_the_rules_traded(tmp_path):
    """12-21: the prompt said 'No trades today.' while the sleeve had grown
    by half, and the evening raised a false data-discrepancy flag."""
    from src.agents.base import AgentResult
    from src.config import CashSweepConfig, CoreBetaConfig
    from src.execution.cash_sweep import CashSweeper
    from src.execution.core_beta import CoreBetaSleeve
    db, p, positions = _dec21(tmp_path)
    p.core_beta_sleeve = CoreBetaSleeve(pipeline=p)
    p.cash_sweeper = CashSweeper(pipeline=p)
    p.config.core_beta = CoreBetaConfig(enabled=True)
    p.config.cash_sweep = CashSweepConfig(enabled=True, symbol="SGOV")
    p.config.llm.evening_analyst_model = "m"
    p.macro = MagicMock()
    p.macro.get_macro_summary.return_value = {}
    p.evening_analyst = MagicMock()
    p.evening_analyst.analyze.return_value = (
        None, AgentResult(raw_text="", tokens_used=0, model="m", user_message=""))
    for name in ("_drain_pending_protection_restores", "_reconcile_orphan_pending_submits",
                 "_reconcile_stop_coverage", "_sync_broker_stop_exits",
                 "_persist_evening_replay_inputs", "_maybe_run_quarterly_meta"):
        setattr(p, name, MagicMock(return_value=None))
    p._run_news_update = MagicMock(return_value=None)
    p._load_earnings_analyses = MagicMock(return_value=([], []))
    # The 12-share fill is only written to the ledger by evening's own
    # reconcile pass, so the notes must be built after it.
    db.conn.execute("UPDATE trades SET fill_status='submitted', fill_price=NULL, fill_qty=NULL")
    db.conn.commit()

    def _fills():
        db.conn.execute("UPDATE trades SET fill_status='filled', fill_qty=12, fill_price=730.716667")
        db.conn.commit()
    p._reconcile_fills = _fills
    p.broker.get_account.return_value = {"portfolio_value": 105_870.51, "last_equity": 105_759.29}
    p.broker.get_positions.return_value = positions
    p.broker.get_recent_daily_closes.return_value = []
    p.run_evening()
    kw = p.evening_analyst.analyze.call_args.kwargs
    assert "Today the rules bought 12 sh @ $730.72" in kw["core_beta_note"]
    assert "today's P&L $+107.3" in kw["core_beta_note"]
    assert "Today the rules" not in kw["sweep_note"]
    assert kw["today_trades"] == [] and kw["recent_buys"] == []


def test_pnl_reconciliation_counts_unpriced_exits(tmp_path):
    db = _db(tmp_path)
    _add_trade(db, "NEE", "SELL", 10, 102.0, _today_utc(10), oid="s1")
    p = _bare_pipeline(db)
    p.broker.get_bars.return_value = []
    line = p._build_pnl_reconciliation([], 5.0, [])
    assert "1 exit(s) had no prior close" in line


# ---------------------------------------------------------------------------
# #23 — reporting benchmark is SPY price return
# ---------------------------------------------------------------------------

def test_daily_csv_uses_unadjusted_spy_and_labels_price_return(monkeypatch):
    import pandas as pd
    from src import notifier
    seen = {}

    def _dl(*a, **k):
        seen.update(k)
        idx = pd.to_datetime(["2026-05-26", "2026-05-27"])
        return pd.DataFrame({"Close": [500.0, 505.0], "Adj Close": [490.0, 497.0]}, index=idx)

    monkeypatch.setattr("yfinance.download", _dl)
    raw = notifier.build_daily_csv([("2026-05-26", 100_000.0), ("2026-05-27", 100_500.0)])
    header = raw.decode().splitlines()[0]
    assert header.endswith("SPY Close,SPY Price Return %")
    assert seen.get("auto_adjust") is False
    assert "505.00" in raw.decode()      # raw close, not Adj Close


def test_market_get_unadjusted_closes(monkeypatch):
    import pandas as pd
    from src.data.market import MarketDataProvider
    seen = {}

    def _dl(*a, **k):
        seen.update(k)
        idx = pd.to_datetime(["2026-09-29", "2026-09-30", "2026-10-01"])
        return pd.DataFrame({"Close": [660.0, float("nan"), 666.0]}, index=idx)

    monkeypatch.setattr("src.data.market.yf.download", _dl)
    m = MarketDataProvider.__new__(MarketDataProvider)
    out = m.get_unadjusted_closes("SPY", date(2026, 9, 29), date(2026, 9, 30))
    assert out == [(date(2026, 9, 29), 660.0)]
    assert seen["auto_adjust"] is False


def test_digest_benchmark_prefers_price_return():
    from src.evolution.quarterly_digest import _period_performance
    db = MagicMock()
    db.get_daily_pnl.return_value = [
        {"date": "2026-09-29", "total_value": 100_000, "daily_pnl": 0, "daily_return_pct": 0},
        {"date": "2026-09-30", "total_value": 101_000, "daily_pnl": 1000, "daily_return_pct": 1.0},
    ]
    market = MagicMock()
    market.get_unadjusted_closes.return_value = [(date(2026, 9, 29), 600.0),
                                                 (date(2026, 9, 30), 606.0)]
    perf = _period_performance(db, market, date(2026, 9, 29), date(2026, 9, 30))
    assert perf["spy_return_pct"] == 1.0
    assert perf["spy_benchmark"] == "price_return"
    assert perf["alpha_vs_spy_pct"] == 0.0
    market.get_ohlcv.assert_not_called()


def test_digest_benchmark_falls_back_to_adjusted_with_label():
    from src.evolution.quarterly_digest import _period_performance
    db = MagicMock()
    db.get_daily_pnl.return_value = [
        {"date": "2026-09-29", "total_value": 100_000, "daily_pnl": 0, "daily_return_pct": 0},
        {"date": "2026-09-30", "total_value": 101_000, "daily_pnl": 1000, "daily_return_pct": 1.0},
    ]
    market = MagicMock()
    market.get_unadjusted_closes.return_value = []
    market.get_ohlcv.return_value = [SimpleNamespace(date=date(2026, 9, 29), close=600.0),
                                     SimpleNamespace(date=date(2026, 9, 30), close=612.0)]
    perf = _period_performance(db, market, date(2026, 9, 29), date(2026, 9, 30))
    assert perf["spy_return_pct"] == 2.0
    assert perf["spy_benchmark"] == "total_return_fallback"


# ---------------------------------------------------------------------------
# #34 — deterministic SELL tape grade
# ---------------------------------------------------------------------------

def _tape_bars(sell_day: date, after_closes: list[float], base: float = 100.0):
    pre = [_bar(sell_day - timedelta(days=20 - i), base) for i in range(20)]
    post = [_bar(sell_day + timedelta(days=i + 1), c) for i, c in enumerate(after_closes)]
    return pre + post


@pytest.mark.parametrize("t5_close,expected", [
    (108.0, "wrong"),       # +8% vs flat SPY, ATR 2% → 4 ATR
    (103.5, "premature"),   # +3.5% → 1.75 ATR
    (101.0, "correct"),
    (95.0, "correct"),
])
def test_sell_tape_grade_at_t5(t5_close, expected):
    sell_day = date(2026, 11, 2)
    p = _bare_pipeline()
    p.broker.get_bars.return_value = _tape_bars(sell_day, [100, 100, 100, 100, t5_close, 130])
    spy = _tape_bars(sell_day, [600] * 6, base=600.0)
    tape = p._compute_sell_tape_grade(
        {"symbol": "GME", "sell_date": "2026-11-02", "sell_price": 100.0,
         "current_price": 130.0}, spy,
    )
    assert tape["tape_grade"] == expected
    assert tape["tape_horizon_days"] == 5          # t+5 close, not the latest
    assert tape["tape_atr_pct"] == pytest.approx(2.0, abs=0.01)


def test_sell_tape_grade_nets_out_spy_on_the_same_bar_date():
    sell_day = date(2026, 11, 2)
    p = _bare_pipeline()
    p.broker.get_bars.return_value = _tape_bars(sell_day, [100, 101, 102, 103, 108.0])
    spy = _tape_bars(sell_day, [606, 612, 618, 624, 648.0], base=600.0)  # SPY +8%
    tape = p._compute_sell_tape_grade(
        {"symbol": "X", "sell_date": "2026-11-02", "sell_price": 100.0}, spy)
    assert tape["tape_move_vs_spy_pct"] == pytest.approx(0.0, abs=0.01)
    assert tape["tape_grade"] == "correct"        # pure beta is not a miss


@pytest.mark.parametrize("n_after", [0, 1, 4])
def test_sell_tape_grade_is_none_before_maturity(n_after):
    """Review of #34: evening grades a sell 0-2 days after the exit. A
    same-day sell has NO post-sell bar (get_bars ends today), so the old
    code marked the stock at the live quote and SPY at the sell-day close
    (spy_move = 0) — a +4% beta day graded 'premature'. Immature → None."""
    sell_day = date(2026, 11, 2)
    p = _bare_pipeline()
    p.broker.get_bars.return_value = _tape_bars(sell_day, [104.0] * n_after)
    spy = _tape_bars(sell_day, [624.0] * n_after, base=600.0)
    tape = p._compute_sell_tape_grade(
        {"symbol": "X", "sell_date": "2026-11-02", "sell_price": 100.0,
         "current_price": 104.0}, spy,
    )
    assert tape is None


def test_sell_tape_grade_is_none_without_spy_bar_for_the_t5_date():
    sell_day = date(2026, 11, 2)
    p = _bare_pipeline()
    p.broker.get_bars.return_value = _tape_bars(sell_day, [100, 100, 100, 100, 108.0])
    spy = _tape_bars(sell_day, [600] * 4, base=600.0)   # SPY one bar short
    assert p._compute_sell_tape_grade(
        {"symbol": "X", "sell_date": "2026-11-02", "sell_price": 100.0}, spy) is None
    assert p._compute_sell_tape_grade(
        {"symbol": "X", "sell_date": "2026-11-02", "sell_price": 100.0}, []) is None


def test_attach_tape_grades_strips_llm_values_without_broker_calls():
    p = _bare_pipeline()
    g = SellGrade(symbol="GME", sell_date="2026-11-02", sell_price=100.0,
                  current_price=109.0, pct_move_since_sell=9.0, grade="correct",
                  reason="thesis weakening", tape_grade="wrong",
                  tape_move_vs_spy_pct=9.0, tape_horizon_days=5)
    out = p._attach_tape_grades(
        [g], [{"symbol": "GME", "sell_date": "2026-11-02", "sell_price": 100.0}])
    assert out[0].grade == "correct"            # LLM grade untouched
    assert out[0].tape_grade is None            # code-owned field, LLM value dropped
    assert out[0].tape_horizon_days is None
    p.broker.get_bars.assert_not_called()       # too young to measure at evening
    assert p._attach_tape_grades([], []) == []


def _sell_grade_row(sym, d, llm="correct", **extra):
    return {"symbol": sym, "sell_date": d, "sell_price": 100.0,
            "current_price": 100.0, "pct_move_since_sell": 0.0,
            "grade": llm, "reason": "x", **extra}


def test_trade_grade_summary_measures_matured_sells_at_read_time():
    """Production shape: insights rows are written 0-2 days after each
    exit with no tape grade. The summary measures each sell once it has
    t+5 bars for both legs; younger sells fall back to the LLM grade."""
    today = et_today()
    old_day = today - timedelta(days=20)
    mid_day = today - timedelta(days=12)
    young_day = today - timedelta(days=1)
    p = _bare_pipeline()
    p._build_post_exit_reality = MagicMock(return_value=None)
    bars = {
        "GME": _tape_bars(old_day, [101, 102, 103, 104, 108.0, 110, 111]),
        "CCJ": _tape_bars(mid_day, [100, 100, 100, 100, 103.5]),
        "SPY": _tape_bars(old_day, [600.0] * 12, base=600.0),
        "NEW": _tape_bars(young_day, []),
    }
    # SPY must also cover CCJ's t+5 date
    spy_dates = {b.date for b in bars["SPY"]}
    for b in bars["CCJ"]:
        if b.date not in spy_dates:
            bars["SPY"].append(_bar(b.date, 600.0))
    bars["SPY"].sort(key=lambda b: b.date)
    calls = []

    def _get_bars(sym, lookback_days=45):
        calls.append((sym, lookback_days))
        return bars.get(sym, [])
    p.broker.get_bars.side_effect = _get_bars
    p.db.get_recent_insights.return_value = [
        {"date": young_day.isoformat(), "sell_grades_json": json.dumps(
            [_sell_grade_row("NEW", young_day.isoformat(), llm="premature")]),
         "buy_grades_json": "[]"},
        {"date": mid_day.isoformat(), "sell_grades_json": json.dumps(
            [_sell_grade_row("CCJ", mid_day.isoformat())]), "buy_grades_json": "[]"},
        {"date": old_day.isoformat(), "sell_grades_json": json.dumps(
            [_sell_grade_row("GME", old_day.isoformat())]), "buy_grades_json": "[]"},
    ]
    s = p._build_trade_grade_summary(lookback_days=14)
    # GME +8% vs flat SPY = wrong; CCJ +3.5% = premature; NEW = LLM premature
    assert s["sell_counts"] == {"correct": 0, "premature": 2, "wrong": 1}
    assert s["llm_sell_counts"] == {"correct": 2, "premature": 1, "wrong": 0}
    assert s["n_tape_graded"] == 2
    fetched = [c[0] for c in calls]
    assert "NEW" not in fetched                  # young sell: no bar fetch
    assert fetched.count("SPY") == 1             # SPY fetched once
    assert all(lb == p._TAPE_BARS_LOOKBACK_DAYS for _, lb in calls)


def test_trade_grade_summary_same_day_beta_move_is_not_premature():
    """The reviewer's exact repro: same-day sell at 100, stock and SPY both
    +4%. Read at any time before t+5 it carries no tape grade (LLM grade
    counts); at maturity with SPY matching, it is 'correct'."""
    p = _bare_pipeline()
    p._build_post_exit_reality = MagicMock(return_value=None)
    young = et_today()
    p.broker.get_bars.side_effect = lambda sym, lookback_days=45: (
        _tape_bars(young, [], base=600.0) if sym == "SPY" else _tape_bars(young, []))
    p.db.get_recent_insights.return_value = [
        {"date": young.isoformat(), "sell_grades_json": json.dumps(
            [_sell_grade_row("X", young.isoformat(), current_price=104.0)]),
         "buy_grades_json": "[]"},
    ]
    s = p._build_trade_grade_summary(lookback_days=14)
    assert s["n_tape_graded"] == 0
    assert s["sell_counts"] == {"correct": 1, "premature": 0, "wrong": 0}


def test_trade_grade_summary_stored_tape_grade_counts_only_when_matured():
    p = _bare_pipeline()
    p._build_post_exit_reality = MagicMock(return_value=None)
    p.broker.get_bars.return_value = []
    d = (et_today() - timedelta(days=1)).isoformat()
    p.db.get_recent_insights.return_value = [
        {"date": d, "sell_grades_json": json.dumps([
            _sell_grade_row("A", d, tape_grade="premature", tape_horizon_days=5),
            _sell_grade_row("B", d, tape_grade="wrong", tape_horizon_days=0),
            _sell_grade_row("C", d, tape_grade="wrong"),
        ]), "buy_grades_json": "[]"},
    ]
    s = p._build_trade_grade_summary(lookback_days=14)
    assert s["n_tape_graded"] == 1
    assert s["sell_counts"] == {"correct": 2, "premature": 1, "wrong": 0}


def test_trade_grade_summary_tape_repeat_lists_and_broker_failure():
    p = _bare_pipeline()
    p._build_post_exit_reality = MagicMock(return_value=None)
    p.broker.get_bars.side_effect = RuntimeError("alpaca down")
    rows = []
    for i, tape in enumerate(["premature", "premature", "wrong"]):
        d = (et_today() - timedelta(days=3 + i)).isoformat()
        rows.append({"date": d, "sell_grades_json": json.dumps(
            [_sell_grade_row("GME", d, tape_grade=tape, tape_horizon_days=5)]),
            "buy_grades_json": "[]"})
    old = (et_today() - timedelta(days=15)).isoformat()
    rows.append({"date": old, "sell_grades_json": json.dumps(
        [_sell_grade_row("CCJ", old)]), "buy_grades_json": "[]"})
    p.db.get_recent_insights.return_value = rows
    s = p._build_trade_grade_summary(lookback_days=14)   # never raises
    assert s["repeat_premature_symbols"] == ["GME"]
    assert s["n_tape_graded"] == 3
    assert s["sell_counts"]["correct"] == 1              # CCJ: LLM fallback

    from src.agents.position_reviewer import PositionReviewerAgent
    import inspect
    src = inspect.getsource(PositionReviewerAgent)
    assert "measured from the tape" in src
    assert "over 5 trading days" in src


# ---------------------------------------------------------------------------
# #28a — dead-man's check on early-close days
# ---------------------------------------------------------------------------

def _deadman_pipeline(tmp_path, monkeypatch, session_close):
    from src import decision_checkpoint
    monkeypatch.setattr(decision_checkpoint, "CHECKPOINT_DIR", tmp_path / "ckpt")
    p = _bare_pipeline()
    p.db.session_prefixes_logged_on.return_value = {"run"}
    p.db.agent_names_logged_on.return_value = {"portfolio_manager"}
    if isinstance(session_close, Exception):
        p.broker.get_session_close.side_effect = session_close
    else:
        p.broker.get_session_close.return_value = session_close
    return p


def test_deadman_drops_midday_and_close_on_half_day(tmp_path, monkeypatch):
    close = datetime.combine(et_today(), datetime.min.time(), tzinfo=ET).replace(hour=13)
    p = _deadman_pipeline(tmp_path, monkeypatch, close)
    assert p._expected_sessions_missing_today() == []


def test_deadman_keeps_midday_when_close_after_its_window_start(tmp_path, monkeypatch):
    close = datetime.combine(et_today(), datetime.min.time(), tzinfo=ET).replace(hour=14)
    p = _deadman_pipeline(tmp_path, monkeypatch, close)
    assert p._expected_sessions_missing_today() == ["midday"]


def test_deadman_regular_day_and_calendar_failure_keep_old_behaviour(tmp_path, monkeypatch):
    close = datetime.combine(et_today(), datetime.min.time(), tzinfo=ET).replace(hour=16)
    p = _deadman_pipeline(tmp_path, monkeypatch, close)
    assert p._expected_sessions_missing_today() == ["midday", "close"]
    for failure in (None, RuntimeError("calendar 500")):
        p = _deadman_pipeline(tmp_path, monkeypatch, failure)
        assert p._expected_sessions_missing_today() == ["midday", "close"]


# ---------------------------------------------------------------------------
# run_evening wiring
# ---------------------------------------------------------------------------

def test_run_evening_wires_stop_exits_reconciliation_and_tape_grades(monkeypatch):
    from src.agents.base import AgentResult
    from src.models import EveningReasoningChain, EveningReport
    p = TradingPipeline.__new__(TradingPipeline)
    p.broker = MagicMock()
    p.db = MagicMock()
    p.macro = MagicMock()
    p.evening_analyst = MagicMock()
    p.config = MagicMock()
    p.config.llm.evening_analyst_model = "test-model"
    p._run_news_update = MagicMock(return_value=None)
    p._load_earnings_analyses = MagicMock(return_value=([], []))
    p._persist_evening_replay_inputs = MagicMock()
    p._maybe_run_quarterly_meta = MagicMock(return_value=None)
    p._reconcile_fills = MagicMock()
    sells = [{"symbol": "GME", "sell_date": "2026-11-02", "sell_price": 100.0,
              "current_price": 109.0, "pct_move_since_sell": 9.0, "reasoning": ""}]
    p._build_recent_sells_for_grading = MagicMock(return_value=sells)
    p._sync_broker_stop_exits = MagicMock(return_value=0)
    p._build_stop_exits_for_evening = MagicMock(return_value=[{"symbol": "XLP"}])
    p._build_pnl_reconciliation = MagicMock(return_value="P&L reconciliation (deterministic): x")
    p._attach_tape_grades = MagicMock(side_effect=lambda g, s: g)
    p.broker.is_trading_day.return_value = True
    p.broker.get_account.return_value = {"portfolio_value": 1000.0, "last_equity": 900.0}
    p.broker.get_positions.return_value = []
    p.broker.get_recent_daily_closes.return_value = []
    p.db.get_trades.return_value = []
    p.db.get_latest_insights.return_value = None
    p.db.session_prefixes_logged_on.return_value = {"run", "midday", "close"}
    p.macro.get_macro_summary.return_value = {}
    rc = EveningReasoningChain(
        performance_attribution="a", outlook_retrospection="b",
        thesis_health_review="c", decision_quality_review="d",
        calibration_meta="e", market_regime_read="f", tomorrow_preparation="g",
    )
    g = SellGrade(symbol="GME", sell_date="2026-11-02", sell_price=100.0,
                  current_price=109.0, pct_move_since_sell=9.0, grade="correct",
                  reason="thesis weakening")
    p.evening_analyst.analyze.return_value = (
        EveningReport(reasoning_chain=rc, daily_summary="Up", lessons="n/a",
                      tomorrow_outlook="Watch", risk_rating="low", sell_grades=[g]),
        AgentResult(raw_text="{}", tokens_used=1, model="t", user_message="m"),
    )
    p.run_evening()
    p._sync_broker_stop_exits.assert_called_once()
    p.macro.get_macro_summary.assert_called_once_with(include_intraday=True)
    kw = p.evening_analyst.analyze.call_args.kwargs
    assert kw["stop_exits"] == [{"symbol": "XLP"}]
    assert kw["pnl_reconciliation"].startswith("P&L reconciliation")
    assert "sweep_note" in kw
    p._attach_tape_grades.assert_called_once()
    assert p._attach_tape_grades.call_args.args[1] == sells


@patch("src.execution.broker.TradingClient")
def test_broker_list_filled_sell_orders_keeps_partial_fill_then_cancel(mock_tc_cls):
    """A protective stop that sold shares while pending_cancel and then went
    canceled is still an exit of filled_qty (integration review 2026-12)."""
    from src.execution.broker import AlpacaBroker
    client = MagicMock()
    mock_tc_cls.return_value = client
    t = datetime(2026, 12, 10, 10, 1, 37, tzinfo=ET)
    partial = _order("pc1", "NEE", status="canceled", qty=4, px=71.5, filled_at=None)
    partial.canceled_at = t
    client.get_orders.return_value = [
        partial,
        _order("pc2", "GME", status="canceled", qty=0, filled_at=None),  # nothing sold
    ]
    b = AlpacaBroker(api_key="k", secret_key="s", paper=True)
    out = b.list_filled_sell_orders(datetime(2026, 9, 1, tzinfo=timezone.utc))
    assert [o["order_id"] for o in out] == ["pc1"]
    assert out[0]["qty"] == 4.0
    assert out[0]["filled_at"] == "2026-12-10 15:01:37"


@patch("src.execution.broker.TradingClient")
def test_broker_list_filled_sell_orders_paginates_past_limit(mock_tc_cls):
    from src.execution.broker import AlpacaBroker
    client = MagicMock()
    mock_tc_cls.return_value = client
    base = datetime(2026, 12, 10, 10, 0, 0, tzinfo=ET)

    def mk(i):
        o = _order(f"o{i}", "XLP", qty=1, px=80.0, filled_at=base)
        o.submitted_at = base.replace(minute=0) - timedelta(hours=i)
        return o

    page1 = [mk(i) for i in range(3)]
    page2 = [mk(i) for i in range(3, 5)]
    client.get_orders.side_effect = [page1, page2]
    b = AlpacaBroker(api_key="k", secret_key="s", paper=True)
    out = b.list_filled_sell_orders(datetime(2026, 1, 1, tzinfo=timezone.utc), limit=3)
    assert [o["order_id"] for o in out] == [f"o{i}" for i in range(5)]
    assert client.get_orders.call_count == 2
    second = client.get_orders.call_args_list[1].kwargs["filter"]
    assert second.until == page1[-1].submitted_at


def test_macro_fallback_summary_omits_confidence_and_shift_reason():
    """Built before _apply_sanity_checks may force confidence low / clear the
    shift — the summary must not carry the raw LLM values (integration
    review 2026-12: PM saw 'Confidence: low ... (high confidence)')."""
    m = MacroAnalysis(**_macro_payload(
        confidence="high", regime_shift=True,
        shift_reason="VIX spike above 30 with HY widening",
    ))
    assert "confidence" not in m.summary.lower()
    assert "VIX spike" not in m.summary
    assert "risk-on" in m.summary and "Credit tight" in m.summary
