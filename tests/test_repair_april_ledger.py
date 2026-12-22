"""scripts/repair_april_ledger.py — April 2026 trades rows without fill data."""
import importlib.util
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.storage.db import Database

_spec = importlib.util.spec_from_file_location(
    "repair_april_ledger",
    Path(__file__).resolve().parents[1] / "scripts" / "repair_april_ledger.py")
repair = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = repair      # dataclasses look their module up
_spec.loader.exec_module(repair)


def _order(oid, symbol, side, qty, created, status="filled", price=None, filled_qty=None,
           filled_at=None, limit=None, legs=None, type_="limit"):
    ts = datetime.fromisoformat(created).replace(tzinfo=timezone.utc)
    if filled_qty is None:
        filled_qty = qty if status == "filled" else 0
    return SimpleNamespace(
        id=oid, symbol=symbol, side=SimpleNamespace(value=side), qty=str(qty),
        created_at=ts, submitted_at=ts + timedelta(hours=26),   # queued over a weekend
        status=SimpleNamespace(value=status), filled_qty=str(filled_qty),
        filled_avg_price=None if price is None else str(price),
        filled_at=(datetime.fromisoformat(filled_at).replace(tzinfo=timezone.utc)
                   if filled_at else (ts + timedelta(hours=28) if filled_qty else None)),
        limit_price=limit, type=SimpleNamespace(value=type_), legs=legs,
    )


class FakeClient:
    """Only the two GETs exist: any other call is an AttributeError."""

    def __init__(self, orders, held=()):
        self.orders, self.held, self.filters = orders, held, []

    def get_orders(self, filter):
        self.filters.append(filter)
        return self.orders

    def get_all_positions(self):
        return [SimpleNamespace(symbol=s, qty=str(q)) for s, q in self.held]


ROWS = [
    # id, ts, symbol, action, qty, price
    (1, "2026-04-08 15:35:58", "AMZN", "BUY", 37, 213.77),        # expired
    (2, "2026-04-12 06:21:55", "NVDA", "BUY", 53, 188.63),
    (3, "2026-04-12 06:21:55", "IWM", "SELL", 27, 0.0),
    (4, "2026-04-12 06:53:42", "NVDA", "BUY", 53, 188.63),        # same order twice
    (5, "2026-04-07 16:02:50", "IWM", "BUY", 27, 251.08),
    (6, "2026-04-13 20:08:07", "NVDA", "SELL", 106, 189.0),       # canceled
    (7, "2026-04-13 20:14:41", "NVDA", "SELL", 106, 189.4),
]


def _orders():
    return [
        _order("o1", "AMZN", "buy", 37, "2026-04-08 15:35:58", status="expired"),
        _order("o4", "NVDA", "buy", 53, "2026-04-12 06:53:42", price=186.13),
        _order("o2", "NVDA", "buy", 53, "2026-04-12 06:21:55", price=186.30),
        _order("o3", "IWM", "sell", 27, "2026-04-12 06:21:55", price=260.61,
               filled_at="2026-04-13 13:36:15"),
        _order("o5", "IWM", "buy", 27, "2026-04-07 16:02:50", price=251.075),
        _order("o6", "NVDA", "sell", 106, "2026-04-13 20:08:07", status="canceled"),
        _order("o7", "NVDA", "sell", 106, "2026-04-13 20:14:40", price=191.88),
    ]


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "data" / "quant_agent.db"
    path.parent.mkdir()
    db = Database(str(path))
    db.initialize()
    db.conn.executemany(
        "INSERT INTO trades (id, timestamp, symbol, action, qty, price, reasoning, run_id) "
        "VALUES (?, ?, ?, ?, ?, ?, 'why', 'run-1')", ROWS)
    # a HOLD (NULL status by design) and a modern row must never be touched
    db.conn.execute("INSERT INTO trades (id, symbol, action, qty, price, timestamp) "
                    "VALUES (58, 'AAPL', 'HOLD', 0, 0, '2026-04-17 14:02:02')")
    db.conn.commit()
    db.close()
    return path


def _dump(path):
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM trades ORDER BY id")]
    conn.close()
    return rows


def _run(db_path, tmp_path, client, *flags):
    return repair.run(
        ["--db", str(db_path), "--backup-dir", str(tmp_path / "bk"), *flags],
        client=client, cache_dir=tmp_path / "cache")


def test_dry_run_is_the_default_and_writes_nothing(db_path, tmp_path, capsys):
    before = db_path.read_bytes()
    assert _run(db_path, tmp_path, FakeClient(_orders())) == 0
    assert db_path.read_bytes() == before and not (tmp_path / "bk").exists()
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "AMZN 37" in out                  # phantom lot, before
    assert "open lots after : none" in out


def test_apply_writes_only_the_fill_columns_from_the_real_order(db_path, tmp_path):
    before = _dump(db_path)
    assert _run(db_path, tmp_path, FakeClient(_orders()), "--apply") == 0
    after = _dump(db_path)
    assert len(after) == len(before)
    for b, a in zip(before, after):
        changed = {k for k in a if a[k] != b[k]}
        assert changed <= {"fill_status", "fill_qty", "fill_price", "fill_at",
                           "fill_reconciled_at"}
    row = {r["id"]: r for r in after}
    assert (row[1]["fill_status"], row[1]["fill_qty"], row[1]["fill_price"],
            row[1]["fill_at"]) == ("expired", 0, None, None)
    assert (row[3]["fill_status"], row[3]["fill_qty"], row[3]["fill_price"],
            row[3]["fill_at"]) == ("filled", 27, 260.61, "2026-04-13 13:36:15")
    # the two identical orders are told apart by time, not by list order
    assert (row[2]["fill_price"], row[4]["fill_price"]) == (186.30, 186.13)
    assert (row[6]["fill_status"], row[6]["fill_qty"]) == ("canceled", 0)
    assert row[58]["fill_status"] is None
    backups = list((tmp_path / "bk").glob("*.db"))
    assert len(backups) == 1 and _dump(backups[0]) == before


def test_rerun_is_a_no_op(db_path, tmp_path, capsys):
    client = FakeClient(_orders())
    assert _run(db_path, tmp_path, client, "--apply") == 0
    first = _dump(db_path)
    capsys.readouterr()
    assert _run(db_path, tmp_path, client, "--apply") == 0
    assert _dump(db_path) == first
    assert len(list((tmp_path / "bk").glob("*.db"))) == 1          # no second backup
    assert "nothing to change" in capsys.readouterr().out


def test_ambiguous_and_unmatched_rows_are_left_untouched(db_path, tmp_path, capsys):
    orders = _orders() + [_order("dup", "AMZN", "buy", 37, "2026-04-08 15:35:59",
                                 status="expired")]
    orders = [o for o in orders if o.id != "o6"]
    # AMZN stays an open lot the broker does not hold -> nothing at all is applied
    assert _run(db_path, tmp_path, FakeClient(orders), "--apply") == 1
    out = capsys.readouterr().out
    assert "AMBIGUOUS" in out and "NO ORDER" in out
    assert all(r["fill_status"] is None for r in _dump(db_path))
    # With AMZN held at the broker the other rows apply; those two stay NULL.
    assert _run(db_path, tmp_path, FakeClient(orders, held=[("AMZN", 37)]), "--apply") == 0
    row = {r["id"]: r for r in _dump(db_path)}
    assert row[1]["fill_status"] is None and row[6]["fill_status"] is None
    assert row[7]["fill_status"] == "filled"


def test_one_order_cannot_fill_two_rows(db_path, tmp_path):
    conn = sqlite3.connect(db_path)
    conn.execute("INSERT INTO trades (id, timestamp, symbol, action, qty, price) "
                 "VALUES (8, '2026-04-07 16:02:51', 'IWM', 'BUY', 27, 251.08)")
    conn.commit()
    conn.close()
    plan = repair.build_plan(repair.load_rows(sqlite3.connect(db_path)), _orders(), set())
    assert {p.row["id"]: p.verdict for p in plan if p.row["symbol"] == "IWM"} == {
        3: "MATCHED", 5: "AMBIGUOUS", 8: "AMBIGUOUS"}


def test_partial_fill_and_working_order(db_path):
    rows = [r for r in repair.load_rows(sqlite3.connect(db_path)) if r["id"] in (1, 5)]
    plan = repair.build_plan(rows, [
        _order("a", "AMZN", "buy", 37, "2026-04-08 15:35:58", status="canceled",
               price=213.5, filled_qty=10),
        _order("b", "IWM", "buy", 27, "2026-04-07 16:02:50", status="accepted")], set())
    by_id = {p.row["id"]: p for p in plan}
    assert by_id[1].values[:3] == ("canceled", 10, 213.5)
    assert by_id[5].verdict == "NOT TERMINAL" and by_id[5].values is None


def test_orders_already_in_the_ledger_are_not_candidates(db_path):
    rows = [r for r in repair.load_rows(sqlite3.connect(db_path)) if r["id"] == 5]
    plan = repair.build_plan(rows, _orders(), {"o5"})
    assert plan[0].verdict == "NO ORDER"


def test_refuses_to_apply_under_a_session_lock(db_path, tmp_path, capsys):
    (tmp_path / "cache" / "active-session.lock").mkdir(parents=True)
    assert _run(db_path, tmp_path, FakeClient(_orders()), "--apply") == 2
    assert "session lock" in capsys.readouterr().err
    assert all(r["fill_status"] is None for r in _dump(db_path))
    assert _run(db_path, tmp_path, FakeClient(_orders())) == 0      # dry run still allowed


def test_rolls_back_when_the_check_fails_inside_the_transaction(db_path, tmp_path, monkeypatch):
    real, calls = repair.replay_ledger, []

    def _replay(conn):
        calls.append(1)
        ledger = real(conn)
        if len(calls) >= 3:                 # before, simulated after, then the real one
            ledger.open_lots["AMZN"] = 37.0
        return ledger

    monkeypatch.setattr(repair, "replay_ledger", _replay)
    assert _run(db_path, tmp_path, FakeClient(_orders()), "--apply") == 1
    assert len(calls) >= 3
    assert all(r["fill_status"] is None for r in _dump(db_path))


def test_replay_agrees_with_compute_trade_calibration(tmp_path):
    db = Database(str(tmp_path / "t.db"))
    db.initialize()
    day = lambda n: (datetime.now(timezone.utc) - timedelta(days=n)).strftime("%Y-%m-%d %H:%M:%S")  # noqa: E731
    rows = [
        ("A", "BUY", 10, 100.0, day(60), "filled", 10, 101.0),
        ("A", "PARTIAL_SELL(40%)", 4, 110.0, day(50), "filled", 4, 111.0),
        ("A", "TRAIL_STOP", 6, 95.0, day(40), "filled", 6, 94.0),
        ("A", "TRAIL_STOP", 6, 95.0, day(39), "canceled", None, None),
        ("B", "BUY", 5, 50.0, day(30), None, None, None),
        ("B", "REDUCE", 2, 55.0, day(20), "filled", 2, 55.0),
        ("C", "BUY", 3, 20.0, day(10), "expired", None, None),
    ]
    db.conn.executemany(
        "INSERT INTO trades (symbol, action, qty, price, timestamp, fill_status, fill_qty, "
        "fill_price) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    db.conn.commit()
    db.insert_broker_stop_exit(broker_order_id="s1", symbol="B", qty=1, fill_price=45.0,
                               filled_at=day(5))
    ledger = repair.replay_ledger(db.conn)
    assert ledger.open_lots == {"B": 2.0}
    calib = db.compute_trade_calibration(lookback_days=100_000)
    assert ledger.stats() == {k: calib[k] for k in
                              ("n", "win_rate_pct", "avg_return_pct", "avg_hold_days")}


def test_query_covers_the_rows_and_a_full_page_is_refused(db_path, tmp_path):
    client = FakeClient(_orders())
    _run(db_path, tmp_path, client)
    f = client.filters[0]
    assert f.after < datetime(2026, 4, 7, 16, tzinfo=timezone.utc)
    assert f.until > datetime(2026, 4, 13, 21, tzinfo=timezone.utc)
    with pytest.raises(RuntimeError, match="page"):
        repair.fetch_orders(FakeClient(_orders() * 100), repair.load_rows(sqlite3.connect(db_path)))
