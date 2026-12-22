#!/usr/bin/env python3
"""One-off: give trades rows 1-57 (April 2026) their real Alpaca fill data.

Those rows predate fill reconciliation: broker_order_id and fill_status are
NULL, and readers treat NULL as executed. Buys that expired or were cancelled
therefore stay open lots forever, and the next exit of the same symbol is
measured against them (AMZN 91, ORCL 55, XLF 100, NVDA 32, XLI 30, AVGO 23,
META 16, IWM 27 on 2026-12-22).

Each row is matched to one Alpaca order by symbol, side, quantity and creation
time. A match sets fill_status / fill_qty / fill_price / fill_at from the
broker (plus fill_reconciled_at, as Database.update_trade_fill does). An order
that never filled gets the broker's own terminal status ('expired' or
'canceled', what _reconcile_fills writes) with fill_qty 0. Rows without exactly
one match are reported and left alone. No row is inserted or deleted, no other
column changes, and Alpaca is only read.

    set -a; source .env; set +a
    python scripts/repair_april_ledger.py                 # dry run (default)
    python scripts/repair_april_ledger.py --apply

The dry run applies the plan to an in-memory copy and prints the result.
--apply first repeats that, writes a verified backup, then updates the real DB
in one transaction which is rolled back unless the replayed ledger has no open
lot in a name the broker does not hold. A second run changes nothing.

Exit status: 0 done / nothing to change, 1 not applied, 2 session active.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.backup import DEFAULT_PRIMARY_DIR, BackupError, backup_database  # noqa: E402
from src.execution.broker import _from_alpaca_symbol, _utc_sql_timestamp  # noqa: E402
from src.storage.db import Database, _is_filled_trail_stop  # noqa: E402
from src.util.session_lock import lock_owner  # noqa: E402

FIRST_ID, LAST_ID = 1, 57
# The row was inserted right after submit_order returned; on the real data
# every order was created within 1s of its row.
MATCH_WINDOW_S = 15
PAGE_LIMIT = 500
TERMINAL_UNFILLED = {"canceled", "expired", "rejected", "done_for_day"}
STAT_KEYS = ("n", "win_rate_pct", "avg_return_pct", "avg_hold_days")


class LedgerCheckFailed(RuntimeError):
    pass


@dataclass
class PlanRow:
    row: dict
    verdict: str                    # MATCHED | AMBIGUOUS | NO ORDER | NOT TERMINAL
    orders: list
    values: tuple | None = None     # (fill_status, fill_qty, fill_price, fill_at)


@dataclass
class Ledger:
    open_lots: dict[str, float]
    closed: list[dict]
    unmatched_exits: dict[str, float] = field(default_factory=dict)

    def stats(self) -> dict:
        n = len(self.closed)
        if n < 3:
            return {}
        return {
            "n": n,
            "win_rate_pct": round(sum(c["ret"] > 0 for c in self.closed) / n * 100, 1),
            "avg_return_pct": round(sum(c["ret"] for c in self.closed) / n, 2),
            "avg_hold_days": round(sum(c["hold"] for c in self.closed) / n, 1),
        }


# ---------------------------------------------------------------- broker (GET)

def _value(obj, attr) -> str:
    v = getattr(obj, attr, None)
    return str(getattr(v, "value", v) or "").lower()


def _num(obj, attr) -> float:
    return float(getattr(obj, attr, None) or 0)


def fetch_orders(client, rows: list[dict]) -> list:
    """Orders around the rows' dates, entry-order legs nested."""
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest
    stamps = [_parse_utc(r["timestamp"]) for r in rows]
    # Alpaca filters on submitted_at, up to a weekend later than creation.
    orders = client.get_orders(filter=GetOrdersRequest(
        status=QueryOrderStatus.ALL, limit=PAGE_LIMIT, nested=True, direction="asc",
        after=min(stamps) - timedelta(days=1), until=max(stamps) + timedelta(days=4)))
    if len(orders) >= PAGE_LIMIT:
        raise RuntimeError(f"Alpaca returned a full page ({len(orders)}): order list may be cut")
    return orders


def held_symbols(client) -> dict[str, float]:
    return {_from_alpaca_symbol(p.symbol): float(p.qty) for p in client.get_all_positions()}


# ------------------------------------------------------------------- matching

def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts).replace(tzinfo=timezone.utc)


def _side(action: str) -> str:
    return "buy" if action == "BUY" else "sell"


def load_rows(conn: sqlite3.Connection) -> list[dict]:
    """The rows still without a status, as dicts. HOLD rows are NULL by design."""
    cur = conn.execute(
        "SELECT * FROM trades WHERE id BETWEEN ? AND ? AND action != 'HOLD' "
        "AND fill_status IS NULL ORDER BY id", (FIRST_ID, LAST_ID))
    names = [c[0] for c in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def known_order_ids(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute(
        "SELECT broker_order_id FROM trades WHERE broker_order_id IS NOT NULL "
        "UNION SELECT broker_order_id FROM broker_stop_exits")}


def build_plan(rows: list[dict], orders: list, known_ids: set[str]) -> list[PlanRow]:
    """One PlanRow per ledger row. Legs are never candidates: they were not
    submitted as a decision of their own."""
    pool = [o for o in orders if str(o.id) not in known_ids]
    candidates = {
        r["id"]: [o for o in pool
                  if _from_alpaca_symbol(o.symbol) == r["symbol"]
                  and _value(o, "side") == _side(r["action"])
                  and _num(o, "qty") == float(r["qty"])
                  and abs((o.created_at - _parse_utc(r["timestamp"])).total_seconds())
                  <= MATCH_WINDOW_S]
        for r in rows}
    claims: dict[str, int] = defaultdict(int)
    for found in candidates.values():
        for o in found:
            claims[str(o.id)] += 1

    plan = []
    for r in rows:
        found = candidates[r["id"]]
        if not found:
            plan.append(PlanRow(r, "NO ORDER", []))
        elif len(found) > 1 or claims[str(found[0].id)] > 1:
            plan.append(PlanRow(r, "AMBIGUOUS", found))
        else:
            order = found[0]
            status, qty = _value(order, "status"), _num(order, "filled_qty")
            if status != "filled" and status not in TERMINAL_UNFILLED:
                plan.append(PlanRow(r, "NOT TERMINAL", found))
                continue
            values = (
                (status, qty, _num(order, "filled_avg_price"),
                 _utc_sql_timestamp(order.filled_at))
                if qty > 0 else (status, 0, None, None))
            plan.append(PlanRow(r, "MATCHED", found, values))
    return plan


def untracked_fills(orders: list, plan: list[PlanRow], known_ids: set[str]) -> list:
    """Filled broker orders (legs included) no ledger row stands for."""
    used = {str(o.id) for p in plan for o in p.orders} | known_ids
    flat = [x for o in orders for x in (o, *(getattr(o, "legs", None) or []))]
    return [o for o in flat if _num(o, "filled_qty") > 0 and str(o.id) not in used]


# --------------------------------------------------------------------- ledger

def apply_plan(conn: sqlite3.Connection, plan: list[PlanRow]) -> int:
    changed = 0
    for p in plan:
        if p.values is None:
            continue
        cur = conn.execute(
            "UPDATE trades SET fill_status = ?, fill_qty = ?, fill_price = ?, fill_at = ?, "
            "fill_reconciled_at = datetime('now') WHERE id = ? AND fill_status IS NULL",
            (*p.values, p.row["id"]))
        changed += cur.rowcount
    return changed


def replay_ledger(conn: sqlite3.Connection) -> Ledger:
    """The FIFO of Database.compute_trade_calibration over full history, which
    does not expose its open lots. `check_replay` compares the two."""
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT symbol, action, qty, price, fill_qty, fill_price, fill_status, "
        "CASE WHEN action = 'TRAIL_STOP' THEN COALESCE(fill_at, timestamp) "
        "ELSE timestamp END AS timestamp FROM trades "
        f"WHERE {Database._executed_trade_predicate()} "
        "UNION ALL SELECT symbol, 'BROKER_STOP_EXIT', qty, fill_price, qty, fill_price, "
        "'filled', filled_at FROM broker_stop_exits WHERE broker_order_id NOT IN "
        "(SELECT broker_order_id FROM trades WHERE broker_order_id IS NOT NULL) "
        "ORDER BY timestamp").fetchall()
    lots: dict[str, list[list]] = defaultdict(list)
    closed: list[dict] = []
    unmatched: dict[str, float] = defaultdict(float)
    for r in rows:
        action = r["action"] or ""
        qty = float(r["fill_qty"] or r["qty"] or 0)
        price = float(r["fill_price"] or r["price"] or 0)
        if qty <= 0 or price <= 0:
            continue
        when = datetime.fromisoformat(r["timestamp"])
        if action == "BUY":
            lots[r["symbol"]].append([qty, price, when])
        elif (action.startswith(("SELL", "PARTIAL_SELL"))
              or action in ("EMERGENCY_SELL", "FORCE_DELEVER", "REDUCE", "TAKE_PROFIT",
                            "BROKER_STOP_EXIT")
              or _is_filled_trail_stop(r, action)):
            queue = lots[r["symbol"]]
            while qty > 1e-9 and queue:
                lot = queue[0]
                used = min(lot[0], qty)
                closed.append({"symbol": r["symbol"], "ret": (price / lot[1] - 1) * 100,
                               "hold": max(0, (when - lot[2]).days)})
                lot[0] -= used
                qty -= used
                if lot[0] <= 1e-9:
                    queue.pop(0)
            if qty > 1e-9:
                unmatched[r["symbol"]] += qty
    return Ledger({s: sum(lot[0] for lot in q) for s, q in sorted(lots.items()) if q},
                  closed, dict(unmatched))


def calibration(conn: sqlite3.Connection, lookback_days: int) -> dict:
    """The real reader, on this connection (no schema work, nothing written)."""
    conn.row_factory = sqlite3.Row
    db = Database(":memory:")
    db.conn = conn
    return db.compute_trade_calibration(lookback_days=lookback_days)


def check_replay(conn: sqlite3.Connection, ledger: Ledger) -> None:
    real = calibration(conn, 100_000)
    if ledger.stats() != {k: real[k] for k in STAT_KEYS if k in real}:
        raise LedgerCheckFailed("ledger replay disagrees with compute_trade_calibration")


def check_flat(ledger: Ledger, held: dict[str, float]) -> None:
    phantom = {s: q for s, q in ledger.open_lots.items() if s not in held}
    if phantom:
        raise LedgerCheckFailed(f"open lots in names the broker does not hold: {_lots(phantom)}")


# --------------------------------------------------------------------- report

def _lots(lots: dict[str, float]) -> str:
    return ", ".join(f"{s} {q:g}" for s, q in lots.items()) or "none"


def _calib(c: dict) -> str:
    return (f"n={c['n']} win={c['win_rate_pct']}% avg={c['avg_return_pct']:+.2f}% "
            f"hold={c['avg_hold_days']}d" if c else "fewer than 3 closed trades")


def print_plan(plan: list[PlanRow]) -> None:
    print(f"{'id':>3} {'row timestamp':<19} {'sym':<5} {'action':<17} {'qty':>5}  "
          f"{'verdict':<12} {'order':<8} {'created':<8} {'status':<8} {'filled':>6} "
          f"{'price':>10}  filled_at (UTC)")
    for p in plan:
        r = p.row
        line = (f"{r['id']:>3} {r['timestamp']:<19} {r['symbol']:<5} {r['action']:<17} "
                f"{r['qty']:>5g}  {p.verdict:<12}")
        if p.values:
            status, qty, price, at = p.values
            line += (f" {str(p.orders[0].id)[:8]:<8} {p.orders[0].created_at:%H:%M:%S} "
                     f"{status:<8} {qty:>6g} {price if price is not None else '-':>10}  {at or '-'}")
        elif p.orders:
            line += " " + ", ".join(f"{str(o.id)[:8]}({_value(o, 'status')})" for o in p.orders)
        print(line)


def print_state(label: str, conn: sqlite3.Connection, ledger: Ledger) -> None:
    print(f"\nopen lots {label}: {_lots(ledger.open_lots)}")
    print(f"exits without a buy lot {label}: {_lots(ledger.unmatched_exits)}")
    for days in (30, 45, 90, 100_000):
        name = "all" if days == 100_000 else f"{days}d"
        print(f"calibration {name:>4} {label}: {_calib(calibration(conn, days))}")


# ----------------------------------------------------------------------- main

def _live_client():
    from src.config import load_config
    from src.execution.broker import AlpacaBroker
    config = load_config(PROJECT_ROOT / "config" / "settings.yaml")
    return AlpacaBroker(config.api_keys.alpaca_key, config.api_keys.alpaca_secret,
                        paper=config.alpaca.paper).client


def _apply(db_path: Path, plan: list[PlanRow], held: dict[str, float]) -> Ledger:
    """One transaction; anything unexpected rolls it back."""
    expected = sum(p.values is not None for p in plan)
    conn = sqlite3.connect(f"file:{db_path}?mode=rw", uri=True, timeout=30, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            changed = apply_plan(conn, plan)
            if changed != expected:
                raise LedgerCheckFailed(f"{changed} rows updated, {expected} planned")
            ledger = replay_ledger(conn)
            check_replay(conn, ledger)
            check_flat(ledger, held)
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        return ledger
    finally:
        conn.close()


def run(argv: list[str] | None = None, client=None, cache_dir: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="show the plan only (default)")
    mode.add_argument("--apply", action="store_true", help="write the DB")
    parser.add_argument("--db", type=Path, default=PROJECT_ROOT / "data" / "quant_agent.db")
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_PRIMARY_DIR / "manual")
    args = parser.parse_args(argv)
    db_path = args.db.resolve()

    def _locked() -> bool:
        owner = lock_owner(cache_dir)
        if owner is not None:
            print(f"REFUSED: a session lock is held ({owner}); run again later.", file=sys.stderr)
        return owner is not None

    if args.apply and _locked():
        return 2

    print(f"{'APPLY' if args.apply else 'DRY RUN'}  db={db_path}")
    copy = sqlite3.connect(":memory:")
    live = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    try:
        live.backup(copy)
    finally:
        live.close()

    rows = load_rows(copy)
    if not rows:
        print(f"All rows {FIRST_ID}-{LAST_ID} already have a fill status: nothing to change.")
        print_state("now   ", copy, replay_ledger(copy))
        return 0

    client = client or _live_client()
    orders, held, known = fetch_orders(client, rows), held_symbols(client), known_order_ids(copy)
    plan = build_plan(rows, orders, known)
    print_plan(plan)
    counts: dict[str, int] = defaultdict(int)
    for p in plan:
        counts[p.values[0] if p.values else p.verdict] += 1
    print("\nplan: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for o in untracked_fills(orders, plan, known):
        print(f"broker fill with no ledger row (reported only): {o.symbol} {_value(o, 'side')} "
              f"{_num(o, 'filled_qty'):g} @ {_num(o, 'filled_avg_price')} "
              f"{_utc_sql_timestamp(o.filled_at)} order {str(o.id)[:8]}")
    print(f"broker holds: {_lots(held)}")

    try:
        before = replay_ledger(copy)
        check_replay(copy, before)
        print_state("before", copy, before)
        apply_plan(copy, plan)
        after = replay_ledger(copy)
        check_replay(copy, after)
        print_state("after ", copy, after)
        check_flat(after, held)
        if not any(p.values for p in plan):
            print("\nNo row could be matched: nothing to change.")
            return 0
        if not args.apply:
            print("\nCheck passed on the in-memory copy. DRY RUN: nothing written.")
            return 0
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = args.backup_dir / f"quant_agent-pre-april-repair-{stamp}.db"
        backup_database(db_path, backup)
        print(f"\nbackup (integrity_check ok): {backup}")
        if _locked():
            return 2
        final = _apply(db_path, plan, held)
    except (LedgerCheckFailed, BackupError) as exc:
        print(f"\nNOT APPLIED: {exc}", file=sys.stderr)
        return 1
    print(f"APPLIED {sum(p.values is not None for p in plan)} rows. "
          f"Open lots now: {_lots(final.open_lots)}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
