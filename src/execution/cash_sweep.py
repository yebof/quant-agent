"""Idle-cash sweep: park excess cash in a cash-like ETF, release it on demand.

Motivation (2026-07-16 forensics): the account sat at ~84% idle cash for
weeks while short-dated T-bills yielded 4%+. On a ~$100k book that is
~$300/month of risk-free carry left on the table — and unlike everything
else in this system, capturing it requires no forecast at all.

Design contract (mirrors CLAUDE.md 金额/仓位语义):

1. The sweep vehicle (default BOXX) is CASH-EQUIVALENT, never a position:
   - excluded from every LLM-facing view (PM / position_reviewer / evening
     builders) — the LLM never reasons about it, never sells it, never
     counts it toward exposure;
   - its market value counts as CASH in `_filter_hard_risk_decisions`
     (cash_only) and is excluded from net-exposure math, so parked cash can
     never block a legitimate BUY;
   - exempt from `_reconcile_stop_coverage` (it deliberately carries no
     protective stop — a T-bill-like ETF gapping 5% is not a scenario stops
     defend against);
   - `_force_delever` liquidates it FIRST (before any real long) when the
     account drifts into margin.
   A former vehicle (`cash_sweep.legacy_symbols`) keeps every one of these
   exemptions for as long as it is held, and sells before the current one.

2. Deterministic and zero-LLM. Three operations:
   - `fund_buys(ctx, planned_notional)` — before the BUY phase, sell just
     enough of the vehicle that raw cash covers the planned notional;
   - `migrate_legacy(ctx)` — first step of a session bookend: sell a held
     legacy vehicle and wait for the fill, so the steps below can spend it;
   - `park_excess(ctx)` — after a session's trading completes, buy the
     vehicle with cash above the configured reserve, minus the notional of
     any still-open BUY orders (Alpaca's `cash` does not subtract open-order
     holds; sweeping that cash would starve pending fills).

3. SELL discipline: funding sells go through
   `pipeline._submit_protected_sell` + `_finalize_pending_protections`,
   exactly like FORCE_DELEVER — the vehicle has no stops so the
   cancel/restore halves are no-ops, but the WAL bookkeeping stays uniform
   with every other SELL path (a future stop on the vehicle would be
   handled instead of orphaned).

4. Ledger isolation: trades are recorded as SWEEP_BUY / SWEEP_SELL. Those
   action names are deliberately ABSENT from every action-tuple consumer
   (evening grading, calibration, recent-sells builders), so parking churn
   never pollutes the learning loops.

Failure posture: every operation is best-effort and conservative. Any
uncertainty (broker query failed, non-finite numbers, open-order notional
unknowable) resolves to "do nothing this session" — an unswept dollar
costs basis points; an over-swept dollar can reject a real trade.
"""
import logging
import math
import time
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

# Raw-cash cushion added on top of planned BUY notional when deciding how
# much of the vehicle to liquidate — covers limit-price drift between
# sizing and fill. Generous is fine: leftover cash is re-parked at the
# session bookend.
_FUND_BUFFER_FRAC = 0.01
_FUND_BUFFER_MIN_USD = 50.0

# Limit-price paddings. The vehicle trades at ~1bp spreads; ±0.1% crosses
# the book immediately while still capping a pathological fill.
_BUY_LIMIT_PAD = 1.001
_SELL_LIMIT_PAD = 0.999

# Funding-sell convergence wait. The vehicles' marketable limits fill in
# ≤11s almost always, but 2 of 48 SGOV sells since July sat inside Alpaca's
# paper order handling for 46s (2026-10-15) and 101s (2026-12-21) — past the
# old waits, so the dependent BUY was skipped for the session. The wait
# returns as soon as the order is terminal, so normal sessions don't pay for
# the ceiling. Budget: a morning usually runs 7-10 min (slowest since
# 2026-10-19: 11.1); the worst case adds three full waits = 6.75 min → ~18
# min: the sweep funding in ExecutionStage (one shared window however many
# vehicles are sold), the legacy migration at the bookend, and ONE sleeve
# wait (selling it to fund BUYs and re-buying it at the bookend are mutually
# exclusive within a run). The wrapper kills at 20, so do not raise this
# further.
FUNDING_SELL_WAIT_S = 135.0
# The migration can always wait for the next session, so it never starts in a
# run that is already this old: 780 + migration 135 + sleeve funding 135 +
# sleeve BUY convergence 40 leaves ~110s before the kill.
_MIGRATE_LATEST_START_S = 780.0
# Vehicles that pay their yield out. BOXX accumulates it in the price.
_DISTRIBUTING_SYMBOLS = frozenset({"SGOV", "BIL"})
_SETTLED_ORDER_STATES = frozenset({
    "filled", "canceled", "cancelled", "expired", "rejected",
    "done_for_day", "replaced", "stopped", "suspended",
})


def settle_funding_sell(
    pipeline, *, order_id, symbol: str, qty: float, est_price: float,
    limit_price: float, context: str, timeout_s: float = FUNDING_SELL_WAIT_S,
) -> tuple[float, float]:
    """Wait for a vehicle funding SELL to converge; return
    ``(freed, pending_proceeds)``.

    ``freed`` is the ACTUAL cash released (filled_qty × filled_avg_price),
    not the order's notional. ``pending_proceeds`` is the expected proceeds
    of the still-open remainder (at the limit, a sell's floor) when the
    order is not yet terminal — callers may use it only to shrink a
    DOWNSTREAM funding need (never as spendable cash: if the open sell were
    later cancelled, BUYs sized on it would overdraw, breaking
    allow_margin=false). When the broker can't say what happened (fill info
    unavailable) this falls back to the pre-fix ``qty × est_price``
    estimate so behaviour is never worse than before.
    """
    broker = pipeline.broker
    status = None
    try:
        status = broker.wait_for_order_terminal(
            order_id, timeout_seconds=timeout_s,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("%s: wait for funding sell %s on %s failed: %s",
                       context, order_id, symbol, e)
    try:
        info = broker.get_order_fill_info(order_id)
    except Exception as e:  # noqa: BLE001
        logger.warning("%s: fill info for funding sell %s on %s failed: %s",
                       context, order_id, symbol, e)
        info = None
    if not isinstance(info, dict) or str(info.get("status") or "") == "invalid_id":
        if isinstance(status, str) and status and status.lower() not in _SETTLED_ORDER_STATES:
            # Known still-working, fill unknown → nothing confirmed freed.
            return 0.0, max(0.0, qty * limit_price)
        return qty * est_price, 0.0
    try:
        filled_qty = float(info.get("filled_qty") or 0)
    except (TypeError, ValueError):
        filled_qty = 0.0
    try:
        avg = float(info.get("filled_avg_price") or 0)
    except (TypeError, ValueError):
        avg = 0.0
    if not (math.isfinite(avg) and avg > 0):
        avg = est_price
    filled_qty = max(0.0, min(filled_qty, qty)) if math.isfinite(filled_qty) else 0.0
    freed = filled_qty * avg
    final_status = str(info.get("status") or status or "").lower()
    pending = 0.0
    if final_status not in _SETTLED_ORDER_STATES:
        pending = max(0.0, (qty - filled_qty) * limit_price)
        logger.warning(
            "%s: funding sell %s on %s not terminal after %.0fs (status=%s, "
            "filled %s/%s) — counting only the filled $%.0f; ~$%.0f still pending",
            context, order_id, symbol, timeout_s, final_status or "?",
            filled_qty, qty, freed, pending,
        )
    return freed, pending


class CashSweeper:
    """Pipeline-owned helper; all broker/DB access goes through `pipeline`."""

    def __init__(self, *, pipeline):
        self._pipeline = pipeline
        # Expected proceeds of the last funding sell that had not converged
        # when fund_buys returned (0.0 otherwise). ExecutionStage hands it to
        # core_beta.fund_buys so the sleeve isn't sold for cash the open
        # sweep sell already covers.
        self.last_funding_pending = 0.0

    # ---------- config / views ----------

    @property
    def _cfg(self):
        return getattr(getattr(self._pipeline, "config", None), "cash_sweep", None)

    def enabled(self) -> bool:
        # `is True` (not truthiness): tests stub pipeline.config with
        # MagicMock, whose auto-created attributes are truthy — a sweeping
        # MagicMock must read as DISABLED, never as configured-on.
        cfg = self._cfg
        return cfg is not None and getattr(cfg, "enabled", False) is True

    @property
    def symbol(self) -> str | None:
        cfg = self._cfg
        return getattr(cfg, "symbol", None) if cfg is not None else None

    @property
    def legacy_symbols(self) -> tuple[str, ...]:
        """Former vehicles still managed as cash until they are sold off."""
        syms = getattr(self._cfg, "legacy_symbols", None)
        return tuple(syms) if isinstance(syms, (list, tuple)) else ()

    @property
    def symbols(self) -> tuple[str, ...]:
        """Every rule-managed sweep ticker in liquidation order: legacy
        holdings first, the current vehicle last."""
        return (*self.legacy_symbols, self.symbol) if self.symbol else self.legacy_symbols

    def split_positions(self, positions):
        """(investable_positions, parked_positions).

        The investable list is what every LLM view and the risk engine
        should see; `parked` holds the sweep-vehicle positions in
        liquidation order (during a migration there are two).
        Disabled sweeper → passthrough (positions, []).
        """
        if not self.enabled() or not positions:
            return positions, []
        syms = self.symbols
        investable = [p for p in positions if getattr(p, "symbol", None) not in syms]
        parked = sorted(
            (p for p in positions if getattr(p, "symbol", None) in syms),
            key=lambda p: syms.index(p.symbol),
        )
        return investable, parked

    def parked_value(self, positions) -> float:
        """Market value of all parked vehicles (0.0 when none / non-finite)."""
        _, parked = self.split_positions(positions)
        total = 0.0
        for p in parked:
            try:
                mv = float(getattr(p, "market_value", 0.0))
            except (TypeError, ValueError):
                continue
            if math.isfinite(mv) and mv > 0:
                total += mv
        return total

    # SGOV's daily drift is ~0.01%; a drop this size on one day is the
    # monthly ex-dividend gap (~0.3%). Alpaca paper credited 1 of the 5
    # distributions due by 2026-12, so it usually IS a NAV loss.
    _EX_DIV_DROP_PCT = -0.15

    def note(self, positions, fills_line=None) -> str:
        """Rule-managed description for the evening prompt (audit 2026-12
        #24), one sentence per vehicle. The sweep is ~75% of NAV and hidden
        from every holdings list, so without it the evening could not
        reconcile NAV-level daily P&L (e.g. the 12-01 ex-dividend drop).
        Never a position row, never an invitation to trade it.

        ``fills_line(symbol)`` appends what the rules traded today. A legacy
        vehicle is mentioned only while held or traded today."""
        if not self.enabled():
            return ""
        _, parked = self.split_positions(positions)
        held = {p.symbol: p for p in parked}
        parts = []
        for sym in reversed(self.symbols):   # current vehicle first
            fills = fills_line(sym) if fills_line is not None else ""
            if sym != self.symbol and sym not in held and not fills:
                continue
            parts.append(self._note_one(sym, held.get(sym)) + fills)
        return " ".join(parts)

    def _note_one(self, symbol: str, parked) -> str:
        mv = self.parked_value([parked]) if parked is not None else 0.0
        head = f"Cash sweep ({symbol}, rule-managed, counted as cash, NOT yours to trade"
        if symbol != self.symbol:
            head += f"; former vehicle, being moved into {self.symbol}"
        head += ")"
        if mv <= 0:
            return f"{head}: currently empty."
        try:
            intraday = float(getattr(parked, "unrealized_intraday_pnl", 0.0) or 0.0)
        except (TypeError, ValueError):
            intraday = 0.0
        if not math.isfinite(intraday):
            intraday = 0.0
        base = mv - intraday
        pct = intraday / base * 100 if base > 0 else 0.0
        line = f"{head}: ${mv:,.0f}; today's P&L ${intraday:+,.2f} ({pct:+.2f}%)"
        if symbol in _DISTRIBUTING_SYMBOLS and pct <= self._EX_DIV_DROP_PCT:
            line += (
                " — a drop this size on a T-bill ETF is its monthly ex-dividend "
                "price gap, not a trading decision; this paper account has usually "
                "NOT credited the distribution, so count it as a real NAV loss "
                "unless a dividend credit appears"
            )
        return line + "."

    def reserve_usd(self, total_value: float) -> float:
        cfg = self._cfg
        if cfg is None or not math.isfinite(total_value) or total_value <= 0:
            return 0.0
        return total_value * cfg.reserve_pct / 100.0

    # ---------- shared SELL plumbing ----------

    def _working_sells(self, symbol: str) -> list[dict] | None:
        """SELL orders on `symbol` that may still fill, or None when the
        broker query failed. A week back covers a DAY order that was
        submitted after a close and queued over a long weekend."""
        after = datetime.now(timezone.utc) - timedelta(days=7)
        try:
            orders = self._pipeline.broker.list_recent_orders(symbol, "sell", after)
        except Exception as e:  # noqa: BLE001
            logger.warning("cash sweep: open-sell query failed for %s: %s", symbol, e)
            return None
        if not isinstance(orders, list):
            return None
        return [o for o in orders
                if str(o.get("status") or "").lower() not in _SETTLED_ORDER_STATES]

    def _working_proceeds(self, orders: list[dict], price: float) -> float:
        """Expected cash from the unfilled part of still-working SELLs."""
        total = 0.0
        for o in orders:
            info = self._pipeline.broker.get_order_fill_info(o["id"]) or {}
            left = float(o.get("qty") or 0) - float(info.get("filled_qty") or 0)
            total += max(0.0, left) * price * _SELL_LIMIT_PAD
        return total

    def _submit_sell(self, ctx, pos, qty: float, reasoning: str) -> dict | None:
        """Submit + ledger one vehicle SELL. Returns what `_settle` needs, or
        None when the broker did not take the order."""
        price = pos.current_price
        limit = round(price * _SELL_LIMIT_PAD, 2)
        sale = self._pipeline._submit_protected_sell(
            symbol=pos.symbol, qty=qty, limit_price=limit,
            reference_price=price, position_qty_before_sell=pos.qty,
            label="SWEEP_SELL",
        )
        if sale is None:
            return None
        order, prot = sale
        try:
            self._pipeline.db.insert_trade(
                symbol=pos.symbol, action="SWEEP_SELL", qty=qty, price=price,
                reasoning=reasoning, run_id=ctx.run_id,
                broker_order_id=order.get("id"), fill_status="submitted",
            )
        except Exception as e:  # noqa: BLE001 — ledger failure must not strand the fill wait
            logger.warning("cash sweep: insert_trade failed for SWEEP_SELL: %s", e)
        return {"symbol": pos.symbol, "qty": qty, "price": price, "limit": limit,
                "order": order, "prot": prot}

    def _settle(self, sells: list[dict], context: str) -> tuple[float, float]:
        """Converge submitted SELLs inside ONE FUNDING_SELL_WAIT_S window;
        (freed, pending) summed over them. Then finalize the protection
        bookkeeping (no-op for a stopless vehicle, but keeps the SELL
        discipline uniform; already waited → wait=False)."""
        freed = pending = 0.0
        started = time.monotonic()
        for i, s in enumerate(sells):
            left = FUNDING_SELL_WAIT_S
            if i:   # at least one real status poll for the later orders
                left = max(2.0, left - (time.monotonic() - started))
            f, p = settle_funding_sell(
                self._pipeline, order_id=s["order"].get("id"), symbol=s["symbol"],
                qty=s["qty"], est_price=s["price"], limit_price=s["limit"],
                context=context, timeout_s=left,
            )
            freed, pending = freed + f, pending + p
        self._pipeline._finalize_pending_protections(
            [s["prot"] for s in sells], context=context.upper(), wait=False,
        )
        return freed, pending

    def _breach_blocks(self, account: dict, total_value: float, what: str) -> bool:
        """True when the daily-loss breaker is active or unknowable.

        NEVER park (or migrate) on a daily-loss-breach day (audit round 2).
        The breach persists all day (P&L basis = last_equity), so parking
        after an emergency liquidation started a deterministic wash loop: the
        bookend buys ~99% of equity into the vehicle → the next intra tick's
        breaker EMERGENCY_SELLs it with a spurious 🚨 push → the next bookend
        parks again — 2-4 full-equity round trips per breach day, violating
        the no-new-orders-on-breach invariant."""
        try:
            last_equity = account.get("last_equity", total_value)
            breach = self._pipeline.risk_engine.check_daily_loss(
                last_equity, total_value - last_equity,
            )
        except Exception as e:  # noqa: BLE001 — unknowable breach state must not trade
            logger.warning("cash sweep: breach check failed (%s) — skipping "
                           "%s (conservative)", e, what)
            return True
        if breach is not None:
            logger.warning("cash sweep: daily-loss breaker active (%s) — no %s "
                           "on a breach day", breach.message, what)
            return True
        return False

    # ---------- migration (legacy vehicle → current vehicle) ----------

    def migrate_legacy(self, ctx) -> list[dict]:
        """Sell every held legacy vehicle and wait for the fill; returns the
        SELL orders. First step of a session bookend, so the sleeve rebalance
        and `park_excess` that follow — both re-read the broker — spend only
        cash that really arrived.

        Whatever does not fill in the wait stays working and is finished by a
        later bookend: that session sees the open order and submits nothing.
        Skips entirely when anything is uncertain — a legacy holding is
        still cash-equivalent, so waiting costs one day's yield at most.
        """
        if not self.enabled():
            return []
        legacy = self.legacy_symbols
        if not any(getattr(p, "symbol", None) in legacy for p in ctx.positions or []):
            return []
        age = (datetime.now(timezone.utc).replace(tzinfo=None)
               - ctx.started_at).total_seconds()
        if age > _MIGRATE_LATEST_START_S:
            logger.warning("cash sweep: run is %.0fs old — leaving the legacy "
                           "holding to a later session", age)
            return []
        broker = self._pipeline.broker
        try:
            account = broker.get_account()
            positions = broker.get_positions()
        except Exception as e:  # noqa: BLE001
            logger.warning("cash sweep: account refresh failed — skipping migration: %s", e)
            return []
        total_value = account.get("portfolio_value")
        if not (isinstance(total_value, (int, float)) and math.isfinite(total_value)):
            return []
        if self._breach_blocks(account, total_value, "legacy migration"):
            return []
        target_price = broker.get_latest_price(self.symbol)
        if not (isinstance(target_price, (int, float)) and target_price > 0):
            logger.warning("cash sweep: no price for %s — not selling the legacy "
                           "holding yet", self.symbol)
            return []
        sells = []
        for pos in self.split_positions(positions)[1]:
            if pos.symbol not in legacy:
                continue
            working = self._working_sells(pos.symbol)
            if working is None or working:
                logger.info("cash sweep: %s — not submitting another %s sell",
                            "open orders unknown" if working is None
                            else "a sell is still working", pos.symbol)
                continue
            qty = self._pipeline._full_sell_qty(pos.qty)
            if qty is None or not (math.isfinite(pos.current_price) and pos.current_price > 0):
                continue
            sell = self._submit_sell(
                ctx, pos, qty, f"cash sweep: moving {pos.symbol} into {self.symbol}")
            if sell is not None:
                sells.append(sell)
        if not sells:
            return []
        freed, pending = self._settle(sells, "cash sweep")
        logger.info("cash sweep: legacy migration released $%.0f (~$%.0f still pending)",
                    freed, pending)
        return [s["order"] for s in sells]

    # ---------- funding (un-park before BUYs) ----------

    def fund_buys(self, ctx, planned_notional: float) -> float:
        """Sell enough of the vehicles that raw cash covers `planned_notional`,
        a legacy holding before the current vehicle.

        Returns the estimated dollars freed (0.0 when nothing was done).
        Refreshes ctx.positions / ctx.cash / ctx.total_value from the broker
        after a fill so the BUY phase runs on truth.
        """
        self.last_funding_pending = 0.0
        if not self.enabled():
            return 0.0
        if not math.isfinite(planned_notional) or planned_notional <= 0:
            return 0.0
        _, parked = self.split_positions(ctx.positions)

        buffer_usd = max(_FUND_BUFFER_MIN_USD, planned_notional * _FUND_BUFFER_FRAC)
        cash = ctx.cash if math.isfinite(ctx.cash) else 0.0
        needed = planned_notional + buffer_usd - cash

        sells: list[dict] = []
        already_working = 0.0
        for pos in parked:
            if needed <= 0:
                break
            if pos.qty <= 0:
                continue
            price = pos.current_price
            if not (isinstance(price, (int, float)) and math.isfinite(price) and price > 0):
                logger.warning("cash sweep: no usable price for %s — skipping funding sell",
                               pos.symbol)
                continue
            # A sell from an earlier step/session is still working: its shares
            # are held and its cash is unconfirmed. Report it as pending and
            # fund from the next vehicle. (Unknown → submit; the broker
            # rejects a sell of held shares.)
            working = self._working_sells(pos.symbol)
            if working:
                already_working += self._working_proceeds(working, price)
                logger.info("cash sweep: a %s sell is still working — not "
                            "submitting another", pos.symbol)
                continue
            qty = math.ceil(needed / price)
            if qty >= pos.qty:
                qty = self._pipeline._full_sell_qty(pos.qty)
                if qty is None:
                    continue
            sell = self._submit_sell(ctx, pos, qty, (
                f"cash sweep: releasing parked cash to fund "
                f"${planned_notional:,.0f} of planned BUYs "
                f"(cash=${cash:,.0f}, buffer=${buffer_usd:,.0f})"
            ))
            if sell is None:
                continue
            sells.append(sell)
            needed -= qty * price
        self.last_funding_pending = already_working
        if not sells:
            return 0.0

        # Converge the funding sells BEFORE anything reads cash (audit 2026-12
        # #32) and count only what actually filled.
        freed, pending = self._settle(sells, "cash sweep")
        self.last_funding_pending += pending
        # Commit each snapshot the moment it's in hand (audit round 2): the
        # old order fetched account THEN positions and assigned ctx only after
        # both — a raise on the second call discarded the already-fetched
        # cash figure while `freed>0` told the BUY loop cash was released,
        # leaving ctx.cash at its stale pre-sale value.
        try:
            account = self._pipeline.broker.get_account()
            ctx.cash = account["cash"]
            ctx.total_value = account["portfolio_value"]
        except Exception as e:  # noqa: BLE001
            # Best-effort estimate keeps ctx coherent with freed > 0.
            ctx.cash = cash + freed
            logger.warning("cash sweep: account refresh after funding sell "
                           "failed (%s) — estimating cash=$%.2f", e, ctx.cash)
        try:
            ctx.positions = self._pipeline.broker.get_positions()
        except Exception as e:  # noqa: BLE001
            logger.warning("cash sweep: position refresh after funding sell failed: %s", e)
        logger.info(
            "cash sweep: released ~$%.0f from %s — post-refresh cash=$%.2f"
            "%s", freed,
            " + ".join(f"{self._pipeline._format_qty(x['qty'])} {x['symbol']}" for x in sells),
            ctx.cash,
            f" (~${pending:,.0f} still pending)" if pending > 0 else "",
        )
        return freed

    # ---------- parking (after a session's trading is done) ----------

    def park_excess(self, ctx) -> dict | None:
        """Buy the vehicle with cash above the reserve. Returns the order
        dict (with action=SWEEP_BUY) or None when nothing was parked.

        Always refreshes account state from the broker first — callers run
        this after an execution phase whose local cash bookkeeping is stale.
        """
        if not self.enabled():
            return None
        pipeline = self._pipeline
        # Read open-BUY holds BEFORE cash (review 2026-09-23): a fill landing
        # between the two reads is then both cash-reduced and hold-counted
        # (under-park, re-parked next bookend) instead of double-spent.
        pending = pipeline.broker.open_buy_notional()
        try:
            account = pipeline.broker.get_account()
            positions = pipeline.broker.get_positions()
        except Exception as e:  # noqa: BLE001
            logger.warning("cash sweep: account refresh failed — skipping park: %s", e)
            return None
        cash = account.get("cash")
        total_value = account.get("portfolio_value")
        if not (isinstance(cash, (int, float)) and math.isfinite(cash)):
            return None
        if not (isinstance(total_value, (int, float)) and math.isfinite(total_value)):
            return None
        ctx.positions = positions
        ctx.cash = cash
        ctx.total_value = total_value

        if self._breach_blocks(account, total_value, "park"):
            return None

        # Alpaca's `cash` does not subtract open-order holds. Sweeping cash
        # that a pending BUY limit needs would make its fill reject later.
        # Unknowable pending notional (query failure) → park nothing.
        if pending is None:
            logger.warning("cash sweep: open-order query failed — skipping park "
                           "(conservative: unknown pending BUY holds)")
            return None

        cfg = self._cfg
        excess = cash - self.reserve_usd(total_value) - pending
        if excess < cfg.min_order_usd:
            logger.info(
                "cash sweep: nothing to park (cash=$%.0f, reserve=$%.0f, "
                "pending BUYs=$%.0f, min order=$%.0f)",
                cash, self.reserve_usd(total_value), pending, cfg.min_order_usd,
            )
            return None

        price = pipeline.broker.get_latest_price(cfg.symbol)
        if not (isinstance(price, (int, float)) and price > 0 and math.isfinite(price)):
            logger.warning("cash sweep: no price for %s — skipping park", cfg.symbol)
            return None
        # Size against the LIMIT price (what a fill can actually cost), not
        # the quote — sizing on the quote could overdraw raw cash by the pad
        # amount when the reserve is configured thin (review finding; SWEEP
        # orders don't pass through the cash_only engine).
        limit_price = round(price * _BUY_LIMIT_PAD, 2)
        qty = int(excess / limit_price)
        if qty <= 0:
            return None
        # Write-ahead row before the broker call — same crash-recovery
        # pattern as ExecutionStage BUYs (orphan sweep matches on
        # fill_status='pending_submit').
        pending_row_id = pipeline.db.insert_trade(
            symbol=cfg.symbol, action="SWEEP_BUY", qty=qty, price=limit_price,
            reasoning=(
                f"cash sweep: parking idle cash (cash=${cash:,.0f}, "
                f"reserve=${self.reserve_usd(total_value):,.0f}, "
                f"pending BUYs=${pending:,.0f})"
            ),
            run_id=ctx.run_id, broker_order_id=None,
            fill_status="pending_submit",
        )
        order = pipeline.broker.submit_order(
            symbol=cfg.symbol, qty=qty, side="buy",
            limit_price=limit_price,
            stop_loss_price=None,   # cash-equivalent: deliberately stopless
            reference_price=price,
        )
        if not pipeline._order_accepted(order, cfg.symbol, "buy"):
            pipeline.db.mark_trade_submit_failed(pending_row_id)
            return None
        pipeline.db.confirm_trade_submitted(pending_row_id, broker_order_id=order.get("id"))
        if isinstance(order, dict):
            order.setdefault("action", "SWEEP_BUY")
        logger.info(
            "cash sweep: parked ~$%.0f into %s (%d sh @ limit $%.2f)",
            qty * price, cfg.symbol, qty, limit_price,
        )
        return order
