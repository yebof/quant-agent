import logging
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from datetime import date

import yfinance as yf
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest, LimitOrderRequest, StopLimitOrderRequest,
    TakeProfitRequest, StopLossRequest,
)
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, QueryOrderStatus

from src.models import Position, _ALLOWED_SECTORS, _SECTOR_ALIASES

logger = logging.getLogger(__name__)

# Calendar-lookup retry (2026-09-22 review). alpaca-py only retries 429/504;
# a 500 / connection error / 30s timeout surfaces immediately. 3 attempts
# with 2s → 4s backoff (~6s worst case) ride out a blip; tests set the base
# to 0.
_CALENDAR_RETRY_ATTEMPTS = 3
_CALENDAR_RETRY_BASE_S = 2.0

# Index ETFs that have no single sector — bucket them as "Broad".
_INDEX_ETFS = {"SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "IVV"}

# Sector / thematic ETFs → their canonical sector bucket.
#
# WHY (2026-07-16 audit): yfinance's `.info` carries no `sector` key for ETFs,
# so _get_sector fell through to "Unknown" for every one of them. Two silent
# failures followed: (1) `max_sector_pct` is gated on `new_sector != "Unknown"`
# (risk/rules.py), so a BUY of XLV/SMH/... skipped the sector cap ENTIRELY;
# (2) a held ETF carries sector="Unknown", so it contributed $0 to the sector
# bucket of a same-sector single name — a book that is 30% XLV would let an
# LLY BUY through as if Healthcare exposure were zero. Both directions of the
# cap were dead for these symbols despite the universe being ~20% ETFs.
#
# Deterministic table, consulted BEFORE the network fetch: an ETF's sector is
# a fact about the product, not something to rediscover per process.
_ETF_SECTORS = {
    # SPDR sector suite
    "XLF": "Financial Services", "XLE": "Energy", "XLV": "Healthcare",
    "XLI": "Industrials", "XLP": "Consumer Defensive", "XLY": "Consumer Cyclical",
    "XLU": "Utilities", "XLRE": "Real Estate", "XLB": "Basic Materials",
    "XLK": "Technology", "XLC": "Communication Services",
    # Semiconductor / AI thematics
    "SMH": "Technology", "SOXX": "Technology", "DRAM": "Technology",
    "CHPX": "Technology",
    # Inverse / leveraged index ETFs track a BROAD index — they have no sector
    # of their own. (Their leverage is handled separately by the signed/gross
    # multipliers in risk/rules.py.)
    "SH": "Broad", "SDS": "Broad", "PSQ": "Broad", "SQQQ": "Broad",
    # 2026-09-24 universe expansion. Macro hedges (gold, duration, bitcoin)
    # and international index ETFs have no single sector — "Broad" keeps
    # them inside the sector-cap machinery instead of "Unknown"-exempt.
    "GLD": "Broad", "TLT": "Broad", "IBIT": "Broad",
    "EFA": "Broad", "EEM": "Broad", "FXI": "Broad", "INDA": "Broad", "EWJ": "Broad",
    "XBI": "Healthcare", "URA": "Energy",
    # Cash-sweep vehicles (T-bill / box-spread ETFs)
    "SGOV": "Broad", "BOXX": "Broad",
}

# Default HTTP timeout for ALL Alpaca SDK calls (connect, read).
# Without this, a stalled TCP connection to the broker can hang the process
# for hours under launchd — observed 2026-04-17 when the evening job sat for
# 13+ hours at the very first broker call.
_BROKER_HTTP_TIMEOUT = 30.0
_SECTOR_LOOKUP_TIMEOUT_S = 10  # per-symbol ceiling on yfinance .info hang in _get_sector


# Class-share tickers: the system (universe, yfinance, DB, prompts) uses the
# dash form `BRK-B`; Alpaca only knows `BRK.B` and rejects the dash form with
# "invalid symbol" / `asset "BRK-B" not found`. Without translation BRK-B was
# untradeable from the day it joined the universe (2026-04-12) — every BUY
# went `submit_failed` (05-19, 10-16) after its quote lookup had already
# failed. Translate at this boundary only: dash → dot on every symbol we send
# to Alpaca, dot → dash on every symbol Alpaca hands back, so a held BRK.B
# still matches `BRK-B` everywhere upstream.
def _to_alpaca_symbol(symbol: str) -> str:
    return symbol.replace("-", ".") if symbol else symbol


def _from_alpaca_symbol(symbol: str) -> str:
    return symbol.replace(".", "-") if symbol else symbol


def _utc_sql_timestamp(value) -> str | None:
    """Broker timestamp (datetime or ISO string) → naive-UTC
    'YYYY-MM-DD HH:MM:SS', the format SQLite's datetime('now') writes into
    trades.timestamp — so fill times sort/compare against it as strings.
    None on anything unparseable."""
    from datetime import datetime as _dt, timezone as _tz
    if value is None or value == "":
        return None
    dt = value
    if isinstance(value, str):
        try:
            dt = _dt.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(dt, _dt):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_tz.utc)
    return dt.astimezone(_tz.utc).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")


# Screener junk filter (2026-12 audit). Alpaca's market-movers screener is
# dominated by Nasdaq 5-letter warrants / rights / units (ALVOW, OGGWZ,
# EURKR, BKHAU — 9 of 15 gainers on 2026-12-12), double-W warrants
# (BGLWW), preferreds (AHT.PRH / AHT-PRI) and when-issued / rights-when-
# issued lines (NMCO.RTWI). Alpaca's asset metadata says tradable=True /
# US_EQUITY for every one of them, so only the symbol shape tells them
# apart. Matched on the RAW Alpaca symbol (before `_from_alpaca_symbol`);
# dotted class shares (BRK.B, BF.A) are untouched.
_NON_EQUITY_DOT_SUFFIXES = (".WS", ".WSA", ".WSB", ".U", ".UN", ".RT", ".WI", ".RTWI")
_NASDAQ_DERIVATIVE_RE = re.compile(r"[A-Z]{4}[WRUZ]|[A-Z]{3,4}WW")
_PREFERRED_RE = re.compile(r".+(?:\.PR[A-Z]?|-P[A-Z]{0,2})")


def _is_non_common_equity_symbol(symbol: str, keep: set[str] | frozenset = frozenset()) -> bool:
    """True when a screener symbol is a warrant / right / unit / preferred /
    when-issued line rather than common stock. `keep` (the trading universe,
    either dash or dot form) always wins — never filter a symbol we trade."""
    sym = (symbol or "").strip().upper()
    if not sym:
        return True
    if sym in keep or _from_alpaca_symbol(sym) in keep:
        return False
    if sym.endswith(_NON_EQUITY_DOT_SUFFIXES):
        return True
    if _PREFERRED_RE.fullmatch(sym):
        return True
    return bool(_NASDAQ_DERIVATIVE_RE.fullmatch(sym))


def _quantize_price(price: float | None) -> float | None:
    """Round to Alpaca's minimum tick size: $0.01 for stocks ≥ $1, $0.0001 below.

    The quote-midpoint in `get_latest_price` can produce sub-penny values like
    $106.515; submitting that raw triggers Alpaca error 42210000 and the order
    is rejected. Observed 2026-04-17 morning: UPS BUY @ $106.515 rejected.

    NaN/Inf handling: NaN comparisons all return False, so the original
    `price <= 0` guard fell through to `round(nan, ...)` = nan. The NaN
    then propagated all the way to Alpaca's submit_order, which silently
    broker-rejects the order and corrupts audit logs. Treat NaN/Inf as
    None (no quotable price) — callers' existing
    `price is not None and price > 0` checks then skip the order or
    fall back to market. Zero/negative values are preserved unchanged
    (pre-existing semantics: caller decides what to do with them).
    """
    if price is None:
        return None
    import math as _math
    if not _math.isfinite(price):
        return None
    if price <= 0:
        return price
    return round(price, 2 if price >= 1.0 else 4)


def _install_http_timeout(client, timeout: float = _BROKER_HTTP_TIMEOUT) -> None:
    """Inject a default timeout on an Alpaca SDK client's underlying requests.Session.

    The SDK (alpaca-py 0.43.2) uses a requests.Session with no default timeout; each
    call goes through RESTClient._one_request which just forwards opts. This patches
    session.request to set timeout=30s if the caller didn't specify one.
    """
    session = getattr(client, "_session", None)
    if session is None or getattr(session, "_quant_timeout_patched", False):
        return
    original_request = session.request

    def _request_with_timeout(method, url, **kwargs):
        kwargs.setdefault("timeout", timeout)
        return original_request(method, url, **kwargs)

    session.request = _request_with_timeout
    session._quant_timeout_patched = True

# Cache sector lookups to avoid repeated API calls
_sector_cache: dict[str, str] = {}
_sector_lock = threading.Lock()


def _canonicalize_sector(raw: str | None) -> str:
    """Normalize yfinance / LLM sector strings to the 12-value canonical enum.

    Returns "Unknown" for anything that can't be mapped — callers must decide
    whether to skip or fall back. The MacroAnalysis pydantic model uses the
    same alias table to self-heal LLM output.
    """
    if not raw:
        return "Unknown"
    s = str(raw).strip()
    if s in _ALLOWED_SECTORS:
        return s
    canon = _SECTOR_ALIASES.get(s.lower())
    if canon in _ALLOWED_SECTORS:
        return canon
    return "Unknown"


def _get_sector(symbol: str) -> str:
    """Look up sector for a symbol using yfinance. Thread-safe, cached per process.

    Output is canonicalized to the 12-value MacroSectorGuidance enum (or "Unknown"
    for un-classifiable names), so macro sector_guidance and position.sector share
    a namespace.

    Caching policy: only KNOWN sectors are cached. "Unknown" is returned but
    NOT cached so a transient yfinance outage doesn't permanently exempt the
    symbol from RiskRuleEngine.max_sector_pct (the engine skips the cap when
    sector=="Unknown"). Codex r11 P1: a one-shot lookup miss in --mode live
    used to leave the symbol cap-exempt until process restart. Re-querying
    yfinance on every call for an unresolved symbol is a small overhead vs.
    silently disabling a hard risk rule.
    """
    # _sector_lock guards ONLY the cache dict — never a network call.
    # audit F3: the old code held _sector_lock for the entire function
    # including the yfinance fetch, so one stuck symbol froze every
    # sector lookup process-wide (risk/position sizing all serialize
    # through _get_sector).
    with _sector_lock:
        cached = _sector_cache.get(symbol)
    if cached is not None:
        return cached
    if symbol.upper() in _INDEX_ETFS:
        with _sector_lock:
            _sector_cache[symbol] = "Broad"
        return "Broad"
    # Sector/thematic ETFs: yfinance .info has no `sector` for ETFs, so
    # without this table they resolve to "Unknown" and silently switch the
    # sector cap OFF (see _ETF_SECTORS). Deterministic, offline, before the fetch.
    etf_sector = _ETF_SECTORS.get(symbol.upper())
    if etf_sector is not None:
        with _sector_lock:
            _sector_cache[symbol] = etf_sector
        return etf_sector

    def _fetch():
        try:
            return yf.Ticker(symbol).info or {}
        except Exception:
            return {}

    # yfinance .info has no hard upper bound — a stuck socket can hang
    # for far longer than _SECTOR_LOOKUP_TIMEOUT_S. audit F3: do NOT use
    # `with ThreadPoolExecutor(...)`; its __exit__ calls
    # shutdown(wait=True), which re-blocks on the hung worker after the
    # .result() timeout fires, making the ceiling illusory.
    # shutdown(wait=False, cancel_futures=True) returns immediately. A
    # still-running fetch leaks one worker thread — accepted vs. the
    # prior behaviour of stalling the whole session.
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        info = ex.submit(_fetch).result(timeout=_SECTOR_LOOKUP_TIMEOUT_S)
    except FuturesTimeout:
        logger.warning("yfinance sector lookup timed out for %s", symbol)
        info = {}
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    raw = info.get("sector", "") if isinstance(info, dict) else ""
    canonical = _canonicalize_sector(raw)
    if canonical != "Unknown":
        with _sector_lock:
            _sector_cache[symbol] = canonical
    return canonical


class AlpacaBroker:
    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        self.api_key = api_key
        self.secret_key = secret_key
        self.client = TradingClient(api_key, secret_key, paper=paper)
        _install_http_timeout(self.client)
        self._data_client = None
        # Per-date cache for is_trading_day. Trading-day status is set by
        # the exchange calendar months in advance — invariant within the
        # day — so a per-date dict that grows unbounded over a multi-year
        # process lifetime is still fine (1 entry per calendar day ≈ a
        # few KB / year).
        self._trading_day_cache: dict[date, bool] = {}

    def get_account(self) -> dict:
        acct = self.client.get_account()
        portfolio_value = float(acct.portfolio_value)
        # last_equity = equity at previous trading-day close (Alpaca-provided).
        # Fall back to current portfolio value for brand-new accounts where
        # Alpaca hasn't stamped a prior close yet.
        raw_last = getattr(acct, "last_equity", None)
        last_equity = float(raw_last) if raw_last else portfolio_value
        if last_equity <= 0:
            last_equity = portfolio_value
        return {
            "cash": float(acct.cash),
            "portfolio_value": portfolio_value,
            "last_equity": last_equity,
        }

    def get_recent_daily_closes(self, lookback_days: int = 10) -> list[tuple[str, float]]:
        """Official regular-session daily CLOSE equity for recent trading days.

        Source: Alpaca portfolio_history at 1D timeframe with
        ``extended_hours=False`` — the broker-side source of truth for
        end-of-regular-session equity. Crucially, unlike ``account.last_equity``
        (which is the PRIOR trading day's close, and so is one day stale at the
        20:00 ET evening run), the LAST point here is TODAY's 4pm close. That
        lets the evening report show a true close-to-close ("4pm-to-4pm") P&L
        instead of a close-to-8pm-after-hours broker diff.

        Returns ``[(et_date_str, close_equity), ...]`` oldest-first, or ``[]``
        on any failure (caller falls back to the real-time P&L). Best-effort —
        never raises. ET-date mapping mirrors scripts/export_alpaca_trades.py.
        """
        from datetime import datetime, timedelta, timezone
        from src.util.time import ET
        try:
            from alpaca.trading.requests import GetPortfolioHistoryRequest
            now = datetime.now(timezone.utc)
            req = GetPortfolioHistoryRequest(
                timeframe="1D", extended_hours=False,
                start=now - timedelta(days=lookback_days * 2 + 10), end=now,
            )
            history = self.client.get_portfolio_history(history_filter=req)
        except Exception as exc:
            logger.warning("get_recent_daily_closes: portfolio_history failed: %s", exc)
            return []
        timestamps = getattr(history, "timestamp", None) or []
        equities = getattr(history, "equity", None) or []
        out: list[tuple[str, float]] = []
        for i, ts in enumerate(timestamps):
            if i >= len(equities) or equities[i] is None:
                continue
            try:
                d = datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(ET).strftime("%Y-%m-%d")
                eq = float(equities[i])
            except (TypeError, ValueError, OSError):
                continue
            out.append((d, eq))
        return out

    def get_session_close_equity(self, session_close) -> float | None:
        """Equity at `session_close` (today's ET-aware regular-session close
        from `get_session_close`, half days included), or None.

        The 1D bar for today is stamped 20:00 ET, so it is never there when
        evening asks at ~20:07. The 15Min market-hours series already has
        today's points. It can differ from the official 1D value by a few
        dollars (12-21: 105,877.65 vs 105,874.21), so callers must not store
        it as equity_close. Only the point at the close, or the last one
        before it within one bar, counts. Best-effort — never raises.
        """
        import math
        from datetime import datetime, timedelta, timezone
        from src.util.time import ET
        now = datetime.now(timezone.utc)
        if not isinstance(session_close, datetime) or now < session_close:
            return None
        try:
            from alpaca.trading.requests import GetPortfolioHistoryRequest
            req = GetPortfolioHistoryRequest(
                timeframe="15Min", extended_hours=False,
                start=session_close.astimezone(ET).replace(
                    hour=0, minute=0, second=0, microsecond=0),
                end=now,
            )
            history = self.client.get_portfolio_history(history_filter=req)
            best: tuple[datetime, float] | None = None
            for ts, eq in zip(getattr(history, "timestamp", None) or [],
                              getattr(history, "equity", None) or []):
                if eq is None:
                    continue
                at = datetime.fromtimestamp(int(ts), tz=timezone.utc)
                if session_close - timedelta(minutes=15) <= at <= session_close:
                    if best is None or at >= best[0]:
                        best = (at, float(eq))
        except Exception as exc:  # noqa: BLE001
            logger.warning("get_session_close_equity failed: %s", exc)
            return None
        if best is None or not math.isfinite(best[1]) or best[1] <= 0:
            return None
        return best[1]

    def get_full_portfolio_history(self) -> list[tuple[str, float]]:
        """All available 1D equity history from Alpaca portfolio_history.

        Returns [(et_date_str, equity), ...] oldest-first, skipping zero
        rows (pre-funding). Best-effort — never raises.
        """
        from datetime import datetime, timedelta, timezone
        from src.util.time import ET
        try:
            from alpaca.trading.requests import GetPortfolioHistoryRequest
            now = datetime.now(timezone.utc)
            req = GetPortfolioHistoryRequest(
                timeframe="1D", extended_hours=False,
                start=now - timedelta(days=365 * 5), end=now,
            )
            history = self.client.get_portfolio_history(history_filter=req)
        except Exception as exc:
            logger.warning("get_full_portfolio_history failed: %s", exc)
            return []
        timestamps = getattr(history, "timestamp", None) or []
        equities = getattr(history, "equity", None) or []
        out: list[tuple[str, float]] = []
        for i, ts in enumerate(timestamps):
            if i >= len(equities) or equities[i] is None:
                continue
            try:
                d = datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(ET).strftime("%Y-%m-%d")
                eq = float(equities[i])
            except (TypeError, ValueError, OSError):
                continue
            if eq == 0.0:
                continue  # skip pre-funding rows
            out.append((d, eq))
        return out

    def get_positions(self) -> list[Position]:
        raw_positions = self.client.get_all_positions()
        positions = []
        for p in raw_positions:
            symbol = _from_alpaca_symbol(p.symbol)
            positions.append(Position(
                symbol=symbol,
                qty=float(p.qty),
                avg_entry=float(p.avg_entry_price),
                current_price=float(p.current_price),
                market_value=float(p.market_value),
                unrealized_pnl=float(p.unrealized_pl),
                unrealized_intraday_pnl=float(getattr(p, "unrealized_intraday_pl", 0) or 0),
                sector=_get_sector(symbol),
            ))
        return positions

    def _get_calendar_with_retry(
        self, start: date, end: date, *, attempts: int = _CALENDAR_RETRY_ATTEMPTS,
    ):
        """One Alpaca calendar query with a short in-process retry.

        2026-09-22 review: alpaca-py itself only retries 429/504; a 500,
        a connection error or the 30s HTTP timeout came straight back as
        an exception, and both calendar helpers below turned that into
        "market closed" — on 2026-09-11 a single 500 at the 13:00 ET tick
        cancelled midday for the day. Three quick attempts (2s / 4s) ride
        out a blip; a sustained outage still raises to the caller, which
        now reports it as UNKNOWN (None) instead of False.
        """
        import time as _time
        from alpaca.trading.requests import GetCalendarRequest
        last_exc: Exception | None = None
        for i in range(max(1, attempts)):
            try:
                return self.client.get_calendar(
                    GetCalendarRequest(start=start, end=end)
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if i < attempts - 1:
                    delay = _CALENDAR_RETRY_BASE_S * (2 ** i)
                    logger.warning(
                        "calendar query %s→%s failed (attempt %d/%d): %s — "
                        "retrying in %.0fs", start, end, i + 1, attempts, exc, delay,
                    )
                    _time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def get_position_qty(self, symbol: str) -> float | None:
        """Live signed qty for ONE symbol via Alpaca's single-position
        endpoint. 0.0 when Alpaca says the position does not exist (404),
        None on any other failure (caller falls back to its snapshot).

        2026-09-22 review (CCJ): used by `_submit_protected_sell` after the
        protective stops are cancelled — the only moment the position
        cannot change underneath us — to clamp the SELL qty to what is
        actually held. The 404-vs-error distinction matters: only a
        positive "does not exist" may be read as flat; a transport error
        must not turn a real position into a skipped SELL.
        """
        try:
            pos = self.client.get_open_position(_to_alpaca_symbol(symbol))
            return float(pos.qty)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            status = getattr(exc, "status_code", None)
            if status == 404 or "position does not exist" in msg or "not found" in msg:
                return 0.0
            logger.warning(
                "get_position_qty(%s) failed: %s — caller will use its snapshot",
                symbol, exc,
            )
            return None

    def is_trading_day(self, on_date: date | None = None) -> bool | None:
        """True/False from the exchange calendar; **None when the calendar
        could not be queried** (transient Alpaca failure after retries).

        2026-09-22 review: this used to return False on failure, which every
        session gate read as "market holiday" — exit 0, last-run marker
        written, no retry for the rest of the day (midday 2026-09-11 was lost
        exactly this way, and the same gate would have silently cancelled the
        one-shot 2026-09-30 evening + meta-reflection run). None lets the
        pipeline return a retryable `broker_error` instead. Callers that only
        do `if not broker.is_trading_day()` still treat None as closed (safe).
        """
        from src.util.time import et_today
        target_date = on_date or et_today()  # ET trading-day, not host-local
        # Per-date result cache. is_trading_day is hit on every session
        # entry, in scheduler `_run_safe`, in some agent helpers — easily
        # 20+ Alpaca calendar lookups per session for a fact that's
        # invariant within the day. The result is also stable: a date
        # either is or isn't a trading day, decided by the exchange
        # calendar months in advance, so per-date cache is safe.
        cached = self._trading_day_cache.get(target_date)
        if cached is not None:
            return cached
        try:
            calendar = self._get_calendar_with_retry(target_date, target_date)
            result = bool(calendar)
        except Exception as exc:
            logger.warning(
                "Failed to confirm trading calendar for %s after retries; "
                "reporting UNKNOWN (caller should retry, not assume closed): %s",
                target_date, exc,
            )
            # Do NOT cache a failed lookup — a transient API hiccup
            # shouldn't poison the cache for the rest of the day.
            return None
        self._trading_day_cache[target_date] = result
        return result

    def previous_trading_day(self, on_date: date | None = None) -> date | None:
        """Last exchange session strictly before `on_date` (default today, ET);
        None when the calendar could not be queried."""
        from datetime import timedelta as _td
        from src.util.time import et_today
        target = on_date or et_today()
        try:
            # 10 days always contain a session (longest US closure since 1933: 4).
            entries = self._get_calendar_with_retry(target - _td(days=10), target - _td(days=1))
            return max((e.date for e in entries or []), default=None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("previous_trading_day: calendar unavailable: %s", exc)
            return None

    def is_last_trading_day_of_quarter(self, on_date: date | None = None) -> bool | None:
        """True when `on_date` (default today-ET) is the last OPEN session
        of the current quarter — respects holidays and early closes.
        **None when the calendar could not be queried** (2026-09-22 review:
        a False here used to be indistinguishable from "not quarter end",
        so one Alpaca hiccup at 20:00 ET on quarter-end day silently
        skipped the once-a-quarter meta-reflection; the pipeline now falls
        back to the weekday heuristic on None).

        Uses Alpaca's calendar. For Mar/Jun/Sep/Dec only (other months
        short-circuit to False, saving the API call). Queries the
        calendar from today through month-end; we're the last trading
        day iff no later entry exists.

        The quarterly meta-reflector launchd wrapper relies on this:
        Dec 31 is often Sunday, and the real "last trading day" can be
        Dec 29 or Dec 30 depending on the calendar. Weekday heuristic
        alone gets this wrong.
        """
        from src.trading_calendar import _QUARTER_END_MONTHS, et_today
        from datetime import date as _date, timedelta as _td
        target = on_date or et_today()
        if target.month not in _QUARTER_END_MONTHS:
            return False
        # Build month-end date for range query (last day of target.month).
        if target.month == 12:
            next_month_start = _date(target.year + 1, 1, 1)
        else:
            next_month_start = _date(target.year, target.month + 1, 1)
        month_end = next_month_start - _td(days=1)
        try:
            calendar = self._get_calendar_with_retry(target, month_end) or []
        except Exception as exc:
            logger.warning(
                "is_last_trading_day_of_quarter: calendar query failed after "
                "retries (%s → %s): %s — reporting UNKNOWN", target, month_end, exc,
            )
            return None
        if not calendar:
            return False
        # Alpaca returns one entry per trading day in [start, end]. We are the
        # last iff the LAST entry's date equals target.
        last_entry = calendar[-1]
        last_date = getattr(last_entry, "date", None)
        if last_date is None:
            return False
        return last_date == target

    def get_session_close(self, on_date: date | None = None):
        """Return the ET-aware datetime when the regular cash session closes
        today, or None if today is not a trading day (weekend / holiday) or
        the calendar lookup fails.

        Distinct from `is_trading_day` because it answers a different
        question: "WHEN does today close?" — needed to detect early-close
        days (Thanksgiving Friday 13:00, July 3 half-day) where the
        launchd-scheduled midday (13:00-14:30 ET) and close (15:30-15:55 ET)
        sessions would otherwise keep running against an already-shut market.
        """
        from src.trading_calendar import ET, et_today
        from datetime import datetime as _dt
        target_date = on_date or et_today()
        try:
            from alpaca.trading.requests import GetCalendarRequest

            calendar = self.client.get_calendar(
                GetCalendarRequest(start=target_date, end=target_date)
            )
        except Exception as exc:
            logger.warning(
                "get_session_close: calendar query failed for %s: %s",
                target_date, exc,
            )
            return None
        if not calendar:
            return None
        entry = calendar[0]
        entry_date = getattr(entry, "date", None)
        entry_close = getattr(entry, "close", None)
        if entry_date is None or entry_close is None:
            return None
        try:
            # alpaca-py's Calendar.close is a full naive DATETIME (already
            # carrying the session date + ET wall clock), NOT a time. The old
            # code called datetime.combine(date, datetime), which ALWAYS
            # raised TypeError → logged → returned None → the early-close
            # guard never fired and midday/close ran against a shut market on
            # half-days, submitting orders that can only be rejected
            # (2026-07-16 audit: dead code since it was written; the test that
            # was supposed to cover it used a MagicMock with a `time`).
            # Keep the `time` branch for the older SDK shape.
            if isinstance(entry_close, _dt):
                return entry_close.replace(tzinfo=ET)
            return _dt.combine(entry_date, entry_close).replace(tzinfo=ET)
        except Exception as exc:
            logger.warning(
                "get_session_close: failed to resolve date=%s close=%s: %s",
                entry_date, entry_close, exc,
            )
            return None

    def get_top_movers(self, n: int = 15, keep_symbols=None) -> list[dict]:
        """Return today's top-`n` gainers from Alpaca's screener.

        Output shape: ``[{"symbol": str, "percent_change": float, "price": float}, ...]``,
        sorted by `percent_change` descending as Alpaca returns them.
        Returns `[]` on any failure (SDK error, auth issue, empty response) —
        the missed-opportunity digest falls back to universe-only when the
        top-movers signal is unavailable, so a degraded screener must never
        crash an evening run. Caller treats [] as "no top-mover augmentation".

        Warrants / rights / units / preferreds are dropped
        (`_is_non_common_equity_symbol`); `keep_symbols` (the universe) is
        never filtered. The screener is asked for 4×n (≤50) rows and the
        result truncated to n after filtering, so junk doesn't eat the slots.
        """
        if n <= 0:
            return []
        try:
            # Lazy import + lazy-construct so the extra SDK client is only
            # instantiated the first time evening actually runs a digest.
            from alpaca.data.historical.screener import ScreenerClient
            from alpaca.data.requests import MarketMoversRequest
        except ImportError as exc:
            logger.warning("get_top_movers: screener SDK unavailable: %s", exc)
            return []

        if not hasattr(self, "_screener_client") or self._screener_client is None:
            try:
                self._screener_client = ScreenerClient(
                    api_key=self.api_key, secret_key=self.secret_key,
                )
                _install_http_timeout(self._screener_client)
            except Exception as exc:
                logger.warning("get_top_movers: ScreenerClient init failed: %s", exc)
                self._screener_client = None
                return []

        try:
            movers = self._screener_client.get_market_movers(
                MarketMoversRequest(top=max(n, min(n * 4, 50)))
            )
        except Exception as exc:
            logger.warning("get_top_movers: screener API call failed: %s", exc)
            return []

        gainers = getattr(movers, "gainers", None) or []
        out: list[dict] = []
        keep = {str(k).strip().upper() for k in (keep_symbols or []) if k}
        for m in gainers:
            sym = getattr(m, "symbol", None)
            if not sym:
                continue
            sym_upper = str(sym).upper()
            # Filter on the raw Alpaca form, before dot→dash translation.
            if _is_non_common_equity_symbol(sym_upper, keep):
                continue
            sym_upper = _from_alpaca_symbol(sym_upper)
            try:
                out.append({
                    "symbol": sym_upper,
                    "percent_change": float(getattr(m, "percent_change", 0) or 0),
                    "price": float(getattr(m, "price", 0) or 0),
                })
            except (TypeError, ValueError):
                continue
            if len(out) >= n:
                break
        return out

    def get_bars(self, symbol: str, lookback_days: int = 120,
                 adjusted: bool = False, *,
                 include_today: bool = False) -> list:
        """Fetch daily OHLCV bars from Alpaca as a list[OHLCV].

        Used by MarketDataProvider as a fallback when yfinance returns empty.
        Same shape as MarketDataProvider.get_ohlcv so the caller is oblivious
        to which source answered. Returns [] on any error.

        `adjusted=True` applies split and dividend adjustment, which is
        yfinance's basis: required wherever the bars stand in for yfinance's.
        The default stays raw because the other callers compare closes with
        fill prices.

        `include_today=True` adds today's bar (call it after the close). The
        request then ends 16 minutes ago: the free data plan rejects SIP
        queries that reach into the last 15.
        """
        from datetime import datetime as _dt, timedelta as _td, timezone as _tz
        from src.models import OHLCV
        from src.util.time import et_today

        try:
            if self._data_client is None:
                from alpaca.data.historical.stock import StockHistoricalDataClient
                self._data_client = StockHistoricalDataClient(self.api_key, self.secret_key)
                _install_http_timeout(self._data_client)

            from alpaca.data.enums import Adjustment
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame

            end = et_today()
            start = end - _td(days=lookback_days)
            if include_today:
                end = _dt.now(_tz.utc) - _td(minutes=16)
            alpaca_symbol = _to_alpaca_symbol(symbol)
            req = StockBarsRequest(
                symbol_or_symbols=alpaca_symbol,
                timeframe=TimeFrame.Day,
                start=start,
                end=end,
                adjustment=Adjustment.ALL if adjusted else None,
            )
            raw = self._data_client.get_stock_bars(req)
            # SDK returns a BarSet-like object with .data = {symbol: [Bar, ...]}
            bars_list = None
            if hasattr(raw, "data") and isinstance(raw.data, dict):
                bars_list = raw.data.get(alpaca_symbol)
            elif isinstance(raw, dict):
                bars_list = raw.get(alpaca_symbol)
            if not bars_list:
                return []
            out: list[OHLCV] = []
            for b in bars_list:
                ts = getattr(b, "timestamp", None)
                d = ts.date() if ts is not None else None
                if d is None:
                    continue
                try:
                    out.append(OHLCV(
                        date=d,
                        open=float(getattr(b, "open", 0) or 0),
                        high=float(getattr(b, "high", 0) or 0),
                        low=float(getattr(b, "low", 0) or 0),
                        close=float(getattr(b, "close", 0) or 0),
                        volume=int(getattr(b, "volume", 0) or 0),
                    ))
                except (TypeError, ValueError):
                    continue
            return out
        except Exception as e:
            logger.warning("broker.get_bars failed for %s: %s", symbol, e)
            return []

    def get_current_stop_price(self, symbol: str) -> float | None:
        """Return the stop_price of the current open sell-stop for a symbol.

        Used by ex-dividend / trailing-stop logic that needs to read the
        existing stop before replacing it. Returns None if no sell-stop
        exists or the query fails.
        """
        try:
            from alpaca.trading.requests import GetOrdersRequest
            orders = self.client.get_orders(
                filter=GetOrdersRequest(
                    status=QueryOrderStatus.OPEN, symbols=[_to_alpaca_symbol(symbol)],
                    nested=True,
                )
            )
        except Exception as exc:
            logger.warning("get_current_stop_price failed for %s: %s", symbol, exc)
            return None
        # Post-#102 a position can legitimately carry SEVERAL sell-stops
        # (one GTC stop per entry BUY, plus coverage-repair top-ups). The
        # old first-match return made "the current stop" depend on Alpaca's
        # ordering (audit round 2). Consumers want the level that fires
        # FIRST on the way down = the HIGHEST stop; qty-weighting would
        # blur two real levels into a price nobody set.
        stops: list[float] = []
        for order in orders or []:
            order_type = str(getattr(getattr(order, "order_type", None), "value",
                                    getattr(order, "order_type", ""))).lower()
            order_side = str(getattr(getattr(order, "side", None), "value",
                                    getattr(order, "side", ""))).lower()
            if "stop" in order_type and order_side == "sell":
                try:
                    px = float(getattr(order, "stop_price", 0) or 0)
                except (TypeError, ValueError):
                    continue
                if px > 0:
                    stops.append(px)
        if not stops:
            return None
        if len(stops) > 1:
            logger.info(
                "get_current_stop_price: %s carries %d sell-stops %s — "
                "reporting the highest (first to trigger)",
                symbol, len(stops), sorted(stops),
            )
        return max(stops)

    def get_latest_price(self, symbol: str) -> float | None:
        try:
            if self._data_client is None:
                from alpaca.data.historical.stock import StockHistoricalDataClient

                self._data_client = StockHistoricalDataClient(self.api_key, self.secret_key)
                _install_http_timeout(self._data_client)

            from alpaca.data.requests import StockLatestQuoteRequest, StockLatestTradeRequest

            alpaca_symbol = _to_alpaca_symbol(symbol)

            trade_data = self._data_client.get_stock_latest_trade(
                StockLatestTradeRequest(symbol_or_symbols=alpaca_symbol)
            )
            trade = self._extract_symbol_payload(trade_data, alpaca_symbol)
            trade_price = float(getattr(trade, "price", 0) or 0)
            if trade_price > 0:
                return trade_price

            quote_data = self._data_client.get_stock_latest_quote(
                StockLatestQuoteRequest(symbol_or_symbols=alpaca_symbol)
            )
            quote = self._extract_symbol_payload(quote_data, alpaca_symbol)
            ask_price = float(getattr(quote, "ask_price", 0) or 0)
            bid_price = float(getattr(quote, "bid_price", 0) or 0)
            if ask_price > 0 and bid_price > 0:
                return (ask_price + bid_price) / 2
            if ask_price > 0:
                return ask_price
            if bid_price > 0:
                return bid_price
        except Exception as exc:
            logger.warning("Failed to fetch latest price for %s: %s", symbol, exc)

        return None

    @staticmethod
    def _extract_symbol_payload(payload, symbol: str):
        if isinstance(payload, dict):
            return payload.get(symbol)
        try:
            return payload[symbol]
        except Exception:
            return getattr(payload, symbol, None)

    def cancel_open_orders(self) -> int:
        """Cancel all open orders. Returns count of cancelled orders."""
        try:
            cancelled = self.client.cancel_orders()
            count = len(cancelled) if cancelled else 0
            if count:
                logger.info("Cancelled %d open order(s)", count)
            return count
        except Exception as exc:
            logger.warning("Failed to cancel open orders: %s", exc)
            return 0

    def snapshot_protective_stops(
        self, symbol: str,
    ) -> tuple[bool, list[dict]]:
        """List + snapshot open SELL stop orders WITHOUT cancelling them.

        audit F1 (review #1): the write-ahead recovery row must be
        persisted BEFORE any broker mutation. Splitting the read
        (snapshot) from the write (cancel) lets the pipeline do
        snapshot → persist WAL → cancel, so a process kill anywhere
        from the cancel onward is recoverable. Previously the WAL insert
        ran AFTER cancel_protective_stops had already cancelled the
        stops at the broker — a kill in that window left a naked
        position with no recovery intent.

        Returns ``(ok, specs)``. ``ok`` is kept for call-site symmetry
        with cancel_protective_stops; a pure read can't "fail to clear"
        so it is always True (a listing API error is swallowed by
        _list_open_sell_stop_orders and surfaces as no stops, exactly
        as in the pre-split behaviour).
        """
        stops = self._list_open_sell_stop_orders(symbol)
        if not stops:
            return True, []
        specs: list[dict] = []
        for order in stops:
            spec = self._snapshot_stop_order(order)
            if spec:
                specs.append(spec)
        return True, specs

    def cancel_snapshotted_stops(
        self, symbol: str, specs: list[dict],
    ) -> bool:
        """Cancel pre-snapshotted protective stops by id.

        Same partial-failure discipline as the original
        cancel_protective_stops: if any cancel raises, the ones that
        did cancel are restored and False is returned (the caller won't
        proceed with the SELL, so leaving coverage shrunk for no gain
        would be strictly worse). Returns True iff every stop was
        cancelled (or there were none).
        """
        if not specs:
            return True
        cancelled: list[dict] = []
        failed = 0
        for spec in specs:
            sid = spec.get("id")
            if not sid:
                continue
            try:
                self.client.cancel_order_by_id(sid)
                cancelled.append(spec)
            except Exception as exc:
                logger.warning(
                    "cancel_snapshotted_stops: cancel failed for %s order "
                    "%s: %s", symbol, sid, exc,
                )
                failed += 1
        if failed > 0:
            restored = 0
            rollback_failed: list[dict] = []
            if cancelled:
                # _restore_stop_orders returns (restored_count, failed_specs)
                # — the old code DISCARDED it, so a rollback that itself
                # failed left the position with shrunk coverage and reported
                # only a bare False. The SELL is skipped either way, but the
                # operator (and the next session's coverage reconcile, which
                # now auto-repairs) must be able to see it (2026-07-16 audit).
                restored, rollback_failed = self._restore_stop_orders(symbol, cancelled)
            if rollback_failed:
                logger.error(
                    "cancel_snapshotted_stops: %d/%d cancel(s) failed for %s AND "
                    "the rollback could not restore %d of %d cancelled stop(s) — "
                    "%s is now UNDER-PROTECTED; next session's coverage reconcile "
                    "must repair it. SELL won't proceed.",
                    failed, len(specs), symbol, len(rollback_failed), len(cancelled),
                    symbol,
                )
            else:
                logger.warning(
                    "cancel_snapshotted_stops: %d/%d cancel(s) failed for %s "
                    "(rolled back %d/%d that succeeded); SELL won't proceed",
                    failed, len(specs), symbol, restored, len(cancelled),
                )
            return False
        if cancelled:
            logger.info(
                "Cancelled %d protective stop(s) for %s",
                len(cancelled), symbol,
            )
        return True

    def cancel_protective_stops(self, symbol: str) -> tuple[bool, list[dict]]:
        """Cancel all open SELL stop orders for one symbol so a fresh exit
        order has free shares to work with.

        Returns ``(success, cancelled_specs)``:
          - ``success`` is True iff every stop was cancelled cleanly (or
            none existed). Caller should skip the SELL on False.
          - ``cancelled_specs`` is the list of stop snapshots (qty,
            stop_price, limit_price) that were successfully cancelled.
            Caller uses this to:
              1. ``_restore_stop_orders`` if the SELL is rejected by
                 the broker (rollback the cancellation so coverage is
                 preserved).
              2. ``_submit_stop_limit_order`` on the residual qty after
                 a *partial* exit (TAKE_PROFIT / REDUCE / PARTIAL_SELL)
                 — without this, the residual position rides naked
                 until the next session re-attaches an OTO stop.

        Why this exists: Alpaca rejects new SELL orders when shares are
        held_for_orders by an existing protective stop — the OTO stop-loss
        leg attached to a morning BUY, or a TRAIL_STOP placed by midday.
        Without clearing those holds first, REDUCE / SELL / EMERGENCY_SELL
        / TAKE_PROFIT all surface as 'insufficient qty available' rejects
        (2026-04-25 AMZN incident, related_orders=[<TRAIL_STOP id>]).

        On partial cancel failure (some succeed, then one raises) the
        already-cancelled stops are restored before returning False —
        same rollback discipline as ``replace_stop_loss``. The caller
        won't proceed with the SELL anyway, so leaving partial-cancelled
        state at the broker would just shrink coverage for no gain.

        Now composed from snapshot_protective_stops +
        cancel_snapshotted_stops (audit F1 review #1). The external
        contract is unchanged: no stops -> (True, []); all cancelled ->
        (True, specs); partial failure -> rolled back, (False, []).
        Direct callers/tests are unaffected; SELL paths use the
        pipeline's write-ahead orchestrator instead so the recovery row
        lands before the cancel.
        """
        ok, specs = self.snapshot_protective_stops(symbol)
        if not ok:
            return False, []
        if not specs:
            return True, []
        if not self.cancel_snapshotted_stops(symbol, specs):
            return False, []
        return True, specs

    def cancel_open_entry_orders(self, symbol: str | None = None) -> int:
        """Cancel open BUY/entry orders while preserving protective SELL legs.

        `symbol` scopes the cancel to one name — used by the full-exit SELL
        discipline (audit round 2: a fully-exited symbol could still carry the
        same day's resting DAY entry BUY, which would silently re-open the
        position — or, in the emergency-liquidation case, re-buy into the
        crash the breaker just sold).
        """
        try:
            from alpaca.trading.requests import GetOrdersRequest

            req_kwargs = dict(status=QueryOrderStatus.OPEN, side=OrderSide.BUY,
                              nested=True)
            if symbol:
                req_kwargs["symbols"] = [_to_alpaca_symbol(symbol)]
            orders = self.client.get_orders(filter=GetOrdersRequest(**req_kwargs))
            count = 0
            for order in orders or []:
                order_id = getattr(order, "id", None)
                order_side = getattr(getattr(order, "side", None), "value", getattr(order, "side", ""))
                if str(order_side).lower() != "buy" or not order_id:
                    continue
                self.client.cancel_order_by_id(order_id)
                count += 1
            if count:
                logger.info("Cancelled %d open entry order(s)", count)
            return count
        except Exception as exc:
            logger.warning("Failed to cancel open entry orders: %s", exc)
            return 0

    def open_buy_notional(self) -> float | None:
        """Dollar notional of all OPEN BUY orders, or None when the query fails.

        Used by the cash sweeper: Alpaca's `cash` field does not subtract
        open-order holds, so parking must leave room for still-working BUY
        limits. The None-vs-0.0 distinction matters — a transient API failure
        must read as "unknowable" (caller skips parking), never as "no
        pending buys" (caller would sweep cash a pending fill needs).
        """
        try:
            from alpaca.trading.requests import GetOrdersRequest

            orders = self.client.get_orders(
                filter=GetOrdersRequest(
                    status=QueryOrderStatus.OPEN,
                    side=OrderSide.BUY,
                    nested=True,
                )
            )
            total = 0.0
            for order in orders or []:
                order_side = getattr(getattr(order, "side", None), "value", getattr(order, "side", ""))
                if str(order_side).lower() != "buy":
                    continue
                try:
                    qty = float(getattr(order, "qty", 0) or 0)
                except (TypeError, ValueError):
                    qty = 0.0
                price = None
                for attr in ("limit_price", "stop_price"):
                    raw = getattr(order, attr, None)
                    if raw is not None:
                        try:
                            candidate = float(raw)
                        except (TypeError, ValueError):
                            continue
                        if candidate > 0:
                            price = candidate
                            break
                if price is None:
                    # Market order with no price attached — estimate from the
                    # live quote; on failure treat the whole answer as
                    # unknowable rather than under-counting the hold.
                    live = self.get_latest_price(getattr(order, "symbol", ""))
                    if not live or live <= 0:
                        return None
                    price = live
                total += qty * price
            return total
        except Exception as exc:
            logger.warning("open_buy_notional query failed: %s", exc)
            return None

    def list_recent_orders(
        self, symbol: str, side: str, after,
    ) -> list[dict] | None:
        """All of `symbol`'s orders (any status) on `side` since `after`.

        audit F4: used by the orphan-pending_submit sweep to match a DB
        write-ahead row to a broker order whose id we lost to a crash
        between submit_order() and confirm_trade_submitted(). Returns
        light dicts {id, symbol, side, qty, status}.

        audit F4 (review #2): the return distinguishes "query succeeded,
        zero orders" ([]) from "query FAILED" (None). The caller must
        NOT treat a transient Alpaca/API failure as "submit never
        landed" — doing so would mark a possibly-real / already-filled
        BUY as submit_failed. None ⇒ leave the row and retry next
        session; [] ⇒ genuinely no such order.
        """
        try:
            from alpaca.trading.requests import GetOrdersRequest

            want = side.lower()
            req_side = OrderSide.BUY if want == "buy" else OrderSide.SELL
            orders = self.client.get_orders(
                filter=GetOrdersRequest(
                    status=QueryOrderStatus.ALL, symbols=[_to_alpaca_symbol(symbol)],
                    side=req_side, after=after, nested=False,
                )
            )
            out: list[dict] = []
            for o in orders or []:
                o_side = str(getattr(getattr(o, "side", None), "value",
                                     getattr(o, "side", ""))).lower()
                if o_side != want:
                    continue
                try:
                    oqty = float(getattr(o, "qty", 0) or 0)
                except (TypeError, ValueError):
                    oqty = 0.0
                oid = str(getattr(o, "id", "") or "")
                if not oid:
                    continue
                out.append({
                    "id": oid,
                    "symbol": _from_alpaca_symbol(str(getattr(o, "symbol", "") or "")),
                    "side": o_side,
                    "qty": oqty,
                    "status": str(getattr(getattr(o, "status", None), "value",
                                          getattr(o, "status", ""))).lower(),
                })
            return out
        except Exception as exc:
            logger.warning(
                "list_recent_orders failed for %s %s: %s — returning None "
                "so the caller retries rather than misjudging the order "
                "absent", side, symbol, exc,
            )
            return None

    def get_order_fill_info(self, order_id: str) -> dict | None:
        """Return {status, filled_qty, filled_avg_price} for an order, or None.

        Used by Phase 3 reconciliation. The caller decides whether the
        returned status is terminal; this method does not block / poll.

        An id that is not an Alpaca order UUID can never be resolved; it
        returns {"status": "invalid_id"} without an API call so the caller
        can stop re-querying it (the pre-2026-10-20 ex-div rows stored the
        pseudo id `shift-{symbol}` and warned every session for months).
        """
        try:
            uuid.UUID(str(order_id))
        except ValueError:
            return {"status": "invalid_id", "filled_qty": 0.0, "filled_avg_price": 0.0}
        try:
            order = self.client.get_order_by_id(order_id)
        except Exception as exc:
            logger.warning("get_order_fill_info failed for %s: %s", order_id, exc)
            return None
        status = str(
            getattr(getattr(order, "status", None), "value",
                    getattr(order, "status", ""))
        ).lower()
        try:
            filled_qty = float(getattr(order, "filled_qty", 0) or 0)
        except (TypeError, ValueError):
            filled_qty = 0.0
        try:
            filled_avg_price = float(getattr(order, "filled_avg_price", 0) or 0)
        except (TypeError, ValueError):
            filled_avg_price = 0.0
        return {
            "status": status,
            "filled_qty": filled_qty,
            "filled_avg_price": filled_avg_price,
            # Broker fill time (naive UTC) — NOT our reconcile time.
            "filled_at": _utc_sql_timestamp(getattr(order, "filled_at", None)),
        }

    def list_filled_sell_orders(
        self, after, limit: int = 500, max_pages: int = 10,
    ) -> list[dict] | None:
        """Broker-confirmed FILLED sell orders submitted since `after`.

        Feeds the broker_stop_exits ledger (audit 2026-12 #13): stops the
        broker triggers have no trades row when they were placed outside the
        ledger (entry protection / restore / reprotect). Nested OTO legs are
        flattened. Returns [{order_id, symbol, qty, fill_price, filled_at,
        order_type}], or None when the query FAILED (so the caller can tell
        "nothing filled" from "couldn't ask"). Read-only.
        """
        # Paginated (integration review 2026-12): a single page is capped at
        # `limit` (Alpaca max 500) newest-first, and the one-year first-run
        # backfill also returns every cancelled protective stop — so walk
        # backwards with `until` = oldest submitted_at of the previous page
        # until a short page. Bounded by max_pages.
        try:
            from alpaca.trading.requests import GetOrdersRequest

            orders: list = []
            until = None
            for _page in range(max_pages):
                page = self.client.get_orders(
                    filter=GetOrdersRequest(
                        status=QueryOrderStatus.CLOSED, side=OrderSide.SELL,
                        after=after, until=until, limit=limit, nested=True,
                    )
                ) or []
                orders.extend(page)
                if len(page) < limit:
                    break
                stamps = [getattr(o, "submitted_at", None) for o in page]
                stamps = [t for t in stamps if t is not None]
                if not stamps:
                    break
                oldest = min(stamps)
                if until is not None and oldest >= until:
                    break  # no progress — avoid looping on identical pages
                until = oldest
            else:
                logger.warning(
                    "list_filled_sell_orders: stopped after %d pages of %d — "
                    "older sell orders not scanned", max_pages, limit,
                )
        except Exception as exc:
            logger.warning("list_filled_sell_orders failed: %s", exc)
            return None

        def _val(o, attr):
            v = getattr(o, attr, None)
            return str(getattr(v, "value", v) or "").lower()

        flat: list = []
        for o in orders or []:
            flat.append(o)
            flat.extend(getattr(o, "legs", None) or [])
        out: list[dict] = []
        seen: set[str] = set()
        for o in flat:
            if _val(o, "side") != "sell":
                continue
            status = _val(o, "status")
            # A stop can sell part of the position while pending_cancel and
            # then end canceled/expired/replaced with filled_qty>0 (the
            # settle-wait path handles exactly this) — those shares left the
            # account too, so they count as an exit of filled_qty.
            if status != "filled" and status not in (
                "canceled", "cancelled", "expired", "replaced",
            ):
                continue
            oid = str(getattr(o, "id", "") or "")
            if not oid or oid in seen:
                continue
            seen.add(oid)
            try:
                qty = float(getattr(o, "filled_qty", 0) or 0)
                px = float(getattr(o, "filled_avg_price", 0) or 0)
            except (TypeError, ValueError):
                continue
            filled_at = _utc_sql_timestamp(getattr(o, "filled_at", None))
            if not filled_at and status != "filled":
                # partially filled then cancelled: Alpaca may leave filled_at
                # empty — the shares were gone by the time it went terminal
                filled_at = _utc_sql_timestamp(
                    getattr(o, "canceled_at", None)
                    or getattr(o, "expired_at", None)
                    or getattr(o, "replaced_at", None)
                    or getattr(o, "updated_at", None)
                )
            if qty <= 0 or px <= 0 or not filled_at:
                continue
            out.append({
                "order_id": oid,
                "symbol": _from_alpaca_symbol(str(getattr(o, "symbol", "") or "")),
                "qty": qty,
                "fill_price": px,
                "filled_at": filled_at,
                "order_type": _val(o, "order_type") or _val(o, "type") or None,
            })
        return out

    def wait_for_order_terminal(
        self,
        order_id: str,
        timeout_seconds: float = 15.0,
        poll_interval: float = 1.0,
    ) -> str | None:
        """Wait for an order to reach a terminal state and return its last known status."""
        deadline = time.monotonic() + timeout_seconds
        terminal_states = {
            "filled",
            "canceled",
            "cancelled",
            "expired",
            "rejected",
            "done_for_day",
            "replaced",
        }
        last_status = None

        while time.monotonic() < deadline:
            try:
                order = self.client.get_order_by_id(order_id)
                status = str(getattr(getattr(order, "status", None), "value", getattr(order, "status", ""))).lower()
            except Exception as exc:
                logger.warning("Failed to poll order %s: %s", order_id, exc)
                return last_status

            last_status = status or last_status
            if status in terminal_states:
                return status
            time.sleep(poll_interval)

        return last_status

    # States in which a cancelled protective stop no longer holds shares
    # (held_for_orders released). `filled` counts: the stop triggered while
    # pending_cancel — its shares are gone, which the caller's live-qty
    # re-read then sees.
    _CANCEL_SETTLED_STATES = frozenset({
        "canceled", "cancelled", "expired", "filled", "replaced", "rejected",
    })

    def wait_for_cancels_settled(
        self,
        symbol: str,
        cancelled_ids: list[str],
        timeout_seconds: float = 15.0,
        poll_interval: float = 0.5,
    ) -> tuple[bool, dict[str, dict]]:
        """Poll each cancelled stop until Alpaca reports it terminal.

        Alpaca acknowledges ``cancel_order_by_id`` immediately but keeps the
        stop's shares ``held_for_orders`` until the order actually reaches
        ``canceled`` — 1-11s observed at the open (2026-09-25..10-06: 5 of 20
        morning protected SELLs were rejected 40310000 'insufficient qty
        available' ~0.5s after the cancel, the in-line restore then failed the
        same way, and the position rode stopless ~25 min until the next WAL
        drain). A stop that is still ``pending_cancel`` can also still
        trigger, so the caller's live-qty re-read is only trustworthy after
        this returns settled.

        Returns ``(settled, outcomes)``: ``settled`` is True iff every id
        reached a settled state before the deadline; ``outcomes`` maps id →
        ``{"status", "filled_qty"}`` for the ids that settled (a stop that
        ended ``filled`` / partially filled reduced the position). A poll
        error counts as not-yet-settled for that round — it never fails open.
        """
        ids = [str(i) for i in cancelled_ids if i]
        outcomes: dict[str, dict] = {}
        if not ids:
            return True, outcomes
        deadline = time.monotonic() + timeout_seconds
        last_status: dict[str, str] = {}
        while True:
            for oid in ids:
                if oid in outcomes:
                    continue
                try:
                    order = self.client.get_order_by_id(oid)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "wait_for_cancels_settled: poll failed for %s stop %s: %s",
                        symbol, oid, exc,
                    )
                    continue
                status = str(getattr(getattr(order, "status", None), "value",
                                     getattr(order, "status", ""))).lower()
                last_status[oid] = status
                if status in self._CANCEL_SETTLED_STATES:
                    try:
                        filled_qty = float(getattr(order, "filled_qty", 0) or 0)
                    except (TypeError, ValueError):
                        filled_qty = 0.0
                    outcomes[oid] = {"status": status, "filled_qty": filled_qty}
            if len(outcomes) == len(ids):
                return True, outcomes
            if time.monotonic() >= deadline:
                pending = {oid: last_status.get(oid, "unknown")
                           for oid in ids if oid not in outcomes}
                logger.error(
                    "wait_for_cancels_settled: %s stop cancel(s) not settled "
                    "after %.0fs: %s", symbol, timeout_seconds, pending,
                )
                return False, outcomes
            time.sleep(poll_interval)

    def submit_order(self, symbol: str, qty: float, side: str,
                     limit_price: float | None = None,
                     stop_loss_price: float | None = None,
                     take_profit_price: float | None = None,
                     reference_price: float | None = None) -> dict:
        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL

        # Normalize to Alpaca's tick size — sub-penny values from quote-midpoint
        # math or LLM outputs get Alpaca error 42210000 and a rejected order.
        limit_price = _quantize_price(limit_price)
        stop_loss_price = _quantize_price(stop_loss_price)
        take_profit_price = _quantize_price(take_profit_price)

        # Fat-finger / outlier price guardrail. If the caller passed a
        # reference_price (typically today's quote or last bar close) and any
        # of our prices is more than 20% away from it, the number is almost
        # certainly garbage — a data-source glitch ($0.01 quote on a $300
        # stock, or an LLM hallucinated entry). Submitting would turn qty
        # sizing into nonsense (5% alloc / $0.01 = 500× expected shares) and
        # blow through every risk check. Refuse the order.
        OUTLIER_MAX_DEVIATION = 0.20
        if reference_price and reference_price > 0:
            for label, candidate in (
                ("limit_price", limit_price),
                ("stop_loss_price", stop_loss_price),
                ("take_profit_price", take_profit_price),
            ):
                if candidate is None or candidate <= 0:
                    continue
                deviation = abs(candidate - reference_price) / reference_price
                if deviation > OUTLIER_MAX_DEVIATION:
                    logger.error(
                        "Fat-finger guard: %s %s — %s=$%.4f deviates %.1f%% from reference $%.2f. "
                        "Order REJECTED (likely data glitch or LLM hallucination).",
                        side.upper(), symbol, label, candidate, deviation * 100, reference_price,
                    )
                    return {"id": None, "status": "rejected_outlier", "symbol": symbol}

        # Protective stop for a BUY is placed as a SEPARATE GTC stop-limit
        # AFTER the entry fills — NOT as an OTO leg.
        #
        # WHY (2026-07-16 audit, CRITICAL): `StopLossRequest` carries no
        # time_in_force of its own, so an OTO child leg inherits the PARENT's
        # TIF. The parent must be DAY (an unfilled entry limit must die at the
        # close, never fill into a stale thesis the next morning) — which
        # silently made every BUY-attached stop a DAY order too. Alpaca expired
        # it at 16:00 ET the same session, so any position bought in the
        # morning and not later given a midday/close TRAIL_STOP (which uses the
        # GTC `_submit_stop_limit_order` path) sat NAKED overnight — precisely
        # when gap risk is the reason the stop exists. Confirmed in production:
        # VST bought 2026-06-26 09:47 ET with SL=$158.75; the same evening's
        # coverage reconcile logged `VST held=31.0000 but only 0.0000 covered`;
        # it was ultimately exited at $152.77 for ~$185 more loss than the stop
        # would have capped. This also contradicted the close-session prompt,
        # which tells the reviewer to hold overnight *because* the broker stop
        # is standing watch.
        #
        # Placing the stop post-fill also fixes a second latent bug: the OTO
        # leg was sized to the REQUESTED qty, so a partial entry fill left a
        # stop covering more shares than we own. `_place_entry_protection`
        # keys the stop to the ACTUAL filled qty.
        use_stop = (stop_loss_price is not None and stop_loss_price > 0
                    and order_side == OrderSide.BUY)

        if limit_price is not None:
            request = LimitOrderRequest(
                symbol=_to_alpaca_symbol(symbol), qty=qty, side=order_side,
                time_in_force=TimeInForce.DAY, limit_price=limit_price,
            )
        else:
            request = MarketOrderRequest(
                symbol=_to_alpaca_symbol(symbol), qty=qty, side=order_side,
                time_in_force=TimeInForce.DAY,
            )

        order = self.client.submit_order(request)
        bracket_info = f" [SL=${stop_loss_price} to be placed on fill]" if use_stop else ""
        logger.info("Order submitted: %s %s %s @ %s%s — status: %s",
                     side, qty, symbol, limit_price or "market", bracket_info,
                     str(getattr(order.status, "value", order.status)))
        return {
            "id": str(order.id),
            # alpaca-py OrderStatus is `(str, Enum)`. Plain `str(enum)`
            # returns 'OrderStatus.REJECTED' (the repr), not 'rejected'
            # (the value). `_order_accepted`'s rejection filter
            # lowercases and checks for the *value* form, so without
            # the .value unwrap a real broker rejection would slip past
            # as "accepted" and proceed through the pipeline (audit
            # 2026-05-27).
            "status": str(getattr(order.status, "value", order.status)),
            "symbol": _from_alpaca_symbol(order.symbol),
            # Echo back the parameters so downstream consumers (notifier,
            # audit log, finalize) can render orders without having to
            # join against the trades table for what was JUST submitted.
            # Pre-2026-05-12 this dict was {id, status, symbol} only and
            # the notifier could only show "BUY NVDA qty=?" — now it can
            # show "BUY NVDA qty=27 @$238.63 SL=$230".
            "side": side.lower(),
            "qty": qty,
            "limit_price": limit_price,
            "stop_loss_price": stop_loss_price if use_stop else None,
            # Signals the caller that this entry still OWES a protective stop
            # (see _place_entry_protection). Absent/None => nothing to place.
            "pending_stop_price": stop_loss_price if use_stop else None,
        }

    # 3% below the stop: a stop-MARKET fills at whatever the book has on a
    # gap-down (10%+ worse than the stop); a stop-limit caps the worst-case
    # fill. The buffer must be wide enough that routine volatility clears it
    # ("prioritize fill over price"). Trade-off: on gaps beyond -3% the limit
    # won't fill and the position stays open until a session can act.
    STOP_LIMIT_BUFFER_PCT = 0.03

    # Order states that mean "this order can never fill another share".
    _TERMINAL_ORDER_STATES = frozenset({
        "filled", "canceled", "cancelled", "expired", "rejected",
        "done_for_day", "stopped", "suspended",
    })

    def place_entry_protection(
        self, symbol: str, order_id: str, stop_price: float,
        *, requested_qty: float | None = None,
    ) -> dict | None:
        """Wait for an entry order to reach terminal, then place a GTC
        protective stop-limit for the ACTUAL filled qty.

        If the entry is STILL WORKING after the wait (slow tape, wide limit),
        the unfilled remainder is CANCELLED first — audit round 2: the 15s
        wait treated "still live" identically to "terminal 0-fill" and walked
        away, so a DAY entry limit could fill hours later with no stop
        watching it (and a resting BUY could even re-buy into a crash after an
        emergency liquidation). Cancelling converges the order; whatever DID
        fill by then gets its stop from the post-cancel re-read. Losing the
        unfilled remainder is the accepted cost of protection-first.

        Returns the stop order dict, or None when nothing was placed (entry
        filled 0 / stop submit failed). Never raises — a failure here must not
        abort the session, but it DOES leave the position naked, so it logs
        at ERROR and relies on the coverage-reconcile auto-repair belt.
        """
        try:
            status = self.wait_for_order_terminal(order_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("entry protection: wait failed for %s (%s): %s",
                           symbol, order_id, exc)
            status = None

        if (status or "").lower() not in self._TERMINAL_ORDER_STATES:
            # Still working — cancel the remainder so it can't fill unwatched.
            # A fill can land during cancel propagation; the post-cancel
            # re-read below protects whatever landed.
            logger.warning(
                "entry protection: %s entry %s still working after wait "
                "(status=%s) — cancelling the unfilled remainder so no share "
                "can fill without a stop watching it",
                symbol, order_id, status or "unknown",
            )
            try:
                self.client.cancel_order_by_id(order_id)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "entry protection: cancel of still-working entry %s (%s) "
                    "failed: %s — a later fill will be UNPROTECTED until the "
                    "next coverage reconcile", symbol, order_id, exc,
                )
            try:
                self.wait_for_order_terminal(order_id, timeout_seconds=10.0)
            except Exception:  # noqa: BLE001
                pass

        try:
            info = self.get_order_fill_info(order_id) or {}
        except Exception as exc:  # noqa: BLE001
            logger.warning("entry protection: fill info failed for %s: %s", symbol, exc)
            info = {}
        try:
            filled_qty = float(info.get("filled_qty") or 0)
        except (TypeError, ValueError):
            filled_qty = 0.0
        if filled_qty <= 0:
            logger.warning(
                "entry protection: %s entry %s filled 0 (status=%s) — no stop "
                "placed (nothing to protect)", symbol, order_id, status or "unknown",
            )
            return None
        if requested_qty and filled_qty < requested_qty:
            logger.warning(
                "entry protection: %s partially filled %.4f/%.4f — stop sized to "
                "the ACTUAL fill", symbol, filled_qty, requested_qty,
            )
        try:
            stop_order = self._submit_stop_limit_order(
                symbol=symbol, qty=filled_qty, stop_price=stop_price,
                limit_price=stop_price * (1 - self.STOP_LIMIT_BUFFER_PCT),
            )
            logger.info(
                "entry protection: GTC stop-limit placed for %s qty=%.4f @ stop $%.2f",
                symbol, filled_qty, stop_price,
            )
            return stop_order
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "entry protection FAILED for %s (%.4f shares held, stop $%.2f): %s "
                "— position is UNPROTECTED; next session's coverage reconcile "
                "must repair it", symbol, filled_qty, stop_price, exc,
            )
            return None

    def close_position(self, symbol: str) -> dict:
        order = self.client.close_position(_to_alpaca_symbol(symbol))
        logger.info("Closed position: %s", symbol)
        # Unwrap OrderStatus enum value (see submit_order — same reason).
        return {"id": str(order.id),
                "status": str(getattr(order.status, "value", order.status))}

    def _list_open_sell_stop_orders(self, symbol: str) -> list:
        try:
            from alpaca.trading.requests import GetOrdersRequest

            orders = self.client.get_orders(
                filter=GetOrdersRequest(
                    status=QueryOrderStatus.OPEN,
                    symbols=[_to_alpaca_symbol(symbol)],
                    nested=True,
                )
            )
        except Exception as exc:
            logger.warning("replace_stop_loss: failed to list open orders for %s: %s", symbol, exc)
            return []

        stop_orders = []
        for order in orders or []:
            order_type = str(getattr(getattr(order, "order_type", None), "value",
                                    getattr(order, "order_type", ""))).lower()
            order_side = str(getattr(getattr(order, "side", None), "value",
                                    getattr(order, "side", ""))).lower()
            if "stop" in order_type and order_side == "sell":
                stop_orders.append(order)
        return stop_orders

    @staticmethod
    def _snapshot_stop_order(order) -> dict | None:
        try:
            qty = float(getattr(order, "qty", 0) or 0)
        except (TypeError, ValueError):
            qty = 0.0
        try:
            stop_price = float(getattr(order, "stop_price", 0) or 0)
        except (TypeError, ValueError):
            stop_price = 0.0
        try:
            limit_price = float(getattr(order, "limit_price", 0) or 0)
        except (TypeError, ValueError):
            limit_price = 0.0
        if qty <= 0 or stop_price <= 0:
            return None
        return {
            "id": str(order.id),
            "qty": qty,
            "stop_price": stop_price,
            "limit_price": limit_price or None,
        }

    def _submit_stop_limit_order(
        self,
        symbol: str,
        qty: float,
        stop_price: float,
        limit_price: float | None = None,
    ) -> dict:
        stop_price_q = _quantize_price(stop_price)
        limit_price_q = _quantize_price(
            limit_price if limit_price and limit_price > 0 else stop_price * 0.97,
        )
        req = StopLimitOrderRequest(
            symbol=_to_alpaca_symbol(symbol),
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            stop_price=stop_price_q,
            limit_price=limit_price_q,
        )
        order = self.client.submit_order(req)
        # Unwrap OrderStatus enum value (see submit_order — same reason).
        return {"id": str(order.id),
                "status": str(getattr(order.status, "value", order.status)),
                "symbol": symbol}

    def _restore_stop_orders(
        self, symbol: str, stop_specs: list[dict],
        *,
        check_idempotency: bool = False,
    ) -> tuple[int, list[dict]]:
        """Re-submit a set of cancelled stop specs. Best-effort per-spec —
        a single broker rejection doesn't abort the loop.

        ``check_idempotency`` controls whether we first query broker for
        already-alive stops and skip matching specs:

        - **False (default; in-line rollback path)** — the caller just
          cancelled these specs moments ago in the same method
          (cancel_protective_stops or replace_stop_loss partial-cancel
          rollback). The cancelled stops are not alive anymore at the
          broker by construction; checking would just slow the rollback
          and risk false-positives on Alpaca's eventual-consistency
          window (pending_cancel orders sometimes still appear in
          get_orders briefly).

        - **True (drain path)** — the caller is replaying a recovery
          intent persisted from a previous session. Specs that landed
          successfully in an earlier drain pass are alive at the broker;
          re-submitting them now would trigger held_for_orders /
          duplicate-protection rejections. Query open sell-stops first
          and skip specs whose (qty, stop_price) match a live stop
          within 1¢ tolerance. This closes the drain re-submission race
          documented in the design audit — finalize's
          reprotect-raised / restore-raised paths return the full
          cancelled_specs list, and drain's length-equality narrowing
          (pipeline.py:1039) can't distinguish "all failed" from
          "partial succeeded then raised", so it leaves the row's
          specs unchanged. Idempotency defends against the resulting
          re-submit dupes at the broker layer.

        Returns ``(restored_count, failed_specs)``. With idempotency on,
        ``restored_count`` includes already-alive-skipped specs (from
        the caller's perspective, coverage is intact either way).
        """
        existing_alive: list[dict] = []
        if check_idempotency:
            try:
                for order in self._list_open_sell_stop_orders(symbol):
                    snap = self._snapshot_stop_order(order)
                    if snap is not None:
                        existing_alive.append(snap)
            except Exception as exc:
                # If we can't see existing stops, fall through to the
                # non-idempotent behavior — broker's own duplicate
                # detection is the last line.
                logger.warning(
                    "_restore_stop_orders: failed to list existing stops for %s "
                    "(idempotency check skipped): %s",
                    symbol, exc,
                )

        def _spec_matches(spec: dict, alive: dict) -> bool:
            """Two specs match when qty and stop_price are within rounding."""
            try:
                if abs(float(spec.get("qty", 0)) - float(alive.get("qty", 0))) > 1e-6:
                    return False
                spec_stop = float(spec.get("stop_price", 0))
                alive_stop = float(alive.get("stop_price", 0))
                # 1 cent tolerance covers _quantize_price rounding.
                return abs(spec_stop - alive_stop) <= 0.01
            except (TypeError, ValueError):
                return False

        restored = 0
        skipped_already_alive = 0
        failed_specs: list[dict] = []
        for spec in stop_specs:
            if existing_alive and any(_spec_matches(spec, alive) for alive in existing_alive):
                # Already alive at broker (likely landed in a prior
                # drain pass). Treat as restored from the caller's
                # perspective; do NOT re-submit.
                skipped_already_alive += 1
                restored += 1
                logger.info(
                    "_restore_stop_orders: %s @ $%.2f qty=%s already alive "
                    "at broker — skipping re-submit (idempotent)",
                    symbol, float(spec.get("stop_price", 0)), spec.get("qty"),
                )
                continue
            try:
                self._submit_stop_limit_order(
                    symbol=symbol,
                    qty=spec["qty"],
                    stop_price=spec["stop_price"],
                    limit_price=spec.get("limit_price"),
                )
                restored += 1
            except Exception as exc:
                logger.error(
                    "replace_stop_loss: failed to restore prior stop for %s @ $%.2f: %s",
                    symbol, spec["stop_price"], exc,
                )
                failed_specs.append(spec)
        if restored:
            new_submits = restored - skipped_already_alive
            if skipped_already_alive:
                logger.warning(
                    "replace_stop_loss rollback: restored %d/%d prior stop order(s) "
                    "for %s (%d newly submitted, %d already alive)",
                    restored, len(stop_specs), symbol, new_submits, skipped_already_alive,
                )
            else:
                logger.warning(
                    "replace_stop_loss rollback: restored %d/%d prior stop order(s) for %s",
                    restored, len(stop_specs), symbol,
                )
        return restored, failed_specs

    def shift_stops_down(self, symbol: str, amount: float) -> dict | None:
        """Lower EVERY open sell-stop for `symbol` by `amount`, preserving
        each stop's own level and qty.

        Ex-dividend flow (audit round 2): the old path read ONE stop level
        (first-match) and replace_stop_loss'd ALL stops with a single
        consolidated order — with per-BUY GTC stops now the steady state,
        that collapsed distinct per-lot levels into one and could TIGHTEN a
        wide lot's stop to the tightest lot's level. Shifting each spec
        keeps the per-lot geometry and just absorbs the mechanical gap.

        Returns {"id", "status", "symbol", "shifted", "total"} (id of the
        first re-placed stop) or None when nothing was shifted. Best-effort
        with rollback: cancel failures roll back already-cancelled stops;
        re-place failures restore the ORIGINAL spec for that stop.
        """
        if amount <= 0:
            return None
        specs: list[dict] = []
        for order in self._list_open_sell_stop_orders(symbol):
            spec = self._snapshot_stop_order(order)
            if spec is None:
                logger.warning(
                    "shift_stops_down: cannot snapshot stop %s for %s — aborting",
                    getattr(order, "id", "<unknown>"), symbol,
                )
                return None
            specs.append(spec)
        if not specs:
            return None
        if not self.cancel_snapshotted_stops(symbol, specs):
            return None   # rollback already handled inside
        # Submit each shifted stop ourselves (rather than via
        # _restore_stop_orders) so we hold the REAL Alpaca order id: the
        # caller records it as the TRAIL_STOP row's broker_order_id. The old
        # pseudo id `shift-{symbol}` was never an Alpaca UUID, so fill
        # reconciliation re-queried it every session forever (CEG/MSFT/KO
        # rows since 2026-08, ~240 "badly formed hexadecimal UUID" warnings
        # in October alone).
        restored = 0
        first_id: str | None = None
        failed = 0
        for spec in specs:
            try:
                order = self._submit_stop_limit_order(
                    symbol=symbol,
                    qty=spec["qty"],
                    stop_price=_quantize_price(spec["stop_price"] - amount),
                    limit_price=(_quantize_price(spec["limit_price"] - amount)
                                 if spec.get("limit_price") else None),
                )
            except Exception as exc:  # noqa: BLE001
                failed += 1
                logger.error(
                    "shift_stops_down: failed to re-place %s stop @ $%.2f qty=%s: %s "
                    "— restoring the original level", symbol,
                    spec["stop_price"] - amount, spec["qty"], exc,
                )
                # Protection at the old level beats no protection.
                self._restore_stop_orders(symbol, [spec])
                continue
            restored += 1
            if first_id is None and order.get("id"):
                first_id = order["id"]
        if failed:
            logger.error(
                "shift_stops_down: %d/%d stop(s) failed to shift for %s — "
                "originals restored where possible", failed, len(specs), symbol,
            )
        if restored <= 0:
            return None
        return {"id": first_id, "status": "accepted", "symbol": symbol,
                "shifted": restored, "total": len(specs)}

    def replace_stop_loss(
        self,
        symbol: str,
        new_stop_price: float,
        *,
        allow_lowering: bool = False,
    ) -> dict | None:
        """Replace an existing sell-stop with rollback so protection is preserved on failure.

        Used by the midday trailing-stop logic. Alpaca's OTO stop-loss leg cannot be edited
        in place, so we cancel + resubmit. Because that sequence is not atomic, this method
        snapshots existing stops and best-effort restores them if the replacement submit fails.
        Returns {id, status, symbol} on successful replacement, else None.
        """
        if new_stop_price <= 0:
            logger.warning("replace_stop_loss ignored: non-positive new_stop_price=%s", new_stop_price)
            return None

        stop_specs: list[dict] = []
        for order in self._list_open_sell_stop_orders(symbol):
            spec = self._snapshot_stop_order(order)
            if spec is None:
                logger.warning(
                    "replace_stop_loss: cannot safely snapshot existing stop %s for %s; aborting replacement",
                    getattr(order, "id", "<unknown>"), symbol,
                )
                return None
            stop_specs.append(spec)

        # Direction check: "trailing" means stop ratchets UP, never DOWN. If the
        # LLM hallucinates a lower stop (or the caller passes the wrong value),
        # accepting it would weaken existing protection — the opposite of what
        # a trail is for. Ex-dividend adjustments intentionally lower the stop
        # to absorb tomorrow's mechanical dividend gap, so that caller opts in
        # via allow_lowering=True.
        if stop_specs and not allow_lowering:
            highest_existing = max(spec["stop_price"] for spec in stop_specs)
            if new_stop_price <= highest_existing:
                logger.warning(
                    "replace_stop_loss rejected for %s: new_stop $%.4f is not "
                    "above highest existing stop $%.4f — trailing stops must "
                    "ratchet up only (protection would weaken).",
                    symbol, new_stop_price, highest_existing,
                )
                return None

        positions = [p for p in self.get_positions() if p.symbol == symbol]
        if not positions or positions[0].qty <= 0:
            logger.warning("replace_stop_loss: no open position in %s, nothing to protect", symbol)
            return None

        cancelled_specs: list[dict] = []
        for spec in stop_specs:
            try:
                self.client.cancel_order_by_id(spec["id"])
                cancelled_specs.append(spec)
            except Exception as exc:
                logger.warning("replace_stop_loss: cancel failed for order %s: %s", spec["id"], exc)
                # Always restore whatever we already cancelled. The previous
                # "if no open stops remain" gate was wrong for partial
                # failures: with [A, B, C], if A and B cancel cleanly and C
                # fails, the broker now shows [C] — the gate sees something
                # open and skips restore, leaving A's and B's qty
                # unprotected. Restore is safe even when C is still live;
                # at worst we end up with slightly more stops than minimal,
                # but full original coverage is preserved.
                if cancelled_specs:
                    restored, _failed = self._restore_stop_orders(symbol, cancelled_specs)
                    logger.warning(
                        "replace_stop_loss: rolled back %d/%d already-cancelled "
                        "stop(s) for %s after partial cancel failure",
                        restored, len(cancelled_specs), symbol,
                    )
                return None

        # Re-read position right before submit — in the sub-second window
        # between our cancel-stops and this submit, the position may have
        # been closed (liquidated by another path, or market-sold into a
        # fill). If it's gone, the new-stop submit would fail with a qty
        # mismatch AND our rollback would then re-attach a phantom stop to
        # a non-existent position. Bail cleanly in that case.
        fresh_positions = [p for p in self.get_positions() if p.symbol == symbol]
        if not fresh_positions or fresh_positions[0].qty <= 0:
            logger.warning(
                "replace_stop_loss: %s was closed between cancel and submit; "
                "NOT restoring old stops (position no longer exists)",
                symbol,
            )
            return None
        qty = fresh_positions[0].qty
        try:
            order = self._submit_stop_limit_order(symbol=symbol, qty=qty, stop_price=new_stop_price)
            logger.info(
                "Trailing stop placed for %s: replaced %d old stop(s), new stop @ $%.2f",
                symbol, len(cancelled_specs), new_stop_price,
            )
            return order
        except Exception as exc:
            logger.error("replace_stop_loss: failed to submit new stop for %s: %s", symbol, exc)
            # The Alpaca QueryOrderStatus.OPEN filter INCLUDES transitional
            # statuses (pending_cancel / pending_replace), so the orders we
            # just cancelled can still appear in this list for ~1s after the
            # cancel call returns AND a *different* stop placed by another
            # path could itself be in pending_cancel. Three things must all
            # be true for "visible" to count as real protection:
            #   1. the order's id is NOT in cancelled_specs (PR #75)
            #   2. the order's status is in an active state, not pending_*
            #   3. the *sum* of active stop qtys covers the current position
            # Miss any of those and `cancelled_specs` must be restored.
            ACTIVE_STATUSES = {"new", "accepted", "held", "partially_filled"}

            def _is_live_protection(order) -> bool:
                if str(getattr(order, "id", "")) in cancelled_ids:
                    return False
                status_attr = getattr(order, "status", None)
                status = str(getattr(status_attr, "value", status_attr) or "").lower()
                return status in ACTIVE_STATUSES

            def _stop_qty(order) -> float:
                try:
                    return float(getattr(order, "qty", 0) or 0)
                except (TypeError, ValueError):
                    return 0.0

            cancelled_ids = {
                str(spec.get("id")) for spec in cancelled_specs if spec.get("id")
            }
            visible = self._list_open_sell_stop_orders(symbol)
            live_stops = [o for o in visible if _is_live_protection(o)]
            covered_qty = sum(_stop_qty(o) for o in live_stops)
            position_qty = qty  # captured pre-submit at line 906; the position
                                # cannot have grown between then and now (this
                                # path doesn't BUY), so this is an upper bound
                                # for required coverage.
            if live_stops and covered_qty >= position_qty:
                logger.warning(
                    "replace_stop_loss: %d active stop(s) cover %.4f >= position %.4f for %s after submit failure; leaving stop state unchanged",
                    len(live_stops), covered_qty, position_qty, symbol,
                )
                return None
            if live_stops:
                logger.warning(
                    "replace_stop_loss: %d active stop(s) cover only %.4f of %.4f shares for %s; restoring cancelled specs to close the gap",
                    len(live_stops), covered_qty, position_qty, symbol,
                )
            restored, _failed = self._restore_stop_orders(symbol, cancelled_specs)
            if restored == 0:
                logger.error(
                    "replace_stop_loss: %s has no confirmed stop protection after replacement failure",
                    symbol,
                )
            return None
