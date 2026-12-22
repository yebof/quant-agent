import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from src.models import OHLCV
from src.util.time import et_today

logger = logging.getLogger(__name__)

_VALUATION_TIMEOUT_S = 10  # per-symbol ceiling on yfinance .info hang
_DOWNLOAD_TIMEOUT_S = 30   # per-call ceiling on yf.download() hang — same risk as .info,
                            # without this a network stall hangs the whole session window
                            # until the launchd outer kill (~20min) fires.
# Freshness repair (2026-10-22: the previous session's bar was NaN for all 156
# symbols, and the universe was analysed on closes two sessions old).
_FRESH_WINDOW_ROWS = 20    # a dropped row this recent sits inside MA20 / ATR14 / RSI14
_REPAIR_BUDGET_S = 120.0   # per process. A full-universe repair takes ~35s; this only
                           # stops a hanging Alpaca from outliving the wrapper.

# Keyed by the canonical sector name used everywhere else (yfinance + MacroSectorGuidance enum).
SECTOR_ETFS = {
    "Technology": "XLK",
    "Healthcare": "XLV",
    "Financial Services": "XLF",
    "Consumer Cyclical": "XLY",
    "Communication Services": "XLC",
    "Industrials": "XLI",
    "Consumer Defensive": "XLP",
    "Energy": "XLE",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Basic Materials": "XLB",
}


class MarketDataProvider:
    def __init__(self, fallback_bars=None):
        """
        fallback_bars: optional callable `(symbol, lookback_days) -> list[OHLCV]`,
        accepting `include_today=True` when a caller asks get_ohlcv for it.
        Used when yfinance returns empty (rate limit, outage, transient gap).
        Pipeline typically wires this to `broker.get_bars` so Alpaca data
        keeps TA alive when yfinance flakes.
        """
        self._fallback_bars = fallback_bars
        self._previous_session_fn = None
        self._previous_session: tuple | None = None   # (today, date | None)
        self._repair_spent_s = 0.0
        # Symbols whose last get_ohlcv lacks the newest completed session.
        self.stale_symbols: set[str] = set()

    def set_fallback_bars(self, fn) -> None:
        """`fn` must return split- AND dividend-adjusted bars: yfinance's are,
        and callers cannot tell which source answered."""
        self._fallback_bars = fn

    def set_previous_session_fn(self, fn) -> None:
        """Optional `() -> date | None`: last trading day before today. Lets
        get_ohlcv notice a newest row that is absent rather than NaN."""
        self._previous_session_fn = fn

    def _expected_newest(self, today):
        """Last completed session, looked up once per day (None = unknown)."""
        if self._previous_session is None or self._previous_session[0] != today:
            value = None
            if self._previous_session_fn is not None:
                try:
                    value = self._previous_session_fn()
                except Exception as e:  # noqa: BLE001
                    logger.warning("previous-session lookup failed: %s", e)
            self._previous_session = (today, value if isinstance(value, date) else None)
        return self._previous_session[1]

    def _repair_recent_gap(self, symbol: str, lookback_days: int,
                           bars: list, missing: set,
                           include_today: bool = False) -> list:
        """Replace `bars` with the fallback series when it has a session that
        yfinance lacks. The whole series is swapped, never spliced, so prices
        and volumes stay on one basis. One attempt; otherwise the clean
        yfinance bars stand."""
        if self._repair_spent_s >= _REPAIR_BUDGET_S:
            logger.warning("bar repair budget spent — %s keeps its gap", symbol)
            return bars
        started = time.monotonic()
        alt = self._try_fallback(
            symbol, lookback_days, reason="yfinance recent bar missing",
            include_today=include_today,
        )
        self._repair_spent_s += time.monotonic() - started
        # Shorter history would distort MA50; an older last bar is no repair.
        if (len(alt) >= len(bars) and alt and alt[-1].date >= bars[-1].date
                and missing & {b.date for b in alt}):
            return alt
        return bars

    def _try_fallback(self, symbol: str, lookback_days: int, reason: str,
                      include_today: bool = False) -> list:
        """Route through the Alpaca fallback source; [] when unavailable."""
        if self._fallback_bars is None:
            return []
        try:
            extra = {"include_today": True} if include_today else {}
            bars = self._fallback_bars(symbol, lookback_days, **extra) or []
            if bars:
                logger.info("%s for %s, fallback source returned %d bars",
                            reason, symbol, len(bars))
            # 2026-09-22 review: this used to recurse into itself when the
            # fallback returned [] ("all-NaN" retry) — an unbounded recursion
            # that burned ~1000 Alpaca calls / ~4 min per delisted ticker
            # (AT on 9/16, OIG on 9/19) inside the evening session. An empty
            # fallback is deterministic (delisted symbol, outage); retrying
            # the identical request cannot help. The all-NaN case is handled
            # in get_ohlcv after the dropna scrub, where it belongs.
            if bars:
                # When this answers alone (yfinance empty), nothing else
                # checks its last bar. After a repair get_ohlcv re-marks.
                expected = self._expected_newest(et_today())
                if expected is not None and bars[-1].date < expected:
                    self.stale_symbols.add(symbol)
                else:
                    self.stale_symbols.discard(symbol)
            return bars
        except Exception as e:  # noqa: BLE001
            logger.warning("fallback_bars failed for %s: %s", symbol, e)
            return []

    def get_unadjusted_closes(self, symbol: str, start, end) -> list[tuple]:
        """Raw (NOT dividend-adjusted) daily closes in [start, end] as
        [(date, close)], oldest first; [] on any failure.

        REPORTING ONLY (audit 2026-12 #23): the paper NAV is a price-only
        series (Alpaca paper credited 1 of ~15 dividends owed), so a
        benchmark must be SPY's price return too. get_ohlcv keeps yfinance's
        adjusted default on purpose — every TA indicator and the ex-dividend
        stop logic read it — so this is a separate fetch.
        """
        import math
        end_excl = end + timedelta(days=1)   # yfinance `end` is exclusive

        def _download():
            return yf.download(symbol, start=str(start), end=str(end_excl),
                               progress=False, auto_adjust=False)
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                df = ex.submit(_download).result(timeout=_DOWNLOAD_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 — timeout / crash → no benchmark
            logger.warning("unadjusted close fetch failed for %s: %s", symbol, e)
            return []
        if df is None or getattr(df, "empty", True):
            return []
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if "Close" not in df.columns:
            return []
        out: list[tuple] = []
        for idx, val in df["Close"].dropna().items():
            try:
                v = float(val)
                d = idx.date() if hasattr(idx, "date") else idx
            except (TypeError, ValueError):
                continue
            if math.isfinite(v) and v > 0 and start <= d <= end:
                out.append((d, v))
        return out

    def get_ohlcv(self, symbol: str, lookback_days: int = 120, *,
                  include_today: bool = False) -> list[OHLCV]:
        """Daily bars, oldest first, through the last session BEFORE today.

        `include_today=True` adds today's bar. Pass it only after the session
        close: indicators, the pre-filter and the ex-dividend stop logic must
        never see a partial bar, hence the default.
        """
        today = et_today()  # ET to match US-market sessions
        start = today - timedelta(days=lookback_days)
        # yfinance `end` is exclusive.
        end = today + timedelta(days=1) if include_today else today

        def _download():
            return yf.download(symbol, start=str(start), end=str(end), progress=False)

        df = None
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                df = ex.submit(_download).result(timeout=_DOWNLOAD_TIMEOUT_S)
        except FuturesTimeout:
            logger.warning("yfinance download timed out for %s after %ds", symbol, _DOWNLOAD_TIMEOUT_S)
        except Exception as e:
            logger.warning("yfinance download crashed for %s: %s", symbol, e)
        if df is None or df.empty:
            # yfinance returned nothing — try fallback before giving up.
            return self._try_fallback(symbol, lookback_days, reason="yfinance empty",
                                      include_today=include_today)
        # yfinance may return MultiIndex columns for single ticker
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        # Drop NaN rows BEFORE constructing OHLCV records. yfinance batch
        # downloads (and single-symbol calls during halts / pre-IPO dates /
        # transient outages) can return rows where one or more OHLCV cells
        # are NaN. `int(NaN)` raises ValueError and `float(NaN)` silently
        # propagates `nan` into downstream TA indicators (RSI / Bollinger /
        # MACD all accept NaN and return NaN-tainted values that the LLM
        # then treats as real signal). Filter at the boundary so callers
        # always see clean bars or an empty list.
        required_cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
        clean_df = df.dropna(subset=required_cols) if required_cols else df
        if required_cols and clean_df.empty:
            # audit round 2: an ALL-NaN frame passes the `df.empty` gate (it
            # isn't empty) — same degraded feed as "empty", so route it to
            # the Alpaca fallback too. Single attempt, no recursion.
            logger.warning("yfinance returned only NaN rows for %s — trying fallback", symbol)
            return self._try_fallback(symbol, lookback_days, reason="yfinance all-NaN",
                                      include_today=include_today)
        if len(clean_df) < len(df):
            logger.warning(
                "yfinance returned %d row(s) with NaN OHLCV for %s — dropped; "
                "%d clean rows remain",
                len(df) - len(clean_df), symbol, len(clean_df),
            )
        bars = []
        for idx, row in clean_df.iterrows():
            bars.append(
                OHLCV(
                    date=idx.date(),
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                    volume=int(row["Volume"]),
                )
            )
        if not bars:
            return bars
        clean_dates = {b.date for b in bars}
        missing = {i.date() for i in df.index[-_FRESH_WINDOW_ROWS:]} - clean_dates
        expected = self._expected_newest(today)
        if expected is not None:
            # A NaN row dated on a market holiday is not a missing session.
            newest = today if include_today else expected
            missing = {d for d in missing if d <= newest}
            if expected > bars[-1].date:
                missing.add(expected)
        if missing:
            bars = self._repair_recent_gap(symbol, lookback_days, bars, missing,
                                           include_today=include_today)
        if missing and bars[-1].date < max(missing):
            self.stale_symbols.add(symbol)
        else:
            self.stale_symbols.discard(symbol)
        return bars

    def get_upcoming_ex_dividend(self, symbol: str) -> dict:
        """Return {date, amount} for a symbol's upcoming ex-dividend, or {}.

        Used by midday ex-div adjustment to lower stops by dividend amount
        before the ex-div gap triggers them for a non-thesis reason.
        Bounded by a 10s timeout per symbol — same pattern as valuations.
        """
        from datetime import date as _date

        def _fetch():
            try:
                return yf.Ticker(symbol).info or {}
            except Exception as e:
                logger.warning("ex-div fetch failed for %s: %s", symbol, e)
                return {}

        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                info = ex.submit(_fetch).result(timeout=_VALUATION_TIMEOUT_S)
        except FuturesTimeout:
            logger.warning("ex-div fetch timed out for %s", symbol)
            return {}

        ex_ts = info.get("exDividendDate")
        amount = info.get("lastDividendValue")
        if amount is None:
            annual = info.get("trailingAnnualDividendRate")
            # Most US large-caps pay quarterly; fall back to annual/4 if we
            # don't have a concrete last-event value.
            if annual:
                try:
                    amount = float(annual) / 4
                except (TypeError, ValueError):
                    amount = None
        if ex_ts is None or amount is None:
            return {}
        try:
            # audit round 2: exDividendDate is UTC-midnight epoch; a host-local
            # parse shifts the date on any TZ east of UTC (SG host: +1 day off).
            from datetime import datetime as _dtt, timezone as _tz
            ex_date = _dtt.fromtimestamp(float(ex_ts), tz=_tz.utc).date()
        except (TypeError, ValueError, OSError):
            return {}
        try:
            amount = round(float(amount), 4)
        except (TypeError, ValueError):
            return {}
        if amount <= 0:
            return {}
        return {"date": ex_date, "amount": amount}

    def get_valuation_metrics(self, symbol: str) -> dict:
        """Fetch trailing PE, forward PE, and price-to-sales from yfinance.

        Returns a dict with keys trailing_pe, forward_pe, ps_ratio. Any field
        unavailable (ETFs, newly-listed names, or transient yfinance gaps)
        comes back as None. Bounded by a 10s timeout per symbol so a stalled
        network request can't eat the morning's launchd budget.
        """
        def _fetch():
            try:
                info = yf.Ticker(symbol).info or {}
            except Exception as e:
                logger.warning("valuation fetch failed for %s: %s", symbol, e)
                return {}
            return info

        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                info = ex.submit(_fetch).result(timeout=_VALUATION_TIMEOUT_S)
        except FuturesTimeout:
            logger.warning("valuation fetch timed out for %s (>%.0fs)", symbol, _VALUATION_TIMEOUT_S)
            info = {}

        def _num(v):
            if v is None:
                return None
            try:
                return round(float(v), 2)
            except (TypeError, ValueError):
                return None

        return {
            "trailing_pe": _num(info.get("trailingPE")),
            "forward_pe": _num(info.get("forwardPE")),
            "ps_ratio": _num(info.get("priceToSalesTrailing12Months")),
        }

    def get_fundamentals_digest(self, symbol: str) -> dict | None:
        """Numbers-only quarterly digest (yfinance) for stocks without a
        10-Q/10-K analysis — see src/data/fundamentals_digest.py. None on
        any failure."""
        from src.data.fundamentals_digest import fetch_fundamentals_digest
        return fetch_fundamentals_digest(symbol)

    def get_sector_performance(self, period: str = "5d") -> dict[str, float]:
        etf_symbols = list(SECTOR_ETFS.values())

        def _download():
            return yf.download(etf_symbols, period=period, progress=False)

        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                df = ex.submit(_download).result(timeout=_DOWNLOAD_TIMEOUT_S)
        except FuturesTimeout:
            logger.warning("yfinance sector_performance timed out after %ds", _DOWNLOAD_TIMEOUT_S)
            return {}
        except Exception as e:
            logger.warning("yfinance sector_performance crashed: %s", e)
            return {}
        if df is None or df.empty:
            return {}
        result = {}
        for sector, etf in SECTOR_ETFS.items():
            try:
                if isinstance(df.columns, pd.MultiIndex):
                    # Real yfinance: (field, ticker) — df["Close"][etf]
                    # Some mocks use: (ticker, field) — df[etf]["Close"]
                    level0_vals = df.columns.get_level_values(0).unique().tolist()
                    if "Close" in level0_vals:
                        close = df["Close"][etf]
                    else:
                        close = df[etf]["Close"]
                else:
                    close = df["Close"]
                # Drop NaN before slicing — a delisted / paused ETF in a
                # batch download can return a column with leading/trailing
                # NaN. iloc[0] or iloc[-1] would then yield NaN and silently
                # report a NaN sector return.
                close = close.dropna()
                if len(close) >= 2:
                    pct = ((close.iloc[-1] - close.iloc[0]) / close.iloc[0]) * 100
                    if pd.notna(pct):
                        result[sector] = round(float(pct), 2)
            except (KeyError, IndexError):
                continue
        return result
