import json
import logging
import os
import random
import socket
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd
import yfinance as yf
from fredapi import Fred

from src.trading_calendar import ET as ET_TZ, et_today

logger = logging.getLogger(__name__)

# fredapi uses urllib under the hood with no timeout kwarg. Install a
# module-level socket timeout so a hung FRED request can't blow past the
# plist's 600s kill budget. 15s is generous — FRED typically responds in
# <1s; anything slower is network / service trouble, degrade gracefully.
_FRED_TIMEOUT_S = 15.0

# Bounded retry (2026-12 audit, fred-no-retry): 12 of 93 mornings since
# 2026-08 lost a primary series to ONE transient FRED error (bare "None" /
# "Internal Server Error" ValueErrors, non-XML ParseError bodies). Retry
# those at most twice with a 1-2s jittered sleep. Socket timeouts are NOT
# retried — on 2026-08-27 seven series each burned the full 15s, and
# retrying timeouts would add minutes to a morning that already runs under
# the 20-minute wrapper. The whole summary is additionally capped at
# _FRED_SUMMARY_BUDGET_S of wall time; past it, remaining series fall back
# to the last-good cache (or None) without touching the network.
_FRED_MAX_EXTRA_ATTEMPTS = 2
_FRED_RETRY_SLEEP_RANGE_S = (1.0, 2.0)
_FRED_SUMMARY_BUDGET_S = 60.0

# Last-good cache: used ONLY as a labelled fallback when a fetch fails. The
# real observation dates travel with it, so staleness stays honest, and the
# indicator dict carries source="cache" which the macro agent renders as
# STALE and the freshness gates treat as not-fresh. Entries saved more than
# _CACHE_MAX_AGE_DAYS ago are ignored.
_DEFAULT_SERIES_CACHE_PATH = "data/macro/series_cache.json"
_CACHE_MAX_AGE_DAYS = 7

# Freshness definitions — the single source of truth shared by the macro
# agent's renderer, its code-side sanity gates and (in words) the prompt.
#
# DAILY series (VIX, DGS2/DGS10, DFF, HY OAS): FRED posts observation D-1
# during day D, so at the 09:30 ET morning run the latest available print is
# normally 1-2 business days old (measured 2026-08..12: VIX/DGS10/HY at T-2
# on ~85-90% of mornings). "Fresh" therefore means <= 2 business days; the
# old <= 1 gate was structurally unreachable for DGS10 / VIX.
DAILY_FRESH_MAX_BD = 2
# MONTHLY series (CPI, UNRATE, PCE) are dated by observation month and are
# published 1-4 weeks after it, so observation age is always 20-70 bd. They
# count as current until the NEXT print is overdue: ~35 business days after
# the observation month ends.
MONTHLY_RELEASE_WINDOW_BD = 35
MONTHLY_KEYS = ("inflation", "unemployment")
PRIMARY_KEYS = (
    "vix", "treasury", "fed_funds_rate",
    "inflation", "unemployment", "credit_spread",
)

# Same-day market snapshot (yfinance). FRED closes lag one to two sessions
# at the morning run; this gives the LLM the live ^VIX / ^TNX level next to
# them. Purely additive context — never substituted into the FRED fields.
_INTRADAY_TIMEOUT_S = 8.0
_INTRADAY_TICKERS = (("vix", "^VIX", False), ("us10y", "^TNX", True))


def _et_lookback_start(days: int) -> pd.Timestamp:
    """Pandas timestamp `days` days before the current ET trading day,
    used as the `observation_start` for FRED queries.

    Previously these sites used ``pd.Timestamp.now() - pd.Timedelta(days=N)``
    which is host-TZ-naive: a Linux-UTC host and a Mac-ET host would
    compute different lookback boundaries for the same calendar day.
    FRED has daily resolution so the practical drift is at most one
    daily observation — but the CLAUDE.md invariant is "any host TZ
    must produce the same data", and the staleness_days computation
    in this module already uses et_today() for the upper bound. Anchoring
    the lookback to et_today() too keeps the window symmetric.
    """
    return pd.Timestamp(et_today()) - pd.Timedelta(days=days)


def _is_retryable_fred_error(exc: BaseException) -> bool:
    """Transient FRED failures worth one more try.

    fredapi turns an HTTPError into ``ValueError(<xml message attr>)`` — a
    5xx shows up as ValueError("None") / ValueError("Internal Server
    Error"), and a 5xx with an HTML body as ``ET.ParseError``. 4xx answers
    ("Bad Request. The value for variable api_key ...", unknown series)
    will never succeed and are not retried. Timeouts / connection errors
    are not retried (see _FRED_MAX_EXTRA_ATTEMPTS).
    """
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return False
    if isinstance(exc, HTTPError):
        return exc.code >= 500
    if isinstance(exc, URLError):
        return False
    if isinstance(exc, ET.ParseError):
        return True
    if isinstance(exc, ValueError):
        msg = str(exc).strip().lower()
        for prefix in ("bad request", "not found", "forbidden",
                       "unauthorized", "no data exists"):
            if msg.startswith(prefix):
                return False
        return True
    return False


def _retry_sleep(seconds: float) -> None:
    """Indirection so tests can skip the jittered retry sleep."""
    time.sleep(seconds)


def _build_fred_holidays() -> np.ndarray:
    """US federal holidays + Good Friday, 2000-2040, as datetime64[D].

    Daily FRED series publish nothing on these days: DGS2/DGS10 follow the
    bond-market (≈ federal) calendar, VIX / HY OAS the exchange calendar,
    and the federal set + Good Friday covers every NYSE full-day holiday.
    Counting them as business days made the newest possible print read
    3 bd old on the ~2 mornings after every holiday (e.g. Fri 2026-11-27
    with the Tue 11/24 VIX close), forcing confidence 'low' and blocking
    any regime shift on data that could not be any newer. Using the union
    is lenient by at most one bd for VIX / HY on Columbus and Veterans Day,
    when equities trade but bonds do not.
    """
    try:
        from pandas.tseries.holiday import GoodFriday, USFederalHolidayCalendar
        fed = USFederalHolidayCalendar().holidays("2000-01-01", "2040-12-31")
        gf = GoodFriday.dates("2000-01-01", "2040-12-31")
        days = sorted({d.date() for d in fed} | {d.date() for d in gf})
        return np.array(days, dtype="datetime64[D]")
    except Exception as e:  # noqa: BLE001 — degrade to weekday-only counting
        logger.warning("FRED holiday calendar unavailable (%s) — counting weekdays only", e)
        return np.array([], dtype="datetime64[D]")


_FRED_HOLIDAYS = _build_fred_holidays()


def _busdays_between(start: date, end: date) -> int:
    """Business days in [start, end), excluding weekends and FRED holidays."""
    return max(0, int(np.busday_count(start, end, holidays=_FRED_HOLIDAYS)))


def monthly_release_info(obs: pd.Timestamp | None, today: date) -> dict:
    """Release-based age for a monthly print dated by observation month.

    `release_age_bd` = business days since the observation month ended.
    The print is the current release until the NEXT one is overdue,
    i.e. while release_age_bd <= MONTHLY_RELEASE_WINDOW_BD.
    """
    if obs is None:
        return {"obs_month": None, "release_age_bd": None, "release_current": None}
    obs = pd.Timestamp(obs)
    next_month_start = (obs.normalize().replace(day=1) + pd.offsets.MonthBegin(1)).date()
    age = _busdays_between(next_month_start, today)
    return {
        "obs_month": obs.strftime("%Y-%m"),
        "release_age_bd": age,
        "release_current": age <= MONTHLY_RELEASE_WINDOW_BD,
    }


def indicator_freshness(key: str, d: dict | None) -> str:
    """Classify one macro_summary indicator as "fresh" / "stale" / "missing".

    - missing: no dict, or no usable staleness (FRED returned nothing).
    - cached last-good values (source="cache") are always "stale".
    - partial blocks (partial=True, e.g. treasury with a missing leg) are
      always "stale".
    - daily series: fresh iff staleness_days <= DAILY_FRESH_MAX_BD.
    - monthly series: fresh iff release_current is True. Legacy dicts
      without release_current fall back to the daily threshold.
    """
    if not isinstance(d, dict) or not d:
        return "missing"
    s = d.get("staleness_days")
    if not isinstance(s, int) or isinstance(s, bool):
        return "missing"
    if d.get("source") == "cache":
        return "stale"
    if d.get("partial"):
        # e.g. treasury with one leg missing: the block cannot be read
        # (no spread), so it never counts as a fresh indicator.
        return "stale"
    cadence = d.get("cadence") or ("monthly" if key in MONTHLY_KEYS else "daily")
    if cadence == "monthly":
        rc = d.get("release_current")
        if isinstance(rc, bool):
            return "fresh" if rc else "stale"
    return "fresh" if s <= DAILY_FRESH_MAX_BD else "stale"


class MacroDataProvider:
    def __init__(
        self,
        api_key: str,
        cache_path: str | os.PathLike | None = _DEFAULT_SERIES_CACHE_PATH,
    ):
        # Fail fast on missing/empty FRED_API_KEY. Without this guard, an
        # unset key silently fails on every series fetch inside
        # macro_analyst's run, leaving macro_summary as all-None — and
        # the symptom (PM sees `regime: unknown`, downgrades exposure) is
        # hours away from the root cause (wrong .env). Better to crash
        # at construction so the operator notices immediately at startup.
        if not api_key or not api_key.strip():
            raise ValueError(
                "FRED_API_KEY is empty or unset. Set it in .env — macro "
                "analysis cannot proceed without FRED access. Pass an "
                "explicit non-empty string here only if you intend to "
                "exercise the offline / mock path."
            )
        self.fred = Fred(api_key=api_key)
        # Relative path, like MacroStore's data/macro — resolved against the
        # process cwd (systemd runs from the project root). None disables.
        self._cache_path = Path(cache_path) if cache_path else None
        self._series_source: dict[str, str] = {}
        self._deadline: float | None = None

    # ------------------------------------------------------------------
    # FRED fetch: bounded retry + wall-time budget + last-good fallback
    # ------------------------------------------------------------------

    def _remaining_budget(self) -> float | None:
        deadline = getattr(self, "_deadline", None)
        if deadline is None:
            return None
        return deadline - time.monotonic()

    def _record_source(self, series_id: str, source: str) -> None:
        if not hasattr(self, "_series_source"):
            self._series_source = {}
        self._series_source[series_id] = source

    def _source(self, *series_ids: str) -> str:
        """'cache' if any of the series came from the last-good cache."""
        sources = getattr(self, "_series_source", {}) or {}
        if any(sources.get(sid) == "cache" for sid in series_ids):
            return "cache"
        return "fred"

    def _safe_get_series(self, series_id: str, **kwargs) -> pd.Series:
        attempts = 1 + _FRED_MAX_EXTRA_ATTEMPTS
        for attempt in range(1, attempts + 1):
            remaining = self._remaining_budget()
            if remaining is not None and remaining <= 0:
                logger.warning(
                    "FRED wall-time budget (%.0fs) exhausted before fetching "
                    "%s — skipping the network call", _FRED_SUMMARY_BUDGET_S,
                    series_id,
                )
                break
            timeout = _FRED_TIMEOUT_S
            if remaining is not None:
                timeout = max(1.0, min(_FRED_TIMEOUT_S, remaining))
            # Scoped socket timeout so other modules' sockets aren't affected.
            prev = socket.getdefaulttimeout()
            socket.setdefaulttimeout(timeout)
            try:
                result = self.fred.get_series(series_id, **kwargs)
                error = None
            except Exception as e:  # noqa: BLE001 — classified below
                result = None
                error = e
            finally:
                socket.setdefaulttimeout(prev)

            if error is None:
                self._record_source(series_id, "fred")
                if result is None or len(result) == 0:
                    # FRED responded successfully but returned 0 rows.
                    # Distinct from the exception path — usually a
                    # misconfigured series_id, a discontinued series, or a
                    # temporarily missing observation_start window. Surface
                    # so macro_analyst's `staleness_days: None` is actionable.
                    logger.warning(
                        "FRED returned 0 observations for %s (kwargs=%s) — "
                        "regime detection will see None freshness",
                        series_id, kwargs,
                    )
                    return pd.Series(dtype=float) if result is None else result
                self._save_cache(series_id, result)
                return result

            retry = _is_retryable_fred_error(error) and attempt < attempts
            logger.warning(
                "FRED API error for %s (attempt %d/%d%s): %s",
                series_id, attempt, attempts,
                ", retrying" if retry else "", error,
            )
            if not retry:
                break
            sleep_s = random.uniform(*_FRED_RETRY_SLEEP_RANGE_S)
            remaining = self._remaining_budget()
            if remaining is not None:
                if remaining <= sleep_s:
                    break
            _retry_sleep(sleep_s)

        cached = self._load_cache(series_id, kwargs.get("observation_start"))
        if cached is not None:
            logger.warning(
                "FRED %s unavailable — using cached last-good series (latest "
                "observation %s) as a labelled STALE fallback",
                series_id, cached.index[-1].date(),
            )
            self._record_source(series_id, "cache")
            return cached
        self._record_source(series_id, "error")
        return pd.Series(dtype=float)

    def _save_cache(self, series_id: str, series: pd.Series) -> None:
        path = getattr(self, "_cache_path", None)
        if path is None:
            return
        try:
            clean = series.dropna()
            if clean.empty:
                return
            data: dict = {}
            if path.exists():
                try:
                    loaded = json.loads(path.read_text())
                    if isinstance(loaded, dict):
                        data = loaded
                except Exception:  # noqa: BLE001 — corrupt cache is rebuilt
                    data = {}
            data[series_id] = {
                "saved_on": et_today().isoformat(),
                "obs": {
                    pd.Timestamp(idx).date().isoformat(): float(val)
                    for idx, val in clean.items()
                },
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            os.replace(tmp, path)
        except Exception as e:  # noqa: BLE001 — cache is best-effort
            logger.debug("FRED series cache write failed for %s: %s", series_id, e)

    def _load_cache(self, series_id: str, observation_start=None) -> pd.Series | None:
        path = getattr(self, "_cache_path", None)
        if path is None or not path.exists():
            return None
        try:
            entry = json.loads(path.read_text()).get(series_id)
            if not isinstance(entry, dict):
                return None
            saved_on = date.fromisoformat(entry["saved_on"])
            if (et_today() - saved_on).days > _CACHE_MAX_AGE_DAYS:
                return None
            obs = entry.get("obs") or {}
            series = pd.Series(
                {pd.Timestamp(k): float(v) for k, v in obs.items()},
                dtype=float,
            ).sort_index()
            if observation_start is not None:
                series = series[series.index >= pd.Timestamp(observation_start)]
            return series if not series.empty else None
        except Exception as e:  # noqa: BLE001 — cache is best-effort
            logger.debug("FRED series cache read failed for %s: %s", series_id, e)
            return None

    # ------------------------------------------------------------------
    # Freshness metadata
    # ------------------------------------------------------------------

    @staticmethod
    def _staleness_days(series: pd.Series) -> int | None:
        """Business days between the latest observation and today. None if series empty.

        None always means "no data at all" (FRED returned 0 rows) — never
        means "data exists but freshness unknown". _safe_get_series logs
        a WARNING on the empty-series path so the operator can see why a
        downstream staleness_days came back None.

        "Today" is the ET trading-day date — not the host-local date. CLAUDE.md
        invariant: any host TZ must produce the same data. Using `date.today()`
        here previously caused SGT-resident operators running before ET cutoff
        to see staleness ±1 day off vs the same data viewed from ET.
        """
        if series.empty:
            return None
        try:
            latest = pd.Timestamp(series.index[-1]).normalize()
            today = pd.Timestamp(et_today())
            # Business days, as the docstring promises (audit round 2:
            # calendar days made every Monday read "3 days stale" and
            # spuriously tripped the macro staleness sanity check after
            # each weekend/holiday).
            return _busdays_between(latest.date(), today.date())
        except Exception:
            return None

    @staticmethod
    def _as_of(series: pd.Series) -> str | None:
        if series.empty:
            return None
        try:
            return pd.Timestamp(series.index[-1]).date().isoformat()
        except Exception:
            return None

    def _daily_meta(self, series: pd.Series, *series_ids: str) -> dict:
        return {
            "as_of": self._as_of(series),
            "staleness_days": self._staleness_days(series),
            "cadence": "daily",
            "source": self._source(*series_ids),
        }

    @staticmethod
    def _monthly_release_info(series: pd.Series) -> dict:
        """Release-based age for a monthly series dated by observation month.

        `release_age_bd` = business days since the observation month ended.
        The print is the current release until the NEXT one is overdue,
        i.e. while release_age_bd <= MONTHLY_RELEASE_WINDOW_BD.
        """
        if series.empty:
            return monthly_release_info(None, et_today())
        try:
            return monthly_release_info(pd.Timestamp(series.index[-1]), et_today())
        except Exception:
            return {"obs_month": None, "release_age_bd": None, "release_current": None}

    def _monthly_meta(self, series: pd.Series, *series_ids: str) -> dict:
        return {
            "as_of": self._as_of(series),
            "staleness_days": self._staleness_days(series),
            "cadence": "monthly",
            "source": self._source(*series_ids),
            **self._monthly_release_info(series),
        }

    # ------------------------------------------------------------------
    # Indicators
    # ------------------------------------------------------------------

    def get_vix(self, lookback_days: int = 30) -> dict:
        series = self._safe_get_series(
            "VIXCLS",
            observation_start=_et_lookback_start(lookback_days),
        )
        series = series.dropna()
        if series.empty:
            return {"current": None, "mean_5d": None, "trend": "unknown",
                    **self._daily_meta(series, "VIXCLS")}
        current = float(series.iloc[-1])
        mean_5d = round(float(series.tail(5).mean()), 2)
        if len(series) >= 5:
            prev = float(series.iloc[-5])
            trend = "rising" if current > prev else "falling" if current < prev else "flat"
        else:
            trend = "unknown"
        return {
            "current": current,
            "mean_5d": mean_5d,
            "trend": trend,
            **self._daily_meta(series, "VIXCLS"),
        }

    def get_treasury_yields(self) -> dict:
        us2y_series = self._safe_get_series(
            "DGS2",
            observation_start=_et_lookback_start(14),
        ).dropna()
        us10y_series = self._safe_get_series(
            "DGS10",
            observation_start=_et_lookback_start(14),
        ).dropna()
        us2y = float(us2y_series.iloc[-1]) if not us2y_series.empty else None
        us10y = float(us10y_series.iloc[-1]) if not us10y_series.empty else None
        spread = (us10y - us2y) if us2y is not None and us10y is not None else None
        # Freshness of the block = the OLDER of the two legs (the spread is
        # only as current as its stalest input).
        legs = [s for s in (us10y_series, us2y_series) if not s.empty]
        anchor = min(legs, key=lambda s: s.index[-1]) if legs else us10y_series
        out = {
            "us2y": us2y,
            "us10y": us10y,
            "spread_2_10": round(spread, 4) if spread is not None else None,
            "inverted": spread < 0 if spread is not None else None,
            **self._daily_meta(anchor, "DGS2", "DGS10"),
        }
        # One leg missing (no fresh fetch and no cache): the curve cannot be
        # read, so the block must not count as a fresh indicator — it is
        # marked partial (→ STALE) and names the missing leg.
        missing = [name for name, v in (("2-Year", us2y), ("10-Year", us10y)) if v is None]
        if len(missing) == 1:
            out["partial"] = True
            out["missing_legs"] = missing
        return out

    def get_fed_funds_rate(self) -> dict:
        """Daily effective fed funds rate (DFF), not the monthly FEDFUNDS.

        DFF updates every business day, so rate cuts/hikes and policy shifts show
        up within 24 hours instead of at month-end.
        """
        series = self._safe_get_series(
            "DFF",
            observation_start=_et_lookback_start(30),
        ).dropna()
        if series.empty:
            return {"current": None, "change_30d": None, **self._daily_meta(series, "DFF")}
        current = float(series.iloc[-1])
        change_30d = float(current - series.iloc[0]) if len(series) >= 2 else 0.0
        return {
            "current": current,
            "change_30d": round(change_30d, 4),
            **self._daily_meta(series, "DFF"),
        }

    def get_inflation(self) -> dict:
        """Headline (CPIAUCSL) and core (CPILFESL) CPI — monthly series.

        Returns latest YoY % and MoM % for each, plus PCE (PCEPI) for the Fed's preferred gauge.
        Freshness (as_of / obs_month / release_current) follows headline CPI;
        PCE's own observation month is exposed as `pce_obs_month` because it
        is released ~2 weeks after CPI for the same month.
        """
        def _latest_yoy_mom(series_id: str) -> tuple[float | None, float | None, pd.Series]:
            s = self._safe_get_series(
                series_id,
                observation_start=_et_lookback_start(500),
            ).dropna()
            if len(s) < 13:
                return None, None, s
            yoy = float((s.iloc[-1] / s.iloc[-13] - 1) * 100)
            mom = float((s.iloc[-1] / s.iloc[-2] - 1) * 100) if len(s) >= 2 else None
            return round(yoy, 2), round(mom, 2) if mom is not None else None, s

        headline_yoy, headline_mom, headline_series = _latest_yoy_mom("CPIAUCSL")
        core_yoy, core_mom, _ = _latest_yoy_mom("CPILFESL")
        pce_yoy, _, pce_series = _latest_yoy_mom("PCEPI")
        return {
            "headline_cpi_yoy": headline_yoy,
            "headline_cpi_mom": headline_mom,
            "core_cpi_yoy": core_yoy,
            "core_cpi_mom": core_mom,
            "pce_yoy": pce_yoy,
            "pce_obs_month": self._monthly_release_info(pce_series)["obs_month"],
            **self._monthly_meta(headline_series, "CPIAUCSL", "CPILFESL"),
        }

    def get_unemployment(self) -> dict:
        """Unemployment rate (UNRATE) — monthly.

        Returns current level, 3-month change, and 12-month change. Rising unemployment
        is a classic late-cycle / risk-off signal (Sahm rule: +0.5pp in 3m ≈ recession).
        """
        series = self._safe_get_series(
            "UNRATE",
            observation_start=_et_lookback_start(500),
        ).dropna()
        if series.empty:
            return {"current": None, "change_3m": None, "change_12m": None,
                    **self._monthly_meta(series, "UNRATE")}
        current = float(series.iloc[-1])
        change_3m = float(current - series.iloc[-4]) if len(series) >= 4 else None
        change_12m = float(current - series.iloc[-13]) if len(series) >= 13 else None
        return {
            "current": round(current, 2),
            "change_3m": round(change_3m, 2) if change_3m is not None else None,
            "change_12m": round(change_12m, 2) if change_12m is not None else None,
            **self._monthly_meta(series, "UNRATE"),
        }

    def get_credit_spread(self) -> dict:
        """High-yield OAS (ICE BofA HY index, BAMLH0A0HYM2) — daily.

        Wider HY OAS = credit stress rising = risk-off signal. Historical ranges:
        < 300bps  = very benign, late cycle
        300-450   = normal
        450-600   = elevated, pay attention
        > 600     = stress, recession-like
        """
        series = self._safe_get_series(
            "BAMLH0A0HYM2",
            observation_start=_et_lookback_start(60),
        ).dropna()
        if series.empty:
            return {"current_bps": None, "change_30d_bps": None,
                    **self._daily_meta(series, "BAMLH0A0HYM2")}
        current = float(series.iloc[-1]) * 100  # FRED returns % — convert to bps
        # Anchor the reference to a DATE, not to the head of the window.
        #
        # 2026-07-16 audit: `series.iloc[0]` is the OLDEST observation in a
        # 60-CALENDAR-day fetch, so "change_30d_bps" was really a ~57-60 day
        # change — about 2x the advertised window, and on a live check it even
        # flipped the sign (code said -11.0 bps; the true 30-day change was
        # +6.0 bps). BAMLH0A0HYM2 is business-daily; keep the 60d fetch as
        # buffer for holidays/gaps, but take the last observation at or before
        # T-30d. (The wide window was inherited verbatim from the earlier
        # MONTHLY FEDFUNDS fetcher, where iloc[0] was harmless.)
        prior_30d = current
        if len(series) >= 2:
            cutoff = series.index[-1] - pd.Timedelta(days=30)
            prior = series[series.index <= cutoff]
            prior_30d = float(prior.iloc[-1] if not prior.empty else series.iloc[0]) * 100
        return {
            "current_bps": round(current, 1),
            "change_30d_bps": round(current - prior_30d, 1),
            **self._daily_meta(series, "BAMLH0A0HYM2"),
        }

    # ------------------------------------------------------------------
    # Same-day market snapshot (yfinance)
    # ------------------------------------------------------------------

    @staticmethod
    def _intraday_quote(symbol: str, is_yield: bool) -> dict | None:
        """Latest 5-minute bar for `symbol` plus the prior session's last bar.

        Bounded by _INTRADAY_TIMEOUT_S; any failure → None (never raises).
        The executor is shut down with wait=False so a stalled download
        can't hold the caller past the timeout (yfinance's own 5s request
        timeout bounds the orphaned thread).
        """
        def _fetch():
            return yf.Ticker(symbol).history(period="5d", interval="5m", timeout=5)

        ex = ThreadPoolExecutor(max_workers=1)
        try:
            df = ex.submit(_fetch).result(timeout=_INTRADAY_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 — incl. futures timeout
            logger.warning("Intraday snapshot fetch failed for %s: %s", symbol, e or type(e).__name__)
            return None
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        try:
            if df is None or df.empty or "Close" not in df.columns:
                return None
            closes = df["Close"].dropna()
            if closes.empty:
                return None
            idx = pd.DatetimeIndex(closes.index)
            if idx.tz is None:
                idx = idx.tz_localize("UTC")
            idx = idx.tz_convert(ET_TZ)
            last_ts = idx[-1]
            last = float(closes.iloc[-1])
            prior_mask = [ts.date() < last_ts.date() for ts in idx]
            prior = closes[prior_mask]
            prior_close = float(prior.iloc[-1]) if not prior.empty else None
            # ^TNX has historically been quoted as yield x10 (42.5 = 4.25%).
            if is_yield and last > 20:
                last /= 10.0
                prior_close = prior_close / 10.0 if prior_close is not None else None
            return {
                "last": round(last, 3 if is_yield else 2),
                "prior_close": (round(prior_close, 3 if is_yield else 2)
                                if prior_close is not None else None),
                "as_of": last_ts.strftime("%Y-%m-%d %H:%M ET"),
                "is_today": last_ts.date() == et_today(),
            }
        except Exception as e:  # noqa: BLE001
            logger.warning("Intraday snapshot parse failed for %s: %s", symbol, e)
            return None

    def get_intraday_snapshot(self) -> dict:
        """Same-day ^VIX and ^TNX from yfinance, labelled as intraday.

        FRED stays the source of the official closes; this is context so the
        morning macro read is not blind to a move since the last FRED print.
        Each leg degrades to None independently.
        """
        out: dict = {"source": "yfinance intraday (not FRED close)"}
        for key, symbol, is_yield in _INTRADAY_TICKERS:
            try:
                out[key] = self._intraday_quote(symbol, is_yield)
            except Exception as e:  # noqa: BLE001 — never fail the morning
                logger.warning("Intraday snapshot failed for %s: %s", symbol, e)
                out[key] = None
        return out

    def get_macro_summary(self, include_intraday: bool = False) -> dict:
        """All six primary indicators (+ optional same-day snapshot).

        FRED wall time is capped at _FRED_SUMMARY_BUDGET_S for the whole
        summary; series that cannot be fetched inside it fall back to the
        last-good cache (labelled source="cache") or None.
        """
        self._series_source = {}
        self._deadline = time.monotonic() + _FRED_SUMMARY_BUDGET_S
        try:
            summary = {
                "vix": self.get_vix(),
                "treasury": self.get_treasury_yields(),
                "fed_funds_rate": self.get_fed_funds_rate(),
                "inflation": self.get_inflation(),
                "unemployment": self.get_unemployment(),
                "credit_spread": self.get_credit_spread(),
            }
        finally:
            self._deadline = None
        if include_intraday:
            try:
                summary["intraday"] = self.get_intraday_snapshot()
            except Exception as e:  # noqa: BLE001 — never fail the morning
                logger.warning("Intraday snapshot failed: %s", e)
                summary["intraday"] = {"source": "yfinance intraday (not FRED close)",
                                       "vix": None, "us10y": None}
        return summary
