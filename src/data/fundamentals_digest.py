"""Numbers-only quarterly fundamentals digest from yfinance.

For universe stocks that never file a 10-Q / 10-K — foreign private issuers
on 20-F / 40-F / 6-K (TSM, ASML, NVO, NOK, EQNR, CCJ as of 2026-12) — the
SEC earnings pipeline produces nothing, so evening's thesis_health_review
had no fundamentals view of them at all. This builds a small, clearly
labelled digest from yfinance's quarterly income statement / balance sheet:
revenue (+YoY / QoQ), gross / operating margin, net income (+YoY), cash,
total debt — in the issuer's reporting currency.

It is NOT a filing analysis: no LLM, no guidance, no narrative. The label
"fundamentals (yfinance, no filing analysis)" travels with it so the reader
never mistakes it for one. Every failure degrades to None.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from datetime import date, datetime

logger = logging.getLogger(__name__)

DIGEST_LABEL = "fundamentals (yfinance, no filing analysis)"
DIGEST_SOURCE = "yfinance_fundamentals"
_FETCH_TIMEOUT_S = 15.0

_REVENUE_ROWS = ("Total Revenue", "Operating Revenue")
_GROSS_ROWS = ("Gross Profit",)
_OPINC_ROWS = ("Operating Income", "Total Operating Income As Reported")
_NET_ROWS = ("Net Income", "Net Income Common Stockholders")
_CASH_ROWS = ("Cash And Cash Equivalents",
              "Cash Cash Equivalents And Short Term Investments")
_DEBT_ROWS = ("Total Debt",)


def _to_date(col) -> date | None:
    if isinstance(col, datetime):
        return col.date()
    if isinstance(col, date):
        return col
    to_py = getattr(col, "to_pydatetime", None)
    if callable(to_py):
        try:
            return to_py().date()
        except Exception:  # noqa: BLE001
            return None
    try:
        return datetime.fromisoformat(str(col)[:10]).date()
    except ValueError:
        return None


def _value(df, rows: tuple[str, ...], col) -> float | None:
    """First finite value among `rows` for column `col`."""
    if df is None:
        return None
    index = getattr(df, "index", [])
    for row in rows:
        if row not in index:
            continue
        try:
            v = float(df.loc[row, col])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(v):
            return v
    return None


def _human(v: float | None) -> str:
    if v is None:
        return "n/a"
    a = abs(v)
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"{v / div:.2f}{suf}"
    return f"{v:.0f}"


def _pct_change(cur: float | None, prev: float | None) -> str | None:
    """Signed % change, or "n/m" when the base is ≤ 0 or the move is so
    large (> 999%) that a near-zero base makes the figure meaningless."""
    if cur is None or prev is None:
        return None
    if prev <= 0:
        return "n/m"
    pct = (cur - prev) / prev * 100
    if abs(pct) > 999:
        return "n/m"
    return f"{pct:+.1f}%"


def _sorted_columns(df) -> list[tuple[date, object]]:
    cols = []
    for c in list(getattr(df, "columns", [])):
        d = _to_date(c)
        if d is not None:
            cols.append((d, c))
    cols.sort(key=lambda x: x[0], reverse=True)
    return cols


def _find_prior(cols, latest: date, lo_days: int, hi_days: int):
    for d, c in cols:
        gap = (latest - d).days
        if lo_days <= gap <= hi_days:
            return c
    return None


def build_fundamentals_digest(
    symbol: str, income_q, balance_q=None, currency: str | None = None,
) -> dict | None:
    """Pure formatter over yfinance-shaped DataFrames (rows = line items,
    columns = quarter-end dates). Returns None when there is no revenue for
    the latest quarter. YoY / QoQ compare by DATE (365±30d / 70-120d), not
    by column position — yfinance drops quarters (CCJ had no 2026-06-30)."""
    if income_q is None or getattr(income_q, "empty", True):
        return None
    cols = _sorted_columns(income_q)
    if not cols:
        return None
    latest_d, latest_c = cols[0]
    rev = _value(income_q, _REVENUE_ROWS, latest_c)
    if rev is None:
        return None
    yoy_c = _find_prior(cols, latest_d, 335, 395)
    qoq_c = _find_prior(cols, latest_d, 70, 120)

    bits: list[str] = []
    rev_bit = f"Revenue {_human(rev)}"
    chg: list[str] = []
    for tag, col in (("YoY", yoy_c), ("QoQ", qoq_c)):
        if col is None:
            continue
        p = _pct_change(rev, _value(income_q, _REVENUE_ROWS, col))
        if p:
            chg.append(f"{tag} {p}")
    if chg:
        rev_bit += f" ({', '.join(chg)})"
    bits.append(rev_bit)

    gross = _value(income_q, _GROSS_ROWS, latest_c)
    if gross is not None and rev:
        bits.append(f"Gross margin {gross / rev * 100:.1f}%")
    opinc = _value(income_q, _OPINC_ROWS, latest_c)
    if opinc is not None and rev:
        bits.append(f"Op margin {opinc / rev * 100:.1f}%")
    net = _value(income_q, _NET_ROWS, latest_c)
    if net is not None:
        net_bit = f"Net income {_human(net)}"
        if yoy_c is not None:
            p = _pct_change(net, _value(income_q, _NET_ROWS, yoy_c))
            if p:
                net_bit += f" (YoY {p})"
        bits.append(net_bit)

    if balance_q is not None and not getattr(balance_q, "empty", True):
        bcols = _sorted_columns(balance_q)
        if bcols:
            bc = bcols[0][1]
            cash = _value(balance_q, _CASH_ROWS, bc)
            debt = _value(balance_q, _DEBT_ROWS, bc)
            if cash is not None:
                bits.append(f"Cash {_human(cash)}")
            if debt is not None:
                bits.append(f"Total debt {_human(debt)}")

    cur = (currency or "").strip().upper() or None
    return {
        "symbol": symbol.upper(),
        "source": DIGEST_SOURCE,
        "label": DIGEST_LABEL,
        "period_end": latest_d.isoformat(),
        "currency": cur,
        "headline": " · ".join(bits),
    }


def fetch_fundamentals_digest(symbol: str, timeout_s: float = _FETCH_TIMEOUT_S) -> dict | None:
    """yfinance fetch + `build_fundamentals_digest`, bounded by `timeout_s`.
    Any failure / timeout → None (logged at WARNING)."""
    def _fetch():
        import yfinance as yf
        t = yf.Ticker(symbol)
        income = t.quarterly_income_stmt
        balance = t.quarterly_balance_sheet
        currency = None
        try:
            currency = (t.info or {}).get("financialCurrency")
        except Exception:  # noqa: BLE001 — currency is a nice-to-have
            currency = None
        return income, balance, currency

    ex = ThreadPoolExecutor(max_workers=1)
    try:
        income, balance, currency = ex.submit(_fetch).result(timeout=timeout_s)
    except FuturesTimeout:
        logger.warning("fundamentals digest timed out for %s (>%.0fs)", symbol, timeout_s)
        return None
    except Exception as e:  # noqa: BLE001
        logger.warning("fundamentals digest fetch failed for %s: %s", symbol, e)
        return None
    finally:
        ex.shutdown(wait=False)
    try:
        return build_fundamentals_digest(symbol, income, balance, currency)
    except Exception as e:  # noqa: BLE001
        logger.warning("fundamentals digest build failed for %s: %s", symbol, e)
        return None
