"""Re-render stored macro_analyst inputs into the CURRENT indicator format.

Why this exists: `src.replay.replay_decision` feeds a stored
`input_message` to the current prompt unchanged. The 2026-12 macro audit
changed the input format and the prompt's freshness rules together:
before it, daily series had no freshness at all, monthly prints read
"(stale 29d)", and there was no intraday snapshot. Replaying those old
inputs through the new prompt would mostly measure the new prompt being
confused by the old format. This module rebuilds the indicator section
of each old input with `MacroAnalystAgent.render_indicator_section`
(the exact live renderer) and leaves the rest of the message (prior
state, news, universe) byte-for-byte unchanged.

Freshness reconstruction, per indicator:
  - daily series (VIX, DGS2/DGS10, DFF, HY OAS): the `as_of` date is the
    latest observation strictly before the run date (within 15 bd) whose
    value equals the stored rendered value, when FRED history is supplied
    ("fred-match"). Otherwise an old "(stale Nd)" header tag is inverted
    ("old-tag"), and otherwise the modal morning lag of
    `assumed_lag_bd` (2) is used ("assumed"). For DFF, which sits flat for
    weeks, a value match picks the newest equal day, so it can overstate
    freshness by about a day.
  - monthly series (CPI, UNRATE): the observation month is recovered by
    inverting the old "(stale Nd)" tag, which counted weekdays (no
    holidays) from the first of the observation month.
  - the same-day intraday snapshot did not exist and cannot be
    reconstructed; it is rendered as unavailable (the live degrade path).

`RerenderedInput.methods` records which method fixed each indicator so the
operator can see how much of a replay rests on assumptions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from src.data.macro import (
    _FRED_HOLIDAYS,
    _busdays_between,
    monthly_release_info,
)

_SECTION_START = "## Current Macro Indicators"
_SECTION_END = "\n\n## Yesterday's Macro State"
_HEADER_RE = re.compile(r"^### (?P<title>.+?)(?: \(stale (?P<stale>\d+)d\))?\s*$")
_MATCH_WINDOW_BD = 15

# Series fetched for --rerender-macro value matching.
DAILY_SERIES_IDS = ("VIXCLS", "DGS2", "DGS10", "DFF", "BAMLH0A0HYM2")

# header title prefix -> summary key
_TITLES = (
    ("VIX", "vix"),
    ("Treasury Yields", "treasury"),
    ("Fed Funds Rate", "fed_funds_rate"),
    ("Inflation", "inflation"),
    ("Unemployment", "unemployment"),
    ("HY Credit Spread", "credit_spread"),
)

# summary key -> [(line label, field, unit suffix to strip)]
_FIELDS = {
    "vix": [("Current", "current", ""), ("5-day Average", "mean_5d", ""),
            ("Trend", "trend", "")],
    "treasury": [("2-Year", "us2y", "%"), ("10-Year", "us10y", "%"),
                 ("2Y-10Y Spread", "spread_2_10", "%"), ("Inverted", "inverted", "")],
    "fed_funds_rate": [("Current", "current", "%"), ("30-day change", "change_30d", "")],
    "unemployment": [("Current", "current", "%"), ("Change 3m", "change_3m", "pp"),
                     ("Change 12m", "change_12m", "pp")],
    "credit_spread": [("Current", "current_bps", "bps"),
                      ("30-day change", "change_30d_bps", "bps")],
}

# daily key -> [(FRED series id, field, FRED value -> rendered value scale)]
_DAILY_LEGS = {
    "vix": [("VIXCLS", "current", 1.0)],
    "treasury": [("DGS2", "us2y", 1.0), ("DGS10", "us10y", 1.0)],
    "fed_funds_rate": [("DFF", "current", 1.0)],
    "credit_spread": [("BAMLH0A0HYM2", "current_bps", 100.0)],
}
_PRESENCE_FIELD = {"inflation": "headline_cpi_yoy", "unemployment": "current"}


@dataclass
class RerenderedInput:
    message: str
    run_date: date
    changed: bool
    macro_summary: dict = field(default_factory=dict)
    methods: dict[str, str] = field(default_factory=dict)
    note: str = ""


def _value(raw: str | None):
    """Rendered token → python value. 'None' → None, numbers stay strings
    (so the renderer prints them byte-identically) — use _num() to compare."""
    if raw is None:
        return None
    raw = raw.strip()
    if raw in ("None", "N/A", ""):
        return None
    return raw


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _parse_blocks(section: str) -> dict[str, tuple[int | None, list[str]]]:
    blocks: dict[str, tuple[int | None, list[str]]] = {}
    current: str | None = None
    for line in section.splitlines():
        m = _HEADER_RE.match(line)
        if m:
            current = None
            for prefix, key in _TITLES:
                if m.group("title").startswith(prefix):
                    current = key
                    stale = m.group("stale")
                    blocks[key] = (int(stale) if stale else None, [])
                    break
            continue
        if current and line.startswith("- "):
            blocks[current][1].append(line[2:])
    return blocks


def _parse_fields(key: str, lines: list[str]) -> dict:
    out: dict = {}
    if key == "inflation":
        for line in lines:
            m = re.match(r"(Headline|Core) CPI YoY: (\S+?)%? \(MoM: (\S+?)%?\)$", line)
            if m:
                prefix = "headline" if m.group(1) == "Headline" else "core"
                out[f"{prefix}_cpi_yoy"] = _value(m.group(2))
                out[f"{prefix}_cpi_mom"] = _value(m.group(3))
                continue
            m = re.match(r"PCE YoY: (\S+?)%?$", line)
            if m:
                out["pce_yoy"] = _value(m.group(1))
        return out
    for label, fld, unit in _FIELDS[key]:
        for line in lines:
            if line.startswith(f"{label}: "):
                raw = line[len(label) + 2:].strip()
                if unit and raw.endswith(unit):
                    raw = raw[: -len(unit)]
                out[fld] = _value(raw)
                break
    return out


def _bd_back(run_date: date, n: int, holidays=True) -> date:
    kw = {"holidays": _FRED_HOLIDAYS} if holidays else {}
    return pd.Timestamp(
        np.busday_offset(np.datetime64(run_date, "D"), -n, roll="forward", **kw)
    ).date()


def _match_as_of(hist: pd.Series | None, value: float, scale: float,
                 run_date: date) -> date | None:
    if hist is None or len(hist) == 0:
        return None
    s = hist.dropna()
    s = s[[d.date() < run_date for d in pd.DatetimeIndex(s.index)]]
    if s.empty:
        return None
    floor = _bd_back(run_date, _MATCH_WINDOW_BD)
    for idx in reversed(s.index):
        d = pd.Timestamp(idx).date()
        if d < floor:
            break
        if abs(float(s.loc[idx]) * scale - value) <= 0.005:
            return d
    return None


def _daily_meta(key: str, fields: dict, old_tag: int | None, run_date: date,
                history: dict, assumed_lag_bd: int) -> tuple[dict, str]:
    as_ofs: list[date] = []
    methods: list[str] = []
    missing_legs: list[str] = []
    for sid, fld, scale in _DAILY_LEGS[key]:
        v = _num(fields.get(fld))
        if v is None:
            missing_legs.append({"us2y": "2-Year", "us10y": "10-Year"}.get(fld, fld))
            continue
        d = _match_as_of(history.get(sid), v, scale, run_date)
        if d is not None:
            as_ofs.append(d)
            methods.append("fred-match")
        elif old_tag is not None:
            # old tag counted weekdays only, from the latest observation
            as_ofs.append(_bd_back(run_date, old_tag, holidays=False))
            methods.append("old-tag")
        else:
            as_ofs.append(_bd_back(run_date, assumed_lag_bd))
            methods.append("assumed")
    if not as_ofs:
        return {"as_of": None, "staleness_days": None, "cadence": "daily",
                "source": "fred"}, "missing"
    as_of = min(as_ofs)
    meta = {
        "as_of": as_of.isoformat(),
        "staleness_days": _busdays_between(as_of, run_date),
        "cadence": "daily",
        "source": "fred",
    }
    if missing_legs:
        meta["partial"] = True
        meta["missing_legs"] = missing_legs
    method = "assumed" if "assumed" in methods else (
        "old-tag" if "old-tag" in methods else "fred-match")
    return meta, method


def _monthly_obs(run_date: date, old_tag: int | None) -> pd.Timestamp:
    """Invert the old weekday-only '(stale Nd)' tag counted from the first
    of the observation month. No tag (<= 3) → the run month itself."""
    first = pd.Timestamp(run_date).replace(day=1)
    if old_tag is None:
        return first
    best, best_err = first, None
    for k in range(0, 8):
        m = first - pd.offsets.MonthBegin(k) if k else first
        err = abs(int(np.busday_count(m.date(), run_date)) - old_tag)
        if best_err is None or err < best_err:
            best, best_err = m, err
    return best


def rerender_macro_input(
    input_message: str,
    run_date: date,
    history: dict[str, pd.Series] | None = None,
    assumed_lag_bd: int = 2,
) -> RerenderedInput:
    """Rewrite the indicator section of one stored (pre-2026-12) macro input
    into the current format. Inputs already in the current format, or that
    do not have the expected structure, are returned unchanged."""
    from src.agents.macro_analyst import MacroAnalystAgent

    history = history or {}
    start = input_message.find(_SECTION_START)
    end = input_message.find(_SECTION_END)
    if start != 0 or end < 0:
        return RerenderedInput(input_message, run_date, False,
                               note="no indicator section found — unchanged")
    section = input_message[:end]
    if " bd old — " in section or "print — " in section or "Same-day market snapshot" in section:
        return RerenderedInput(input_message, run_date, False,
                               note="already in the current format — unchanged")
    blocks = _parse_blocks(section)
    summary: dict = {}
    methods: dict[str, str] = {}
    for key, (old_tag, lines) in blocks.items():
        fields = _parse_fields(key, lines)
        if key in _DAILY_LEGS:
            meta, method = _daily_meta(key, fields, old_tag, run_date,
                                       history, assumed_lag_bd)
        else:
            if fields.get(_PRESENCE_FIELD[key]) is None:
                meta, method = {"as_of": None, "staleness_days": None,
                                "cadence": "monthly", "source": "fred",
                                **monthly_release_info(None, run_date)}, "missing"
            else:
                obs = _monthly_obs(run_date, old_tag)
                meta = {
                    "as_of": obs.date().isoformat(),
                    "staleness_days": _busdays_between(obs.date(), run_date),
                    "cadence": "monthly",
                    "source": "fred",
                    **monthly_release_info(obs, run_date),
                }
                method = "old-tag" if old_tag is not None else "assumed"
        summary[key] = {**fields, **meta}
        methods[key] = method
    # The morning snapshot did not exist for these runs: render the live
    # "unavailable" degrade path rather than omitting the section.
    summary["intraday"] = None
    new_section = MacroAnalystAgent.render_indicator_section(summary)
    return RerenderedInput(
        message=new_section + input_message[end:],
        run_date=run_date,
        changed=True,
        macro_summary=summary,
        methods=methods,
    )
