import json
import logging
from pathlib import Path

from pydantic import ValidationError

from src.agents.base import BaseAgent, AgentResult
from src.data.macro import (
    DAILY_FRESH_MAX_BD,
    MONTHLY_KEYS,
    PRIMARY_KEYS,
    indicator_freshness,
)
from src.models import MacroAnalysis, MacroObservation

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent.parent.parent / "config" / "prompts" / "macro_analyst.md"

_MONTH_ABBR = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _month_label(obs_month: str | None) -> str | None:
    """'2026-11' → 'Nov 2026'. Anything unparseable → None."""
    if not isinstance(obs_month, str):
        return None
    try:
        year, month = obs_month.split("-")[:2]
        return f"{_MONTH_ABBR[int(month) - 1]} {int(year)}"
    except (ValueError, IndexError):
        return None


def freshness_label(key: str, d: dict | None) -> str:
    """Header suffix stating how current one indicator is — ALWAYS rendered.

    2026-12 audit: staleness used to be printed only when > 3 days, so the
    fresh daily series carried no freshness at all and the LLM called them
    "unreported" and refused every regime shift. Every indicator now says
    exactly what it is and whether it counts as fresh under the gates in
    `src.data.macro.indicator_freshness` (the prompt states the same rule).
    """
    status = indicator_freshness(key, d)
    if status == "missing":
        return " (no data — FRED fetch failed; treat as null)"
    d = d or {}
    cached = d.get("source") == "cache"
    cadence = d.get("cadence") or ("monthly" if key in MONTHLY_KEYS else "daily")
    if cadence == "monthly" and isinstance(d.get("release_current"), bool):
        month = _month_label(d.get("obs_month")) or f"as of {d.get('as_of') or 'n/a'}"
        if cached:
            return (f" ({month} print — STALE: cached last-good value, "
                    f"FRED fetch failed today)")
        if d["release_current"]:
            return f" ({month} print — current release, fresh)"
        return (f" ({month} print — STALE: next release overdue, "
                f"{d.get('release_age_bd')} bd since month end)")
    as_of = d.get("as_of") or "n/a"
    bd = d.get("staleness_days")
    if cached:
        return (f" (as of {as_of}, {bd} bd old — STALE: cached last-good value, "
                f"FRED fetch failed today)")
    if d.get("partial"):
        legs = ", ".join(d.get("missing_legs") or []) or "one leg"
        return (f" (as of {as_of}, {bd} bd old — STALE: {legs} missing, "
                f"curve unreadable)")
    tag = "fresh" if status == "fresh" else "STALE"
    return f" (as of {as_of}, {bd} bd old — {tag})"


def as_of_suffix(key: str, d: dict | None, value) -> str:
    """`freshness_label` for prompts that quote a single value: evening and
    the position reviewer. A value without date metadata (old frozen replay
    inputs) is called undated, not a failed fetch."""
    if value is not None and indicator_freshness(key, d) == "missing":
        return " (as-of date unknown)"
    return freshness_label(key, d)


def _intraday_line(label: str, q, unit: str) -> str:
    if not isinstance(q, dict) or q.get("last") is None:
        return f"- {label}: unavailable today — rely on the FRED close above"
    prior = q.get("prior_close")
    prior_txt = f"; prior session last {prior}{unit}" if prior is not None else ""
    when = q.get("as_of") or "time n/a"
    if q.get("is_today") is False:
        when += ", NOT today's session"
    return f"- {label}: {q['last']}{unit} (5-min bar {when}{prior_txt})"


def render_vix_lines(macro_summary: dict) -> str:
    """The dated FRED close plus, when fetched, the same-day ^VIX print.
    FRED lags a session, so an undated value reads as today's (2026-12-16:
    evening called VIX "rising on an up day" from the previous close)."""
    vix = macro_summary.get("vix") or {}
    current = vix.get("current")
    line = (f"- VIX: {'N/A' if current is None else current}"
            f"{as_of_suffix('vix', vix, current)} — FRED close, "
            f"trend up to that date: {vix.get('trend') or 'N/A'}")
    if "intraday" in macro_summary:
        snap = macro_summary["intraday"]
        line += "\n" + _intraday_line(
            "VIX last", snap.get("vix") if isinstance(snap, dict) else None, "")
    return line


class MacroAnalystAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "macro_analyst"

    @property
    def system_prompt(self) -> str:
        if PROMPT_PATH.exists():
            return PROMPT_PATH.read_text()
        return "You are a macro analyst. Respond with JSON."

    @classmethod
    def render_indicator_section(cls, macro_summary: dict) -> str:
        """The '## Current Macro Indicators' block (through the intraday
        snapshot). Factored out so scripts/replay_decision.py
        --rerender-macro can re-render stored historical inputs in the
        current format before replaying them."""
        vix = macro_summary.get("vix", {}) or {}
        treasury = macro_summary.get("treasury", {}) or {}
        fed = macro_summary.get("fed_funds_rate", {}) or {}
        infl = macro_summary.get("inflation", {}) or {}
        une = macro_summary.get("unemployment", {}) or {}
        hy = macro_summary.get("credit_spread", {}) or {}

        def _fresh(key: str) -> str:
            return freshness_label(key, macro_summary.get(key))

        intraday_section = ""
        if "intraday" in macro_summary:
            intraday_section = "\n\n" + cls._render_intraday(macro_summary.get("intraday"))

        pce_month = _month_label(infl.get("pce_obs_month"))
        pce_month = f" ({pce_month} print)" if pce_month else ""

        return f"""## Current Macro Indicators

### VIX (CBOE Volatility Index){_fresh('vix')}
- Current: {vix.get('current', 'N/A')}
- 5-day Average: {vix.get('mean_5d', 'N/A')}
- Trend: {vix.get('trend', 'N/A')}

### Treasury Yields{_fresh('treasury')}
- 2-Year: {treasury.get('us2y', 'N/A')}%
- 10-Year: {treasury.get('us10y', 'N/A')}%
- 2Y-10Y Spread: {treasury.get('spread_2_10', 'N/A')}%
- Inverted: {treasury.get('inverted', 'N/A')}

### Fed Funds Rate (DFF, daily){_fresh('fed_funds_rate')}
- Current: {fed.get('current', 'N/A')}%
- 30-day change: {fed.get('change_30d', 'N/A')}

### Inflation{_fresh('inflation')}
- Headline CPI YoY: {infl.get('headline_cpi_yoy', 'N/A')}% (MoM: {infl.get('headline_cpi_mom', 'N/A')}%)
- Core CPI YoY: {infl.get('core_cpi_yoy', 'N/A')}% (MoM: {infl.get('core_cpi_mom', 'N/A')}%)
- PCE YoY: {infl.get('pce_yoy', 'N/A')}%{pce_month}

### Unemployment (UNRATE){_fresh('unemployment')}
- Current: {une.get('current', 'N/A')}%
- Change 3m: {une.get('change_3m', 'N/A')}pp
- Change 12m: {une.get('change_12m', 'N/A')}pp

### HY Credit Spread (BAMLH0A0HYM2){_fresh('credit_spread')}
- Current: {hy.get('current_bps', 'N/A')}bps
- 30-day change: {hy.get('change_30d_bps', 'N/A')}bps{intraday_section}"""

    def build_user_message(self, **kwargs) -> str:
        macro_summary: dict = kwargs["macro_summary"]
        universe: list[str] = kwargs.get("universe", [])
        last_state: dict | None = kwargs.get("last_state")
        news_narrative: dict | None = kwargs.get("news_narrative")

        indicator_section = self.render_indicator_section(macro_summary)

        universe_text = ", ".join(universe) if universe else "N/A"

        prior_state_section = "## Yesterday's Macro State\nNo prior state on file (first run)."
        if last_state:
            prior_state_section = f"""## Yesterday's Macro State (for shift detection)
- Date: {last_state.get('date', 'N/A')}
- Regime: {last_state.get('regime', 'N/A')}
- Confidence: {last_state.get('confidence', 'N/A')}
- Equity outlook: {last_state.get('equity_outlook', 'N/A')}
- Prior summary: {last_state.get('summary', 'N/A')}"""

        news_section = "## Yesterday's News Narrative\nNot available."
        if news_narrative:
            tracker = news_narrative.get("key_state_tracker", {}) or {}
            tracker_text = "\n".join(f"  - {k}: {v}" for k, v in tracker.items()) or "  (empty)"
            news_section = f"""## Yesterday's News Narrative (cross-reference)
- Regime: {news_narrative.get('current_regime', 'N/A')}
- Era themes: {'; '.join(news_narrative.get('era_themes', []) or []) or 'N/A'}
- State tracker:
{tracker_text}"""

        return f"""{indicator_section}

{prior_state_section}

{news_section}

## Trading Universe
{universe_text}

Walk through the 6-step reasoning chain, then emit the full JSON schema (including reasoning_chain, regime_shift, triggers, alignment_with_news)."""

    @staticmethod
    def _render_intraday(snap: dict | None) -> str:
        header = ("### Same-day market snapshot — intraday (yfinance), NOT FRED "
                  "close; context only, not a primary indicator")
        snap = snap if isinstance(snap, dict) else {}

        return "\n".join([
            header,
            _intraday_line("VIX last", snap.get("vix"), ""),
            _intraday_line("10-Year yield last (^TNX)", snap.get("us10y"), "%"),
        ])

    def analyze(
        self,
        macro_summary: dict,
        universe: list[str] | None = None,
        last_state: dict | None = None,
        news_narrative: dict | None = None,
    ) -> tuple[MacroAnalysis | None, AgentResult]:
        """Run LLM, validate via Pydantic, return the typed object.

        Phase 4 #7: returns MacroAnalysis instead of dict. Consumers that
        need dict form (PM's rendering, macro_store serialization) call
        .model_dump() at their boundary.
        """
        result = self.run(
            macro_summary=macro_summary,
            universe=universe or [],
            last_state=last_state,
            news_narrative=news_narrative,
        )
        parsed = result.parse_json()
        if parsed is None:
            logger.error("Macro analyst returned non-JSON response")
            return None, result
        if not isinstance(parsed, dict):
            logger.error("Macro analyst expected object, got %s", type(parsed).__name__)
            return None, result
        # Per-entry isolation for key_observations: a single malformed
        # MacroObservation (e.g. missing `interpretation` field) must not
        # drop the whole MacroAnalysis. The core fields PM relies on
        # (regime / position_guidance / sector_guidance / equity_outlook)
        # are typically clean even when one observation row is mangled.
        # Mirrors EveningAnalyst._drop_invalid_missed_opportunities (PR #73)
        # and the news_analyst / position_reviewer / meta_reflector pattern
        # (PR #74). sector_guidance is already protected by the existing
        # _sanitize_sector_guidance @model_validator on MacroAnalysis.
        parsed = self._drop_invalid_key_observations(parsed)
        try:
            analysis = MacroAnalysis(**parsed)
        except ValidationError as e:
            logger.error("Macro analysis failed validation: %s", e)
            return None, result
        analysis = self._apply_sanity_checks(analysis, macro_summary)
        return analysis, result

    @staticmethod
    def _apply_sanity_checks(
        analysis: MacroAnalysis,
        macro_summary: dict,
    ) -> MacroAnalysis:
        """Code-side floor for the two `macro_analyst.md` freshness rules.

        Freshness is defined once, in `src.data.macro.indicator_freshness`
        (2026-12 audit — the old gates were unreachable):
          - daily series (VIX, yields, DFF, HY OAS): fresh iff the latest
            FRED print is <= DAILY_FRESH_MAX_BD (2) business days old. At the
            09:30 ET run FRED's newest close is normally T-1/T-2, so the
            previous <= 1 gate failed VIX/DGS10 on ~90% of mornings.
          - monthly series (CPI, UNRATE): fresh while the print is the
            current release (next release not yet overdue,
            MONTHLY_RELEASE_WINDOW_BD after the observation month). The old
            observation-month staleness read 23-73 bd every day, so the
            literal "ANY > 3 → low" rule pinned confidence at 'low' on
            93/93 runs.
          - cached last-good values and nulls are never fresh.

        1. Confidence: if ANY primary indicator is null or stale,
           `confidence` is forced to "low" (the prompt's rule, now
           enforceable because current monthly prints no longer count as
           stale).

        2. `regime_shift == True` requires >= 2 fresh primary indicators,
           at least one of them a daily market series — a flip cannot rest
           only on two monthly prints that may be weeks old. Below that,
           clear `regime_shift` and `shift_reason` (the enum itself is the
           LLM's call and is left alone).

        Logs a warning on each override.
        """
        freshness = {
            key: indicator_freshness(key, macro_summary.get(key))
            for key in PRIMARY_KEYS
        }
        not_fresh = [k for k, v in freshness.items() if v != "fresh"]

        # Rule 1: any null/stale primary indicator → confidence low.
        if not_fresh and analysis.confidence != "low":
            logger.warning(
                "Macro sanity-check: LLM emitted confidence=%r but "
                "indicator(s) %s are null or stale (daily > %d bd, monthly "
                "release overdue, or cached fallback) — downgrading to 'low' "
                "per macro_analyst.md Confidence Calibration rule.",
                analysis.confidence,
                ", ".join(f"{k}={freshness[k]}" for k in not_fresh),
                DAILY_FRESH_MAX_BD,
            )
            analysis.confidence = "low"

        # Rule 2: regime_shift requires >= 2 fresh indicators incl. 1 daily.
        if analysis.regime_shift:
            fresh = [k for k, v in freshness.items() if v == "fresh"]
            fresh_daily = [k for k in fresh if k not in MONTHLY_KEYS]
            if len(fresh) < 2 or not fresh_daily:
                logger.warning(
                    "Macro sanity-check: LLM set regime_shift=True but only "
                    "%d indicator(s) are fresh%s (%d daily) — clearing "
                    "regime_shift per macro_analyst.md Regime-Shift Detection "
                    "rule ('shift requires >= 2 fresh indicators, at least "
                    "one a daily market series').",
                    len(fresh),
                    f" ({', '.join(fresh)})" if fresh else "",
                    len(fresh_daily),
                )
                analysis.regime_shift = False
                analysis.shift_reason = ""

        return analysis

    @staticmethod
    def _drop_invalid_key_observations(parsed: dict) -> dict:
        """Pre-validate each MacroObservation; drop malformed entries with a
        warning naming the indicator (or list index when missing).

        Mutates parsed in place for `key_observations`. Non-list shapes
        normalize to []. The schema's required-field discipline stays —
        we just stop letting one bad row weaponize that strictness against
        the rest of the analysis.
        """
        raw = parsed.get("key_observations")
        if raw is None:
            return parsed
        if not isinstance(raw, list):
            logger.warning(
                "Macro analyst: key_observations is %s, not list — replacing with []",
                type(raw).__name__,
            )
            parsed["key_observations"] = []
            return parsed
        valid: list[dict] = []
        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                logger.warning(
                    "Macro analyst: dropping non-dict key_observations entry "
                    "at index %d: %r", i, item,
                )
                continue
            try:
                MacroObservation(**item)
            except ValidationError as e:
                indicator = item.get("indicator") or f"<idx {i}>"
                logger.warning(
                    "Macro analyst: dropping malformed key_observation %r: %s",
                    indicator, e,
                )
                continue
            valid.append(item)
        parsed["key_observations"] = valid
        return parsed
