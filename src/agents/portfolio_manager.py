import json
import logging
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from src.agents.base import BaseAgent
from src.models import (
    NewsIntelligenceReport, PortfolioDecision, Position, TargetPosition,
    TechAnalysisResult,
)
from src.risk.rules import _gross_multiplier
from src.trading_calendar import et_today
from src.util.entry_reasoning import exit_condition_line

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent.parent.parent / "config" / "prompts" / "portfolio_manager.md"


# ---------------------------------------------------------------------------
# Earnings section rendering (tiered)
# ---------------------------------------------------------------------------

_ACTIONABLE_TECH_RATINGS = frozenset({"buy", "strong_buy", "sell", "strong_sell"})
# A filing this many calendar days old (or newer) on a name that is not held
# and has no actionable Tech rating gets the "recent" tier: the condensed line
# plus its guidance. Full blocks are reserved for names the PM can act on
# today — in earnings season the recency arm alone used to put 44-66 full
# blocks (~200-275k chars) into the PM input.
EARNINGS_FULL_BLOCK_MAX_AGE_DAYS = 10
# Free-text paragraphs inside a full block (strategy_consistency,
# data_quality) were 1-3k chars each and mostly truncation caveats.
EARNINGS_FREE_TEXT_CAP = 300
EARNINGS_COMPACT_THESIS_CAP = 120
# Per-field caps inside a full block (real cache p90: guidance ~580,
# competitive ~480, initiative ~290, risk item ~340 chars) — trims tails only.
EARNINGS_FULL_GUIDANCE_CAP = 600
# Each filing metric (revenue, YoY, margins, EPS) leads with the headline
# figure, then a derivation paragraph; ~1k chars per block before this cap.
EARNINGS_FULL_METRIC_CAP = 160
EARNINGS_FULL_ITEM_CAP = 300
# Guidance line attached to a recent-tier condensed line.
EARNINGS_RECENT_GUIDANCE_CAP = 300


def _cap(text, n: int) -> str:
    text = "" if text is None else str(text).strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _is_sourced(value) -> bool:
    if value is None:
        return False
    v = str(value).strip()
    return bool(v) and v.upper() not in ("N/A", "NA", "NONE", "UNKNOWN") \
        and "UNSOURCED" not in v.upper()


def _earnings_read_state(analysis: dict) -> str:
    """How much of the filing the analyst could read: OK / PARTIAL / UNREAD.

    From the structured fields only. The free-text data_quality mentions
    truncation for every filing, because the extractor caps each section.
    """
    rev = analysis.get("revenue") or {}
    prof = analysis.get("profitability") or {}

    def _missing(value) -> bool:
        v = str(value or "").strip()
        return not v or v.upper().startswith("[UNSOURCED")

    no_rev, no_eps = _missing(rev.get("total")), _missing(prof.get("eps"))
    dq = str(analysis.get("data_quality") or "").lower()
    if (no_rev and no_eps) or "effectively unread" in dq:
        return "UNREAD"
    if no_rev or no_eps or (_missing(prof.get("gross_margin"))
                            and _missing(prof.get("operating_margin"))):
        return "PARTIAL"
    return "OK"


def _filing_age_days(filing_date, as_of: date) -> int | None:
    try:
        fd = date.fromisoformat(str(filing_date)[:10])
    except (TypeError, ValueError):
        return None
    return (as_of - fd).days


def _fmt_earnings_queued(ea: dict) -> str:
    # Verbatim: PM prompt Step 3's 5% hard cap keys off this exact tag.
    sym = ea.get("symbol", "?")
    return (
        f"### {sym} — {ea.get('form_type', '?')} ({ea.get('filing_date', '?')}) "
        f"[JUST FILED — analysis in progress, not yet ready for this run]\n"
        f"- Discount any prior-quarter cached data for {sym} accordingly. "
        f"New filing's numbers and guidance will be available next session."
    )


def _m(section: dict, key: str) -> str:
    return _cap(section.get(key, "N/A"), EARNINGS_FULL_METRIC_CAP)


def _fmt_earnings_full(ea: dict, analysis: dict) -> str:
    sym = ea.get("symbol", "?")
    impl = analysis.get("investment_implications", {}) or {}
    rev = analysis.get("revenue", {}) or {}
    prof = analysis.get("profitability", {}) or {}
    guidance = _cap(analysis.get("guidance", "N/A"), EARNINGS_FULL_GUIDANCE_CAP)
    filing_label = f"{ea.get('form_type', '?')} ({ea.get('filing_date', '?')})"
    source_note = " [from cache]" if not ea.get("is_new") else " [new filing]"

    strat = analysis.get("strategic_direction", {}) or {}
    initiatives = strat.get("key_initiatives", [])
    initiatives_text = (
        "; ".join(_cap(i, EARNINGS_FULL_ITEM_CAP) for i in initiatives[:3])
        if initiatives else "not disclosed"
    )
    competitive = _cap(strat.get("competitive_positioning", "not disclosed"),
                       EARNINGS_FULL_ITEM_CAP)

    # Risk flags (structured or legacy list)
    risks = analysis.get("risk_flags", {})
    if isinstance(risks, dict):
        strat_risks = risks.get("strategic_risks", [])
        ops_risks = risks.get("operational_risks", [])
        strat_risks_text = (
            "; ".join(_cap(r, EARNINGS_FULL_ITEM_CAP) for r in strat_risks[:2])
            if strat_risks else "none flagged"
        )
        ops_risks_text = (
            "; ".join(_cap(r, EARNINGS_FULL_ITEM_CAP) for r in ops_risks[:2])
            if ops_risks else "none flagged"
        )
        risk_line = f"- Strategic risks: {strat_risks_text}\n- Operational risks: {ops_risks_text}"
    else:
        legacy = (
            "; ".join(_cap(r, EARNINGS_FULL_ITEM_CAP) for r in risks[:3])
            if risks else "none flagged"
        )
        risk_line = f"- Risk flags: {legacy}"

    consistency = analysis.get("strategy_consistency", "")
    consistency_line = (
        f"\n- Strategy consistency: {_cap(consistency, EARNINGS_FREE_TEXT_CAP)}"
        if consistency else ""
    )
    data_quality = _cap(analysis.get("data_quality", "N/A"), EARNINGS_FREE_TEXT_CAP)

    return (
        f"### {sym} — {filing_label}{source_note}\n"
        f"- Filing metrics: Revenue {_m(rev, 'total')} (YoY: {_m(rev, 'yoy_growth')}), "
        f"Gross margin {_m(prof, 'gross_margin')}, Operating margin {_m(prof, 'operating_margin')}, "
        f"EPS {_m(prof, 'eps')}\n"
        f"- Filing guidance: {guidance}\n"
        f"- Strategy: {initiatives_text}\n"
        f"- Competitive positioning: {competitive}\n"
        f"{risk_line}{consistency_line}\n"
        f"- Analyst synthesis: {impl.get('sentiment', 'N/A')} ({impl.get('conviction', 'N/A')}) — {impl.get('key_thesis', 'N/A')}\n"
        f"- Data quality: {data_quality}"
    )


def _fmt_earnings_compact(ea: dict, analysis: dict) -> str:
    sym = ea.get("symbol", "?")
    impl = analysis.get("investment_implications", {}) or {}
    rev = analysis.get("revenue", {}) or {}
    parts = [
        f"- {sym} — {ea.get('form_type', '?')} ({ea.get('filing_date', '?')}): "
        f"{impl.get('sentiment', '?')} ({impl.get('conviction', '?')})"
    ]
    if _is_sourced(rev.get("total")):
        rev_txt = f"Rev {_cap(rev.get('total'), 40)}"
        if _is_sourced(rev.get("yoy_growth")):
            rev_txt += f" (YoY {_cap(rev.get('yoy_growth'), 30)})"
        parts.append(rev_txt)
    thesis = _cap(impl.get("key_thesis"), EARNINGS_COMPACT_THESIS_CAP)
    if thesis:
        parts.append(thesis)
    parts.append(f"data: {_earnings_read_state(analysis)}")
    return " | ".join(parts)


def _fmt_earnings_recent(ea: dict, analysis: dict) -> str:
    line = _fmt_earnings_compact(ea, analysis)
    guidance = analysis.get("guidance")
    if _is_sourced(guidance):
        line += f"\n  Guidance: {_cap(guidance, EARNINGS_RECENT_GUIDANCE_CAP)}"
    return line


def _render_earnings_section(
    earnings_analyses: list[dict] | None,
    *,
    full_symbols: set[str],
    as_of: date,
) -> str:
    """Tiered earnings render for the PM prompt.

    (a) queued / JUST FILED placeholders — verbatim, always.
    (b) full block — held symbols, symbols with an actionable Tech rating
        today, and newly analyzed filings; the free-text fields are capped.
    (c) recent — any other filing ≤ EARNINGS_FULL_BLOCK_MAX_AGE_DAYS old:
        the condensed line plus a capped guidance line.
    (d) one condensed line for everything else.
    """
    if not earnings_analyses:
        return "## Earnings Analysis\nNo recent earnings filings available."
    full_items: list[str] = []
    recent_items: list[str] = []
    compact_items: list[str] = []
    for ea in earnings_analyses:
        if not isinstance(ea, dict):
            continue
        if ea.get("queued") and not ea.get("analysis"):
            full_items.append(_fmt_earnings_queued(ea))
            continue
        analysis = ea.get("analysis")
        if not analysis:
            continue
        sym = ea.get("symbol", "?")
        age = _filing_age_days(ea.get("filing_date"), as_of)
        recent = age is not None and age <= EARNINGS_FULL_BLOCK_MAX_AGE_DAYS
        if sym in full_symbols or ea.get("is_new"):
            full_items.append(_fmt_earnings_full(ea, analysis))
        elif recent:
            recent_items.append(_fmt_earnings_recent(ea, analysis))
        else:
            compact_items.append(_fmt_earnings_compact(ea, analysis))
    if not full_items and not recent_items and not compact_items:
        return "## Earnings Analysis\nNo recent earnings filings available."
    out = "## Earnings Analysis (from SEC Filings)"
    if full_items:
        out += "\n\n" + "\n\n".join(full_items)
    if recent_items:
        out += (
            f"\n\n### Recent filings (condensed — not held, no actionable Tech "
            f"rating today, filed ≤ {EARNINGS_FULL_BLOCK_MAX_AGE_DAYS} days ago)\n"
            + "\n".join(recent_items)
        )
    if compact_items:
        out += (
            f"\n\n### Other cached filings (condensed — not held, no actionable "
            f"Tech rating today, filed > {EARNINGS_FULL_BLOCK_MAX_AGE_DAYS} days ago)\n"
            + "\n".join(compact_items)
        )
    return out


class PortfolioManagerAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "portfolio_manager"

    @property
    def system_prompt(self) -> str:
        if PROMPT_PATH.exists():
            return PROMPT_PATH.read_text()
        return "You are a portfolio manager. Respond with JSON."

    def build_user_message(self, **kwargs) -> str:
        analyses: list[TechAnalysisResult] = kwargs["analyses"]
        positions: list[Position] = kwargs["positions"]
        macro_analysis: dict | None = kwargs.get("macro_analysis")
        cash_balance: float = kwargs["cash_balance"]
        total_value: float = kwargs["total_value"]
        news_intel: NewsIntelligenceReport | None = kwargs.get("news_intel")
        earnings_analyses: list[dict] = kwargs.get("earnings_analyses", [])

        def _fmt_tech(a):
            rr = a.risk_reward
            rr_str = f"R/R {rr:.2f}:1" if rr is not None else "R/R n/a"
            invalid = a.thesis_invalid_if or "(not specified)"
            age = getattr(a, "signal_age_days", None)
            age_str = f", age {age}d" if age is not None and age > 0 else ""
            return (
                f"- {a.symbol}: {a.rating} ({a.conviction}{age_str}) | {rr_str} | "
                f"Entry: {a.entry_price} | Stop: {a.stop_loss} | Target: {a.reference_target}\n"
                f"  Invalid if: {invalid}\n"
                f"  Reasoning: {a.reasoning}"
            )
        analyses_text = "\n".join(_fmt_tech(a) for a in analyses)

        # L2 memory: each position line also gets entry context + Tech rating trajectory
        # so PM can anchor "when bought / for what reason / how signal has evolved".
        position_history: dict = kwargs.get("position_history") or {}

        def _fmt_position(p: Position) -> str:
            # audit round 2 #22: show the GROSS weight — the same basis
            # PortfolioConstructor uses when comparing target_weight_pct to
            # current weights (leveraged/inverse ETF market value × |mult|).
            # Rendering the raw weight made PM restate e.g. a 3x SQQQ's 6%
            # as its target, which the constructor read as "cut from 18% to
            # 6%" and emitted a 67% SELL the PM never intended.
            gross_mul = _gross_multiplier(p.symbol)
            weight_pct = (
                (p.market_value * gross_mul / total_value * 100)
                if total_value > 0 else 0.0
            )
            lev_note = f" (gross, {gross_mul:g}x leveraged)" if gross_mul != 1.0 else ""
            # Flag drift candidates directly in the line so PM can't miss them.
            # P&L% tells PM whether the weight came from price appreciation (drift)
            # or a large entry.
            cost_basis = p.avg_entry * p.qty if p.avg_entry and p.qty else 0
            pnl_pct = (p.unrealized_pnl / cost_basis * 100) if cost_basis > 0 else 0.0
            drift_flag = " ⚠️DRIFT" if weight_pct > 12 and pnl_pct > 10 else ""
            core = (
                f"- {p.symbol}: {p.qty} shares @ ${p.avg_entry:.2f} | "
                f"Current: ${p.current_price:.2f} | P&L: ${p.unrealized_pnl:.2f} ({pnl_pct:+.1f}%) | "
                f"Weight: {weight_pct:.1f}%{lev_note} | Sector: {p.sector}{drift_flag}"
            )
            hist = position_history.get(p.symbol) or {}
            lines = [core]
            entry_date = hist.get("entry_date")
            days_held = hist.get("days_held")
            if entry_date or days_held is not None:
                label = f"entry {entry_date or 'unknown'}"
                if days_held is not None:
                    label += f", held {days_held}d"
                reasoning = (hist.get("entry_reasoning") or "").strip()
                if reasoning:
                    label += f' — "{reasoning}"'
                lines.append(f"  Bought: {label}")
                if reasoning and "entry_invalid_if" in hist:
                    lines.append("  " + exit_condition_line(
                        hist["entry_invalid_if"], entry_date))
            tech_hist = hist.get("tech_history") or []
            if tech_hist:
                trail = " → ".join(
                    f"{h.get('rating', '?')}({h.get('conviction', '?')[0]})"
                    for h in tech_hist
                )
                lines.append(f"  Tech history (last {len(tech_hist)}d): {trail}")
            return "\n".join(lines)

        positions_text = "\n".join(_fmt_position(p) for p in positions) if positions else "No current positions."

        # Format macro analysis section
        if macro_analysis:
            observations_text = "\n".join(
                f"- {o['indicator']}: {o['reading']} — {o['interpretation']}"
                for o in macro_analysis.get("key_observations", [])
            ) if macro_analysis.get("key_observations") else "No observations."

            sector_guidance_text = "\n".join(
                f"- {s['sector']}: {s['stance']} — {s['reason']}"
                for s in macro_analysis.get("sector_guidance", [])
            ) if macro_analysis.get("sector_guidance") else "No sector guidance."

            risk_factors_text = "\n".join(
                f"- {r}" for r in macro_analysis.get("risk_factors", [])
            ) if macro_analysis.get("risk_factors") else "None identified."

            pos_guidance = macro_analysis.get("position_guidance", {}) or {}
            rc = macro_analysis.get("reasoning_chain", {}) or {}

            shift_line = ""
            if macro_analysis.get("regime_shift"):
                shift_line = f"\n- **REGIME SHIFT TODAY**: {macro_analysis.get('shift_reason', 'reason unspecified')}"

            alignment = macro_analysis.get("alignment_with_news", "")
            alignment_line = f"\n- News alignment: {alignment}" if alignment else ""

            reasoning_section = ""
            if rc:
                reasoning_section = f"""

### Macro Reasoning Chain (audit these for logic errors)
- Volatility: {rc.get('volatility_analysis', 'N/A')}
- Yield curve: {rc.get('yield_curve_analysis', 'N/A')}
- Monetary policy: {rc.get('monetary_policy_analysis', 'N/A')}
- Inflation/labor/credit: {rc.get('inflation_labor_credit', 'N/A')}
- Cross-signal synthesis: {rc.get('cross_signal_synthesis', 'N/A')}
- Sector implications: {rc.get('sector_implications', 'N/A')}"""

            bull_triggers = macro_analysis.get("bull_triggers", []) or []
            bear_triggers = macro_analysis.get("bear_triggers", []) or []
            triggers_section = ""
            if bull_triggers or bear_triggers:
                bull_text = "\n".join(f"  + {t}" for t in bull_triggers) or "  (none)"
                bear_text = "\n".join(f"  - {t}" for t in bear_triggers) or "  (none)"
                triggers_section = f"""

### View-Change Triggers
Bull triggers (would turn more constructive):
{bull_text}
Bear triggers (would turn defensive):
{bear_text}"""

            target_inv = pos_guidance.get('target_invested_pct', 'N/A')
            cash_rec = pos_guidance.get('cash_recommendation_pct', 'N/A')

            macro_section = f"""## Macro Analysis
- Regime: {macro_analysis.get('regime', 'N/A')} | Outlook: {macro_analysis.get('equity_outlook', 'N/A')} | Confidence: {macro_analysis.get('confidence', 'N/A')}{shift_line}{alignment_line}
- Summary: {macro_analysis.get('summary', 'N/A')}{reasoning_section}

### Key Observations
{observations_text}

### Sector Guidance
{sector_guidance_text}

### Risk Factors
{risk_factors_text}{triggers_section}

### Position Guidance
- Target invested: {target_inv}%
- Cash recommendation: {cash_rec}%
- Reasoning: {pos_guidance.get('reasoning', 'N/A')}"""
        else:
            macro_section = "## Macro Analysis\nNo macro data available."

        # Format news intelligence section (3-layer)
        if news_intel:
            # Layer 1: Macro narrative
            mn = news_intel.macro_narrative
            era_text = "; ".join(mn.era_themes) if mn.era_themes else "N/A"
            state_items = "\n".join(f"  - {k}: {v}" for k, v in mn.key_state_tracker.items()) if mn.key_state_tracker else "  No tracked states."

            # Layer 2: State changes
            if news_intel.state_changes:
                changes_text = "\n".join(
                    f"- [{c.conviction.upper()}] {c.event}\n  Was: {c.previous_state} → Now: {c.new_state}\n  Impact: {c.market_impact}"
                    for c in news_intel.state_changes
                )
            else:
                changes_text = "No significant state changes today."

            # Layer 3: Stock-specific (sorted by conviction, top 3 per symbol)
            _conv_order = {"high": 0, "medium": 1, "low": 2}
            stock_items = []
            for sym, alerts in news_intel.stock_news.items():
                sorted_alerts = sorted(alerts, key=lambda a: _conv_order.get(a.conviction, 9))
                for a in sorted_alerts[:3]:
                    stock_items.append(f"- {sym}: [{a.conviction.upper()}] {a.sentiment} — {a.impact_summary}")
            stock_text = "\n".join(stock_items) if stock_items else "No stock-specific news."

            news_section = f"""## News Intelligence
### PM Briefing
{news_intel.pm_briefing}

### Macro Narrative (Grand Backdrop)
- Regime: {mn.current_regime}
- Era themes: {era_text}
- State tracker:
{state_items}

### State Changes (What Changed Today)
{changes_text}

### Stock-Specific News
{stock_text}

Overall sentiment: {news_intel.market_sentiment} (confidence: {news_intel.confidence})"""
        else:
            news_section = "## News Intelligence\nNo news data available."

        # Format earnings analysis section — tiered (audit 2026-12 #8). The
        # verbatim dump of every cached filing was 87% of the PM input
        # (615k of 706k chars, ~$1/call). Full blocks are kept only for
        # names the PM can act on today: held positions, actionable Tech
        # ratings, and filings ≤ 10 days old. Everything else is one line.
        full_symbols = {p.symbol for p in positions} | {
            a.symbol for a in analyses if a.rating in _ACTIONABLE_TECH_RATINGS
        }
        as_of = kwargs.get("as_of_date") or et_today()
        earnings_section = _render_earnings_section(
            earnings_analyses, full_symbols=full_symbols, as_of=as_of,
        )

        invested = total_value - cash_balance
        invested_pct = (invested / total_value * 100) if total_value else 0

        # Margin policy — when allow_margin is False and cash is already
        # negative, de-lever SELLs are mandatory this session. The risk
        # engine will hard-block any new BUY that doesn't fit in cash, so
        # surfacing the mandate here gives the LLM the chance to pick
        # which positions to trim rather than having every BUY rejected
        # without context.
        allow_margin: bool = bool(kwargs.get("allow_margin", True))
        from src.risk.constants import MARGIN_DEFICIT_FLOOR_USD
        if not allow_margin and cash_balance < -MARGIN_DEFICIT_FLOOR_USD:
            deficit = -cash_balance
            margin_section = (
                "## ⚠️ DE-LEVER MANDATE (margin disabled, cash is negative)\n"
                f"- Current cash: ${cash_balance:,.2f} (deficit ${deficit:,.2f})\n"
                f"- Policy: this account runs cash-only — new BUYs cannot draw margin.\n"
                f"- **You MUST emit SELL targets summing to at least ${deficit:,.2f} of "
                f"market value this session.** Pick the weakest-conviction / most-extended "
                f"positions per your usual rules.\n"
                "- Any BUY you propose will be hard-blocked until cash is ≥ 0 after the "
                "session's SELLs clear."
            )
        elif not allow_margin:
            margin_section = (
                "## Margin Policy\n"
                "- Cash-only account: BUYs are capped at available cash after prior "
                "BUYs this session. Margin is disabled."
            )
        else:
            margin_section = ""

        # Recent system performance (drawdown awareness).
        recent_perf = kwargs.get("recent_performance") or {}
        if recent_perf:
            r5 = recent_perf.get("rolling_5d_pct")
            r20 = recent_perf.get("rolling_20d_pct")
            dd = recent_perf.get("in_drawdown")
            trailing = recent_perf.get("trailing_days") or 0
            dd_marker = " ⚠️ SYSTEM IN DRAWDOWN" if dd else ""
            perf_section = (
                f"## Recent System Performance (drawdown check){dd_marker}\n"
                f"- Trailing 5-day return: {r5}%\n"
                f"- Trailing 20-day return: {r20}%\n"
                f"- Drawdown threshold: 5d < −3% OR 20d < −8% flags in_drawdown\n"
                f"- History length: {trailing} days recorded\n"
            )
        else:
            perf_section = "## Recent System Performance\nNo history yet."

        # Yesterday's insights section
        yesterday_insights: dict | None = kwargs.get("yesterday_insights")
        if yesterday_insights and yesterday_insights.get("tomorrow_outlook"):
            import json
            actions = yesterday_insights.get("suggested_actions", "")
            if isinstance(actions, str):
                try:
                    actions = json.loads(actions)
                except (json.JSONDecodeError, TypeError):
                    pass
            actions_text = "\n".join(f"  - {a}" for a in actions) if isinstance(actions, list) else f"  - {actions}"
            key_risks = yesterday_insights.get("tomorrow_key_risks", "[]")
            if isinstance(key_risks, str):
                try:
                    key_risks = json.loads(key_risks)
                except (json.JSONDecodeError, TypeError):
                    key_risks = []
            risks_text = (
                "\n".join(f"  - {r}" for r in key_risks)
                if isinstance(key_risks, list) and key_risks
                else "  (none named)"
            )
            insights_date = yesterday_insights.get("date", "unknown")
            insights_ts = yesterday_insights.get("timestamp", "")
            freshness = f" (from {insights_date}"
            if insights_ts:
                freshness += f", written {insights_ts}"
            freshness += ")"
            bias = yesterday_insights.get("tomorrow_bias") or "neutral"
            conviction = yesterday_insights.get("tomorrow_conviction") or "medium"
            sell_grade = (yesterday_insights.get("sell_decisions_assessment") or "").strip()
            sell_line = (
                f"- **SELL discipline grade** (previous run): {sell_grade[:400]}"
                if sell_grade else ""
            )
            insights_section = f"""## Prior Evening Insights{freshness}
- **Tilt for today**: bias={bias}, conviction={conviction}
- Outlook (prose): {yesterday_insights.get('tomorrow_outlook', 'N/A')}
- Key risks to watch today:
{risks_text}
- Lessons: {yesterday_insights.get('lessons', 'N/A')}
- Risk Rating: {yesterday_insights.get('risk_rating', 'N/A')}
- Suggested Actions:
{actions_text}
{sell_line}"""
        else:
            insights_section = "## Yesterday's Evening Insights\nNo prior session insights available."

        # L3 memory layers — past environment trajectory
        weekly_narrative: str = kwargs.get("weekly_narrative") or ""
        macro_trajectory: str = kwargs.get("macro_trajectory") or ""
        active_state_changes: str = kwargs.get("active_state_changes") or ""
        # Phase-1 evening-upgrade feedback:
        # L3d — themes evening flagged as missed ≥ 2 times in last 14 days.
        # L3f — loss root-causes evening classified on wrong BUYs repeatedly.
        # Both empty strings when no recurring pattern; section shows defaults.
        recent_missed_lessons: str = kwargs.get("recent_missed_lessons") or ""
        recent_loss_pits: str = kwargs.get("recent_loss_pits") or ""

        narrative_section = (
            f"## Portfolio Narrative (last 7 trading days)\n{weekly_narrative}"
            if weekly_narrative else
            "## Portfolio Narrative\nNo prior narrative yet (fresh table)."
        )
        trajectory_section = (
            f"## Macro Regime Trajectory (last 7 days)\n{macro_trajectory}"
            if macro_trajectory else
            "## Macro Regime Trajectory\nNo prior snapshots yet."
        )
        active_changes_section = (
            f"## Active News State Changes (HIGH conviction, last 14d)\n{active_state_changes}"
            if active_state_changes else
            "## Active News State Changes\n(none surfaced in the rolling 14-day window)"
        )
        missed_lessons_section = (
            f"## Recurring Missed Themes (last 14d — themes evening repeatedly "
            f"flagged as misses)\n{recent_missed_lessons}\n\n"
            "Verify each name against today's Tech/News. Recurrence alone is "
            "not a buy signal — measured forward, flagged names showed no "
            "edge over SPY and often mean-reverted after the flag. Check the "
            "realized move since the first flag (shown per name) before "
            "acting on any of them."
            if recent_missed_lessons else
            "## Recurring Missed Themes\n(no recurring missed themes in the "
            "last 14 days)"
        )
        loss_pits_section = (
            f"## Recent Loss Pits (last 14d — repeat failure modes on losing "
            f"BUYs)\n{recent_loss_pits}\n\n"
            "If a root-cause has 2+ occurrences, it's a discipline gap, not "
            "bad luck. Lean against it today — tighten entries / respect "
            "warnings / cut concentration before you do the same thing again."
            if recent_loss_pits else
            "## Recent Loss Pits\n(no repeat failure modes in the last 14 days)"
        )

        # Self-calibration layers: PM reads RM's recent verdicts on it + its own
        # recent decisions, to avoid oversizing repeatedly and to spot flip-flops.
        rm_recent_verdicts: str = kwargs.get("rm_recent_verdicts") or ""
        pm_recent_decisions: str = kwargs.get("pm_recent_decisions") or ""
        projected_portfolio: str = kwargs.get("projected_portfolio") or ""
        calibration_note: str = kwargs.get("calibration_note") or ""
        macro_tech_alignment: str = kwargs.get("macro_tech_alignment") or ""
        facts = kwargs.get("facts")  # PMFacts | None

        rm_verdicts_section = (
            f"## Risk Manager Verdicts (last 5 sessions — self-calibrate)\n{rm_recent_verdicts}"
            if rm_recent_verdicts else
            "## Risk Manager Verdicts\n(no prior RM verdicts on record)"
        )
        pm_decisions_section = (
            f"## Your Recent Decisions (last 3 sessions — avoid flip-flops)\n{pm_recent_decisions}"
            if pm_recent_decisions else
            "## Your Recent Decisions\n(no prior PM decisions on record)"
        )
        projected_section = (
            f"## Projected Book Preview (if you rubber-stamp TA's BUYs at 5% each)\n{projected_portfolio}"
            if projected_portfolio else
            "## Projected Book Preview\n(no projection available — empty book or no BUY candidates)"
        )
        calibration_section = (
            f"## Trade Calibration (your actual realized outcomes)\n{calibration_note}"
            if calibration_note else
            "## Trade Calibration\n(not enough closed trades yet for calibration — <3 in window)"
        )
        alignment_section = (
            f"## Macro-Tech Alignment Advisory\n{macro_tech_alignment}"
            if macro_tech_alignment else ""
        )
        # Phase 4 #4: structured facts block — numbers, not prose. PM should
        # prefer these over the derived narrative sections below for quantitative
        # questions (win rate, sector weight, age distribution).
        facts_section = (
            f"## Quantitative Facts (read these first for numbers)\n{facts.render()}"
            if facts is not None else ""
        )

        core_beta_note = (kwargs.get("core_beta_note") or "").strip()
        core_beta_line = f"\n- {core_beta_note}" if core_beta_note else ""
        return f"""## Account Status
- Total Value: ${total_value:,.2f}
- Cash Balance: ${cash_balance:,.2f} (includes fundable rule-managed vehicles)
- Invested (single names): ${invested:,.2f} ({invested_pct:.1f}%){core_beta_line}

## Current Positions (with entry context + signal trajectory)
{positions_text}

{margin_section}

{facts_section}

{projected_section}

{perf_section}

{calibration_section}

{alignment_section}

{pm_decisions_section}

{rm_verdicts_section}

{narrative_section}

{trajectory_section}

{active_changes_section}

{missed_lessons_section}

{loss_pits_section}

{insights_section}

{macro_section}

{news_section}

{earnings_section}

## Technical Analysis Reports
{analyses_text}

Based on all the above (memory of past decisions + environment trajectory + today's signals), what trades should we execute? Respond as JSON."""

    def decide(self, analyses: list[TechAnalysisResult], positions: list[Position],
               macro_analysis: dict | None = None, cash_balance: float = 0,
               total_value: float = 0,
               news_intel: NewsIntelligenceReport | None = None,
               earnings_analyses: list[dict] | None = None,
               yesterday_insights: dict | None = None,
               recent_performance: dict | None = None,
               position_history: dict | None = None,
               weekly_narrative: str = "",
               macro_trajectory: str = "",
               active_state_changes: str = "",
               rm_recent_verdicts: str = "",
               pm_recent_decisions: str = "",
               projected_portfolio: str = "",
               calibration_note: str = "",
               macro_tech_alignment: str = "",
               recent_missed_lessons: str = "",
               recent_loss_pits: str = "",
               facts=None,
               allow_margin: bool = True,
               core_beta_note: str = "") -> tuple[PortfolioDecision | None, "AgentResult"]:
        result = self.run(
            analyses=analyses,
            positions=positions,
            core_beta_note=core_beta_note,
            macro_analysis=macro_analysis,
            cash_balance=cash_balance,
            total_value=total_value,
            news_intel=news_intel,
            earnings_analyses=earnings_analyses or [],
            yesterday_insights=yesterday_insights,
            recent_performance=recent_performance or {},
            position_history=position_history or {},
            weekly_narrative=weekly_narrative,
            macro_trajectory=macro_trajectory,
            active_state_changes=active_state_changes,
            rm_recent_verdicts=rm_recent_verdicts,
            pm_recent_decisions=pm_recent_decisions,
            projected_portfolio=projected_portfolio,
            calibration_note=calibration_note,
            macro_tech_alignment=macro_tech_alignment,
            recent_missed_lessons=recent_missed_lessons,
            recent_loss_pits=recent_loss_pits,
            facts=facts,
            allow_margin=allow_margin,
        )
        parsed = result.parse_json()
        if parsed is None:
            logger.error("Portfolio manager returned non-JSON response")
            return None, result
        # Per-entry isolation for targets: a single malformed TargetPosition
        # (e.g. target_weight_pct=30 violating the 0-25 range, or empty
        # thesis on a Field with no min_length but PortfolioConstructor's
        # contract assumes non-empty) must not drop the WHOLE PortfolioDecision.
        # Highest blast radius of any per-entry isolation gap: losing the
        # decision means losing reasoning_chain + portfolio_view + every
        # OTHER target → entire morning session is silenced. The
        # PortfolioConstructor downstream still has remaining valid targets
        # to translate into orders; better to fire 4 of 5 trades than 0 of 5.
        # Mirrors PR #73/#74 pattern.
        if isinstance(parsed, dict):
            parsed = self._drop_invalid_targets(parsed)
        try:
            return PortfolioDecision(**parsed), result
        except Exception as e:
            logger.error("Failed to parse portfolio decision: %s", e)
            return None, result

    @staticmethod
    def _drop_invalid_targets(parsed: dict) -> dict:
        """Pre-validate each TargetPosition; drop malformed entries with a
        warning naming the symbol (or list index when missing).

        Mutates parsed in place for `targets`. Non-list shapes normalize to
        []. The TargetPosition validators stay strict (target_weight_pct
        must be in [0, 25], symbol normalised) — we just stop letting one
        bad row weaponize that strictness against the rest of the book.
        """
        raw = parsed.get("targets")
        if raw is None:
            return parsed
        if not isinstance(raw, list):
            logger.warning(
                "Portfolio manager: targets is %s, not list — replacing with []",
                type(raw).__name__,
            )
            parsed["targets"] = []
            return parsed
        valid: list[dict] = []
        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                logger.warning(
                    "Portfolio manager: dropping non-dict targets entry "
                    "at index %d: %r", i, item,
                )
                continue
            try:
                TargetPosition(**item)
            except ValidationError as e:
                sym = item.get("symbol") or f"<idx {i}>"
                logger.warning(
                    "Portfolio manager: dropping malformed target for %s: %s",
                    sym, e,
                )
                continue
            valid.append(item)
        parsed["targets"] = valid
        return parsed
