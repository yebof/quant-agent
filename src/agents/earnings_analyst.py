"""Earnings Analyst Agent — reads SEC filings and writes structured analyses.

For new filings: reads raw text, produces analysis, saves to markdown file.
For existing filings: returns previously saved analysis.
"""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
from pathlib import Path

from pydantic import ValidationError

from src.agents.base import BaseAgent, AgentResult
from src.data.earnings import EarningsReport
from src.models import EarningsAnalysis
from src.trading_calendar import et_today

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent.parent.parent / "config" / "prompts" / "earnings_analyst.md"

_JSON_BLOCK_RE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)

# Prior-analysis context budget (2026-12 audit #9). The old raw 5000-char
# slice of the saved markdown cut off strategic_direction / risk_flags /
# strategy_consistency in ~80% of Opus-era priors (files grew to ~15KB),
# i.e. exactly what step 9 (Strategy Consistency) compares against.
_PRIOR_MAX_CHARS = 8000
_PRIOR_RAW_FALLBACK_CHARS = 5000
# Per-string clip levels tried in order until the JSON fits the budget.
_PRIOR_STRING_CLIPS = (1500, 1000, 700, 500, 350, 250, 150)


def _clip_strings(obj, limit: int):
    """Clip every string value longer than `limit`; keys/structure untouched."""
    if isinstance(obj, str):
        return obj if len(obj) <= limit else obj[: limit - 1].rstrip() + "…"
    if isinstance(obj, list):
        return [_clip_strings(v, limit) for v in obj]
    if isinstance(obj, dict):
        return {k: _clip_strings(v, limit) for k, v in obj.items()}
    return obj


def _structured_prior(text: str, max_chars: int = _PRIOR_MAX_CHARS) -> str | None:
    """Compact JSON of the fields a strategy-consistency comparison needs,
    parsed from a saved analysis_*.md. None when the file has no parseable
    JSON block (caller falls back to the raw slice).

    Kept: form_type, filing_date, revenue + profitability headlines,
    guidance, strategic_direction (full; clipped only as a last resort
    after every other field), risk_flags, the prior's own
    strategy_consistency, investment_implications minus reasoning_chain.
    Dropped: segments, cash_flow, balance_sheet, management_highlights,
    reasoning_chain, data_quality (the bulky / per-quarter-only parts).
    """
    match = _JSON_BLOCK_RE.search(text or "")
    if match is None:
        return None
    try:
        full = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(full, dict):
        return None
    revenue = full.get("revenue") if isinstance(full.get("revenue"), dict) else {}
    impl = full.get("investment_implications")
    impl = ({k: v for k, v in impl.items() if k != "reasoning_chain"}
            if isinstance(impl, dict) else impl)
    prior = {
        "form_type": full.get("form_type"),
        "filing_date": full.get("filing_date"),
        "revenue": {k: revenue.get(k) for k in ("total", "yoy_growth") if k in revenue},
        "profitability": full.get("profitability"),
        "guidance": full.get("guidance"),
        "strategic_direction": full.get("strategic_direction"),
        "risk_flags": full.get("risk_flags"),
        "strategy_consistency": full.get("strategy_consistency"),
        "investment_implications": impl,
    }
    prior = {k: v for k, v in prior.items() if v not in (None, {}, [])}
    rendered = json.dumps(prior, indent=1, ensure_ascii=False)
    # strategic_direction is what step 9 compares against: clip every OTHER
    # field first, and touch it only if the JSON is still over budget.
    others = {k: v for k, v in prior.items() if k != "strategic_direction"}
    clipped_others = others
    for limit in _PRIOR_STRING_CLIPS:
        if len(rendered) <= max_chars:
            return rendered
        clipped_others = _clip_strings(others, limit)
        rendered = json.dumps(_with_key(prior, clipped_others), indent=1,
                              ensure_ascii=False)
    for limit in _PRIOR_STRING_CLIPS:
        if len(rendered) <= max_chars:
            break
        rendered = json.dumps(
            _with_key(prior, clipped_others,
                      _clip_strings(prior.get("strategic_direction"), limit)),
            indent=1, ensure_ascii=False)
    return rendered


_MISSING = object()


def _with_key(prior: dict, others: dict, direction=_MISSING) -> dict:
    """Rebuild `prior` in its original key order from the clipped `others`
    plus strategic_direction (unclipped unless `direction` is given)."""
    out = {}
    for k, v in prior.items():
        if k == "strategic_direction":
            out[k] = v if direction is _MISSING else direction
        else:
            out[k] = others[k]
    return out


class EarningsAnalystAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "earnings_analyst"

    @property
    def system_prompt(self) -> str:
        if PROMPT_PATH.exists():
            return PROMPT_PATH.read_text()
        return "You are an earnings analyst. Respond with JSON."

    def build_user_message(self, **kwargs) -> str:
        symbol: str = kwargs["symbol"]
        form_type: str = kwargs["form_type"]
        filing_date: str = kwargs["filing_date"]
        filing_text: str = kwargs["filing_text"]
        prior_analysis: str = kwargs.get("prior_analysis", "")

        prior_section = ""
        if prior_analysis:
            prior_section = f"""## Prior Analysis (for context)
{prior_analysis}

---

"""

        # Today's ET date: the prompt's filing-freshness rule (90d / 180d vs
        # today) needs it — without it Opus caveated "current date not
        # supplied" in 109/111 analyses.
        return f"""## Today (ET): {et_today()}

{prior_section}## Filing: {symbol} {form_type} (filed {filing_date})

{filing_text}

Analyze this filing and respond with JSON. Cite specific numbers from the text above."""

    def analyze_reports(
        self,
        reports: list[EarningsReport],
        *,
        on_result=None,
        on_failure=None,
        deadline: float | None = None,
        max_workers: int = 1,
        outcome: dict | None = None,
    ) -> list[dict]:
        """Analyze all reports. Only schema-validated analyses are returned.

        Returns list of {symbol, analysis_dict, agent_result_or_none, is_new,
        form_type, filing_date} — same shape as before.

        2026-09-24 (earnings throughput):
        - `on_result(res, report)` is invoked on the CALLER's thread as each
          NEW analysis completes, so the pipeline can commit (agent_log +
          confirm_filing) per filing instead of only after the whole batch.
          A wrapper kill mid-batch then loses at most the in-flight calls.
        - `deadline` is a time.monotonic() instant: a filing whose analysis
          has not STARTED by then is SKIPPED (listed in outcome["skipped"]),
          not failed — it stays `is_new` for the next tick and does not tick
          the 3-strike counter.
        - `max_workers` > 1 runs analyses concurrently (bounded further by
          the per-provider LLM semaphore in base.py). Submission order is
          preserved, so the caller's priority order is honoured.
        `outcome` (optional dict) receives {"skipped": [...], "failed": [...]}.
        """
        results: list[dict] = []
        # When the caller passes `outcome` it owns failure accounting (the
        # pipeline ticks record_failure exactly once per failed filing);
        # only the legacy call shape ticks the seam from in here.
        caller_owns_failures = outcome is not None
        if outcome is None:
            outcome = {}
        outcome.setdefault("skipped", [])
        outcome.setdefault("failed", [])
        if not reports:
            return results

        def _task(report):
            if deadline is not None and time.monotonic() >= deadline:
                return "skipped", report, []
            try:
                return "ok", report, self._analyze_one(report)
            except Exception as e:  # noqa: BLE001 — audit round 2: one bad
                # filing (corrupt text, LLM error escaping _analyze_new, disk
                # failure in _save_analysis) must not abort the WHOLE batch —
                # the remaining symbols' filings would silently go unanalyzed
                # while record_failure never ticked for them.
                logger.error("earnings: analysis failed for %s %s — isolating: %s",
                             report.symbol, report.form_type, e)
                return "failed", report, []

        def _consume(status, report, res_list):
            if status == "skipped":
                outcome["skipped"].append(report)
                return
            if status == "failed":
                outcome["failed"].append(report)
                if on_failure is not None:
                    try:
                        on_failure(report)          # caller-thread 3-strike tick
                    except Exception as e:  # noqa: BLE001
                        logger.error("earnings: on_failure hook failed for %s: %s", report.symbol, e)
                elif not caller_owns_failures:
                    try:
                        self.earnings_provider_record_failure(report)
                    except Exception:  # noqa: BLE001
                        pass
                return
            results.extend(res_list)
            if on_result is not None:
                for res in res_list:
                    if not res.get("is_new"):
                        continue
                    try:
                        on_result(res, report)
                    except Exception as e:  # noqa: BLE001 — a commit hook
                        # failure must not lose the analysis itself; the
                        # caller's post-loop can still confirm from `results`.
                        logger.error("earnings: on_result hook failed for %s: %s",
                                     report.symbol, e)

        workers = max(1, min(int(max_workers or 1), len(reports)))
        if workers == 1:
            for report in reports:
                _consume(*_task(report))
            return results

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_task, r) for r in reports]   # FIFO = priority order
            for fut in as_completed(futures):
                try:
                    status, report, res_list = fut.result()
                except Exception as e:  # noqa: BLE001 — _task already isolates;
                    logger.error("earnings: worker crashed: %s", e)   # belt only
                    continue
                _consume(status, report, res_list)
        # Report skipped/failed in submission (= priority) order, not completion order.
        pos = {id(r): i for i, r in enumerate(reports)}
        outcome["skipped"].sort(key=lambda r: pos.get(id(r), 0))
        outcome["failed"].sort(key=lambda r: pos.get(id(r), 0))
        if outcome["skipped"]:
            logger.warning(
                "earnings: budget reached — %d filing(s) not started this run "
                "(remain queued): %s", len(outcome["skipped"]),
                ", ".join(r.symbol for r in outcome["skipped"]),
            )
        return results

    def earnings_provider_record_failure(self, report) -> None:
        """Overridable seam: batch-isolation failure ticks the same 3-strike
        counter as an in-analysis failure. No-op default when the provider
        isn't wired (tests)."""
        provider = getattr(self, "earnings_provider", None)
        if provider is not None:
            provider.record_failure(report)

    def _analyze_one(self, report: EarningsReport) -> list[dict]:
        results = []
        if True:
            if report.is_new and report.text_excerpt:
                # New filing — run LLM analysis
                analysis, agent_result = self._analyze_new(report)
                if analysis:
                    # Save analysis to disk
                    self._save_analysis(report.analysis_path, report, analysis)
                    results.append({
                        "symbol": report.symbol,
                        "analysis": analysis,
                        "agent_result": agent_result,
                        "is_new": True,
                        "form_type": report.form_type,
                        "filing_date": report.filing_date,
                    })
            elif report.analysis_path and Path(report.analysis_path).exists():
                # Existing analysis — read from disk
                analysis = self._load_analysis(report)
                if analysis:
                    results.append({
                        "symbol": report.symbol,
                        "analysis": analysis,
                        "agent_result": None,
                        "is_new": False,
                        "form_type": report.form_type,
                        "filing_date": report.filing_date,
                    })

        return results

    def _analyze_new(self, report: EarningsReport) -> tuple[dict | None, AgentResult]:
        """Run LLM analysis on a new filing."""
        # Check for prior analysis to provide context
        prior = ""
        symbol_dir = Path(report.analysis_path).parent

        # Sort by FILING DATE, not filename (audit round 2): names are
        # analysis_{form}_{date}.md, so a lexicographic sort ranks every
        # 10-Q above every 10-K ("Q" > "K") regardless of date — the "most
        # recent prior" could be a year-old 10-Q while last month's 10-K
        # sat ignored. Mirrors data/earnings._get_existing_analysis.
        def _filing_date_key(path: Path) -> str:
            parts = path.stem.split("_")
            return parts[-1] if parts else ""

        prior_analyses = sorted(symbol_dir.glob("analysis_*.md"),
                                key=_filing_date_key, reverse=True)
        if prior_analyses:
            # Read the most recent prior analysis (skip current)
            for p in prior_analyses:
                if str(p) != report.analysis_path:
                    try:
                        raw = p.read_text()
                    except OSError:
                        continue
                    structured = _structured_prior(raw)
                    if structured is not None:
                        prior = (
                            f"Structured extract of the prior analysis ({p.name}; "
                            "reasoning_chain and per-quarter detail omitted):\n"
                            f"```json\n{structured}\n```"
                        )
                    else:
                        logger.warning(
                            "earnings: prior analysis %s has no parseable JSON "
                            "block — falling back to a raw %d-char slice",
                            p, _PRIOR_RAW_FALLBACK_CHARS,
                        )
                        prior = raw[:_PRIOR_RAW_FALLBACK_CHARS]
                    break

        result = self.run(
            symbol=report.symbol,
            form_type=report.form_type,
            filing_date=report.filing_date,
            filing_text=report.text_excerpt,
            prior_analysis=prior,
        )
        parsed = result.parse_json()
        if parsed is None:
            logger.error("Earnings analyst returned non-JSON for %s", report.symbol)
            return None, result
        validated = self._validate_analysis(report, parsed, source="llm")
        if validated is None:
            return None, result
        return validated.model_dump(), result

    def _save_analysis(self, path: str, report: EarningsReport, analysis: dict):
        """Save analysis as markdown + JSON. Atomic write: tmp + rename so
        a SIGKILL mid-write can never leave a half-written file on disk.

        Without atomicity (the pre-2026-05-13 behavior), a kill between
        `p.write_text` and process exit produces a truncated markdown,
        which then fails JSON-block re-parse on next session →
        record_failure() ticks → 3 consecutive ticks abandon the filing
        permanently. The LLM succeeded but the disk write didn't is the
        worst kind of silent regression — wasted tokens AND lost thesis
        context. Same atomic-write discipline as news_store /
        macro_store / tech_store (those were already protected; earnings
        was the only outlier).
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        # Write markdown with embedded JSON
        header = f"# {report.symbol} {report.form_type} Analysis ({report.filing_date})\n\n"
        header += f"Filing source: `{report.filing_path}`\n\n"
        header += f"## Investment Implications\n\n"
        impl = analysis.get("investment_implications", {})
        header += f"- Sentiment: {impl.get('sentiment', 'N/A')}\n"
        header += f"- Conviction: {impl.get('conviction', 'N/A')}\n"
        header += f"- Thesis: {impl.get('key_thesis', 'N/A')}\n\n"
        header += f"## Full Analysis\n\n```json\n{json.dumps(analysis, indent=2)}\n```\n"

        tmp = p.with_suffix(p.suffix + ".tmp")
        try:
            tmp.write_text(header)
            os.replace(tmp, p)
        except Exception:
            # Clean up tmp on failure so the next run doesn't see a
            # stale partial. Re-raise so the caller (manifest update)
            # doesn't proceed as if the analysis was saved.
            tmp.unlink(missing_ok=True)
            raise
        logger.info("Saved analysis for %s %s → %s", report.symbol, report.form_type, path)

    def _load_analysis(self, report: EarningsReport) -> dict | None:
        """Load previously saved analysis from markdown file."""
        text = Path(report.analysis_path).read_text()
        # Extract JSON from ```json ... ``` block
        match = re.search(r"```json\s*\n(.*?)\n```", text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(1))
                validated = self._validate_analysis(report, parsed, source="cache")
                return validated.model_dump() if validated else None
            except json.JSONDecodeError:
                logger.warning("Failed to parse saved analysis: %s", report.analysis_path)
        return None

    def _validate_analysis(
        self, report: EarningsReport, parsed: dict | list, source: str
    ) -> EarningsAnalysis | None:
        if not isinstance(parsed, dict):
            logger.warning("Invalid %s earnings analysis for %s: expected JSON object", source, report.symbol)
            return None

        try:
            analysis = EarningsAnalysis(**parsed)
        except ValidationError as exc:
            logger.warning("Invalid %s earnings analysis for %s: %s", source, report.symbol, exc)
            return None

        if analysis.symbol != report.symbol.upper():
            logger.warning(
                "Invalid %s earnings analysis for %s: symbol mismatch (%s)",
                source,
                report.symbol,
                analysis.symbol,
            )
            return None
        if analysis.form_type != report.form_type:
            logger.warning(
                "Invalid %s earnings analysis for %s: form mismatch (%s)",
                source,
                report.symbol,
                analysis.form_type,
            )
            return None
        if analysis.filing_date != report.filing_date:
            logger.warning(
                "Invalid %s earnings analysis for %s: filing_date mismatch (%s)",
                source,
                report.symbol,
                analysis.filing_date,
            )
            return None

        return analysis
