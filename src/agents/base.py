import hashlib
import json
import logging
import os
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple

from src.cost_table import estimate_cost, fmt_cost

logger = logging.getLogger(__name__)

# Model prefixes that route to OpenAI
_OPENAI_PREFIXES = ("gpt-", "o1-", "o3-", "o4-")

# DeepSeek is OpenAI-API-compatible: identical chat.completions wire format,
# reached through the openai SDK with a custom base_url + the DeepSeek key.
# Routed as a DISTINCT provider (not folded into _OPENAI_PREFIXES) because it
# needs (a) that base_url, (b) its own key, (c) the legacy `max_tokens` field —
# DeepSeek does NOT honor OpenAI's newer `max_completion_tokens`, so sending the
# latter is silently dropped and output falls back to a ~4096 default and
# truncates — and (d) a per-model output ceiling it REJECTS (does not clamp)
# values above. Verified against api-docs.deepseek.com 2026-06-05.
_DEEPSEEK_PREFIXES = ("deepseek-",)
_DEEPSEEK_BASE_URL = "https://api.deepseek.com"  # no /v1, no trailing slash

# Per-model max-OUTPUT-token ceilings. We clamp client-side because DeepSeek
# rejects an over-ceiling max_tokens (HTTP 400/422 "Invalid max_tokens value")
# rather than silently clamping. The legacy deepseek-chat / deepseek-reasoner
# names now alias deepseek-v4-flash (1M ctx / 384K out) and are DEPRECATED
# 2026-07-24 — prefer configuring deepseek-v4-flash directly. An unknown
# deepseek-* id gets a conservative cap so a typo can't blow the ceiling.
# Source: official /pricing (v4 = 384K out) + create-chat-completion reference.
_DEEPSEEK_MAX_OUTPUT = {
    "deepseek-v4-flash": 384000,
    "deepseek-v4-pro":   384000,
    "deepseek-chat":     384000,  # legacy alias -> v4-flash (current routing)
    "deepseek-reasoner": 384000,  # legacy alias -> v4-flash (current routing)
}
_DEEPSEEK_DEFAULT_CEILING = 8192  # unknown deepseek-* id -> conservative cap

# Retry budget for a single LLM call — exponential backoff WITH JITTER.
#
# Why N=7 with jitter (was N=5 deterministic):
#   2026-04-28 + 2026-04-29 morning each had RM-stage network failures.
#   Tue: OpenAI 21s outage. Wed #1: OpenAI fast-fail. Wed #2: macOS DNS
#   blackout (errno 8). With N=5 deterministic backoff (1+2+4+8 = 15s
#   sleeps + 5 fast-fail calls ≈ 25s window), all 5 retries clustered
#   inside the outage window and gave up before recovery. Either of:
#     - more retries (wider total window), or
#     - jitter (decorrelate retries from outage timing)
#   alone helps; doing both is the cheap belt-and-suspenders fix.
#
# N=7 base sleeps: 1, 2, 4, 8, 16, 32 between attempts (no sleep after
# attempt 6, which raises). Total deterministic ~63s. Plus 7 fast-fail
# call latencies ~14s ≈ 77s window, vs ~25s before. Comfortably inside
# launchd's 1200s outer kill even when 4-5 agents per session hit it.
#
# Jitter is "decorrelated" (AWS-style approximation): each sleep is
# in [base, 2*base). Worst case ~126s sleep + ~14s call = ~140s.
# Effect: a 30s outage starting at any moment in the retry sequence
# is unlikely to swallow ALL 7 attempts because their exact timing
# now varies per call.
#
# Overridable via QUANT_AGENT_MAX_RETRIES for tests / harder retries.
_DEFAULT_MAX_RETRIES = 7


def _retry_backoff_seconds(attempt: int) -> float:
    """Exponential base + full positive jitter on top.

    Returns a sleep duration in [2**attempt, 2 * 2**attempt). The
    deterministic floor preserves exponential spacing (so retries
    don't bunch right at the start), while the random ceiling
    decorrelates retries within a single sequence and across
    concurrent callers.

    Sequence for attempt 0..5 (the 6 between-attempt sleeps with N=7):
      [1, 2), [2, 4), [4, 8), [8, 16), [16, 32), [32, 64)
    """
    base = 2 ** attempt
    return base + random.uniform(0, base)

# Per-request HTTP timeout for LLM clients. OpenAI/Anthropic SDKs default to
# 600s, which means a single stalled SSE stream could hang the morning
# window. We pin an explicit ceiling below that default so one bad call
# can't eat the whole session, but the ceiling has to sit above the
# *legitimate* response latency of the slowest agent — otherwise a
# normally-succeeding call gets axed mid-flight and retry-spirals.
#
# tech_analyst is the outlier: max_tokens=128K and 25-symbol batched
# chunks. Historical happy-path chunks took 60-180s (2026-04-21/22),
# and 2026-04-24 showed OpenAI running slower with single chunks
# exceeding 180s — the initial 60s pin axed those calls even though
# they'd have returned successfully, triggering retry loops that blew
# past launchd's 600s outer kill. 300s covers that tail with buffer,
# stays below the SDK default, and still bounds worst-case single-call
# hang at 5 min. Mirrors the _BROKER_HTTP_TIMEOUT discipline in
# src/execution/broker.py.
_LLM_HTTP_TIMEOUT = 300.0

# Wall-clock deadline for the PRIMARY retry loop in _execute(), seconds.
#
# Why a deadline at all: the attempt budget alone doesn't bound time. Under
# the relay's Cloudflare 524 mode each attempt burned 120-380s, so exhausting
# 7 attempts needed 40+ minutes — the wrapper SIGKILLed the session at 1200s
# mid-loop and the Anthropic failover (which fires only AFTER the loop) never
# ran in exactly the sustained-outage scenario it was built for (2026-06-08/09:
# two days of mornings died with a funded failover key sitting idle).
#
# Why 480: it must leave room for one full failover call inside the wrapper's
# 1200s kill. Worst-case failover = one Anthropic call bounded by
# _LLM_HTTP_TIMEOUT (300s), so 480 + 300 = 780s per agent, ~420s of headroom
# for the rest of the session. And 480s still allows 2-4 real primary attempts
# even in the slow-failure mode (~120-380s each), so a transient blip is
# ridden out before the failover engages.
#
# Overridable via QUANT_AGENT_RETRY_DEADLINE_S (read at call time, like
# _max_retries, so tests can monkeypatch per case).
_DEFAULT_RETRY_DEADLINE_S = 480.0


def _retry_deadline_s() -> float:
    raw = os.environ.get("QUANT_AGENT_RETRY_DEADLINE_S")
    if raw is None:
        return _DEFAULT_RETRY_DEADLINE_S
    try:
        v = float(raw)
    except ValueError:
        return _DEFAULT_RETRY_DEADLINE_S
    return max(1.0, v)


# Server-provided retry hints. The relay's 429 ("Concurrency limit exceeded")
# and 524 payloads carry retry-after semantics (a Retry-After header and/or a
# "retry_after": N field in the JSON body) that pure exponential jitter
# ignored — agents retried in 2-15s against a server that said "come back in
# 120s", burning attempts for nothing. We sleep max(backoff, hint), capped so
# a hostile/buggy hint can't park an agent past the session window.
_RETRY_AFTER_CAP_S = 120.0


def _retry_after_hint_seconds(exc: Exception) -> float | None:
    """Best-effort extraction of a server retry-after hint from an SDK error.

    Looks in (a) the Retry-After header of the attached httpx response
    (numeric-seconds form only — the HTTP-date form isn't worth parsing for
    a hint), (b) a retry_after field in the error body dict, (c) the message
    text (relay 524 bodies embed '"retry_after": 120'). Returns None when no
    usable hint exists; never raises.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        try:
            raw = headers.get("retry-after")
        except Exception:  # noqa: BLE001 — a weird headers object must not mask the real error
            raw = None
        if raw is not None:
            try:
                return max(0.0, float(raw))
            except (TypeError, ValueError):
                pass
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        val = body.get("retry_after", body.get("retry-after"))
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return max(0.0, float(val))
    m = re.search(r'retry[_-]after["\']?\s*[:=]\s*"?(\d+(?:\.\d+)?)', str(exc), re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


# Per-provider in-flight caps around the LLM HTTP call itself (NOT around
# run() — building the user message / parsing must never hold a slot).
#
# Why: the relay enforces a per-user concurrency cap, and morning fans out
# macro + news + tech (multi-chunk) + earnings through a
# ThreadPoolExecutor(max_workers=4) on one relay account — the fan-out
# self-inflicted "Concurrency limit exceeded" 429 storms (175 occurrences in
# the 06-16..06-29 logs), and each kill-looped morning re-spawned the full
# team into the already-limited relay. A module-level semaphore serializes
# the excess instead of bouncing it off the server. Anthropic is direct
# (no relay) so it gets a looser, independent cap — failover calls must not
# queue behind a wedged relay slot.
_OPENAI_MAX_CONCURRENT = _int_env("QUANT_AGENT_MAX_CONCURRENT_LLM", 3)
_OPENAI_LLM_SEMAPHORE = threading.Semaphore(_OPENAI_MAX_CONCURRENT)
_ANTHROPIC_MAX_CONCURRENT = _int_env("QUANT_AGENT_MAX_CONCURRENT_ANTHROPIC", 4)
_ANTHROPIC_LLM_SEMAPHORE = threading.Semaphore(_ANTHROPIC_MAX_CONCURRENT)


# finish/stop reasons that mean "output hit a ceiling mid-generation".
# Shared by the truncation flag in _execute() and the empty-content guards:
# an empty body WITH one of these reasons is a legitimate truncation (e.g. a
# reasoner burning the whole budget on CoT) that must surface as
# truncated=True, NOT trigger retry/failover (truncation never fails over —
# see CLAUDE.md). insufficient_system_resource is DeepSeek-specific: the
# inference system ran out of resources and returned a cut-off body on a 200.
_TRUNCATION_FINISH_REASONS = (
    "max_tokens", "length", "insufficient_system_resource",
    "model_context_window_exceeded",  # Anthropic: input + output hit the window
)


class LLMEmptyResponseError(RuntimeError):
    """HTTP 200 whose body carries no usable content (choices empty /
    content None or ""). Previously returned as a *successful* '' — which
    parses to None downstream and masquerades as a deliberate no-signal,
    consuming the agent's one shot for the session while bypassing both the
    retry budget and the Anthropic failover. Raised instead, and classified
    retryable (a degenerate 200 from a relay is transient territory)."""


class LLMStreamInterruptedError(RuntimeError):
    """A streamed response ended without a finish_reason — the connection
    was cut mid-generation (relay/proxy drop, no error frame). Partial text
    is NOT a success: a half-emitted PM decision parses like 'no trades'.
    Retryable."""


class LLMRefusalError(RuntimeError):
    """Anthropic stop_reason='refusal': a safety classifier declined the
    request. Any text before the decline is partial and must not be parsed
    as a decision. NOT retryable (the same prompt is declined again) — goes
    straight to the cross-provider failover."""


def _estimate_tokens(text: str) -> int:
    """~4 chars/token heuristic — usage-chunk fallback only, so a relay that
    doesn't honor stream_options include_usage still yields a nonzero cost
    estimate instead of a 0/0 that run() flags as cost-unknown."""
    return max(1, len(text) // 4) if text else 0


def _max_retries() -> int:
    """Read at call time so tests can monkeypatch the env var per case
    without reloading the module."""
    raw = os.environ.get("QUANT_AGENT_MAX_RETRIES")
    if raw is None:
        return _DEFAULT_MAX_RETRIES
    try:
        n = int(raw)
    except ValueError:
        return _DEFAULT_MAX_RETRIES
    return max(1, n)


def _is_openai_model(model: str) -> bool:
    return any(model.startswith(p) for p in _OPENAI_PREFIXES)


def _is_deepseek_model(model: str) -> bool:
    return any(model.startswith(p) for p in _DEEPSEEK_PREFIXES)


def _is_anthropic_model(model: str) -> bool:
    return not (_is_deepseek_model(model) or _is_openai_model(model))


# Legacy cross-provider failover target, used only when no fallback model is
# configured (llm.fallback_model / llm.<agent>_fallback_model). When a
# non-Anthropic primary (OpenAI or DeepSeek) call ultimately fails — quota
# exhausted (the 2026-05-11 incident), DeepSeek 402 insufficient balance, dead
# key, sustained outage — the agent retries ONCE on Anthropic with this model
# so the trading session survives instead of dying. claude-opus-4-7 is
# production-proven AND priced in src.cost_table (so cost stays honest).
_FALLBACK_MODEL = "claude-opus-4-7"


# Claude effort (output_config.effort). Thinking can't be disabled on
# claude-opus-5-5 and its API default effort is `medium` — one level below the
# `high` every earlier Opus defaults to — so effort is the only depth control
# and is sent explicitly. `high` also leaves claude-opus-4-7 at its own default.
# Resolution order (per agent): `llm.<agent>_effort` in settings.yaml (passed
# to BaseAgent as `effort=`) > env QUANT_AGENT_ANTHROPIC_EFFORT > `high`.
# Per-agent because thinking tokens dominate tech_analyst's output cost (the
# 2026-12 audit: >half of its ~120k output tokens/morning were thinking at
# `high` while 97-100% of its ratings came back neutral), whereas PM / RM /
# evening want the full depth.
_ANTHROPIC_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
_DEFAULT_ANTHROPIC_EFFORT = "high"
# Claude models that 400 on output_config.effort (it arrived with Opus 4.5).
_NO_EFFORT_PREFIXES = ("claude-haiku-4-5", "claude-sonnet-4-5", "claude-3")


def _anthropic_effort(override: str | None = None) -> str:
    """Effort for one Anthropic call: the agent's configured `override`
    (llm.<agent>_effort) when valid, else the env knob, else `high`."""
    if override:
        level = str(override).strip().lower()
        if level in _ANTHROPIC_EFFORT_LEVELS:
            return level
        logger.warning(
            "Agent effort override %r is not one of %s; ignoring it",
            override, "/".join(_ANTHROPIC_EFFORT_LEVELS),
        )
    raw = os.environ.get("QUANT_AGENT_ANTHROPIC_EFFORT", "").strip().lower()
    if raw in _ANTHROPIC_EFFORT_LEVELS:
        return raw
    if raw:
        logger.warning(
            "QUANT_AGENT_ANTHROPIC_EFFORT=%r is not one of %s; using %s",
            raw, "/".join(_ANTHROPIC_EFFORT_LEVELS), _DEFAULT_ANTHROPIC_EFFORT,
        )
    return _DEFAULT_ANTHROPIC_EFFORT


# Mid-stream SSE `error` events arrive after the HTTP 200, so the SDK raises a
# generic APIStatusError carrying status_code=200 — the status check in
# _is_retryable would call an overload non-retryable. Classify by error type.
_RETRYABLE_STREAM_ERROR_TYPES = frozenset({
    "overloaded_error", "api_error", "rate_limit_error",
})


# Exception class names that are always transient regardless of any status
# code (connection resets, DNS blackouts, read timeouts, provider 5xx /
# rate-limit). Matched by name so we don't have to import both SDKs.
_RETRYABLE_EXC_NAMES = frozenset({
    "APIConnectionError", "APITimeoutError", "APIConnectionTimeoutError",
    "InternalServerError", "RateLimitError", "APIError",
    "Timeout", "ConnectionError", "ConnectTimeout", "ReadTimeout",
    # Our own degenerate-response classes (see definitions above): explicit
    # here so they stay retryable even if the unknown-exception fallback in
    # _is_retryable is ever tightened.
    "LLMEmptyResponseError", "LLMStreamInterruptedError",
})


def _is_retryable(exc: Exception) -> bool:
    """Decide whether an LLM-call exception is worth retrying.

    The old loop retried EVERY exception identically, so a non-transient
    failure — a 401 (dead key), a 400 (bad request), a 429-vs-quota-
    exhausted, a context-length-exceeded — burned the full ~140s backoff
    budget per agent for something that can never succeed, and with 4-5
    agents/session could push the run toward the 1200s outer kill. It also
    blurred the distinction the operator most needs: 'network blipped' vs
    'your key is dead' (exactly the 2026-05-11 quota-exhaustion case).

    Retry on: transient connection/timeout classes, HTTP 429, and 5xx.
    Fast-fail on: any other 4xx (auth / bad-request / not-found / context
    length). Unknown exceptions with no status code retry conservatively
    (preserves the prior catch-all behavior for genuinely unexpected
    local/network errors).
    """
    if isinstance(exc, LLMRefusalError):
        # A safety decline repeats on the same prompt — straight to failover.
        return False
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("type") in _RETRYABLE_STREAM_ERROR_TYPES:
            return True
    if type(exc).__name__ in _RETRYABLE_EXC_NAMES:
        return True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        # DeepSeek 402 "Insufficient Balance" — a dead-money error like a dead
        # key; retrying only burns the backoff budget. Fast-fail so the
        # cross-provider failover takes over (mirrors the 4xx fast-fail
        # philosophy and the OpenAI-quota case the failover was built for).
        if status == 402:
            return False
        return status == 429 or status >= 500
    # No status code and not a recognized transient class. Could be a local
    # network hiccup — retry rather than fail a session on something we
    # haven't classified.
    return True


def _short_digest(text: str) -> str:
    """sha1[:12] of ``text`` — a log-line pointer to the agent_logs row."""
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:12]


# A comma is only inserted between two JSON members that already sit on
# separate lines; anything else that raises "Expecting ',' delimiter" (an
# unescaped quote inside a string, a truncated tail) is left broken.
_MAX_COMMA_REPAIRS = 5


def _loads_lenient(text: str):
    """json.loads that tolerates raw newlines/tabs inside strings
    (strict=False) and a few commas dropped at a line break.

    2026-12-15: one missing comma in the macro output made the whole document
    unparseable; the fragment scan then returned the nested reasoning_chain,
    validation failed and the PM traded without macro. Raises the original
    JSONDecodeError when the damage is anything else.
    """
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError as original:
        err, fixed, repairs = original, text, 0
        while True:
            before = fixed[:err.pos].rstrip()
            gap = fixed[len(before):err.pos]
            if (
                repairs >= _MAX_COMMA_REPAIRS
                or not err.msg.startswith("Expecting ',' delimiter")
                or "\n" not in gap
                or not re.search(r'(?:["}\]\d]|true|false|null)$', before)
                or fixed[err.pos:err.pos + 1] not in ('"', "{", "[")
            ):
                raise original
            fixed = before + "," + fixed[len(before):]
            repairs += 1
            try:
                parsed = json.loads(fixed, strict=False)
            except json.JSONDecodeError as e:
                err = e
                continue
            logger.warning("Agent JSON repaired: inserted %d missing comma(s)", repairs)
            return parsed


@dataclass
class AgentResult:
    raw_text: str
    tokens_used: int
    model: str
    user_message: str = ""
    # Per-call cost tracking — populated by `run()` when the model's
    # pricing is known in `src/cost_table.py`. None when the model name
    # isn't in the pricing table; callers must NOT default to 0 in that
    # case (would silently understate aggregate cost). Split input/output
    # token counts retained so cost can be recomputed if pricing changes
    # post-hoc.
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    # Provider stop/finish reason + a derived flag. `truncated` is True when
    # the model hit the token ceiling mid-output (Anthropic stop_reason
    # 'max_tokens' / OpenAI finish_reason 'length'). This is distinct from a
    # clean "no signal" answer: a PM decision cut off at max_tokens parses to
    # None and looks identical to "chose not to trade" — callers/notifier can
    # now tell a swallowed truncation from a real silence.
    finish_reason: str | None = None
    truncated: bool = False
    # Anthropic prompt-cache tiers — SUBSETS of input_tokens (which stays the
    # total prompt size). 0 for providers/calls without a cache split.
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    # Top-level keys we recognize as "this looks like a real agent output."
    # When the LLM prose includes an extra JSON fragment (self-correction,
    # partial thinking-out-loud, or a tool-like object), these anchors let us
    # pick the actual output instead of the largest stray fragment.
    _EXPECTED_AGENT_KEY_WEIGHTS = {
        "decisions": 50,           # PortfolioDecision
        "approved": 50,            # RiskVerdict
        "actions": 50,             # MiddayReview
        "daily_summary": 40,       # EveningReport
        "tomorrow_outlook": 40,    # EveningReport alt anchor
        "regime": 40,              # MacroAnalysis
        "investment_implications": 40,  # EarningsAnalysis
        "macro_narrative": 40,     # NewsIntelligenceReport
        "analyses": 40,            # TechAnalyst batch wrapper
        "portfolio_view": 20,      # PortfolioDecision summary
        "reasoning_chain": 20,     # nested rationale wrapper
        "symbol": 5,               # TechAnalysisResult single
        "rating": 5,               # TechAnalysisResult single
    }

    @staticmethod
    def _shape_score(parsed) -> int:
        """How 'agent-output shaped' a JSON candidate looks. Higher is better."""
        # A top-level LIST is a first-class agent shape: tech_analyst returns
        # an array of per-symbol analyses (tech_analyst.py: `items = parsed if
        # isinstance(parsed, list) else [parsed]`). Scoring it 0 meant that
        # whenever the model wrapped the array in ANY prose (so the clean
        # json.loads happy path missed), the candidate scan compared the array
        # (score 0) against each of its own elements (score > 0) and returned
        # the LAST ELEMENT — silently discarding every other symbol's analysis
        # in the chunk. Score the container by the SUM of its elements so it
        # strictly outranks any single element it contains (2026-07-16 audit;
        # reproduced: a 3-analysis array returned 1 dict).
        if isinstance(parsed, list):
            return sum(AgentResult._shape_score(item) for item in parsed)
        if not isinstance(parsed, dict):
            return 0
        keys = set(parsed.keys())
        return sum(
            weight
            for key, weight in AgentResult._EXPECTED_AGENT_KEY_WEIGHTS.items()
            if key in keys
        )

    def parse_json(self) -> dict | list | None:
        text = self.raw_text.strip()
        try:
            parsed = _loads_lenient(text)
            # Full-text parse wins outright if it's a dict/list; no candidate
            # search needed. This is the happy path — LLM returned clean JSON.
            return parsed
        except json.JSONDecodeError:
            pass

        candidates: list[tuple[int, int, int, dict | list]] = []
        # idx preserves source order so we can break ties predictably.
        idx = 0
        # Fenced ```json blocks — highest trust.
        for match in re.finditer(r"```(?:json)?\s*\n(.*?)\n```", self.raw_text, re.DOTALL):
            try:
                parsed = _loads_lenient(match.group(1).strip())
            except json.JSONDecodeError:
                continue
            candidates.append((self._shape_score(parsed), len(json.dumps(parsed)), idx, parsed))
            idx += 1

        decoder = json.JSONDecoder()
        for i, ch in enumerate(self.raw_text):
            if ch not in "{[":
                continue
            try:
                parsed, end = decoder.raw_decode(self.raw_text[i:])
            except json.JSONDecodeError:
                continue
            candidates.append((self._shape_score(parsed), len(json.dumps(parsed)), idx, parsed))
            idx += 1
        if candidates:
            max_shape = max(item[0] for item in candidates)
            if max_shape > 0:
                # Once something looks like a real agent output, prefer the
                # latest correction over an earlier larger draft.
                shaped = [item for item in candidates if item[0] == max_shape]
                return max(shaped, key=lambda item: (item[2], item[1]))[3]

            # If nothing has recognizable agent keys, fall back to the largest
            # valid JSON fragment and use recency only as a tiebreaker.
            return max(candidates, key=lambda item: (item[1], item[2]))[3]

        logger.warning("Failed to parse agent response as JSON: %s", self.raw_text[:200])
        return None


def load_logged_json(text: str | None):
    """`json.loads` for a stored `agent_logs.full_response`.

    The memory builders (PM L5/L6, reviewer history, thesis trajectory,
    quarterly digest, ...) re-read past agent outputs from the DB. GPT
    returned bare JSON; Claude Opus 5.5 wraps it in a ```json fence, so a
    plain json.loads failed on 100% of Opus rows from 2026-10-19 and every
    builder silently skipped them — memory went blind one day at a time.
    Fast path stays plain json.loads; on failure fall back to the same
    fence/fragment extraction the agents use live (AgentResult.parse_json).
    Raises json.JSONDecodeError when nothing parses, so callers' existing
    except-and-warn paths are unchanged.
    """
    text = text or "{}"
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        parsed = AgentResult(raw_text=text, tokens_used=0, model="").parse_json()
        if parsed is None:
            raise
        return parsed



def tech_analyses_from_data(data) -> list[dict]:
    """Normalize one parsed tech_analyst output across historical shape drift.

    Production has emitted at least two JSON shapes for the batch call:
      - DICT wrapper:  ``{"analyses": [...]}``  (expected)
      - BARE LIST:     ``[{"symbol": ...}, ...]`` (observed on 2026-04-19
        tech_analyst logs — 60 items, one per universe symbol; and every
        chunk segment since the Opus switch)

    Also tolerates a symbol-keyed dict shape ``{"NVDA": {...}, "MSFT": {...}}``
    as a cheap belt against future drift. Returns a flat list of dicts
    with at minimum ``symbol`` + ``rating`` keys filled in.
    """
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        nested = data.get("analyses")
        if isinstance(nested, list):
            return [x for x in nested if isinstance(x, dict)]
        # A single analysis object. A 1-symbol chunk (e.g. 151 names ->
        # chunk 7/7 holds just URA) is a 1-element array, and the fragment
        # fallback in parse_json breaks the array-vs-element shape-score
        # tie toward the later candidate, i.e. the bare element dict.
        if "symbol" in data and "rating" in data:
            return [data]
        # Symbol-keyed dict: convert to flat list injecting the key as symbol.
        if data and all(isinstance(v, dict) for v in data.values()):
            return [{"symbol": sym, **stats} for sym, stats in data.items()]
    return []


# Header TechAnalystAgent.analyze_batch puts in front of each chunk's raw
# LLM text when it joins them into the single agent_logs.full_response.
_TECH_CHUNK_HEADER_RE = re.compile(r"(?m)^--- chunk \d+/\d+ ---[ \t]*$")


def load_logged_tech_analyses(text: str | None) -> list[dict]:
    """Every per-symbol analysis in a stored tech_analyst full_response.

    A universe > 25 symbols is analyzed in chunks and logged as
    ``--- chunk i/N ---`` + newline + raw chunk text segments joined together (6
    chunks per morning since the 156-name universe). That text is not one
    JSON document: plain json.loads fails, and load_logged_json's fragment
    fallback returns ONE chunk (~25 of ~130-156 symbols; 0 before the
    2026-10-21 fenced-JSON fix). Every reader that rebuilt tech ratings
    from the log — quarterly digest, thesis-health trajectory, missed-ops —
    was therefore blind to ~80% of the universe.

    Splits on the chunk headers, parses each segment independently (fenced
    or bare JSON), normalizes via tech_analyses_from_data and concatenates
    in chunk order. A symbol seen in more than one segment keeps its LAST
    rating (mirrors the live ``merged.update`` in analyze_batch). Rows
    without headers fall back to a single-document parse. A segment that
    does not parse is skipped (its symbols simply have no rating that day);
    never raises — returns [] when nothing parses.
    """
    if not text:
        return []
    headers = list(_TECH_CHUNK_HEADER_RE.finditer(text))
    if headers:
        segments = [
            text[m.end():(headers[i + 1].start() if i + 1 < len(headers) else len(text))]
            for i, m in enumerate(headers)
        ]
    else:
        segments = [text]
    out: list[dict] = []
    index_by_symbol: dict[str, int] = {}
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        try:
            data = load_logged_json(seg)
        except (json.JSONDecodeError, TypeError):
            logger.debug("tech log segment failed to parse: %s", seg[:120])
            continue
        for analysis in tech_analyses_from_data(data):
            sym = str(analysis.get("symbol") or "").strip().upper()
            if sym and sym in index_by_symbol:
                out[index_by_symbol[sym]] = analysis
                continue
            if sym:
                index_by_symbol[sym] = len(out)
            out.append(analysis)
    return out

def _anthropic_final_message(client, **params):
    """Stream one Messages request and return the accumulated final Message."""
    with client.messages.stream(**params) as stream:
        return stream.get_final_message()


def _build_client(model: str, api_key: str):
    """SDK client for `model`'s provider (primary and failover share this).

    max_retries=0 on EVERY SDK client construction: both SDKs default to
    2 internal retries on 429/5xx (incl. the relay's CF 524) with their
    own backoff, silently turning each _execute() attempt into ~3 HTTP
    calls (~380s under sustained 524s) and invalidating the retry-budget
    math documented at _DEFAULT_MAX_RETRIES. The agent-level loop in
    _execute() is the SINGLE owner of retry policy.
    """
    if _is_deepseek_model(model):
        # OpenAI-compatible endpoint at a custom base_url with the DeepSeek key.
        from openai import OpenAI
        return OpenAI(api_key=api_key, base_url=_DEEPSEEK_BASE_URL,
                      timeout=_LLM_HTTP_TIMEOUT, max_retries=0)
    if _is_openai_model(model):
        from openai import OpenAI
        # OPENAI_BASE_URL lets OpenAI traffic go through an OpenAI-compatible
        # relay/proxy (a "中转站") instead of api.openai.com — same chat/
        # completions wire format, just a different host + key. Empty/unset
        # => the SDK's default (api.openai.com). Read explicitly (not via the
        # SDK's own env magic) so it's visible + testable. The base_url must
        # include the API path prefix the relay serves (e.g. .../v1).
        base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
        # OPENAI_CA_BUNDLE: trust a private CA for the relay's HTTPS (e.g. a
        # relay behind Caddy's internal CA, whose self-signed chain the
        # public trust store rejects). Path to a PEM of trust anchors (the
        # relay's root CA). We still FULLY verify — cert chain + hostname/IP
        # (the relay's leaf carries the IP in its SAN) — just against this CA
        # instead of certifi. Scoped to the OpenAI client ONLY; Anthropic
        # keeps the public trust store. Unset => default public CAs.
        ca_bundle = os.environ.get("OPENAI_CA_BUNDLE", "").strip()
        if ca_bundle:
            # Prefer the SDK's own httpx subclass (carries its transport
            # defaults and tracks whichever httpx flavour the SDK links
            # against); plain httpx.Client is the fallback.
            try:
                from openai import DefaultHttpxClient as _HttpClient
            except ImportError:  # pragma: no cover - very old SDKs
                import httpx
                _HttpClient = httpx.Client
            return OpenAI(
                api_key=api_key, base_url=base_url,
                http_client=_HttpClient(verify=ca_bundle, timeout=_LLM_HTTP_TIMEOUT),
                max_retries=0,
            )
        return OpenAI(api_key=api_key, base_url=base_url,
                      timeout=_LLM_HTTP_TIMEOUT, max_retries=0)
    from anthropic import Anthropic
    return Anthropic(api_key=api_key, timeout=_LLM_HTTP_TIMEOUT, max_retries=0)


class BaseAgent(ABC):
    def __init__(self, api_key: str, model: str, max_tokens: int = 4096,
                 fallback_api_key: str = "", fallback_model: str | None = None,
                 effort: str | None = None):
        self.model = model
        self.max_tokens = max_tokens
        # Anthropic output_config.effort for this agent (llm.<agent>_effort).
        # None => env QUANT_AGENT_ANTHROPIC_EFFORT, else `high` — see
        # _anthropic_effort. Ignored by OpenAI / DeepSeek calls.
        self.effort = (effort.strip().lower() or None) if isinstance(effort, str) else None
        self._use_deepseek = _is_deepseek_model(model)
        self._use_openai = _is_openai_model(model)
        # Failover target: the configured fallback_model, else (legacy) the
        # Anthropic _FALLBACK_MODEL for a non-Anthropic primary. A Claude
        # primary with no configured fallback has none — failing over to the
        # same model is pointless, so that case is a no-op, NOT an error.
        fallback = (fallback_model or "").strip() or None
        if fallback is None and not _is_anthropic_model(model):
            fallback = _FALLBACK_MODEL
        self._fallback_model = fallback if fallback != model else None
        # Key for the fallback model's provider. Empty => failover disabled.
        self._fallback_api_key = (fallback_api_key or "").strip()
        if self._fallback_model and fallback_model and not self._fallback_api_key:
            logger.warning(
                "Agent model %s: fallback model %s is configured but its API key "
                "is empty — failover disabled.", model, self._fallback_model,
            )
        self.client = _build_client(model, api_key)

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        ...

    @abstractmethod
    def build_user_message(self, **kwargs) -> str:
        ...

    def run(self, **kwargs) -> AgentResult:
        user_message = self.build_user_message(**kwargs)
        return self._execute(user_message)

    def _execute(self, user_message: str) -> AgentResult:
        """The retry / cross-provider-failover / cost / parse loop, decoupled
        from build_user_message so a stored historical `input_message` can be
        replayed through the CURRENT prompt + model without rebuilding context
        (see src/replay.py / scripts/replay_decision.py). `run()` = build +
        `_execute`; behavior is identical to the pre-extraction loop."""
        logger.info("Agent %s running with model %s", self.name, self.model)
        # Full prompt only at DEBUG (2026-12-13 audit #25): the INFO dumps were
        # ~88% of journal volume and duplicate agent_logs.input_message. The
        # INFO line keeps length + a sha1 prefix so a log line can still be
        # matched against the stored row.
        logger.info(
            "Agent %s input: %d chars sha1=%s",
            self.name, len(user_message), _short_digest(user_message),
        )
        logger.debug("Agent %s input:\n%s", self.name, user_message)

        max_retries = _max_retries()
        deadline_s = _retry_deadline_s()
        loop_start = time.monotonic()
        finish_reason: str | None = None
        primary_error: Exception | None = None
        for attempt in range(max_retries):
            try:
                if self._use_deepseek:
                    call = self._call_deepseek(user_message)
                elif self._use_openai:
                    call = self._call_openai(user_message)
                else:
                    call = self._call_anthropic(user_message)
                (raw_text, input_tokens, output_tokens, finish_reason,
                 cache_write_tokens, cache_read_tokens) = _unpack_call(call)
                primary_error = None
                break
            except Exception as e:
                primary_error = e
                # Non-retryable (auth / bad-request / 4xx / context-length):
                # stop retrying — sleeping won't help. (Was: raise. Now we
                # break so the cross-provider failover below can still try.)
                if not _is_retryable(e):
                    logger.warning(
                        "Agent %s attempt %d hit a non-retryable error: %s. "
                        "No more retries.", self.name, attempt + 1, e,
                    )
                    break
                # Last attempt: stop — sleeping then giving up wastes the
                # final backoff on nothing.
                if attempt == max_retries - 1:
                    logger.warning("Agent %s attempt %d failed: %s. Primary exhausted.",
                                   self.name, attempt + 1, e)
                    break
                # Wall-clock deadline: the attempt budget alone doesn't bound
                # time (each attempt can burn 120-380s in the relay-524 mode),
                # so exhausting it can collide with the wrapper's 1200s kill —
                # which is where the failover below became unreachable
                # (2026-06-08/09). Past the deadline, abandon the primary NOW
                # so failover fires while the session window still has room.
                elapsed = time.monotonic() - loop_start
                if elapsed >= deadline_s:
                    logger.warning(
                        "Agent %s attempt %d failed: %s. Retry deadline %.0fs "
                        "exceeded (elapsed %.0fs) — abandoning primary, "
                        "proceeding to failover if configured.",
                        self.name, attempt + 1, e, deadline_s, elapsed,
                    )
                    break
                wait = _retry_backoff_seconds(attempt)
                # Honor a server retry-after hint (429/5xx): sleeping shorter
                # than the server asked just burns attempts against a closed
                # door. Capped so a hostile hint can't stall the session.
                hint = _retry_after_hint_seconds(e)
                if hint is not None:
                    wait = min(max(wait, hint), _RETRY_AFTER_CAP_S)
                logger.warning("Agent %s attempt %d failed: %s. Retrying in %.1fs...",
                               self.name, attempt + 1, e, wait)
                time.sleep(wait)

        # Model that actually produced the output — primary unless failover wins.
        actual_model = self.model
        if primary_error is not None:
            # Primary failed after retries (or non-retryably: quota, dead key,
            # DeepSeek 402, Claude refusal). Try ONE call on the fallback model
            # so the session survives (the 2026-05-11 OpenAI-quota incident is
            # what this was built for). Single-shot (no retry) to stay inside
            # the session window. No fallback model or no key => re-raise.
            failover = None
            if self._fallback_model and self._fallback_api_key:
                failover = self._try_failover(user_message, primary_error)
            if failover is None:
                # agent_logs is only written on success, so this is the one
                # place a fully failed call leaves a trace of WHAT was sent
                # (the full text is at DEBUG; the agent rebuilds the same
                # input from the same run's context).
                logger.warning(
                    "Agent %s FAILED after retries + failover — input was %d chars "
                    "sha1=%s (full prompt logged at DEBUG only): %s",
                    self.name, len(user_message), _short_digest(user_message),
                    primary_error,
                )
                raise primary_error
            (raw_text, input_tokens, output_tokens, finish_reason,
             cache_write_tokens, cache_read_tokens) = _unpack_call(failover)
            actual_model = self._fallback_model

        # Truncation detection: a max_tokens / length cutoff means the output
        # is incomplete, NOT a deliberate "no action". Flag + log loudly so a
        # truncated decision isn't silently collapsed into "no trades".
        # max_tokens (Anthropic) / length (OpenAI+DeepSeek) = hit the ceiling;
        # insufficient_system_resource = DeepSeek cut-off-on-200. Shared
        # constant with the empty-content guards in the _call_* paths.
        truncated = (isinstance(finish_reason, str)
                     and finish_reason.lower() in _TRUNCATION_FINISH_REASONS)
        if truncated:
            logger.warning(
                "Agent %s response was TRUNCATED (finish_reason=%s) — output is "
                "incomplete, likely hit max_tokens=%d. Treat downstream None as "
                "'cut off', not 'no signal'.",
                self.name, finish_reason, self.max_tokens,
            )

        tokens = input_tokens + output_tokens
        # Cost computation — uses src.cost_table.PRICING. Returns None
        # when model is unknown so the operator sees `$?.??` and knows
        # to update the table (vs silently understating with $0.00).
        # Also returns None when token counts are both 0 — that
        # represents "we got a response but no usage data", which the
        # operator should investigate rather than see logged as a
        # confident $0.00 entry that gets summed into daily totals.
        if input_tokens == 0 and output_tokens == 0:
            cost = None
            logger.warning(
                "Agent %s completed with zero tokens reported — flagging cost as unknown. "
                "Either the SDK didn't return usage data, or the call somehow consumed nothing. "
                "Check the LLM response and update _extract_*_usage if there's a new shape.",
                self.name,
            )
        else:
            cost = estimate_cost(
                actual_model, input_tokens, output_tokens,
                cache_write_tokens=cache_write_tokens,
                cache_read_tokens=cache_read_tokens,
            )
        logger.info(
            "Agent %s completed | tokens in=%d out=%d total=%d "
            "(cache write=%d read=%d) | cost=%s | model=%s",
            self.name, input_tokens, output_tokens, tokens,
            cache_write_tokens, cache_read_tokens,
            fmt_cost(cost), actual_model,
        )
        logger.info(
            "Agent %s output: %d chars sha1=%s",
            self.name, len(raw_text or ""), _short_digest(raw_text or ""),
        )
        logger.debug("Agent %s output:\n%s", self.name, raw_text)
        return AgentResult(
            raw_text=raw_text,
            tokens_used=tokens,
            model=actual_model,
            user_message=user_message,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            finish_reason=finish_reason,
            truncated=truncated,
            cache_write_tokens=cache_write_tokens,
            cache_read_tokens=cache_read_tokens,
        )

    def _anthropic_call(self, client, model: str, user_message: str) -> tuple:
        """One streamed Anthropic Messages call against an arbitrary client+model.

        Shared by the primary path (_call_anthropic) and the failover
        (_try_failover) so both use the identical request shape +
        usage/finish-reason extraction. System prompt is sent as an ephemeral
        cache breakpoint (static per agent → cheaper + lower latency; no-op
        below the cache minimum, safe unconditionally).

        STREAMED for the same reason as _call_openai: with thinking always on
        (claude-opus-5-5) a PM / evening generation can run past
        _LLM_HTTP_TIMEOUT before a non-streamed body sends its first byte;
        streamed, that timeout is per-chunk (ping events keep it alive).
        Only `text` blocks are the answer — thinking blocks come first.

        Returns (text, input_tokens, output_tokens, finish_reason,
        cache_write_tokens, cache_read_tokens); input_tokens is the TOTAL
        prompt size (uncached + cache write + cache read), the cache counts
        are subsets of it so estimate_cost can price each tier.
        """
        with _ANTHROPIC_LLM_SEMAPHORE:
            response = _anthropic_final_message(
                client,
                model=model,
                max_tokens=self.max_tokens,
                system=[{
                    "type": "text",
                    "text": self.system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }],
                messages=[{"role": "user", "content": user_message}],
                **({} if model.startswith(_NO_EFFORT_PREFIXES)
                   else {"output_config": {"effort": _anthropic_effort(self.effort)}}),
            )
        usage = _extract_anthropic_usage(response, self.name)
        in_tok, out_tok = usage.input_tokens, usage.output_tokens
        cache = (usage.cache_write_tokens, usage.cache_read_tokens)
        finish_reason = getattr(response, "stop_reason", None)
        if not isinstance(finish_reason, str):
            # A streamed message that never got its message_delta = the
            # connection was cut mid-generation; partial text is not a result.
            raise LLMStreamInterruptedError(
                "Anthropic stream ended without stop_reason — connection cut "
                "mid-generation; partial output discarded"
            )
        if finish_reason == "refusal":
            details = getattr(response, "stop_details", None)
            raise LLMRefusalError(
                f"Anthropic {model} declined the request (stop_reason=refusal, "
                f"category={getattr(details, 'category', None)})"
            )
        text = "".join(
            block.text for block in (response.content or [])
            if isinstance(getattr(block, "text", None), str)
        )
        if not text:
            if finish_reason in _TRUNCATION_FINISH_REASONS:
                # Legit truncation (whole budget burned before any text) —
                # surface as truncated '', don't retry/fail over.
                logger.warning("Anthropic returned empty content (stop_reason=%s)", finish_reason)
                return ("", in_tok, out_tok, finish_reason, *cache)
            raise LLMEmptyResponseError(
                f"Anthropic returned empty content (stop_reason={finish_reason})"
            )
        return (text, in_tok, out_tok, finish_reason, *cache)

    def _call_anthropic(self, user_message: str) -> tuple:
        return self._anthropic_call(self.client, self.model, user_message)

    def _call_model(self, client, model: str, user_message: str) -> tuple:
        if _is_deepseek_model(model):
            return self._deepseek_call(client, model, user_message)
        if _is_openai_model(model):
            return self._openai_call(client, model, user_message)
        return self._anthropic_call(client, model, user_message)

    def _try_failover(self, user_message: str, primary_error: Exception):
        """Primary model failed → attempt ONE call on self._fallback_model
        (any provider). Returns the provider call tuple (see _unpack_call)
        on success, or None on failure (caller re-raises the original
        primary error). Single-shot: the primary already burned its retry
        budget, so a second full budget here could blow the session window.
        Loud logging either way — a failover is an event the operator must see.
        """
        fallback = self._fallback_model
        logger.error(
            "Agent %s: primary model %s failed after retries (%s) — failing over "
            "to %s.", self.name, self.model, primary_error, fallback,
        )
        try:
            client = _build_client(fallback, self._fallback_api_key)
            result = self._call_model(client, fallback, user_message)
            logger.warning(
                "Agent %s: FAILOVER to %s SUCCEEDED (in=%d out=%d) — session "
                "continues on the fallback model.", self.name, fallback, result[1], result[2],
            )
            return result
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Agent %s: failover to %s also FAILED: %s. Re-raising the "
                "original primary error.", self.name, fallback, exc,
            )
            return None

    def _call_openai(self, user_message: str) -> tuple[str, int, int, str | None]:
        return self._openai_call(self.client, self.model, user_message)

    def _openai_call(self, client, model: str, user_message: str) -> tuple[str, int, int, str | None]:
        """OpenAI path is STREAMED on purpose. The OPENAI_BASE_URL relay sits
        behind Cloudflare, whose ~120s Proxy Read Timeout (HTTP 524) kills any
        call that sends zero bytes until the model finishes — and PM / tech /
        evening generations legitimately run 120s+, so non-streaming could
        never succeed through the relay (the 2026-06-08/09 outage: every long
        call 524'd, book froze sell-only). Streaming keeps bytes flowing so
        the proxy window never trips; _LLM_HTTP_TIMEOUT becomes a per-chunk
        read timeout, so a long *healthy* generation isn't axed either.

        The semaphore covers create + iteration: for a streamed response the
        request is in flight (and counts against the relay's per-user
        concurrency cap) until the last chunk is read.
        """
        with _OPENAI_LLM_SEMAPHORE:
            stream = client.chat.completions.create(
                model=model,
                max_completion_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_message},
                ],
                stream=True,
                stream_options={"include_usage": True},
            )
            parts: list[str] = []
            finish_reason: str | None = None
            usage = None
            for chunk in stream:
                # include_usage delivers usage on a final extra chunk whose
                # choices list is empty.
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = chunk_usage
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                choice = choices[0]
                delta = getattr(choice, "delta", None)
                piece = getattr(delta, "content", None) if delta is not None else None
                if piece:
                    parts.append(piece)
                fr = getattr(choice, "finish_reason", None)
                if isinstance(fr, str):
                    finish_reason = fr
        content = "".join(parts)
        if finish_reason is None:
            # Stream ended without a finish_reason = connection cut
            # mid-generation (relay drop, no error frame). Partial text must
            # NOT be returned as success — a half-emitted PM decision parses
            # like 'no trades'. Raise retryable instead.
            raise LLMStreamInterruptedError(
                f"OpenAI stream ended without finish_reason after {len(content)} "
                "chars — connection cut mid-generation; partial output discarded"
            )
        if not content and finish_reason not in _TRUNCATION_FINISH_REASONS:
            # Degenerate 200 (empty body / refusal / stripped relay response):
            # entering the retry → failover machinery beats masquerading as a
            # clean no-signal. Truncation-family reasons are exempt — an empty
            # body there is a legit ceiling hit, flagged via truncated=True.
            raise LLMEmptyResponseError(
                f"OpenAI returned empty content (finish_reason={finish_reason})"
            )
        if usage is not None:
            in_tok = _coerce_token_count(getattr(usage, "prompt_tokens", 0))
            out_tok = _coerce_token_count(getattr(usage, "completion_tokens", 0))
        else:
            # Relay didn't honor include_usage — estimate rather than report
            # 0/0 (which run() flags as cost-unknown and can't sum into daily
            # totals). Loud so the operator knows these numbers are soft.
            in_tok = _estimate_tokens(self.system_prompt + user_message)
            out_tok = _estimate_tokens(content)
            logger.warning(
                "OpenAI stream for %s carried no usage chunk — token counts "
                "are chars/4 estimates (in≈%d out≈%d).",
                self.name, in_tok, out_tok,
            )
        return (content, in_tok, out_tok, finish_reason)

    def _deepseek_max_output(self, model: str | None = None) -> int:
        """Clamp ceiling for this DeepSeek model. DeepSeek REJECTS (does not
        clamp) a max_tokens above the model limit, so we cap client-side."""
        return _DEEPSEEK_MAX_OUTPUT.get(model or self.model, _DEEPSEEK_DEFAULT_CEILING)

    def _call_deepseek(self, user_message: str) -> tuple[str, int, int, str | None]:
        return self._deepseek_call(self.client, self.model, user_message)

    def _deepseek_call(self, client, model: str, user_message: str) -> tuple[str, int, int, str | None]:
        """DeepSeek via the OpenAI SDK (custom base_url). Three deltas vs
        _call_openai:
          1. Sends `max_tokens` (DeepSeek ignores OpenAI's `max_completion_tokens`
             → output would silently fall back to a ~4096 default and truncate).
          2. Clamps to the per-model output ceiling (DeepSeek 400s on over-ceiling
             values instead of clamping).
          3. Reads the non-standard reasoning_content defensively. We DISCARD the
             chain-of-thought (every agent parses JSON from `content`), but log its
             presence so an empty-content / full-CoT truncation is visible rather
             than looking like a clean "no signal".
        Usage is OpenAI-shaped (prompt_tokens / completion_tokens) → reuse
        _extract_openai_usage.
        """
        response = client.chat.completions.create(
            model=model,
            max_tokens=min(self.max_tokens, self._deepseek_max_output(model)),
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_message},
            ],
        )
        choice = response.choices[0]
        content = choice.message.content or ""
        finish_reason = getattr(choice, "finish_reason", None)
        if not isinstance(finish_reason, str):
            finish_reason = None
        if not content:
            reasoning = getattr(choice.message, "reasoning_content", None)
            if finish_reason not in _TRUNCATION_FINISH_REASONS:
                # Same guard as _call_openai: a degenerate 200 must enter the
                # retry/failover machinery, not pass as a clean no-signal.
                raise LLMEmptyResponseError(
                    f"DeepSeek returned empty content (finish_reason={finish_reason}, "
                    f"reasoning_content present={bool(reasoning)})"
                )
            # Truncation-family: reasoner burned the whole budget on CoT —
            # legit empty, surfaced via truncated=True downstream.
            logger.warning(
                "DeepSeek returned empty content (finish_reason=%s, reasoning_content present=%s)",
                finish_reason, bool(reasoning),
            )
        in_tok, out_tok = _extract_openai_usage(response, self.name)
        return (content, in_tok, out_tok, finish_reason)


# === Provider-specific usage extraction ===
# Both helpers (a) handle the rare case where `response.usage` is missing
# (some SDK error paths), (b) emit a WARNING when usage data is absent
# so the operator notices instead of silently logging $0 cost, and
# (c) for Anthropic, report the cache tiers separately. Prompt caching IS
# on: _anthropic_call sends the static system prompt as an ephemeral
# cache_control block, so Anthropic splits the prompt into input_tokens
# (uncached) + cache_creation_input_tokens (write, ~1.25x input rate) +
# cache_read_input_tokens (read, ~0.1x). AnthropicUsage.input_tokens is the
# SUM (total prompt size, comparable to OpenAI's prompt_tokens and to
# pre-split agent_logs rows); the two cache counts are subsets of it that
# cost_table.estimate_cost prices at their own LiteLLM rates.


class AnthropicUsage(NamedTuple):
    input_tokens: int        # total prompt tokens incl. both cache tiers
    output_tokens: int
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0


def _unpack_call(call: tuple) -> tuple[str, int, int, str | None, int, int]:
    """Normalise a provider-call tuple to (text, in, out, finish_reason,
    cache_write, cache_read). Anthropic calls return all six; OpenAI /
    DeepSeek calls return the first four (no cache split → 0, 0)."""
    text, in_tok, out_tok, finish_reason = call[:4]
    cache_write = _coerce_token_count(call[4]) if len(call) > 4 else 0
    cache_read = _coerce_token_count(call[5]) if len(call) > 5 else 0
    return text, in_tok, out_tok, finish_reason, cache_write, cache_read

def _coerce_token_count(value) -> int:
    """Return value as int iff it really IS an int (numpy.int64 subclasses
    int, so those work too). Anything else — None, MagicMock auto-attrs,
    a stray dict, a string — coerces to 0.

    This is defensive against two cases that have actually shown up:
      (1) tests using ``MagicMock`` without an explicit spec — attribute
          access auto-creates a child MagicMock whose ``__int__`` returns
          1, which would silently add +1 to every uncovered token field
          (caught by the R7 self-audit: existing tests started failing
          with 'assert 2502 == 2500' after we began summing the cache
          fields, because the cache fields weren't set in the mocks).
      (2) future SDK changes that turn a numeric field into a string
          or object — better to under-count than crash, since the
          run() layer flags 0+0 tokens as cost=unknown anyway.
    """
    # bool is a subclass of int but we never want to treat True/False as
    # token counts of 1/0.
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    return 0


def _extract_anthropic_usage(response, agent_name: str) -> AnthropicUsage:
    usage = getattr(response, "usage", None)
    if usage is None:
        logger.warning(
            "Anthropic response for %s missing usage object — cost will be flagged as unknown",
            agent_name,
        )
        return AnthropicUsage(0, 0)
    in_tok = _coerce_token_count(getattr(usage, "input_tokens", 0))
    cache_create = _coerce_token_count(getattr(usage, "cache_creation_input_tokens", 0))
    cache_read = _coerce_token_count(getattr(usage, "cache_read_input_tokens", 0))
    out_tok = _coerce_token_count(getattr(usage, "output_tokens", 0))
    # input_tokens = total prompt (uncached + write + read) so token COUNTS
    # stay comparable; the tiers ride alongside for tier-correct pricing.
    return AnthropicUsage(
        input_tokens=in_tok + cache_create + cache_read,
        output_tokens=out_tok,
        cache_write_tokens=cache_create,
        cache_read_tokens=cache_read,
    )


def _extract_openai_usage(response, agent_name: str) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        logger.warning(
            "OpenAI response for %s missing usage object — cost will be flagged as unknown",
            agent_name,
        )
        return (0, 0)
    return (
        _coerce_token_count(getattr(usage, "prompt_tokens", 0)),
        _coerce_token_count(getattr(usage, "completion_tokens", 0)),
    )
