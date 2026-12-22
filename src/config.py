import os
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from src.agents.base import (
    _ANTHROPIC_EFFORT_LEVELS, _is_deepseek_model, _is_openai_model,
)


class ApiKeysConfig(BaseModel):
    anthropic: str
    openai: str = ""
    deepseek: str = ""
    fred: str
    alpaca_key: str
    alpaca_secret: str

    @model_validator(mode="after")
    def _check_required_keys(self):
        for field_name in ("alpaca_key", "alpaca_secret", "fred"):
            if not getattr(self, field_name):
                raise ValueError(f"Required API key '{field_name}' is empty — check your .env file")
        if not self.anthropic and not self.openai and not self.deepseek:
            raise ValueError(
                "At least one of 'anthropic', 'openai', or 'deepseek' API key must be set"
            )
        return self


class AlpacaConfig(BaseModel):
    base_url: str
    paper: bool


class LLMConfig(BaseModel):
    tech_analyst_model: str = "claude-opus-4-7"
    news_analyst_model: str = "claude-opus-4-7"
    macro_analyst_model: str = "claude-opus-4-7"
    earnings_analyst_model: str = "claude-opus-4-7"
    portfolio_manager_model: str = "claude-opus-4-7"
    risk_manager_model: str = "claude-opus-4-7"
    position_reviewer_model: str = "claude-opus-4-7"
    evening_analyst_model: str = "claude-opus-4-7"
    # Quarterly meta-reflector — strategic self-audit agent. Opus by default
    # because the input (deterministic digest) is dense and the output must
    # cite numbers precisely; a weaker model tends to vibe-reason.
    meta_reflector_model: str = "claude-opus-4-7"
    # Global fallback — used by any agent without an explicit override below.
    max_tokens: int
    # Per-agent overrides. Each agent emits a different output shape; the PM
    # writes 7-step reasoning + 20-35 target positions, while Macro emits a
    # single compact regime call. One-size-fits-all can silently truncate the
    # heavy ones when the global is tuned to the average. `None` inherits
    # `max_tokens`; set explicitly in settings.yaml to tune per agent.
    tech_analyst_max_tokens: int | None = None
    news_analyst_max_tokens: int | None = None
    macro_analyst_max_tokens: int | None = None
    earnings_analyst_max_tokens: int | None = None
    portfolio_manager_max_tokens: int | None = None
    risk_manager_max_tokens: int | None = None
    position_reviewer_max_tokens: int | None = None
    evening_analyst_max_tokens: int | None = None
    meta_reflector_max_tokens: int | None = None
    # Cross-provider failover model. When an agent's primary call fails
    # (retries exhausted, or non-retryably: quota, dead key, Claude refusal)
    # BaseAgent makes ONE call on this model. `fallback_model` is the global
    # default; `<agent>_fallback_model` overrides it. Unset everywhere =>
    # legacy: a non-Anthropic primary fails over to claude-opus-4-7, a Claude
    # primary has no failover. Its key is not required at load time — a
    # missing key just disables failover (logged), as before.
    fallback_model: str | None = None
    tech_analyst_fallback_model: str | None = None
    news_analyst_fallback_model: str | None = None
    macro_analyst_fallback_model: str | None = None
    earnings_analyst_fallback_model: str | None = None
    portfolio_manager_fallback_model: str | None = None
    risk_manager_fallback_model: str | None = None
    position_reviewer_fallback_model: str | None = None
    evening_analyst_fallback_model: str | None = None
    meta_reflector_fallback_model: str | None = None
    # Per-agent Anthropic effort (output_config.effort: low / medium / high /
    # xhigh / max). Opus 5.5 thinking can't be disabled, so effort is the
    # only depth/cost knob. `None` => env QUANT_AGENT_ANTHROPIC_EFFORT, else
    # `high` (BaseAgent._anthropic_effort). Ignored for OpenAI / DeepSeek.
    tech_analyst_effort: str | None = None
    news_analyst_effort: str | None = None
    macro_analyst_effort: str | None = None
    earnings_analyst_effort: str | None = None
    portfolio_manager_effort: str | None = None
    risk_manager_effort: str | None = None
    position_reviewer_effort: str | None = None
    evening_analyst_effort: str | None = None
    meta_reflector_effort: str | None = None

    @field_validator(
        "tech_analyst_effort",
        "news_analyst_effort",
        "macro_analyst_effort",
        "earnings_analyst_effort",
        "portfolio_manager_effort",
        "risk_manager_effort",
        "position_reviewer_effort",
        "evening_analyst_effort",
        "meta_reflector_effort",
    )
    @classmethod
    def _effort_level_valid(cls, v: str | None) -> str | None:
        # Fail fast at config load: a typo'd effort would otherwise be
        # silently ignored at call time (or 400 the call if sent raw).
        if v is None:
            return None
        level = str(v).strip().lower()
        if not level:
            return None
        if level not in _ANTHROPIC_EFFORT_LEVELS:
            raise ValueError(
                f"per-agent effort must be one of {'/'.join(_ANTHROPIC_EFFORT_LEVELS)} "
                f"(or null to inherit); got {v!r}"
            )
        return level

    @field_validator("max_tokens")
    @classmethod
    def _max_tokens_sane(cls, v: int) -> int:
        # A non-positive or trivially small max_tokens will fail at LLM-call
        # time with an opaque provider error. Fail fast at config load instead.
        if v < 512:
            raise ValueError(
                f"llm.max_tokens must be >= 512 for agent outputs; got {v}"
            )
        return v

    @field_validator(
        "tech_analyst_max_tokens",
        "news_analyst_max_tokens",
        "macro_analyst_max_tokens",
        "earnings_analyst_max_tokens",
        "portfolio_manager_max_tokens",
        "risk_manager_max_tokens",
        "position_reviewer_max_tokens",
        "evening_analyst_max_tokens",
        "meta_reflector_max_tokens",
    )
    @classmethod
    def _per_agent_max_tokens_sane(cls, v: int | None) -> int | None:
        # Same floor as the global — prevents a misconfigured override from
        # silently starving an agent. None means "inherit global".
        if v is None:
            return None
        if v < 512:
            raise ValueError(
                f"per-agent max_tokens override must be >= 512 (or null to "
                f"inherit global); got {v}"
            )
        return v

    def get_max_tokens(self, agent_name: str) -> int:
        """Return the max_tokens for `agent_name`, falling back to the global.

        `agent_name` is the logical agent name (e.g. "tech_analyst"). Returns
        the per-agent override when set, else `self.max_tokens`. Unknown
        agent names also fall back to the global.
        """
        override = getattr(self, f"{agent_name}_max_tokens", None)
        if override is not None:
            return override
        return self.max_tokens

    def get_fallback_model(self, agent_name: str) -> str | None:
        """Failover model for `agent_name`: the per-agent override, else the
        global `fallback_model`, else None (BaseAgent's legacy default)."""
        override = getattr(self, f"{agent_name}_fallback_model", None)
        return override or self.fallback_model or None

    def get_effort(self, agent_name: str) -> str | None:
        """Anthropic effort override for `agent_name` (llm.<agent>_effort),
        or None to let BaseAgent fall back to env / `high`."""
        return getattr(self, f"{agent_name}_effort", None) or None


class RiskConfig(BaseModel):
    max_position_pct: float = Field(gt=0, le=100)
    max_total_position_pct: float = Field(gt=0)
    max_daily_loss_pct: float = Field(gt=0, le=100)
    max_sector_pct: float = Field(gt=0, le=100)
    require_stop_loss: bool
    # Cash-only default. When False: no BUY may drive `cash` below zero, and
    # any session that starts with `cash < 0` must de-lever (SELL) before any
    # new BUY. When True: normal margin account behavior, risk engine only
    # enforces the exposure / sector / loss caps. Default False is the
    # conservative choice — margin leverage amplifies drawdowns and is not
    # the bot's intended mode unless explicitly opted in.
    allow_margin: bool = False


class CashSweepConfig(BaseModel):
    """Idle-cash sweep into a cash-like ETF (default BOXX).

    The sweep vehicle is treated as CASH-EQUIVALENT everywhere: excluded
    from every LLM-facing position view, excluded from risk-engine exposure
    math (its market value counts toward cash in the cash_only filter),
    exempt from stop-coverage audits (it deliberately carries no stop), and
    force_delever liquidates it FIRST. Deterministic and zero-LLM — the
    LLM never decides to park or unpark; the pipeline bookends do.
    """
    enabled: bool = False
    """Master switch. False = the sweeper is inert everywhere (no view
    filtering, no funding sells, no parking buys)."""

    symbol: str = "BOXX"
    """The parking vehicle. Must be cash-like (BOXX/SGOV/BIL); anything
    with real market beta breaks the cash-equivalence assumption that
    justifies every exemption listed above. BOXX accumulates in price;
    SGOV/BIL pay monthly distributions that Alpaca paper rarely credits."""

    legacy_symbols: list[str] = Field(default_factory=lambda: ["SGOV"])
    """Former parking vehicles. Still treated as rule-managed cash
    everywhere (hidden, fundable, stopless), sold first, and moved into
    `symbol` at the session bookends. Keep a retired symbol listed: it also
    keeps its history out of grading."""

    reserve_pct: float = Field(default=1.0, ge=0, le=20)
    """% of equity kept as raw cash (fees, slippage, partial fills).
    Excess above the reserve is parked."""

    min_order_usd: float = Field(default=500.0, ge=0)
    """Don't churn sub-$500 parking orders — spread + noise beat the
    few cents of yield."""

    @field_validator("symbol")
    @classmethod
    def _symbol_nonempty(cls, v: str) -> str:
        v = (v or "").strip().upper()
        if not v:
            raise ValueError("cash_sweep.symbol must be a non-empty ticker")
        return v

    @field_validator("legacy_symbols")
    @classmethod
    def _legacy_normalised(cls, v: list[str], info) -> list[str]:
        """Upper-case, de-duplicate, and drop the current vehicle — so a
        rollback of `symbol` can never sell what it has just bought."""
        syms = [(s or "").strip().upper() for s in v]
        return [s for s in dict.fromkeys(syms) if s and s != info.data.get("symbol")]


class CoreBetaConfig(BaseModel):
    """Regime-conditional core beta sleeve (see src/execution/core_beta.py).

    Fills `fraction(regime) × (deployment_target − single_name_pct)` with an
    index ETF, rule-managed at the session bookends, hidden from LLM views
    and credited as fundable cash (like the T-bill sweep), sold first to fund
    single-name BUYs. 2026-09-23: the book averaged 58% cash through a +15%
    SPY tape at beta 0.30; parking that cash in SPY would have added +7.6pp.
    """
    enabled: bool = False
    symbol: str = "SPY"
    """Broad-index ETF. Must NOT be a leveraged/inverse product."""
    target_deployment_pct: float = Field(default=75.0, ge=0, le=100)
    """Fallback total-deployment target when the macro snapshot carries no
    position_guidance.target_invested_pct."""
    regime_fraction: dict[str, float] = Field(default_factory=lambda: {
        "risk-on": 1.0, "neutral": 0.5, "transitional": 0.5, "risk-off": 0.0,
    })
    """Fraction of the deployment gap the sleeve holds per macro regime."""
    max_weight_pct: float = Field(default=60.0, ge=0, le=100)
    rebalance_band_pct: float = Field(default=7.5, ge=0, le=50)
    """No order while |target − current| is inside this band (no churn).
    7.5 > the 5pp quantum the macro LLM's target_invested_pct wobbles in."""
    min_order_usd: float = Field(default=500.0, ge=0)
    max_regime_age_days: int = Field(default=5, ge=1)
    """A macro snapshot older than this is 'unknown' → the sleeve holds."""
    drawdown_multiplier: float = Field(default=0.5, ge=0, le=1)
    """Target multiplier while `_compute_recent_performance` says in_drawdown."""

    @field_validator("symbol")
    @classmethod
    def _symbol_nonempty(cls, v: str) -> str:
        v = (v or "").strip().upper()
        if not v:
            raise ValueError("core_beta.symbol must be a non-empty ticker")
        return v


class ScheduleConfig(BaseModel):
    earnings_preprocess: str = "08:00"
    morning: str
    intra_check: str = "10:30"
    midday: str
    close: str = "15:30"
    evening: str


class TradingConfig(BaseModel):
    # Universe must be non-empty — empty list silently produces zero
    # data, zero analyses, zero trades for the whole session. Catch
    # at config load instead of letting it surface as a degraded
    # day with no obvious cause.
    universe: list[str] = Field(min_length=1)
    # Lookback for OHLCV bars feeding the technical indicators. Negative
    # or zero values used to load silently and fail downstream with
    # opaque pandas slicing errors. Floor at 1 (one day of bars is
    # the absolute minimum for any indicator).
    lookback_days: int = Field(ge=1)
    schedule: ScheduleConfig
    # Single-name BUY limit = max(entry, last trade) × (1 + pad), as a
    # FRACTION (0.0025 = 0.25%). Unpadded limits at the last trade sat a few
    # bps under the ask at the open and 42% of approved entries were
    # cancelled unfilled by the 15s protection wait (audit 2026-12 #7). The
    # 5% deviation guard still applies to the padded price.
    entry_limit_pad: float = Field(default=0.0025, ge=0, le=0.01)


class StorageConfig(BaseModel):
    db_path: str


class EvolutionConfig(BaseModel):
    """Quarterly meta-reflection prompt-evolution settings.

    `enabled=False` is the safe default — PR3 (the meta_reflector) writes
    reflection.json to disk but the editor never runs. Flip to True only
    after reviewing a quarter or two of reflection.json contents by hand.
    Every guard below is redundantly enforced in src/evolution/prompt_editor.py;
    this block makes them tunable per deployment.
    """
    enabled: bool = False
    """Master switch. PR4 default is False — the editor stays dormant
    until explicitly flipped. Flipping back to False does not retract
    already-applied learnings; use the retract path in the reflector."""

    auto_commit: bool = True
    """After successful prompt edits, `git add` + `git commit` each
    modified prompt file so `git revert <hash>` provides a one-shot
    rollback for a whole quarter's evolution. Only meaningful when
    `dry_run=False`."""

    dry_run: bool = True
    """Default True for safety. When True, `PromptEditor.apply_reflection`
    does NOT modify any prompt file — instead it writes the proposed
    edits to `data/evolution/{period}/proposed_edits.json` for human
    review. To actually apply a quarter's proposals, flip `dry_run` to
    False temporarily and re-run `python main.py --mode meta --force`,
    OR edit the prompt files by hand using the JSON as a reference.

    Reason this defaults True (audit H3 follow-up): meta-reflection
    auto-fires from evening on quarter-end (added in Round 2). A bad
    learning landing as an auto-commit is silently degrading — affects
    every decision until next quarter or until operator notices via git
    log. The 4 gates (FIFO cap / Jaccard dedup / prohibited-words regex
    / agent allowlist) catch obvious bad learnings but not subtle
    polarity-flipped polite proposals. Keep dry_run=True for the first
    2-3 quarters; once the proposals track operator's expectations,
    flip to False."""

    max_agents_per_cycle: int = 3
    """Hard cap — at most N agents get edited per quarterly run even if
    the meta-reflector proposes more. Schema cap on proposed_learnings
    is already 3; this is the second belt."""

    max_learnings_per_agent: int = 10
    """FIFO buffer per agent prompt. When an append would push past the
    cap, the oldest auto-added entry (by date-tag, not manual) is
    rolled off before the new one is appended."""

    max_learning_chars: int = 300
    """Upper bound per entry. Schema enforces ≥20 already; this is the
    ≤300 end. Prevents prompt bloat. MUST equal
    PromptLearning.learning_text max_length in src/models.py (and the
    "20-300 chars" rule in config/prompts/meta_reflector.md) — the editor
    belt and the schema must agree or a learning the schema accepts gets
    rejected by the editor (200→300 on 2026-09-06 after the 2026-Q2
    proposal was silently dropped; default synced 2026-09-22; test in
    tests/test_config.py pins them together)."""

    min_justification_chars: int = 40
    """Schema floor on PromptLearning.justification. Echoed here so a
    deployment can tighten it (the schema's 40 is the loosest allowed)."""

    jaccard_dedup_threshold: float = 0.6
    """Token-level Jaccard similarity against EACH existing entry in
    the target agent's Learnings section. If any pair exceeds this,
    the new entry is treated as a near-duplicate and rejected.
    0.6 tuned loose — catches paraphrases without rejecting legitimately
    similar-topic learnings written differently."""

    prohibited_words: list[str] = Field(
        default_factory=lambda: [
            "never", "always", "override", "ignore all",
            "must always", "must never",
        ],
    )
    """Case-insensitive word-boundary regex check on learning_text. These
    directly conflict with invariant wording in the core prompts (e.g.
    RM's 'ALWAYS require stop_loss'); letting an LLM append a 'never' rule
    can flip the hard discipline."""

    protected_agents: list[str] = Field(
        default_factory=lambda: ["risk_manager", "position_reviewer"],
    )
    """Agents whose prompts the editor MUST NOT touch. The Pydantic
    MetaReflectionAgentName literal already excludes these — this is
    the second belt at the editor layer."""


class AppConfig(BaseModel):
    api_keys: ApiKeysConfig
    alpaca: AlpacaConfig
    llm: LLMConfig
    risk: RiskConfig
    trading: TradingConfig
    storage: StorageConfig
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    # Optional section — a settings.yaml without it gets a disabled sweeper
    # (enabled=False default), so older configs keep working unchanged.
    cash_sweep: CashSweepConfig = Field(default_factory=CashSweepConfig)
    # Optional section — absent → disabled sleeve (enabled=False default).
    core_beta: CoreBetaConfig = Field(default_factory=CoreBetaConfig)

    @model_validator(mode="after")
    def _check_llm_provider_keys(self):
        openai_models = []
        anthropic_models = []
        deepseek_models = []

        for field_name, model_name in self.llm.model_dump().items():
            if not field_name.endswith("_model"):
                continue
            # Fallback models are optional and key-optional (see LLMConfig).
            if field_name.endswith("fallback_model"):
                continue
            # DeepSeek check FIRST: deepseek-* models don't match the OpenAI
            # prefixes, but bucketing by elimination ("anything not OpenAI is
            # Anthropic") would otherwise demand the wrong key for them.
            if _is_deepseek_model(model_name):
                deepseek_models.append(f"{field_name}={model_name}")
            elif _is_openai_model(model_name):
                openai_models.append(f"{field_name}={model_name}")
            else:
                anthropic_models.append(f"{field_name}={model_name}")

        if openai_models and not self.api_keys.openai:
            selected = ", ".join(openai_models)
            raise ValueError(
                f"OPENAI_API_KEY is required for selected OpenAI models: {selected}"
            )

        if deepseek_models and not self.api_keys.deepseek:
            selected = ", ".join(deepseek_models)
            raise ValueError(
                f"DEEPSEEK_API_KEY is required for selected DeepSeek models: {selected}"
            )

        if anthropic_models and not self.api_keys.anthropic:
            selected = ", ".join(anthropic_models)
            raise ValueError(
                f"ANTHROPIC_API_KEY is required for selected Anthropic models: {selected}"
            )

        return self


def _substitute_env_vars(value: str) -> str:
    """Replace ${VAR_NAME} with environment variable values."""
    def replacer(match):
        var_name = match.group(1)
        env_value = os.environ.get(var_name)
        if env_value is None:
            return ""  # Optional env vars resolve to empty string
        return env_value
    return re.sub(r"\$\{(\w+)\}", replacer, value)


def _walk_and_substitute(obj):
    """Recursively substitute env vars in all string values."""
    if isinstance(obj, str):
        return _substitute_env_vars(obj)
    if isinstance(obj, dict):
        return {k: _walk_and_substitute(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk_and_substitute(item) for item in obj]
    return obj


def load_config(path: Path) -> AppConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)
    substituted = _walk_and_substitute(raw)
    return AppConfig(**substituted)
