import logging
import math
import os
import re
import time
import uuid
from datetime import date
from functools import partial
from pathlib import Path
from src.trading_calendar import ET, et_now, et_today, session_date_key

# Earnings preprocess throughput knobs (2026-09-24). Budget = wall-clock after
# session start past which no NEW filing analysis is started (in-flight ones
# finish; each is bounded by the LLM timeout). 720s leaves ~8 min of the
# wrapper's 1200s kill for fetch + drains + in-flight completion.
_EARNINGS_BUDGET_DEFAULT_S = 720.0
_EARNINGS_WORKERS_DEFAULT = 3


def _earnings_budget_s() -> float:
    raw = os.environ.get("QUANT_AGENT_EARNINGS_BUDGET_S", "").strip()
    try:
        val = float(raw) if raw else _EARNINGS_BUDGET_DEFAULT_S
    except ValueError:
        val = _EARNINGS_BUDGET_DEFAULT_S
    return val if val > 0 else _EARNINGS_BUDGET_DEFAULT_S


def _earnings_workers() -> int:
    """Concurrent filing analyses. Clamped to the OpenAI semaphore: a worker
    above the semaphore passes the deadline check, then blocks on the
    semaphore and starts its LLM call AFTER the budget — the budget only
    bounds STARTS when workers ≤ semaphore."""
    from src.agents.base import _OPENAI_MAX_CONCURRENT
    raw = os.environ.get("QUANT_AGENT_EARNINGS_WORKERS", "").strip()
    try:
        val = int(raw) if raw else _EARNINGS_WORKERS_DEFAULT
    except ValueError:
        val = _EARNINGS_WORKERS_DEFAULT
    cap = max(1, int(_OPENAI_MAX_CONCURRENT))
    if val > cap:
        logger.info("earnings workers %d clamped to the LLM semaphore (%d)", val, cap)
    return max(1, min(val, cap))

from pydantic import ValidationError

from src.config import AppConfig, RiskConfig
from src.data.market import MarketDataProvider
from src.data.macro import MacroDataProvider
from src.data.news import NewsDataProvider
from src.data.news_store import NewsStore
from src.data.macro_store import MacroStore
from src.data.tech_store import TechStore
from src.agents.base import load_logged_json, load_logged_tech_analyses
from src.agents.tech_analyst import TechAnalystAgent
# Re-exported for backward-compat with tests that patch
# `src.pipeline.compute_indicators` (the name historically lived here).
from src.data.technical import compute_indicators  # noqa: F401
from src.agents.portfolio_manager import PortfolioManagerAgent
from src.agents.risk_manager import RiskManagerAgent
from src.agents.position_reviewer import PositionReviewerAgent
from src.agents.evening_analyst import EveningAnalystAgent
from src.agents.news_analyst import NewsAnalystAgent
from src.agents.macro_analyst import MacroAnalystAgent
from src.agents.earnings_analyst import EarningsAnalystAgent
from src.agents.meta_reflector import MetaReflectorAgent
from src.data.earnings import EarningsDataProvider
from src.risk.rules import RiskRuleEngine
from src.execution.broker import AlpacaBroker, _get_sector
from src.pipeline_context import PMFacts, RunContext, SessionType
from src.pipeline_stages import (
    DecisionStage,
    ExecutionStage,
    MorningResearchStage,
    RiskStage,
    _entry_limit_pad,
)
from src.portfolio_constructor import ConstructorConfig, PortfolioConstructor
from src.storage.db import Database, official_day_pnl
from src.util.entry_reasoning import split_entry_reasoning
from src.models import (
    NewsIntelligenceReport,
    PortfolioDecision,
    RiskVerdict,
    TargetPosition,
    TechAnalysisResult,
    TechnicalIndicators,
    TradeDecision,
)

logger = logging.getLogger(__name__)

# audit F1: a pending_protection_restores row written BEFORE the SELL is
# submitted carries this as sell_order_id — it means "protective stops
# were cancelled but the SELL was never confirmed at the broker" (crash
# in the cancel→submit→record window). The drain pass recognises it and
# restores coverage from the broker's CURRENT position rather than
# querying a SELL order that may not exist.
_WAL_SELL_SENTINEL = "__WAL_PENDING__"

# Tech pre-filter: a 5-session move this large is always worth a rating.
_PREFILTER_MOVE_5D = 0.08

HARD_BLOCK_RULES = {
    "max_daily_loss_pct",
    "max_total_position_pct",
    "max_position_pct",
    "require_stop_loss",
    "max_sector_pct",
    "cash_only",
}


# Hard-trigger keywords that authorise position_reviewer to REDUCE/SELL a
# symbol that was ALREADY trimmed earlier today. Anything in the LLM-emitted
# `reason` field that contains one of these substrings (case-insensitive)
# bypasses the same-day-trim discipline. The list is intentionally narrow
# — soft signals like "TARGET_BREACH" / "stretched" / "macro noise" must NOT
# be on it; those are exactly the recurring flags that mechanical
# double-application would re-trim on a second session.
_HARD_TRIGGER_KEYWORDS: tuple[str, ...] = (
    "thesis_invalid",
    "thesis invalid",
    "invalidation triggered",
    "high bearish",
    "high-conviction bearish",
    "high conviction bearish",
    "bearish earnings",
    "bearish filing",
    "earnings missed",
    "guidance cut",
    "daily loss",
    "daily-loss",
    "circuit breaker",
    "correlation breach",
    "correlation cluster breach",
    "stop hit",
    "stopped out",
    "broken thesis",
    "thesis broken",
)


def _reason_cites_hard_trigger(reason: str) -> bool:
    """True if the LLM's reason text contains a recognised hard-trigger
    phrase that authorises a same-day re-trim. Substring match (case-
    insensitive) — the LLM emits prose so we tolerate variation.
    """
    if not reason:
        return False
    lower = reason.lower()
    return any(kw in lower for kw in _HARD_TRIGGER_KEYWORDS)


def _valuation_signal_from(forward_pe: float | None) -> str:
    """Coarse valuation bucket from forward PE. Conservative thresholds:
    anything < 12 is cheap even for growth names; >= 25 is stretched for
    anything that isn't hyper-growth / secular-leader; 12-25 is fair.
    None → no_data (ETFs, newly-listed, yfinance gap). LLM reads this
    AND the raw PE/PS numbers so it can sector-adjust; the enum is the
    fast first cut that prevents obvious hype-chasing on stretched names.
    """
    if forward_pe is None:
        return "no_data"
    try:
        pe = float(forward_pe)
    except (TypeError, ValueError):
        return "no_data"
    if pe <= 0:
        # Negative / zero forward PE → loss-making; can't judge from PE
        # alone. Treat as no_data so the LLM reasons from other signals.
        return "no_data"
    if pe < 12:
        return "cheap"
    if pe >= 25:
        return "stretched"
    return "fair"


def _missed_ops_quality_metrics(
    bars: list, lookback_days: int
) -> tuple[float | None, float | None, float | None]:
    """Compute (avg_dollar_volume_20d_m, volume_confirmation_ratio,
    single_day_concentration_pct) from a list[OHLCV]-like. All three are
    independent — a symbol with only a few bars may return None for
    dollar-volume while still having a valid single-day concentration.

    Designed for the missed_opportunities digest: thin-liquidity top-
    mover symbols (dollar_vol < $5M) and single-day-gap rallies
    (concentration > 70%) shouldn't dominate the evening LLM's attention.

    Returns (None, None, None) when bars is empty or malformed.
    """
    if not bars or len(bars) < 2:
        return None, None, None

    # Isolate trailing 20 bars for the 20-day volume stats. Insufficient
    # history → None for that metric only.
    trailing_20 = bars[-20:] if len(bars) >= 20 else bars
    avg_dvol_m: float | None = None
    vol_conf_ratio: float | None = None
    try:
        dollar_vols: list[float] = []
        for b in trailing_20:
            close_attr = getattr(b, "close", None)
            vol_attr = getattr(b, "volume", None)
            # Strict type check — production OHLCV carries int/float, but
            # MagicMock objects in tests respond to float() with 1.0 via
            # __float__, which would smuggle phantom volume into the
            # dollar-vol math. Require real numerics.
            if not isinstance(close_attr, (int, float)):
                continue
            if not isinstance(vol_attr, (int, float)):
                continue
            close = float(close_attr)
            vol = float(vol_attr)
            if close > 0 and vol > 0:
                dollar_vols.append(close * vol)
        if len(dollar_vols) >= 5:
            avg_dvol = sum(dollar_vols) / len(dollar_vols)
            avg_dvol_m = round(avg_dvol / 1_000_000, 2)
            # Today's dollar volume vs the average. >1.5 = buyers showed up.
            if dollar_vols and avg_dvol > 0:
                today_dvol = dollar_vols[-1]
                vol_conf_ratio = round(today_dvol / avg_dvol, 2)
    except (TypeError, ValueError, AttributeError):
        avg_dvol_m = None
        vol_conf_ratio = None

    # Single-day concentration — what fraction of the window's total return
    # came from the biggest single day? > 70% = gap-up day (event/squeeze);
    # < 50% = distributed (trend). Needs ≥ 3 bars in the window to be
    # meaningful (2 bars = one daily return = always 100%).
    window = (bars[-(lookback_days + 1):]
              if len(bars) > lookback_days else bars)
    single_day_conc: float | None = None
    try:
        if len(window) >= 3:
            daily_returns: list[float] = []
            for prev, cur in zip(window[:-1], window[1:]):
                pc_attr = getattr(prev, "close", None)
                cc_attr = getattr(cur, "close", None)
                if not (isinstance(pc_attr, (int, float))
                        and isinstance(cc_attr, (int, float))):
                    continue
                pc = float(pc_attr)
                cc = float(cc_attr)
                if pc > 0:
                    daily_returns.append((cc - pc) / pc * 100.0)
            if daily_returns:
                total = sum(daily_returns)
                max_abs = max((abs(r) for r in daily_returns), default=0.0)
                # Use absolute totals to avoid sign flips when the window
                # has both up and down days.
                if abs(total) > 0.01:
                    # Percentage of the biggest-day move against total
                    # directional move. Cap at 200 — biggest-day move can
                    # exceed total when subsequent days partially reverse.
                    conc = min(max_abs / abs(total) * 100.0, 200.0)
                    single_day_conc = round(conc, 1)
    except (TypeError, ValueError, AttributeError):
        single_day_conc = None

    return avg_dvol_m, vol_conf_ratio, single_day_conc


class TradingPipeline:
    def __init__(self, config: AppConfig):
        self.config = config
        self.market = MarketDataProvider()
        self.macro = MacroDataProvider(api_key=config.api_keys.fred)

        def _key_for(model: str) -> str:
            """Return the right API key based on model name."""
            from src.agents.base import _is_deepseek_model, _is_openai_model
            if _is_deepseek_model(model):
                return config.api_keys.deepseek
            if _is_openai_model(model):
                return config.api_keys.openai
            return config.api_keys.anthropic

        def _fallback_kwargs(agent: str) -> dict:
            """Failover model + the key for ITS provider (not the primary's)."""
            model = config.llm.get_fallback_model(agent)
            if model is None:
                # Legacy default target (claude-opus-4-7) is an Anthropic model.
                return {"fallback_api_key": config.api_keys.anthropic}
            return {"fallback_model": model, "fallback_api_key": _key_for(model)}

        self.tech_analyst = TechAnalystAgent(
            api_key=_key_for(config.llm.tech_analyst_model),
            model=config.llm.tech_analyst_model,
            max_tokens=config.llm.get_max_tokens("tech_analyst"),
            effort=config.llm.get_effort("tech_analyst"),
            **_fallback_kwargs("tech_analyst"),
        )
        self.portfolio_manager = PortfolioManagerAgent(
            api_key=_key_for(config.llm.portfolio_manager_model),
            model=config.llm.portfolio_manager_model,
            max_tokens=config.llm.get_max_tokens("portfolio_manager"),
            effort=config.llm.get_effort("portfolio_manager"),
            **_fallback_kwargs("portfolio_manager"),
        )
        self.risk_manager = RiskManagerAgent(
            api_key=_key_for(config.llm.risk_manager_model),
            model=config.llm.risk_manager_model,
            max_tokens=config.llm.get_max_tokens("risk_manager"),
            effort=config.llm.get_effort("risk_manager"),
            **_fallback_kwargs("risk_manager"),
        )
        self.risk_engine = RiskRuleEngine(RiskConfig(
            max_position_pct=config.risk.max_position_pct,
            max_total_position_pct=config.risk.max_total_position_pct,
            max_daily_loss_pct=config.risk.max_daily_loss_pct,
            max_sector_pct=config.risk.max_sector_pct,
            require_stop_loss=config.risk.require_stop_loss,
            # Codex r11 P2: previously omitted, defaulting to False even
            # when settings.yaml said True. Prompts + force_delever read
            # config.risk.allow_margin directly, so the agent saw "margin
            # OK" while the deterministic engine still applied cash_only.
            # Result: a user opting in to margin had their BUYs blocked
            # by a hard rule the agent didn't know was active.
            allow_margin=config.risk.allow_margin,
        ))
        self.position_reviewer = PositionReviewerAgent(
            api_key=_key_for(config.llm.position_reviewer_model),
            model=config.llm.position_reviewer_model,
            max_tokens=config.llm.get_max_tokens("position_reviewer"),
            effort=config.llm.get_effort("position_reviewer"),
            **_fallback_kwargs("position_reviewer"),
        )
        self.evening_analyst = EveningAnalystAgent(
            api_key=_key_for(config.llm.evening_analyst_model),
            model=config.llm.evening_analyst_model,
            max_tokens=config.llm.get_max_tokens("evening_analyst"),
            effort=config.llm.get_effort("evening_analyst"),
            **_fallback_kwargs("evening_analyst"),
        )
        self.news_analyst = NewsAnalystAgent(
            api_key=_key_for(config.llm.news_analyst_model),
            model=config.llm.news_analyst_model,
            max_tokens=config.llm.get_max_tokens("news_analyst"),
            effort=config.llm.get_effort("news_analyst"),
            **_fallback_kwargs("news_analyst"),
        )
        self.macro_analyst = MacroAnalystAgent(
            api_key=_key_for(config.llm.macro_analyst_model),
            model=config.llm.macro_analyst_model,
            max_tokens=config.llm.get_max_tokens("macro_analyst"),
            effort=config.llm.get_effort("macro_analyst"),
            **_fallback_kwargs("macro_analyst"),
        )
        self.news_provider = NewsDataProvider(
            alpaca_api_key=config.api_keys.alpaca_key,
            alpaca_secret_key=config.api_keys.alpaca_secret,
        )
        self.news_store = NewsStore()
        self.macro_store = MacroStore()
        self.tech_store = TechStore()
        self.earnings_analyst = EarningsAnalystAgent(
            api_key=_key_for(config.llm.earnings_analyst_model),
            model=config.llm.earnings_analyst_model,
            max_tokens=config.llm.get_max_tokens("earnings_analyst"),
            effort=config.llm.get_effort("earnings_analyst"),
            **_fallback_kwargs("earnings_analyst"),
        )
        self.meta_reflector = MetaReflectorAgent(
            api_key=_key_for(config.llm.meta_reflector_model),
            model=config.llm.meta_reflector_model,
            max_tokens=config.llm.get_max_tokens("meta_reflector"),
            effort=config.llm.get_effort("meta_reflector"),
            **_fallback_kwargs("meta_reflector"),
        )
        self.earnings_provider = EarningsDataProvider()
        self.broker = AlpacaBroker(
            api_key=config.api_keys.alpaca_key,
            secret_key=config.api_keys.alpaca_secret,
            paper=config.alpaca.paper,
        )
        # Wire the broker as yfinance's fallback so a yfinance outage doesn't
        # blackout the technical analyst. Alpaca's daily bars cover the same
        # universe we trade on, so fallback coverage is effectively 100%.
        # Adjusted, because yfinance's bars are: raw ones would put a split or
        # dividend step into the moving averages and ATR.
        self.market.set_fallback_bars(partial(self.broker.get_bars, adjusted=True))
        self.market.set_previous_session_fn(self.broker.previous_trading_day)
        self.db = Database(config.storage.db_path)
        self.db.initialize()
        # Deterministic Target → Orders translator. Phase 2 of the architecture:
        # the LLM (PM) emits TargetPositions (intent); the constructor does the
        # math that turns intent into concrete TradeDecision orders.
        # The constructor mirrors ExecutionStage's entry pad so the R/R it
        # shows the RM is computed at the same padded price execution gates on.
        self.portfolio_constructor = PortfolioConstructor(
            ConstructorConfig(entry_limit_pad=_entry_limit_pad(self)),
        )
        # Phase 4 #1: morning research stage — parallel macro/news/tech/earnings
        # fan-out extracted from the inline nested-function block.
        self.morning_research_stage = MorningResearchStage(
            config=config, db=self.db,
            market=self.market, macro=self.macro,
            news_provider=self.news_provider, news_store=self.news_store,
            macro_store=self.macro_store, tech_store=self.tech_store,
            earnings_provider=self.earnings_provider,
            macro_analyst=self.macro_analyst,
            news_analyst=self.news_analyst,
            tech_analyst=self.tech_analyst,
            earnings_analyst=self.earnings_analyst,
            has_actionable_signal_fn=self._has_actionable_signal_fn,
            run_news_update_fn=self._run_news_update,
            load_earnings_analyses_fn=self._load_earnings_analyses,
        )
        # Downstream stages for run_morning: decision → risk → execution.
        # They take a `pipeline` reference so they can reuse the 15+ memory /
        # filter / sizing helpers that still live on TradingPipeline. Those
        # helpers are the next extraction boundary — see pipeline_stages.py
        # header for the rationale.
        self.decision_stage = DecisionStage(pipeline=self)
        self.risk_stage = RiskStage(pipeline=self)
        self.execution_stage = ExecutionStage(pipeline=self)
        # Idle-cash sweeper (SGOV parking). All consumers access it through
        # self._sweeper() so tests that build the pipeline via __new__ (no
        # __init__) degrade to a disabled sweeper instead of AttributeError.
        from src.execution.cash_sweep import CashSweeper
        self.cash_sweeper = CashSweeper(pipeline=self)
        # Regime-conditional core beta sleeve (SPY) — same access pattern.
        from src.execution.core_beta import CoreBetaSleeve
        self.core_beta_sleeve = CoreBetaSleeve(pipeline=self)

    def _core_beta(self):
        """The core beta sleeve, or None when absent/disabled (see _sweeper)."""
        from src.execution.core_beta import CoreBetaSleeve
        sleeve = getattr(self, "core_beta_sleeve", None)
        if not isinstance(sleeve, CoreBetaSleeve):
            return None
        try:
            return sleeve if sleeve.enabled() else None
        except Exception:  # noqa: BLE001
            return None

    def _run_session_bookends(self, ctx: RunContext, *, context: str) -> list[dict]:
        """Core beta rebalance, THEN T-bill park (the sleeve gets first call on
        idle cash). Every path that ends a decision cycle — orders executed,
        PM proposed nothing, RM rejected — runs this; a quiet PM day is
        exactly when the sleeve matters (review 2026-09-23)."""
        orders = list(self._rebalance_core_beta(ctx, context=context))
        sweeper = self._sweeper()
        if sweeper is not None:
            try:
                sweep_order = sweeper.park_excess(ctx)
                if sweep_order:
                    orders.append(sweep_order)
            except Exception as e:  # noqa: BLE001
                logger.warning("cash sweep: park_excess failed (non-fatal): %s", e)
        if context == "morning":
            orders.extend(self._half_day_ex_dividends(ctx.run_id))
        return orders

    def _half_day_ex_dividends(self, run_id: str) -> list[dict]:
        """Ex-dividend stop shift for early-close days, run by the morning.

        The shift normally runs at midday/close, but on a half day (13:00
        close) both of those return early_close, so an ex-date on the next
        session would go unadjusted. Runs at the END of the morning, on fresh
        broker positions, so names bought today are covered too. No-op on
        full days and when the close is unknown. Never fails the morning."""
        close = self._session_close_or_none()
        if close is None or close.astimezone(ET).hour >= 16:
            return []
        vehicles = {getattr(v, "symbol", None)
                    for v in (self._sweeper(), self._core_beta()) if v is not None}
        try:
            positions = [p for p in self.broker.get_positions()
                         if p.symbol not in vehicles]
            return list(self._handle_ex_dividends(positions, run_id))
        except Exception as e:  # noqa: BLE001
            logger.warning("half-day ex-div adjustment failed (non-fatal): %s", e)
            return []

    def _rebalance_core_beta(self, ctx: RunContext, *, context: str) -> list[dict]:
        """Bookend hook: move the core beta sleeve toward its regime target.
        Non-fatal by construction — a sleeve failure never fails a session."""
        core = self._core_beta()
        if core is None:
            return []
        try:
            orders = core.rebalance(ctx)
        except Exception as e:  # noqa: BLE001
            logger.warning("core beta: rebalance failed at %s bookend (non-fatal): %s", context, e)
            return []
        if orders:
            logger.info("core beta (%s): %d order(s) — %s", context, len(orders),
                        ", ".join(f"{o.get('action')} {o.get('symbol')}" for o in orders))
        return orders

    def _sweeper(self):
        """The cash sweeper, or None when absent/disabled.

        getattr-guarded because ~58 tests build TradingPipeline via
        __new__() without __init__ — for them (and for enabled=False
        configs) every sweep hook must be a structural no-op.
        """
        from src.execution.cash_sweep import CashSweeper
        sweeper = getattr(self, "cash_sweeper", None)
        if not isinstance(sweeper, CashSweeper):
            return None
        try:
            return sweeper if sweeper.enabled() else None
        except Exception:  # noqa: BLE001 — a broken config must not take down a session
            return None

    @staticmethod
    def _format_qty(qty: float) -> str:
        if float(qty).is_integer():
            return str(int(qty))
        return f"{qty:.6f}".rstrip("0").rstrip(".")

    @staticmethod
    def _full_sell_qty(position_qty: float) -> float | None:
        if position_qty <= 0:
            return None
        return float(position_qty)

    @staticmethod
    def _reduce_sell_qty(position_qty: float) -> float | None:
        if position_qty <= 0:
            return None
        if float(position_qty).is_integer():
            return max(1.0, float(int(position_qty) // 2))
        return float(position_qty) / 2

    @staticmethod
    def _trade_executed_or_pending(trade: dict) -> bool:
        """True when a trade either executed or is still an open live attempt.

        Used for idempotence checks on system-generated orders like
        TAKE_PROFIT: a pending submitted trim should block a duplicate order,
        but a canceled/rejected/expired zero-fill should not.
        """
        status = str(trade.get("fill_status") or "").lower()
        if not status:
            return True
        if status in {"submitted", "filled"}:
            return True
        try:
            return float(trade.get("fill_qty") or 0) > 0
        except (TypeError, ValueError):
            return False

    def _filter_supported_symbols(
        self,
        decisions: list[TradeDecision],
        analyses: list[TechAnalysisResult],
        positions,
    ) -> tuple[list[TradeDecision], list[str]]:
        universe = {symbol.strip().upper() for symbol in self.config.trading.universe}
        analyzed_symbols = {analysis.symbol.strip().upper() for analysis in analyses}
        held_symbols = {position.symbol.strip().upper() for position in positions}

        allowed_decisions: list[TradeDecision] = []
        blocked_reasons: list[str] = []

        for decision in decisions:
            symbol = decision.symbol.strip().upper()

            if decision.action == "BUY":
                if symbol not in universe:
                    blocked_reasons.append(
                        f"{symbol} is outside configured universe and cannot be bought"
                    )
                    continue
                if symbol not in analyzed_symbols:
                    blocked_reasons.append(
                        f"{symbol} has no supporting analyst output in this run and cannot be bought"
                    )
                    continue
            elif decision.action == "SELL" and symbol not in held_symbols:
                blocked_reasons.append(
                    f"{symbol} is not an existing holding and cannot be sold"
                )
                continue

            allowed_decisions.append(decision)

        return allowed_decisions, blocked_reasons

    def _filter_hard_risk_decisions(
        self,
        decisions: list[TradeDecision],
        positions,
        total_value: float,
        daily_pnl: float,
        baseline: float | None = None,
        macro_target_invested_pct: float | None = None,
        correlation_matrix: dict[str, dict[str, float]] | None = None,
        cash: float | None = None,
    ) -> tuple[list[TradeDecision], list, list[str]]:
        allowed_decisions: list[TradeDecision] = []
        remaining_violations = []
        blocked_reasons: list[str] = []
        pending_investment = 0.0
        pending_sector_investment: dict[str, float] = {}
        pending_symbol_investment: dict[str, float] = {}
        pending_cash_outflow = 0.0

        # Cash-sweep view: the parked T-bill vehicle is cash-equivalent —
        # exclude it from the position list (net-exposure / cluster math must
        # not count parked cash as market exposure) and credit its market
        # value to the cash budget (ExecutionStage liquidates it before BUYs
        # submit, mirroring how SELL proceeds are pre-credited below).
        sweeper = self._sweeper()
        if sweeper is not None:
            positions, parked = sweeper.split_positions(positions)
            if parked is not None and cash is not None:
                mv = parked.market_value
                if isinstance(mv, (int, float)) and math.isfinite(mv) and mv > 0:
                    cash = cash + mv
        # Core beta sleeve: same contract — hidden from exposure math (its
        # target falls by regime fraction × 1pp per pp of single names
        # deployed) and credited as FUNDABLE cash
        # (ExecutionStage sells it, after the T-bills, before BUYs submit).
        core = self._core_beta()
        if core is not None:
            positions, core_pos = core.split_positions(positions)
            if core_pos is not None and cash is not None:
                cash = cash + core.core_value([core_pos])

        # Pre-pass: sum the cash SELLs in this session will return. The
        # execution stage always runs SELLs before BUYs and waits for fills,
        # so by the time a BUY submits, `cash + sell_proceeds` is available.
        # Without this the cash-only rule would block legitimate SELL→BUY
        # rotations that never actually draw on margin.
        sell_proceeds = 0.0
        if cash is not None:
            for d in decisions:
                if d.action != "SELL":
                    continue
                held = next((p for p in positions if p.symbol == d.symbol), None)
                if held is None or held.qty <= 0:
                    continue
                # CLAUDE.md convention: allocation_pct=0 means SKIP (not full sell).
                # Execution stage skips the order; filter must match or we'd
                # credit phantom SELL proceeds to the BUY cash budget, allowing
                # a BUY that actually draws margin at execution time.
                if d.allocation_pct <= 0:
                    continue
                # Alpaca occasionally returns NaN market_value during market-open
                # glitches or for assets with missing prices. Without this guard
                # `sell_proceeds += NaN * frac` poisons effective_cash to NaN,
                # which silently passes every subsequent BUY hard-rule check
                # (`NaN > limit` is False in Python comparisons). Skip the
                # SELL from the pre-sum — its proceeds aren't safely
                # knowable, so the BUY cash budget shouldn't pre-credit them.
                if not math.isfinite(held.market_value):
                    logger.warning(
                        "SELL pre-sum: skipping %s — broker returned non-finite "
                        "market_value=%s; cash budget will be conservative",
                        d.symbol, held.market_value,
                    )
                    continue
                # Mirror ExecutionStage's exact share rounding so the cash
                # budget credits the proceeds the SELL will *actually* realize.
                # ExecutionStage (pipeline_stages.py) rounds a partial alloc to
                # whole shares for integer-qty positions via
                # `max(1.0, int(qty*frac))`, then promotes to a full sell when
                # the rounded qty meets/exceeds the position. The naive
                # `market_value * (alloc/100)` diverges from that both ways:
                #   - under-credits (e.g. 40% of a 1-share lot rounds UP to a
                #     full sell → 100% proceeds) → false-blocks a legit BUY;
                #   - over-credits (e.g. 99% of a 10-share lot rounds DOWN to 9
                #     shares = 90% proceeds) → phantom cash a BUY could borrow.
                # Crediting `eff_qty / held.qty` closes both gaps.
                if d.allocation_pct >= 100:
                    proceeds_frac = 1.0
                else:
                    eff_qty = held.qty * (d.allocation_pct / 100.0)
                    if float(held.qty).is_integer():
                        eff_qty = max(1.0, float(int(eff_qty)))
                    if eff_qty >= held.qty:
                        eff_qty = held.qty  # rounds up to a full exit
                    proceeds_frac = eff_qty / held.qty if held.qty > 0 else 0.0
                sell_proceeds += held.market_value * proceeds_frac
        effective_cash = None if cash is None else cash + sell_proceeds

        for decision in decisions:
            if decision.action != "BUY":
                allowed_decisions.append(decision)
                continue

            violations = self.risk_engine.check(
                decision=decision,
                positions=positions,
                total_value=total_value,
                daily_pnl=daily_pnl,
                pending_investment=pending_investment,
                pending_sector_investment=pending_sector_investment,
                pending_symbol_investment=pending_symbol_investment,
                baseline=baseline,
                correlation_matrix=correlation_matrix,
                cash=effective_cash,
                pending_cash_outflow=pending_cash_outflow,
            )
            hard_violations = [v for v in violations if v.rule in HARD_BLOCK_RULES]
            if hard_violations:
                messages = [v.message for v in hard_violations]
                blocked_reasons.extend(messages)
                logger.warning("Hard risk block for BUY %s: %s", decision.symbol, "; ".join(messages))
                continue

            remaining_violations.extend(violations)
            allowed_decisions.append(decision)

            from src.risk.rules import _effective_multiplier, _gross_multiplier
            raw_investment = total_value * (decision.allocation_pct / 100)
            # Total exposure accumulates SIGNED contribution (hedges net out).
            # Sector exposure accumulates GROSS (direction-agnostic magnitude).
            signed_investment = raw_investment * _effective_multiplier(decision.symbol)
            gross_investment = raw_investment * _gross_multiplier(decision.symbol)
            pending_investment += signed_investment
            # Cash outflow is raw $ notional — leverage/direction don't change
            # the brokerage cash the BUY consumes. Inverse/leveraged ETFs still
            # cost their sticker price in cash.
            pending_cash_outflow += raw_investment
            pending_symbol_investment[decision.symbol] = (
                pending_symbol_investment.get(decision.symbol, 0.0) + raw_investment
            )
            sector = _get_sector(decision.symbol)
            if sector and sector != "Unknown":
                pending_sector_investment[sector] = pending_sector_investment.get(sector, 0.0) + gross_investment

        # Advisory check: projected net exposure vs macro's target_invested_pct.
        # Does NOT block trades; emits a non-hard violation so RiskManager sees it
        # and can either scale_all_buys or override with a reasoning.
        if macro_target_invested_pct is not None and total_value > 0:
            from src.risk.rules import _effective_multiplier, RiskViolation
            existing_net = sum(p.market_value * _effective_multiplier(p.symbol) for p in positions)
            projected_invested_pct = abs(existing_net + pending_investment) / total_value * 100
            deviation = projected_invested_pct - macro_target_invested_pct
            if abs(deviation) > 15:
                # RC3: direction matters. The old symmetric message told RM
                # to "consider scale_all_buys" for BOTH directions — for an
                # UNDER-deployed book that advice compounds the exact drag
                # it should be correcting (three months of 39% invested vs
                # a 72-75% target).
                if deviation < 0:
                    guidance = (
                        "advisory — book is UNDER macro's target; do NOT "
                        "scale down the remaining BUYs for this reason. If "
                        "cutting anything, name a risk specific to the trade, "
                        "not the gap."
                    )
                else:
                    guidance = "advisory — RM should consider scale_all_buys"
                remaining_violations.append(RiskViolation(
                    rule="macro_exposure_deviation",
                    message=(
                        f"Projected net exposure {projected_invested_pct:.0f}% deviates "
                        f"from Macro target {macro_target_invested_pct:.0f}% by {deviation:+.0f}pp "
                        f"({guidance})"
                    ),
                    value=projected_invested_pct,
                    limit=macro_target_invested_pct,
                ))

        return allowed_decisions, remaining_violations, blocked_reasons

    _FIELD_ALIASES = {
        "target": "take_profit",
        "tp": "take_profit",
        "stop": "stop_loss",
        "sl": "stop_loss",
        "price": "entry_price",
        "alloc": "allocation_pct",
    }

    def _apply_risk_modifications(self, decisions: list[TradeDecision], modifications) -> list[TradeDecision]:
        """Apply RM-proposed field modifications to decisions.

        When a mod fails Pydantic validation, the decision is **dropped** rather
        than left at its original (un-tightened) value. RM's job is to be more
        protective; if their proposed change can't be applied, we cannot assume
        the un-modified decision is safe — the safest invariant is "RM tried to
        change this, we couldn't, so don't execute it". Previously a break left
        the original decision in place, silently dropping RM's protective intent.
        """
        updated_decisions: list[TradeDecision | None] = list(decisions)
        modifiable_fields = {"allocation_pct", "entry_price", "stop_loss", "take_profit"}

        for mod in modifications:
            field = self._FIELD_ALIASES.get(mod.field, mod.field)
            if field != mod.field:
                logger.info("Risk mod field alias: '%s' -> '%s'", mod.field, field)
                mod = type(mod)(**{**mod.model_dump(), "field": field})
            if mod.field not in modifiable_fields:
                logger.warning("Risk mod ignored: unknown field '%s'", mod.field)
                continue

            for idx, decision in enumerate(updated_decisions):
                if decision is None or decision.symbol != mod.symbol:
                    continue

                candidate = decision.model_dump()
                candidate[mod.field] = mod.new_value
                try:
                    updated_decision = TradeDecision(**candidate)
                except ValidationError as exc:
                    logger.warning(
                        "Risk mod rejected for %s.%s %.4f -> %.4f: %s — "
                        "DROPPING decision (RM intended a protection we cannot apply)",
                        mod.symbol, mod.field, mod.original_value, mod.new_value, exc,
                    )
                    updated_decisions[idx] = None
                    break

                logger.info(
                    "Risk mod applied: %s.%s %.4f -> %.4f (%s)",
                    mod.symbol, mod.field, mod.original_value, mod.new_value, mod.reason,
                )
                updated_decisions[idx] = updated_decision
                break
            else:
                logger.warning("Risk mod ignored: no matching decision for '%s'", mod.symbol)

        return [d for d in updated_decisions if d is not None]

    @staticmethod
    def _has_actionable_signal_fn(indicators, symbol: str, bars, positions) -> bool:
        """Pre-filter: only send symbols with interesting signals to the LLM.

        Lifted from a nested function in run_morning so MorningResearchStage
        can inject it as a dependency. Takes positions explicitly rather than
        closing over an outer scope.
        """
        held_symbols = {p.symbol for p in positions}
        if symbol in held_symbols:
            return True
        if not isinstance(indicators, TechnicalIndicators):
            return True  # can't filter unknown types, pass through
        if indicators.rsi_14 is not None and (indicators.rsi_14 < 35 or indicators.rsi_14 > 65):
            return True
        if indicators.bb_upper and indicators.bb_lower and bars:
            last_close = bars[-1].close
            band_width = indicators.bb_upper - indicators.bb_lower
            if band_width > 0:
                # One-sided: a close beyond the band is a stronger signal than
                # one near it. abs() used to drop breakouts (MRVL 2026-12-18).
                if last_close >= indicators.bb_upper - 0.1 * band_width:
                    return True
                if last_close <= indicators.bb_lower + 0.1 * band_width:
                    return True
        if bars and len(bars) >= 6 and bars[-6].close > 0:
            move_5d = bars[-1].close / bars[-6].close - 1
            if abs(move_5d) >= _PREFILTER_MOVE_5D:
                return True
        if indicators.macd_hist is not None:
            if indicators.atr_14 and indicators.atr_14 > 0:
                if abs(indicators.macd_hist) < 0.2 * indicators.atr_14:
                    return True
            elif indicators.ma_20 and indicators.ma_20 > 0:
                if abs(indicators.macd_hist) / indicators.ma_20 < 0.003:
                    return True
        if indicators.volume_change_pct is not None and abs(indicators.volume_change_pct) > 50:
            return True
        if indicators.ma_20 and indicators.ma_50:
            spread = abs(indicators.ma_20 - indicators.ma_50)
            if indicators.atr_14 and indicators.atr_14 > 0:
                if spread < 0.5 * indicators.atr_14:
                    return True
            else:
                if spread / indicators.ma_50 < 0.02:
                    return True
        return False

    # Statuses Alpaca uses for terminal/non-terminal orders. Kept as a
    # class attribute so tests can introspect the exact set the
    # finalizer treats as "done".
    _TERMINAL_ORDER_STATUSES = {
        "filled", "canceled", "cancelled", "expired", "rejected",
        "done_for_day", "replaced",
    }

    def _current_position_qty_for_finalize(self, symbol: str) -> float | None:
        """Re-read broker position for finalize residual / restore math.

        intra_check is exempt from the cross-mode session lock, so an
        EMERGENCY_SELL on the same symbol can reduce position between
        when this SELL submitted and when this finalize runs. The cached
        ``position_qty_before_sell`` no longer reflects reality —
        ``position_qty_before_sell - my_fill_qty`` over-states residual
        and the resulting reprotect / restore would submit for more
        shares than exist (broker rejects on insufficient qty, finalize
        bails, drain persists a row, drain replays same wrong math,
        row stays stuck forever).

        Returns:
            >0 — broker reports this many shares held now
            0  — symbol no longer held (concurrent path fully exited)
            None — could not determine (broker error, mocked test path)
        """
        try:
            positions = self.broker.get_positions()
        except Exception as exc:
            logger.warning(
                "get_positions failed during finalize for %s: %s — "
                "falling back to cached residual math",
                symbol, exc,
            )
            return None
        if not isinstance(positions, list):
            return None
        for p in positions:
            sym = getattr(p, "symbol", None)
            if sym == symbol:
                qty = getattr(p, "qty", None)
                if qty is None:
                    return None
                try:
                    return float(qty)
                except (TypeError, ValueError):
                    return None
        return 0.0

    def _reconcile_stop_coverage(self) -> list[dict]:
        """Broker-truth stop-coverage audit, independent of the WAL queue.

        At session entry, enumerate held LONG positions and compare each one's
        held qty against the qty actually covered by open protective SELL-stops
        at the broker. Flag (log + return) any long whose covered qty is
        materially below its held qty.

        Why this exists (design review's strongest finding): the whole
        naked-protection guarantee otherwise rests on some code path having
        successfully persisted a WAL recovery row. A position that goes naked
        WITHOUT a row — a best-effort persist that silently failed, a manual
        broker action, a future SELL path that skips a step — is never
        re-detected, because the WAL is a log of INTENDED operations, not an
        audit of ACTUAL broker coverage. This reconciler closes that gap by
        reading broker truth directly.

        Read-only and best-effort: it lists positions + open stops and logs
        gaps; it does NOT auto-submit a replacement stop (the original
        protective level is unknown for a position with no live stop, and
        picking one is a policy decision). Symbols already queued for WAL
        recovery are skipped — the drain owns them. Returns the list of
        under-covered ``{symbol, held_qty, covered_qty}`` for the caller to
        surface to the operator.
        """
        try:
            positions = self.broker.get_positions()
        except Exception as exc:  # noqa: BLE001
            logger.warning("coverage reconcile: get_positions failed: %s", exc)
            return []
        if not isinstance(positions, list):
            return []
        try:
            pending_syms = {
                r.get("symbol") for r in self.db.get_pending_protection_restores()
            }
        except Exception:  # noqa: BLE001
            pending_syms = set()

        gaps: list[dict] = []
        longs_checked = 0
        sweeper = self._sweeper()
        sweep_symbol = sweeper.symbol if sweeper is not None else None
        core = self._core_beta()
        core_symbol = core.symbol if core is not None else None
        for p in positions:
            symbol = getattr(p, "symbol", None)
            try:
                qty = float(getattr(p, "qty", 0) or 0)
            except (TypeError, ValueError):
                continue
            # Longs only — a SELL-stop can't protect a short, and inverse-ETF
            # hedges have their own handling. Skip symbols the drain already owns.
            if not symbol or qty <= 0 or symbol in pending_syms:
                continue
            # The cash-sweep vehicle is deliberately stopless (cash-equivalent;
            # see src/execution/cash_sweep.py) — flagging it every session
            # would train the operator to ignore the 🔴 banner.
            if sweep_symbol is not None and symbol == sweep_symbol:
                continue
            # The core beta sleeve is rule-managed index beta: the regime
            # gate + daily-loss breaker are its exits, not a per-position stop.
            if core_symbol is not None and symbol == core_symbol:
                continue
            longs_checked += 1
            try:
                _ok, specs = self.broker.snapshot_protective_stops(symbol)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "coverage reconcile: snapshot failed for %s: %s", symbol, exc,
                )
                continue
            covered = sum(float(s.get("qty", 0) or 0) for s in (specs or []))
            if covered + 1e-6 < qty:
                gap = {"symbol": symbol, "held_qty": qty, "covered_qty": covered}
                logger.warning(
                    "STOP-COVERAGE GAP: %s held=%.4f but only %.4f covered by "
                    "open protective stops — (partially) unprotected with no WAL "
                    "recovery row.", symbol, qty, covered,
                )
                gap["repaired"] = self._repair_stop_coverage(symbol, qty - covered)
                gaps.append(gap)
        if longs_checked and not gaps:
            logger.info(
                "Stop-coverage reconcile: all %d long position(s) adequately "
                "stop-covered", longs_checked,
            )
        return gaps

    def _repair_stop_coverage(self, symbol: str, uncovered_qty: float) -> bool:
        """Best-effort: re-place a GTC protective stop on an uncovered long
        using the stop level recorded on its last BUY. Returns True when a
        stop was actually submitted.

        Why this is now safe to auto-repair (it deliberately wasn't before):
        the old objection was "the original protective level is unknown for a
        position with no live stop, so picking one is a policy decision". It
        isn't unknown — the BUY row carries the `stop_loss` the PM/RM agreed
        and the constructor sized against. Repairing to THAT level restores the
        reviewed intent rather than inventing a new one.

        This is the belt for the 2026-07-16 CRITICAL (BUY-attached OTO stops
        inherited a DAY tif and expired at the close, leaving positions naked
        overnight) — both for any position that bug left uncovered, and for a
        crash between an entry fill and `place_entry_protection`.

        Guards: never place a stop at/above the current price (that would
        instantly fire and turn a repair into a market-order exit — a decision
        for the reviewer, not for a janitor), and never invent a level when the
        BUY row has none.
        """
        if uncovered_qty <= 0:
            return False
        try:
            # include_in_flight: a same-session BUY still at fill_status=
            # 'submitted' is the row whose stop we want — under the strict
            # executed predicate the repair either no-op'd or read a months-
            # old prior BUY's stop level (audit round 2).
            buy = self.db.get_symbol_last_buy(symbol, include_in_flight=True) or {}
        except Exception as exc:  # noqa: BLE001
            logger.warning("coverage repair: last-BUY lookup failed for %s: %s", symbol, exc)
            return False
        try:
            stop_price = float(buy.get("stop_loss") or 0)
        except (TypeError, ValueError):
            stop_price = 0.0
        if stop_price <= 0:
            logger.warning(
                "coverage repair: %s has no recorded BUY stop_loss — leaving the "
                "gap flagged for manual review", symbol,
            )
            return False
        try:
            price = self.broker.get_latest_price(symbol)
        except Exception as exc:  # noqa: BLE001
            logger.warning("coverage repair: price lookup failed for %s: %s", symbol, exc)
            return False
        if not (isinstance(price, (int, float)) and price > 0 and math.isfinite(price)):
            return False
        if stop_price >= price:
            logger.warning(
                "coverage repair: %s recorded stop $%.2f is at/above the live "
                "price $%.2f — a repair would fire immediately. Leaving the gap "
                "flagged; the reviewer owns this exit decision.",
                symbol, stop_price, price,
            )
            return False
        try:
            self.broker._submit_stop_limit_order(
                symbol=symbol, qty=uncovered_qty, stop_price=stop_price,
                limit_price=stop_price * (1 - self.broker.STOP_LIMIT_BUFFER_PCT),
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "coverage repair FAILED for %s (%.4f uncovered, stop $%.2f): %s",
                symbol, uncovered_qty, stop_price, exc,
            )
            return False
        logger.warning(
            "COVERAGE REPAIRED: %s — placed GTC stop-limit for %.4f uncovered "
            "share(s) at the recorded BUY stop $%.2f",
            symbol, uncovered_qty, stop_price,
        )
        return True

    def _submit_protected_sell(
        self,
        *,
        symbol: str,
        qty: float,
        limit_price: float,
        reference_price: float,
        position_qty_before_sell: float,
        label: str,
    ) -> tuple[dict, dict] | None:
        """Head half of the SELL discipline: clear protective stops
        (write-ahead) → submit the SELL → guarantee stops are restored if the
        order never reaches the broker.

        Returns ``(order, pending_protection)`` on broker acceptance, or
        ``None`` when the symbol must be skipped — stop-clear failed, the
        submit raised, or the broker rejected. In every skip case the
        protective stops are already restored (or were never cancelled), so
        the caller just ``continue``s with no naked-position window — except
        when the stop cancels did not settle within the wait (or the in-line
        restore failed): then the write-ahead row is left for the next
        session's drain, which restores coverage once the broker converges.

        The caller owns qty/price selection, ``insert_trade``, the orders list,
        and any accounting (projected_proceeds, sell_order_ids); this owns the
        cancel → submit → accept → restore-on-failure invariant so no SELL path
        can silently skip a step (CLAUDE.md's longest convention). ``label`` is
        both the order's action tag and the log context (e.g. 'EMERGENCY_SELL',
        'FORCE_DELEVER', 'SELL').

        ``position_qty_before_sell`` is the FULL held qty (drives the WAL +
        finalize residual math); ``qty`` is the order quantity (may be a
        partial / reduce / trim).
        """
        # audit F1 review #1: snapshot → persist WAL → cancel, so the recovery
        # row is durable BEFORE any broker mutation.
        #
        # Full exits also cancel the day's resting entry BUY for the SAME
        # symbol first (audit round 2): a still-working DAY entry limit would
        # silently re-open a position the reviewer/breaker just decided to
        # close — and can trip Alpaca's wash-trade rejection of this SELL.
        # Best-effort + symbol-scoped; partial trims (REDUCE, PARTIAL_SELL,
        # TAKE_PROFIT, SWEEP_SELL) keep their entries — trimming isn't exiting.
        if label in ("SELL", "EMERGENCY_SELL", "FORCE_DELEVER"):
            try:
                self.broker.cancel_open_entry_orders(symbol=symbol)
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s: entry-order cancel failed for %s: %s",
                               label, symbol, exc)
        ok, stop_specs, wal_row_id = self._cancel_stops_with_write_ahead(
            symbol, position_qty_before_sell,
        )
        if not ok:
            logger.warning(
                "%s: skipping %s — protective-stop clear failed (broker would "
                "reject the SELL on held_for_orders)", label, symbol,
            )
            return None
        # audit 2026-12 (#1): Alpaca settles a stop cancel asynchronously
        # (1-11s at the open) and keeps the shares held_for_orders until it
        # does — 5 of 20 morning protected SELLs were rejected 40310000 ~0.5s
        # after the cancel, and the in-line restore failed the same way. Wait
        # for the cancels to settle BEFORE the live-qty re-read (a
        # pending_cancel stop can still trigger, so the re-read below is only
        # trustworthy once they are terminal). On timeout: do not submit, do
        # not restore in-line (it would hit the same hold) — the write-ahead
        # row stays and the next session's drain restores coverage once the
        # broker has converged.
        stop_filled_qty = 0.0
        if stop_specs:
            settled, stop_specs, stop_filled_qty = self._settle_stop_cancels(
                symbol, stop_specs, wal_row_id,
            )
            if not settled:
                if wal_row_id is None:
                    # The write-ahead insert failed earlier — retry it so the
                    # drain has a recovery intent (sentinel row → restore
                    # from the live position once the broker converges).
                    wal_row_id = self._write_ahead_protection_restore(
                        symbol, position_qty_before_sell, stop_specs,
                    )
                logger.error(
                    "%s: NOT submitting %s — cancelled protective stop(s) are "
                    "still pending_cancel after the settle wait (the SELL would "
                    "be rejected on held_for_orders). WAL row %s left in place: "
                    "the next session's drain restores coverage.",
                    label, symbol, wal_row_id,
                )
                return None
        # 2026-09-22 review (CCJ 2026-09-01): the caller's qty comes from a
        # position snapshot taken at session start. Between that snapshot
        # and this point a GTC stop can fill — 39 of CCJ's 56 shares had
        # already stopped out before the 09:30 snapshot and the remaining
        # 17 stopped out during the 12 minutes of LLM work; the SELL 17 then
        # OPENED a short (-17) that nothing detected for three weeks. Now
        # that the stops are cancelled nothing can change the position under
        # us, so re-read it and clamp: qty > live → clamp; live ≤ 0 → the
        # position is already gone, do not submit at all.
        live_qty = self._live_long_qty(symbol)
        if isinstance(live_qty, bool) or not isinstance(live_qty, (int, float)):
            live_qty = None  # unknown (lookup failed / fully-mocked seam) → snapshot
        if live_qty is None and stop_filled_qty > 0:
            # The re-read failed, but the settle wait already told us a stop
            # SOLD shares while pending_cancel — the snapshot is known stale.
            # Use snapshot − stop fills as the best bound instead (a full
            # stop fill + a failed re-read would otherwise SELL into a flat
            # position and open a short; audit 2026-12 #1 review).
            known_left = position_qty_before_sell - stop_filled_qty
            if known_left <= 1e-9:
                logger.warning(
                    "%s: %s protective stop(s) filled %s of the %s snapshot "
                    "shares while pending_cancel and the live re-read failed — "
                    "NOT submitting the SELL (it would open a short). WAL row "
                    "%s left for the drain to reconcile against the live "
                    "position.", label, symbol, self._format_qty(stop_filled_qty),
                    self._format_qty(position_qty_before_sell), wal_row_id,
                )
                return None
            logger.warning(
                "%s: %s live re-read failed after stop fill(s) of %s while "
                "pending_cancel — clamping to snapshot − fills = %s",
                label, symbol, self._format_qty(stop_filled_qty),
                self._format_qty(known_left),
            )
            live_qty = known_left
        if live_qty is not None:
            if live_qty <= 0:
                logger.warning(
                    "%s: %s position already flat at the broker (live qty=%s, "
                    "snapshot had %s) — stop must have filled; NOT submitting "
                    "the SELL (it would open a short)", label, symbol,
                    self._format_qty(live_qty),
                    self._format_qty(position_qty_before_sell),
                )
                if wal_row_id is not None:
                    try:
                        self.db.delete_pending_protection_restore(wal_row_id)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "WAL: failed to discharge row %d for flat %s: %s",
                            wal_row_id, symbol, exc,
                        )
                return None
            if live_qty < position_qty_before_sell:
                logger.warning(
                    "%s: %s position shrank since snapshot (%s → %s, stop fill?) "
                    "— clamping order qty %s → %s and re-basing the WAL row",
                    label, symbol, self._format_qty(position_qty_before_sell),
                    self._format_qty(live_qty), self._format_qty(qty),
                    self._format_qty(min(qty, live_qty)),
                )
                qty = min(qty, live_qty)
                position_qty_before_sell = live_qty
                if wal_row_id is not None:
                    try:
                        self.db.update_pending_protection_restore(
                            wal_row_id, position_qty_before_sell=live_qty,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "WAL: failed to re-base row %d qty for %s: %s "
                            "(finalize may over-reprotect)", wal_row_id,
                            symbol, exc,
                        )
            elif qty > live_qty:
                qty = live_qty
        try:
            order = self.broker.submit_order(
                symbol=symbol, qty=qty, side="sell",
                limit_price=limit_price, reference_price=reference_price,
            )
        except Exception as exc:  # noqa: BLE001
            # Submit raised → the position is intact but its stops are
            # cancelled. Restore them in-session rather than waiting for the
            # next drain (this used to vary by site — only auto_take_profit
            # restored; the others rode naked until drain).
            logger.error("%s: submit failed for %s: %s", label, symbol, exc)
            if stop_specs:
                self._restore_stops_after_failed_sell(
                    symbol, stop_specs, wal_row_id, label,
                    position_qty_before_sell=position_qty_before_sell,
                )
            return None
        if not self._order_accepted(order, symbol, "sell"):
            # Broker rejected — restore the stops we just cancelled.
            if stop_specs:
                self._restore_stops_after_failed_sell(
                    symbol, stop_specs, wal_row_id, label,
                    position_qty_before_sell=position_qty_before_sell,
                )
            return None
        # audit F5: tag the order dict so the notifier's intervention banner +
        # inline action labels fire (broker.submit_order returns no 'action').
        if isinstance(order, dict):
            order.setdefault("action", label)
        # Defer the reprotect/restore decision to finalize (after the wait) —
        # an accepted limit can still cancel/expire without filling, in which
        # case the FULL original protection is what the position needs.
        prot = {
            "order_id": order["id"], "symbol": symbol,
            "position_qty_before_sell": position_qty_before_sell,
            "specs": stop_specs, "wal_row_id": wal_row_id,
        }
        return order, prot

    # Cancel-settle ceiling for protected SELLs: the slowest observed Alpaca
    # cancel at the open took 11.2s (GME 2026-10-06), so 5s would not do.
    _STOP_CANCEL_SETTLE_TIMEOUT_S = 15.0

    def _settle_stop_cancels(
        self,
        symbol: str,
        stop_specs: list[dict],
        wal_row_id: int | None,
        *,
        adjust: bool = True,
    ) -> tuple[bool, list[dict], float]:
        """Block until the just-cancelled protective stops are terminal.

        Returns ``(settled, specs, stop_filled_qty)``. ``specs`` is
        ``stop_specs`` with any shares a stop SOLD while pending_cancel
        removed (a fully filled stop is dropped, a partly filled one shrinks)
        — restoring those would over-protect a position that no longer holds
        them. ``stop_filled_qty`` is the total of those shares, so the caller
        can bound the SELL qty even if its live re-read fails. The WAL row is
        re-written to match (best-effort; the drain also collapses to the
        live position). ``settled=False`` on timeout or an unexpected error:
        the caller must not submit.
        """
        waiter = getattr(self.broker, "wait_for_cancels_settled", None)
        if not callable(waiter):
            return True, stop_specs, 0.0
        ids = [str(s.get("id")) for s in stop_specs if s.get("id")]
        if not ids:
            return True, stop_specs, 0.0
        try:
            result = waiter(
                symbol, ids, timeout_seconds=self._STOP_CANCEL_SETTLE_TIMEOUT_S,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "cancel-settle wait raised for %s: %s — treating as unsettled",
                symbol, exc,
            )
            return False, stop_specs, 0.0
        if not (isinstance(result, tuple) and len(result) == 2):
            # Fully-mocked broker seam (tests) — nothing to wait on.
            return True, stop_specs, 0.0
        settled, outcomes = result
        if not settled:
            return False, stop_specs, 0.0
        if not adjust:
            return True, stop_specs, 0.0
        outcomes = outcomes if isinstance(outcomes, dict) else {}
        adjusted: list[dict] = []
        changed = False
        total_filled = 0.0
        for spec in stop_specs:
            out = outcomes.get(str(spec.get("id"))) or {}
            try:
                filled = float(out.get("filled_qty") or 0)
            except (TypeError, ValueError):
                filled = 0.0
            if filled <= 0:
                adjusted.append(spec)
                continue
            changed = True
            total_filled += filled
            remaining = float(spec.get("qty", 0) or 0) - filled
            logger.warning(
                "%s protective stop %s FILLED %s share(s) while pending_cancel "
                "(status=%s) — dropping them from the restore specs",
                symbol, spec.get("id"), self._format_qty(filled),
                out.get("status"),
            )
            if remaining > 1e-9:
                adjusted.append({**spec, "qty": remaining})
        if changed and wal_row_id is not None:
            import json as _json
            try:
                self.db.update_pending_protection_restore_specs(
                    wal_row_id, _json.dumps(adjusted),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "WAL: failed to narrow row %d specs for %s after a stop "
                    "fill: %s (drain collapses to the live position)",
                    wal_row_id, symbol, exc,
                )
        return True, adjusted, total_filled

    def _restore_stops_after_failed_sell(
        self,
        symbol: str,
        stop_specs: list[dict],
        wal_row_id: int | None,
        label: str,
        *,
        position_qty_before_sell: float | None = None,
    ) -> None:
        """In-line restore when the protected SELL never reached the broker
        (submit raised / rejected). Waits for the cancels to settle first —
        restoring while a cancel is still pending is rejected on the same
        held_for_orders hold. The write-ahead row is never discharged here:
        on success the drain no-ops it idempotently, on any failure it is the
        recovery path (re-written here if the original insert had failed)."""
        def _ensure_wal() -> None:
            if wal_row_id is None and position_qty_before_sell is not None:
                self._write_ahead_protection_restore(
                    symbol, position_qty_before_sell, stop_specs,
                )
        # adjust=False: stop_specs were already narrowed by the pre-submit
        # settle; re-applying the fill outcomes would subtract them twice.
        settled, _, _ = self._settle_stop_cancels(
            symbol, stop_specs, None, adjust=False,
        )
        if not settled:
            logger.error(
                "%s: %s stop cancel(s) still unsettled after the failed SELL — "
                "not restoring in-line; WAL row %s drives the restore next "
                "session", label, symbol, wal_row_id,
            )
            _ensure_wal()
            return
        try:
            result = self.broker._restore_stop_orders(
                symbol, stop_specs, check_idempotency=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "%s: in-line stop restore raised for %s: %s — WAL row %s "
                "drives the restore next session", label, symbol, exc, wal_row_id,
            )
            _ensure_wal()
            return
        failed = None
        if isinstance(result, tuple) and len(result) == 2:
            failed = result[1]
        if failed:
            logger.error(
                "%s: in-line stop restore for %s left %d spec(s) unplaced — "
                "WAL row %s drives the restore next session",
                label, symbol, len(failed), wal_row_id,
            )
            _ensure_wal()

    def _finalize_pending_protections(
        self,
        pending_protections: list[dict],
        *,
        context: str,
        wait: bool = True,
    ) -> None:
        """Tail half of the SELL discipline: drain a batch of stashed
        protection-restore intents after a round of SELLs.

        For each stashed ``{order_id, symbol, position_qty_before_sell, specs,
        wal_row_id}``: (optionally) block until the SELL reaches terminal,
        finalize stop coverage on the ACTUAL fill (reprotect residual / restore
        originals / no-op on full exit), and log when coverage couldn't be
        rebuilt (the WAL row drives a retry next session).

        Previously copy-pasted near-verbatim at 6 call sites — that duplication
        is exactly how a step once went missing (ExecutionStage lacked the wait
        try/except until an audit caught it). Centralizing makes the discipline
        one tested path.

        ``wait=False`` for callers (ExecutionStage) that already waited for
        terminal in an earlier loop — the orders are terminal, so re-waiting
        would be a redundant no-op; skipping it preserves their prior behavior.
        ``context`` is the human-readable log prefix (e.g. 'FORCE DE-LEVER').
        """
        for prot in pending_protections:
            if wait:
                try:
                    self.broker.wait_for_order_terminal(prot["order_id"])
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "%s: wait failed for %s order %s: %s — finalize will "
                        "use whatever fill_info reads now",
                        context, prot["symbol"], prot["order_id"], exc,
                    )
            ok, _retry_specs = self._finalize_protection_after_sell(
                prot["order_id"], prot["symbol"],
                prot["position_qty_before_sell"], prot["specs"],
                wal_row_id=prot.get("wal_row_id"),
            )
            if not ok:
                logger.warning(
                    "%s: finalize for %s (order %s) did not confirm stop "
                    "coverage — recovery intent persisted; drain rebuilds "
                    "next session",
                    context, prot["symbol"], prot["order_id"],
                )

    def _finalize_protection_after_sell(
        self,
        order_id: str,
        symbol: str,
        position_qty_before_sell: float,
        cancelled_specs: list[dict],
        *,
        from_drain: bool = False,
        wal_row_id: int | None = None,
    ) -> tuple[bool, list[dict]]:
        """Thin wrapper over the finalize core (audit F1 WAL lifecycle).

        ``wal_row_id`` is the pending_protection_restores row written
        BEFORE cancel_protective_stops (write-ahead). The core's bail
        branches UPDATE that row instead of INSERTing a duplicate; here,
        once the core confirms coverage is good (ok=True), the
        write-ahead row is deleted — the recovery intent is discharged.
        ``from_drain`` rows manage their own lifecycle, so the wrapper
        never deletes for them. Backward compatible: callers/tests that
        omit wal_row_id get exactly the pre-F1 behaviour.
        """
        ok, retry_specs = self._finalize_protection_after_sell_core(
            order_id, symbol, position_qty_before_sell, cancelled_specs,
            from_drain=from_drain, wal_row_id=wal_row_id,
        )
        if ok and wal_row_id is not None and not from_drain:
            try:
                self.db.delete_pending_protection_restore(wal_row_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "WAL: failed to clear discharged protection-restore "
                    "row %d for %s: %s (drain will no-op it next session)",
                    wal_row_id, symbol, exc,
                )
        return ok, retry_specs

    def _finalize_protection_after_sell_core(
        self,
        order_id: str,
        symbol: str,
        position_qty_before_sell: float,
        cancelled_specs: list[dict],
        *,
        from_drain: bool = False,
        wal_row_id: int | None = None,
    ) -> tuple[bool, list[dict]]:
        """Decide stop coverage based on the actual SELL fill outcome,
        not on submit acceptance.

        Submit-acceptance is too early — Alpaca can accept a LIMIT and
        then have it expire / cancel / get rejected later in the session
        without ever filling. If we reprotected on the residual qty at
        accept-time and the SELL doesn't fill, the to-be-sold portion
        rides naked for the rest of the day. PR I (#55) had this gap.

        Reads broker.get_order_fill_info() AFTER wait_for_order_terminal
        has returned, so the fill_qty is final:

        1. ``fill_qty == 0`` (cancelled/expired/rejected after acceptance):
           the position is unchanged but we cancelled the protective
           stops. Restore the original specs covering the full position.
        2. ``0 < fill_qty < position_qty``: protect the actual residual
           ``position_qty_before_sell - fill_qty`` at the most-protective
           cancelled stop_price.
        3. ``fill_qty == position_qty``: full exit, nothing to protect.

        Special case: if get_order_fill_info reports a NON-terminal status
        (the SELL is still 'new' / 'accepted' / 'pending_new' because
        wait_for_order_terminal hit its 15s ceiling without the order
        reaching terminal), finalizing now would race with the broker —
        restoring stops while the SELL is open triggers held_for_orders
        rejection on the new stop submit. Force terminal state by
        cancelling the lingering SELL, then re-read fill_info and
        proceed normally. Codex r5 caught this exact gap.

        Returns ``(success, retry_specs)``:
          - success: True iff coverage is in a known-good state (specs
            were successfully restored / residual was reprotected /
            no residual existed / there were no specs at all). False on
            any bail or restore/reprotect failure.
          - retry_specs: when success=False, the subset of cancelled_specs
            that still need a protection retry. For partial-restore this
            is ONLY the failed specs (the ones that landed are already
            alive at the broker). For other failure modes it's the full
            cancelled_specs list. Empty when success=True.

        ``from_drain=True`` skips the persist-on-bail step (drain
        already has a row). Drain uses retry_specs to NARROW the
        existing row to just what still needs retry — avoids the next
        drain re-submitting a stop that already landed (codex r10 #1).

        No-op when there were no specs to begin with — a position that
        had no protective stop pre-SELL has nothing to restore.
        """
        if not cancelled_specs:
            return True, []

        fill_info = self.broker.get_order_fill_info(order_id) or {}
        status = (fill_info.get("status") or "").lower()

        if status not in self._TERMINAL_ORDER_STATUSES:
            # The wait window expired with the order still live. We
            # cannot leave this state — restoring or reprotecting now
            # races with the broker. Cancel the lingering SELL so
            # status converges to terminal.
            logger.warning(
                "SELL on %s did not reach terminal in wait window "
                "(status=%s) — cancelling so protection state can settle",
                symbol, status or "?",
            )
            try:
                self.broker.client.cancel_order_by_id(order_id)
                # Cancel propagates fast; a tighter 5s wait is enough.
                self.broker.wait_for_order_terminal(order_id, timeout_seconds=5.0)
            except Exception as exc:
                logger.warning(
                    "Failed to cancel lingering SELL on %s (order %s): %s "
                    "— persisting orphaned restore intent for next session.",
                    symbol, order_id, exc,
                )
                if not from_drain:
                    self._persist_orphaned_protection_restore(
                        order_id, symbol, position_qty_before_sell, cancelled_specs,
                        wal_row_id=wal_row_id,
                    )
                return False, list(cancelled_specs)
            # Re-read post-cancel — broker may report partial fill that
            # landed during cancel propagation.
            fill_info = self.broker.get_order_fill_info(order_id) or {}
            status = (fill_info.get("status") or "").lower()
            logger.info(
                "Cancelled lingering SELL on %s — post-cancel status=%s, "
                "filled_qty=%s",
                symbol, status, fill_info.get("filled_qty"),
            )
            # Cancel propagation can take longer than the 5s wait window,
            # especially during halts or illiquid conditions. If status
            # is still non-terminal, persist the restore intent and bail
            # — next session's drain pass picks it up. Without persistence
            # the previous bail was a slow leak: the warning promised
            # "next session reconcile rebuilds coverage" but
            # _reconcile_fills only updates fill columns. Codex r7 #3.
            if status not in self._TERMINAL_ORDER_STATUSES:
                logger.warning(
                    "Cancel of lingering SELL on %s did not converge to "
                    "terminal within 5s (post-cancel status=%s) — "
                    "persisting orphaned restore intent for next session.",
                    symbol, status or "?",
                )
                if not from_drain:
                    self._persist_orphaned_protection_restore(
                        order_id, symbol, position_qty_before_sell, cancelled_specs,
                        wal_row_id=wal_row_id,
                    )
                return False, list(cancelled_specs)

        fill_qty_raw = fill_info.get("filled_qty")
        try:
            fill_qty = float(fill_qty_raw) if fill_qty_raw is not None else 0.0
        except (TypeError, ValueError):
            fill_qty = 0.0

        if fill_qty <= 0:
            # Concurrent-SELL guard: a parallel intra_check EMERGENCY_SELL
            # (exempt from cross-mode lock) may have reduced or zeroed
            # position while this SELL sat unfilled. If broker now shows
            # 0 shares we'd be restoring stops on a phantom position;
            # broker rejects → finalize bails → drain replays same math →
            # row stuck forever. Re-read position and skip / clip
            # accordingly.
            current_qty = self._current_position_qty_for_finalize(symbol)
            if current_qty == 0:
                logger.info(
                    "SELL on %s had no fill, but broker reports position=0 "
                    "— concurrent path fully exited; skipping restore",
                    symbol,
                )
                return True, []
            if current_qty is not None:
                total_spec_qty = sum(float(s.get("qty", 0) or 0) for s in cancelled_specs)
                if current_qty + 1e-6 < total_spec_qty:
                    # Concurrent SELL reduced position below original
                    # stop coverage. Restoring all specs would over-protect
                    # → broker rejects. Collapse to a single reprotect at
                    # the most-protective stop_price for the actual qty.
                    logger.warning(
                        "SELL on %s had no fill, but broker position=%.4f "
                        "< original spec qty=%.4f — concurrent path reduced "
                        "position; collapsing restore to single reprotect",
                        symbol, current_qty, total_spec_qty,
                    )
                    if not self._reprotect_residual_after_partial_sell(
                        symbol, current_qty, cancelled_specs,
                    ):
                        if not from_drain:
                            self._persist_orphaned_protection_restore(
                                order_id, symbol, current_qty, cancelled_specs,
                                wal_row_id=wal_row_id,
                            )
                        return False, list(cancelled_specs)
                    return True, []
            try:
                # Drain replays may re-encounter specs that landed in a
                # prior pass; check_idempotency=from_drain prevents the
                # re-submit dupes that broke down on held_for_orders
                # before the audit fix.
                restored, failed_specs = self.broker._restore_stop_orders(
                    symbol, cancelled_specs, check_idempotency=from_drain,
                )
                logger.info(
                    "SELL on %s terminated with no fill (status=%s) — "
                    "restored %d/%d original protective stop(s)",
                    symbol, status or "?", restored, len(cancelled_specs),
                )
            except Exception as exc:
                logger.warning(
                    "Failed to restore stops for %s after no-fill SELL: %s — "
                    "persisting recovery intent",
                    symbol, exc,
                )
                if not from_drain:
                    self._persist_orphaned_protection_restore(
                        order_id, symbol, position_qty_before_sell, cancelled_specs,
                        wal_row_id=wal_row_id,
                    )
                return False, list(cancelled_specs)
            # PARTIAL restore is incomplete coverage — restoring 1 of 2
            # original stops still leaves the slice covered by the failed
            # spec naked. Codex r9: previously we only flagged 0 of N as
            # failure; now any partial-restore persists ONLY the failed
            # specs (not the originals — the ones that DID restore are
            # already alive at the broker, retrying would double-stack).
            if failed_specs:
                logger.warning(
                    "Restore for %s submitted %d/%d stops — %d failed; "
                    "persisting failed spec(s) for retry",
                    symbol, restored, len(cancelled_specs), len(failed_specs),
                )
                if not from_drain:
                    self._persist_orphaned_protection_restore(
                        order_id, symbol, position_qty_before_sell, failed_specs,
                        wal_row_id=wal_row_id,
                    )
                return False, list(failed_specs)
            return True, []

        computed_residual = position_qty_before_sell - fill_qty
        # Concurrent-SELL guard: same reasoning as the fill_qty<=0 branch.
        # cached `position_qty_before_sell - fill_qty` can over-state
        # residual if intra_check liquidated some shares while this SELL
        # was in flight. Clip to actual broker position.
        current_qty = self._current_position_qty_for_finalize(symbol)
        if current_qty == 0:
            logger.info(
                "Finalize for %s: cached residual=%.4f but broker shows "
                "position=0 — concurrent path fully exited; skipping reprotect",
                symbol, computed_residual,
            )
            return True, []
        if current_qty is not None and current_qty + 1e-6 < computed_residual:
            logger.warning(
                "Finalize for %s: clipping residual from %.4f to %.4f "
                "(broker position decreased — concurrent SELL took shares)",
                symbol, computed_residual, current_qty,
            )
            actual_residual = current_qty
        else:
            actual_residual = computed_residual
        if actual_residual <= 0:
            return True, []  # full exit — no residual to re-protect

        if not self._reprotect_residual_after_partial_sell(
            symbol, actual_residual, cancelled_specs,
        ):
            # Reprotect submit raised. Persist so a later session can retry.
            # Codex r9 #1: previously this just returned False without
            # persisting, and the SELL-path callers ignored that bool —
            # the recovery intent was silently lost.
            #
            # Persist the PRE-sell qty, not `actual_residual` (2026-07-16
            # audit): the drain replays this row through the same finalize
            # core, which recomputes `position_qty_before_sell - fill_qty`
            # from the SAME order. Passing the post-sell residual made the
            # replay subtract the fill twice — for a SELL that filled exactly
            # what it asked for, the recomputed residual hit 0, took the
            # "full exit — nothing to re-protect" early return, reported
            # success, and DELETED the row. Net effect: the residual position
            # stayed naked forever and the recovery intent was destroyed.
            # The drain's downward clip against the live broker position keeps
            # this correct even if a concurrent SELL took shares meanwhile.
            if not from_drain:
                self._persist_orphaned_protection_restore(
                    order_id, symbol, position_qty_before_sell, cancelled_specs,
                    wal_row_id=wal_row_id,
                )
            return False, list(cancelled_specs)
        return True, []

    def _write_ahead_protection_restore(
        self,
        symbol: str,
        position_qty_before_sell: float,
        specs: list[dict],
    ) -> int | None:
        """audit F1: persist the protection-restore intent.

        The recovery-intent persist used to live only inside finalize's
        bail branches, which run AFTER the whole cancel -> submit ->
        wait -> finalize loop. A SIGKILL / reboot / `timeout
        --kill-after` anywhere in that window left the broker with no
        stop and the DB with no recovery row — the position rode naked
        indefinitely (the in-process try/except does NOT survive a
        process kill).

        Called by _cancel_stops_with_write_ahead AFTER snapshotting the
        stops but BEFORE cancelling them (audit F1 review #1), so the
        sentinel row is durable before any broker mutation — there is no
        "stops cancelled but nothing recorded" window. The row is
        flipped to the real order id by finalize's bail and deleted once
        finalize confirms coverage. Returns the row id (to thread
        through), or None when there was nothing to protect or the DB
        write failed (no worse than the pre-F1 behaviour — logged).
        """
        if not specs:
            return None
        import json as _json
        try:
            row_id = self.db.insert_pending_protection_restore(
                symbol=symbol,
                sell_order_id=_WAL_SELL_SENTINEL,
                position_qty_before_sell=position_qty_before_sell,
                specs_json=_json.dumps(specs),
            )
            logger.info(
                "WAL: wrote protection-restore intent for %s (row %d, "
                "%d stop(s)) before cancel/submit", symbol, row_id,
                len(specs),
            )
            return row_id
        except Exception as exc:
            logger.error(
                "WAL: failed to write protection-restore intent for %s: "
                "%s — proceeding without crash-safety for this SELL "
                "(no worse than pre-F1)", symbol, exc,
            )
            return None

    def _cancel_stops_with_write_ahead(
        self, symbol: str, position_qty_before_sell: float,
    ) -> tuple[bool, list[dict], int | None]:
        """Snapshot protective stops -> persist WAL recovery intent ->
        THEN cancel the stops. audit F1 review #1: true write-ahead.

        The previous F1 fix wrote the WAL row AFTER
        cancel_protective_stops, which had already cancelled the stops
        at the broker — a kill inside / just after that call left a
        naked position with no recovery intent. Ordering snapshot →
        persist → cancel guarantees the recovery row is durable BEFORE
        any broker mutation. A kill before the cancel is harmless (stops
        still live; drain's sentinel path re-reads the position and the
        idempotent restore is a no-op). A kill during/after the cancel
        is recoverable from the row.

        Returns ``(ok, specs, wal_row_id)``. ``ok=False`` ⇒ skip the
        SELL: either the snapshot failed, or the cancel failed and was
        rolled back (position still protected, SELL would be rejected on
        held_for_orders anyway). When there were no stops to begin with,
        returns ``(True, [], None)`` — nothing to protect, SELL proceeds.
        """
        ok, specs = self.broker.snapshot_protective_stops(symbol)
        if not ok:
            return False, [], None
        if not specs:
            return True, [], None
        wal_row_id = self._write_ahead_protection_restore(
            symbol, position_qty_before_sell, specs,
        )
        if not self.broker.cancel_snapshotted_stops(symbol, specs):
            # Stops NOT cleared (rolled back by cancel_snapshotted_stops).
            # The position is still protected and the SELL would be
            # rejected on held_for_orders — discharge the row we just
            # pre-wrote so the next drain doesn't redundantly "restore"
            # stops that never actually left the broker.
            if wal_row_id is not None:
                try:
                    self.db.delete_pending_protection_restore(wal_row_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "WAL: failed to discharge row %d after cancel "
                        "rollback for %s: %s (drain will idempotently "
                        "no-op it)", wal_row_id, symbol, exc,
                    )
            return False, [], None
        return True, specs, wal_row_id

    def _restore_after_unconfirmed_sell(
        self,
        symbol: str,
        position_qty_before_sell: float,
        cancelled_specs: list[dict],
    ) -> tuple[bool, list[dict]]:
        """drain handler for a write-ahead row whose SELL was never
        confirmed (sentinel sell_order_id) — a crash between
        cancel_protective_stops() and recording the SELL.

        There is no SELL order to query, and the broker may or may not
        have received/filled a SELL (crash could land before submit, or
        after submit but before we stored the id). The only trustworthy
        signal is the broker's CURRENT position. Conservative:
          - position 0  → SELL filled / position gone → nothing to
            protect (success).
          - position unknown → don't guess; leave the row.
          - position < original spec coverage → collapse to one
            most-protective stop on the actual shares.
          - position intact → restore the original specs idempotently
            (a prior inline reject-restore or partial drain may have
            already replaced some).
        Returns (ok, retry_specs) like the finalize core.
        """
        if not cancelled_specs:
            return True, []
        current = self._current_position_qty_for_finalize(symbol)
        if current == 0:
            logger.info(
                "WAL drain: %s now flat — SELL must have filled / position "
                "gone; no protection to restore", symbol,
            )
            return True, []
        if current is None:
            logger.warning(
                "WAL drain: %s position unknown (broker error) — leaving "
                "row for next session", symbol,
            )
            return False, list(cancelled_specs)
        total_spec_qty = sum(
            float(s.get("qty", 0) or 0) for s in cancelled_specs
        )
        if current + 1e-6 < total_spec_qty:
            logger.warning(
                "WAL drain: %s position=%.4f < original spec qty=%.4f "
                "(SELL partially filled before crash) — collapsing to a "
                "single most-protective stop", symbol, current, total_spec_qty,
            )
            if not self._reprotect_residual_after_partial_sell(
                symbol, current, cancelled_specs,
            ):
                return False, list(cancelled_specs)
            return True, []
        try:
            restored, failed = self.broker._restore_stop_orders(
                symbol, cancelled_specs, check_idempotency=True,
            )
        except Exception as exc:
            logger.warning(
                "WAL drain: restore raised for %s: %s — leaving row",
                symbol, exc,
            )
            return False, list(cancelled_specs)
        if failed:
            logger.warning(
                "WAL drain: %s restored %d/%d stop(s) — %d still failing",
                symbol, restored, len(cancelled_specs), len(failed),
            )
            return False, list(failed)
        logger.info(
            "WAL drain: %s restored %d original protective stop(s)",
            symbol, restored,
        )
        return True, []

    def _persist_orphaned_protection_restore(
        self,
        order_id: str,
        symbol: str,
        position_qty_before_sell: float,
        cancelled_specs: list[dict],
        *,
        wal_row_id: int | None = None,
    ) -> None:
        """Persist (or update) a protection-restore recovery intent.

        Used by the bail branches of the finalize core: cancel raised,
        OR cancel was accepted but didn't converge to terminal in 5s, OR
        a restore/reprotect failed. The position is sitting with the
        original stops cancelled and a maybe-still-live SELL — neither
        restoring nor reprotecting is safe right now. Record the intent
        and let the next session's drain pass act once broker state
        settles.

        audit F1: when ``wal_row_id`` is set there is already a
        write-ahead row (inserted BEFORE cancel_protective_stops) — flip
        it to the real order id + final specs via UPDATE instead of
        INSERTing a duplicate. Without a wal_row_id (legacy callers /
        tests) it INSERTs as before. Best-effort — DB failure logs but
        never propagates (the immediate path already had no good
        option).
        """
        if not cancelled_specs:
            return
        import json as _json
        specs_json = _json.dumps(cancelled_specs)
        try:
            if wal_row_id is not None:
                self.db.update_pending_protection_restore(
                    wal_row_id,
                    sell_order_id=order_id,
                    position_qty_before_sell=position_qty_before_sell,
                    specs_json=specs_json,
                )
                logger.info(
                    "WAL: updated protection-restore row %d for %s "
                    "(order %s, %d cancelled stop(s)) — drain retries next "
                    "session", wal_row_id, symbol, order_id,
                    len(cancelled_specs),
                )
            else:
                self.db.insert_pending_protection_restore(
                    symbol=symbol,
                    sell_order_id=order_id,
                    position_qty_before_sell=position_qty_before_sell,
                    specs_json=specs_json,
                )
                logger.info(
                    "Persisted orphaned protection-restore for %s (order %s, "
                    "%d cancelled stop(s)) — drain pass will retry next session",
                    symbol, order_id, len(cancelled_specs),
                )
        except Exception as exc:
            logger.error(
                "Failed to persist orphaned protection-restore for %s: %s — "
                "position is unprotected with no recovery plan; manual "
                "intervention required",
                symbol, exc,
            )

    def _drain_pending_protection_restores(self) -> int:
        """Re-attempt orphaned protection restores from previous sessions.

        For each persisted row: re-query the SELL's terminal status. If
        terminal, run finalize from the persisted specs; on success,
        delete the row. If still non-terminal, leave the row for next
        session. Returns the number of rows successfully drained.

        Called at the start of each pipeline session so a single bail
        doesn't leave a position permanently unprotected.
        """
        try:
            rows = self.db.get_pending_protection_restores()
        except Exception as exc:
            logger.warning("drain_pending_protection_restores: DB read failed: %s", exc)
            return 0
        if not rows:
            return 0

        import json as _json
        drained = 0
        for row in rows:
            row_id = row["id"]
            symbol = row["symbol"]
            order_id = row["sell_order_id"]

            # audit F1: a write-ahead row whose SELL was never confirmed
            # submitted (crash in the cancel→submit→record window). There
            # is no SELL order to query — restore coverage from the
            # broker's CURRENT position instead.
            if order_id == _WAL_SELL_SENTINEL:
                try:
                    wal_specs = _json.loads(row["specs_json"])
                except Exception as exc:
                    logger.error(
                        "drain: WAL row %d has unparseable specs_json (%s) "
                        "— deleting orphan to unblock the queue", row_id, exc,
                    )
                    try:
                        self.db.delete_pending_protection_restore(row_id)
                    except Exception:
                        pass
                    continue
                try:
                    ok, retry = self._restore_after_unconfirmed_sell(
                        symbol,
                        float(row["position_qty_before_sell"]),
                        wal_specs,
                    )
                except Exception as exc:
                    logger.error(
                        "drain: WAL restore raised for %s row %d: %s — "
                        "leaving for next session", symbol, row_id, exc,
                    )
                    continue
                if ok:
                    try:
                        self.db.delete_pending_protection_restore(row_id)
                    except Exception:
                        pass
                    drained += 1
                    logger.info(
                        "drain: WAL recovery rebuilt coverage for %s "
                        "(row %d cleared)", symbol, row_id,
                    )
                elif retry and len(retry) < len(wal_specs):
                    try:
                        self.db.update_pending_protection_restore_specs(
                            row_id, _json.dumps(retry),
                        )
                    except Exception as exc:
                        logger.warning(
                            "drain: failed to narrow WAL row %d: %s",
                            row_id, exc,
                        )
                continue

            try:
                fill_info = self.broker.get_order_fill_info(order_id) or {}
            except Exception as exc:
                logger.warning(
                    "drain: broker query failed for %s (order %s): %s — "
                    "leaving row %d for next session",
                    symbol, order_id, exc, row_id,
                )
                continue
            status = (fill_info.get("status") or "").lower()
            if status not in self._TERMINAL_ORDER_STATUSES:
                logger.info(
                    "drain: %s (order %s) still non-terminal (status=%s) — "
                    "leaving row %d for next session",
                    symbol, order_id, status, row_id,
                )
                continue
            try:
                cancelled_specs = _json.loads(row["specs_json"])
            except Exception as exc:
                logger.error(
                    "drain: row %d has unparseable specs_json (%s) — "
                    "deleting orphan to unblock the queue",
                    row_id, exc,
                )
                try:
                    self.db.delete_pending_protection_restore(row_id)
                except Exception:
                    pass
                continue
            # Order is terminal; replay finalize from persisted specs.
            # finalize itself reads fill_info again — same broker call,
            # cheap. ``from_drain=True`` so finalize doesn't re-persist
            # if it bails (the row already exists). Only delete the row
            # when finalize CONFIRMS coverage was actually rebuilt — if
            # restore_stop_orders submits 0/N or reprotect raises, the
            # row stays and the next session retries. Codex r8 #3.
            try:
                ok, retry_specs = self._finalize_protection_after_sell(
                    order_id=order_id,
                    symbol=symbol,
                    position_qty_before_sell=float(row["position_qty_before_sell"]),
                    cancelled_specs=cancelled_specs,
                    from_drain=True,
                )
                if not ok:
                    # Narrow the row to retry_specs if a partial restore
                    # made progress: re-submitting an already-alive stop
                    # next pass would create duplicates / hit
                    # held_for_orders. Codex r10 #1.
                    if retry_specs and len(retry_specs) < len(cancelled_specs):
                        try:
                            self.db.update_pending_protection_restore_specs(
                                row_id, _json.dumps(retry_specs),
                            )
                            logger.info(
                                "drain: row %d narrowed from %d to %d "
                                "spec(s) (partial restore made progress)",
                                row_id, len(cancelled_specs), len(retry_specs),
                            )
                        except Exception as exc:
                            logger.warning(
                                "drain: failed to narrow row %d after "
                                "partial restore: %s",
                                row_id, exc,
                            )
                    logger.warning(
                        "drain: finalize for %s row %d did not rebuild "
                        "coverage — leaving row for next session",
                        symbol, row_id,
                    )
                    continue
                self.db.delete_pending_protection_restore(row_id)
                drained += 1
                logger.info(
                    "drain: replayed protection finalize for %s (order %s, "
                    "row %d cleared)", symbol, order_id, row_id,
                )
            except Exception as exc:
                logger.error(
                    "drain: finalize replay failed for %s row %d: %s — "
                    "leaving row for next session",
                    symbol, row_id, exc,
                )
        if drained:
            logger.info("drain: cleared %d orphaned protection-restore row(s)", drained)
        return drained

    def _reprotect_residual_after_partial_sell(
        self, symbol: str, residual_qty: float, cancelled_specs: list[dict],
    ) -> bool:
        """After a partial exit (TAKE_PROFIT / REDUCE / PARTIAL_SELL), place a
        fresh stop on the residual qty using the most-protective price among
        the stops we cancelled to clear held_for_orders for the SELL.

        Without this, the cancel-then-sell flow introduced in P1 #3 leaves
        the residual position naked until the next morning's BUY rebuilds an
        OTO leg — which never happens for a held-through position. The stop
        we re-place isn't a perfect copy of the original (we collapse
        multiple stops onto the highest stop_price), but it preserves at
        least the most-protective coverage that was in place pre-SELL.

        Returns True iff a fresh stop was successfully submitted (or there
        was nothing to do). Returns False if the submit raised — drain
        callers use this to keep the persisted recovery intent alive.
        Best-effort logging: a False return doesn't propagate the
        exception (the SELL itself already succeeded), but the caller
        knows coverage wasn't actually rebuilt.
        """
        if residual_qty <= 0 or not cancelled_specs:
            return True
        best_stop = max(
            (s.get("stop_price", 0) for s in cancelled_specs),
            default=0,
        )
        if best_stop <= 0:
            return True

        # Idempotency: drain may replay finalize on a row whose previous
        # attempt already submitted the residual stop but couldn't
        # delete the pending_protection_restores row (DB error / process
        # kill between broker submit and row delete). Without this
        # check, the next drain pass would add a SECOND stop at the same
        # price on the same residual qty — doubling exit on trigger.
        # Audit 2026-05-27: matches the discipline _restore_stop_orders
        # already enforces via its `check_idempotency` flag for the
        # restore-originals branch.
        try:
            existing = self.broker._list_open_sell_stop_orders(symbol)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Reprotect idempotency check failed for %s: %s — "
                "proceeding with submit (may duplicate if a stop already "
                "exists)", symbol, exc,
            )
            existing = []
        for o in existing or []:
            try:
                existing_sp = float(getattr(o, "stop_price", 0) or 0)
            except (TypeError, ValueError):
                continue
            # Half-penny tolerance covers Alpaca's float<->Decimal round-trip.
            if existing_sp > 0 and abs(existing_sp - best_stop) < 0.005:
                logger.info(
                    "Reprotect skipped for %s — a stop at $%.2f already "
                    "exists at the broker (idempotent re-run)",
                    symbol, best_stop,
                )
                return True

        try:
            self.broker._submit_stop_limit_order(
                symbol=symbol, qty=residual_qty, stop_price=best_stop,
            )
            logger.info(
                "Re-protected %s residual qty=%s @ stop $%.2f after partial exit",
                symbol, self._format_qty(residual_qty), best_stop,
            )
            return True
        except Exception as exc:
            logger.warning(
                "Re-protect failed for %s residual=%s @ $%.2f: %s — position "
                "is unprotected until the next session re-attaches a stop",
                symbol, self._format_qty(residual_qty), best_stop, exc,
            )
            return False

    def _live_long_qty(self, symbol: str) -> float | None:
        """Current broker qty for `symbol` via the single-position endpoint
        (0.0 = Alpaca says not held), or None when the lookup failed /
        returned something non-numeric — callers then fall back to the
        snapshot (no worse than before the 2026-09-22 clamp)."""
        try:
            qty = self.broker.get_position_qty(symbol)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "live position re-read failed for %s: %s — using snapshot qty",
                symbol, exc,
            )
            return None
        if isinstance(qty, bool) or not isinstance(qty, (int, float)):
            return None
        return float(qty)

    @staticmethod
    def _order_accepted(order: dict, symbol: str, side: str) -> bool:
        """Returns True iff the order payload looks like a live broker order.

        Used before appending to the trades audit log so we don't record
        phantom fills. Alpaca can return an error-shaped dict (missing id, or
        status like 'rejected' / 'expired'); recording those as BUY / SELL
        would make the audit log diverge from broker reality.
        """
        if not order or not order.get("id"):
            logger.error(
                "%s %s: broker returned no order id (payload=%s) — skipping audit",
                side.upper(), symbol, order,
            )
            return False
        status = (order.get("status") or "").lower()
        if status in ("rejected", "canceled", "cancelled", "expired", "error"):
            logger.error(
                "%s %s: broker rejected order (status=%s) — skipping audit",
                side.upper(), symbol, status,
            )
            return False
        return True

    @staticmethod
    def _clamp_queued_earnings_buys(
        decisions: list[TradeDecision],
        earnings_results: list[dict],
        max_pct: float = 5.0,
        positions: list | None = None,
        total_value: float | None = None,
    ) -> list[TradeDecision]:
        """Hard-cap the RESULTING position weight on symbols with queued
        (just-filed) earnings.

        A 10-Q filed today but not yet analyzed by the LLM can move the stock
        ±10% overnight. PM shouldn't size up before the analyst has read it.
        The prompt rule asks PM to self-comply ("cap at target_weight_pct <=
        5.0"); this is the belt that holds when the LLM ignores it.

        2026-07-16 audit: the belt capped the wrong number. By this point in
        the pipeline `allocation_pct` is the constructor's DELTA (target minus
        current weight), not the target — so a name already held at 15% with
        an unread filing could be topped up to 20% because the ADD itself was
        <= 5%. The cap now measures what it documents: existing weight + add.
        `positions`/`total_value` are optional so the old delta-only behavior
        remains for callers that can't supply a book (tests, and any future
        caller with no position context) rather than crashing.
        """
        queued_symbols = {
            (ea.get("symbol") or "").strip().upper()
            for ea in earnings_results
            if ea.get("queued") and not ea.get("analysis")
        }
        queued_symbols.discard("")
        if not queued_symbols:
            return decisions

        # Existing GROSS weights, same convention as the risk engine.
        current: dict[str, float] = {}
        if positions and total_value and total_value > 0:
            try:
                from src.portfolio_constructor import PortfolioConstructor
                current = PortfolioConstructor._current_weights(positions, total_value)
            except Exception as e:  # noqa: BLE001
                logger.warning("Earnings-queued cap: weight lookup failed (%s) — "
                               "falling back to delta-only capping", e)
                current = {}

        clamped: list[TradeDecision] = []
        for d in decisions:
            if d.action != "BUY" or d.symbol.upper() not in queued_symbols:
                clamped.append(d)
                continue
            from src.risk.rules import _gross_multiplier
            held_pct = current.get(d.symbol.upper(), 0.0)
            # Room left under the cap, expressed in the RAW notional units
            # `allocation_pct` is spent in (see PortfolioConstructor._build_buy).
            allowed_raw = max(0.0, max_pct - held_pct) / _gross_multiplier(d.symbol)
            if d.allocation_pct <= allowed_raw:
                clamped.append(d)
                continue
            if allowed_raw <= 0:
                logger.warning(
                    "Earnings-queued cap: DROPPING %s BUY %.2f%% — already at "
                    "%.1f%% weight, at/over the %.1f%% cap with a fresh filing "
                    "not yet analyzed",
                    d.symbol, d.allocation_pct, held_pct, max_pct,
                )
                continue   # a BUY with allocation_pct=0 is not a valid no-op downstream
            try:
                reduced = d.model_copy(update={"allocation_pct": round(allowed_raw, 2)})
                logger.warning(
                    "Earnings-queued cap: %s BUY %.2f%% → %.2f%% (held %.1f%%, "
                    "cap %.1f%%; fresh filing not yet analyzed)",
                    d.symbol, d.allocation_pct, allowed_raw, held_pct, max_pct,
                )
                clamped.append(reduced)
            except Exception as e:
                logger.warning("Earnings-queued cap copy failed for %s: %s — keeping original", d.symbol, e)
                clamped.append(d)
        return clamped

    def _is_trading_day(self) -> bool | None:
        """True / False from the exchange calendar, **None when the calendar
        could not be queried**. 2026-09-22 review: a failed lookup used to
        read as "market holiday" — the session exited 0, the wrapper wrote
        its last-run marker and nothing retried for the rest of the day
        (midday 2026-09-11 was lost to one Alpaca 500). Session gates now
        return a retryable `broker_error` on None so the next 30-min tick
        tries again inside the same window."""
        try:
            return self.broker.is_trading_day()
        except Exception as exc:
            logger.warning("Trading-day check raised; reporting UNKNOWN: %s", exc)
            return None

    def _session_close_or_none(self):
        """Today's regular-session close (aware ET datetime), or None when the
        calendar lookup fails or returns anything unusable. Callers must treat
        None as "unknown — carry on", never as "closed"."""
        from datetime import datetime as _dt
        try:
            close = self.broker.get_session_close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("session close lookup failed: %s", exc)
            return None
        return close if isinstance(close, _dt) and close.tzinfo else None

    @staticmethod
    def _calendar_unavailable_result(run_id: str, session: str, **extra) -> dict:
        """Retryable result for a session whose trading-day gate could not
        be decided. `broker_error` is in main.py's retryable set → exit 1 →
        the OS-timer wrapper does NOT write the last-run marker → the next
        tick re-runs the session (as long as the ET window is still open)."""
        logger.error(
            "%s: trading calendar unavailable after retries — returning "
            "broker_error so the next tick retries instead of assuming a "
            "market holiday", session,
        )
        return {
            "status": "broker_error",
            "error": "trading calendar unavailable (Alpaca calendar query failed after retries)",
            "run_id": run_id,
            **extra,
        }

    def _reconcile_fills(self, ctx: RunContext | None = None) -> None:
        """Update trade rows' fill_status by asking the broker for terminal info.

        Phase 3 groundwork: decouples "we submitted an order" from "the order
        actually filled." Readers (compute_trade_calibration, get_symbol_last_buy,
        recent_sells) filter on fill_status so a limit order that never crossed
        doesn't pollute PM memory or calibration stats.

        Scoped to a single run_id when ctx is provided — we don't want to
        retroactively flip stale submissions from previous days. Alpaca
        purges order history after a few days; unreconciled-and-unreachable
        orders stay at 'submitted' and are effectively treated as filled by
        the legacy-compat NULL-or-filled filter, which is a tolerable
        failure mode.
        """
        run_id = ctx.run_id if ctx is not None else None
        try:
            rows = self.db.get_unreconciled_orders(run_id=run_id)
        except Exception as e:
            logger.warning("reconcile_fills: DB lookup failed: %s", e)
            return
        if not rows:
            return
        terminal_ok = {"filled"}
        terminal_fail = {"canceled", "cancelled", "expired", "rejected", "done_for_day"}
        for row in rows:
            order_id = row.get("broker_order_id")
            if not order_id:
                continue
            try:
                info = self.broker.get_order_fill_info(order_id)
            except Exception as e:
                logger.warning("reconcile_fills: broker lookup failed for %s: %s", order_id, e)
                continue
            if info is None:
                continue
            status = info.get("status") or ""
            if status == "invalid_id":
                # Not an Alpaca order id (e.g. the pre-2026-10-20 ex-div
                # pseudo id `shift-KO`): the broker can never resolve it, so
                # drop the id instead of re-querying it every session.
                try:
                    self.db.clear_broker_order_id(order_id)
                    logger.info(
                        "reconcile_fills: cleared non-broker order id %r "
                        "(trade %s %s) — nothing to reconcile",
                        order_id, row.get("symbol"), row.get("action"),
                    )
                except Exception as e:
                    logger.warning("reconcile_fills: could not clear %r: %s", order_id, e)
                continue
            fill_qty = info.get("filled_qty") or None
            fill_price = info.get("filled_avg_price") or None
            # Broker fill time (audit 2026-12 #13/#14): a GTC TRAIL_STOP that
            # fills days after placement must be dated to its FILL, not to
            # when it was placed or when this reconciler happened to run.
            fill_at = info.get("filled_at") or None
            if status in terminal_ok:
                self.db.update_trade_fill(
                    broker_order_id=order_id, fill_status="filled",
                    fill_qty=fill_qty,
                    fill_price=fill_price,
                    fill_at=fill_at,
                )
                logger.info(
                    "Reconciled %s: filled (qty=%s, avg=$%s)",
                    order_id, fill_qty, fill_price,
                )
            elif status in terminal_fail:
                self.db.update_trade_fill(
                    broker_order_id=order_id, fill_status=status,
                    fill_qty=fill_qty,
                    fill_price=fill_price,
                    fill_at=fill_at if fill_qty else None,
                )
                if fill_qty and float(fill_qty) > 0:
                    logger.warning(
                        "Reconciled %s: terminal status=%s with partial fill "
                        "(qty=%s, avg=$%s)",
                        order_id, status, fill_qty, fill_price,
                    )
                else:
                    logger.warning("Reconciled %s: did NOT fill (status=%s)", order_id, status)
            # Non-terminal statuses (new, accepted, partially_filled) stay
            # 'submitted' for the next reconciliation pass to pick up.

    # Sleeve vehicles are rule-managed; their exits are never "stop-outs" of
    # an LLM position. Defaults cover a sleeve that is disabled in config
    # today but still has historical orders at the broker.
    _SLEEVE_DEFAULT_SYMBOLS = ("SPY", "SGOV")
    _BROKER_STOP_ORDER_TYPES = frozenset(("stop", "stop_limit", "trailing_stop"))

    def _sleeve_symbols(self) -> set[str]:
        out = set(self._SLEEVE_DEFAULT_SYMBOLS)
        for helper in (self._sweeper(), self._core_beta()):
            sym = getattr(helper, "symbol", None) if helper is not None else None
            if isinstance(sym, str) and sym:
                out.add(sym)
        return out

    def _sync_broker_stop_exits(self) -> int:
        """Record broker-triggered SELL fills that have no trades row.

        Audit 2026-12 #13: entry-protection GTC stop-limits and the stops
        restore/reprotect re-create get new broker ids that are never written
        to trades. When the broker fills one, the exit was invisible: FIFO
        calibration kept the lot open forever (25 phantom lots, the 45-day
        win rate PM/reviewer read was off by ~19pp) and evening watched
        positions vanish with no exit. This writes them to the SEPARATE
        broker_stop_exits table — never to trades, whose every write must
        pass _order_accepted() (there is no submit of ours here; these are
        broker-confirmed FILLED stop / stop_limit / trailing_stop orders
        only). Sleeve symbols are excluded.

        GTC orders live up to ~90 days and Alpaca filters on SUBMISSION
        time, so the lookback is 95 days (a one-year sweep on the very first
        run backfills history); inserts are idempotent on the broker id.
        Orders that ARE in trades get their broker fill time back-filled
        into trades.fill_at when it is still NULL (legacy filled rows).
        Best-effort: any failure is logged and returns 0.
        """
        from datetime import datetime as _dt, timedelta as _td, timezone as _tz
        lister = getattr(self.broker, "list_filled_sell_orders", None)
        if not callable(lister):
            return 0
        try:
            first_run = self.db.count_broker_stop_exits() == 0
            lookback = 365 if first_run else 95
            orders = lister(_dt.now(_tz.utc) - _td(days=lookback))
            if not isinstance(orders, list) or not orders:
                return 0
            sleeves = self._sleeve_symbols()
            known = self.db.known_trade_order_ids(o.get("order_id") for o in orders)
            # Only ledger rows still missing their broker fill time get an
            # UPDATE — after the first pass that's ~none, so the sync no
            # longer issues one locked UPDATE+commit per known order every
            # session.
            try:
                needs_fill_at = self.db.order_ids_missing_fill_at(known)
            except Exception as exc:  # noqa: BLE001
                logger.debug("fill_at pre-select failed: %s", exc)
                needs_fill_at = set()
            if not isinstance(needs_fill_at, (set, frozenset, list, tuple)):
                needs_fill_at = set()
            added = 0
            for o in orders:
                oid = o.get("order_id")
                sym = o.get("symbol") or ""
                if oid and oid in known:
                    # Already in the ledger: just date it by the broker fill
                    # (rows reconciled before trades.fill_at existed).
                    if oid in needs_fill_at:
                        try:
                            self.db.backfill_fill_at(oid, o["filled_at"])
                        except Exception as exc:  # noqa: BLE001
                            logger.debug("fill_at backfill failed for %s: %s", oid, exc)
                    continue
                if not oid or not sym or sym in sleeves:
                    continue
                # Only broker-TRIGGERED orders. A market/limit SELL missing
                # from trades by id is one of OUR legacy rows written before
                # broker ids were stored (2026-04, NULL broker_order_id) —
                # recording it would count that exit twice.
                if (o.get("order_type") or "") not in self._BROKER_STOP_ORDER_TYPES:
                    continue
                if self.db.insert_broker_stop_exit(
                    broker_order_id=oid, symbol=sym, qty=o["qty"],
                    fill_price=o["fill_price"], filled_at=o["filled_at"],
                    order_type=o.get("order_type"),
                ):
                    added += 1
                    logger.info(
                        "broker stop exit recorded: %s %s sh @ $%.2f filled %s UTC "
                        "(%s, order %s — no trades row)",
                        sym, self._format_qty(float(o["qty"])),
                        float(o["fill_price"]), o["filled_at"],
                        o.get("order_type") or "?", oid,
                    )
            return added
        except Exception as exc:  # noqa: BLE001 — observability, never fatal
            logger.warning("broker stop-exit sync failed (non-fatal): %s", exc)
            return 0

    def _build_stop_exits_for_evening(self, lookback_days: int = 5) -> list[dict]:
        """Broker-triggered stop exits filled in the last `lookback_days`
        ET calendar days (today included), for evening's input.

        Two sources: filled TRAIL_STOP trades rows dated by their broker
        fill time (COALESCE(fill_at, timestamp)), and broker_stop_exits rows
        (entry-protection / restored stops with no trades row). Each row
        carries the entry price of the last executed BUY before the fill
        and the realized %. Sleeve symbols are excluded. These are NOT
        discretionary SELL decisions — they are shown so a holding missing
        from positions is read as a normal stop-out, not a ledger gap; they
        stay out of the SELL-grading loop. Best-effort: [] on failure.
        """
        from datetime import timedelta as _td
        try:
            today = et_today()
            since_utc, _ = Database._et_day_utc_bounds(today - _td(days=lookback_days - 1))
            _, until_utc = Database._et_day_utc_bounds(today)
            today_start_utc, _ = Database._et_day_utc_bounds(today)
            sleeves = self._sleeve_symbols()
            rows: list[dict] = []
            for t in self.db.get_filled_trail_stops(since_utc, until_utc):
                when = t.get("fill_at") or t.get("timestamp") or ""
                rows.append({
                    "symbol": t.get("symbol"),
                    "qty": float(t.get("fill_qty") or t.get("qty") or 0),
                    "fill_price": float(t.get("fill_price") or t.get("price") or 0),
                    "filled_at": when,
                    "source": "trailing stop (TRAIL_STOP)",
                })
            for b in self.db.get_broker_stop_exits(since_utc=since_utc, until_utc=until_utc):
                rows.append({
                    "symbol": b.get("symbol"),
                    "qty": float(b.get("qty") or 0),
                    "fill_price": float(b.get("fill_price") or 0),
                    "filled_at": b.get("filled_at") or "",
                    "source": f"broker {b.get('order_type') or 'stop'} (entry-protection / restored stop)",
                })
            out: list[dict] = []
            for r in rows:
                sym = r.get("symbol") or ""
                if not sym or sym in sleeves or r["qty"] <= 0 or r["fill_price"] <= 0:
                    continue
                entry = None
                buy = self.db.get_last_buy_before(sym, r["filled_at"])
                if buy:
                    try:
                        entry = float(buy.get("fill_price") or buy.get("price") or 0) or None
                    except (TypeError, ValueError):
                        entry = None
                r["entry_price"] = entry
                r["realized_pct"] = (
                    round((r["fill_price"] / entry - 1) * 100, 2) if entry else None
                )
                r["is_today"] = r["filled_at"] >= today_start_utc
                r["fill_date_et"] = self._utc_sql_to_et_date(r["filled_at"])
                out.append(r)
            out.sort(key=lambda r: r["filled_at"], reverse=True)
            return out[:15]
        except Exception as exc:  # noqa: BLE001
            logger.warning("evening stop-exit feed failed (proceeding without): %s", exc)
            return []

    # Exits whose sale realizes P&L against yesterday's close. Buys don't
    # realize; sleeve sells do (they are part of NAV).
    _NON_EXIT_ACTIONS = frozenset(
        ("BUY", "SWEEP_BUY", "CORE_BETA_BUY", "COVER_SHORT", "HOLD"),
    )

    def _prior_close(self, symbol: str) -> float | None:
        """Last daily close strictly before today (ET), from broker bars."""
        try:
            bars = self.broker.get_bars(symbol, lookback_days=10)
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(bars, list):
            return None
        today = et_today()
        prior = [b for b in bars if getattr(b, "date", None) is not None
                 and b.date < today]
        if not prior:
            return None
        try:
            px = float(prior[-1].close)
        except (TypeError, ValueError, AttributeError):
            return None
        return px if px > 0 else None

    _BUY_ACTIONS = frozenset(("BUY", "SWEEP_BUY", "CORE_BETA_BUY"))

    def _todays_buy_overstatement(self) -> tuple[dict[str, tuple[float, float]], int]:
        """How much the broker's intraday P&L overstates today's buys.

        Alpaca measures EVERY share held from the prior close, including
        shares bought today at another price (12-21: 12 SPY @ 730.72 counted
        from 727.39, +$39.92 that was never earned). Returns
        ({symbol: (qty bought, Σ qty × (fill − prior close))}, n unpriced).
        Only broker-confirmed fills count; the rest are "unpriced".
        """
        out: dict[str, tuple[float, float]] = {}
        unpriced = 0
        closes: dict[str, float | None] = {}
        for t in self.db.get_trades(
            limit=200, today_only=True, executed_only=True, by_fill_time=True,
        ):
            if (t.get("action") or "") not in self._BUY_ACTIONS:
                continue
            sym = t.get("symbol") or ""
            qty, px = float(t.get("fill_qty") or 0), float(t.get("fill_price") or 0)
            if sym not in closes:
                closes[sym] = self._prior_close(sym) if len(closes) < 12 else None
            ref = closes[sym]
            if qty <= 0 or px <= 0 or ref is None:
                unpriced += 1
                continue
            q0, amt0 = out.get(sym, (0.0, 0.0))
            out[sym] = (q0 + qty, amt0 + qty * (px - ref))
        return out, unpriced

    def _net_out_todays_buys(self, positions):
        """Copies of `positions` whose today's P&L starts at the fill price
        for shares bought today. Display only (evening, and the reviewer's
        sleeve note) — ctx.positions keeps broker truth. Best-effort: the input list on failure."""
        try:
            over, _ = self._todays_buy_overstatement()
            out = []
            for pos in positions or []:
                qty, amount = over.get(pos.symbol, (0.0, 0.0))
                if qty > 0 and amount:
                    amount *= min(1.0, max(0.0, float(pos.qty)) / qty)
                    pos = pos.model_copy(update={
                        "unrealized_intraday_pnl": pos.unrealized_intraday_pnl - amount,
                    })
                out.append(pos)
            return out
        except Exception as exc:  # noqa: BLE001
            logger.warning("evening: same-day buy P&L adjustment failed: %s", exc)
            return positions

    def _rule_managed_fills_line(self, symbol: str | None) -> str:
        """What the rules traded today in one sleeve, for that sleeve's
        rule-managed note in the EVENING prompt only. These rows stay out of
        today_trades, grading and calibration; without this line the sleeve
        changed size with "No trades today." beside it. "" when none."""
        if not symbol:
            return ""
        try:
            bought = sold = spent = got = 0.0
            for t in self.db.get_trades(
                symbol=symbol, limit=50, today_only=True, executed_only=True,
                by_fill_time=True,
            ):
                action = t.get("action") or ""
                t = self._actualize_trade_row(t)
                qty, px = float(t.get("qty") or 0), float(t.get("price") or 0)
                if qty <= 0 or action == "HOLD":
                    continue
                if action in self._BUY_ACTIONS:
                    bought, spent = bought + qty, spent + qty * px
                else:
                    sold, got = sold + qty, got + qty * px
            if not bought and not sold:
                return ""
            net = bought - sold
            verb = "bought" if net > 0 else "sold"
            if not bought or not sold:
                avg = (spent + got) / (bought + sold)
                what = f"{verb} {self._format_qty(abs(net))} sh @ ${avg:,.2f}"
            elif abs(net) < 1e-6:
                what = f"bought and sold {self._format_qty(bought)} sh (net 0)"
            else:
                what = (f"{verb} {self._format_qty(abs(net))} sh net "
                        f"(~${abs(spent - got):,.0f})")
            return f" Today the rules {what} (rule-driven, not a decision to grade)."
        except Exception as exc:  # noqa: BLE001 — a note never fails evening
            logger.warning("evening: rule-managed fills line failed: %s", exc)
            return ""

    def _build_pnl_reconciliation(
        self, all_positions, daily_pnl: float, stop_exits: list[dict] | None = None,
    ) -> str:
        """Deterministic attribution line for evening (audit 2026-12 #24).

        Σ broker intraday P&L over EVERY position (sleeves included — SGOV is
        ~80% of NAV), less the pre-purchase move on shares bought today, +
        P&L realized today on exits measured against the prior close, vs the
        NAV-level daily P&L. The residual is labelled rather
        than explained away: post-close marks, dividends and fees are not
        observable here. "" when nothing could be computed.
        """
        try:
            held = 0.0
            for p in all_positions or []:
                try:
                    held += float(getattr(p, "unrealized_intraday_pnl", 0.0) or 0.0)
                except (TypeError, ValueError):
                    continue
            # Applied even when the shares were sold again today: the exit
            # below is measured from the prior close too, so the terms net.
            over, unpriced_buys = self._todays_buy_overstatement()
            held -= sum(amount for _, amount in over.values())
            exits: list[tuple[str, float, float]] = []
            for t in self.db.get_trades(
                limit=200, today_only=True, executed_only=True, by_fill_time=True,
            ):
                if (t.get("action") or "") in self._NON_EXIT_ACTIONS:
                    continue
                t = self._actualize_trade_row(t)
                exits.append((t.get("symbol") or "", float(t.get("qty") or 0),
                              float(t.get("price") or 0)))
            for r in stop_exits or []:
                if r.get("is_today") and str(r.get("source", "")).startswith("broker"):
                    exits.append((r.get("symbol") or "", float(r.get("qty") or 0),
                                  float(r.get("fill_price") or 0)))
            realized = 0.0
            unpriced = 0
            closes: dict[str, float | None] = {}
            for sym, qty, px in exits:
                if not sym or qty <= 0 or px <= 0:
                    continue
                if sym not in closes:
                    closes[sym] = self._prior_close(sym) if len(closes) < 12 else None
                ref = closes[sym]
                if ref is None:
                    unpriced += 1
                    continue
                realized += qty * (px - ref)
            explained = held + realized
            residual = float(daily_pnl) - explained
            line = (
                "P&L reconciliation (deterministic): Σ today's P&L of all positions "
                f"incl. rule-managed sleeves ${held:+,.2f} + realized on today's exits "
                f"vs prior close ${realized:+,.2f} = ${explained:+,.2f}; NAV daily P&L "
                f"${float(daily_pnl):+,.2f}; residual ${residual:+,.2f} "
                "(post-close marks / dividends / fees)"
            )
            if unpriced:
                line += (
                    f"; {unpriced} exit(s) had no prior close and sit in the residual"
                )
            if unpriced_buys:
                line += (
                    f"; {unpriced_buys} buy(s) had no prior close or fill price, so "
                    "their move before the purchase is still counted"
                )
            return line + "."
        except Exception as exc:  # noqa: BLE001
            logger.warning("evening P&L reconciliation failed: %s", exc)
            return ""

    @staticmethod
    def _utc_sql_to_et_date(ts: str) -> str:
        from datetime import datetime as _dt, timezone as _tz
        try:
            dt = _dt.strptime(ts[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=_tz.utc)
        except (TypeError, ValueError):
            return (ts or "")[:10]
        return dt.astimezone(ET).date().isoformat()

    def _reconcile_orphan_pending_submits(self) -> int:
        """Resolve BUY write-ahead orphans (audit F4).

        A crash between broker.submit_order() returning and
        confirm_trade_submitted() landing leaves a 'pending_submit' row
        with broker_order_id=NULL while the broker may actually hold (and
        fill) the order. Nothing swept these, so the fill went untracked
        forever — position/cash drift. For each orphan:

          - exactly ONE broker order matching symbol+side+qty → adopt its
            id (confirm_trade_submitted); _reconcile_fills then resolves
            the fill normally.
          - broker query FAILED (list_recent_orders → None) → leave the
            row; retry next session. NEVER mark submit_failed on a
            transient API failure (review #2): a real / already-filled
            BUY would be silently dropped.
          - query OK + ZERO matching orders → the submit never landed;
            mark submit_failed.
          - AMBIGUOUS (>1 candidate) → do NOT guess. Adopting the wrong
            order would mis-track real money — leave the row pending and
            ERROR-log for manual reconciliation.

        Best-effort and self-contained: any per-row failure is logged and
        skipped, never breaks the session. Called once per session at
        entry, beside _drain_pending_protection_restores.
        """
        from datetime import datetime, timedelta, timezone

        try:
            rows = self.db.get_orphaned_pending_submits()
        except Exception as exc:
            logger.warning("orphan-sweep: DB read failed: %s", exc)
            return 0
        if not rows:
            return 0

        resolved = 0
        # Generous lookback — Alpaca submitted_at vs our insert timestamp
        # plus any clock skew. A day covers every realistic crash-restart.
        after = datetime.now(timezone.utc) - timedelta(hours=24)
        for row in rows:
            row_id = row["id"]
            symbol = row["symbol"]
            try:
                want_qty = float(row.get("qty") or 0)
            except (TypeError, ValueError):
                want_qty = 0.0
            try:
                candidates = self.broker.list_recent_orders(symbol, "buy", after)
            except Exception as exc:
                logger.warning(
                    "orphan-sweep: broker query raised for %s row %d: %s — "
                    "leaving for next session", symbol, row_id, exc,
                )
                continue
            if candidates is None:
                # Query FAILED (not "no such order"). Marking
                # submit_failed here would discard a possibly-real /
                # already-filled BUY. Leave the row for next session.
                logger.warning(
                    "orphan-sweep: broker order query unavailable for %s "
                    "row %d — leaving pending_submit for next session "
                    "(NOT marking submit_failed on a transient failure)",
                    symbol, row_id,
                )
                continue
            matches = [
                c for c in candidates
                if c.get("id")
                and abs(float(c.get("qty") or 0) - want_qty) < 1e-6
            ]
            if len(matches) == 1:
                bid = matches[0]["id"]
                try:
                    self.db.confirm_trade_submitted(row_id, broker_order_id=bid)
                    resolved += 1
                    logger.warning(
                        "orphan-sweep: adopted broker order %s for %s row %d "
                        "(BUY write-ahead survived a crash) — _reconcile_fills "
                        "will resolve its fill", bid, symbol, row_id,
                    )
                except Exception as exc:
                    logger.error(
                        "orphan-sweep: adopt failed for %s row %d: %s",
                        symbol, row_id, exc,
                    )
            elif not matches:
                try:
                    self.db.mark_trade_submit_failed(row_id)
                    resolved += 1
                    logger.warning(
                        "orphan-sweep: no broker order matches %s row %d "
                        "(qty=%.4f) — submit never landed; marked "
                        "submit_failed", symbol, row_id, want_qty,
                    )
                except Exception as exc:
                    logger.error(
                        "orphan-sweep: mark_submit_failed for %s row %d: %s",
                        symbol, row_id, exc,
                    )
            else:
                logger.error(
                    "orphan-sweep: %d ambiguous broker orders for %s row %d "
                    "(qty=%.4f) — NOT guessing (mis-adoption mis-tracks "
                    "money); leaving pending_submit for manual review",
                    len(matches), symbol, row_id, want_qty,
                )
        if resolved:
            logger.info("orphan-sweep: resolved %d pending_submit row(s)", resolved)
        return resolved

    def _build_position_history(self, positions) -> dict[str, dict]:
        """L2 memory: for each held symbol, entry context + Tech rating trajectory.

        PM uses this to anchor 'when did I buy + why' and recognize when a fresh
        setup has been maturing vs stuck vs invalidated.
        """
        from datetime import date as _date
        out: dict[str, dict] = {}
        today = et_today()
        for p in positions:
            sym = p.symbol
            entry = None
            try:
                entry = self.db.get_symbol_last_buy(sym)
            except Exception as e:
                logger.warning("position_history: last_buy lookup failed for %s: %s", sym, e)

            entry_date_str = None
            days_held: int | None = None
            if entry and entry.get("timestamp"):
                try:
                    ts = entry["timestamp"]
                    entry_date = _date.fromisoformat(ts[:10]) if isinstance(ts, str) else None
                    if entry_date is not None:
                        entry_date_str = str(entry_date)
                        days_held = max(0, (today - entry_date).days)
                except (ValueError, TypeError):
                    pass

            try:
                tech_history = self.tech_store.get_history(sym, days=7)
            except Exception as e:
                logger.warning("position_history: tech history failed for %s: %s", sym, e)
                tech_history = []

            invalid_if, thesis = split_entry_reasoning(
                entry.get("reasoning") if entry else None)
            out[sym] = {
                "entry_date": entry_date_str,
                "entry_price": entry.get("price") if entry else None,
                "entry_reasoning": thesis[:280],
                "entry_invalid_if": invalid_if,
                "days_held": days_held,
                "tech_history": tech_history,
            }
        return out

    def _build_weekly_narrative(self) -> str:
        """L3a memory: last 7 evenings' daily_summary + daily_pnl, compact."""
        try:
            insights = self.db.get_recent_insights(limit=7)
        except Exception as e:
            logger.warning("weekly_narrative: insights fetch failed: %s", e)
            insights = []
        if not insights:
            return ""
        try:
            pnl_rows = self.db.get_daily_pnl(limit=14)
        except Exception:
            pnl_rows = []
        pnl_by_date = {r["date"]: r for r in pnl_rows}
        lines = []
        # insights come newest-first; display oldest→newest so the "arc" reads naturally
        for row in reversed(insights):
            d = row.get("date", "?")
            summary = (row.get("tomorrow_outlook") or row.get("lessons") or "").strip()
            if len(summary) > 220:
                summary = summary[:217] + "..."
            pnl = pnl_by_date.get(d) or {}
            _, ret = official_day_pnl(pnl)
            ret_str = f"{ret:+.2f}%" if isinstance(ret, (int, float)) else "n/a"
            risk = row.get("risk_rating", "?")
            lines.append(f"- {d}: {ret_str} ({risk}) — {summary}")
        return "\n".join(lines)

    def _build_macro_trajectory(self) -> str:
        """L3b memory: last 7 days of macro regime / confidence / target_invested_pct."""
        try:
            history = self.macro_store.load_history(days=7)
        except Exception as e:
            logger.warning("macro_trajectory: load_history failed: %s", e)
            history = []
        if not history:
            return ""
        lines = []
        for snap in history:
            d = snap.get("date", "?")
            regime = snap.get("regime", "?")
            conf = snap.get("confidence", "?")
            pg = snap.get("position_guidance") or {}
            target = pg.get("target_invested_pct", "?")
            lines.append(f"- {d}: {regime} ({conf}) → target {target}%")
        return "\n".join(lines)

    def _build_active_state_changes(self) -> str:
        """L3c memory: HIGH-conviction state_changes from the last 14 days, deduped."""
        try:
            changes = self.news_store.recent_state_changes(lookback_days=14, limit=8)
        except Exception as e:
            logger.warning("active_state_changes: news_store failed: %s", e)
            changes = []
        if not changes:
            return ""
        lines = []
        for ch in changes:
            d = ch.get("first_seen_date", "?")
            event = (ch.get("event") or "")[:160]
            symbols = ch.get("affected_symbols") or []
            syms = ", ".join(symbols[:6]) if symbols else "—"
            lines.append(f"- [{d}] {event} → {syms}")
        return "\n".join(lines)

    def _handle_ex_dividends(self, positions, run_id: str) -> list[dict]:
        """Lower stops by the upcoming dividend amount the day before ex-div.

        On ex-div day, the stock's open drops by approximately the dividend
        per share — a mechanical move, not a thesis break. A tight stop set
        against normal price action can trigger for no real reason and kick
        us out of a winner. This runs at midday the day BEFORE ex-div (at the
        end of morning on half days, when midday/close are skipped) and
        lowers each relevant position's stop by the dividend amount so the
        mechanical gap doesn't touch it.

        Idempotent per ET date: if we already adjusted this symbol today
        (tagged 'ex-div' in reasoning), skip. Detects "tomorrow is ex-div"
        in ET.
        """
        from datetime import timedelta as _td
        orders: list[dict] = []
        today = et_today()
        # NEXT TRADING day, not calendar tomorrow (2026-07-16 audit): sessions
        # only run Mon-Fri, so `today + 1 day` can never BE a Monday — every
        # Monday ex-div silently went unadjusted, and Friday's sessions (the
        # last chance to act) computed Saturday. Same hole for any ex-div the
        # day after a holiday. Fall back to calendar+1 if the calendar lookup
        # fails — degrading to today's behavior beats crashing the session.
        next_trading_day = today + _td(days=1)
        for _ in range(7):
            try:
                if self.broker.is_trading_day(next_trading_day):
                    break
            except Exception as e:  # noqa: BLE001
                logger.warning("ex-div: is_trading_day failed (%s) — falling back "
                               "to calendar+1", e)
                next_trading_day = today + _td(days=1)
                break
            next_trading_day += _td(days=1)

        for p in positions:
            if p.qty <= 0:
                continue
            # Check today's trades for a prior ex-div adjustment — idempotent
            try:
                today_trades = self.db.get_trades(
                    symbol=p.symbol, today_only=True, limit=20,
                )
            except Exception as e:
                logger.warning("ex-div: today trades lookup failed for %s: %s", p.symbol, e)
                continue
            already = any(
                (t.get("action") or "").upper() == "TRAIL_STOP"
                and "ex-div" in (t.get("reasoning") or "").lower()
                for t in today_trades
            )
            if already:
                continue

            try:
                div = self.market.get_upcoming_ex_dividend(p.symbol)
            except Exception as e:
                logger.warning("ex-div: fetch failed for %s: %s", p.symbol, e)
                continue
            if not div:
                continue
            div_date = div.get("date")
            if not (div_date and today < div_date <= next_trading_day):
                # Only act on the session BEFORE ex-div. On ex-div day itself
                # the gap has already happened at open — adjustment is too
                # late — and "day after" is wrong (the stock is re-pricing
                # back to normal vol). The window is (today, next_trading_day]
                # so a Monday ex-div is caught by Friday's sessions.
                continue
            amount = div.get("amount") or 0
            if amount <= 0:
                continue

            try:
                current_stop = self.broker.get_current_stop_price(p.symbol)
            except Exception as e:
                logger.warning("ex-div: get_current_stop_price failed for %s: %s", p.symbol, e)
                current_stop = None
            if current_stop is None or current_stop <= 0:
                continue  # nothing to adjust
            new_stop = round(current_stop - amount, 2)
            if new_stop <= 0 or new_stop >= p.current_price:
                logger.warning(
                    "ex-div: %s skipped — new_stop $%.2f not protective vs current $%.2f",
                    p.symbol, new_stop, p.current_price,
                )
                continue
            try:
                # Shift EVERY stop down by the dividend, preserving per-lot
                # levels/qty (audit round 2: with per-BUY GTC stops a
                # consolidating replace could TIGHTEN a wide lot's stop to
                # the tightest lot's level minus the dividend).
                order = self.broker.shift_stops_down(p.symbol, amount)
            except Exception as e:
                logger.error("ex-div: stop shift failed for %s: %s", p.symbol, e)
                continue
            if not order:
                continue
            try:
                self.db.insert_trade(
                    symbol=p.symbol, action="TRAIL_STOP", qty=p.qty,
                    price=new_stop,
                    reasoning=(
                        f"ex-div adjustment: ex-div {div['date']}, div ${amount:.4f}/share. "
                        f"Shifted {order.get('shifted', '?')} stop(s) down by the dividend "
                        f"(highest {current_stop:.2f} → {new_stop:.2f}) to absorb the "
                        f"mechanical open gap."
                    ),
                    run_id=run_id,
                    stop_loss=new_stop,
                    broker_order_id=order.get("id"),
                    fill_status="submitted",
                )
            except Exception as e:
                logger.warning("ex-div: audit log failed for %s: %s", p.symbol, e)
            if isinstance(order, dict):
                order.setdefault("action", "TRAIL_STOP")  # audit F5
            orders.append(order)
            logger.info(
                "Ex-div adjust: %s ex-div %s div $%.4f → stop $%.2f → $%.2f",
                p.symbol, div["date"], amount, current_stop, new_stop,
            )
        return orders

    def _auto_take_profit(self, positions, run_id: str,
                          profit_pct_trigger: float = 30.0,
                          trim_fraction: float = 0.15) -> list[dict]:
        """Auto-sell `trim_fraction` of any position up ≥ `profit_pct_trigger`%.

        Runs once per holding (detected by looking for a prior TAKE_PROFIT row
        in trades after the most recent BUY for that symbol). Defaults bias
        hard toward "let winners run" — auto-TP is a give-back guardrail, not
        an alpha-generating mechanism, and the LLM position_reviewer (which
        runs AFTER this) is the right place for thesis-aware trims.

        Earlier 15%/33% defaults were clipping early-innings multi-baggers:
        2026-04-30 GOOGL trim fired at +27% gain on the same morning that
        news_analyst flagged a HIGH bullish state change (AI capex split
        favoring Alphabet). The LLM reviewer's later read was "clearest hold,
        fast winner with reinforced thesis should keep running" — but auto-TP
        had already cut 28% of the position before the LLM got to vote.

        30%/15% defaults: only truly outsized single-name gains (30%+) trigger,
        and when triggered, the trim is a clip (15%) not a harvest (33%).
        Combined effect ~75% less auto-TP turnover. Backstops still in place:
        OTO stop, trailing stop, LLM reviewer at midday/close, hard daily-loss
        circuit breaker, evening thesis_health_review.
        """
        orders: list[dict] = []
        pending_protections: list[dict] = []
        sweeper = self._sweeper()
        core = self._core_beta()
        _skip_syms = {s for s in (
            getattr(sweeper, "symbol", None), getattr(core, "symbol", None),
        ) if s}
        for p in positions:
            if p.symbol in _skip_syms:
                continue   # rule-managed vehicles are never auto-trimmed
            if p.qty <= 0 or p.avg_entry <= 0:
                continue
            cost_basis = p.avg_entry * p.qty
            if cost_basis <= 0:
                continue
            pnl_pct = p.unrealized_pnl / cost_basis * 100
            if pnl_pct < profit_pct_trigger:
                continue
            # Did we already trim this holding? Look at trades newer than the
            # most recent BUY for this symbol. If a TAKE_PROFIT exists there,
            # skip.
            try:
                sym_trades = self.db.get_trades(symbol=p.symbol, limit=20)
            except Exception as e:
                logger.warning("auto_take_profit: trade history lookup failed for %s: %s", p.symbol, e)
                continue
            # Trades are newest-first; find the index of the most recent BUY
            # and check for TAKE_PROFIT rows AFTER it.
            recent_buy_idx = None
            for i, t in enumerate(sym_trades):
                if (
                    (t.get("action") or "").upper() == "BUY"
                    and self._trade_executed_or_pending(t)
                ):
                    recent_buy_idx = i
                    break
            if recent_buy_idx is None:
                # No prior BUY on record — odd; could be a pre-existing manual
                # position. Skip auto-TP to avoid touching things we didn't open.
                continue
            already_tp = any(
                (t.get("action") or "").upper() == "TAKE_PROFIT"
                and self._trade_executed_or_pending(t)
                for t in sym_trades[:recent_buy_idx]
            )
            if already_tp:
                continue

            # Compute trim qty. For integer holdings round down, min 1 share.
            trim_qty = p.qty * trim_fraction
            if float(p.qty).is_integer():
                trim_qty = max(1.0, float(int(trim_qty)))
            if trim_qty <= 0 or trim_qty >= p.qty:
                # Trimming the whole position isn't 'take-profit' — skip and
                # let the trailing stop handle that decision.
                continue
            sell_limit = round(p.current_price * 0.995, 2)
            # audit F1 review #1: snapshot -> persist WAL -> cancel, so
            # the recovery row is durable BEFORE any broker mutation.
            sale = self._submit_protected_sell(
                symbol=p.symbol, qty=trim_qty, limit_price=sell_limit,
                reference_price=p.current_price, position_qty_before_sell=p.qty,
                label="TAKE_PROFIT",
            )
            if sale is None:
                continue
            order, prot = sale
            pending_protections.append(prot)
            try:
                self.db.insert_trade(
                    symbol=p.symbol, action="TAKE_PROFIT", qty=trim_qty,
                    price=p.current_price,
                    reasoning=(
                        f"Auto take-profit: {pnl_pct:+.1f}% ≥ {profit_pct_trigger}%, "
                        f"trimming {trim_fraction * 100:.0f}% (remaining {p.qty - trim_qty:.0f} "
                        f"shares continue riding stop)"
                    ),
                    run_id=run_id,
                    broker_order_id=order.get("id"),
                    fill_status="submitted",
                )
            except Exception as e:
                logger.warning("auto_take_profit: audit log failed for %s: %s", p.symbol, e)
            orders.append(order)
            logger.info(
                "Auto take-profit: %s +%.1f%% → sold %s of %s @ limit $%.2f",
                p.symbol, pnl_pct, self._format_qty(trim_qty),
                self._format_qty(p.qty), sell_limit,
            )
        # Wait for each accepted sell to terminate, then reprotect on
        # actual residual or restore originals if the sell didn't fill.
        self._finalize_pending_protections(
            pending_protections, context="auto_take_profit",
        )
        return orders

    def _wait_for_midday_auto_tp_orders(self, auto_tp_orders: list[dict]) -> set[str]:
        """Wait briefly for midday auto take-profit sells and return symbols still in flight."""
        pending_symbols: set[str] = set()
        terminal_states = {
            "filled",
            "canceled",
            "cancelled",
            "expired",
            "rejected",
            "done_for_day",
            "replaced",
        }
        for order in auto_tp_orders:
            symbol = (order.get("symbol") or "").strip().upper()
            if not symbol:
                continue
            order_id = order.get("id")
            status = str(order.get("status") or "").lower()
            if order_id:
                try:
                    polled = self.broker.wait_for_order_terminal(order_id)
                    if polled:
                        status = str(polled).lower()
                except Exception as e:
                    logger.warning(
                        "Midday auto-TP wait failed for %s (%s): %s",
                        symbol, order_id, e,
                    )
            if status not in terminal_states:
                pending_symbols.add(symbol)
        if pending_symbols:
            logger.info(
                "Midday: blocking same-symbol LLM exits while auto take-profit is still in flight: %s",
                ", ".join(sorted(pending_symbols)),
            )
        return pending_symbols

    def _build_rm_recent_verdicts(self, limit: int = 5) -> str:
        """How RM has been judging PM's output over the last N sessions.

        PM reading this lets it self-calibrate: if RM has been scaling BUYs
        down for several runs in a row, PM has been oversizing — pull base
        allocations down before RM has to do it again.
        """
        import json
        try:
            rows = self.db.get_recent_agent_outputs(
                agent_name="risk_manager", limit=limit,
                before_date=session_date_key(),
            )
        except Exception as e:
            logger.warning("rm_recent_verdicts: DB fetch failed: %s", e)
            return ""
        if not rows:
            return ""
        lines = []
        for row in reversed(rows):  # oldest→newest
            ts = (row.get("timestamp") or "")[:10]
            try:
                data = load_logged_json(row.get("full_response"))
            except (json.JSONDecodeError, TypeError) as e:
                # PM's L5 layer reads RM history to self-calibrate.
                # Silently dropping a corrupt full_response row makes PM
                # see fewer verdicts than the DB actually contains and
                # the operator never knows. Surface it so a recurring
                # corruption pattern shows up in logs.
                logger.warning(
                    "rm_recent_verdicts: JSON parse failed for row %s: %s",
                    ts or "?", e,
                )
                continue
            if not isinstance(data, dict):
                continue
            approved = data.get("approved")
            mods = data.get("modifications") or []
            scale = data.get("scale_all_buys", 1.0)
            try:
                scale = float(scale) if scale is not None else 1.0
            except (TypeError, ValueError):
                scale = 1.0
            verdict = "APPROVED" if approved else "REJECTED"
            category = (data.get("reason_category") or "clean").strip()
            extras: list[str] = [f"cat={category}"]
            if scale < 1.0:
                extras.append(f"scale_all_buys={scale:.2f}")
            if mods:
                mod_syms = sorted({m.get("symbol", "?") for m in mods if isinstance(m, dict)})
                if mod_syms:
                    extras.append(f"mods on {', '.join(mod_syms)}")
            tag = f" [{'; '.join(extras)}]"
            reason = (data.get("reasoning") or "")[:140].strip().replace("\n", " ")
            lines.append(f"- {ts}: {verdict}{tag} — {reason}")
        return "\n".join(lines)

    def _build_pm_recent_decisions(self, limit: int = 3) -> str:
        """PM's own last N decision sets — used to spot flip-flopping against itself."""
        import json
        try:
            rows = self.db.get_recent_agent_outputs(
                agent_name="portfolio_manager", limit=limit,
                before_date=session_date_key(),
            )
        except Exception as e:
            logger.warning("pm_recent_decisions: DB fetch failed: %s", e)
            return ""
        if not rows:
            return ""
        lines = []
        for row in reversed(rows):  # oldest→newest
            ts = (row.get("timestamp") or "")[:10]
            try:
                data = load_logged_json(row.get("full_response"))
            except (json.JSONDecodeError, TypeError) as e:
                # PM's L6 layer reads its own recent decision history to
                # spot flip-flops. A silent skip on JSON corruption hides
                # the gap; same fix as L5 / L3d / L3f builders.
                logger.warning(
                    "pm_recent_decisions: JSON parse failed for row %s: %s",
                    ts or "?", e,
                )
                continue
            if not isinstance(data, dict):
                continue
            # Phase 2: new schema emits `targets` (target weights + thesis);
            # older logs in the DB carry `decisions` (legacy TradeDecision).
            # Parse whichever is present so PM reads a unified history.
            targets = data.get("targets") or []
            decisions = data.get("decisions") or []
            summary_parts: list[str] = []
            if targets:
                for t in targets[:8]:
                    if not isinstance(t, dict):
                        continue
                    sym = t.get("symbol", "?")
                    w = t.get("target_weight_pct", "?")
                    conv = (t.get("conviction") or "?")[0]
                    summary_parts.append(f"{sym}→{w}%({conv})")
            elif decisions:
                for d in decisions[:8]:
                    if not isinstance(d, dict):
                        continue
                    act = d.get("action", "?")
                    sym = d.get("symbol", "?")
                    alloc = d.get("allocation_pct", "?")
                    summary_parts.append(f"{act} {sym} {alloc}%")
            if not summary_parts:
                lines.append(f"- {ts}: (no trades that day)")
                continue
            rc = data.get("reasoning_chain") or {}
            sizing = (rc.get("sizing_logic") or "")[:160].strip().replace("\n", " ")
            continuity = (rc.get("continuity_check") or "")[:160].strip().replace("\n", " ")
            line = f"- {ts}: {'; '.join(summary_parts)}"
            if sizing:
                line += f"\n    sizing: {sizing}"
            if continuity:
                line += f"\n    continuity: {continuity}"
            lines.append(line)
        return "\n".join(lines)

    def _build_projected_portfolio(
        self,
        positions,
        analyses: list[TechAnalysisResult],
        total_value: float,
        default_buy_pct: float = 5.0,
    ) -> str:
        """Preview of the book if PM rubber-stamped every BUY-rated TA candidate.

        Surfaces sector concentration BEFORE PM writes decisions, so it can
        self-correct instead of waiting for RM or the hard sector cap to flag
        it. Kept simple on purpose: no correlation math here (that's RM's
        correlation_cluster advisory). Just current vs projected sector mix.
        """
        from src.execution.broker import _get_sector
        from src.risk.rules import _effective_multiplier, _gross_multiplier
        if total_value <= 0:
            return ""
        buy_candidates = [
            a for a in analyses
            if a.rating in ("buy", "strong_buy") and a.entry_price
        ]
        if not positions and not buy_candidates:
            return ""

        cached_sectors = dict(getattr(self, "_last_symbol_sectors", {}))

        def _resolve_sector(symbol: str, fallback: str | None = None) -> str:
            sector = (fallback or "").strip() if fallback else ""
            if sector and sector != "Unknown":
                cached_sectors[symbol] = sector
                return sector

            sector = cached_sectors.get(symbol, "")
            if sector and sector != "Unknown":
                return sector

            sector = _get_sector(symbol) or "Unknown"
            if sector != "Unknown":
                cached_sectors[symbol] = sector
            return sector

        current_net = sum(p.market_value * _effective_multiplier(p.symbol) for p in positions)
        current_invested_pct = abs(current_net) / total_value * 100
        sector_gross: dict[str, float] = {}
        for p in positions:
            sec = _resolve_sector(p.symbol, p.sector)
            gross = p.market_value * _gross_multiplier(p.symbol)
            sector_gross[sec] = sector_gross.get(sec, 0.0) + gross

        proj_net = current_net
        proj_sector = dict(sector_gross)
        unresolved_symbols: list[str] = []
        for a in buy_candidates:
            raw = total_value * (default_buy_pct / 100)
            proj_net += raw * _effective_multiplier(a.symbol)
            sec = _resolve_sector(a.symbol)
            if sec == "Unknown":
                unresolved_symbols.append(a.symbol)
            proj_sector[sec] = proj_sector.get(sec, 0.0) + raw * _gross_multiplier(a.symbol)
        proj_invested_pct = abs(proj_net) / total_value * 100
        self._last_symbol_sectors = cached_sectors

        def _sector_line(sector_dict: dict[str, float]) -> str:
            if not sector_dict:
                return "(empty)"
            sorted_secs = sorted(sector_dict.items(), key=lambda kv: -kv[1])[:5]
            return ", ".join(f"{s} {v / total_value * 100:.0f}%" for s, v in sorted_secs)

        lines = [
            f"- Current: {current_invested_pct:.0f}% net invested · sectors: {_sector_line(sector_gross)}",
        ]
        if buy_candidates:
            n = len(buy_candidates)
            shown = [a.symbol for a in buy_candidates[:8]]
            tail = f" +{n - 8} more" if n > 8 else ""
            lines.append(
                f"- If you allocate {default_buy_pct:.0f}% to each of {n} BUY-rated candidate(s) "
                f"({', '.join(shown)}{tail}):"
            )
            lines.append(
                f"    → {proj_invested_pct:.0f}% net invested · sectors: {_sector_line(proj_sector)}"
            )
            overweight = [
                s for s, v in proj_sector.items()
                if v / total_value * 100 > 35 and s != "Unknown"
            ]
            if overweight:
                lines.append(
                    f"    ⚠ Sectors near/over 35% cap: {', '.join(sorted(overweight))}"
                )
            if unresolved_symbols:
                unique = list(dict.fromkeys(unresolved_symbols))
                lines.append(
                    "    ⚠ Sector unresolved for: "
                    f"{', '.join(unique)} — projected mix may understate concentration."
                )
        return "\n".join(lines)

    def _build_recent_sells_for_grading(
        self, lookback_days: int = 2,
        symbols_bars: dict | None = None,
    ) -> list[dict]:
        """Return recent SELL-family trades joined with current quote for grading.

        Used by evening to produce `sell_decisions_assessment`. For each SELL
        in the window, we fetch the current price and compute pct move since
        the sell — positive means we left money on the table, negative means
        the exit saved capital. Broker lookup errors fall back to 0% (log).
        """
        try:
            all_rows = self.db.get_trades(limit=200, executed_only=True)
        except Exception as e:
            logger.warning("recent_sells: db fetch failed: %s", e)
            return []
        if not all_rows:
            return []
        from datetime import date as _date, timedelta as _td
        cutoff = et_today() - _td(days=lookback_days)
        # REDUCE = midday reviewer trim (discretionary partial exit — a SELL
        # decision the reviewer owns and should be graded on). TAKE_PROFIT
        # stays out because it's rule-based, not a reviewer decision.
        # Belt (audit round 2): the vehicle also exits under EMERGENCY_SELL
        # when the breaker liquidates everything — filter by SYMBOL here,
        # mirroring _build_post_exit_reality, so parking churn never reaches
        # the grading loop under any action name.
        sweeper = self._sweeper()
        sweep_symbol = sweeper.symbol if sweeper is not None else None
        core = self._core_beta()
        core_symbol = core.symbol if core is not None else None
        sell_actions = ("SELL", "EMERGENCY_SELL", "FORCE_DELEVER", "REDUCE")
        out: list[dict] = []
        for row in all_rows:
            action = row.get("action") or ""
            if not (action in sell_actions or action.startswith("PARTIAL_SELL")):
                continue
            ts = row.get("timestamp") or ""
            try:
                sell_date = _date.fromisoformat(ts[:10])
            except ValueError:
                continue
            if sell_date < cutoff:
                continue
            sym = row.get("symbol")
            if sweep_symbol is not None and sym == sweep_symbol:
                continue   # parking churn is not a graded decision
            if core_symbol is not None and sym == core_symbol:
                continue   # rule-managed beta is not a graded decision
            sell_price = float(row.get("fill_price") or row.get("price") or 0) or 0.0
            if not sym or sell_price <= 0:
                continue
            # Current price: prefer live broker quote; degrade to position map;
            # degrade to last known OHLCV close.
            curr = 0.0
            try:
                curr = float(self.broker.get_latest_price(sym) or 0) or 0.0
            except Exception as e:
                logger.warning("recent_sells: latest price failed for %s: %s", sym, e)
            if curr <= 0:
                bars = (symbols_bars or {}).get(sym) or []
                if bars:
                    curr = float(bars[-1].close or 0)
            pct = ((curr / sell_price - 1) * 100) if (curr > 0 and sell_price > 0) else 0.0
            out.append({
                "symbol": sym,
                "sell_date": str(sell_date),
                "sell_price": sell_price,
                "current_price": round(curr, 2) if curr else 0.0,
                "pct_move_since_sell": round(pct, 2),
                "reasoning": row.get("reasoning") or "",
            })
        # Newest first, cap to avoid bloating the evening prompt
        out.sort(key=lambda r: r["sell_date"], reverse=True)
        return out[:10]

    # Deterministic SELL tape grade (audit 2026-12 #34). Thresholds are in
    # ATR units of the move since exit RELATIVE to SPY: a name that out-ran
    # the index by ≥1.5 ATR after we sold was sold early; ≥3 ATR, wrongly.
    #
    # Measured at MATURITY, at read time (`_build_trade_grade_summary`), never
    # at evening: evening grades a sell 0-2 days after the exit, when there is
    # no post-exit SPY bar yet — the SPY leg collapsed to 0 and a pure beta
    # day graded as "premature" (review of the #34 change). So the grade only
    # exists once both the stock and SPY have ≥ _TAPE_HORIZON_DAYS daily bars
    # after the sell date, and both legs are marked at the SAME bar date's
    # close. Younger sells carry no tape grade; the reviewer falls back to
    # the evening LLM grade for them.
    _TAPE_HORIZON_DAYS = 5
    _TAPE_PREMATURE_ATR = 1.5
    _TAPE_WRONG_ATR = 3.0
    _TAPE_FALLBACK_ATR_PCT = 2.0   # when bars are too short for ATR14
    # Sells in the reviewer's 14-insight window are up to ~1 month old; the
    # bars must also cover the 15 pre-exit sessions ATR14 needs.
    _TAPE_BARS_LOOKBACK_DAYS = 90
    # Bound the read-time broker calls (one get_bars per distinct symbol).
    _TAPE_MAX_SYMBOLS = 20
    # 5 trading days can't have elapsed in fewer calendar days than this —
    # cheap pre-filter so young sells never trigger a bar fetch.
    _TAPE_MIN_CALENDAR_AGE_DAYS = 7

    @staticmethod
    def _atr_pct(bars, ref_price: float, period: int = 14) -> float | None:
        """ATR(period) of daily bars as % of ref_price (None if too short)."""
        if not bars or len(bars) < period + 1 or ref_price <= 0:
            return None
        trs = []
        for prev, cur in zip(bars[-period - 1:-1], bars[-period:]):
            try:
                trs.append(max(cur.high - cur.low, abs(cur.high - prev.close),
                               abs(cur.low - prev.close)))
            except (TypeError, AttributeError):
                return None
        return sum(trs) / len(trs) / ref_price * 100

    def _compute_sell_tape_grade(
        self, sell: dict, spy_bars: list, bars: list | None = None,
    ) -> dict | None:
        """Matured tape grade for one SELL (`symbol`, `sell_date`,
        `sell_price`). Stock leg: sell fill → close of the t+5 trading-day
        bar; SPY leg: SPY close on the sell date → SPY close on that SAME
        t+5 bar date. Returns None — never a partial measurement — when
        either leg lacks the bars (sell younger than t+5, SPY bar missing
        for the date, unusable inputs). `bars` = the symbol's daily bars
        when the caller already has them, else fetched from the broker."""
        from datetime import date as _date
        sym = sell.get("symbol")
        try:
            sell_px = float(sell.get("sell_price") or 0)
            sell_day = _date.fromisoformat(str(sell.get("sell_date"))[:10])
        except (TypeError, ValueError):
            return None
        if not sym or sell_px <= 0:
            return None
        if bars is None:
            try:
                bars = self.broker.get_bars(
                    sym, lookback_days=self._TAPE_BARS_LOOKBACK_DAYS)
            except Exception:  # noqa: BLE001
                bars = []
        bars = bars if isinstance(bars, list) else []
        upto = [b for b in bars if getattr(b, "date", None) and b.date <= sell_day]
        after = [b for b in bars if getattr(b, "date", None) and b.date > sell_day]
        if len(after) < self._TAPE_HORIZON_DAYS:
            return None    # not matured — no grade rather than a partial one
        t5 = after[self._TAPE_HORIZON_DAYS - 1]
        spy_by_date = {b.date: b for b in (spy_bars or [])
                       if getattr(b, "date", None)}
        spy_t5 = spy_by_date.get(t5.date)
        spy_upto = [b for d, b in sorted(spy_by_date.items()) if d <= sell_day]
        if spy_t5 is None or not spy_upto:
            return None    # no SPY data point → no beta adjustment → no grade
        try:
            px_now = float(t5.close)
            spy_now = float(spy_t5.close)
            spy_ref = float(spy_upto[-1].close)
        except (TypeError, ValueError):
            return None
        if px_now <= 0 or spy_now <= 0 or spy_ref <= 0:
            return None
        move = (px_now / sell_px - 1) * 100
        spy_move = (spy_now / spy_ref - 1) * 100
        rel = move - spy_move
        atr = self._atr_pct(upto, sell_px)
        unit = atr if atr and atr > 0 else self._TAPE_FALLBACK_ATR_PCT
        if rel >= self._TAPE_WRONG_ATR * unit:
            grade = "wrong"
        elif rel >= self._TAPE_PREMATURE_ATR * unit:
            grade = "premature"
        else:
            grade = "correct"
        return {
            "tape_grade": grade,
            "tape_move_vs_spy_pct": round(rel, 2),
            "tape_atr_pct": round(atr, 2) if atr else None,
            "tape_horizon_days": self._TAPE_HORIZON_DAYS,
        }

    def _attach_tape_grades(self, sell_grades: list, recent_sells: list) -> list:
        """Strip any tape_* values the LLM put on its SellGrades before they
        are persisted — those fields are code-owned. Evening grades a sell
        0-2 days after the exit, too early for the t+5 tape measurement,
        so nothing is computed here: `_build_trade_grade_summary` measures
        each sell at read time once it has matured. `recent_sells` is kept
        for call-site symmetry. Never raises."""
        blank = {"tape_grade": None, "tape_move_vs_spy_pct": None,
                 "tape_atr_pct": None, "tape_horizon_days": None}
        out = []
        for g in sell_grades or []:
            try:
                out.append(g.model_copy(update=blank))
            except Exception:  # noqa: BLE001
                out.append(g)
        return out if sell_grades else sell_grades

    @staticmethod
    def _backfill_market_relative(buy_grades: list, recent_buys: list) -> list:
        """Fill `BuyGrade.market_relative_move_pct` (when the LLM left it
        None) from the Python-computed `recent_buys` rows. Key = (symbol,
        buy_date); falls back to symbol-only when the LLM reformatted the
        date. Pure — returns a new list of (possibly copied) grades."""
        by_key: dict = {}
        by_sym: dict = {}
        for r in recent_buys or []:
            if not isinstance(r, dict):
                continue
            rel = r.get("market_relative_move_pct")
            if rel is None:
                continue
            sym = (r.get("symbol") or "").upper()
            by_key[(sym, str(r.get("buy_date") or ""))] = rel
            by_sym.setdefault(sym, rel)
        out = []
        filled = 0
        for g in buy_grades or []:
            if getattr(g, "market_relative_move_pct", None) is not None:
                out.append(g)
                continue
            sym = (getattr(g, "symbol", "") or "").upper()
            rel = by_key.get((sym, str(getattr(g, "buy_date", "") or "")))
            if rel is None:
                rel = by_sym.get(sym)
            if rel is None:
                out.append(g)
                continue
            out.append(g.model_copy(update={"market_relative_move_pct": rel}))
            filled += 1
        if filled:
            logger.info("market_relative back-fill: %d buy grade(s) filled", filled)
        return out

    def _build_recent_buys_for_grading(
        self, lookback_days: int = 5,
        symbols_bars: dict | None = None,
    ) -> list[dict]:
        """Mirror of `_build_recent_sells_for_grading` for entry quality.

        For each executed BUY in the window, compute the pct move since
        entry vs current price. Positive = entry still in the money (so
        far); negative = entry is underwater. Lookback is wider than
        SELLs (5d vs 2d) because BUY outcomes take longer to reveal.

        Also injects `market_relative_move_pct` per BUY = (our move) −
        (SPY move over same dates). The evening analyst reads this to
        decide whether a losing BUY was alpha-destruction (we
        under-performed the tape → NEGATIVE number, e.g. -6.0 = we lagged
        SPY by 6 pp) vs systemic drawdown (market fell with us → ~0).
        Sign: `market_relative = pct_move_since_buy − spy_pct_move`.
        Fetched once upfront so we don't round-trip SPY bars per BUY.
        """
        try:
            all_rows = self.db.get_trades(limit=200, executed_only=True)
        except Exception as e:
            logger.warning("recent_buys: db fetch failed: %s", e)
            return []
        if not all_rows:
            return []
        from datetime import date as _date, timedelta as _td
        cutoff = et_today() - _td(days=lookback_days)
        # SPY bars once — used to compute market_relative_move_pct per BUY.
        # Pad the lookback to cover the oldest BUY date + weekends.
        spy_close_by_date: dict[str, float] = {}
        spy_latest_close: float = 0.0
        try:
            spy_bars = self.market.get_ohlcv(
                "SPY", lookback_days=max(lookback_days + 5, 12)
            )
            for b in spy_bars or []:
                try:
                    spy_close_by_date[str(b.date)] = float(b.close)
                except (AttributeError, TypeError, ValueError):
                    continue
            if spy_bars:
                try:
                    spy_latest_close = float(spy_bars[-1].close)
                except (AttributeError, TypeError, ValueError):
                    spy_latest_close = 0.0
        except Exception as e:
            logger.warning("recent_buys: SPY bars fetch failed (relative-move disabled): %s", e)
        # audit round 2: get_ohlcv's end is exclusive, so bars stop at
        # YESTERDAY's close — while the stock leg uses a LIVE quote. For a
        # same-day BUY that mismatch made spy_pct read 0.0 and every
        # market_relative grade compare a live price against a stale
        # benchmark. Same-instant legs: prefer the live SPY quote.
        try:
            spy_live = float(self.broker.get_latest_price("SPY") or 0) or 0.0
            if spy_live > 0:
                spy_latest_close = spy_live
        except Exception as e:  # noqa: BLE001
            logger.warning("recent_buys: live SPY quote failed (using last close): %s", e)
        out: list[dict] = []
        seen_symbols: set[str] = set()  # dedupe multiple buys on same symbol — use latest
        for row in all_rows:
            action = (row.get("action") or "").upper()
            if action != "BUY":
                continue
            ts = row.get("timestamp") or ""
            try:
                buy_date = _date.fromisoformat(ts[:10])
            except ValueError:
                continue
            if buy_date < cutoff:
                continue
            sym = row.get("symbol")
            buy_price = float(row.get("fill_price") or row.get("price") or 0) or 0.0
            if not sym or buy_price <= 0:
                continue
            if sym in seen_symbols:
                continue  # only surface latest BUY per symbol
            seen_symbols.add(sym)
            curr = 0.0
            try:
                curr = float(self.broker.get_latest_price(sym) or 0) or 0.0
            except Exception as e:
                logger.warning("recent_buys: latest price failed for %s: %s", sym, e)
            if curr <= 0:
                bars = (symbols_bars or {}).get(sym) or []
                if bars:
                    curr = float(bars[-1].close or 0)
            pct = ((curr / buy_price - 1) * 100) if (curr > 0 and buy_price > 0) else 0.0
            # SPY return over the same window → alpha-destruction vs systemic
            # drawdown disambiguation. Match buy_date to the nearest SPY close
            # (buy_date might not be a trading day if fill timestamp rolled
            # over into an ET weekend), walking backward up to 5 days.
            spy_entry_close = 0.0
            if spy_close_by_date and spy_latest_close > 0:
                probe = buy_date
                for _ in range(6):
                    got = spy_close_by_date.get(str(probe))
                    if got:
                        spy_entry_close = got
                        break
                    probe = probe - _td(days=1)
            if spy_entry_close > 0 and spy_latest_close > 0:
                spy_pct = (spy_latest_close / spy_entry_close - 1) * 100
                market_relative = round(pct - spy_pct, 2)
            else:
                market_relative = None
            out.append({
                "symbol": sym,
                "buy_date": str(buy_date),
                "buy_price": buy_price,
                "current_price": round(curr, 2) if curr else 0.0,
                "pct_move_since_buy": round(pct, 2),
                "market_relative_move_pct": market_relative,
                "reasoning": row.get("reasoning") or "",
            })
        out.sort(key=lambda r: r["buy_date"], reverse=True)
        return out[:10]

    # Neutral bands for scoring `tomorrow_bias` against SPY (%). About 44% of
    # SPY sessions fall inside ±0.5%; ±1.5% is the 5-session equivalent.
    _OUTLOOK_BAND_1D = 0.5
    _OUTLOOK_BAND_5D = 1.5

    def _session_closed_today(self) -> bool:
        """True once today's regular session has closed (half days included).
        Calendar unavailable → the regular 16:00 ET close, which is never
        earlier than the real one."""
        from datetime import datetime as _dt
        now = et_now()
        close = None
        try:
            close = self.broker.get_session_close()
        except Exception as e:  # noqa: BLE001
            logger.warning("session close lookup failed (assuming 16:00 ET): %s", e)
        if not isinstance(close, _dt):
            close = now.replace(hour=16, minute=0, second=0, microsecond=0)
        return now >= close

    def _completed_spy_closes(self, since: date) -> list[tuple[date, float]]:
        """Raw SPY daily closes from `since` through the last COMPLETED
        session, oldest first; [] when unavailable."""
        today = et_today()
        try:
            closes = self.market.get_unadjusted_closes("SPY", since, today)
            if not isinstance(closes, list):
                return []
            if closes and closes[-1][0] >= today and not self._session_closed_today():
                closes = [c for c in closes if c[0] < today]
            return closes
        except Exception as e:  # noqa: BLE001
            logger.warning("outlook_calibration: SPY closes unavailable: %s", e)
            return []

    def _build_recent_outlook_calibration(self, lookback: int = 10) -> dict:
        """Evening's self-calibration — pairs its own past `tomorrow_bias`
        predictions with what SPY did next (raw price return, close to close).

        The bias is a call on the MARKET, so SPY is the only benchmark. It
        used to be scored on daily_pnl.daily_return_pct, but the book is
        mostly T-bills: NAV sat inside the neutral band on ~70% of sessions,
        so "neutral" won by default and correct bearish calls scored 0%.
        NAV's return rides along as `nav_return_pct`, information only.

        Returns a dict:
        {
          "samples": [{date, predicted_bias, predicted_conviction,
                       actual_return_pct (SPY next session), matched: bool,
                       fwd5_return_pct (SPY 5 sessions, compounded),
                       trend_matched, nav_return_pct}, ...],
          "bullish_hit_rate_pct": float | None,
          "bearish_hit_rate_pct": float | None,
          "high_conviction_hit_rate_pct": float | None,
          "n": int,
        }
        Empty when there aren't enough pairs (first N days of run). When SPY
        closes are missing the scorecard is withheld (`spy_unavailable`),
        never scored on NAV instead.

        "Matched": bullish = SPY above the band, bearish = below it, neutral =
        inside it (±0.5% next session, ±1.5% over 5 sessions).
        """
        try:
            insights = self.db.get_recent_insights(limit=lookback + 5)
        except Exception as e:
            logger.warning("outlook_calibration: insights fetch failed: %s", e)
            return {"samples": [], "n": 0}
        if not insights:
            return {"samples": [], "n": 0}

        from datetime import date as _date, timedelta as _td
        dated: list[tuple[_date, dict]] = []
        for ins in insights:
            try:
                dated.append((_date.fromisoformat(ins.get("date") or ""), ins))
            except ValueError:
                continue
        if not dated:
            return {"samples": [], "n": 0}

        spy = self._completed_spy_closes(min(d for d, _ in dated) - _td(days=7))
        if len(spy) < 2:
            logger.warning("outlook_calibration: no SPY closes — scorecard withheld")
            return {"samples": [], "n": 0, "spy_unavailable": True}
        spy_dates = [d for d, _ in spy]
        spy_px = [px for _, px in spy]

        try:
            pnl_rows = self.db.get_daily_pnl(limit=lookback + 10)
        except Exception as e:
            logger.warning("outlook_calibration: daily_pnl fetch failed: %s", e)
            pnl_rows = []
        nav_by_date = {r["date"]: official_day_pnl(r)[1] for r in (pnl_rows or [])}

        def _hit(bias: str, ret: float, band: float) -> bool:
            if bias == "bullish":
                return ret > band
            if bias == "bearish":
                return ret < -band
            return -band <= ret <= band

        import bisect
        # Sessions our own ledger recorded but Yahoo returned no close for: a
        # return across one of them spans more sessions than its label says.
        missing_spy = sorted(
            set(nav_by_date) - {d.isoformat() for d in spy_dates}
        )

        def _crosses_gap(start: date, end: date) -> bool:
            return any(start.isoformat() < d < end.isoformat() for d in missing_spy)

        samples: list[dict] = []
        for pred_date, ins in dated:
            # tomorrow_bias written on evening D predicts the next session.
            # Without D's own close the return would span two sessions — skip.
            i = bisect.bisect_right(spy_dates, pred_date)
            if i == 0 or spy_dates[i - 1] != pred_date or i >= len(spy_px):
                continue
            if _crosses_gap(pred_date, spy_dates[i]):
                continue
            base = spy_px[i - 1]
            actual = (spy_px[i] / base - 1) * 100
            # 5-session forward return — the trend/direction metric. The
            # next-day return is NOISE in a trending tape. Withheld (None)
            # until the FULL 5-session window has resolved.
            fwd5 = None
            if i + 4 < len(spy_px) and not _crosses_gap(pred_date, spy_dates[i + 4]):
                fwd5 = (spy_px[i + 4] / base - 1) * 100
            bias = (ins.get("tomorrow_bias") or "neutral").lower()
            conv = (ins.get("tomorrow_conviction") or "medium").lower()
            matched = _hit(bias, actual, self._OUTLOOK_BAND_1D)
            trend_matched = (
                None if fwd5 is None else _hit(bias, fwd5, self._OUTLOOK_BAND_5D)
            )
            nav = nav_by_date.get(spy_dates[i].isoformat())
            samples.append({
                "date": pred_date.isoformat(),
                "predicted_bias": bias,
                "predicted_conviction": conv,
                "actual_return_pct": round(actual, 2),
                "matched": matched,
                "fwd5_return_pct": round(fwd5, 2) if fwd5 is not None else None,
                "trend_matched": trend_matched,
                "nav_return_pct": (
                    round(nav, 2) if isinstance(nav, (int, float)) else None
                ),
            })
            if len(samples) >= lookback:
                break

        n = len(samples)
        def _rate(filter_fn):
            eligible = [s for s in samples if filter_fn(s)]
            if not eligible:
                return None
            return round(100 * sum(1 for s in eligible if s["matched"]) / len(eligible), 1)

        def _trend_rate(filter_fn):
            # Only over samples with a resolved 5-session forward window.
            eligible = [s for s in samples if filter_fn(s) and s.get("trend_matched") is not None]
            if not eligible:
                return None
            return round(100 * sum(1 for s in eligible if s["trend_matched"]) / len(eligible), 1)

        return {
            "samples": samples,
            "n": n,
            # Next-day hit rates — NOISE filter; do not read as a directional verdict.
            "overall_hit_rate_pct": _rate(lambda s: True),
            "bullish_hit_rate_pct": _rate(lambda s: s["predicted_bias"] == "bullish"),
            "bearish_hit_rate_pct": _rate(lambda s: s["predicted_bias"] == "bearish"),
            "neutral_hit_rate_pct": _rate(lambda s: s["predicted_bias"] == "neutral"),
            "high_conviction_hit_rate_pct": _rate(lambda s: s["predicted_conviction"] == "high"),
            "low_conviction_hit_rate_pct": _rate(lambda s: s["predicted_conviction"] == "low"),
            # 5-session forward (trend) hit rates — the real directional scorecard.
            "overall_trend_hit_rate_pct": _trend_rate(lambda s: True),
            "bullish_trend_hit_rate_pct": _trend_rate(lambda s: s["predicted_bias"] == "bullish"),
            "bearish_trend_hit_rate_pct": _trend_rate(lambda s: s["predicted_bias"] == "bearish"),
        }

    def _build_trade_grade_summary(self, lookback_days: int = 14) -> dict:
        """Aggregate evening's structured sell_grades + buy_grades over N days.

        Feeds position_reviewer so it can see patterns like "you marked 5 of
        7 recent SELLs as premature" and lean patient today. Reads the new
        JSON columns on insights (introduced 2026-04-19); pre-v2 rows return
        NULL → treated as empty, summary gracefully degrades.

        Returns {
            "n_sells": int, "n_buys": int,
            "sell_counts": {"correct": int, "premature": int, "wrong": int},
            "buy_counts":  {"correct": int, "premature": int, "wrong": int},
            "repeat_premature_symbols": [str, ...],   # symbol premature >= 2×
            "repeat_wrong_symbols":     [str, ...],
        }
        """
        import json as _json
        empty = {
            "n_sells": 0, "n_buys": 0,
            "sell_counts": {"correct": 0, "premature": 0, "wrong": 0},
            "buy_counts":  {"correct": 0, "premature": 0, "wrong": 0},
            "repeat_premature_symbols": [],
            "repeat_wrong_symbols": [],
        }
        def _with_reality(base: dict) -> dict:
            # The deterministic post-exit block must ride along even when
            # nightly grades are absent/corrupt — it's tape-derived, not
            # grade-derived, and it's the part the grader can't sugar-coat.
            try:
                base["post_exit_reality"] = self._build_post_exit_reality(
                    lookback_days=max(lookback_days, 14),
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("post_exit_reality failed (summary degrades): %s", e)
                base["post_exit_reality"] = None
            return base

        try:
            rows = self.db.get_recent_insights(limit=lookback_days + 5)
        except Exception as e:
            logger.warning("trade_grade_summary: insights fetch failed: %s", e)
            return _with_reality(empty)
        if not rows:
            return _with_reality(empty)

        sell_counts = {"correct": 0, "premature": 0, "wrong": 0}
        llm_sell_counts = {"correct": 0, "premature": 0, "wrong": 0}
        n_tape_graded = 0
        buy_counts = {"correct": 0, "premature": 0, "wrong": 0}
        sell_premature_by_symbol: dict[str, int] = {}
        sell_wrong_by_symbol: dict[str, int] = {}

        def _load(col: str, row: dict) -> list[dict]:
            raw = row.get(col)
            if not raw:
                return []
            try:
                v = _json.loads(raw)
            except (TypeError, ValueError) as exc:
                # Silent degradation here previously hid real data loss — if
                # evening wrote grades but they can't be parsed back, the
                # position_reviewer was reading n_sells=0 and silently losing
                # the SELL-discipline feedback loop. Warn loudly so the next
                # evening run can regenerate and we can see the symptom.
                preview = (raw if isinstance(raw, str) else str(raw))[:120]
                logger.warning(
                    "_build_trade_grade_summary: failed to parse insights[%s] "
                    "(row date=%s): %s — preview=%r",
                    col, row.get("date", "?"), exc, preview,
                )
                return []
            if not isinstance(v, list):
                logger.warning(
                    "_build_trade_grade_summary: insights[%s] (row date=%s) "
                    "expected list, got %s — ignoring",
                    col, row.get("date", "?"), type(v).__name__,
                )
                return []
            return v

        rows_in_window = rows[:lookback_days]  # newest first from get_recent_insights

        # audit 2026-12 #34 (review fix): the tape grade is measured HERE, at
        # read time, once a sell has ≥ t+5 post-exit bars for both the stock
        # and SPY — evening sees each sell only 0-2 days after the exit, too
        # early to measure it. Bars are fetched lazily, once per symbol, only
        # for sells old enough to have matured, and capped.
        from datetime import date as _date, timedelta as _td
        tape_age_cutoff = et_today() - _td(days=self._TAPE_MIN_CALENDAR_AGE_DAYS)
        bars_cache: dict[str, list] = {}
        spy_cache: list = []
        spy_loaded = [False]

        def _get_bars(sym: str) -> list | None:
            if sym in bars_cache:
                return bars_cache[sym]
            if len(bars_cache) >= self._TAPE_MAX_SYMBOLS:
                return None
            try:
                b = self.broker.get_bars(
                    sym, lookback_days=self._TAPE_BARS_LOOKBACK_DAYS)
            except Exception as exc:  # noqa: BLE001
                logger.warning("tape grade: bars for %s failed: %s", sym, exc)
                b = []
            bars_cache[sym] = b if isinstance(b, list) else []
            return bars_cache[sym]

        def _tape_grade_for(g: dict) -> str | None:
            # A persisted grade counts only if it was measured at maturity.
            stored = g.get("tape_grade")
            if stored in sell_counts and (g.get("tape_horizon_days") or 0) >= \
                    self._TAPE_HORIZON_DAYS:
                return stored
            sym = (g.get("symbol") or "").upper()
            try:
                sell_day = _date.fromisoformat(str(g.get("sell_date"))[:10])
            except (TypeError, ValueError):
                return None
            if not sym or sell_day > tape_age_cutoff:
                return None
            bars = _get_bars(sym)
            if not bars:
                return None
            if not spy_loaded[0]:
                spy_loaded[0] = True
                try:
                    sb = self.broker.get_bars(
                        "SPY", lookback_days=self._TAPE_BARS_LOOKBACK_DAYS)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("tape grade: SPY bars failed: %s", exc)
                    sb = []
                spy_cache.extend(sb if isinstance(sb, list) else [])
            if not spy_cache:
                return None
            try:
                tape = self._compute_sell_tape_grade(g, spy_cache, bars=bars)
            except Exception as exc:  # noqa: BLE001
                logger.warning("tape grade failed for %s: %s", sym, exc)
                return None
            return (tape or {}).get("tape_grade")
        # One SELL, one vote. `_build_recent_sells_for_grading` uses a 2-day
        # window with no already-graded filter, so evening re-grades the same
        # trade on 2-3 consecutive nights and each re-grade used to count as an
        # independent sell — inflating the premature/wrong counts that drive
        # the reviewer's patience tilt (2026-07-16 audit; the production
        # insights rows show the duplicates). Rows arrive newest-first, so the
        # FIRST grade seen for a (symbol, sell_date) is the freshest — and the
        # one with the most post-exit price history behind it.
        seen_sells: set[tuple] = set()
        for row in rows_in_window:
            for g in _load("sell_grades_json", row):
                if not isinstance(g, dict):
                    continue
                sym = g.get("symbol")
                sell_date = g.get("sell_date")
                # Dedup only with a real (symbol, sell_date) key — SellGrade
                # requires sell_date, so this is the normal path. A malformed
                # row without one is counted rather than collapsed: keying on
                # (symbol, None) would fold every distinct sell of that symbol
                # into a single vote, which is a worse error than the
                # double-count this dedup removes.
                if sym and sell_date:
                    key = (sym, sell_date)
                    if key in seen_sells:
                        continue
                    seen_sells.add(key)
                llm_grade = g.get("grade")
                if llm_grade in llm_sell_counts:
                    llm_sell_counts[llm_grade] += 1
                # audit 2026-12 #34: the deterministic tape grade (move since
                # exit vs SPY at t+5 trading days, in ATR units) drives the
                # miss rate and the repeat-offender lists; the LLM grade is
                # the fallback for sells not yet matured / unmeasurable.
                tape = _tape_grade_for(g)
                if tape in sell_counts:
                    n_tape_graded += 1
                    grade = tape
                else:
                    grade = llm_grade
                if grade in sell_counts:
                    sell_counts[grade] += 1
                if sym and grade == "premature":
                    sell_premature_by_symbol[sym] = sell_premature_by_symbol.get(sym, 0) + 1
                if sym and grade == "wrong":
                    sell_wrong_by_symbol[sym] = sell_wrong_by_symbol.get(sym, 0) + 1
            for g in _load("buy_grades_json", row):
                if not isinstance(g, dict):
                    continue
                grade = g.get("grade")
                if grade in buy_counts:
                    buy_counts[grade] += 1

        summary = {
            "n_sells": sum(sell_counts.values()),
            "n_buys": sum(buy_counts.values()),
            "sell_counts": sell_counts,
            "llm_sell_counts": llm_sell_counts,
            "n_tape_graded": n_tape_graded,
            "buy_counts": buy_counts,
            "repeat_premature_symbols": sorted(
                s for s, c in sell_premature_by_symbol.items() if c >= 2
            ),
            "repeat_wrong_symbols": sorted(
                s for s, c in sell_wrong_by_symbol.items() if c >= 2
            ),
        }
        # RC4 (2026-07-16): deterministic post-exit reality. The LLM grader
        # scored 32/33 recent sells "correct" at t+1..t+3 while the tape
        # showed 28/53 exits ≥5% higher within 20 days — self-assessment
        # cannot be the only input to the patience tilt. These numbers come
        # from trades × live prices, no LLM in the loop.
        return _with_reality(summary)

    # Realized-exit actions whose post-exit trajectory is worth auditing.
    # SWEEP_SELL is deliberately absent — parking churn is not a decision.
    _EXIT_AUDIT_ACTIONS = (
        "SELL", "REDUCE", "EMERGENCY_SELL", "FORCE_DELEVER", "TAKE_PROFIT",
    )

    def _build_post_exit_reality(
        self, lookback_days: int = 14, min_age_days: int = 2, max_symbols: int = 12,
    ) -> dict | None:
        """What actually happened after our recent exits — from the tape.

        For every realized exit in the window (SELL family + filled
        TRAIL_STOPs) at least `min_age_days` old, compare the exit price to
        the live price. Exits are dated by the broker fill (fill_at), not by
        when a stop was placed. Protective stops with no trades row
        (broker_stop_exits) are rule exits, so they get their own counts and
        never enter the SELL statistics. Returns None when there's nothing
        to audit.

        {"n": int, "n_higher_5pct": int, "avg_move_pct": float,
         "broker_stops": {"n", "n_higher_5pct", "avg_move_pct"},
         "worst": [{"symbol", "date", "move_pct", "kind"} × ≤3]}   # worst = ran most
        """
        from datetime import datetime as _dt, timedelta, timezone
        try:
            rows = self.db.get_trades(limit=120)
        except Exception as e:  # noqa: BLE001
            logger.warning("post_exit_reality: trades fetch failed: %s", e)
            return None
        now = _dt.now(timezone.utc)
        window_start = now - timedelta(days=lookback_days)
        age_cutoff = now - timedelta(days=min_age_days)
        since_utc, until_utc = (
            d.strftime("%Y-%m-%d %H:%M:%S") for d in (window_start, now))
        # A stop can rest for weeks: its placement row may be older than the
        # rows above although it filled inside the window.
        try:
            trails = self.db.get_filled_trail_stops(since_utc, until_utc)
            if isinstance(trails, list):
                seen = {row.get("id") for row in rows}
                rows = rows + [t for t in trails if t.get("id") not in seen]
        except Exception as e:  # noqa: BLE001
            logger.warning("post_exit_reality: trail-stop fetch failed: %s", e)
        # Order ids already in trades are excluded by the query itself.
        try:
            stops = self.db.get_broker_stop_exits(since_utc=since_utc, until_utc=until_utc)
            if isinstance(stops, list):
                rows = rows + [
                    {**b, "action": "BROKER_STOP", "fill_status": "filled",
                     "fill_at": b.get("filled_at")}
                    for b in stops
                ]
        except Exception as e:  # noqa: BLE001
            logger.warning("post_exit_reality: broker stop fetch failed: %s", e)
        sleeves = self._sleeve_symbols()
        exits: list[dict] = []
        for row in rows:
            action = (row.get("action") or "").upper()
            # Belt on top of the SWEEP_* action exclusion: an emergency
            # liquidation can exit the sweep vehicle under EMERGENCY_SELL —
            # a ~0% T-bill "move" is noise in a decision-quality audit.
            # The core-beta symbol is rule-managed, not an LLM exit decision.
            if (row.get("symbol") or "") in sleeves:
                continue
            is_exit = (
                action in self._EXIT_AUDIT_ACTIONS
                or action.startswith("PARTIAL_SELL")
                or (action in ("TRAIL_STOP", "BROKER_STOP")
                    and (row.get("fill_status") or "") == "filled")
            )
            if not is_exit:
                continue
            if action not in ("TRAIL_STOP", "BROKER_STOP") and (row.get("fill_status") or "") not in (
                "filled", "submitted",
            ):
                continue
            ts = row.get("fill_at") or row.get("timestamp") or ""
            try:
                dt = _dt.fromisoformat(ts.replace("Z", "+00:00")) if "T" in ts \
                    else _dt.strptime(ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                continue
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if not (window_start <= dt <= age_cutoff):
                continue
            exit_px = row.get("fill_price") or row.get("price")
            if not (isinstance(exit_px, (int, float)) and exit_px > 0):
                continue
            exits.append({
                "symbol": row.get("symbol"),
                "date": dt.astimezone(ET).date().isoformat(),
                "exit_px": float(exit_px),
                "kind": {"TRAIL_STOP": "trailing stop",
                         "BROKER_STOP": "broker stop, rule exit"}.get(action, "SELL"),
            })
        if not exits:
            return None
        # Live prices — one broker call per distinct symbol, capped. The rows
        # come from three queries, so order them: the newest exits keep a quote.
        exits.sort(key=lambda e: e["date"], reverse=True)
        prices: dict[str, float] = {}
        for sym in list(dict.fromkeys(e["symbol"] for e in exits))[:max_symbols]:
            try:
                px = self.broker.get_latest_price(sym)
            except Exception:  # noqa: BLE001
                px = None
            if isinstance(px, (int, float)) and px > 0:
                prices[sym] = float(px)
        moves: list[dict] = []
        for e in exits:
            cur = prices.get(e["symbol"])
            if cur is None:
                continue
            moves.append({
                "symbol": e["symbol"], "date": e["date"], "kind": e["kind"],
                "move_pct": round((cur - e["exit_px"]) / e["exit_px"] * 100, 1),
            })
        if not moves:
            return None
        moves.sort(key=lambda m: -m["move_pct"])

        def _stats(group: list[dict]) -> dict:
            return {
                "n": len(group),
                "n_higher_5pct": sum(1 for m in group if m["move_pct"] >= 5.0),
                "avg_move_pct": round(
                    sum(m["move_pct"] for m in group) / len(group), 1) if group else 0.0,
            }

        is_rule = [m["kind"] == "broker stop, rule exit" for m in moves]
        return {
            **_stats([m for m, rule in zip(moves, is_rule) if not rule]),
            "broker_stops": _stats([m for m, rule in zip(moves, is_rule) if rule]),
            "worst": moves[:3],
        }

    def _build_recent_missed_lessons(
        self, lookback_days: int = 14, symbols_bars: dict | None = None,
    ) -> str:
        """PM L3d memory: themes that evening flagged ≥ 2 times as missed.

        Reads `insights.missed_opportunities_json` for the last N days, skips
        the two "not-really-a-miss" categories (noise_rally, risk_disciplined),
        groups by `theme_if_any` (falling back to `symbol` when no theme
        tagged), keeps themes seen on 2+ distinct dates. Output is prose
        PM renders directly — the whole point of this memory layer is PM
        sees "nuclear/power keeps showing up — am I blind to it?" before
        deciding today's positions.

        Audit 2026-12 (#20): flags are reported in two groups — up-move
        misses (the name had already run ≥ 8%) and value_entry_missed
        (dip-buy on a pullback) — because they are different signals with
        different forward behaviour. When `symbols_bars` (the morning's
        already-fetched universe bars, incl. SPY) is supplied, each shown
        symbol carries its realized move since its first flag, absolute and
        vs SPY, so the PM sees whether the "miss" kept running or faded
        (since 9/23 flagged names did −6.6pp vs SPY over 20d). No fetches
        here: symbols without bars just omit the outcome.

        Empty string when there's nothing worth surfacing — PM's L3d section
        then shows a default "no recurring missed themes" note.
        """
        import json as _json
        from datetime import date as _date
        try:
            rows = self.db.get_recent_insights(limit=lookback_days + 5)
        except Exception as e:
            logger.warning("recent_missed_lessons: insights fetch failed: %s", e)
            return ""
        if not rows:
            return ""
        # RC4 (2026-07-16): value_entry_missed IS a real, actionable miss —
        # it's the category evening uses for "we identified the entry and
        # didn't take it" (SNDK was flagged 16×, ORCL 7×, and PM never saw
        # any of it because this set filtered them out). Only the two
        # "not-really-a-miss" categories stay excluded.
        real_miss_cats = {
            "trend_timing_miss", "theme_blindspot", "fundamentals_mispricing",
            "value_entry_missed",
        }
        # Grouping keys are (kind, key): "dip" for value_entry_missed (a
        # DOWN-move dip-buy flag by definition), "up" for the rest.
        theme_dates: dict[tuple, set[str]] = {}
        theme_symbols: dict[tuple, list[str]] = {}
        theme_lessons: dict[tuple, str] = {}  # most recent lesson text per theme
        first_flag: dict[tuple, dict[str, str]] = {}  # {gkey: {sym: oldest date}}
        for row in rows[:lookback_days]:
            row_date = row.get("date") or ""
            raw = row.get("missed_opportunities_json")
            if not raw:
                continue
            try:
                items = _json.loads(raw)
            except (TypeError, ValueError) as e:
                # L3d aggregates 14d of missed themes for PM. A single
                # corrupt insights row used to vanish silently from PM's
                # view; surfaces it so a recurring DB corruption pattern
                # is visible in logs instead of the layer just looking
                # "empty" some days.
                logger.warning(
                    "recent_missed_lessons: JSON parse failed for "
                    "insights row %s: %s",
                    row_date or "?", e,
                )
                continue
            if not isinstance(items, list):
                continue
            for m in items:
                if not isinstance(m, dict):
                    continue
                cat = m.get("miss_category")
                if cat not in real_miss_cats:
                    continue
                kind = "dip" if cat == "value_entry_missed" else "up"
                theme = (m.get("theme_if_any") or "").strip()
                sym = (m.get("symbol") or "").strip().upper()
                # DUAL grouping keys. RC4 (2026-07-16): theme_if_any is LLM
                # free text that almost never repeats verbatim (45 distinct
                # themes, 0 recurring in the audit window) — keyed ONLY by
                # theme, a symbol missed 16 times (SNDK) diluted into 16
                # one-off "themes" and PM was shown "(no recurring missed
                # themes)" every run. Symbol-keyed counting fixes that;
                # theme-keyed counting is KEPT because cross-symbol theme
                # recurrence (VST + OKLO both "nuclear/power") is a real,
                # distinct signal a symbol key can't see.
                keys = set()
                if sym:
                    keys.add(f"sym:{sym}")
                if theme:
                    keys.add(theme)
                if not keys:
                    continue
                for key in keys:
                    gkey = (kind, key)
                    theme_dates.setdefault(gkey, set()).add(row_date)
                    theme_symbols.setdefault(gkey, []).append(sym)
                    if sym and row_date:
                        firsts = first_flag.setdefault(gkey, {})
                        if sym not in firsts or row_date < firsts[sym]:
                            firsts[sym] = row_date
                    # Rows are newest-first; first lesson seen is freshest.
                    if gkey not in theme_lessons:
                        lesson = (m.get("lesson") or "").strip()
                        if lesson:
                            theme_lessons[gkey] = lesson[:200]
        # Keep themes seen in ≥ 2 distinct EPISODES (audit round 2): the
        # missed-ops digest uses a rolling 5-session window, so one big
        # single-day move re-emits the same miss on ~5 consecutive evenings —
        # "≥2 distinct dates" was auto-satisfied by every one-off spike.
        # Dates within 5 days of the previous date collapse into one episode.
        def _episodes(dates: set[str]) -> int:
            parsed = sorted(
                _date.fromisoformat(x) for x in dates
                if isinstance(x, str) and len(x) >= 10
            ) if dates else []
            if not parsed:
                return 0
            n = 1
            for a, b in zip(parsed, parsed[1:]):
                if (b - a).days > 5:
                    n += 1
            return n

        # Recurring = ≥2 separated episodes OR ≥2 distinct symbols. The
        # symbol arm keeps the genuine cross-symbol theme case (VST + OKLO
        # both flagged "nuclear/power" on adjacent days = one market episode
        # but a REAL breadth signal), which pure episode-counting would drop.
        recurring = [
            (k, max(_episodes(theme_dates[k]),
                    len({x for x in theme_symbols.get(k, []) if x})))
            for k in theme_dates
            if (_episodes(theme_dates[k]) >= 2
                or len({x for x in theme_symbols.get(k, []) if x}) >= 2)
        ]
        if not recurring:
            return ""
        # Sort by occurrence count desc, then key alpha for determinism.
        recurring.sort(key=lambda x: (-x[1], x[0][1], x[0][0]))

        bars_map = symbols_bars if isinstance(symbols_bars, dict) else {}

        def _close_on_or_before(sym: str, d: _date):
            bars = bars_map.get(sym)
            if not isinstance(bars, list) or not bars:
                return None, None
            ref = None
            for b in bars:
                bd = getattr(b, "date", None)
                if isinstance(bd, _date) and bd <= d:
                    ref = b
            last = bars[-1]
            ref_c = getattr(ref, "close", None) if ref is not None else None
            last_c = getattr(last, "close", None)
            if not (isinstance(ref_c, (int, float)) and ref_c > 0
                    and isinstance(last_c, (int, float)) and last_c > 0):
                return None, None
            return float(ref_c), float(last_c)

        def _since_flag(sym: str, d0: str) -> str:
            try:
                d = _date.fromisoformat(d0[:10])
            except (TypeError, ValueError):
                return ""
            ref, last = _close_on_or_before(sym, d)
            if ref is None:
                return ""
            move = (last / ref - 1.0) * 100.0
            out = f"{sym} {move:+.1f}%"
            s_ref, s_last = _close_on_or_before("SPY", d)
            if s_ref is not None:
                spy_move = (s_last / s_ref - 1.0) * 100.0
                out += f" ({move - spy_move:+.1f}pp vs SPY)"
            return out + f" since {d0[:10]}"

        def _render(gkey: tuple, n_days: int) -> str:
            syms = theme_symbols.get(gkey, [])
            uniq = sorted(set(x for x in syms if x))
            sym_tally = ", ".join(
                f"{s}×{syms.count(s)}" if syms.count(s) > 1 else s
                for s in uniq[:6]
            )
            label = gkey[1][4:] if gkey[1].startswith("sym:") else gkey[1]
            line = f"- {label}: {n_days} days (symbols: {sym_tally})"
            firsts = first_flag.get(gkey, {})
            outcomes = [
                o for o in (_since_flag(s, firsts[s]) for s in uniq[:6] if s in firsts)
                if o
            ]
            if outcomes:
                line += f" — realized since first flag: {'; '.join(outcomes)}"
            lesson = theme_lessons.get(gkey, "")
            if lesson:
                line += f' — latest lesson: "{lesson}"'
            return line

        sections: list[str] = []
        for kind, heading in (
            ("up", "Up-move misses (name had already run ≥8% when flagged — "
                   "chasing risk):"),
            ("dip", "Dip-buy misses (value_entry_missed — a pullback entry "
                    "that was not taken):"),
        ):
            group = [(k, n) for k, n in recurring if k[0] == kind][:4]
            if group:
                sections.append(
                    heading + "\n" + "\n".join(_render(k, n) for k, n in group)
                )
        return "\n\n".join(sections)

    def _prune_artifact_stores(self) -> None:
        """Retention for data/checkpoints + data/evening_replays (audit #41).

        Old morning checkpoints are deleted after 14 days (load() only ever
        reads today's file); evening replays are never deleted (replay /
        paper evidence) and are gzipped after 30 days ONLY when
        QUANT_AGENT_GZIP_EVENING_REPLAYS is set — out-of-repo paper scripts
        read the plain <date>.json files. Each step is best-effort:
        housekeeping must never fail the evening session.
        """
        from src import decision_checkpoint, housekeeping
        from src.trading_calendar import et_today

        try:
            today = et_today()
        except Exception as e:  # noqa: BLE001
            logger.warning("artifact housekeeping skipped (no ET date): %s", e)
            return
        try:
            n = housekeeping.prune_checkpoints(decision_checkpoint.CHECKPOINT_DIR, today)
            if n:
                logger.info("Pruned %d old decision checkpoint(s)", n)
        except Exception as e:  # noqa: BLE001
            logger.warning("checkpoint prune failed: %s", e)
        if not housekeeping.replay_gzip_enabled():
            return
        try:
            n = housekeeping.gzip_old_evening_replays(housekeeping.EVENING_REPLAY_DIR, today)
            if n:
                logger.info("Compressed %d old evening replay file(s)", n)
        except Exception as e:  # noqa: BLE001
            logger.warning("evening replay compression failed: %s", e)

    def _persist_evening_replay_inputs(
        self,
        *,
        date_iso: str,
        run_id: str,
        positions,
        macro_summary: dict,
        total_value: float,
        daily_pnl: float,
        daily_return_pct: float,
        today_trades: list,
        prior_outlook,
        recent_sells: list,
        recent_buys: list,
        news_intel,
        earnings_analyses: list,
        weekly_narrative: str,
        active_state_changes: str,
        outlook_calibration: dict,
        missed_ops_snapshots: list,
        thesis_health_context: dict,
        core_beta_note: str = "",
        sweep_note: str = "",
        pnl_reconciliation: str = "",
        stop_exits: list | None = None,
        root_dir: str = "data/evening_replays",
    ) -> Path:
        """Freeze the full evening-analyst input set as JSON so a candidate
        prompt can be re-scored on the same inputs weeks later.

        Pydantic objects (Position, NewsIntelligenceReport, MissedOpportunity
        Snapshot) are serialized via model_dump; the replay script reverses
        it. Plain dicts/strings pass through untouched. Writes atomically to
        data/evening_replays/YYYY-MM-DD.json. Caller treats the whole call
        as best-effort — a disk full or permission issue on the replay dir
        should NOT break the live evening run.
        """
        from pathlib import Path as _Path
        import json as _json
        import os as _os

        def _dump(obj):
            """Recursively convert Pydantic → dict; leave plain JSON types."""
            if obj is None or isinstance(obj, (bool, int, float, str)):
                return obj
            if hasattr(obj, "model_dump"):
                return obj.model_dump(mode="json")
            if isinstance(obj, list):
                return [_dump(x) for x in obj]
            if isinstance(obj, tuple):
                return [_dump(x) for x in obj]
            if isinstance(obj, dict):
                return {str(k): _dump(v) for k, v in obj.items()}
            # Fall-through: stringify — better than crashing the persist.
            return str(obj)

        payload = {
            "schema_version": 1,
            "date": date_iso,
            "run_id": run_id,
            "kwargs": {
                "positions": [_dump(p) for p in (positions or [])],
                "macro_summary": _dump(macro_summary),
                "total_value": total_value,
                "daily_pnl": daily_pnl,
                "daily_return_pct": daily_return_pct,
                "today_trades": _dump(today_trades),
                "prior_outlook": _dump(prior_outlook),
                "recent_sells": _dump(recent_sells),
                "recent_buys": _dump(recent_buys),
                "news_intel": _dump(news_intel),
                "earnings_analyses": _dump(earnings_analyses),
                "weekly_narrative": weekly_narrative,
                "active_state_changes": active_state_changes,
                "outlook_calibration": _dump(outlook_calibration),
                "missed_ops_snapshots": [_dump(s) for s in (missed_ops_snapshots or [])],
                "thesis_health_context": _dump(thesis_health_context),
                "core_beta_note": core_beta_note,
                "sweep_note": sweep_note,
                "pnl_reconciliation": pnl_reconciliation,
                "stop_exits": _dump(stop_exits or []),
            },
        }

        out_dir = _Path(root_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{date_iso}.json"
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(_json.dumps(payload, indent=2, ensure_ascii=False))
        _os.replace(str(tmp), str(out_path))
        logger.info("Evening replay inputs frozen → %s", out_path)
        return out_path

    def _build_thesis_health_context(
        self,
        positions,
        lookback_weeks: int = 8,
    ) -> dict[str, dict]:
        """Per-position fundamental-evolution snapshot for the evening
        thesis_health_review step.

        For each held symbol, gather:
          - Entry context (date, price, days_held, original thesis text)
          - Tech rating trajectory (last 4 ratings as a list)
          - News mentions count + 2 latest headlines (8-week window)
          - Most recent earnings sentiment + key_thesis
          - Current macro sector stance
          - Valuation snapshot (trailing PE / forward PE / P/S / signal)

        Shape designed so the evening LLM can answer
        "strengthening / intact / weakening / broken" per holding,
        not just aggregate-level "bullish / bearish". That step is
        what separates a swing-trader feedback bot from a value-
        investor strategic reflection.

        Returns {symbol: dict}. Empty dict when there are no positions.
        Exceptions during data fetch degrade gracefully — a missing
        field is None or [], the helper does not raise.
        """
        if not positions:
            return {}

        from datetime import timedelta
        lookback_days = lookback_weeks * 7
        tech_map_multi = self._thesis_tech_trajectory_map(lookback_days)
        news_events_map = self._thesis_news_events_map(lookback_days)
        earnings_map = self._missed_ops_earnings_signal()
        macro_map = self._missed_ops_macro_sector_map()

        out: dict[str, dict] = {}
        for p in positions:
            sym = p.symbol

            # Entry context
            entry_date: str | None = None
            entry_reasoning = ""
            entry_invalid_if: str | None = None
            days_held: int | None = None
            try:
                buy_row = self.db.get_symbol_last_buy(sym)
            except Exception:
                buy_row = None
            if buy_row:
                ts = (buy_row.get("timestamp") or "")[:10]
                if ts:
                    entry_date = ts
                    try:
                        from datetime import date as _d
                        entry_d = _d.fromisoformat(ts)
                        days_held = max(0, (et_today() - entry_d).days)
                    except (ValueError, TypeError):
                        days_held = None
                entry_invalid_if, thesis = split_entry_reasoning(buy_row.get("reasoning"))
                entry_reasoning = thesis[:300]

            # P&L% (defensive — avg_entry could be zero for fresh positions)
            pnl_pct = None
            if p.avg_entry and p.qty:
                cost = p.avg_entry * p.qty
                if cost > 0:
                    pnl_pct = round(p.unrealized_pnl / cost * 100, 2)

            # Tech trajectory — last 4 ratings for this symbol
            tech_trajectory = tech_map_multi.get(sym, [])[:4]

            # News — total count in window + latest 2 headlines
            news_events = news_events_map.get(sym, [])
            news_count = len(news_events)
            latest_news_headlines = [e["event"] for e in news_events[:2]]

            # Sector stance
            sector = ""
            try:
                from src.execution.broker import _get_sector
                sector = _get_sector(sym) or ""
            except Exception:
                sector = ""
            macro_stance = macro_map.get(sector, "unknown") if sector else "unknown"

            # Valuation — bounded per-symbol yfinance call
            valuation = {
                "trailing_pe": None, "forward_pe": None, "ps_ratio": None,
            }
            try:
                v = self.market.get_valuation_metrics(sym) or {}
                valuation["trailing_pe"] = v.get("trailing_pe")
                valuation["forward_pe"] = v.get("forward_pe")
                valuation["ps_ratio"] = v.get("ps_ratio")
            except Exception:
                pass
            valuation["signal"] = _valuation_signal_from(valuation["forward_pe"])

            # Earnings deep-dive: full reasoning_chain + headline metrics
            # from the canonical analysis_*.md for this symbol. Only
            # surfaced for HELD positions (token-budget reasons); missed_ops
            # still use the 140-char snippet via earnings_map.
            from src.data.earnings_deep_dive import load_earnings_deep_dive
            deep_dive = None
            try:
                manifest = getattr(self.earnings_provider, "manifest", {}) or {}
                deep_dive = load_earnings_deep_dive(sym, manifest)
            except Exception as exc:
                logger.debug(
                    "thesis_health earnings deep-dive failed for %s: %s",
                    sym, exc,
                )
            # No 10-Q/10-K ever on file (foreign private issuers on
            # 20-F/40-F/6-K: TSM, ASML, NVO, NOK, EQNR, CCJ) → a
            # numbers-only yfinance digest, labelled as such, instead of
            # nothing. Symbols with a filing history that merely failed to
            # load keep the old behaviour (no substitute).
            if deep_dive is None:
                deep_dive = self._fundamentals_digest_if_no_filings(sym)

            out[sym] = {
                "symbol": sym,
                "entry_date": entry_date,
                "entry_reasoning": entry_reasoning,
                "entry_invalid_if": entry_invalid_if,
                "days_held": days_held,
                "entry_price": p.avg_entry,
                "current_price": p.current_price,
                "pnl_pct": pnl_pct,
                "sector": sector,
                "tech_trajectory": tech_trajectory,
                "news_count_8w": news_count,
                "latest_news_headlines": latest_news_headlines,
                "recent_earnings_signal": self._earnings_signal_line(
                    sym, earnings_map.get(sym)),
                "earnings_deep_dive": deep_dive,
                "macro_sector_stance": macro_stance,
                "valuation": valuation,
            }
        return out

    def _fundamentals_digest_if_no_filings(self, sym: str) -> dict | None:
        """yfinance fundamentals digest for a stock with no 10-Q/10-K history
        in the earnings manifest. ETFs and any failure → None."""
        try:
            from src.data.earnings import ETFS
            sym_u = (sym or "").upper()
            if not sym_u or sym_u in ETFS:
                return None
            manifest = getattr(self.earnings_provider, "manifest", {}) or {}
            if any(str(k).startswith(f"{sym_u}_") for k in manifest):
                return None
            digest = self.market.get_fundamentals_digest(sym_u)
            return digest if isinstance(digest, dict) else None
        except Exception as exc:  # noqa: BLE001 — optional context
            logger.debug("fundamentals digest failed for %s: %s", sym, exc)
            return None

    def _thesis_tech_trajectory_map(
        self, lookback_days: int,
    ) -> dict[str, list[str]]:
        """For each symbol, extract chronological tech ratings from the last
        `lookback_days` of tech_analyst logs. Returns {sym: ["buy","hold",
        "buy","strong_buy"]} newest-first. Uses the same shape-normalizer
        as the missed_ops digest so bare-list / dict-wrapped / symbol-keyed
        shapes all work, and every chunk of a multi-chunk log is read
        (load_logged_tech_analyses). Empty dict on failure."""
        try:
            rows = self.db.get_recent_agent_outputs(
                agent_name="tech_analyst",
                limit=lookback_days,
                before_date=None,
            )
        except Exception as exc:
            logger.warning("thesis_tech_trajectory: logs fetch failed: %s", exc)
            return {}
        by_sym: dict[str, list[str]] = {}
        for row in rows:
            for a in load_logged_tech_analyses(row.get("full_response")):
                sym = (a.get("symbol") or "").upper()
                rating = a.get("rating")
                if sym and rating:
                    by_sym.setdefault(sym, []).append(str(rating))
        return by_sym

    def _thesis_news_events_map(
        self, lookback_days: int,
    ) -> dict[str, list[dict]]:
        """Per-symbol news events over the lookback window. Returns
        {sym: [{event, conviction, date}, ...]} newest-first.

        Walks dated full_report.json files. Every state_change with the
        symbol in affected_symbols is collected. Wider than the 5-day
        window _missed_ops_news_signal uses because the thesis health
        review needs to see the full 8-week arc, not just recent days.
        """
        import json as _json
        from datetime import timedelta
        from pathlib import Path
        news_dir = getattr(self.news_store, "data_dir", None)
        if news_dir is None:
            return {}
        out: dict[str, list[dict]] = {}
        today = et_today()
        for days_ago in range(lookback_days + 1):
            day = today - timedelta(days=days_ago)
            report_path = Path(news_dir) / str(day) / "full_report.json"
            if not report_path.exists():
                continue
            try:
                report = _json.loads(report_path.read_text())
            except (_json.JSONDecodeError, OSError):
                continue
            for ch in report.get("state_changes", []) or []:
                event = (ch.get("event") or "").strip()
                if not event:
                    continue
                affected = ch.get("affected_symbols", []) or []
                conviction = (ch.get("conviction") or "").lower()
                for sym in affected:
                    sym_u = str(sym).upper()
                    if not sym_u:
                        continue
                    out.setdefault(sym_u, []).append({
                        "event": event[:140],
                        "conviction": conviction,
                        "date": str(day),
                    })
        return out

    def _build_watchlist_candidates(
        self, lookback_days: int = 30,
    ) -> list[dict]:
        """Symbols the evening analyst has repeatedly flagged as "add" or
        "watch" to the trading universe — the surface the user reviews
        when deciding whether to actually expand the 77-symbol universe.

        Reads `insights.missed_opportunities_json` for the last N days,
        filters entries with `universe_addition_recommendation != "no"`,
        aggregates by symbol.

        Returns a sorted list of dicts:
          [
            {
              "symbol": "VST",
              "add_count": int,
              "watch_count": int,
              "total_flags": int,
              "dates": [ISO date, ...],   # newest first
              "themes": [str, ...],        # distinct theme_if_any seen
              "latest_reason": str,        # most recent universe_addition_reason
              "latest_miss_category": str, # e.g. "theme_blindspot"
            },
            ...
          ]

        Sort: (add_count desc, watch_count desc, total_flags desc, symbol).
        One "add" carries more weight than one "watch" — an "add" means
        the LLM cleared ALL four quality bars (volume + sustain + theme
        + fundamentals), a "watch" means most-but-not-all.

        THIS FUNCTION DOES NOT MODIFY THE UNIVERSE. Universe expansion
        is a human decision — edit config/settings.yaml manually after
        reviewing this output. By design, so that the system can't
        casually grow the curated list.
        """
        import json as _json
        try:
            rows = self.db.get_recent_insights(limit=lookback_days + 5)
        except Exception as exc:
            logger.warning(
                "watchlist_candidates: insights fetch failed: %s", exc,
            )
            return []
        if not rows:
            return []

        by_symbol: dict[str, dict] = {}
        for row in rows[:lookback_days]:
            row_date = row.get("date") or ""
            raw = row.get("missed_opportunities_json")
            if not raw:
                continue
            try:
                items = _json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(items, list):
                continue
            for m in items:
                if not isinstance(m, dict):
                    continue
                rec = (m.get("universe_addition_recommendation") or "no").strip()
                if rec not in ("add", "watch"):
                    continue
                sym = (m.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                bucket = by_symbol.setdefault(sym, {
                    "symbol": sym,
                    "add_count": 0,
                    "watch_count": 0,
                    "dates": [],
                    "themes": set(),
                    "latest_reason": "",
                    "latest_miss_category": "",
                })
                if rec == "add":
                    bucket["add_count"] += 1
                else:
                    bucket["watch_count"] += 1
                if row_date:
                    bucket["dates"].append(row_date)
                theme = (m.get("theme_if_any") or "").strip()
                if theme:
                    bucket["themes"].add(theme)
                # Rows come newest-first from get_recent_insights, so the
                # first non-empty reason/category we see is the freshest.
                reason = (m.get("universe_addition_reason") or "").strip()
                if reason and not bucket["latest_reason"]:
                    bucket["latest_reason"] = reason[:240]
                cat = (m.get("miss_category") or "").strip()
                if cat and not bucket["latest_miss_category"]:
                    bucket["latest_miss_category"] = cat

        results: list[dict] = []
        for sym, bucket in by_symbol.items():
            bucket["themes"] = sorted(bucket["themes"])
            bucket["total_flags"] = bucket["add_count"] + bucket["watch_count"]
            # Dates were appended newest-first (rows iteration), but belt
            # them by sorting desc in case the evening is ever replayed
            # out of order.
            bucket["dates"] = sorted(set(bucket["dates"]), reverse=True)
            results.append(bucket)
        results.sort(
            key=lambda b: (
                -b["add_count"], -b["watch_count"], -b["total_flags"],
                b["symbol"],
            ),
        )
        return results

    def _build_recent_loss_pits(self, lookback_days: int = 14) -> str:
        """PM L3f memory: repeat failure modes from losing BUYs.

        Reads `insights.buy_grades_json` for the last N days, pulls entries
        with `grade="wrong"` and a non-null `loss_root_cause`, groups by
        cause, keeps causes occurring ≥ 2 times. Output is prose PM renders
        directly — lets it see "greed_top_chasing × 3 over 14 days"
        BEFORE deciding today's sizing, not after another wrong entry.

        Empty string when no repeat pattern — PM's L3f section then shows
        a default "no recurring pits" note.
        """
        import json as _json
        try:
            rows = self.db.get_recent_insights(limit=lookback_days + 5)
        except Exception as e:
            logger.warning("recent_loss_pits: insights fetch failed: %s", e)
            return ""
        if not rows:
            return ""
        cause_symbols: dict[str, list[str]] = {}
        cause_move: dict[str, list[float]] = {}
        cause_refs: dict[str, list[str]] = {}
        for row in rows[:lookback_days]:
            raw = row.get("buy_grades_json")
            if not raw:
                continue
            try:
                items = _json.loads(raw)
            except (TypeError, ValueError) as e:
                # L3f aggregates 14d of loss-root-cause patterns. Same
                # silent-drop rationale as L3d above.
                logger.warning(
                    "recent_loss_pits: JSON parse failed for insights "
                    "row %s: %s",
                    (row.get("date") or "?"), e,
                )
                continue
            if not isinstance(items, list):
                continue
            for g in items:
                if not isinstance(g, dict):
                    continue
                if g.get("grade") != "wrong":
                    continue
                cause = (g.get("loss_root_cause") or "").strip()
                if not cause:
                    continue
                sym = (g.get("symbol") or "").strip().upper()
                move = g.get("pct_move_since_buy")
                ref = (g.get("missed_warning_ref") or "").strip()
                if sym:
                    cause_symbols.setdefault(cause, []).append(sym)
                if isinstance(move, (int, float)):
                    cause_move.setdefault(cause, []).append(float(move))
                if ref:
                    cause_refs.setdefault(cause, []).append(ref[:100])
        repeats = [(c, len(cause_symbols.get(c, []))) for c in cause_symbols
                   if len(cause_symbols.get(c, [])) >= 2]
        if not repeats:
            return ""
        repeats.sort(key=lambda x: (-x[1], x[0]))
        lines: list[str] = []
        for cause, n in repeats[:4]:
            syms = cause_symbols[cause]
            moves = cause_move.get(cause, [])
            detail_bits: list[str] = []
            for i, s in enumerate(syms[:4]):
                m = moves[i] if i < len(moves) else None
                detail_bits.append(f"{s} ({m:+.1f}%)" if m is not None else s)
            line = f"- {cause} × {n}: {', '.join(detail_bits)}"
            refs = cause_refs.get(cause, [])
            if refs and cause == "macro_warning_ignored":
                line += f' — ignored: "{refs[0]}"'
            lines.append(line)
        return "\n".join(lines)

    def _build_missed_opportunities_digest(
        self,
        lookback_days: int = 5,
        move_threshold_pct: float = 8.0,
        top_n: int = 15,
        top_movers_count: int = 15,
        current_position_symbols: set[str] | None = None,
        min_top_mover_dollar_volume_m: float = 5.0,
    ) -> list:
        """Notable movers we did NOT own — input for evening's missed-op review.

        Symbol set = trading universe ∪ Alpaca top gainers. For each, compute
        the `lookback_days` window return; keep those crossing
        `move_threshold_pct` (absolute). Tag each with the signal state that
        was visible at the time (prior TA rating, news headline, earnings
        sentiment, macro sector stance) so the LLM's miss classification has
        to cite observable evidence, not retro-rationalize price.

        Quality filter for TOP-MOVER symbols only (universe symbols always
        pass — they're curated): if 20-day avg dollar volume is below
        `min_top_mover_dollar_volume_m` (default $5M), the symbol is
        dropped before reaching the LLM. Thin-liquidity gappers aren't
        interesting to a medium-long-term investor and flooding the prompt
        with them dilutes the real misses.

        Returns a list[MissedOpportunitySnapshot]. Empty when no symbol
        crosses the threshold. Sort order within the list:
          (a) not-held, has prior signal — real "we saw it, didn't act" misses
          (b) not-held, no prior signal — theme-coverage blindspots
          (c) already held — context for decision-quality review
        Within each group by |move_pct| descending. Top `top_n` only.
        """
        from src.models import MissedOpportunitySnapshot

        universe = list(getattr(self.config.trading, "universe", []) or [])
        universe_set = {s.upper() for s in universe if s}
        try:
            top_movers = self.broker.get_top_movers(
                n=top_movers_count, keep_symbols=universe,
            ) or []
        except Exception as exc:
            logger.warning("missed_ops: get_top_movers failed: %s", exc)
            top_movers = []
        top_mover_syms = {
            str(m["symbol"]).upper() for m in top_movers
            if isinstance(m, dict) and m.get("symbol")
        }
        all_syms = universe_set | top_mover_syms
        if not all_syms:
            return []

        # Fetch bars once per symbol. Cache for reuse across move + quality
        # metric computation. Need ≥ 25 bars for a 20-day average volume
        # calculation, so we pad to that even if lookback_days is tight.
        bars_pad = max(lookback_days + 3, 25)
        # Evening runs after the close, so the session that just finished
        # belongs in the window (get_ohlcv stops at yesterday by default).
        include_today = self._session_closed_today()
        bars_cache: dict[str, list] = {}
        for sym in all_syms:
            try:
                bars = self.market.get_ohlcv(
                    sym, lookback_days=bars_pad, include_today=include_today,
                )
            except Exception:
                continue
            if bars and len(bars) >= 2:
                bars_cache[sym] = bars

        # Per-symbol window return.
        symbol_moves: dict[str, float] = {}
        for sym, bars in bars_cache.items():
            window = bars[-(lookback_days + 1):] if len(bars) > lookback_days else bars
            if len(window) < 2:
                continue
            start_close = getattr(window[0], "close", 0) or 0
            end_close = getattr(window[-1], "close", 0) or 0
            if start_close <= 0:
                continue
            move_pct = (end_close - start_close) / start_close * 100.0
            symbol_moves[sym] = round(move_pct, 2)

        candidates = {
            s: m for s, m in symbol_moves.items()
            if abs(m) >= move_threshold_pct
        }
        if not candidates:
            return []

        # Pre-compute signal maps once (not per-symbol): cheap vs. re-running
        # DB/file scans inside the loop.
        held_set = self._missed_ops_held_set(
            lookback_days, current_position_symbols or set()
        )
        tech_map = self._missed_ops_tech_signal(lookback_days)
        news_map = self._missed_ops_news_signal(lookback_days)
        theme_map = self._missed_ops_theme_tags(lookback_days)
        earnings_map = self._missed_ops_earnings_signal()
        macro_sector_map = self._missed_ops_macro_sector_map()

        snapshots: list = []
        for sym, move_pct in candidates.items():
            if sym in universe_set and sym in top_mover_syms:
                source = "both"
            elif sym in top_mover_syms:
                source = "top_mover"
            else:
                source = "universe"

            bars = bars_cache.get(sym) or []
            avg_dvol_m, vol_conf_ratio, single_day_conc = _missed_ops_quality_metrics(
                bars, lookback_days,
            )

            # Liquidity pre-filter: thin TOP-MOVER-only symbols drop out here.
            # Universe symbols bypass — they're already curated for quality.
            # An UNcomputable 20d $vol (< 5 bars with positive close×volume:
            # new listings, warrants, rights) counts as thin — all 11 junk
            # rows that reached the evening prompt Sep-Dec 2026 came through
            # this None bypass.
            if source == "top_mover" and (
                avg_dvol_m is None or avg_dvol_m < min_top_mover_dollar_volume_m
            ):
                logger.debug(
                    "missed_ops: dropping thin top-mover %s (avg $vol %s < %.1fM)",
                    sym,
                    "n/a" if avg_dvol_m is None else f"{avg_dvol_m:.1f}M",
                    min_top_mover_dollar_volume_m,
                )
                continue

            ta_rating, ta_date = tech_map.get(sym, (None, None))
            had_ta = ta_rating in ("buy", "strong_buy")
            news_headline = news_map.get(sym)
            earnings_line = self._earnings_signal_line(sym, earnings_map.get(sym))
            # A filing that supports owning the name: on file, and it neither
            # reads bearish nor leaves the sentiment out. Never true for ETFs.
            earnings_ok = earnings_line != "n/a (ETF)" and (
                (earnings_map.get(sym) or {}).get("sentiment") in ("bullish", "neutral")
            )

            sector_stance = "unknown"
            try:
                from src.execution.broker import _get_sector
                sector = _get_sector(sym) or ""
            except Exception:
                sector = ""
            if sector and sector in macro_sector_map:
                sector_stance = macro_sector_map[sector]

            # Valuation (done per-candidate after threshold filter → only
            # ~5-15 yfinance calls, not 90+). Defaults to all-None on
            # error / ETF / data gap.
            trailing_pe = None
            forward_pe = None
            ps_ratio = None
            try:
                val_info = self.market.get_valuation_metrics(sym) or {}
                trailing_pe = val_info.get("trailing_pe")
                forward_pe = val_info.get("forward_pe")
                ps_ratio = val_info.get("ps_ratio")
            except Exception as exc:
                logger.debug(
                    "missed_ops valuation fetch failed for %s: %s", sym, exc,
                )
            valuation_signal = _valuation_signal_from(forward_pe)

            # Bidirectional opportunity framing: a DOWN move with an
            # intact fundamental signal is the classic value-dip the
            # medium-long-term investor wants to catch. Flag it at the
            # snapshot level so the evening LLM's value_entry_missed
            # classification is grounded, not just vibes. A headline alone is
            # not evidence of intact fundamentals.
            value_entry_candidate = move_pct <= -8.0 and earnings_ok

            snapshots.append(MissedOpportunitySnapshot(
                symbol=sym,
                move_pct=move_pct,
                window_days=lookback_days,
                held_during_window=(sym in held_set),
                had_ta_signal=had_ta,
                had_news_signal=(news_headline is not None),
                had_earnings_signal=earnings_ok,
                source=source,
                last_ta_rating=ta_rating,
                last_ta_date=ta_date,
                last_news_headline=news_headline,
                theme_tags=theme_map.get(sym, [])[:4],
                recent_earnings_signal=earnings_line,
                macro_sector_tailwind=sector_stance,  # type: ignore[arg-type]
                avg_dollar_volume_20d_m=avg_dvol_m,
                volume_confirmation_ratio=vol_conf_ratio,
                single_day_concentration_pct=single_day_conc,
                trailing_pe=trailing_pe,
                forward_pe=forward_pe,
                ps_ratio=ps_ratio,
                valuation_signal=valuation_signal,  # type: ignore[arg-type]
                value_entry_candidate=value_entry_candidate,
                as_of=str(bars[-1].date),
            ))

        # Drop names we actually held during the window before sorting and
        # truncating. The prompt instructs the LLM to recognize HELD rows
        # and not classify them as "missed", but the LLM-only fence is
        # fragile: a hiccup could let evening emit `value_entry_missed`
        # on a name we literally bought today (held_during_window=True).
        # Pre-filter in Python so even a confused LLM can't surface a
        # held name. Held positions still get full coverage via
        # thesis_health_review — they don't need a "missed" entry.
        snapshots = [s for s in snapshots if not s.held_during_window]

        def _priority_key(s) -> tuple:
            any_signal = s.had_ta_signal or s.had_news_signal or s.had_earnings_signal
            group = 0 if any_signal else 1
            return (group, -abs(s.move_pct))

        snapshots.sort(key=_priority_key)
        return snapshots[:top_n]

    def _missed_ops_held_set(
        self, lookback_days: int, current_position_symbols: set[str]
    ) -> set[str]:
        """Symbols we owned (or traded) within the window.

        Union of (a) symbols currently open in ctx.positions and (b) symbols
        with any executed trade in the last ~2×`lookback_days` calendar days
        (accounts for weekends / holidays). Over-inclusive on purpose — better
        to NOT flag a legitimate hold as "missed" than invent a miss from a
        stale SELL earlier in the week.
        """
        from datetime import timedelta
        held: set[str] = {s.upper() for s in current_position_symbols if s}
        # Rule-managed vehicles are hidden from the caller's position list
        # but ARE held — never let the digest flag SPY/SGOV as a "miss".
        for accessor in (self._sweeper, self._core_beta):
            obj = accessor()
            sym = getattr(obj, "symbol", None) if obj is not None else None
            if isinstance(sym, str) and sym:
                held.add(sym.upper())
        try:
            rows = self.db.get_trades(limit=500, executed_only=True)
        except Exception as exc:
            logger.warning("missed_ops: get_trades failed: %s", exc)
            return held
        cutoff = et_today() - timedelta(days=lookback_days * 2 + 2)
        cutoff_str = cutoff.isoformat()
        for r in rows:
            ts_date = (r.get("timestamp") or "")[:10]
            if not ts_date or ts_date < cutoff_str:
                continue
            sym = (r.get("symbol") or "").upper()
            if sym:
                held.add(sym)
        return held

    def _missed_ops_tech_signal(
        self, lookback_days: int
    ) -> dict[str, tuple[str, str]]:
        """Most recent TA rating per symbol in window → {symbol: (rating, date)}.

        Walks recent tech_analyst agent_logs, parses the batch-output JSON,
        takes the newest rating per symbol. `rating in ("buy","strong_buy")`
        is what drives the `had_ta_signal` flag downstream.

        Production tech_analyst emits two different JSON shapes depending on
        which code path wrote the log — either ``{"analyses": [...]}`` or a
        BARE LIST of per-symbol dicts, and a >25-symbol batch is logged as
        ``--- chunk i/N ---`` segments. `base.load_logged_tech_analyses`
        handles both (shared with the quarterly digest and the thesis
        trajectory map) so every reader sees every chunk.
        """
        from datetime import timedelta
        try:
            rows = self.db.get_recent_agent_outputs(
                agent_name="tech_analyst", limit=lookback_days * 3,
                before_date=None,
            )
        except Exception as exc:
            logger.warning("missed_ops: tech_analyst logs fetch failed: %s", exc)
            return {}
        cutoff_str = (et_today() - timedelta(days=lookback_days * 2 + 2)).isoformat()
        latest: dict[str, tuple[str, str]] = {}
        for row in rows:
            ts_date = (row.get("timestamp") or "")[:10]
            if not ts_date or ts_date < cutoff_str:
                continue
            for a in load_logged_tech_analyses(row.get("full_response")):
                sym = (a.get("symbol") or "").upper()
                rating = a.get("rating")
                if not sym or not rating:
                    continue
                if sym not in latest:  # newer rows first from get_recent_agent_outputs
                    latest[sym] = (str(rating), ts_date)
        return latest

    def _missed_ops_news_signal(self, lookback_days: int) -> dict[str, str]:
        """Most recent news headline touching each symbol in window.

        Walks dated full_report.json files. For state_changes, harvests
        (event-text, affected_symbols) pairs. For stock_news, takes the first
        alert's headline. Newest day wins. Headlines clipped to 140 chars so
        they don't blow the prompt budget.
        """
        import json as _json
        from datetime import timedelta
        from pathlib import Path
        news_dir = getattr(self.news_store, "data_dir", None)
        if news_dir is None:
            return {}
        out: dict[str, str] = {}
        today = et_today()
        # Iterate newest → oldest so first-seen wins (freshest headline per symbol).
        for days_ago in range(lookback_days + 1):
            day = today - timedelta(days=days_ago)
            report_path = Path(news_dir) / str(day) / "full_report.json"
            if not report_path.exists():
                continue
            try:
                report = _json.loads(report_path.read_text())
            except (_json.JSONDecodeError, OSError):
                continue
            for ch in report.get("state_changes", []) or []:
                event = (ch.get("event") or "").strip()
                if not event:
                    continue
                for sym in ch.get("affected_symbols", []) or []:
                    sym_u = str(sym).upper()
                    if sym_u and sym_u not in out:
                        out[sym_u] = event[:140]
            for sym, items in (report.get("stock_news") or {}).items():
                sym_u = str(sym).upper()
                if sym_u in out or not items:
                    continue
                first = items[0] if isinstance(items, list) else None
                if isinstance(first, dict):
                    headline = (first.get("headline") or "").strip()
                    if headline:
                        out[sym_u] = headline[:140]
        return out

    def _missed_ops_theme_tags(self, lookback_days: int) -> dict[str, list[str]]:
        """Rough theme proxies per symbol from recent state_change event text.

        Extracts the first 1-2 meaningful tokens from each event and tags the
        affected symbols with them. Not a semantic classifier — the LLM
        refines to one canonical theme name in `MissedOpportunity.theme_if_any`.
        Purpose here is surface pattern co-occurrence ("AVGO: ai-capex, compute")
        so the LLM can spot the theme instead of treating each headline
        in isolation.
        """
        import json as _json
        import re
        from datetime import timedelta
        from pathlib import Path
        news_dir = getattr(self.news_store, "data_dir", None)
        if news_dir is None:
            return {}
        out: dict[str, list[str]] = {}
        stopwords = {
            "this", "that", "with", "from", "into", "than", "will", "would",
            "should", "could", "about", "against", "between", "report",
        }
        today = et_today()
        for days_ago in range(lookback_days + 1):
            day = today - timedelta(days=days_ago)
            report_path = Path(news_dir) / str(day) / "full_report.json"
            if not report_path.exists():
                continue
            try:
                report = _json.loads(report_path.read_text())
            except (_json.JSONDecodeError, OSError):
                continue
            for ch in report.get("state_changes", []) or []:
                event = (ch.get("event") or "").strip()
                tokens = [
                    t.lower() for t in re.findall(r"[A-Za-z]{4,}", event)
                    if t.lower() not in stopwords
                ]
                if not tokens:
                    continue
                tag = "-".join(tokens[:2])
                for sym in ch.get("affected_symbols", []) or []:
                    sym_u = str(sym).upper()
                    if not sym_u:
                        continue
                    bucket = out.setdefault(sym_u, [])
                    if tag not in bucket and len(bucket) < 4:
                        bucket.append(tag)
        return out

    def _missed_ops_earnings_signal(self) -> dict[str, dict]:
        """Latest earnings read per symbol from the on-disk cache, for every
        filing at most 90 days old, bearish ones included.

        Returns {symbol: {sentiment, conviction, form, filing_date, thesis}}
        parsed from the "Investment Implications" lines the earnings analyst
        writes; `sentiment` is None when the file does not state one. It used
        to skip bearish filings, so the prompt said "no recent filing" for
        exactly the names whose filing argued against buying.
        """
        try:
            manifest = getattr(self.earnings_provider, "manifest", {}) or {}
        except Exception:
            return {}
        from datetime import date as _date
        from pathlib import Path

        # audit round 2, three fixes:
        # (a) newest filing PER SYMBOL — the old loop wrote raw manifest
        #     order, so an older 10-K could shadow this quarter's 10-Q;
        # (b) 90-day recency using the manifest's own filing_date — a stale
        #     analysis from months ago is not "recent earnings evidence";
        # (c) sentiment from the STRUCTURED "Sentiment:" line — the naive
        #     `"bearish" in head` substring dropped NEUTRAL analyses whose
        #     prose merely mentioned the word ("not bearish", "bearish
        #     scenarios considered").
        best: dict[str, tuple[str, dict]] = {}   # symbol -> (filing_date, entry)
        for key, entry in manifest.items():
            if not isinstance(entry, dict) or entry.get("abandoned"):
                continue
            symbol = str(key).split("_")[0].upper()
            fd = str(entry.get("filing_date") or "")
            if symbol not in best or fd > best[symbol][0]:
                best[symbol] = (fd, entry)

        out: dict[str, dict] = {}
        today = et_today()
        for symbol, (fd, entry) in best.items():
            try:
                if not fd or (today - _date.fromisoformat(fd)).days > 90:
                    continue
            except ValueError:
                continue   # unparseable date = unknowable age = stale
            analysis_path = entry.get("analysis_path")
            if not analysis_path:
                continue
            p = Path(analysis_path)
            if not p.exists():
                continue
            try:
                text = p.read_text()
            except OSError:
                continue
            head = text.split("## Full Analysis", 1)[0]

            def _field(name: str) -> str | None:
                m = re.search(rf"^\s*-?\s*\*{{0,2}}{name}\*{{0,2}}\s*:\s*(.+)",
                              head, re.MULTILINE | re.IGNORECASE)
                return m.group(1).strip() if m else None

            sentiment = (_field("Sentiment") or "").lower()
            out[symbol] = {
                "sentiment": (
                    sentiment if sentiment in ("bullish", "neutral", "bearish") else None
                ),
                "conviction": (_field("Conviction") or "?").lower(),
                "form": entry.get("form_type") or "filing",
                "filing_date": fd,
                "thesis": (_field("Thesis") or "")[:160],
            }
        return out

    @staticmethod
    def _earnings_signal_line(symbol: str, signal: dict | None) -> str | None:
        """One prompt line for an earnings signal: 'bearish (high) 10-K
        2026-11-23: <thesis>'. 'n/a (ETF)' for funds; None = no filing."""
        from src.data.earnings import ETFS
        if symbol.upper() in ETFS:
            return "n/a (ETF)"
        if not signal:
            return None
        line = (f"{signal['sentiment'] or 'sentiment not stated'} ({signal['conviction']}) "
                f"{signal['form']} {signal['filing_date']}")
        return f"{line}: {signal['thesis']}" if signal["thesis"] else line

    def _missed_ops_macro_sector_map(self) -> dict[str, str]:
        """Latest macro sector stance: {sector: bullish|neutral|bearish}.

        Reads macro_store.load_last_state() — persisted at the end of each
        morning macro run. Missing keys / stances → empty dict, snapshot
        defaults to "unknown" for each symbol, which is itself a signal (if
        macro never covers a whole sector we rally through, that's a
        coverage blindspot the quarterly meta-reflector should notice).
        """
        try:
            state = self.macro_store.load_last_state() or {}
        except Exception as exc:
            logger.warning("missed_ops: macro_store load failed: %s", exc)
            return {}
        guidance = state.get("sector_guidance") or {}
        if not isinstance(guidance, dict):
            return {}
        out: dict[str, str] = {}
        for sector, stance in guidance.items():
            if (isinstance(stance, str)
                    and stance in ("bullish", "neutral", "bearish")):
                out[str(sector)] = stance
        return out

    @staticmethod
    def _actualize_trade_row(row: dict) -> dict:
        """Prefer broker-confirmed execution details when present."""
        out = dict(row)
        if out.get("fill_qty"):
            out["qty"] = float(out["fill_qty"])
        if out.get("fill_price"):
            out["price"] = float(out["fill_price"])
        return out

    @staticmethod
    def _build_macro_tech_alignment(
        macro_analysis: dict | None,
        analyses: list,
    ) -> str:
        """Advisory: does Macro's equity outlook match TA's rating distribution?

        Macro says 'bullish' but TA's ratings are majority bearish → market
        action is diverging from the macro call. That's a signal for PM to
        weight today's TA signals more carefully (market is often right
        about regime flips before FRED data catches up).

        Returns empty string when no divergence, or there's not enough data.
        """
        if not macro_analysis or not analyses:
            return ""
        # macro_analysis is MacroAnalysis (Pydantic) post-Phase-4-#7; dict path
        # still supported for defensive compatibility with legacy callers.
        if hasattr(macro_analysis, "equity_outlook"):
            outlook = (macro_analysis.equity_outlook or "").lower()
        else:
            outlook = (macro_analysis.get("equity_outlook") or "").lower()
        if outlook not in ("bullish", "bearish"):
            return ""
        bullish = sum(1 for a in analyses if a.rating in ("buy", "strong_buy"))
        bearish = sum(1 for a in analyses if a.rating in ("sell", "strong_sell"))
        total = len(analyses)
        if total < 5:
            return ""  # too small a sample to read a tape
        if outlook == "bullish" and bearish > bullish:
            return (
                f"DIVERGENCE: Macro `equity_outlook=bullish` but TA has more bearish "
                f"ratings ({bearish}) than bullish ({bullish}) across {total} symbols. "
                f"Market action may be leading the data — tread carefully on new BUYs "
                f"and respect TA's cautious signals."
            )
        if outlook == "bearish" and bullish > bearish:
            return (
                f"DIVERGENCE: Macro `equity_outlook=bearish` but TA has more bullish "
                f"ratings ({bullish}) than bearish ({bearish}) across {total} symbols. "
                f"Market may be pricing a turnaround before Macro data confirms — "
                f"don't ignore high-R/R long setups just because Macro is cautious."
            )
        return ""

    def _build_pm_facts(
        self,
        *,
        positions: list,
        analyses: list,
        total_value: float,
        cash: float,
        recent_performance: dict,
        macro_analysis=None,
    ) -> PMFacts:
        """Quantitative snapshot surfaced to PM as structured fields.

        Phase 4 #4: reduces PM's reliance on LLM-summarized prose for the
        things that are actually numbers (win rate, sector weights, age
        buckets). Prose layers (weekly_narrative, rm_recent_verdicts)
        stay for qualitative continuity.
        """
        import statistics
        from src.execution.broker import _get_sector as _sector_of
        from src.risk.rules import _gross_multiplier

        f = PMFacts()

        # Calibration
        try:
            calib = self.db.compute_trade_calibration(lookback_days=30)
        except Exception as e:
            logger.warning("pm_facts: calibration failed: %s", e)
            calib = {}
        if calib:
            f.closed_trades_30d = int(calib.get("n") or 0)
            f.win_rate_30d_pct = calib.get("win_rate_pct")
            f.avg_return_30d_pct = calib.get("avg_return_pct")
            f.avg_hold_days_30d = calib.get("avg_hold_days")

        # RM discipline
        try:
            rm_rows = self.db.get_recent_agent_outputs(
                agent_name="risk_manager", limit=5,
                before_date=session_date_key(),
            )
        except Exception as e:
            logger.warning("pm_facts: rm outputs failed: %s", e)
            rm_rows = []
        f.rm_verdicts_seen = len(rm_rows)
        for row in rm_rows:
            try:
                data = load_logged_json(row.get("full_response"))
            except (ValueError, TypeError):
                continue
            if not isinstance(data, dict):
                continue
            scale = data.get("scale_all_buys", 1.0)
            try:
                if float(scale) < 1.0:
                    f.rm_scale_downs_last5 += 1
            except (TypeError, ValueError):
                pass
            if data.get("modifications"):
                f.rm_mods_last5 += 1

        # Book state
        if total_value > 0:
            invested = total_value - (cash or 0)
            f.invested_pct = round(invested / total_value * 100, 1)
            f.cash_pct = round((cash or 0) / total_value * 100, 1)
        f.position_count = len(positions)

        # Sector weights (gross multiplier for leveraged ETFs)
        for p in positions:
            if p.qty <= 0 or total_value <= 0:
                continue
            weight = p.market_value * _gross_multiplier(p.symbol) / total_value * 100
            sector = p.sector or _sector_of(p.symbol) or "Unknown"
            f.sector_weights[sector] = round(
                f.sector_weights.get(sector, 0.0) + weight, 1,
            )

        # Age buckets + drift flag
        try:
            position_history = self._build_position_history(positions)
        except Exception:
            position_history = {}
        for p in positions:
            hist = position_history.get(p.symbol) or {}
            days = hist.get("days_held")
            if days is None:
                continue
            if days < 5:
                f.positions_under_5d += 1
            elif days <= 15:
                f.positions_5_to_15d += 1
            else:
                f.positions_over_15d += 1
            # Drift check
            if p.avg_entry and p.qty and total_value > 0:
                weight = p.market_value / total_value * 100
                cost_basis = p.avg_entry * p.qty
                pnl_pct = (p.unrealized_pnl / cost_basis * 100) if cost_basis > 0 else 0
                if weight > 12 and pnl_pct > 10:
                    f.positions_drift_flagged += 1

        # Signal freshness — over ACTIONABLE ratings only. signal_age_days is
        # "days since the rating last changed", so including neutrals turned
        # 133 long-standing neutrals into "130/134 stale, median 78d" and the
        # PM cited it as a reason not to deploy. Neutrals are counted, not aged.
        _buy = {"buy", "strong_buy"}
        _sell = {"sell", "strong_sell"}
        actionable = [a for a in analyses if a.rating in _buy or a.rating in _sell]
        f.tech_signals_count = len(analyses)
        f.tech_actionable_count = len(actionable)
        f.tech_buy_count = sum(1 for a in actionable if a.rating in _buy)
        f.tech_sell_count = sum(1 for a in actionable if a.rating in _sell)
        f.tech_neutral_count = sum(1 for a in analyses if a.rating == "neutral")
        ages = [a.signal_age_days for a in actionable if a.signal_age_days is not None]
        if ages:
            f.tech_actionable_median_age_days = int(statistics.median(ages))
            f.tech_actionable_stale_count = sum(1 for a in ages if a >= 8)

        # System perf
        f.rolling_5d_pct = recent_performance.get("rolling_5d_pct")
        f.rolling_20d_pct = recent_performance.get("rolling_20d_pct")
        f.in_drawdown = bool(recent_performance.get("in_drawdown"))

        # RC3: deployment gap vs the macro target as a hard fact in PM's
        # face. `invested_pct` above is sweep-aware (the DecisionStage view
        # already counts parked T-bills as cash, not exposure).
        try:
            target = None
            if macro_analysis is not None:
                guidance = getattr(macro_analysis, "position_guidance", None)
                target = getattr(guidance, "target_invested_pct", None)
            if isinstance(target, (int, float)) and math.isfinite(target):
                f.macro_target_invested_pct = float(target)
                f.deployment_gap_pp = round(f.invested_pct - float(target), 1)
        except Exception as e:  # noqa: BLE001
            logger.warning("pm_facts: deployment gap failed: %s", e)

        return f

    def _build_calibration_note(self, lookback_days: int = 45) -> str:
        """Render PM's own hit rate + avg return on closed BUYs in the window.

        L4 calibration memory — the answer to 'has my conviction actually paid
        off recently?'. Without this PM keeps sizing confidence on today's
        alignment score alone, even if that score has been losing lately.
        """
        try:
            stats = self.db.compute_trade_calibration(lookback_days=lookback_days)
        except Exception as e:
            logger.warning("calibration_note: stats failed: %s", e)
            return ""
        if not isinstance(stats, dict) or not stats:
            return ""
        try:
            if stats.get("n", 0) < 3:
                return ""
        except TypeError:
            return ""
        lines = [
            f"- Overall (last {stats.get('lookback_days', lookback_days)}d): "
            f"{stats['n']} closed BUYs, win rate {stats['win_rate_pct']:.0f}%, "
            f"avg return {stats['avg_return_pct']:+.2f}%, avg hold {stats['avg_hold_days']:.1f}d"
        ]
        by_size = stats.get("by_size") or {}
        for label, s in by_size.items():
            if not s or s.get("n", 0) == 0:
                continue
            lines.append(
                f"  - {label}: {s['n']} trades, win {s['win_rate_pct']:.0f}%, "
                f"avg {s['avg_return_pct']:+.2f}%, hold {s['avg_hold_days']:.1f}d"
            )
        return "\n".join(lines)

    def _compute_recent_performance(self, current_equity: float) -> dict:
        """Rolling 5-day and 20-day returns from db.daily_pnl, + drawdown flag.

        Used to tell PM 'we've been losing — size down' regardless of what the market
        is doing. Independent of VIX / macro regime (which reflect market, not us).

        Returns e.g. {'rolling_5d_pct': -2.3, 'rolling_20d_pct': -6.1,
                      'in_drawdown': True, 'trailing_days': 18}
        """
        try:
            rows = self.db.get_daily_pnl(limit=25)
        except Exception as e:
            logger.warning("Failed to read daily_pnl for drawdown context: %s", e)
            return {}
        if not rows:
            return {"rolling_5d_pct": None, "rolling_20d_pct": None,
                    "in_drawdown": False, "trailing_days": 0}

        def _pct_change(start_idx: int) -> float | None:
            if start_idx >= len(rows):
                return None
            start_value = rows[start_idx].get("total_value") or 0
            if start_value <= 0:
                return None
            return round((current_equity - start_value) / start_value * 100, 2)

        # rows are newest-first. Every caller runs before the evening writes
        # today's row and passes `last_equity` (the PRIOR close), so rows[0] is
        # the same session as `current_equity` and rows[5] is exactly five
        # sessions earlier. Shifting to rows[4] would make this a 4-day return.
        rolling_5d = _pct_change(5)
        rolling_20d = _pct_change(20)

        in_drawdown = False
        if rolling_5d is not None and rolling_5d < -3.0:
            in_drawdown = True
        if rolling_20d is not None and rolling_20d < -8.0:
            in_drawdown = True

        return {
            "rolling_5d_pct": rolling_5d,
            "rolling_20d_pct": rolling_20d,
            "in_drawdown": in_drawdown,
            "trailing_days": len(rows),
        }

    def _refresh_account_state(self):
        account = self.broker.get_account()
        positions = self.broker.get_positions()
        price_map = {p.symbol: p.current_price for p in positions}
        return account, positions, price_map

    def _news_priority_symbols(self) -> list[str]:
        """Held names first, then the PM's last two target lists — the
        symbols whose news can move today's decisions. Best-effort: any
        lookup failure just shortens the list. Reads the local positions
        table (not the broker) — a prioritization hint isn't worth an extra
        Alpaca round-trip inside the research stage."""
        out: list[str] = []
        try:
            for row in self.db.get_positions(open_only=True) or []:
                sym = str((row or {}).get("symbol") or "").upper()
                if sym and sym not in out:
                    out.append(sym)
        except Exception as e:  # noqa: BLE001
            logger.debug("news priority: positions unavailable: %s", e)
        try:
            rows = self.db.get_recent_agent_outputs(agent_name="portfolio_manager", limit=2)
        except Exception as e:  # noqa: BLE001
            logger.debug("news priority: PM targets unavailable: %s", e)
            rows = []
        for row in rows or []:
            try:
                data = load_logged_json(row.get("full_response"))
                for tgt in (data.get("targets") or []):
                    if isinstance(tgt, dict) and tgt.get("symbol"):
                        sym = str(tgt["symbol"]).upper()
                        if sym not in out:
                            out.append(sym)
            except Exception:  # noqa: BLE001 — one bad row loses only its own targets
                continue
        return out

    def _news_gap_hours(self) -> int | None:
        """Hours since the previous session's 20:00 ET evening news run, plus
        one, capped at 120. None when the calendar is unavailable (the news
        provider then keeps its 24h / Monday 72h default)."""
        from datetime import datetime, time as _time
        try:
            prev = self.broker.previous_trading_day()
            if not isinstance(prev, date):
                return None
            last_run = datetime.combine(prev, _time(20, 0), tzinfo=ET)
            # timestamp(): elapsed time, not wall-clock time, across a DST change.
            hours = (et_now().timestamp() - last_run.timestamp()) / 3600
            return min(math.ceil(hours + 1), 120)
        except Exception as e:  # noqa: BLE001 — optional refinement
            logger.warning("news gap lookup failed, using default lookback: %s", e)
            return None

    def _run_news_update(self, run_id: str, session: str = "morning") -> "NewsIntelligenceReport | None":
        """Fetch news, run intelligence analysis, save report. Session-aware.

        - morning: full 3-layer build. prior_session_report=None.
        - midday:  delta mode. prior_session_report=morning's snapshot.
        - evening: summary mode. prior_session_report=midday's or morning's.

        Session-tagged reports persist alongside the latest full_report.json so
        each session's output is individually recoverable for audit / debug.
        """
        try:
            news_items = self.news_provider.fetch_news(
                min_lookback_hours=self._news_gap_hours())
            news_text = self.news_provider.format_for_prompt(news_items)
            stock_mentions = self.news_provider.tag_symbol_mentions(
                news_items, self.config.trading.universe)
            # Symbol-tagged Alpaca News (held names + recent PM targets
            # first). Feeds only the news analyst's stock-specific section;
            # best-effort — any failure leaves the RSS mentions untouched.
            try:
                from src.data.news import merge_stock_mentions
                alpaca_mentions = self.news_provider.fetch_alpaca_symbol_news(
                    self._news_priority_symbols(), self.config.trading.universe,
                )
                if isinstance(alpaca_mentions, dict) and alpaca_mentions:
                    stock_mentions = merge_stock_mentions(alpaca_mentions, stock_mentions)
            except Exception as e:  # noqa: BLE001 — optional source
                logger.warning("[%s] Alpaca news merge skipped: %s", session, e)
            previous_narrative = self.news_store.load_macro_narrative()
            # For midday/evening, load the most recent prior session report as
            # a diff baseline. Prefer midday over morning when both exist
            # (evening sees the most recent snapshot available).
            prior_session_report = None
            if session == "midday":
                prior_session_report = self.news_store.load_daily_report("morning")
            elif session == "evening":
                prior_session_report = (
                    self.news_store.load_daily_report("midday")
                    or self.news_store.load_daily_report("morning")
                )
            intel_report, result = self.news_analyst.analyze(
                news_text=news_text,
                universe=self.config.trading.universe,
                stock_mentions=stock_mentions,
                previous_narrative=previous_narrative,
                session=session,
                prior_session_report=prior_session_report,
                # 72h on Mondays, more after a holiday: the prompt header
                # must state the window the headlines really cover.
                lookback_hours=self.news_provider.last_lookback_hours,
            )
            if intel_report:
                report_dict = intel_report.model_dump()
                # Bounded tracker (placeholder carry-forward, value clip, key
                # cap) is what EVERY consumer sees: the persisted narrative,
                # today's report file and the in-memory report PM reads.
                # A failed narrative save must not cost the session its
                # daily report: fall back to the unguarded narrative.
                try:
                    saved_narrative = self.news_store.save_macro_narrative(
                        report_dict["macro_narrative"])
                except Exception as exc:
                    logger.warning("[%s] Macro narrative save failed (%s) — "
                                   "continuing with the unguarded tracker",
                                   session, exc)
                    saved_narrative = None
                if isinstance(saved_narrative, dict) and isinstance(
                        saved_narrative.get("key_state_tracker"), dict):
                    report_dict["macro_narrative"] = saved_narrative
                    intel_report.macro_narrative.key_state_tracker = dict(
                        saved_narrative["key_state_tracker"])
                self.news_store.save_daily_report(report_dict, session=session)
                if report_dict.get("stock_news"):
                    self.news_store.save_stock_alerts(report_dict["stock_news"])
                self.news_store.save_raw_headlines(
                    [{"title": i.title, "source": i.source, "summary": i.summary} for i in news_items])
                n_changes = len(intel_report.state_changes)
                n_stocks = len(intel_report.stock_news)
                logger.info("[%s] News intelligence: sentiment=%s, changes=%d, stocks=%d",
                            session, intel_report.market_sentiment, n_changes, n_stocks)
            self.db.insert_agent_log(
                agent_name=f"news_analyst_{session}", run_id=run_id,
                input_summary=f"{len(news_items)} news items",
                input_message=result.user_message,
                output_summary=f"sentiment={intel_report.market_sentiment}, changes={len(intel_report.state_changes)}" if intel_report else "parse_error",
                full_response=result.raw_text,
                model=result.model,
                tokens_used=result.tokens_used,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                cost_usd=result.cost_usd,
                cache_write_tokens=getattr(result, "cache_write_tokens", None),
                cache_read_tokens=getattr(result, "cache_read_tokens", None),
            )
            return intel_report
        except Exception as e:
            logger.error("[%s] News analyst failed: %s", session, e)
            return None

    def _load_earnings_analyses(
        self, run_id: str, session: str = "morning",
        ctx: RunContext | None = None,
    ) -> tuple[list, list]:
        """Hot-path consumer: read cached earnings analyses, never call the LLM.

        The LLM-producing path is `run_earnings_preprocess()`, which runs
        pre-market (08:00-09:15 ET) and synchronously analyzes + confirms
        every new 10-Q/10-K. By the time morning/midday/evening fire, the
        authoritative result is already on disk.

        This method returns:
          - cached analyses for any filing already confirmed by preprocess
          - placeholder `queued=True` entries for filings that preprocess
            missed (e.g. preprocess didn't run, or the filing dropped after
            preprocess but before a later session). PM sees these and sizes
            down accordingly — better than blocking the session on an LLM.

        No background threads, no session-time token spend. The
        `run_id` + `session` + `ctx` signature is preserved for
        compatibility with MorningResearchStage's callable injection.
        """
        try:
            reports = self.earnings_provider.check_and_fetch(self.config.trading.universe)
            if not reports:
                return [], []

            new_reports = [r for r in reports if r.is_new]
            cached_reports = [r for r in reports if not r.is_new]

            cached_results = self.earnings_analyst.analyze_reports(cached_reports)

            for r in new_reports:
                cached_results.append({
                    "symbol": r.symbol,
                    "analysis": None,
                    "is_new": True,
                    "queued": True,
                    "form_type": r.form_type,
                    "filing_date": r.filing_date,
                })

            if new_reports:
                symbols = ", ".join(r.symbol for r in new_reports)
                logger.warning(
                    "[%s] %d filings missed pre-market preprocessing (%s); "
                    "surfacing as placeholder only — PM will size down.",
                    session, len(new_reports), symbols,
                )

            logger.info(
                "[%s] Earnings: %d cached analyses, %d unanalyzed placeholders",
                session, len(cached_results) - len(new_reports), len(new_reports),
            )
            return reports, cached_results
        except Exception as e:
            # audit round 2: swallowing here made data_status["earnings"]
            # "failed" unreachable — a full SEC-EDGAR outage was
            # indistinguishable from "no filings today", so RM's
            # data_degraded advisory never counted earnings. Morning routes
            # through MorningResearchStage, whose except sets the status;
            # midday/evening call sites wrap this locally to keep their
            # continue-without-earnings behavior.
            logger.error("[%s] Earnings load failed: %s", session, e)
            raise

    # ---------------------------------------------------------------
    # Morning stages (extracted from the legacy monolithic run_morning).
    # Phase 4 #1 final wire-up: each stage is a method taking ctx; the
    # orchestrating run_morning just composes them. Stages can be tested
    # individually by constructing a ctx, populating the needed fields,
    # and calling the method directly.
    # ---------------------------------------------------------------

    def _check_late_breach_and_emergency_liquidate(
        self, run_id: str, where: str,
    ) -> dict | None:
        """Refresh broker state and emergency-liquidate if the daily-loss
        limit was crossed mid-session.

        Used by morning at the post-research checkpoint and (potentially)
        by other long-running phases to close the gap between the
        pre-research circuit breaker (#45) and the pre-execution recheck
        (#48). On a slow-OpenAI day research can take 5-10 min — plenty
        of time for the tape to gap through the limit while morning is
        still computing.

        Returns the emergency-sold response dict on breach, None to
        proceed. ``where`` is a short tag for the log message
        (post-research / post-decision / etc).
        """
        try:
            account = self.broker.get_account()
            positions = self.broker.get_positions()
        except Exception as exc:
            logger.warning(
                "Late-breach check (%s): broker query failed: %s — "
                "proceeding without recheck", where, exc,
            )
            return None

        total_value = account["portfolio_value"]
        last_equity = account.get("last_equity", total_value)
        daily_pnl = total_value - last_equity

        loss_violation = self.risk_engine.check_daily_loss(last_equity, daily_pnl)
        if not (loss_violation and positions):
            return None

        logger.warning(
            "Morning late-breach (%s): %s — force-liquidating before "
            "early-return; intra would otherwise wait 30 min",
            where, loss_violation.message,
        )
        orders = self._midday_emergency_liquidate(positions, loss_violation, run_id)
        return {
            "status": "emergency_sold",
            "orders": orders,
            "run_id": run_id,
        }

    def _midday_emergency_liquidate(
        self, positions, loss_violation, run_id: str,
    ) -> list[dict]:
        """Force-close every position when daily loss breaches the cap.

        Isolated from run_midday so the midday execution flow stays
        readable. Uses a 1% slippage cushion on the limit (vs the 0.5%
        used for ordinary sells) because the tape is usually ugly when
        this fires.
        """
        logger.warning(
            "MIDDAY RISK ALERT: %s — force-closing all positions",
            loss_violation.message,
        )
        # Reconcile pending fills BEFORE the per-symbol idempotence dedupe.
        # Without this, a stale 'submitted' row whose broker order was
        # actually cancelled/expired/rejected (e.g., halted symbol, day-order
        # expiry) would falsely mask the symbol as "still in flight" and
        # block this fresh emergency exit — the circuit breaker would
        # silently stop trying to sell. Reconciliation flips terminal
        # statuses in DB so has_pending_action_for_symbol sees truth.
        self._reconcile_fills()
        # Cancel the day's resting entry BUY limits BEFORE selling (audit
        # round 2): a DAY entry order left working would re-buy into the very
        # crash the breaker is liquidating — "force-close everything" must
        # mean pending intentions too. Best-effort; preserves protective legs.
        try:
            self.broker.cancel_open_entry_orders()
        except Exception as exc:  # noqa: BLE001
            logger.warning("emergency liquidate: entry-order cancel failed: %s", exc)
        orders: list[dict] = []
        pending_protections: list[dict] = []
        for p in positions:
            try:
                qty = self._full_sell_qty(p.qty)
                if qty is None:
                    continue
                if self.db.has_pending_action_for_symbol(p.symbol, "EMERGENCY_SELL"):
                    logger.info(
                        "Midday emergency sell: skipping %s — prior "
                        "EMERGENCY_SELL submission still pending at broker",
                        p.symbol,
                    )
                    continue
                emergency_limit = round(p.current_price * 0.99, 2)
                # audit F1 review #1: snapshot -> persist WAL -> cancel.
                sale = self._submit_protected_sell(
                    symbol=p.symbol, qty=qty, limit_price=emergency_limit,
                    reference_price=p.current_price, position_qty_before_sell=p.qty,
                    label="EMERGENCY_SELL",
                )
                if sale is None:
                    continue
                order, prot = sale
                pending_protections.append(prot)
                orders.append(order)
                self.db.insert_trade(
                    symbol=p.symbol, action="EMERGENCY_SELL", qty=qty,
                    price=emergency_limit,
                    reasoning=f"Daily loss limit breached: {loss_violation.message}",
                    run_id=run_id,
                    broker_order_id=order.get("id"),
                    fill_status="submitted",
                )
                logger.info(
                    "Emergency sell: %s %s @ limit $%.2f",
                    self._format_qty(qty), p.symbol, emergency_limit,
                )
            except Exception as e:
                logger.error("Emergency sell failed for %s: %s", p.symbol, e)
        # Wait + finalize: if any limit didn't fill, restore the original
        # stops so the position doesn't ride the rest of the session naked.
        self._finalize_pending_protections(
            pending_protections, context="Midday emergency",
        )
        return orders

    def _symbols_already_trimmed_today(self) -> set[str]:
        """Symbols that received a sell-side action earlier today (ET).

        Used by position_reviewer's same-day-trim discipline at midday/close:
        if midday already trimmed AMZN at +12% on TARGET_BREACH, close should
        not trim it AGAIN at +13% on the same flag — that loop produced a
        73% one-day cut on a still-working position (2026-05-04 AMZN 41 →
        21 → 11 shares).

        Sell-side = REDUCE / SELL / TAKE_PROFIT / PARTIAL_SELL(...) /
        EMERGENCY_SELL / FORCE_DELEVER. TRAIL_STOP and HOLD do NOT count
        (TRAIL_STOP is stop adjustment, HOLD is no-op).

        Filters out canceled / rejected / expired orders that filled ZERO
        shares — if a SELL was submitted earlier and the broker rejected it,
        the symbol is fair game for re-trying. A PARTIAL fill still blocks:
        those shares left the book, so a second trim today would be the
        double-application this guard exists to prevent. Pending (`submitted`)
        and `filled` rows both block, so we never double-submit on the same
        symbol within one day.
        """
        try:
            rows = self.db.get_trades(today_only=True, limit=200)
        except Exception as exc:
            logger.warning(
                "_symbols_already_trimmed_today: query failed: %s", exc,
            )
            return set()
        sell_actions = {
            "REDUCE", "SELL", "TAKE_PROFIT",
            "EMERGENCY_SELL", "FORCE_DELEVER",
        }
        out: set[str] = set()
        for r in rows:
            action = (r.get("action") or "").upper()
            # Normalise PARTIAL_SELL(15%) → PARTIAL_SELL.
            base_action = action.split("(", 1)[0].strip()
            if base_action not in sell_actions and base_action != "PARTIAL_SELL":
                continue
            # A terminal-fail status that nevertheless moved shares IS a trim.
            # Filtering on fill_status alone (2026-07-16 audit) let a
            # partially-filled-then-canceled REDUCE fall through: the shares
            # left the book at midday, but close saw a clean slate and was free
            # to trim the same name again on the same soft flag — the exact
            # 2026-05-04 AMZN 41→21→11 double-trim this guard exists to stop.
            # `_trade_executed_or_pending` is the codebase's existing contract
            # for this (NULL/submitted/filled → yes; canceled/rejected/expired
            # → only when fill_qty > 0), and matches db._executed_trade_predicate.
            if not self._trade_executed_or_pending(r):
                continue
            sym = r.get("symbol")
            if sym:
                out.add(sym)
        return out

    def _atr_for_symbol(self, symbol: str) -> float | None:
        """ATR(14) from ~30 days of daily bars; None when unknowable.

        Used by the TRAIL_STOP noise-band clamp and the position-facts
        vol-unit metrics. Failure is always None (callers degrade to the
        pre-clamp behavior) — never raises.
        """
        try:
            bars = self.market.get_ohlcv(symbol, 30) or []
            if len(bars) < 15:
                return None
            from src.data.technical import compute_indicators
            atr = compute_indicators(symbol, bars).atr_14
            return float(atr) if atr and atr > 0 else None
        except Exception as e:  # noqa: BLE001
            logger.warning("ATR fetch failed for %s: %s", symbol, e)
            return None

    def _trail_tightened_recently(self, symbol: str, calendar_days: int = 4) -> bool:
        """True when a non-canceled TRAIL_STOP for `symbol` landed within the
        last `calendar_days` days (~2 trading days across a weekend).

        RC1 forensics (2026-07-16): the reviewer's ≥1.02×old_stop min-bump
        rule means every ACCEPTED trail tightens ≥2%; per-session trailing
        marched stops into the daily-noise band in 3-4 sessions (GE was
        ratcheted 325→350 in 8 sessions on one flag). A cooldown makes
        tightening a considered, at-most-every-other-day act.
        """
        try:
            rows = self.db.get_trades(symbol=symbol, limit=10)
        except Exception as e:  # noqa: BLE001
            logger.warning("trail cooldown query failed for %s: %s", symbol, e)
            return False
        from datetime import datetime as _dt, timedelta, timezone
        cutoff = _dt.now(timezone.utc) - timedelta(days=calendar_days)
        for row in rows:
            if (row.get("action") or "").upper() != "TRAIL_STOP":
                continue
            # NOTE (audit round 2): no fill_status filter here. A TRAIL_STOP
            # row is only written AFTER the broker accepted the replace, so
            # fill_status='canceled' means accepted-then-superseded (a later
            # trail replaced this stop) — the tighten still happened and is
            # still cooldown evidence. Skipping canceled rows silently
            # disabled the cooldown for exactly the ratchet chains it exists
            # to stop.
            # Ex-div adjustments also write TRAIL_STOP rows, but they LOWER
            # the stop (dividend-drop compensation) — counting them as a
            # "tighten" would hand every dividend payer a spurious cooldown.
            # Same idiom as the ex-div idempotence check.
            if "ex-div" in (row.get("reasoning") or "").lower():
                continue
            ts = row.get("timestamp") or ""
            try:
                dt = _dt.fromisoformat(ts.replace("Z", "+00:00")) if "T" in ts \
                    else _dt.strptime(ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                continue
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if dt >= cutoff:
                return True
        return False

    def _midday_execute_llm_actions(
        self, positions, review, run_id: str, blocked_symbols: set[str] | None = None,
        already_trimmed_today: set[str] | None = None,
    ) -> list[dict]:
        """Dispatch LLM-recommended SELL / REDUCE / TRAIL_STOP actions to broker.

        Dedups same-symbol conflicting actions by priority (SELL > REDUCE >
        TRAIL_STOP > HOLD) to avoid the broker seeing two orders fighting
        each other on one position. `blocked_symbols` lets midday suppress
        LLM exits for symbols that already have an in-flight system sell order.
        """
        orders: list[dict] = []
        pending_protections: list[dict] = []
        blocked = {
            symbol.strip().upper()
            for symbol in (blocked_symbols or set())
            if symbol and symbol.strip()
        }
        _priority = {"SELL": 0, "REDUCE": 1, "TRAIL_STOP": 2, "HOLD": 3}
        best_by_symbol: dict[str, dict] = {}
        actions_raw = review.actions if review else []
        actions_list = [a.model_dump() for a in actions_raw]
        for ai in actions_list:
            sym = (ai.get("symbol") or "").strip().upper()
            if not sym:
                continue
            curr = best_by_symbol.get(sym)
            if curr is None or _priority.get(ai.get("action"), 99) < _priority.get(curr.get("action"), 99):
                best_by_symbol[sym] = ai
        if len(best_by_symbol) < len(actions_list):
            dropped = len(actions_list) - len(best_by_symbol)
            logger.info(
                "Midday: collapsed %d duplicate same-symbol actions "
                "(priority SELL>REDUCE>TRAIL_STOP>HOLD)", dropped,
            )

        if not best_by_symbol:
            return orders

        already_trimmed = {
            symbol.strip().upper()
            for symbol in (already_trimmed_today or set())
            if symbol and symbol.strip()
        }
        for action_item in best_by_symbol.values():
            act = action_item.get("action")
            if act not in ("SELL", "REDUCE", "TRAIL_STOP"):
                continue
            symbol = action_item.get("symbol", "")
            if symbol in blocked:
                logger.info(
                    "Midday: skipping %s %s — auto take-profit sell still in flight",
                    act, symbol,
                )
                continue
            # Same-day trim discipline: a symbol that already had a sell-side
            # action TODAY (auto-TP, midday REDUCE, etc.) is off-limits for
            # additional REDUCE / SELL on a SECOND session unless the LLM
            # explicitly cites a hard trigger in the reason. TRAIL_STOP is
            # exempt — adjusting a stop is not selling shares.
            #
            # 2026-05-04 AMZN: midday REDUCE 20 of 41 @ +12.4% on TARGET_BREACH,
            # then close REDUCE 10 of 21 @ +13.8% on the SAME TARGET_BREACH
            # flag = 73% one-day trim on a strengthening thesis. Mechanical
            # double-application of one signal violates "good stocks are meant
            # to be held".
            if (
                act in ("SELL", "REDUCE")
                and symbol in already_trimmed
                and not _reason_cites_hard_trigger(action_item.get("reason", ""))
            ):
                logger.warning(
                    "Position reviewer: skipping %s %s — already trimmed today "
                    "and no hard trigger cited. Reason: %r",
                    act, symbol, (action_item.get("reason") or "")[:160],
                )
                continue
            existing = [p for p in positions if p.symbol == symbol]
            if not existing or existing[0].qty <= 0:
                logger.warning("Midday: skipping %s %s — no matching position",
                               act, symbol)
                continue
            try:
                if act == "TRAIL_STOP":
                    try:
                        new_stop = float(action_item.get("new_stop_price") or 0)
                    except (TypeError, ValueError):
                        new_stop = 0.0
                    if new_stop <= 0:
                        logger.warning(
                            "Midday: TRAIL_STOP %s skipped — missing/invalid new_stop_price",
                            symbol,
                        )
                        continue
                    if new_stop >= existing[0].current_price:
                        logger.warning(
                            "Midday: TRAIL_STOP %s skipped — new_stop $%.2f >= current $%.2f",
                            symbol, new_stop, existing[0].current_price,
                        )
                        continue
                    # Sanity: stop < 50% of current price is almost certainly
                    # an LLM typo. Leaving the old stop is safer than
                    # replacing it with a non-protective one.
                    if new_stop < existing[0].current_price * 0.5:
                        logger.warning(
                            "Midday: TRAIL_STOP %s skipped — new_stop $%.2f is <50%% of current $%.2f (likely LLM error)",
                            symbol, new_stop, existing[0].current_price,
                        )
                        continue
                    # RC1 exit-quality clamps (2026-07-16 forensics: 5 trail
                    # fills missed avg +30.7% post-exit; LLY was whipsawed
                    # twice identically). A hard-trigger citation in the
                    # reason bypasses both — mirroring the SELL/REDUCE gate.
                    if not _reason_cites_hard_trigger(action_item.get("reason", "")):
                        # (a) Ratchet cooldown: at most one accepted tighten
                        # per ~2 trading days per symbol.
                        if self._trail_tightened_recently(symbol):
                            logger.warning(
                                "Midday: TRAIL_STOP %s skipped — a trail was "
                                "already tightened within the last 2 trading "
                                "days (ratchet cooldown; cite a hard trigger "
                                "to bypass)", symbol,
                            )
                            continue
                        # (b) Noise-band clamp: a stop inside 1.25×ATR14 of
                        # the current price sits inside one day's normal
                        # range — it converts routine volatility into a
                        # realized exit. Keep the old stop instead.
                        atr = self._atr_for_symbol(symbol)
                        if atr is not None:
                            noise_floor = existing[0].current_price - 1.25 * atr
                            if new_stop > noise_floor:
                                logger.warning(
                                    "Midday: TRAIL_STOP %s skipped — new_stop "
                                    "$%.2f is inside the 1.25×ATR noise band "
                                    "(floor $%.2f, ATR14 $%.2f); routine "
                                    "volatility would fill it. Old stop kept; "
                                    "cite a hard trigger to bypass.",
                                    symbol, new_stop, noise_floor, atr,
                                )
                                continue
                    order = self.broker.replace_stop_loss(symbol, new_stop)
                    if order:
                        if isinstance(order, dict):
                            order.setdefault("action", "TRAIL_STOP")  # audit F5
                        orders.append(order)
                        self.db.insert_trade(
                            symbol=symbol, action="TRAIL_STOP",
                            qty=existing[0].qty, price=new_stop,
                            reasoning=action_item.get("reason", "midday trailing stop"),
                            run_id=run_id,
                            stop_loss=new_stop,
                            broker_order_id=order.get("id"),
                            fill_status="submitted",
                        )
                        logger.info(
                            "Midday action: TRAIL_STOP %s → $%.2f — %s",
                            symbol, new_stop, action_item.get("reason"),
                        )
                    continue

                if act == "REDUCE":
                    qty = self._reduce_sell_qty(existing[0].qty)
                else:
                    qty = self._full_sell_qty(existing[0].qty)
                if qty is None:
                    continue
                sell_limit = round(existing[0].current_price * 0.995, 2)
                position_qty = existing[0].qty
                # audit F1 review #1: snapshot -> persist WAL -> cancel.
                sale = self._submit_protected_sell(
                    symbol=symbol, qty=qty, limit_price=sell_limit,
                    reference_price=existing[0].current_price,
                    position_qty_before_sell=position_qty, label=act,
                )
                if sale is None:
                    continue
                order, prot = sale
                pending_protections.append(prot)
                orders.append(order)
                self.db.insert_trade(
                    symbol=symbol, action=act, qty=qty,
                    price=existing[0].current_price,
                    reasoning=action_item.get("reason", "midday review"),
                    run_id=run_id,
                    broker_order_id=order.get("id"),
                    fill_status="submitted",
                )
                logger.info(
                    "Midday action: %s %s %s — %s",
                    act, self._format_qty(qty),
                    symbol, action_item.get("reason"),
                )
            except Exception as e:
                logger.error("Midday order failed for %s: %s", symbol, e)
        self._finalize_pending_protections(
            pending_protections, context="Midday reviewer",
        )
        return orders

    def _cover_unintended_shorts(self, ctx: RunContext) -> list[dict]:
        """Session-entry guard: buy-to-cover any position with qty < 0.

        This is a long-only book (inverse ETFs are the only hedge); a
        negative qty is ALWAYS a bug, never a decision. 2026-09-22 review:
        CCJ had been short -17 shares since 2026-09-01 — a SELL submitted
        from a stale snapshot after the GTC stop had already flattened the
        lot — and nothing in the system detected or closed it for three
        weeks (the evening analyst kept asking to "cover the residual CCJ
        short" into the void). `_submit_protected_sell` now clamps to the
        live qty so this cannot recur; this guard closes anything that
        still slips through (or pre-dates the fix). Limit 1% above market —
        fill certainty over price, as in `_force_delever`. Runs BEFORE any
        LLM stage; refreshes ctx on completion. Action `COVER_SHORT` keeps
        the row out of BUY-lot calibration and SELL grading.
        """
        shorts = [p for p in ctx.positions if p.qty < 0]
        if not shorts:
            return []
        orders: list[dict] = []
        for p in shorts:
            qty = abs(float(p.qty))
            if not p.current_price or p.current_price <= 0:
                logger.error(
                    "COVER_SHORT: %s qty=%s has no price — cannot size a cover; "
                    "close it manually", p.symbol, self._format_qty(p.qty),
                )
                continue
            limit = round(p.current_price * 1.01, 2)
            logger.error(
                "UNINTENDED SHORT detected: %s qty=%s @ avg %.2f — buying to "
                "cover %s @ limit $%.2f (long-only book; a short is always a bug)",
                p.symbol, self._format_qty(p.qty), p.avg_entry,
                self._format_qty(qty), limit,
            )
            try:
                # A resting entry BUY for the same symbol would ALSO cover —
                # cancel it first so we don't end up long by accident.
                self.broker.cancel_open_entry_orders(symbol=p.symbol)
            except Exception as exc:  # noqa: BLE001
                logger.warning("COVER_SHORT: entry-order cancel failed for %s: %s",
                               p.symbol, exc)
            try:
                order = self.broker.submit_order(
                    symbol=p.symbol, qty=qty, side="buy",
                    limit_price=limit, reference_price=p.current_price,
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("COVER_SHORT: submit failed for %s: %s", p.symbol, exc)
                continue
            if not self._order_accepted(order, p.symbol, "buy"):
                continue
            if isinstance(order, dict):
                order.setdefault("action", "COVER_SHORT")
            orders.append(order)
            try:
                self.db.insert_trade(
                    symbol=p.symbol, action="COVER_SHORT", qty=qty,
                    price=p.current_price,
                    reasoning=(
                        f"session-entry guard: unintended short qty="
                        f"{self._format_qty(p.qty)} (avg {p.avg_entry:.2f}) "
                        f"buy-to-cover; long-only book"
                    ),
                    run_id=ctx.run_id, broker_order_id=order.get("id"),
                    fill_status="submitted",
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("COVER_SHORT: insert_trade failed for %s: %s",
                             p.symbol, exc)
            try:
                self.broker.wait_for_order_terminal(order.get("id"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("COVER_SHORT: wait failed for %s: %s", p.symbol, exc)
        if orders:
            try:
                account = self.broker.get_account()
                ctx.positions = self.broker.get_positions()
                ctx.cash = account["cash"]
                ctx.total_value = account["portfolio_value"]
                ctx.last_equity = account.get("last_equity", ctx.total_value)
                still = [p.symbol for p in ctx.positions if p.qty < 0]
                logger.warning(
                    "COVER_SHORT complete: %d order(s); post-refresh cash=$%.2f; "
                    "remaining shorts=%s", len(orders), ctx.cash, still or "none",
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("COVER_SHORT: broker refresh failed: %s", exc)
        return orders

    def _force_delever(self, ctx: RunContext) -> list[dict]:
        """Safety net for `allow_margin=False` accounts.

        When cash is meaningfully negative at session start we do NOT trust
        the LLM to pick which positions to cut — we force-sell biggest-loser
        first (most negative unrealized P&L, largest size as tiebreaker)
        until projected cash is ≥ 0. This runs BEFORE any decision / review
        stage, so the rest of the session operates on a clean, cash-only
        snapshot.

        Rationale: the DE-LEVER MANDATE in the PM / midday prompts is
        advisory — if the LLM emits only HOLDs, margin sits. Users who opt
        in to `allow_margin=False` want structural enforcement, not an LLM
        nudge. Speed and safety > LLM judgment here.

        Sell limit uses a 1% below-market buffer (same as
        `_midday_emergency_liquidate`) because we prioritize fill over price
        when clearing an unintended margin position.

        Returns the submitted orders list (empty when no de-lever is needed).
        ctx.cash / positions / total_value are refreshed from broker after
        fills so downstream stages see truth.
        """
        # `config` may be missing in tests that bypass __init__ via
        # TradingPipeline.__new__. Treat that as "not configured for cash-only
        # policy" and skip — the full-init pipeline always has config.
        risk_cfg = getattr(getattr(self, "config", None), "risk", None)
        if risk_cfg is None or bool(getattr(risk_cfg, "allow_margin", False)):
            return []
        from src.risk.constants import MARGIN_DEFICIT_FLOOR_USD
        if ctx.cash >= -MARGIN_DEFICIT_FLOOR_USD:
            return []

        deficit = -ctx.cash
        logger.warning(
            "FORCE DE-LEVER: cash=$%.2f, deficit=$%.2f — auto-selling to restore "
            "cash ≥ 0 (allow_margin=False)", ctx.cash, deficit,
        )
        # A resting entry BUY would deepen the very deficit this sweep exists
        # to clear the moment it fills — cancel entries before selling.
        try:
            self.broker.cancel_open_entry_orders()
        except Exception as exc:  # noqa: BLE001
            logger.warning("force de-lever: entry-order cancel failed: %s", exc)

        sellable = [p for p in ctx.positions if p.qty > 0]
        if not sellable:
            logger.error(
                "FORCE DE-LEVER: cash=$%.2f deficit=$%.2f but no long positions "
                "to sell — account stuck on margin until cash arrives externally",
                ctx.cash, deficit,
            )
            return []

        # Two-tier ordering: prefer longs over inverse-ETF hedges before
        # falling back to the loss-magnitude rule.
        #
        # Inverse ETFs (SH / SDS / PSQ / SQQQ) have `_effective_multiplier < 0`
        # — they HEDGE long exposure. A "biggest-loser-first" pass that
        # ignores direction can pick a hedge in any market where the long
        # book is profitable (the hedge tends to lose precisely when the
        # rest is winning). Selling the hedge first leaves the remaining
        # longs naked, AMPLIFYING directional exposure — the opposite of
        # what cash-only de-lever is trying to do (which is "shrink risk
        # to fit cash"). Cash-flow-wise both raise cash equally, but
        # risk-wise they're opposite.
        #
        # Tier key (lower = sells earlier):
        #  -1 → cash-sweep vehicle (parked T-bills ARE cash — always the
        #       first thing to liquidate; selling anything else first would
        #       realize market risk to cover a deficit that parked cash
        #       can cover for free)
        #   0 → long (effective_mul > 0)
        #   1 → inverse-ETF hedge (effective_mul < 0)
        # Within each tier, classic biggest-loser-first ordering:
        #   - most negative unrealized_pnl
        #   - then larger market_value (clear deficit in fewer orders)
        #   - then symbol alphabetical (deterministic across runs)
        from src.risk.rules import _effective_multiplier
        sweeper = self._sweeper()
        sweep_symbol = sweeper.symbol if sweeper is not None else None
        core = self._core_beta()
        core_symbol = core.symbol if core is not None else None
        def _tier(p):
            if sweep_symbol is not None and p.symbol == sweep_symbol:
                return -1
            if core_symbol is not None and p.symbol == core_symbol:
                return -0.5   # index beta goes before any alpha position
            return 0 if _effective_multiplier(p.symbol) > 0 else 1
        targets = sorted(
            sellable,
            key=lambda p: (_tier(p), p.unrealized_pnl, -p.market_value, p.symbol),
        )

        orders: list[dict] = []
        pending_protections: list[dict] = []
        projected_proceeds = 0.0
        for p in targets:
            if projected_proceeds >= deficit:
                break
            is_sweep = sweep_symbol is not None and p.symbol == sweep_symbol
            is_core = core_symbol is not None and p.symbol == core_symbol
            if (is_sweep or is_core) and p.current_price and p.current_price > 0:
                # audit round 2: only unpark what the deficit needs (plus a
                # 2% cushion) — full-liquidating an $80k T-bill balance for a
                # $200 deficit forced a full re-park at the session bookend,
                # a pointless round-trip. Real positions keep whole-position
                # sells (partial de-levers of losers re-review next session).
                import math as _math
                needed = (deficit - projected_proceeds) * 1.02
                qty = min(float(_math.ceil(needed / p.current_price)), p.qty)
                if qty >= p.qty:
                    qty = self._full_sell_qty(p.qty)
            else:
                qty = self._full_sell_qty(p.qty)
            if qty is None or qty <= 0:
                continue
            sell_limit = round(p.current_price * 0.99, 2)
            # The sweep vehicle's exit is recorded as SWEEP_SELL, not
            # FORCE_DELEVER (audit round 2): action names are the sweep's
            # ledger-isolation mechanism — a FORCE_DELEVER row on SGOV leaks
            # into evening sell-grading and calibration as if it were a
            # trading decision.
            sale = self._submit_protected_sell(
                symbol=p.symbol, qty=qty, limit_price=sell_limit,
                reference_price=p.current_price, position_qty_before_sell=p.qty,
                label=("SWEEP_SELL" if is_sweep
                       else "CORE_BETA_SELL" if is_core else "FORCE_DELEVER"),
            )
            if sale is None:
                continue
            order, prot = sale
            pending_protections.append(prot)
            try:
                # Count the proceeds BEFORE the ledger write: the SELL is
                # already live at the broker, so its cash is coming whether or
                # not we manage to record it. Booking it only after a
                # successful insert_trade meant a DB hiccup left
                # projected_proceeds short, and the loop force-sold the NEXT
                # position to cover a deficit the in-flight order had already
                # covered — liquidating real holdings over a bookkeeping
                # failure (2026-07-16 audit).
                # Conservative estimate: market × 0.99 (matches our limit).
                projected_proceeds += p.market_value * 0.99
                orders.append(order)
                logger.info(
                    "FORCE DE-LEVER SELL %s qty=%s @ limit=$%.2f "
                    "(unrealized_pnl=$%.2f, mkt_value=$%.2f)",
                    p.symbol, self._format_qty(qty), sell_limit,
                    p.unrealized_pnl, p.market_value,
                )
                self.db.insert_trade(
                    symbol=p.symbol,
                    action=("SWEEP_SELL" if is_sweep
                            else "CORE_BETA_SELL" if is_core else "FORCE_DELEVER"),
                    qty=qty,
                    price=p.current_price,
                    reasoning=(
                        f"cash-only auto de-lever: session opened with "
                        f"cash=${ctx.cash:.2f} (deficit ${deficit:.2f}); "
                        f"biggest-loser-first sweep"
                    ),
                    run_id=ctx.run_id,
                    broker_order_id=order.get("id"),
                    fill_status="submitted",
                )
            except Exception as e:
                logger.error(
                    "FORCE DE-LEVER SELL %s failed: %s — the order may still be "
                    "live at the broker; its proceeds are already counted so the "
                    "sweep will not over-liquidate", p.symbol, e,
                )

        # Block the session until fills land so the post-refresh cash is real.
        # Then finalize protection — if any limit didn't fill, restore the
        # original stop coverage so the position isn't left naked.
        self._finalize_pending_protections(
            pending_protections, context="FORCE DE-LEVER",
        )

        # Refresh ctx so downstream stages see post-sell truth.
        try:
            account = self.broker.get_account()
            ctx.positions = self.broker.get_positions()
            ctx.cash = account["cash"]
            ctx.total_value = account["portfolio_value"]
            ctx.last_equity = account.get("last_equity", ctx.total_value)
            logger.info(
                "FORCE DE-LEVER complete: %d orders, post-refresh cash=$%.2f, "
                "positions=%d",
                len(orders), ctx.cash, len(ctx.positions),
            )
        except Exception as e:
            logger.error("FORCE DE-LEVER: broker refresh failed: %s", e)

        return orders

    def _execution_stage(self, ctx: RunContext) -> list[dict]:
        """Delegates to ExecutionStage (class lives in pipeline_stages.py)."""
        return self.execution_stage.run(ctx)

    def _risk_stage(self, ctx: RunContext) -> dict | None:
        """Delegates to RiskStage (class lives in pipeline_stages.py)."""
        return self.risk_stage.run(ctx)

    def _decision_stage(self, ctx: RunContext):
        """Delegates to DecisionStage (class lives in pipeline_stages.py)."""
        self.decision_stage.run(ctx)

    def run_morning(self) -> dict:
        ctx = RunContext.start("morning")
        run_id = ctx.run_id
        logger.info("=== Morning run started: %s ===", run_id)

        _td = self._is_trading_day()
        if _td is None:
            return self._calendar_unavailable_result(run_id, "Morning", orders=[])
        if not _td:
            logger.info("Morning run skipped: market closed for non-trading day")
            return {"status": "market_holiday", "orders": [], "run_id": run_id}

        try:
            # 0a. Drain orphaned protection-restore intents from prior
            # sessions where finalize had to bail (lingering SELL didn't
            # converge, or broker API hiccup). Each drained row brings a
            # symbol's stop coverage back in line with broker reality.
            self._drain_pending_protection_restores()
            # audit F4: resolve BUY write-ahead orphans from a prior
            # crashed session before this run touches positions/cash.
            self._reconcile_orphan_pending_submits()
            self._sync_broker_stop_exits()  # audit 2026-12 #13
            # 0b. Broker-truth coverage audit (independent of the WAL): catch
            # any long that's gone naked WITHOUT leaving a recovery row.
            coverage_gaps = self._reconcile_stop_coverage()

            # 0. Cancel stale entry orders from previous sessions, but preserve live protective exits.
            self.broker.cancel_open_entry_orders()

            # 1. Get account state (snapshot into ctx). Explicit guard mirrors
            # `run_intra_check` — a broker-API failure at snapshot time should
            # bail cleanly with a clear status, not propagate an exception
            # that leaves `ctx` half-populated and every downstream stage
            # guessing at state.
            try:
                account = self.broker.get_account()
                positions = self.broker.get_positions()
            except Exception as e:
                logger.error("Morning: broker snapshot failed: %s", e)
                return {
                    "status": "broker_error", "orders": [],
                    "run_id": run_id, "error": str(e),
                }
            cash = account["cash"]
            total_value = account["portfolio_value"]
            last_equity = account.get("last_equity", total_value)
            ctx.account = account
            ctx.positions = positions
            ctx.cash = cash
            ctx.total_value = total_value
            ctx.last_equity = last_equity
            logger.info("Account: $%.2f total, $%.2f cash, %d positions (last close $%.2f)",
                         total_value, cash, len(positions), last_equity)

            # 1a. Cash-only safety net — force-sell if margin was entered before
            # this session. Refreshes ctx.cash / positions on completion, so
            # every stage below runs on clean truth.
            self._force_delever(ctx)
            # 1b. Long-only invariant — buy-to-cover any qty<0 (always a bug).
            self._cover_unintended_shorts(ctx)
            positions = ctx.positions
            cash = ctx.cash
            total_value = ctx.total_value
            last_equity = ctx.last_equity

            # Hard circuit breaker before any LLM/research work. If the account
            # opens through the daily-loss limit, deterministic liquidation must
            # not depend on PM/RM producing a tradeable plan later in the run.
            daily_pnl = total_value - last_equity
            loss_violation = self.risk_engine.check_daily_loss(last_equity, daily_pnl)
            if loss_violation and positions:
                logger.warning(
                    "Morning risk alert before research: %s — force-closing all positions",
                    loss_violation.message,
                )
                orders = self._midday_emergency_liquidate(positions, loss_violation, run_id)
                # Any same-day plan is superseded by the liquidation — a
                # stale unconsumed checkpoint must not resume, and the
                # dead-man probe must not read this as a killed morning.
                from src import decision_checkpoint as _dc
                _dc.mark_consumed("morning")
                _dc.write_status("morning", "emergency_sold")
                return {
                    "status": "emergency_sold",
                    "orders": orders,
                    "run_id": run_id,
                }

            # RC2 resume lane: a prior morning tick may have been killed by
            # the wrapper timeout AFTER the PM produced a plan but BEFORE the
            # RiskStage reviewed it (the observed death mode: 61/61 BUY-
            # proposal days destroyed at the PM→RM boundary during the
            # 6/30-7/15 relay outage). If today's unconsumed checkpoint
            # exists and is fresh, skip research+PM entirely — the full
            # preamble above (drains, coverage audit, force_delever, circuit
            # breaker, FRESH account snapshot) has already run, and the
            # RiskStage + execution guards below all operate on live state.
            # RM always re-runs; there is no resume-past-RM.
            from src import decision_checkpoint as _dc
            resumed = _dc.load("morning")
            if resumed is not None:
                logger.warning(
                    "RESUME LANE: unconsumed decision checkpoint from %s "
                    "(age %.0f min, %d decisions) — skipping research+PM, "
                    "re-entering at RiskStage on fresh account state",
                    resumed["run_id"], resumed["age_minutes"],
                    len(resumed["portfolio_decision"].decisions),
                )
                ctx.macro_summary = resumed["macro_summary"]
                ctx.macro_analysis = resumed["macro_analysis"]
                ctx.news_intel = resumed["news_intel"]
                ctx.analyses = resumed["analyses"]
                ctx.earnings_results = resumed["earnings_results"]
                ctx.data_status = resumed["data_status"]
                ctx.portfolio_decision = resumed["portfolio_decision"]
                portfolio_decision = ctx.portfolio_decision
                # Rehydrate bars for the plan's BUY symbols (zero-LLM, fresh
                # data). The checkpoint deliberately omits symbols_bars
                # (huge); without this the entry ATR stop floor silently
                # no-ops and the correlation advisory false-fires on resume.
                bars: dict = {}
                for d in portfolio_decision.decisions:
                    if d.action != "BUY":
                        continue
                    try:
                        bars[d.symbol] = self.market.get_ohlcv(
                            d.symbol, self.config.trading.lookback_days,
                        ) or []
                    except Exception as e:  # noqa: BLE001
                        logger.warning("resume: bar rehydrate failed for %s: %s",
                                       d.symbol, e)
                ctx.symbols_bars = bars
            else:
                # Phase 4 #1: research stage runs the parallel fan-out (macro /
                # news / tech / earnings). Populates ctx fields.
                self.morning_research_stage.run(ctx)
                analyses = ctx.analyses

                # Late-breach check: research can take 5-10 min on slow OpenAI
                # days. The pre-research circuit breaker (#45) caught open-gap
                # losses; this catches the case where the tape crosses the
                # daily-loss limit DURING research and the morning would
                # otherwise bail to no_data/no_trades, leaving the breach for
                # the next intra tick (30 min away). Mirror the pre-research
                # bypass: deterministic emergency liquidate, no LLM dependency.
                late_breach = self._check_late_breach_and_emergency_liquidate(
                    run_id, "post-research",
                )
                if late_breach is not None:
                    _dc.mark_consumed("morning")
                    _dc.write_status("morning", "emergency_sold")
                    return late_breach

                if not analyses:
                    logger.warning("No analyses produced, skipping trading")
                    # Legit PM-less completion — record it so the evening
                    # dead-man probe doesn't read "research rows, no PM row"
                    # as a killed morning.
                    _dc.write_status("morning", "no_data")
                    return {
                        "status": "no_data",
                        "orders": self._half_day_ex_dividends(run_id),
                        "run_id": run_id,
                    }

                # Phase 4 #1: decision stage — memory layers + PM + Constructor.
                self._decision_stage(ctx)
                portfolio_decision = ctx.portfolio_decision

                # Persist the plan the moment it exists — a kill anywhere
                # between here and execution leaves a resumable checkpoint
                # instead of a wasted research+PM spend.
                _dc.write(ctx)

                # Second late-breach check: PM is itself a multi-second LLM
                # call (memory layers + Constructor sizing). The post-research
                # check (#60) caught breaches during research but a parse-fail
                # or empty-plan exit at this point would still skip
                # deterministic liquidation until the next intra tick. Codex
                # r8 #1 caught this gap — same fix as #60, just one stage
                # later in the pipeline.
                late_breach = self._check_late_breach_and_emergency_liquidate(
                    run_id, "post-decision",
                )
                if late_breach is not None:
                    # The just-written checkpoint is superseded by the
                    # emergency liquidation — never resume it.
                    _dc.mark_consumed("morning")
                    _dc.write_status("morning", "emergency_sold")
                    return late_breach

            if not portfolio_decision:
                # audit round 2: "no_trades" here masqueraded a PARSE FAILURE
                # as a deliberate hold — main.py exited 0, the wrapper wrote
                # the last-run marker, and the trading day was silently
                # skipped. analysis_error is already in main.py's retryable
                # set: exit 1, no marker, the next 30-min tick retries (and
                # the decision checkpoint, if written, resumes at RiskStage).
                logger.error("Portfolio manager: parse failed, no decision object")
                return {
                    "status": "analysis_error", "orders": [], "run_id": run_id,
                    "error": "PM output unparseable — not a deliberate hold",
                    "data_status": dict(ctx.data_status),
                    "stop_coverage_gaps": coverage_gaps,
                }
            if not portfolio_decision.decisions:
                logger.info("Portfolio manager + Constructor: no trades suggested")
                return {
                    "status": "no_trades",
                    # A quiet PM still ends with the bookends (sleeve + park).
                    "orders": self._run_session_bookends(ctx, context="morning"),
                    "run_id": run_id,
                    "data_status": dict(ctx.data_status),
                    "stop_coverage_gaps": coverage_gaps,
                }

            # Phase 4 #1: risk stage — hard filter + earnings cap + RM review + mods.
            early_exit = self._risk_stage(ctx)
            # The plan has now been risk-reviewed — whatever the outcome, it
            # must never be re-offered by the resume lane (an RM-rejected
            # plan retried next tick would be a veto bypass), and marking
            # BEFORE execution makes the execution at-most-once (a kill
            # mid-execution is owned by the BUY write-ahead orphan sweep,
            # not by re-running the plan).
            _dc.mark_consumed("morning")
            if early_exit is not None:
                early_exit["run_id"] = run_id
                early_exit["data_status"] = dict(ctx.data_status)
                # A decision cycle that produced no orders (PM proposed
                # nothing / RM rejected) still ends with the bookends: the
                # core beta sleeve must not sit empty because the PM was
                # quiet — that was the whole point of it (review 2026-09-23).
                if early_exit.get("status") in (
                    "no_trades", "rejected", "hard_risk_block", "symbol_block",
                ):
                    bookend_orders = self._run_session_bookends(ctx, context="morning")
                    if bookend_orders:
                        early_exit["orders"] = list(early_exit.get("orders") or []) + bookend_orders
                return early_exit

            # Phase 4 #1: execution stage — HOLDs logged, SELLs then BUYs submitted.
            orders = self._execution_stage(ctx)

            # Bookends: core beta sleeve (fills whatever deployment gap the
            # single-name BUYs left, sized by the macro regime), THEN park
            # idle cash above the reserve into the sweep vehicle (after the
            # BUY phase so open BUY limits are subtracted from the excess).
            orders.extend(self._run_session_bookends(ctx, context="morning"))

            logger.info("=== Morning run complete: %d orders executed ===", len(orders))
            return {
                "status": "executed", "orders": orders, "run_id": run_id,
                "data_status": dict(ctx.data_status),
                "stop_coverage_gaps": coverage_gaps,
            }
        finally:
            # Phase 3: ask broker which of today's submitted orders actually filled.
            # Unfilled ones get flagged so PM memory / calibration skip them.
            self._reconcile_fills(ctx)

    def run_midday(self) -> dict:
        """13:00 ET — position reviewer, patient disposition."""
        return self.run_position_review(session_type="midday")

    def run_close(self) -> dict:
        """15:30 ET — position reviewer, act-on-trigger disposition.
        17.5 hours until next intraday control; genuine thesis triggers
        fire now rather than waiting for tomorrow morning."""
        return self.run_position_review(session_type="close")

    def _build_position_facts(self, positions, morning_trades, total_value, avg_hold_days):
        """Deterministic per-position metrics surfaced to the reviewer.

        Python does the math (progress %, pace, distance-to-stop/target,
        winner flags) so the LLM sees clean numbers and just interprets
        them. Prevents hallucination of percentages.
        """
        # Morning BUY lookup by symbol for stop/target/days_held.
        buy_rows: dict[str, dict] = {}
        for t in morning_trades or []:
            sym = t.get("symbol")
            if not sym or t.get("action") != "BUY":
                continue
            if sym not in buy_rows:
                buy_rows[sym] = t

        facts: dict[str, dict] = {}
        for p in positions:
            sym = p.symbol
            entry = p.avg_entry
            cur = p.current_price

            # Find the last executed BUY in the DB for this symbol to derive
            # target/stop/days_held. Falls back to the morning row if present.
            buy = buy_rows.get(sym)
            if not buy:
                try:
                    buy = self.db.get_symbol_last_buy(sym)
                except Exception:
                    buy = None

            stop_loss = float((buy or {}).get("stop_loss") or 0)
            take_profit = float((buy or {}).get("take_profit") or 0)

            # RC1: after any TRAIL_STOP the BUY row's stop is stale-WIDE —
            # the reviewer would see a fat distance_to_stop and keep
            # ratcheting. Prefer live broker truth; fall back to the BUY row.
            try:
                live_stop = self.broker.get_current_stop_price(sym)
            except Exception:  # noqa: BLE001
                live_stop = None
            if isinstance(live_stop, (int, float)) and live_stop > 0:
                stop_loss = float(live_stop)

            # days_held — from BUY timestamp; fall back to None.
            days_held = None
            entry_date = None
            buy_ts = (buy or {}).get("timestamp")
            if buy_ts:
                try:
                    from src.trading_calendar import to_et
                    from datetime import datetime as _dt
                    dt = _dt.fromisoformat(buy_ts.replace("Z", "+00:00")) if "T" in buy_ts \
                        else _dt.strptime(buy_ts, "%Y-%m-%d %H:%M:%S")
                    entry_date = to_et(dt).date().isoformat()
                    days_held = (et_today() - to_et(dt).date()).days
                    days_held = max(0, days_held)
                except Exception:
                    days_held = None

            # Progress: 0 at entry, 100 at target, >100 beyond target.
            progress_pct = None
            if take_profit and entry and take_profit != entry:
                progress_pct = (cur - entry) / (take_profit - entry) * 100

            # Pace = progress / (days_held / avg_hold_days_from_calibration)
            pace = None
            if (progress_pct is not None and days_held is not None
                    and avg_hold_days and avg_hold_days > 0 and days_held > 0):
                time_fraction = days_held / avg_hold_days
                if time_fraction > 0:
                    pace = progress_pct / (time_fraction * 100)  # normalize to 1× = on pace

            # Distance-to-stop / distance-to-target as % of current price.
            dist_stop_pct = None
            dist_target_pct = None
            if stop_loss and cur > 0:
                dist_stop_pct = (cur - stop_loss) / cur * 100
            if take_profit and cur > 0:
                dist_target_pct = (take_profit - cur) / cur * 100

            weight_pct = (p.market_value / total_value * 100) if total_value else 0

            # Winner flags.
            pnl_pct = (p.unrealized_pnl / (entry * p.qty) * 100) if (entry and p.qty) else 0
            parabolic_flag = (
                pnl_pct >= 15 and days_held is not None and days_held < 3
            )
            drift_flag = weight_pct > 12 and pnl_pct > 10
            target_breach_flag = progress_pct is not None and progress_pct > 150

            # Vol-unit context so the reviewer reasons about stop distance
            # in ATRs, not raw % (a 3% gap is roomy for KO, suicidal for
            # RKLB). None when bars are unavailable — the prompt treats
            # missing as "unknown", never as zero.
            atr = self._atr_for_symbol(sym)
            atr_pct = round(atr / cur * 100, 2) if (atr and cur > 0) else None
            stop_distance_atrs = None
            if atr and stop_loss and cur > stop_loss:
                stop_distance_atrs = round((cur - stop_loss) / atr, 2)

            facts[sym] = {
                "days_held": days_held,
                "thesis_progress_pct": progress_pct,
                "pace": pace,
                "distance_to_stop_pct": dist_stop_pct,
                "distance_to_target_pct": dist_target_pct,
                "weight_pct": weight_pct,
                "parabolic_flag": parabolic_flag,
                "drift_flag": drift_flag,
                "target_breach_flag": target_breach_flag,
                "atr_pct": atr_pct,
                "stop_distance_atrs": stop_distance_atrs,
                # Thesis text only, for holdings bought before today. The stop
                # above stays the live broker stop, never this row's.
                "entry_date": entry_date,
                "entry_reasoning": (buy or {}).get("reasoning"),
            }
        return facts

    def _build_own_recent_decisions(self, limit: int = 3) -> str:
        """Pull last N position_reviewer sessions from agent_logs.

        Anti-flip-flop memory: shows the reviewer its own previous 3 sessions'
        actions per symbol so it can't silently reverse itself within hours
        without a named trigger. Complement to PM's `_build_pm_recent_decisions`.
        """
        import json as _json
        try:
            # No before_date cutoff (audit round 2): the 15:30 close session
            # must see the 13:00 midday row — this anti-flip-flop memory says
            # "don't reverse yourself WITHIN HOURS", and the ET-midnight
            # cutoff excluded exactly those rows. The current session's own
            # row is inserted AFTER this builder runs, so no self-read.
            rows = self.db.get_recent_agent_outputs(
                agent_name="position_reviewer", limit=limit,
            )
        except Exception as e:
            logger.warning("own_recent_decisions: DB fetch failed: %s", e)
            return ""
        if not rows:
            return ""
        lines: list[str] = []
        for row in reversed(rows):  # oldest → newest
            ts = (row.get("timestamp") or "")[:16]
            try:
                data = load_logged_json(row.get("full_response"))
            except (_json.JSONDecodeError, TypeError):
                continue
            if not isinstance(data, dict):
                continue
            actions = data.get("actions") or []
            if not isinstance(actions, list):
                continue
            action_bits = []
            for a in actions:
                if not isinstance(a, dict):
                    continue
                sym = a.get("symbol", "?")
                act = a.get("action", "?")
                if act == "HOLD":
                    continue  # only surface actionable past decisions
                action_bits.append(f"{sym}:{act}")
            if action_bits:
                lines.append(f"- {ts}: {', '.join(action_bits[:8])}")
        return "\n".join(lines)

    def run_position_review(self, session_type: str = "midday") -> dict:
        """Unified entry for both midday (13:00 ET) and close (15:30 ET).

        Same memory layers, same schema, same agent. Session bias is injected
        via prompt language driven by `session_type`. Everything else — force
        de-lever / auto take-profit / ex-div / news / earnings / LLM review /
        emergency liquidate / execution / reconcile — is identical.
        """
        if session_type not in ("midday", "close"):
            raise ValueError(f"run_position_review: unknown session_type {session_type!r}")

        ctx = RunContext.start(session_type)
        run_id = ctx.run_id
        logger.info("=== %s check: %s ===", session_type.capitalize(), run_id)

        _td = self._is_trading_day()
        if _td is None:
            return self._calendar_unavailable_result(
                run_id, session_type.capitalize(), positions=0, orders=[],
            )
        if not _td:
            logger.info("%s run skipped: market closed for non-trading day", session_type)
            return {"status": "market_holiday", "positions": 0, "orders": [], "run_id": run_id}

        # Early-close check. On half-day sessions (day after Thanksgiving 13:00
        # close; July 3 half-day) the launchd-gated midday (13:00-14:30 ET) and
        # close (15:30-15:55 ET) windows fire against a market that's already
        # shut. Every submit would land as rejected; the LLM would still burn
        # tokens reviewing. Skip cleanly when today's session_close has already
        # passed. `isinstance(datetime)` instead of `is not None` because we
        # can only compare to a real datetime — a None or unexpected type
        # (misconfigured mock, broker returning a placeholder) defaults to
        # "proceed and let downstream checks handle it" rather than crashing.
        from datetime import datetime as _dt
        session_close = None
        if hasattr(self.broker, "get_session_close"):
            try:
                session_close = self.broker.get_session_close()
            except Exception as exc:
                logger.warning(
                    "early_close check: get_session_close failed (%s); "
                    "proceeding with %s run",
                    exc, session_type,
                )
                session_close = None
        if isinstance(session_close, _dt) and et_now() >= session_close:
            logger.info(
                "%s run skipped: regular session already closed today at %s ET "
                "(early-close day)",
                session_type, session_close.strftime("%H:%M"),
            )
            return {
                "status": "early_close",
                "positions": 0,
                "orders": [],
                "run_id": run_id,
                "session_close_et": session_close.isoformat(),
            }

        # Drain orphaned protection-restore intents from prior sessions.
        # If morning bailed on a finalize and the SELL has since become
        # terminal, recover stop coverage NOW rather than waiting for
        # next-morning's drain — codex r8 #2.
        self._drain_pending_protection_restores()
        self._reconcile_orphan_pending_submits()  # audit F4
        self._sync_broker_stop_exits()  # audit 2026-12 #13
        # Broker-truth coverage audit (independent of the WAL).
        coverage_gaps = self._reconcile_stop_coverage()

        # 1. Sync positions (snapshot into ctx)
        account = self.broker.get_account()
        positions = self.broker.get_positions()
        cash = account["cash"]
        total_value = account["portfolio_value"]
        last_equity = account.get("last_equity", total_value)
        ctx.account = account
        ctx.positions = positions
        ctx.cash = cash
        ctx.total_value = total_value
        ctx.last_equity = last_equity

        # Replace the positions snapshot (drops rows for symbols no longer held).
        self.db.sync_positions(positions)

        # 1a. Cash-only safety net — force-sell if the account drifted into
        # margin. Refreshes ctx fields on completion.
        forced_orders = self._force_delever(ctx)
        # 1b. Long-only invariant — buy-to-cover any qty<0 (always a bug).
        forced_orders = list(forced_orders) + self._cover_unintended_shorts(ctx)
        if forced_orders:
            # Reconcile immediately so the FORCE_DELEVER rows flip from
            # fill_status='submitted' to 'filled' before the reviewer's
            # morning_trades query (executed_only=True) is built. Otherwise
            # the reviewer can't see the same-session forced sells in
            # system_action_lines and would reason about a shrunken book
            # without the explanation.
            self._reconcile_fills(ctx)
        positions = ctx.positions
        cash = ctx.cash
        total_value = ctx.total_value
        last_equity = ctx.last_equity

        # Hard circuit breaker: if the session is already through the daily-loss
        # limit, bypass all LLM/news/earnings work and force-liquidate
        # immediately. This keeps the deterministic safety path alive even when
        # the reviewer model/provider is unavailable.
        daily_pnl = total_value - last_equity
        loss_violation = self.risk_engine.check_daily_loss(last_equity, daily_pnl)
        if loss_violation and positions:
            logger.warning(
                "%s risk alert before LLM review: %s — bypassing reviewer and force-closing all positions",
                session_type.capitalize(),
                loss_violation.message,
            )
            orders = self._midday_emergency_liquidate(positions, loss_violation, run_id)
            self._reconcile_fills()
            return {
                "status": "emergency_sold",
                "session": session_type,
                "positions": len(positions),
                "review": None,
                "orders": orders,
                "run_id": run_id,
            }

        # 1b. Auto take-profit (midday only — close is too near EOD to start
        # a partial-trim cycle that won't finish). At close, LLM handles trims
        # explicitly via the reasoning chain.
        auto_tp_orders: list[dict] = []
        blocked_position_symbols: set[str] = set()
        if session_type == "midday":
            auto_tp_orders = self._auto_take_profit(positions, run_id)
            if auto_tp_orders:
                blocked_position_symbols = self._wait_for_midday_auto_tp_orders(auto_tp_orders)
                # Refresh account + positions after auto-TP.
                account = self.broker.get_account()
                positions = self.broker.get_positions()
                cash = account["cash"]
                total_value = account["portfolio_value"]
                last_equity = account.get("last_equity", total_value)
                ctx.account = account
                ctx.positions = positions
                ctx.cash = cash
                ctx.total_value = total_value
                ctx.last_equity = last_equity
                self.db.sync_positions(positions)

        # 1c. Ex-dividend stop adjustment (both sessions — a dividend tomorrow
        # is still a dividend tomorrow no matter which session looks at it).
        exdiv_orders = self._handle_ex_dividends(positions, run_id)

        # 2. News + Earnings update — capture developments since morning.
        session_news = self._run_news_update(run_id, session=session_type)
        if session_news:
            logger.info("%s news: %s", session_type.capitalize(), session_news.pm_briefing[:200])
        try:
            _, session_earnings = self._load_earnings_analyses(
                run_id, session=session_type, ctx=ctx,
            )
        except Exception as e:  # noqa: BLE001 — reviewer proceeds without earnings
            logger.error("%s: earnings load failed (continuing without): %s",
                         session_type, e)
            session_earnings = []

        # 3. LLM position review — memory-heavy, 6-step CoT.
        macro_summary = self.macro.get_macro_summary(include_intraday=True)
        review = None
        # Pre-LLM orders (take-profit + ex-div) feed into the same bucket.
        orders = list(auto_tp_orders) + list(exdiv_orders)

        # LLM view: the cash-sweep vehicle is cash, not a position — the
        # reviewer must never see it, hold-grade it, or sell it. Raw
        # `positions` stays in scope for the paths that need broker truth
        # (emergency liquidate below sells EVERYTHING, parked cash included).
        review_positions = positions
        review_cash = cash
        core_beta_note = ""
        core = self._core_beta()
        if core is not None:
            review_positions, core_pos = core.split_positions(review_positions)
            if core_pos is not None:
                review_cash = review_cash + core.core_value([core_pos])
            core_beta_note = core.note(
                self._net_out_todays_buys(positions), total_value,
            )
        sweeper = self._sweeper()
        if sweeper is not None:
            review_positions, parked = sweeper.split_positions(review_positions)
            # ...and the cash side of that same contract: stripping the
            # vehicle from the position list while showing RAW cash told the
            # reviewer the book was ~all-in with a few hundred dollars spare,
            # when most of the equity was parked and instantly available. Its
            # de-lever mandate and weight reasoning both key off this number
            # (2026-07-16 audit; DecisionStage already credits it for the PM).
            if parked is not None:
                mv = parked.market_value
                if isinstance(mv, (int, float)) and math.isfinite(mv) and mv > 0:
                    review_cash = review_cash + mv

        if review_positions:
            # Sweep any straggler fills before building the reviewer prompt.
            # run_morning's final reconcile is run_id-scoped, so a BUY whose
            # fill landed AFTER morning's wait window stays at fill_status=
            # 'submitted' in DB even though broker shows the position. The
            # reviewer's executed_only=True query would skip it, losing
            # entry/stop/thesis context for that holding. An unscoped
            # reconcile here is cheap (1 broker call per pending row) and
            # closes that gap. Codex r11 P2.
            self._reconcile_fills()
            morning_trades = self.db.get_trades(
                limit=50, today_only=True, executed_only=True,
            )

            # Reuse morning's macro_analysis from macro_store so the
            # reviewer sees the same regime the PM committed to today.
            macro_analysis_dict = None
            try:
                macro_analysis_dict = self.macro_store.load_last_state()
            except Exception as e:
                logger.warning("%s: macro_store load failed: %s", session_type, e)

            # Pre-compute deterministic per-position metrics.
            calib = {}
            try:
                raw_calib = self.db.compute_trade_calibration(lookback_days=45)
                calib = raw_calib if isinstance(raw_calib, dict) else {}
            except Exception as e:
                logger.warning("%s: calibration query failed: %s", session_type, e)
            raw_avg = calib.get("avg_hold_days")
            avg_hold_days = raw_avg if isinstance(raw_avg, (int, float)) else None
            position_facts = self._build_position_facts(
                review_positions, morning_trades, total_value, avg_hold_days,
            )

            # Memory layers — share the same helpers PM uses.
            weekly_narrative = self._build_weekly_narrative()
            macro_trajectory = self._build_macro_trajectory()
            active_state_changes = self._build_active_state_changes()
            calibration_note = self._build_calibration_note()
            own_recent_decisions = self._build_own_recent_decisions()
            # v2: evening's per-trade grades feed back into position_reviewer.
            # 14-day rolling counts of correct/premature/wrong SELLs (and BUYs)
            # let the reviewer lean patient when past SELLs trended premature.
            trade_grade_summary = self._build_trade_grade_summary(lookback_days=14)
            # Same-day trim discipline — feeds the prompt + the executor.
            # See _symbols_already_trimmed_today for the AMZN-2026-05-04 origin.
            already_trimmed_today = self._symbols_already_trimmed_today()

            yesterday_insights = self.db.get_latest_insights(before_date=session_date_key())
            recent_performance = self._compute_recent_performance(last_equity)

            review, md_result = self.position_reviewer.review(
                positions=review_positions,
                macro_summary=macro_summary,
                cash_balance=review_cash,
                total_value=total_value,
                session_type=session_type,
                core_beta_note=core_beta_note,
                position_facts=position_facts,
                morning_trades=morning_trades,
                news_intel=session_news,
                earnings_analyses=session_earnings,
                macro_analysis=macro_analysis_dict,
                weekly_narrative=weekly_narrative,
                macro_trajectory=macro_trajectory,
                active_state_changes=active_state_changes,
                calibration_note=calibration_note,
                own_recent_decisions=own_recent_decisions,
                trade_grade_summary=trade_grade_summary,
                yesterday_insights=yesterday_insights,
                recent_performance=recent_performance,
                already_trimmed_today=already_trimmed_today,
                allow_margin=bool(getattr(self.config.risk, "allow_margin", False)),
            )
            self.db.insert_agent_log(
                agent_name="position_reviewer", run_id=run_id,
                input_summary=(
                    f"{session_type} | {len(review_positions)} positions, ${total_value:.0f} total"
                ),
                input_message=md_result.user_message,
                output_summary=review.overall_assessment if review else "parse_error",
                full_response=md_result.raw_text,
                model=md_result.model,
                tokens_used=md_result.tokens_used,
                input_tokens=md_result.input_tokens,
                output_tokens=md_result.output_tokens,
                cost_usd=md_result.cost_usd,
                cache_write_tokens=getattr(md_result, "cache_write_tokens", None),
                cache_read_tokens=getattr(md_result, "cache_read_tokens", None),
            )

            # Risk check: if daily loss limit breached, force-sell all. Else:
            # dispatch the LLM's per-position action list.
            daily_pnl = total_value - last_equity
            loss_violation = self.risk_engine.check_daily_loss(last_equity, daily_pnl)
            if loss_violation:
                # Review fix: this branch previously FELL THROUGH to the park
                # bookend — the system would buy SGOV with ~all equity minutes
                # after force-selling everything, and the next intra tick
                # would emergency-sell the fresh SGOV lot (spurious 🚨 alert +
                # a full round-trip on the worst possible day). Mirror the
                # pre-review breaker: reconcile and return, never park.
                #
                # audit round 2: refresh positions first — the locals here
                # date from BEFORE the LLM review (minutes of crash tape ago);
                # emergency limits priced off stale current_price can be
                # unfillable on the very day fills matter most.
                try:
                    fresh_positions = self.broker.get_positions()
                    if fresh_positions:
                        positions = fresh_positions
                except Exception as e:  # noqa: BLE001
                    logger.warning("post-review breach: position refresh failed "
                                   "(using pre-review snapshot): %s", e)
                orders.extend(self._midday_emergency_liquidate(
                    positions, loss_violation, run_id,
                ))
                self._reconcile_fills()
                return {
                    "status": "emergency_sold",
                    "session": session_type,
                    "positions": len(positions),
                    "review": review.model_dump() if review else None,
                    "orders": orders,
                    "run_id": run_id,
                    "stop_coverage_gaps": coverage_gaps,
                }
            else:
                orders.extend(self._midday_execute_llm_actions(
                    review_positions, review, run_id,
                    blocked_symbols=blocked_position_symbols,
                    already_trimmed_today=already_trimmed_today,
                ))

        logger.info("%s: %d positions, risk=%s, %d orders",
                     session_type.capitalize(), len(positions),
                     review.risk_level if review else "no_positions",
                     len(orders))
        # Reconcile everything still marked submitted (today's new orders +
        # any lingering from morning that didn't reach terminal in time).
        self._reconcile_fills()

        # Bookend: park cash freed by this session's sells (and any still-idle
        # excess) — without this, midday/close SELL proceeds sit unswept until
        # tomorrow's morning bookend. park_excess refreshes account state and
        # subtracts open-BUY holds itself; emergency paths returned earlier and
        # deliberately skip parking.
        orders.extend(self._run_session_bookends(ctx, context=session_type))

        return {
            "status": "reviewed",
            "session": session_type,
            "positions": len(positions),
            "review": review.model_dump() if review else None,
            "orders": orders,
            "run_id": run_id,
            "stop_coverage_gaps": coverage_gaps,
        }

    def _prioritize_earnings_reports(self, reports: list) -> list:
        """Order new filings so a budget-limited run analyses what can move
        today's decisions first: held positions > symbols in the PM's last
        two target lists > symbols with an actionable tech rating > the
        rest; newest filing first within a tier. Every lookup is best-effort
        — a failure just degrades to the original order."""
        if len(reports) <= 1:
            return list(reports)
        held: set[str] = set()
        watch: set[str] = set()
        actionable: set[str] = set()
        try:
            held = {p.symbol.upper() for p in self.broker.get_positions() if p.qty > 0}
        except Exception as e:  # noqa: BLE001
            logger.warning("earnings priority: positions unavailable: %s", e)
        try:
            import json as _json
            rows = self.db.get_recent_agent_outputs(agent_name="portfolio_manager", limit=2)
        except Exception as e:  # noqa: BLE001
            logger.warning("earnings priority: PM targets unavailable: %s", e)
            rows = []
        for row in rows or []:
            try:
                data = load_logged_json(row.get("full_response"))
                for tgt in (data.get("targets") or []):
                    if isinstance(tgt, dict) and tgt.get("symbol"):
                        watch.add(str(tgt["symbol"]).upper())
            except Exception:  # noqa: BLE001 — one bad row loses only its own targets
                continue
        try:
            for sym, meta in (self.tech_store.load() or {}).items():
                if (meta or {}).get("rating") in ("strong_buy", "buy", "sell", "strong_sell"):
                    actionable.add(str(sym).upper())
        except Exception as e:  # noqa: BLE001
            logger.warning("earnings priority: tech ratings unavailable: %s", e)

        def _tier(r) -> int:
            s = (getattr(r, "symbol", "") or "").upper()
            if s in held:
                return 0
            if s in watch:
                return 1
            if s in actionable:
                return 2
            return 3

        newest_first = sorted(reports, key=lambda r: getattr(r, "filing_date", "") or "", reverse=True)
        ordered = sorted(newest_first, key=_tier)   # stable: keeps newest-first within a tier
        if ordered and ordered != list(reports):
            logger.info(
                "earnings priority: %s",
                ", ".join(f"{r.symbol}(t{_tier(r)})" for r in ordered[:12])
                + (" …" if len(ordered) > 12 else ""),
            )
        return ordered

    def run_earnings_preprocess(self) -> dict:
        """Pre-market earnings analysis — the ONLY place that calls the LLM
        for 10-Q/10-K filings.

        Scheduled at 08:00-09:15 ET via launchd. Synchronously fetches any
        new filings, runs the earnings analyst on each, saves the analysis,
        and confirms the filing so later sessions see it as cached.

        Hot sessions (morning/midday/evening) use `_load_earnings_analyses`
        which is read-only. That separation guarantees no session burns
        tokens on fresh LLM work — a filing that drops after preprocess
        surfaces as a `queued=True` placeholder and PM sizes down.
        """
        ctx = RunContext.start("earnings_preprocess")
        run_id = ctx.run_id
        t_start = time.monotonic()
        logger.info("=== Earnings preprocessing: %s ===", run_id)

        _td = self._is_trading_day()
        if _td is None:
            return self._calendar_unavailable_result(run_id, "Earnings preprocess")
        if not _td:
            logger.info("Earnings preprocess skipped: market closed for non-trading day")
            return {"status": "market_holiday", "run_id": run_id}

        # Drain orphaned protection-restore intents from any prior session
        # that died mid-finalize. earnings_preprocess (08:00-09:15 ET) is the
        # first session of the trading day, so if an overnight evening run
        # left state in `pending_protection_restores`, this is the earliest
        # opportunity to recover before the 09:30 ET open. Without this call
        # an unprotected position would ride the open-gap with no stop —
        # matches the drain pattern used in run_morning / run_position_review
        # / run_intra_check / run_evening.
        self._drain_pending_protection_restores()
        self._reconcile_orphan_pending_submits()  # audit F4

        try:
            reports = self.earnings_provider.check_and_fetch(
                self.config.trading.universe,
            )
        except Exception as e:
            logger.error("Earnings preprocess: fetch failed: %s", e)
            return {"status": "fetch_error", "run_id": run_id, "error": str(e)}

        new_reports = [r for r in reports if r.is_new]
        if not new_reports:
            logger.info("Earnings preprocess: no new filings, nothing to analyze.")
            return {"status": "nothing_new", "run_id": run_id, "count": 0}

        # 2026-09-24 throughput redesign. With 156 symbols a filing-season
        # day brings 15-18 new 10-Qs; at ~55s each the old sequential loop
        # committed NOTHING until every analysis had finished, so the
        # wrapper's 20-min kill threw away all of it and the 3-strike counter
        # (explicit failures only) never advanced — the same day repeated
        # three ticks in a row with zero analyses banked. Now: priority
        # order (held > PM targets > actionable tech > rest), a wall-clock
        # budget after which no NEW analysis starts, N concurrent workers,
        # and a per-filing commit hook. Anything not started is returned as
        # `partial` (retryable → the next tick continues where we left off).
        new_reports = self._prioritize_earnings_reports(new_reports)
        budget_s = _earnings_budget_s()
        workers = _earnings_workers()
        deadline = t_start + budget_s
        logger.info(
            "Earnings preprocess: analyzing %d new filings (budget %.0fs, %d workers): %s",
            len(new_reports), budget_s, workers,
            ", ".join(r.symbol for r in new_reports),
        )

        def _filing_key(symbol: str, form_type: str | None, filing_date: str | None):
            return (symbol, form_type, filing_date)

        committed: set[tuple] = set()
        counters = {"analyzed": 0, "confirmed": 0}

        def _log_result(res: dict) -> None:
            agent_result = res.get("agent_result")
            if agent_result is None:
                return
            sym = res.get("symbol", "?")
            analysis = res.get("analysis") or {}
            sentiment = (analysis.get("investment_implications") or {}).get("sentiment", "?")
            try:
                self.db.insert_agent_log(
                    agent_name="earnings_analyst_preprocess",
                    run_id=run_id,
                    input_summary=f"{sym} {res.get('form_type','?')} filed {res.get('filing_date','?')}",
                    input_message=agent_result.user_message,
                    output_summary=(
                        f"sentiment={sentiment}" if res.get("analysis") else "parse_error"
                    ),
                    full_response=agent_result.raw_text,
                    model=getattr(agent_result, "model", None)
                    or self.config.llm.earnings_analyst_model,
                    tokens_used=agent_result.tokens_used,
                    input_tokens=agent_result.input_tokens,
                    output_tokens=agent_result.output_tokens,
                    cost_usd=agent_result.cost_usd,
                    cache_write_tokens=getattr(agent_result, "cache_write_tokens", None),
                    cache_read_tokens=getattr(agent_result, "cache_read_tokens", None),
                )
            except Exception as e:
                logger.error("Earnings preprocess: log insert failed for %s: %s", sym, e)
            counters["analyzed"] += 1

        def _commit(res: dict, report) -> None:
            """Per-filing commit: log, then confirm — so a kill between the
            two leaves the filing still `new` for the next run."""
            key = _filing_key(res["symbol"], res.get("form_type"), res.get("filing_date"))
            if key in committed:
                return
            _log_result(res)
            try:
                self.earnings_provider.confirm_filing(report)
                counters["confirmed"] += 1
            except Exception as e:
                logger.warning("confirm_filing failed for %s: %s", report.symbol, e)
            committed.add(key)

        ticked: set[tuple] = set()

        def _tick_failure(report) -> None:
            """3-strike tick, at most once per filing per run, on the caller
            thread as the failure arrives (a kill later in the run must not
            lose the strike the way the old post-loop tick did)."""
            key = _filing_key(report.symbol, report.form_type, report.filing_date)
            if key in ticked or key in committed:
                return
            ticked.add(key)
            try:
                self.earnings_provider.record_failure(report)
            except Exception as rf_exc:  # noqa: BLE001
                logger.error("record_failure failed for %s: %s", report.symbol, rf_exc)

        outcome: dict = {}
        try:
            results = self.earnings_analyst.analyze_reports(
                new_reports, on_result=_commit, on_failure=_tick_failure,
                deadline=deadline, max_workers=workers, outcome=outcome,
            )
        except Exception as e:
            logger.error("Earnings preprocess: LLM analysis failed: %s", e, exc_info=True)
            # Tick every filing that was neither committed nor already ticked
            # so the retry bounds still apply; filings the per-filing hook
            # already confirmed stay confirmed.
            for r in new_reports:
                _tick_failure(r)
            if committed:
                return {
                    "status": "partial", "run_id": run_id, "error": str(e),
                    "analyzed": counters["analyzed"], "confirmed": counters["confirmed"],
                    "failed": len(ticked), "skipped": 0, "skipped_symbols": [],
                    "budget_s": budget_s, "workers": workers,
                }
            return {"status": "analysis_error", "run_id": run_id, "error": str(e)}

        # Match results to reports by (symbol, form_type, filing_date), not
        # just symbol. Same-symbol multiple-form-day is rare but real
        # (10-Q + 10-K can land the same fiscal-year-end day).
        results = list(results or [])
        skipped = [r for r in (outcome.get("skipped") or []) if r is not None]
        skipped_keys = {_filing_key(r.symbol, r.form_type, r.filing_date) for r in skipped}
        successful_keys = {
            _filing_key(res["symbol"], res.get("form_type"), res.get("filing_date"))
            for res in results
            if res.get("is_new")
        }
        # Skipped-by-budget filings are neither successes nor failures: they
        # stay `new` (no record_failure) and the next tick starts with them.
        failed_reports = [
            r for r in new_reports
            if _filing_key(r.symbol, r.form_type, r.filing_date) not in successful_keys
            and _filing_key(r.symbol, r.form_type, r.filing_date) not in skipped_keys
        ]
        for report in failed_reports:
            _tick_failure(report)   # no-op for keys the on_failure hook already ticked

        # Anything the per-filing hook did not commit (a mocked analyst that
        # never calls on_result, or a hook failure) is committed here — log
        # first, confirm after, same ordering rationale as the hook.
        for res in results:
            key = _filing_key(res["symbol"], res.get("form_type"), res.get("filing_date"))
            if key in committed or not res.get("is_new"):
                continue
            _log_result(res)
            report = next(
                (r for r in new_reports
                 if _filing_key(r.symbol, r.form_type, r.filing_date) == key), None,
            )
            if report is not None:
                try:
                    self.earnings_provider.confirm_filing(report)
                    counters["confirmed"] += 1
                except Exception as e:
                    logger.warning("confirm_filing failed for %s: %s", report.symbol, e)
            committed.add(key)

        status = "partial" if skipped else "preprocessed"
        logger.info(
            "Earnings preprocess complete (%s): %d analyzed, %d confirmed, %d failed, "
            "%d skipped for budget (%.0fs elapsed of %.0fs)",
            status, counters["analyzed"], counters["confirmed"], len(failed_reports),
            len(skipped), time.monotonic() - t_start, budget_s,
        )
        return {
            "status": status,
            "run_id": run_id,
            "analyzed": counters["analyzed"],
            "confirmed": counters["confirmed"],
            "failed": len(failed_reports),
            "skipped": len(skipped),
            "skipped_symbols": [r.symbol for r in skipped],
            "budget_s": budget_s,
            "workers": workers,
        }

    def run_intra_check(self) -> dict:
        """Lightweight intra-session circuit-breaker check (no LLM calls).

        Scheduled between morning and midday (typically 12:00 ET) to catch a
        flash crash that would otherwise accumulate unchecked through the
        busiest trading hour. Only one rule: daily P&L vs loss limit. If
        breached, emergency-sell every position. Runs in ~5 seconds; OK for
        a 30-minute cadence if the user wants even tighter coverage.
        """
        ctx = RunContext.start("intra_check")
        run_id = ctx.run_id
        logger.info("=== Intra-session risk check: %s ===", run_id)

        _td = self._is_trading_day()
        if _td is None:
            return self._calendar_unavailable_result(run_id, "Intra check")
        if not _td:
            logger.info("Intra check skipped: market closed for non-trading day")
            return {"status": "market_holiday", "run_id": run_id}

        # Drain orphaned protection-restore intents — intra runs every
        # 30 min so this is the most frequent recovery opportunity for
        # bails that landed during morning. Codex r8 #2.
        self._drain_pending_protection_restores()
        # Broker-truth coverage audit + auto-repair every tick (audit round
        # 2): an entry that fills after place_entry_protection's wait, or a
        # repair that failed once, otherwise stayed naked until the NEXT
        # session — hours. On the intra cadence the naked window is ≤30 min.
        # Read-only when coverage is fine; ~1 broker call per held long.
        try:
            self._reconcile_stop_coverage()
        except Exception as exc:  # noqa: BLE001
            logger.warning("intra coverage reconcile failed (non-fatal): %s", exc)
        self._reconcile_orphan_pending_submits()  # audit F4

        # Early-close days (12-24 shuts at 13:00): the ticks to 16:00 would
        # judge after-hours marks and could only cancel stops and submit sells
        # that cannot fill. Protection upkeep above still runs. An unknown
        # close (None) must never disarm the breaker.
        session_close = self._session_close_or_none()
        if session_close is not None and et_now() >= session_close:
            logger.info("Intra check: session already closed at %s ET — breaker "
                        "stands down", session_close.strftime("%H:%M"))
            return {"status": "early_close", "run_id": run_id,
                    "session_close_et": session_close.isoformat()}

        try:
            account = self.broker.get_account()
            positions = self.broker.get_positions()
        except Exception as e:
            logger.error("Intra check: broker query failed: %s", e)
            return {"status": "broker_error", "run_id": run_id, "error": str(e)}

        total_value = account["portfolio_value"]
        last_equity = account.get("last_equity", total_value)
        daily_pnl = total_value - last_equity
        ctx.account = account
        ctx.positions = positions
        ctx.total_value = total_value
        ctx.last_equity = last_equity
        ctx.daily_pnl = daily_pnl
        daily_return_pct = (daily_pnl / last_equity * 100) if last_equity > 0 else 0
        logger.info(
            "Intra snapshot: equity=$%.2f, last_close=$%.2f, pnl=$%.2f (%.2f%%), positions=%d",
            total_value, last_equity, daily_pnl, daily_return_pct, len(positions),
        )

        loss_violation = self.risk_engine.check_daily_loss(last_equity, daily_pnl)
        if not loss_violation or not positions:
            return {
                "status": "ok",
                "daily_pnl": daily_pnl,
                "daily_return_pct": daily_return_pct,
                "positions": len(positions),
                "run_id": run_id,
            }

        logger.warning(
            "INTRA RISK ALERT: %s — force-closing all %d positions",
            loss_violation.message, len(positions),
        )
        # Reconcile before per-symbol dedupe — see _midday_emergency_liquidate
        # for full rationale. Critical for intra specifically because intra
        # ticks every 30 min: a stale 'submitted' row from an earlier tick
        # whose limit got cancelled at the broker would otherwise lock out
        # every subsequent tick until end-of-day, silently disabling the
        # circuit breaker for the rest of the session.
        self._reconcile_fills()
        # Cancel the day's resting entry BUY limits BEFORE selling (audit
        # round 2): a DAY entry order left working would re-buy into the very
        # crash the breaker is liquidating — "force-close everything" must
        # mean pending intentions too. Best-effort; preserves protective legs.
        try:
            self.broker.cancel_open_entry_orders()
        except Exception as exc:  # noqa: BLE001
            logger.warning("emergency liquidate: entry-order cancel failed: %s", exc)
        orders: list[dict] = []
        pending_protections: list[dict] = []
        for p in positions:
            try:
                qty = self._full_sell_qty(p.qty)
                if qty is None:
                    continue
                if self.db.has_pending_action_for_symbol(p.symbol, "EMERGENCY_SELL"):
                    logger.info(
                        "Intra emergency sell: skipping %s — prior "
                        "EMERGENCY_SELL submission still pending at broker",
                        p.symbol,
                    )
                    continue
                emergency_limit = round(p.current_price * 0.99, 2)
                # audit F1 review #1: snapshot -> persist WAL -> cancel.
                sale = self._submit_protected_sell(
                    symbol=p.symbol, qty=qty, limit_price=emergency_limit,
                    reference_price=p.current_price, position_qty_before_sell=p.qty,
                    label="EMERGENCY_SELL",
                )
                if sale is None:
                    continue
                order, prot = sale
                pending_protections.append(prot)
                orders.append(order)
                self.db.insert_trade(
                    symbol=p.symbol, action="EMERGENCY_SELL", qty=qty,
                    price=emergency_limit,
                    reasoning=(
                        f"Intra-session daily-loss breach: {loss_violation.message}"
                    ),
                    run_id=run_id,
                    broker_order_id=order.get("id"),
                    fill_status="submitted",
                )
                logger.info(
                    "Intra emergency sell: %s %s @ limit $%.2f",
                    self._format_qty(qty), p.symbol, emergency_limit,
                )
            except Exception as e:
                logger.error("Intra emergency sell failed for %s: %s", p.symbol, e)

        # Wait + finalize: restore originals on any no-fill terminal.
        self._finalize_pending_protections(
            pending_protections, context="Intra emergency",
        )

        return {
            "status": "emergency_sold",
            "daily_pnl": daily_pnl,
            "daily_return_pct": daily_return_pct,
            "orders": orders,
            "run_id": run_id,
        }

    def _session_close_equity_today(self) -> float | None:
        """Equity at today's regular-session close (15Min history), or None."""
        try:
            value = self.broker.get_session_close_equity(self.broker.get_session_close())
        except Exception as e:  # noqa: BLE001 — must not cost the close backfill
            logger.warning("session-close equity lookup failed: %s", e)
            return None
        return value if isinstance(value, float) else None

    def _no_session_between(self, prev_date: str, today_str: str) -> bool:
        """True when no trading day lies strictly between the two dates, so
        their closes are consecutive. Unknown calendar → False."""
        from datetime import timedelta as _td
        day, end = date.fromisoformat(prev_date), date.fromisoformat(today_str)
        if not 0 < (end - day).days <= 7:
            return False
        while (day := day + _td(days=1)) < end:
            if day.weekday() < 5 and self.broker.is_trading_day(on_date=day) is not False:
                return False
        return True

    def run_evening(self) -> dict:
        ctx = RunContext.start("evening")
        run_id = ctx.run_id
        logger.info("=== Evening report: %s ===", run_id)

        _td = self._is_trading_day()
        if _td is None:
            return self._calendar_unavailable_result(run_id, "Evening", analysis=None)
        if not _td:
            logger.info("Evening run skipped: market closed for non-trading day")
            return {"status": "market_holiday", "analysis": None, "run_id": run_id}

        # Drain orphaned protection-restore intents — last chance before
        # the trading day ends. If close-session bailed and the SELL has
        # since gone terminal, recover coverage now rather than carrying
        # a naked position overnight. Codex r8 #2.
        self._drain_pending_protection_restores()
        self._reconcile_orphan_pending_submits()  # audit F4
        # Broker-truth coverage audit — last check before carrying positions
        # overnight (independent of the WAL).
        coverage_gaps = self._reconcile_stop_coverage()

        # 1. Record daily PnL — use Alpaca's last_equity (previous trading-day close)
        # as the baseline. This correctly handles weekends/holidays (Alpaca updates
        # last_equity only on trading days) and doesn't depend on whether yesterday's
        # evening run actually persisted a snapshot to our own DB.
        account = self.broker.get_account()
        positions = self.broker.get_positions()
        total_value = account["portfolio_value"]
        last_equity = account.get("last_equity", total_value)
        today_str = session_date_key()  # ET trading-day key — stable across host TZ

        if last_equity > 0:
            daily_pnl = total_value - last_equity
            daily_return_pct = daily_pnl / last_equity * 100
        else:
            daily_pnl = 0.0
            daily_return_pct = 0.0
        ctx.account = account
        ctx.positions = positions
        ctx.total_value = total_value
        ctx.last_equity = last_equity
        ctx.daily_pnl = daily_pnl

        # Sweep submitted orders before building the evening prompt so
        # canceled/expired orders do not get narrated as real trades, and
        # partial terminal fills are reflected in the trade list — and so the
        # rule-managed notes below see today's sleeve fills.
        self._reconcile_fills()
        self._sync_broker_stop_exits()  # audit 2026-12 #13

        # Today's P&L per position from the fill price for shares bought today.
        positions = self._net_out_todays_buys(positions)

        # LLM view: hide the cash-sweep vehicle from evening's position
        # narratives (facts / thesis-health / missed-ops held-set) — parked
        # T-bills have no thesis to review. ctx keeps broker truth.
        sweeper = self._sweeper()
        sweep_note = ""
        if sweeper is not None:
            try:
                sweep_note = sweeper.note(positions)
                sweep_note += self._rule_managed_fills_line(sweeper.symbol)
            except Exception as e:  # noqa: BLE001 — a note never fails evening
                logger.warning("evening: sweep note failed: %s", e)
            positions, _parked = sweeper.split_positions(positions)
        core_beta_note = ""
        core = self._core_beta()
        if core is not None:
            core_beta_note = core.note(positions, total_value)
            core_beta_note += self._rule_managed_fills_line(core.symbol)
            positions, _core_pos = core.split_positions(positions)

        # True close-to-close ("4pm-to-4pm") P&L. account.last_equity is the
        # PRIOR day's close (stale at the 20:00 ET evening run), and
        # total_value here is the 8pm after-hours value — neither gives today's
        # official 4pm close. Alpaca portfolio_history (extended_hours=False)
        # does, except that today's 1D point is stamped 20:00 ET and is never
        # there yet at ~20:07 — then the 15Min series supplies today's close.
        # We report the clean close-to-close P&L when available; on any gap
        # we fall back to the real-time diff. Runs before the LLM inputs are
        # built so tonight's history readers see the backfilled closes.
        #
        # official_close (1D value only) is what gets STORED. The 15Min value
        # differs by a few dollars and backfill only fills NULLs, so storing
        # it would lock the unofficial figure in.
        equity_close = None
        official_close = None
        pnl_4pm = None
        pnl_4pm_pct = None
        try:
            closes = self.broker.get_recent_daily_closes(lookback_days=10)
            if closes and closes[-1][0] == today_str:
                equity_close = official_close = closes[-1][1]
                prev_close = closes[-2][1] if len(closes) >= 2 else None
                # Guard > 0: a negative prior close (corrupted data / underwater
                # account) would flip the sign of the return %; leave pnl_4pm
                # None so the headline falls back to the real-time path.
                if prev_close and prev_close > 0:
                    pnl_4pm = equity_close - prev_close
                    pnl_4pm_pct = pnl_4pm / prev_close * 100
            elif closes:
                prev_date, prev_close = closes[-1]
                close_now = self._session_close_equity_today()
                if (
                    close_now is not None and prev_close > 0
                    and self._no_session_between(prev_date, today_str)
                ):
                    equity_close = close_now
                    pnl_4pm = equity_close - prev_close
                    pnl_4pm_pct = pnl_4pm / prev_close * 100
                else:
                    logger.info(
                        "4pm snapshot: portfolio_history latest date %s != today %s "
                        "(API lag?) — evening uses the real-time P&L fallback",
                        prev_date, today_str,
                    )
            # Self-heal: when portfolio_history is a day behind at the
            # 20:00 ET evening run (the "API lag?" branch above), that
            # evening's equity_close landed NULL — but by a LATER evening
            # the API has caught up on those dates, which are still inside
            # this lookback window. Backfill any still-NULL rows now.
            # today_str is excluded because today's row is owned by the
            # branches above + save_evening_snapshot below: when today's
            # bar is present the first branch already uses it as the
            # official close, and when it's absent there is nothing to
            # backfill yet.
            prev_point: tuple[str, float] | None = None
            for d, close_val in closes:
                prior, prev_point = prev_point, (d, close_val)
                if d >= today_str:
                    continue
                # Mirror the `prev_close > 0` guard above: Alpaca
                # portfolio_history can emit 0.0 (pre-funding / account
                # reset) or non-finite points, and a backfilled value is
                # permanent (the fill targets NULL-only rows, so a bad
                # write can never be corrected by a later run) — never
                # freeze a corrupt equity in. NaN must be caught here
                # anyway: sqlite binds it as NULL, which would make
                # backfill report success while storing nothing.
                if not (math.isfinite(close_val) and close_val > 0):
                    logger.warning(
                        "equity_close backfill skipped for %s: suspect "
                        "equity value %r", d, close_val,
                    )
                    continue
                try:
                    if self.db.backfill_equity_close(d, close_val):
                        logger.info(
                            "equity_close backfilled for %s = %.2f (API lag self-heal)",
                            d, close_val,
                        )
                except Exception as exc:
                    logger.warning("equity_close backfill failed for %s: %s", d, exc)
                # Missing-row self-heal (2026-12-13 audit #37): a trading day
                # whose evening crashed before its write (06-08..06-10) left
                # no daily_pnl row at all, and nothing ever filled it —
                # _compute_recent_performance's rows[5]/rows[20] windows
                # silently stretch by a day per gap. portfolio_history only
                # has points for trading days; daily_pnl is computed from
                # the consecutive closes (both validated like above).
                # INSERT OR IGNORE never touches an existing row.
                if prior is None:
                    continue
                prev_d, prev_val = prior
                if not (math.isfinite(prev_val) and prev_val > 0):
                    continue
                try:
                    if date.fromisoformat(d).weekday() >= 5:
                        continue
                    day_pnl = close_val - prev_val
                    if self.db.insert_missing_daily_pnl(
                        date=d,
                        total_value=close_val,
                        daily_pnl=day_pnl,
                        daily_return_pct=day_pnl / prev_val * 100,
                        equity_close=close_val,
                    ):
                        logger.warning(
                            "daily_pnl row was MISSING for %s — backfilled from "
                            "portfolio_history (close %.2f, prev %s %.2f)",
                            d, close_val, prev_d, prev_val,
                        )
                except Exception as exc:
                    logger.warning("daily_pnl gap backfill failed for %s: %s", d, exc)
        except Exception as e:
            logger.warning("4pm snapshot fetch failed: %s — using real-time P&L", e)

        # Phase 4 #5: daily_pnl write is deferred to the atomic
        # save_evening_snapshot() below, along with insights. Doing both in
        # one transaction means a crash between them doesn't leave next
        # morning reading a P&L number with no insights narrative attached.
        # Fallback: if the evening LLM fails (analysis is None), we still
        # save the daily_pnl alone below to preserve the P&L audit trail.

        # 2. News + Earnings update — capture end-of-day developments
        evening_news = self._run_news_update(run_id, session="evening")
        if evening_news:
            logger.info("Evening news: %s", evening_news.pm_briefing[:200])
        try:
            _, evening_earnings = self._load_earnings_analyses(run_id, session="evening", ctx=ctx)
        except Exception as e:  # noqa: BLE001 — evening proceeds without earnings
            logger.error("evening: earnings load failed (continuing without): %s", e)
            evening_earnings = []

        # 3. LLM evening analysis — daily review and tomorrow outlook
        macro_summary = self.macro.get_macro_summary(include_intraday=True)
        # Sweep churn (SWEEP_BUY/SWEEP_SELL) is cash parking, not a trading
        # decision — narrating it to the evening analyst would feed the
        # learning loops noise (review finding). Fetch extra rows so the
        # filter doesn't shrink the real-trade view.
        _core_sym = core.symbol if core is not None else None
        _sweep_sym = sweeper.symbol if sweeper is not None else None
        today_trades = [
            self._actualize_trade_row(t)
            # by_fill_time: a GTC stop placed days ago that the broker filled
            # TODAY is one of today's exits (audit 2026-12 #14 — XLP's 12-04
            # TRAIL_STOP filled 12-10 never reached this list).
            for t in self.db.get_trades(
                limit=30, today_only=True, executed_only=True, by_fill_time=True,
            )
            if (t.get("action") or "") not in (
                "SWEEP_BUY", "SWEEP_SELL", "CORE_BETA_BUY", "CORE_BETA_SELL",
            )
            and (t.get("symbol") or "") not in {s for s in (_core_sym, _sweep_sym) if s}
        ][:20]
        # Broker-triggered stop exits (audit 2026-12 #13/#14) and a
        # deterministic P&L reconciliation (#24) — both computed, no LLM.
        stop_exits = self._build_stop_exits_for_evening(lookback_days=5)
        pnl_reconciliation = self._build_pnl_reconciliation(
            ctx.positions, daily_pnl, stop_exits,
        )
        # The reconciliation runs on the live broker difference, so the clean
        # figure is a separate labelled line, not a replacement.
        if pnl_4pm is not None:
            pnl_reconciliation = "\n- ".join(filter(None, (
                pnl_reconciliation,
                "Regular-session P&L, close to close (no after-hours "
                f"moves): ${pnl_4pm:+,.2f} ({pnl_4pm_pct:+.2f}%). The Daily P&L "
                "above is the evening mark and includes after-hours moves.",
            )))
        # Feed yesterday's insights back so evening can grade its own prior outlook
        # against today's reality — enables calibration over time.
        prior_outlook = self.db.get_latest_insights(before_date=today_str)
        # SELL decisions from the last 2 days + each symbol's move since sell.
        # Evening grades each one {correct|premature|wrong} — the feedback loop
        # on selling discipline.
        recent_sells = self._build_recent_sells_for_grading(
            lookback_days=2,
            symbols_bars=ctx.symbols_bars,  # empty for evening (no tech fetch) — OK, we use broker price
        )
        # v2: mirror SELL grading with BUY grading. Entry quality feedback loop.
        recent_buys = self._build_recent_buys_for_grading(
            lookback_days=5, symbols_bars=ctx.symbols_bars,
        )
        # v2: meta-calibration — evening sees its own recent tomorrow_bias vs
        # actual outcomes so it can detect "I've been too bullish 7/10 days".
        outlook_calibration = self._build_recent_outlook_calibration(lookback=10)
        # v2: share the PM's 7-day narrative + 14-day active state-change
        # memory so evening doesn't drift from or repeat its own previous
        # language unchecked.
        weekly_narrative = self._build_weekly_narrative()
        active_state_changes = self._build_active_state_changes()

        # Phase-1 evening-upgrade: deterministic "what did we miss" digest.
        # Python pre-computes the signal-state context so the LLM's classification
        # has to cite observable evidence rather than retro-rationalize price.
        held_set = {p.symbol for p in positions}
        try:
            missed_ops_snapshots = self._build_missed_opportunities_digest(
                lookback_days=5, move_threshold_pct=8.0, top_n=15,
                current_position_symbols=held_set,
            )
        except Exception as e:
            logger.warning("missed_ops digest failed (proceeding without it): %s", e)
            missed_ops_snapshots = []

        # Value-lens upgrade (2026-04): per-position 8-week fundamentals
        # evolution — feeds the new thesis_health_review reasoning step.
        try:
            thesis_health_context = self._build_thesis_health_context(positions)
        except Exception as e:
            logger.warning(
                "thesis_health_context failed (proceeding without it): %s", e,
            )
            thesis_health_context = {}

        # Replay/shadow mechanism (2026-04 — P2 follow-up): persist the
        # full evening-analyst input set so a candidate prompt can be
        # re-scored on the same frozen inputs later via
        # `scripts/replay_evening.py`. Doesn't affect the live run;
        # failure here is non-fatal and only logged.
        try:
            self._persist_evening_replay_inputs(
                date_iso=today_str,
                run_id=run_id,
                positions=positions,
                macro_summary=macro_summary,
                total_value=total_value,
                daily_pnl=daily_pnl,
                daily_return_pct=daily_return_pct,
                today_trades=today_trades,
                prior_outlook=prior_outlook,
                recent_sells=recent_sells,
                recent_buys=recent_buys,
                news_intel=evening_news,
                earnings_analyses=evening_earnings,
                weekly_narrative=weekly_narrative,
                active_state_changes=active_state_changes,
                outlook_calibration=outlook_calibration,
                missed_ops_snapshots=missed_ops_snapshots,
                thesis_health_context=thesis_health_context,
                core_beta_note=core_beta_note,
                sweep_note=sweep_note,
                pnl_reconciliation=pnl_reconciliation,
                stop_exits=stop_exits,
            )
        except Exception as e:
            logger.warning("evening replay input persistence failed: %s", e)

        analysis = None
        analysis_error = False
        try:
            analysis, ev_result = self.evening_analyst.analyze(
                positions=positions,
                macro_summary=macro_summary,
                total_value=total_value,
                daily_pnl=daily_pnl,
                daily_return_pct=daily_return_pct,
                today_trades=today_trades,
                prior_outlook=prior_outlook,
                recent_sells=recent_sells,
                recent_buys=recent_buys,
                news_intel=evening_news,
                earnings_analyses=evening_earnings,
                weekly_narrative=weekly_narrative,
                active_state_changes=active_state_changes,
                outlook_calibration=outlook_calibration,
                missed_ops_snapshots=missed_ops_snapshots,
                thesis_health_context=thesis_health_context,
                core_beta_note=core_beta_note,
                sweep_note=sweep_note,
                pnl_reconciliation=pnl_reconciliation,
                stop_exits=stop_exits,
            )
        except Exception as e:
            from src.agents.base import AgentResult

            analysis_error = True
            logger.error("Evening analyst failed: %s", e, exc_info=True)
            ev_result = AgentResult(
                raw_text=f"[exception] {e}",
                tokens_used=0,
                model=self.config.llm.evening_analyst_model,
                user_message="",
            )

        self.db.insert_agent_log(
            agent_name="evening_analyst", run_id=run_id,
            input_summary=f"${total_value:.0f} total, PnL ${daily_pnl:.2f}",
            input_message=ev_result.user_message,
            output_summary=(
                analysis.daily_summary
                if analysis
                else ("analysis_error" if analysis_error else "parse_error")
            ),
            full_response=ev_result.raw_text,
            model=ev_result.model,
            tokens_used=ev_result.tokens_used,
            input_tokens=ev_result.input_tokens,
            output_tokens=ev_result.output_tokens,
            cost_usd=ev_result.cost_usd,
            cache_write_tokens=getattr(ev_result, "cache_write_tokens", None),
            cache_read_tokens=getattr(ev_result, "cache_read_tokens", None),
        )

        # Save daily_pnl + insights atomically (Phase 4 #5). If the LLM
        # failed (analysis is None), still record the P&L number so the
        # audit trail is complete — just with empty insights fields.
        if analysis:
            # 2026-09-22 review: `market_relative_move_pct` is computed in
            # Python (recent_buys) and rendered into the prompt, but the LLM
            # was never asked to echo it back, so 309/309 persisted buy
            # grades carried None and the quarterly digest's
            # alpha_destruction_pct was always null. Back-fill from the
            # Python value by (symbol, buy_date), symbol-only as fallback.
            try:
                analysis.buy_grades = self._backfill_market_relative(
                    analysis.buy_grades, recent_buys,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("market_relative back-fill failed: %s", exc)
            try:
                analysis.sell_grades = self._attach_tape_grades(
                    analysis.sell_grades, recent_sells,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("sell tape grades failed: %s", exc)
            self.db.save_evening_snapshot(
                date=today_str,
                total_value=total_value, daily_pnl=daily_pnl,
                daily_return_pct=daily_return_pct,
                equity_close=official_close,
                tomorrow_outlook=analysis.tomorrow_outlook,
                lessons=analysis.lessons,
                suggested_actions=analysis.suggested_actions,
                risk_rating=analysis.risk_rating,
                tomorrow_bias=analysis.tomorrow_bias,
                tomorrow_conviction=analysis.tomorrow_conviction,
                tomorrow_key_risks=analysis.tomorrow_key_risks,
                sell_decisions_assessment=analysis.sell_decisions_assessment,
                # v2: persist structured grades so next-day position_reviewer
                # can aggregate counts into its "lean patient" bias.
                sell_grades=analysis.sell_grades,
                buy_grades=analysis.buy_grades,
                # Phase-1 upgrade: per-day missed opportunities feed PM's L3d
                # memory next morning and the quarterly meta-reflector's
                # theme_coverage_report.
                missed_opportunities=analysis.missed_opportunities,
            )
        else:
            # LLM failed — keep at least the P&L number for daily audit.
            self.db.insert_daily_pnl(
                date=today_str,
                total_value=total_value,
                daily_pnl=daily_pnl,
                daily_return_pct=daily_return_pct,
                equity_close=official_close,
            )

        # Housekeeping: drop agent_logs older than 2 years (full_response bloats the DB
        # but 730 days supports quarter-over-quarter learning), and trades older than
        # 5 years (keep a long audit tail but bound it).
        try:
            pruned = self.db.prune_agent_logs(keep_days=730)
            if pruned:
                logger.info("Pruned %d old agent_log rows", pruned)
        except Exception as e:
            logger.warning("Agent log prune failed: %s", e)
        try:
            pruned_t = self.db.prune_trades(keep_days=365 * 5)
            if pruned_t:
                logger.info("Pruned %d trades older than 5 years", pruned_t)
        except Exception as e:
            logger.warning("Trades prune failed: %s", e)
        # Stale orphaned protection-restore rows accumulate when a
        # sell_order_id becomes unqueryable (broker GC) or position
        # gets liquidated by another path. Drain can't make progress on
        # them; 30d cutoff bounds the operational noise.
        try:
            pruned_p = self.db.prune_pending_protection_restores(keep_days=30)
            if pruned_p:
                logger.info("Pruned %d stale pending_protection_restores rows", pruned_p)
        except Exception as e:
            logger.warning("pending_protection_restores prune failed: %s", e)
        # File-store housekeeping: the news dated dirs + narrative backups grow
        # unbounded (the DB side prunes; the file-stores didn't). Nothing reads
        # news artifacts older than ~14 days, so 1000d is very safe headroom.
        try:
            pruned_n = self.news_store.prune(keep_days=1000)
            if pruned_n:
                logger.info("Pruned %d dated news artifact(s)", pruned_n)
        except Exception as e:
            logger.warning("news file-store prune failed: %s", e)
        try:
            pruned_e = self.earnings_provider.prune(keep_days=1000)
            if pruned_e:
                logger.info("Pruned %d old raw earnings filing(s)", pruned_e)
        except Exception as e:
            logger.warning("earnings file-store prune failed: %s", e)
        self._prune_artifact_stores()

        logger.info("Evening: value=$%.2f, PnL=$%.2f (%.2f%%), risk=%s",
                     total_value, daily_pnl, daily_return_pct,
                     analysis.risk_rating if analysis else "error")
        if analysis:
            logger.info("Summary: %s", analysis.daily_summary)
            logger.info("Tomorrow: %s", analysis.tomorrow_outlook)
        # Evening is the last chance to reconcile today's orders before the
        # next trading day. Sweep everything still marked submitted.
        self._reconcile_fills()

        meta_result = self._maybe_run_quarterly_meta()
        missing_sessions = self._expected_sessions_missing_today()
        if missing_sessions:
            logger.warning(
                "Dead-man's check: expected session(s) left no agent_logs "
                "today: %s", ", ".join(missing_sessions),
            )
        backup_warning = self._backup_staleness_warning()
        if backup_warning:
            logger.warning("Backup check: %s", backup_warning)
        return {
            "status": "analyzed",
            "total_value": total_value,
            "daily_pnl": daily_pnl,
            "daily_return_pct": daily_return_pct,
            "analysis": analysis.model_dump() if analysis else None,
            "run_id": run_id,
            "auto_meta": meta_result,
            # Observability: surface a silently-missing session + the loss cap
            # so the notifier can raise deterministic escalation (not just LLM).
            "missing_sessions": missing_sessions,
            # None (silent) unless the newest nightly DB backup is >48h old
            # or absent (scripts/backup_db.py, quant-agent-backup.timer).
            "backup_warning": backup_warning,
            "max_daily_loss_pct": getattr(
                getattr(self.config, "risk", None), "max_daily_loss_pct", None,
            ),
            "stop_coverage_gaps": coverage_gaps,
            # True 4pm-to-4pm headline P&L (None → notifier falls back to the
            # real-time total_value/daily_pnl figures).
            "equity_close": equity_close,
            "pnl_4pm": pnl_4pm,
            "pnl_4pm_pct": pnl_4pm_pct,
        }

    @staticmethod
    def _backup_staleness_warning() -> str | None:
        """Best-effort: None when a DB backup <48h old exists, else a one-line
        reason. Never raises — observability must not fail the evening."""
        try:
            from src.backup import backup_staleness_warning
            return backup_staleness_warning()
        except Exception as exc:  # noqa: BLE001
            logger.warning("backup staleness check failed: %s", exc)
            return None

    def _expected_sessions_missing_today(self) -> list[str]:
        """Best-effort internal dead-man's check: on a trading day, which of
        the market-day sessions that should have run by evening left NO
        agent_logs rows? Catches a session that silently never fired — the one
        failure mode push-on-completion observability structurally cannot see
        (a disabled timer, a stuck lock, ET-window math wrong on a half-day).

        Run from evening, which is already gated on `_is_trading_day`, so this
        never false-fires on a holiday. Does NOT cover total host death or
        evening itself not firing — that needs an EXTERNAL dead-man's switch
        (e.g. a healthchecks.io ping the wrapper hits on success). Best-effort:
        any failure returns [] so it can never break the evening push.
        """
        try:
            present = self.db.session_prefixes_logged_on()
        except Exception as exc:  # noqa: BLE001
            logger.warning("missing-session check: agent_logs read failed: %s", exc)
            return []
        # run_id prefix -> display name; morning's prefix is 'run'.
        expected = {"run": "morning", "midday": "midday", "close": "close"}
        # audit 2026-12 #28a: on an early-close day (11/27 13:00) midday and
        # close correctly return early_close WITHOUT writing agent_logs, and
        # this check then raised a false ⚠️. Drop a session whose window
        # opens at/after the calendar's session close (the same
        # `et_now() >= session_close` rule run_position_review applies).
        # A failed / unusable calendar lookup keeps the old behaviour.
        session_close = None
        if hasattr(self.broker, "get_session_close"):
            try:
                session_close = self.broker.get_session_close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("missing-session check: session close lookup failed: %s", exc)
                session_close = None
        from datetime import datetime as _dt
        if isinstance(session_close, _dt):
            from src.trading_calendar import SESSION_WINDOWS
            close_et = session_close.astimezone(ET) if session_close.tzinfo else session_close
            close_min = close_et.hour * 60 + close_et.minute
            for prefix in ("midday", "close"):
                if close_min <= SESSION_WINDOWS[prefix][0]:
                    expected.pop(prefix, None)
        missing = [name for prefix, name in expected.items() if prefix not in present]

        # RC5 (2026-07-16): "any run- row exists" cannot tell a completed
        # morning from one killed mid-flight — research rows land BEFORE the
        # kill, so 13 straight days of morning deaths passed this check and
        # the 🔴 banner never fired. Two sharper probes:
        if "morning" not in missing and "run" in present:
            # A legit PM-less completion (no_data / emergency_sold) records a
            # status marker — skip both probes for it.
            try:
                from src import decision_checkpoint as _dc0
                legit_early_exit = _dc0.read_status("morning") is not None
            except Exception:  # noqa: BLE001
                legit_early_exit = False
            #  (a) research logged but the PM never ran → died during research.
            try:
                agents = self.db.agent_names_logged_on("run-")
                if (not legit_early_exit and agents
                        and "portfolio_manager" not in agents):
                    missing.append("morning (research ran, PM never did — killed mid-run?)")
            except Exception as exc:  # noqa: BLE001
                logger.warning("missing-session check: agent probe failed: %s", exc)
            #  (b) PM plan checkpointed but never consumed → killed before the
            #      RiskStage reviewed it (the observed 6/30-7/15 death mode).
            try:
                import json as _json
                from src import decision_checkpoint as _dc
                p = _dc.checkpoint_path("morning")
                if p.exists() and _json.loads(p.read_text()).get("consumed") is False:
                    missing.append(
                        "morning (PM plan never risk-reviewed — checkpoint unconsumed)"
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("missing-session check: checkpoint probe failed: %s", exc)
        return missing

    def _maybe_run_quarterly_meta(self) -> dict | None:
        """Evening-time piggyback for the quarterly meta-reflection loop.

        There is no separate systemd timer for `meta`; the autonomous-
        evolution loop fires by checking the quarter-end gate inside
        evening. The pre-fix behavior was that `run_quarterly_meta_
        reflection()` had to be invoked by hand (`python main.py --mode
        meta`), so the entire 8-week-built loop never ran automatically.

        Wrapped in try/except so a meta failure can never fail the
        evening report. Evening's artifact is load-bearing for next
        morning's PM; meta is a once-a-quarter bonus.

        Returns None when not quarter-end, a result dict otherwise.
        """
        try:
            from src.trading_calendar import et_today, quarter_label
            today = et_today()
            is_last, calendar_fallback = self._quarter_end_gate(today)
            if is_last is None:
                # Not a quarter-end month at all — nothing to decide, and the
                # weekday heuristic already said no. Stay silent (normal day).
                return None
            if not is_last:
                if calendar_fallback:
                    # The calendar could not be queried and the weekday
                    # heuristic says "not quarter end". Almost certainly a
                    # normal day, but say so rather than looking like one.
                    return {
                        "status": "skipped",
                        "reason": "quarter_end_check_failed",
                        "period": quarter_label(today),
                        "calendar_fallback": True,
                    }
                return None
            logger.info(
                "Evening: today is last trading day of quarter %s — "
                "running auto meta-reflection%s",
                quarter_label(today),
                " (decided by weekday fallback — Alpaca calendar failed)"
                if calendar_fallback else "",
            )
            result = self.run_quarterly_meta_reflection(force=True)
            if isinstance(result, dict):
                result["calendar_fallback"] = calendar_fallback
            return result
        except Exception as e:
            logger.exception("Evening: meta-reflection piggyback failed: %s", e)
            return {"status": "auto_meta_error", "error": str(e)}

    def _quarter_end_gate(self, today) -> tuple[bool | None, bool]:
        """Decide "is today the last trading day of the quarter?" with a
        fallback. Returns ``(is_last, calendar_fallback)``:

        - ``(True/False, False)`` — the Alpaca calendar answered.
        - ``(True/False, True)``  — the calendar query failed after retries
          (broker returned None / raised) and the answer comes from the
          cheap weekday heuristic `is_last_business_day_of_quarter`.
        - ``(None, True)``        — calendar failed AND today is not even in
          a quarter-end month (heuristic short-circuits) → treat as a
          normal day.

        2026-09-22 review: the broker used to collapse "query failed" into
        False, so one Alpaca hiccup at 20:00 ET on quarter-end day silently
        skipped the once-a-quarter LIVE-APPLY meta run with no line in the
        evening push and no retry. The heuristic is right on every quarter
        end that falls on a weekday (2026-09-30 is a Wednesday); it only
        differs from the calendar when the last weekday is a holiday.
        """
        from src.trading_calendar import (
            _QUARTER_END_MONTHS, is_last_business_day_of_quarter,
        )
        try:
            is_last = self.broker.is_last_trading_day_of_quarter(on_date=today)
        except Exception as e:  # noqa: BLE001
            logger.warning("quarter-end check raised: %s", e)
            is_last = None
        if is_last is not None:
            return bool(is_last), False
        if today.month not in _QUARTER_END_MONTHS:
            return None, True
        heuristic = bool(is_last_business_day_of_quarter(today))
        logger.warning(
            "quarter-end check: Alpaca calendar unavailable — falling back to "
            "the weekday heuristic for %s → is_last=%s", today, heuristic,
        )
        return heuristic, True

    def run_quarterly_meta_reflection(
        self,
        *,
        force: bool = False,
        period_end=None,
        lookback_days: int | None = None,
        evolution_root: str = "data/evolution",
        prompts_dir: str | Path | None = None,
    ) -> dict:
        """Build the quarterly digest, run the meta-reflector, persist both.

        Cadence: normally this is a NOP unless today is the last trading day
        of the current quarter (`broker.is_last_trading_day_of_quarter`).
        Pass `force=True` to override — used by CLI `--mode meta --force`
        for ad-hoc runs and by tests.

        Output always includes `digest_path` (persisted) and, when the LLM
        succeeded, `reflection_path`. PR3 intentionally stops here — it
        does NOT edit any prompt files. PR4 will pick up reflection.json
        from disk and apply proposed_learnings through prompt_editor.
        """
        from src.evolution.quarterly_digest import (
            build_quarterly_digest,
            load_previous_digest,
            persist_digest,
        )
        from src.agents.meta_reflector import (
            load_previous_reflection,
            persist_reflection,
        )

        from src.trading_calendar import quarter_label

        today = period_end or et_today()
        calendar_fallback = False
        if not force:
            is_last, calendar_fallback = self._quarter_end_gate(today)
            if is_last is None or not is_last:
                if calendar_fallback:
                    logger.warning(
                        "meta reflection skipped: quarter-end check failed "
                        "(Alpaca calendar unavailable) and the weekday "
                        "heuristic says %s is not quarter end; pass --force "
                        "/ --period-end to override", today,
                    )
                    return {
                        "status": "skipped",
                        "reason": "quarter_end_check_failed",
                        "period": quarter_label(today),
                        "calendar_fallback": True,
                    }
                logger.info(
                    "meta reflection skipped: %s is not the last trading "
                    "day of the quarter. Pass --force to run anyway.",
                    today,
                )
                return {
                    "status": "skipped", "reason": "not_quarter_end",
                    "period": quarter_label(today),
                }

        # 2026-09-22 review: apply-from-file lane. The editor honoured
        # EVOLUTION_APPLY_SAVED, but this method did not — a `--mode meta
        # --force` apply run still made a fresh LLM call and persisted it
        # OVER the reviewed reflection.json before the editor loaded that
        # very file, so the editor's cross-check against proposed_edits.json
        # mismatched and (correctly) applied nothing. The documented
        # stage → review → apply lane could therefore never succeed. When
        # the env is set, skip the digest + LLM entirely and hand the SAVED
        # reflection to the editor; nothing on disk is regenerated.
        saved_flag = os.getenv("EVOLUTION_APPLY_SAVED", "").strip()
        if saved_flag and saved_flag != "0":
            return self._apply_saved_reflection(
                saved_flag=saved_flag, today=today,
                evolution_root=evolution_root, prompts_dir=prompts_dir,
            )

        logger.info("=== Quarterly meta-reflection: %s ===", today)

        # 1. Build digest — deterministic facts layer.
        prev_digest = load_previous_digest(today, root_dir=evolution_root)
        digest = build_quarterly_digest(
            self.db, self.market,
            period_end=today, lookback_days=lookback_days,
            prev_digest=prev_digest,
            prompts_dir=prompts_dir,
        )
        digest_path = persist_digest(digest, root_dir=evolution_root)
        logger.info(
            "Quarterly digest built for %s: alpha=%s, total_real_misses=%s, "
            "total_wrong_buys=%s",
            digest["period"],
            (digest.get("period_performance") or {}).get("alpha_vs_spy_pct"),
            (digest.get("missed_themes") or {}).get("total_real_misses"),
            (digest.get("loss_patterns") or {}).get("total_wrong_buys"),
        )

        # 2. Meta-reflector LLM — observe-only in PR3 (no prompt edits).
        # analyze() can raise on provider/network failures after retries. The
        # digest has already been persisted so we must degrade to the
        # digest_only path rather than let the exception abort the run
        # (operators lose the audit / status payload otherwise).
        prev_reflection = load_previous_reflection(today, root_dir=evolution_root)
        reflection = None
        ev_result = None
        try:
            reflection, ev_result = self.meta_reflector.analyze(
                digest=digest, prev_reflection=prev_reflection,
            )
        except Exception as exc:
            logger.error(
                "meta_reflector.analyze raised; falling back to digest_only: %s",
                exc, exc_info=True,
            )

        # Always log the agent's raw output for audit, even on failure.
        if ev_result is not None:
            try:
                self.db.insert_agent_log(
                    agent_name="meta_reflector",
                    run_id=f"meta-{digest['period']}",
                    input_summary=(
                        f"{digest['period']} · "
                        f"alpha={(digest.get('period_performance') or {}).get('alpha_vs_spy_pct')}"
                    ),
                    input_message=ev_result.user_message,
                    output_summary=(
                        reflection.style_self_portrait[:200]
                        if reflection else "parse_error"
                    ),
                    full_response=ev_result.raw_text,
                    # The model that actually answered (a failover-served
                    # reflection is the fallback model, not the configured one).
                    model=getattr(ev_result, "model", None)
                    or self.config.llm.meta_reflector_model,
                    tokens_used=ev_result.tokens_used,
                    input_tokens=ev_result.input_tokens,
                    output_tokens=ev_result.output_tokens,
                    cost_usd=ev_result.cost_usd,
                    cache_write_tokens=getattr(ev_result, "cache_write_tokens", None),
                    cache_read_tokens=getattr(ev_result, "cache_read_tokens", None),
                )
            except Exception as exc:
                logger.warning("meta_reflector agent_log insert failed: %s", exc)

        if reflection is None:
            logger.error("Meta-reflector returned no valid reflection; "
                         "digest persisted, reflection missing.")
            return {
                "status": "digest_only",
                "period": digest["period"],
                "digest_path": str(digest_path),
                "reflection_path": None,
                "reflection": None,
                "calendar_fallback": calendar_fallback,
            }

        reflection_path = persist_reflection(reflection, root_dir=evolution_root)
        logger.info(
            "Quarterly meta-reflection complete: %s · %d proposed learnings",
            digest["period"], len(reflection.proposed_learnings),
        )

        # 3. Prompt editor — only runs when evolution.enabled. When off
        # (default until a deployment has reviewed a quarter or two of
        # reflection.json contents by hand), we return without touching any
        # prompt file. The editor itself short-circuits to a full-rejection
        # report; we still persist the attempt log for audit continuity.
        editor_report = self._run_prompt_editor(
            reflection, evolution_root=evolution_root, prompts_dir=prompts_dir,
        )

        dropped = list(getattr(reflection, "dropped_learnings", None) or [])
        if dropped:
            logger.warning(
                "Meta-reflection %s: %d proposed learning(s) were dropped "
                "before the editor (schema) — see reflection.json "
                "dropped_learnings", digest["period"], len(dropped),
            )
        return {
            "status": "reflected",
            "period": digest["period"],
            "digest_path": str(digest_path),
            "reflection_path": str(reflection_path),
            "reflection": reflection.model_dump(),
            "proposed_learnings_count": len(reflection.proposed_learnings),
            "dropped_learnings_count": len(dropped),
            "editor_report": editor_report,
            "calendar_fallback": calendar_fallback,
        }

    def _run_prompt_editor(
        self,
        reflection,
        *,
        evolution_root: str | Path,
        prompts_dir: str | Path | None,
    ) -> dict | None:
        """Instantiate PromptEditor from config.evolution and apply one
        reflection. Returns ApplicationReport.to_dict() or None when the
        editor itself crashed (logged). Shared by the fresh-LLM lane and the
        apply-saved lane so both honour the same effective mode / guards."""
        try:
            from src.config import EvolutionConfig
            evolution_cfg = getattr(self.config, "evolution", None)
            if evolution_cfg is None:
                evolution_cfg = EvolutionConfig()
        except Exception:
            from src.config import EvolutionConfig
            evolution_cfg = EvolutionConfig()

        try:
            from src.evolution.prompt_editor import PromptEditor
            resolved_prompts_dir = (
                Path(prompts_dir) if prompts_dir is not None
                else Path(__file__).resolve().parent.parent / "config" / "prompts"
            )
            editor = PromptEditor(
                config=evolution_cfg,
                prompts_dir=resolved_prompts_dir,
                evolution_dir=evolution_root,
            )
            result_obj = editor.apply_reflection(reflection)
            if result_obj.applied:
                logger.info(
                    "Prompt editor applied %d learning(s) across %d agent(s); "
                    "git_commit=%s",
                    len(result_obj.applied),
                    result_obj.agents_edited,
                    result_obj.git_commit,
                )
            elif result_obj.rejected:
                # Most common: evolution.enabled=false (observe-only). Log
                # at INFO so operators see why nothing was applied.
                logger.info(
                    "Prompt editor did not apply any learnings (%d rejected). "
                    "First reason: %s",
                    len(result_obj.rejected), result_obj.rejected[0].reason,
                )
            return result_obj.to_dict()
        except Exception as exc:
            logger.error("Prompt editor invocation failed: %s", exc, exc_info=True)
            return None

    def _apply_saved_reflection(
        self,
        *,
        saved_flag: str,
        today,
        evolution_root: str | Path,
        prompts_dir: str | Path | None,
    ) -> dict:
        """EVOLUTION_APPLY_SAVED lane: apply the persisted (= human-reviewed)
        `data/evolution/{period}/reflection.json` WITHOUT regenerating the
        digest or calling the LLM. `1`/`true`/`yes` → period of `today`
        (or --period-end); any other value → explicit period label.
        Fail-safe: a missing/invalid saved file applies nothing."""
        from src.evolution.prompt_editor import load_saved_reflection
        from src.trading_calendar import quarter_label

        period = (
            quarter_label(today)
            if saved_flag.lower() in ("1", "true", "yes")
            else saved_flag
        )
        logger.warning(
            "=== Quarterly meta-reflection APPLY-SAVED lane: period=%s "
            "(EVOLUTION_APPLY_SAVED=%s) — no digest, no LLM call; applying "
            "the reviewed reflection.json as-is ===", period, saved_flag,
        )
        saved = load_saved_reflection(period, evolution_dir=evolution_root)
        if saved is None:
            return {
                "status": "skipped",
                "reason": "saved_reflection_missing_or_invalid",
                "period": period,
                "error": (
                    f"EVOLUTION_APPLY_SAVED={saved_flag}: no valid "
                    f"{Path(evolution_root) / period / 'reflection.json'} "
                    "— nothing applied (fail-safe)"
                ),
            }
        # The editor re-reads the same file under the same env (its own
        # apply-saved branch + proposed_edits.json cross-check); since we
        # did not touch the file, the cross-check now matches the reviewed
        # content. Pass the explicit period so `=1` resolves identically.
        os.environ["EVOLUTION_APPLY_SAVED"] = period
        editor_report = self._run_prompt_editor(
            saved, evolution_root=evolution_root, prompts_dir=prompts_dir,
        )
        dropped = list(getattr(saved, "dropped_learnings", None) or [])
        return {
            "status": "applied_saved",
            "period": period,
            "digest_path": str(Path(evolution_root) / period / "digest.json"),
            "reflection_path": str(Path(evolution_root) / period / "reflection.json"),
            "reflection": saved.model_dump(),
            "proposed_learnings_count": len(saved.proposed_learnings),
            "dropped_learnings_count": len(dropped),
            "editor_report": editor_report,
            "calendar_fallback": False,
        }

    def run_daily(self) -> dict:
        """Fetch full portfolio history from Alpaca, build a CSV, and send
        via Telegram. No LLM calls — pure data export. Runs on weekdays.

        Returns {"status": "sent", "rows": N, "filename": ...} on delivery,
        {"status": "skipped", ...} when Telegram is disabled (CSV built but no
        sink), {"status": "error", ...} on a real failure. The status must be
        honest: previously it reported "sent" even when the upload failed or
        the notifier was disabled, so the operator couldn't tell a delivered
        export from a silently-dropped one.
        """
        from src.notifier import build_daily_csv, TelegramNotifier
        from src.trading_calendar import et_today
        try:
            closes = self.broker.get_full_portfolio_history()
            if not closes:
                logger.warning("run_daily: no portfolio history returned")
                return {"status": "error", "error": "no data from portfolio_history"}
            csv_bytes = build_daily_csv(closes)
            date_str = et_today().strftime("%Y-%m-%d")
            filename = f"pnl_history_{date_str}.csv"
            caption = f"📊 P&L History export — {date_str} ({len(closes)} trading days)"
            notifier = TelegramNotifier()
            delivered = notifier.send_document(csv_bytes, filename, caption)
            base = {"rows": len(closes), "filename": filename}
            if delivered:
                logger.info("run_daily: sent %d rows as %s", len(closes), filename)
                return {"status": "sent", **base}
            if not notifier.enabled:
                # CSV built fine; Telegram simply isn't configured — not a
                # failure, just nowhere to deliver it.
                logger.info(
                    "run_daily: built %d-row CSV %s but Telegram is disabled",
                    len(closes), filename,
                )
                return {"status": "skipped", **base}
            # Enabled but the upload failed (network / API / rate limit).
            logger.error("run_daily: Telegram delivery failed for %s", filename)
            return {"status": "error", "error": "telegram delivery failed", **base}
        except Exception as exc:
            logger.error("run_daily failed: %s", exc, exc_info=True)
            return {"status": "error", "error": str(exc)}
