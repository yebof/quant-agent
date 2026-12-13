"""PortfolioConstructor — target state → concrete orders."""

from src.models import Position, TargetPosition, TechAnalysisResult, TechReasoningChain
from src.portfolio_constructor import PortfolioConstructor, ConstructorConfig


def _tech_rc() -> TechReasoningChain:
    """Minimal valid 5-step CoT — every field is `min_length=1`-enforced
    after the PR #89 audit fix, so test fixtures must populate them."""
    return TechReasoningChain(
        trend="x", momentum="x", volatility="x",
        volume="x", support_resistance="x",
    )


def _pos(symbol: str, qty: float, avg_entry: float, current_price: float,
         sector: str = "Technology") -> Position:
    return Position(
        symbol=symbol, qty=qty, avg_entry=avg_entry, current_price=current_price,
        market_value=qty * current_price,
        unrealized_pnl=(current_price - avg_entry) * qty,
        sector=sector,
    )


def _analysis(symbol: str, entry: float, stop: float, target: float) -> TechAnalysisResult:
    return TechAnalysisResult(
        symbol=symbol, rating="buy", entry_price=entry,
        stop_loss=stop, reference_target=target, reasoning="test",
        reasoning_chain=_tech_rc(),
    )


def test_construct_orders_opens_new_position():
    """Target on a symbol not currently held → BUY for the full target weight."""
    constructor = PortfolioConstructor()
    targets = [TargetPosition(symbol="NVDA", target_weight_pct=8.0,
                              conviction="high", thesis="AI")]
    analyses = [_analysis("NVDA", entry=100, stop=95, target=115)]
    price_map = {"NVDA": 100.0}

    decisions = constructor.construct_orders(
        targets=targets, positions=[], analyses=analyses,
        total_value=100_000, price_map=price_map,
    )
    assert len(decisions) == 1
    d = decisions[0]
    assert d.action == "BUY"
    assert d.symbol == "NVDA"
    assert d.entry_price == 100.0
    assert d.stop_loss == 95.0
    assert d.take_profit == 115.0
    # allocation bounded by risk budget: $100k × 0.5% = $500 at risk, $5/share →
    # 100 shares max; 100 shares × $100 = $10k = 10% weight. Target was 8%, but
    # 2026-09-23 flat entry sizing clamps any NEW position to 7.5%.
    assert d.allocation_pct == 7.5


def test_construct_orders_caps_new_position_but_not_adds():
    """Flat entry sizing (2026-09-23 calibration): a NEW position is clamped
    to max_new_position_pct regardless of conviction; an ADD to a held
    position is not touched by that cap."""
    constructor = PortfolioConstructor()
    analyses = [_analysis("NVDA", entry=100, stop=95, target=115)]
    price_map = {"NVDA": 100.0}
    new = constructor.construct_orders(
        targets=[TargetPosition(symbol="NVDA", target_weight_pct=15.0,
                                conviction="high", thesis="AI")],
        positions=[], analyses=analyses, total_value=100_000, price_map=price_map,
    )
    assert new[0].action == "BUY" and new[0].allocation_pct == 7.5
    held = Position(symbol="NVDA", qty=60, avg_entry=90, current_price=100,
                    market_value=6_000, unrealized_pnl=600, sector="Technology")
    # Adds are disabled by default (audit 2026-12 #5); with the flag on they
    # are stepped and not touched by the new-position cap.
    add = PortfolioConstructor(ConstructorConfig(adds_enabled=True)).construct_orders(
        targets=[TargetPosition(symbol="NVDA", target_weight_pct=9.0,
                                conviction="high", thesis="AI")],
        positions=[held], analyses=analyses, total_value=100_000, price_map=price_map,
    )
    # Adds are stepped: at most +2.5pp per session (9 − 6 = 3 → capped at 2.5)
    assert add[0].action == "BUY" and add[0].allocation_pct == 2.5


def test_construct_orders_trims_to_target_weight():
    """Held at 15% weight, target 10% → SELL partial equivalent to the delta."""
    constructor = PortfolioConstructor()
    # $15k position on $100k equity = 15% weight
    positions = [_pos("NVDA", qty=150, avg_entry=100, current_price=100)]
    targets = [TargetPosition(symbol="NVDA", target_weight_pct=10.0,
                              conviction="medium", thesis="trim to target")]
    analyses = [_analysis("NVDA", entry=100, stop=95, target=115)]

    decisions = constructor.construct_orders(
        targets=targets, positions=positions, analyses=analyses,
        total_value=100_000, price_map={"NVDA": 100.0},
    )
    assert len(decisions) == 1
    d = decisions[0]
    assert d.action == "SELL"
    # (15 - 10) / 15 = 33.33% of the position
    assert abs(d.allocation_pct - 33.3) < 0.5


def test_construct_orders_closes_at_zero_target():
    """target_weight_pct=0 on a held symbol → full-close SELL (alloc=100)."""
    constructor = PortfolioConstructor()
    positions = [_pos("AAPL", qty=50, avg_entry=180, current_price=200)]
    targets = [TargetPosition(symbol="AAPL", target_weight_pct=0.0,
                              conviction="low",
                              thesis="close — thesis broken")]

    decisions = constructor.construct_orders(
        targets=targets, positions=positions, analyses=[],
        total_value=100_000,
    )
    assert len(decisions) == 1
    assert decisions[0].action == "SELL"
    assert decisions[0].allocation_pct == 100.0


def test_construct_orders_skips_tiny_delta():
    """Held at 8.1%, target 8.2% → delta < min_trade_weight_delta → no order.

    Except: held positions get a HOLD row for audit continuity.
    """
    constructor = PortfolioConstructor()
    positions = [_pos("NVDA", qty=81, avg_entry=100, current_price=100)]  # 8.1%
    targets = [TargetPosition(symbol="NVDA", target_weight_pct=8.2,
                              conviction="high", thesis="keep")]

    decisions = constructor.construct_orders(
        targets=targets, positions=positions, analyses=[],
        total_value=100_000, price_map={"NVDA": 100.0},
    )
    # delta 0.1% < 0.5% default threshold → HOLD, not a tradeable order
    assert len(decisions) == 1
    assert decisions[0].action == "HOLD"


def test_construct_orders_risk_budget_caps_buy_size():
    """Wide-stop name: 0.5% risk budget caps below the target weight."""
    constructor = PortfolioConstructor()
    # Target 10% on $100k = $10k = 100 shares @ $100.
    # Stop 80 → risk_per_share = $20. Risk budget $500 / $20 = 25 shares max
    # → 25 × $100 = $2500 = 2.5% weight cap.
    targets = [TargetPosition(symbol="NVDA", target_weight_pct=10.0,
                              conviction="high", thesis="deep stop")]
    analyses = [_analysis("NVDA", entry=100, stop=80, target=140)]

    decisions = constructor.construct_orders(
        targets=targets, positions=[], analyses=analyses,
        total_value=100_000, price_map={"NVDA": 100.0},
    )
    assert len(decisions) == 1
    # Capped from 10 → 2.5
    assert abs(decisions[0].allocation_pct - 2.5) < 0.05


def test_construct_orders_orders_sells_before_buys():
    """Rotation: a close + a new open → SELL returned first so cash refreshes."""
    constructor = PortfolioConstructor()
    positions = [_pos("AAPL", qty=50, avg_entry=180, current_price=200)]
    targets = [
        TargetPosition(symbol="AAPL", target_weight_pct=0.0,
                       conviction="low", thesis="close"),
        TargetPosition(symbol="NVDA", target_weight_pct=8.0,
                       conviction="high", thesis="open"),
    ]
    analyses = [_analysis("NVDA", entry=100, stop=95, target=115)]

    decisions = constructor.construct_orders(
        targets=targets, positions=positions, analyses=analyses,
        total_value=100_000, price_map={"AAPL": 200.0, "NVDA": 100.0},
    )
    assert len(decisions) == 2
    assert decisions[0].action == "SELL"
    assert decisions[0].symbol == "AAPL"
    assert decisions[1].action == "BUY"
    assert decisions[1].symbol == "NVDA"


def test_construct_orders_orders_buys_by_weight_descending():
    """BUYs should be prioritized by larger target weight under cash rationing."""
    constructor = PortfolioConstructor()
    targets = [
        TargetPosition(symbol="AAPL", target_weight_pct=3.0,
                       conviction="medium", thesis="smaller"),
        TargetPosition(symbol="NVDA", target_weight_pct=8.0,
                       conviction="high", thesis="larger"),
    ]
    analyses = [
        _analysis("AAPL", entry=200, stop=190, target=220),
        _analysis("NVDA", entry=100, stop=95, target=115),
    ]

    decisions = constructor.construct_orders(
        targets=targets, positions=[], analyses=analyses,
        total_value=100_000, price_map={"AAPL": 200.0, "NVDA": 100.0},
    )

    assert [d.symbol for d in decisions] == ["NVDA", "AAPL"]


def test_construct_orders_uses_suggested_stop_when_provided():
    """PM override: target.suggested_stop_price wins over TA's stop."""
    constructor = PortfolioConstructor()
    targets = [TargetPosition(symbol="NVDA", target_weight_pct=5.0,
                              conviction="medium", thesis="tighter stop",
                              suggested_stop_price=97.5)]
    analyses = [_analysis("NVDA", entry=100, stop=95, target=110)]

    decisions = constructor.construct_orders(
        targets=targets, positions=[], analyses=analyses,
        total_value=100_000, price_map={"NVDA": 100.0},
    )
    assert len(decisions) == 1
    assert decisions[0].stop_loss == 97.5  # PM's override, not TA's 95


def test_construct_orders_rejects_buy_without_price_reference():
    """No market_price AND no TA analysis → constructor skips the BUY."""
    constructor = PortfolioConstructor()
    targets = [TargetPosition(symbol="UNKNOWN", target_weight_pct=5.0,
                              conviction="medium", thesis="blind buy")]

    decisions = constructor.construct_orders(
        targets=targets, positions=[], analyses=[],
        total_value=100_000, price_map={},  # no price for UNKNOWN
    )
    # No price, no analysis → can't construct → empty result
    assert decisions == []


def test_construct_orders_falls_back_to_fallback_stop_when_no_hint():
    """No suggested stop, no TA analysis → fallback to entry × (1 - fallback_pct)."""
    constructor = PortfolioConstructor(
        config=ConstructorConfig(fallback_stop_pct=0.05),
    )
    targets = [TargetPosition(symbol="NVDA", target_weight_pct=5.0,
                              conviction="medium", thesis="no TA")]

    decisions = constructor.construct_orders(
        targets=targets, positions=[], analyses=[],  # NO analysis
        total_value=100_000, price_map={"NVDA": 100.0},
    )
    assert len(decisions) == 1
    # Fallback: 100 × (1 - 0.05) = 95
    assert decisions[0].stop_loss == 95.0


def test_resolve_stop_atr_fallback_when_llm_stop_missing():
    """Volatility-aware fallback: when `analysis.stop_loss` is None but
    `analysis.atr_14` is available, `_resolve_stop` returns `entry − 2*ATR`
    instead of the hardcoded 5 % fallback.

    In practice the `TechAnalysisResult._validate_rating_price_consistency`
    validator forces `stop_loss > 0` for BUY/SELL ratings — so this path is
    rarely reached in production today. The defensive code matters when
    that validator gets relaxed (e.g. for an LLM that emits valid neutral-
    rated targets that PM still wants to size into), and the test pins the
    behaviour so it doesn't bit-rot. We test `_resolve_stop` directly with
    a SimpleNamespace stand-in to bypass the model validator.
    """
    from types import SimpleNamespace
    constructor = PortfolioConstructor(
        config=ConstructorConfig(
            fallback_stop_pct=0.05,
            default_stop_atr_multiple=2.0,
        ),
    )
    target = TargetPosition(
        symbol="NVDA", target_weight_pct=5.0,
        conviction="medium", thesis="vol-aware stop",
    )
    # ATR 8.0 on a $100 stock — high-vol small-cap profile.
    fake_analysis = SimpleNamespace(stop_loss=None, atr_14=8.0)
    stop = constructor._resolve_stop(target, fake_analysis, entry_price=100.0)
    # 100 − 2*8 = 84 (volatility-aware), NOT 95 (hardcoded 5 %).
    assert stop == 84.0


def test_resolve_stop_llm_stop_wins_over_atr():
    """LLM-supplied stop_loss takes precedence over ATR fallback."""
    from types import SimpleNamespace
    constructor = PortfolioConstructor(config=ConstructorConfig())
    target = TargetPosition(
        symbol="NVDA", target_weight_pct=5.0,
        conviction="medium", thesis="x",
    )
    fake_analysis = SimpleNamespace(stop_loss=90.0, atr_14=8.0)
    stop = constructor._resolve_stop(target, fake_analysis, entry_price=100.0)
    assert stop == 90.0


def test_resolve_stop_falls_through_to_pct_when_no_atr():
    """When neither LLM stop nor ATR is available, fall through to the
    hardcoded % — same as the pre-audit behaviour."""
    from types import SimpleNamespace
    constructor = PortfolioConstructor(
        config=ConstructorConfig(fallback_stop_pct=0.05),
    )
    target = TargetPosition(
        symbol="NVDA", target_weight_pct=5.0,
        conviction="medium", thesis="x",
    )
    fake_analysis = SimpleNamespace(stop_loss=None, atr_14=None)
    stop = constructor._resolve_stop(target, fake_analysis, entry_price=100.0)
    assert stop == 95.0  # 100 × (1 - 0.05)


def test_construct_orders_empty_targets_returns_empty():
    constructor = PortfolioConstructor()
    assert constructor.construct_orders(
        targets=[], positions=[], analyses=[], total_value=100_000,
    ) == []


def test_construct_orders_skips_sell_when_position_market_value_is_nan():
    """Broker price glitch can produce qty>0 with market_value=NaN
    (current_price came back NaN, then qty * NaN = NaN). Without this
    guard, current_pct = NaN / total_value * 100 = NaN, the partial
    fraction math is NaN, alloc becomes NaN, and a NaN allocation_pct
    gets sent to the broker. R4 audit finding — pin the guard."""
    constructor = PortfolioConstructor()
    nan_position = Position(
        symbol="GLITCH", qty=100, avg_entry=100.0, current_price=float("nan"),
        market_value=float("nan"),  # broker glitch
        unrealized_pnl=0.0,
        sector="Technology",
    )
    targets = [TargetPosition(
        symbol="GLITCH", target_weight_pct=5.0,
        conviction="medium", thesis="trim to 5%",
    )]

    decisions = constructor.construct_orders(
        targets=targets, positions=[nan_position],
        analyses=[], total_value=100_000,
    )
    # The SELL is dropped — no NaN-tainted orders leak to the broker.
    sells = [d for d in decisions if d.action == "SELL"]
    assert sells == []


def test_resolve_stop_returns_none_when_atr_too_wide_for_entry(caplog):
    """High-vol name where 2*ATR >= entry_price would put the ATR stop
    at or below zero. Pre-fix the `if atr_stop > 0` gate silently fell
    through to the naive 5% fallback — exactly the scenario the
    ATR-aware stop was supposed to prevent (a 5% stop on a stock with
    8% normal-day ATR is one day's noise away from being triggered).

    Now: returns None + WARNING log so the BUY gets rejected upstream
    rather than silently sized with a guaranteed-trigger stop.
    """
    import logging
    from types import SimpleNamespace
    constructor = PortfolioConstructor(
        config=ConstructorConfig(
            fallback_stop_pct=0.05,
            default_stop_atr_multiple=2.0,
        ),
    )
    target = TargetPosition(
        symbol="MICRO", target_weight_pct=3.0,
        conviction="low", thesis="too volatile",
    )
    # ATR 60 on a $100 stock: 2*ATR = 120 > 100, stop would be -20.
    fake_analysis = SimpleNamespace(stop_loss=None, atr_14=60.0)

    with caplog.at_level(logging.WARNING):
        stop = constructor._resolve_stop(target, fake_analysis, entry_price=100.0)

    assert stop is None, (
        "ATR stop below zero must reject rather than fall through to "
        "5% naive fallback that would be triggered on normal noise"
    )
    assert any(
        "non-positive" in r.message and "Rejecting BUY" in r.message
        for r in caplog.records
    ), "rejection must log the reason so the operator can see why the BUY was dropped"


def test_resolve_stop_uses_pct_fallback_when_atr_truly_unavailable():
    """The 5% fallback IS the right answer when there's genuinely no
    volatility info (e.g. brand-new symbol with <14 bars). Pin this so
    the previous fix doesn't accidentally over-restrict."""
    from types import SimpleNamespace
    constructor = PortfolioConstructor(
        config=ConstructorConfig(
            fallback_stop_pct=0.05,
            default_stop_atr_multiple=2.0,
        ),
    )
    target = TargetPosition(
        symbol="NEWIPO", target_weight_pct=3.0,
        conviction="low", thesis="x",
    )
    fake_analysis = SimpleNamespace(stop_loss=None, atr_14=None)
    stop = constructor._resolve_stop(target, fake_analysis, entry_price=100.0)
    # 100 * (1 - 0.05) = 95
    assert stop == 95.0


def test_current_weights_applies_gross_multiplier_for_inverse_etfs():
    """The constructor must agree with RiskRuleEngine.check on what
    a 20% target means for inverse / leveraged ETFs. Pre-fix the
    constructor used raw market_value/total_value while engine used
    gross multiplier — same $10K SQQQ saw 10% in constructor, 30%
    gross at the engine. That mismatch caused every leveraged-ETF
    target at the ceiling to hard-block at the engine while the
    constructor saw no need to trim.

    Now both use gross. PM's target_weight_pct=20 on SQQQ means
    20% GROSS exposure (≈ 6.67% raw notional)."""
    from src.portfolio_constructor import PortfolioConstructor

    # 3 positions: SPY (raw=1x), SDS (inverse -2x → gross 2x), SQQQ (inverse -3x → gross 3x).
    spy = Position(
        symbol="SPY", qty=100, avg_entry=500.0, current_price=500.0,
        market_value=50000.0, unrealized_pnl=0.0, sector="Broad",
    )
    sds = Position(
        symbol="SDS", qty=200, avg_entry=50.0, current_price=50.0,
        market_value=10000.0, unrealized_pnl=0.0, sector="Broad",
    )
    sqqq = Position(
        symbol="SQQQ", qty=100, avg_entry=100.0, current_price=100.0,
        market_value=10000.0, unrealized_pnl=0.0, sector="Broad",
    )

    total_value = 200000.0
    weights = PortfolioConstructor._current_weights(
        [spy, sds, sqqq], total_value=total_value,
    )

    # SPY: market_value 50000, gross_mul 1.0 → 50000/200000 * 100 = 25%
    assert abs(weights["SPY"] - 25.0) < 1e-6
    # SDS: market_value 10000, gross_mul 2.0 → 10000 * 2 / 200000 * 100 = 10%
    assert abs(weights["SDS"] - 10.0) < 1e-6
    # SQQQ: market_value 10000, gross_mul 3.0 → 10000 * 3 / 200000 * 100 = 15%
    assert abs(weights["SQQQ"] - 15.0) < 1e-6


def test_current_weights_zero_or_negative_total_value_returns_empty():
    """Sanity: NaN / 0 / negative total_value still short-circuits to
    empty dict. The fix didn't change this guardrail."""
    from src.portfolio_constructor import PortfolioConstructor
    pos = Position(
        symbol="SPY", qty=100, avg_entry=500.0, current_price=500.0,
        market_value=50000.0, unrealized_pnl=0.0, sector="Broad",
    )
    assert PortfolioConstructor._current_weights([pos], total_value=0) == {}
    assert PortfolioConstructor._current_weights([pos], total_value=-100) == {}
