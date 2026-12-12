"""Regression tests for the 2026-12 agent-cost audit group:

- #16 per-agent Anthropic effort (llm.<agent>_effort > env > high)
- #39 tech bar lines formatted (no raw float32→float64 noise)
- #18 news key_state_tracker bounded (placeholder carry-forward, clip, key cap)
- #9  earnings prior analysis passed as a structured extract, not a 5000-char slice
- #17 earnings user message carries today's ET date
- #35 Anthropic cache read/write tokens split out, priced per tier, logged
"""
import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.agents.base import AgentResult, BaseAgent


class _Agent(BaseAgent):
    @property
    def name(self) -> str:
        return "test_agent"

    @property
    def system_prompt(self) -> str:
        return "You are a test agent."

    def build_user_message(self, **kwargs) -> str:
        return "x"


def _anthropic_response(in_tok=100, out_tok=50, write=0, read=0):
    r = MagicMock()
    r.content = [MagicMock(text='{"result": "ok"}')]
    r.usage = SimpleNamespace(
        input_tokens=in_tok, output_tokens=out_tok,
        cache_creation_input_tokens=write, cache_read_input_tokens=read,
    )
    r.stop_reason = "end_turn"
    return r


@pytest.fixture
def anthropic_client():
    with patch("anthropic.Anthropic") as mock_cls:
        client = MagicMock()
        client.messages.create.return_value = _anthropic_response()
        mock_cls.return_value = client
        yield client


# ─────────────────────────── #16 per-agent effort ───────────────────────────

def test_agent_effort_override_beats_env(anthropic_client, monkeypatch):
    monkeypatch.setenv("QUANT_AGENT_ANTHROPIC_EFFORT", "high")
    agent = _Agent(api_key="k", model="claude-opus-5-5", max_tokens=64, effort="medium")
    agent.run()
    assert anthropic_client.messages.create.call_args.kwargs["output_config"] == {
        "effort": "medium"}


def test_agent_without_effort_uses_env_then_high(anthropic_client, monkeypatch):
    agent = _Agent(api_key="k", model="claude-opus-5-5", max_tokens=64)
    monkeypatch.delenv("QUANT_AGENT_ANTHROPIC_EFFORT", raising=False)
    agent.run()
    assert anthropic_client.messages.create.call_args.kwargs["output_config"] == {
        "effort": "high"}
    monkeypatch.setenv("QUANT_AGENT_ANTHROPIC_EFFORT", "low")
    agent.run()
    assert anthropic_client.messages.create.call_args.kwargs["output_config"] == {
        "effort": "low"}


def test_agent_invalid_effort_override_falls_back(anthropic_client, monkeypatch):
    monkeypatch.delenv("QUANT_AGENT_ANTHROPIC_EFFORT", raising=False)
    agent = _Agent(api_key="k", model="claude-opus-5-5", max_tokens=64, effort="turbo")
    agent.run()
    assert anthropic_client.messages.create.call_args.kwargs["output_config"] == {
        "effort": "high"}


def test_llm_config_effort_validation_and_lookup():
    from src.config import LLMConfig
    cfg = LLMConfig(max_tokens=4096, tech_analyst_effort="Medium")
    assert cfg.get_effort("tech_analyst") == "medium"
    assert cfg.get_effort("portfolio_manager") is None
    assert cfg.get_effort("no_such_agent") is None
    with pytest.raises(ValueError):
        LLMConfig(max_tokens=4096, tech_analyst_effort="turbo")


def _load_real_config(monkeypatch):
    from src.config import load_config
    real = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    for k, v in {"ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "o", "FRED_API_KEY": "f",
                 "ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s",
                 "DEEPSEEK_API_KEY": ""}.items():
        monkeypatch.setenv(k, v)
    return load_config(real)


def test_settings_yaml_sets_tech_effort_medium_only(monkeypatch):
    cfg = _load_real_config(monkeypatch)
    assert cfg.llm.get_effort("tech_analyst") == "medium"
    for agent in ("news_analyst", "macro_analyst", "earnings_analyst",
                  "portfolio_manager", "risk_manager", "position_reviewer",
                  "evening_analyst", "meta_reflector"):
        assert cfg.llm.get_effort(agent) is None, agent


def test_pipeline_passes_per_agent_effort(monkeypatch, tmp_path):
    cfg = _load_real_config(monkeypatch)
    cfg.storage.db_path = str(tmp_path / "t.db")
    monkeypatch.chdir(tmp_path)
    names = ["TechAnalystAgent", "PortfolioManagerAgent", "RiskManagerAgent",
             "PositionReviewerAgent", "EveningAnalystAgent", "NewsAnalystAgent",
             "MacroAnalystAgent", "EarningsAnalystAgent", "MetaReflectorAgent",
             "AlpacaBroker", "MarketDataProvider", "MacroDataProvider"]
    patches = {n: patch(f"src.pipeline.{n}") for n in names}
    mocks = {n: p.start() for n, p in patches.items()}
    try:
        from src.pipeline import TradingPipeline
        TradingPipeline(cfg)
    finally:
        for p in patches.values():
            p.stop()
    assert mocks["TechAnalystAgent"].call_args.kwargs["effort"] == "medium"
    assert mocks["PortfolioManagerAgent"].call_args.kwargs["effort"] is None
    assert mocks["RiskManagerAgent"].call_args.kwargs["effort"] is None


def test_replay_build_agent_uses_configured_effort(monkeypatch):
    import importlib.util
    cfg = _load_real_config(monkeypatch)
    spec = importlib.util.spec_from_file_location(
        "replay_decision_script",
        Path(__file__).resolve().parent.parent / "scripts" / "replay_decision.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with patch("anthropic.Anthropic"), patch("openai.OpenAI"):
        agent = mod.build_agent("portfolio_manager", cfg)
    assert agent.effort is None
    cfg.llm.portfolio_manager_effort = "medium"
    with patch("anthropic.Anthropic"), patch("openai.OpenAI"):
        agent = mod.build_agent("portfolio_manager", cfg)
    assert agent.effort == "medium"


# ─────────────────────────── #39 tech bar format ────────────────────────────

def test_tech_bar_lines_are_rounded_and_volume_compact():
    from src.agents.tech_analyst import TechAnalystAgent, _fmt_price, _fmt_volume
    from src.models import OHLCV, TechnicalIndicators
    bars = [OHLCV(date=date(2026, 12, 11), open=753.97998046875, high=763.0399780273438,
                  low=750.1300048828125, close=760.0700073242188, volume=12_345_678)]
    ind = TechnicalIndicators(
        symbol="X", ma_20=1.0, ma_50=1.0, ma_200=1.0, rsi_14=50.0, macd=0.0,
        macd_signal=0.0, macd_hist=0.0, bb_upper=1.0, bb_middle=1.0, bb_lower=1.0,
        atr_14=1.0, volume_change_pct=0.0,
    )
    with patch("anthropic.Anthropic"):
        agent = TechAnalystAgent(api_key="k", model="claude-opus-5-5")
    msg = agent.build_user_message(symbols_data=[{"symbol": "X", "bars": bars, "indicators": ind}])
    assert "2026-12-11: O=753.98 H=763.04 L=750.13 C=760.07 V=12.35M" in msg
    assert "Current close: 760.07" in msg
    assert "753.97998" not in msg
    assert _fmt_price(0.123456) == "0.1235"
    assert _fmt_volume(845_000) == "845.0K"
    assert _fmt_volume(2_500_000_000) == "2.50B"
    assert _fmt_volume(950) == "950"


# ─────────────────────── #35 cache-tier cost accounting ─────────────────────

def test_estimate_cost_prices_cache_tiers(monkeypatch):
    from src import cost_table
    monkeypatch.setitem(cost_table.PRICING, "claude-test-cache",
                        {"input": 4.0, "output": 20.0, "cache_write": 5.0, "cache_read": 0.2})
    # 10k total prompt = 1k uncached + 2k write + 7k read; 1k output.
    cost = cost_table.estimate_cost("claude-test-cache", 10_000, 1_000,
                                    cache_write_tokens=2_000, cache_read_tokens=7_000)
    expected = (1_000 * 4.0 + 2_000 * 5.0 + 7_000 * 0.2 + 1_000 * 20.0) / 1e6
    assert cost == pytest.approx(expected)
    # No cache split → identical to the old flat formula.
    assert cost_table.estimate_cost("claude-test-cache", 10_000, 1_000) == pytest.approx(
        (10_000 * 4.0 + 1_000 * 20.0) / 1e6)


def test_estimate_cost_without_cache_rates_uses_input_rate(monkeypatch):
    """Pinned DeepSeek / hardcoded fallback rows have no cache tiers: every
    input token keeps the plain input rate."""
    from src import cost_table
    assert "cache_read" not in cost_table.PRICING["deepseek-v4-flash"]
    flat = cost_table.estimate_cost("deepseek-v4-flash", 10_000, 1_000)
    split = cost_table.estimate_cost("deepseek-v4-flash", 10_000, 1_000,
                                     cache_write_tokens=2_000, cache_read_tokens=7_000)
    assert flat == pytest.approx((10_000 * 0.14 + 1_000 * 0.28) / 1e6)
    assert split == pytest.approx(flat)


def test_litellm_cache_rates_ingested_but_pinned_rows_untouched(monkeypatch):
    from src import cost_table
    monkeypatch.setattr(cost_table, "PRICING", dict(cost_table.PRICING))
    data = {
        "claude-opus-4-7": {
            "input_cost_per_token": 5e-6, "output_cost_per_token": 25e-6,
            "cache_creation_input_token_cost": 6.25e-6,
            "cache_read_input_token_cost": 5e-7,
        },
        "deepseek-v4-flash": {
            "input_cost_per_token": 9e-6, "output_cost_per_token": 9e-6,
            "cache_read_input_token_cost": 1e-9,
        },
    }
    cost_table._apply_litellm_data(data)
    row = cost_table.PRICING["claude-opus-4-7"]
    assert row["cache_write"] == pytest.approx(6.25)
    assert row["cache_read"] == pytest.approx(0.5)
    assert cost_table.PRICING["deepseek-v4-flash"] == {"input": 0.14, "output": 0.28}
    # On-demand resolution path carries the tiers too.
    rates = cost_table._rates_from_entry(data["claude-opus-4-7"])
    assert rates["cache_read"] == pytest.approx(0.5)
    # Malformed / non-positive tiers are simply absent.
    bad = cost_table._rates_from_entry({
        "input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6,
        "cache_read_input_token_cost": True, "cache_creation_input_token_cost": 0,
    })
    assert "cache_read" not in bad and "cache_write" not in bad


def test_run_reports_cache_tokens_and_tier_cost(anthropic_client, monkeypatch):
    from src import cost_table
    monkeypatch.setitem(cost_table.PRICING, "claude-opus-4-7",
                        {"input": 10.0, "output": 50.0, "cache_write": 12.5, "cache_read": 1.0})
    anthropic_client.messages.create.return_value = _anthropic_response(
        in_tok=1_000, out_tok=200, write=500, read=3_000)
    result = _Agent(api_key="k", model="claude-opus-4-7", max_tokens=64).run()
    assert result.input_tokens == 4_500
    assert result.cache_write_tokens == 500
    assert result.cache_read_tokens == 3_000
    expected = (1_000 * 10.0 + 500 * 12.5 + 3_000 * 1.0 + 200 * 50.0) / 1e6
    assert result.cost_usd == pytest.approx(expected)


def test_openai_failover_result_has_zero_cache_tokens(monkeypatch):
    """Non-Anthropic providers carry no cache split — the 4-tuple path still
    unpacks and reports 0/0."""
    from src.agents.base import _unpack_call
    assert _unpack_call(("t", 1, 2, "stop")) == ("t", 1, 2, "stop", 0, 0)
    assert _unpack_call(("t", 1, 2, "stop", 3, 4)) == ("t", 1, 2, "stop", 3, 4)


def test_agent_logs_cache_columns_migrated_and_written(tmp_path):
    import sqlite3
    from src.storage.db import Database
    path = tmp_path / "old.db"
    # Pre-upgrade agent_logs without the cache columns.
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE agent_logs (id INTEGER PRIMARY KEY AUTOINCREMENT,
        agent_name TEXT NOT NULL, run_id TEXT NOT NULL, input_summary TEXT,
        output_summary TEXT, full_response TEXT, model TEXT, tokens_used INTEGER,
        timestamp TEXT NOT NULL DEFAULT (datetime('now')))""")
    conn.commit()
    conn.close()
    db = Database(str(path))
    db.initialize()
    cols = {r[1] for r in db.conn.execute("PRAGMA table_info(agent_logs)")}
    assert {"cache_write_tokens", "cache_read_tokens"} <= cols
    db.insert_agent_log("a", "run-1", "", "", "", "m", 10, input_tokens=8,
                        output_tokens=2, cost_usd=0.1,
                        cache_write_tokens=3, cache_read_tokens=4)
    db.insert_agent_log("b", "run-1", "", "", "", "m", 10,
                        cache_write_tokens=MagicMock(), cache_read_tokens=True)
    rows = db.conn.execute(
        "SELECT agent_name, cache_write_tokens, cache_read_tokens FROM agent_logs "
        "ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [("a", 3, 4), ("b", None, None)]


def test_tech_chunk_merge_sums_cache_tokens():
    from src.agents.tech_analyst import TechAnalystAgent
    with patch("anthropic.Anthropic"):
        agent = TechAnalystAgent(api_key="k", model="claude-opus-5-5")

    def fake_chunk(chunk, *a, **k):
        return {}, AgentResult(raw_text="[]", tokens_used=10, model="claude-opus-5-5",
                               input_tokens=8, output_tokens=2, cost_usd=0.01,
                               cache_write_tokens=100, cache_read_tokens=1000)

    data = [{"symbol": f"S{i}", "bars": [], "indicators": None} for i in range(60)]
    with patch.object(agent, "_analyze_chunk", side_effect=fake_chunk):
        _, merged = agent.analyze_batch(data)
    n_chunks = 3  # 60 symbols / 25 per chunk
    assert merged.cache_write_tokens == 100 * n_chunks
    assert merged.cache_read_tokens == 1000 * n_chunks
    assert merged.input_tokens == 8 * n_chunks


# ─────────────────────── #18 news key_state_tracker bounds ──────────────────

def _narrative(tracker: dict) -> dict:
    return {"last_updated": "2026-12-11", "era_themes": ["AI capex"],
            "current_regime": "Risk-on backdrop", "key_state_tracker": tracker}


def test_tracker_placeholder_keeps_previous_state(tmp_path):
    from src.data.news_store import NewsStore
    store = NewsStore(data_dir=str(tmp_path))
    store.save_macro_narrative(_narrative({
        "fed_policy": "Easing — two cuts priced for 2027",
        "election_seasonality": "Midterm-year seasonality weak into Q4",
    }))
    saved = store.save_macro_narrative(_narrative({
        "fed_policy": "Unchanged.",
        "election_seasonality": "Carried from prior session",
        "new_key": "Unchanged.",
    }))
    t = saved["key_state_tracker"]
    assert t["fed_policy"] == "Easing — two cuts priced for 2027"
    assert t["election_seasonality"] == "Midterm-year seasonality weak into Q4"
    # No previous value to restore → kept as written.
    assert t["new_key"] == "Unchanged."
    on_disk = json.loads((tmp_path / "macro_narrative.json").read_text())
    assert on_disk["key_state_tracker"] == t


def test_tracker_marker_followed_by_new_state_keeps_new_value(tmp_path):
    """Review fix: 'Unchanged. <new info>' is new state, not a placeholder —
    the old prefix guard replaced it with stale (even reversed) text."""
    from src.data.news_store import NewsStore
    store = NewsStore(data_dir=str(tmp_path))
    store.save_macro_narrative(_narrative({
        "ai_data_center_cooling": "Unchanged. VRT bearish, medium.",
        "election_seasonality": "Unchanged.",
        "uk_growth": "UK growth robust",
    }))
    saved = store.save_macro_narrative(_narrative({
        "ai_data_center_cooling": "Unchanged thesis, but VRT now bullish after Q3 beat and raised guide.",
        "election_seasonality": "Unchanged. Post-midterm Q4 seasonality historically strong; SPY +6% avg Nov-Jan.",
        "uk_growth": "Unchanged. The UK economy stalled in October.",
    }))
    t = saved["key_state_tracker"]
    assert t["ai_data_center_cooling"] == (
        "Unchanged thesis, but VRT now bullish after Q3 beat and raised guide.")
    # Leading 'Unchanged.' marker stripped; the restated state is stored.
    assert t["election_seasonality"] == (
        "Post-midterm Q4 seasonality historically strong; SPY +6% avg Nov-Jan.")
    assert t["uk_growth"] == "The UK economy stalled in October."


def test_tracker_bare_placeholder_never_restores_bare_old_placeholder(tmp_path):
    from src.data.news_store import NewsStore
    store = NewsStore(data_dir=str(tmp_path))
    store.save_macro_narrative(_narrative({"a": "Unchanged.", "b": "Unchanged."}))
    saved = store.save_macro_narrative(_narrative({
        "a": "Fed on hold; one cut priced for March",
        "b": "Carried forward.",
    }))
    t = saved["key_state_tracker"]
    assert t["a"] == "Fed on hold; one cut priced for March"
    assert t["b"] == "Carried forward."


def test_tracker_carried_interest_is_not_a_placeholder(tmp_path):
    from src.data.news_store import NewsStore
    store = NewsStore(data_dir=str(tmp_path))
    store.save_macro_narrative(_narrative({"tax": "Reconciliation bill stalled"}))
    saved = store.save_macro_narrative(_narrative({
        "tax": "Carried-interest closure in reconciliation bill; KKR/BX bearish",
    }))
    assert saved["key_state_tracker"]["tax"] == (
        "Carried-interest closure in reconciliation bill; KKR/BX bearish")


@pytest.mark.parametrize("value,expected", [
    ("Unchanged.", True),
    ("**Unchanged**", True),
    ("Carried from prior session", True),
    ("Carried forward.", True),
    ("Same as before — no change", True),
    ("Unchanged, low.", True),
    ("Unchanged. Stressed.", False),
    ("Unchanged. MATCH Act path slowed.", False),
    ("Carried interest", False),
    ("Carried-interest closure in reconciliation bill", False),
    ("Fed on hold", False),
])
def test_is_placeholder_only_for_bare_markers(value, expected):
    from src.data.news_store import _is_placeholder
    assert _is_placeholder(value) is expected


def test_tracker_values_clipped(tmp_path):
    from src.data.news_store import NewsStore, TRACKER_MAX_VALUE_CHARS
    store = NewsStore(data_dir=str(tmp_path))
    saved = store.save_macro_narrative(_narrative({"calendar": "x" * 1000}))
    val = saved["key_state_tracker"]["calendar"]
    assert len(val) == TRACKER_MAX_VALUE_CHARS
    assert val.endswith("…")


def test_tracker_key_cap_keeps_most_recently_changed(tmp_path, monkeypatch):
    import src.data.news_store as ns
    store = ns.NewsStore(data_dir=str(tmp_path))
    day1 = date(2026, 12, 1)
    monkeypatch.setattr(ns, "et_today", lambda: day1)
    old = {f"old_{i}": f"state {i}" for i in range(ns.TRACKER_MAX_KEYS)}
    store.save_macro_narrative(_narrative(old))
    sidecar = json.loads((tmp_path / "key_state_tracker_changed.json").read_text())
    assert set(sidecar) == set(old) and set(sidecar.values()) == {str(day1)}

    # Next day: 5 brand-new keys + 2 old keys restated with new text.
    monkeypatch.setattr(ns, "et_today", lambda: day1 + timedelta(days=1))
    tracker = dict(old)
    tracker["old_3"] = "state 3 — now escalating"
    tracker["old_7"] = "state 7 — resolved soon"
    tracker.update({f"new_{i}": f"fresh {i}" for i in range(5)})
    saved = store.save_macro_narrative(_narrative(tracker))
    keys = set(saved["key_state_tracker"])
    assert len(keys) == ns.TRACKER_MAX_KEYS
    assert {f"new_{i}" for i in range(5)} <= keys
    assert {"old_3", "old_7"} <= keys
    # The 5 dropped keys are unchanged ones — the LAST in the model's order.
    dropped = set(tracker) - keys
    assert dropped == {f"old_{i}" for i in range(25, 30)}
    sidecar = json.loads((tmp_path / "key_state_tracker_changed.json").read_text())
    assert set(sidecar) == keys
    assert sidecar["old_3"] == str(day1 + timedelta(days=1))
    assert sidecar["old_0"] == str(day1)


def test_tracker_sidecar_not_pruned_as_dated_backup(tmp_path):
    from src.data.news_store import NewsStore
    store = NewsStore(data_dir=str(tmp_path))
    store.save_macro_narrative(_narrative({"a": "b"}))
    store.prune(keep_days=0)
    assert (tmp_path / "key_state_tracker_changed.json").exists()


def test_news_prompt_forbids_placeholders_and_caps_tracker():
    prompt = (Path(__file__).resolve().parent.parent / "config" / "prompts"
              / "news_analyst.md").read_text()
    assert "Never write \"Unchanged\" or \"Carried\"" in prompt
    assert "At most ~25 situations" in prompt
    # The evidence rule must not forbid the pruning the cap requires.
    assert "Only add/remove/modify entries" not in prompt
    assert "Pruning resolved, stale or merged entries" in prompt
    assert "300 characters" in prompt
    assert "step by step" not in prompt.lower()


# ─────────────────── #9 / #17 earnings prior + today line ───────────────────

def _big_prior_markdown(symbol="AAPL", filing_date="2025-12-15") -> str:
    analysis = {
        "symbol": symbol, "form_type": "10-Q", "filing_date": filing_date,
        "revenue": {"total": "$9.0 billion", "yoy_growth": "+4%",
                    "segments": [{"name": f"Seg{i}", "revenue": "r" * 300} for i in range(10)]},
        "profitability": {"gross_margin": "44%", "operating_margin": "19%",
                          "net_income": "$1.8B", "eps": "$0.90"},
        "cash_flow": {"operating_cf": "c" * 1500, "free_cf": "f", "capex": "x"},
        "balance_sheet": {"cash_and_equivalents": "b" * 1500, "total_debt": "d",
                          "assessment": "a" * 1000},
        "management_highlights": ["h" * 800] * 3,
        "guidance": "Mid-single-digit growth guided for FY26",
        "strategic_direction": {
            "key_initiatives": ["PRIOR_INITIATIVE_SOVEREIGN_CLOUD", "PRIOR_INITIATIVE_EDGE_AI"],
            "capital_allocation": "$90B buyback authorization",
            "competitive_positioning": "Share leader in premium devices",
        },
        "risk_flags": {"strategic_risks": ["PRIOR_RISK_CHINA_EXPOSURE"],
                       "operational_risks": ["Supply chain concentration"]},
        "strategy_consistency": "PRIOR_CONSISTENCY_NOTE on track",
        "investment_implications": {
            "sentiment": "bullish", "conviction": "medium",
            "reasoning_chain": {k: "REASONING_CHAIN_TEXT " * 60 for k in (
                "fundamental_quality", "growth_trajectory", "strategic_risks",
                "management_execution", "valuation_context")},
            "key_thesis": "PRIOR_KEY_THESIS", "bull_case": "b", "bear_case": "b",
        },
        "data_quality": "q" * 500,
    }
    header = (f"# {symbol} 10-Q Analysis ({filing_date})\n\n" + "Filing source: x\n\n"
              + "## Investment Implications\n\n- Thesis: " + "t" * 600 + "\n\n")
    return header + f"## Full Analysis\n\n```json\n{json.dumps(analysis, indent=2)}\n```\n"


@pytest.fixture
def earnings_setup(tmp_path):
    from src.agents.earnings_analyst import EarningsAnalystAgent
    from src.data.earnings import EarningsReport
    sym_dir = tmp_path / "AAPL"
    sym_dir.mkdir()
    report = EarningsReport(
        symbol="AAPL", form_type="10-Q", filing_date="2026-03-15",
        filing_path=str(tmp_path / "10-Q.html"),
        analysis_path=str(sym_dir / "analysis_10-Q_2026-03-15.md"),
        text_excerpt="Revenue was $10.0 billion.", is_new=True,
    )
    with patch("anthropic.Anthropic"):
        agent = EarningsAnalystAgent(api_key="k", model="claude-opus-5-5")
    return agent, report, sym_dir


def _captured_prior(agent, report):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        captured["message"] = agent.build_user_message(**kwargs)
        return AgentResult(raw_text="not json", tokens_used=0, model="m")

    with patch.object(agent, "run", side_effect=fake_run):
        agent._analyze_new(report)
    return captured


def test_structured_prior_reaches_user_message_from_large_file(earnings_setup):
    agent, report, sym_dir = earnings_setup
    md = _big_prior_markdown()
    assert len(md) > 15_000
    # Old behavior: the 5000-char slice lost strategic_direction entirely.
    assert "PRIOR_INITIATIVE_SOVEREIGN_CLOUD" not in md[:5000]
    (sym_dir / "analysis_10-Q_2025-12-15.md").write_text(md)
    captured = _captured_prior(agent, report)
    msg = captured["message"]
    for needle in ("PRIOR_INITIATIVE_SOVEREIGN_CLOUD", "PRIOR_INITIATIVE_EDGE_AI",
                   "PRIOR_RISK_CHINA_EXPOSURE", "PRIOR_CONSISTENCY_NOTE",
                   "PRIOR_KEY_THESIS", "Mid-single-digit growth guided",
                   "$9.0 billion", "2025-12-15"):
        assert needle in msg, needle
    assert "REASONING_CHAIN_TEXT" not in msg
    assert "Seg3" not in msg  # segments dropped
    assert len(captured["prior_analysis"]) <= 8_400


def test_structured_prior_clips_long_strings_not_structure():
    from src.agents.earnings_analyst import _structured_prior
    md = _big_prior_markdown().replace(
        "$90B buyback authorization", "Z" * 20_000)
    out = _structured_prior(md)
    assert len(out) <= 8_000
    parsed = json.loads(out)
    assert parsed["strategic_direction"]["key_initiatives"][0] == "PRIOR_INITIATIVE_SOVEREIGN_CLOUD"
    assert parsed["strategic_direction"]["capital_allocation"].endswith("…")


def test_structured_prior_clips_other_fields_before_strategic_direction():
    """Review fix: an oversized prior must be trimmed from the bulky fields
    (bull/bear text, profitability prose, risk_flags) — strategic_direction,
    the field step 9 compares against, comes through intact."""
    from src.agents.earnings_analyst import _structured_prior, _JSON_BLOCK_RE
    md = _big_prior_markdown()
    full = json.loads(_JSON_BLOCK_RE.search(md).group(1))
    full["strategic_direction"]["competitive_positioning"] = "P" * 1200
    full["investment_implications"]["bull_case"] = "B" * 4000
    full["investment_implications"]["bear_case"] = "R" * 4000
    full["profitability"]["commentary"] = "M" * 3000
    full["risk_flags"]["operational_risks"] = ["O" * 2000]
    md = md[:md.index("```json")] + f"```json\n{json.dumps(full, indent=2)}\n```\n"
    out = _structured_prior(md)
    assert len(out) <= 8_000
    parsed = json.loads(out)
    assert parsed["strategic_direction"] == full["strategic_direction"]
    assert parsed["investment_implications"]["bull_case"].endswith("…")
    assert list(parsed) == [k for k in (
        "form_type", "filing_date", "revenue", "profitability", "guidance",
        "strategic_direction", "risk_flags", "strategy_consistency",
        "investment_implications") if k in parsed]


def test_prior_falls_back_to_raw_slice_when_unparseable(earnings_setup):
    agent, report, sym_dir = earnings_setup
    raw = "# AAPL legacy analysis\n" + "legacy text " * 1000
    (sym_dir / "analysis_10-Q_2025-12-15.md").write_text(raw)
    captured = _captured_prior(agent, report)
    assert captured["prior_analysis"] == raw[:5000]


def test_earnings_user_message_has_today_et(earnings_setup, monkeypatch):
    import src.agents.earnings_analyst as ea
    agent, report, _ = earnings_setup
    monkeypatch.setattr(ea, "et_today", lambda: date(2026, 12, 13))
    msg = agent.build_user_message(symbol="AAPL", form_type="10-Q",
                                   filing_date="2026-11-01", filing_text="t")
    assert msg.startswith("## Today (ET): 2026-12-13\n")


def test_run_news_update_hands_guarded_tracker_to_every_consumer(tmp_path):
    """PM reads the in-memory report and the dated full_report.json; both must
    see the bounded tracker, not the raw 'Unchanged.' placeholders."""
    from src.data.news_store import NewsStore
    from src.models import NewsIntelligenceReport
    from src.pipeline import TradingPipeline

    store = NewsStore(data_dir=str(tmp_path))
    store.save_macro_narrative(_narrative({"fed_policy": "Easing — two cuts priced"}))
    report = NewsIntelligenceReport(
        macro_narrative=_narrative({"fed_policy": "Unchanged.", "oil": "x" * 900}),
        pm_briefing="b", market_sentiment="neutral", confidence="low",
    )
    pipe = TradingPipeline.__new__(TradingPipeline)
    pipe.news_store = store
    pipe.news_provider = MagicMock()
    pipe.news_provider.fetch_news.return_value = []
    pipe.news_provider.format_for_prompt.return_value = ""
    pipe.news_provider.tag_symbol_mentions.return_value = {}
    pipe.news_analyst = MagicMock()
    pipe.news_analyst.analyze.return_value = (
        report, AgentResult(raw_text="{}", tokens_used=1, model="m"))
    pipe.config = MagicMock()
    pipe.config.trading.universe = ["SPY"]
    pipe.db = MagicMock()

    out = pipe._run_news_update("run-x", session="morning")
    tracker = out.macro_narrative.key_state_tracker
    assert tracker["fed_policy"] == "Easing — two cuts priced"
    assert len(tracker["oil"]) == 400
    saved = store.load_daily_report("morning")
    assert saved["macro_narrative"]["key_state_tracker"] == tracker
    kwargs = pipe.db.insert_agent_log.call_args.kwargs
    assert kwargs["cache_write_tokens"] == 0 and kwargs["cache_read_tokens"] == 0


def test_run_news_update_keeps_daily_report_when_narrative_save_fails(tmp_path):
    """Review fix: a failed narrative save must not drop the session's daily
    report (PM's whole intel input) — continue with the unguarded tracker."""
    from src.data.news_store import NewsStore
    from src.models import NewsIntelligenceReport
    from src.pipeline import TradingPipeline

    store = NewsStore(data_dir=str(tmp_path))
    report = NewsIntelligenceReport(
        macro_narrative=_narrative({"fed_policy": "Easing — two cuts priced"}),
        pm_briefing="b", market_sentiment="neutral", confidence="low",
    )
    pipe = TradingPipeline.__new__(TradingPipeline)
    pipe.news_store = store
    pipe.news_provider = MagicMock()
    pipe.news_provider.fetch_news.return_value = []
    pipe.news_provider.format_for_prompt.return_value = ""
    pipe.news_provider.tag_symbol_mentions.return_value = {}
    pipe.news_analyst = MagicMock()
    pipe.news_analyst.analyze.return_value = (
        report, AgentResult(raw_text="{}", tokens_used=1, model="m"))
    pipe.config = MagicMock()
    pipe.config.trading.universe = ["SPY"]
    pipe.db = MagicMock()

    with patch.object(store, "save_macro_narrative", side_effect=OSError("disk full")):
        out = pipe._run_news_update("run-x", session="morning")
    assert out is report
    saved = store.load_daily_report("morning")
    assert saved is not None
    assert saved["macro_narrative"]["key_state_tracker"] == {
        "fed_policy": "Easing — two cuts priced"}
    pipe.db.insert_agent_log.assert_called_once()
