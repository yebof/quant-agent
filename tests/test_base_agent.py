import pytest
import json
from unittest.mock import patch, MagicMock
from src.agents.base import BaseAgent


class ConcreteAgent(BaseAgent):
    """Test subclass of BaseAgent."""
    @property
    def name(self) -> str:
        return "test_agent"

    @property
    def system_prompt(self) -> str:
        return "You are a test agent."

    def build_user_message(self, **kwargs) -> str:
        return f"Analyze: {kwargs.get('data', 'nothing')}"


@pytest.fixture
def mock_anthropic():
    with patch("anthropic.Anthropic") as mock_cls:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='{"result": "bullish"}')]
        mock_response.usage.input_tokens = 100
        mock_response.usage.output_tokens = 50
        mock_client.messages.create.return_value = mock_response
        mock_cls.return_value = mock_client
        yield mock_client


def test_agent_call(mock_anthropic):
    agent = ConcreteAgent(api_key="test-key", model="claude-sonnet-4-6-20250514", max_tokens=1024)
    result = agent.run(data="SPY price data")
    assert result.raw_text == '{"result": "bullish"}'
    assert result.tokens_used == 150


def test_agent_call_with_json_parse(mock_anthropic):
    agent = ConcreteAgent(api_key="test-key", model="claude-sonnet-4-6-20250514", max_tokens=1024)
    result = agent.run(data="SPY price data")
    parsed = result.parse_json()
    assert parsed["result"] == "bullish"


def test_agent_call_bad_json(mock_anthropic):
    mock_anthropic.messages.create.return_value.content = [MagicMock(text="not json")]
    agent = ConcreteAgent(api_key="test-key", model="claude-sonnet-4-6-20250514", max_tokens=1024)
    result = agent.run(data="test")
    assert result.parse_json() is None


def test_agent_records_model(mock_anthropic):
    agent = ConcreteAgent(api_key="test-key", model="claude-sonnet-4-6-20250514", max_tokens=1024)
    result = agent.run(data="test")
    assert result.model == "claude-sonnet-4-6-20250514"


def test_agent_retries_transient_failure_and_succeeds(mock_anthropic, monkeypatch):
    """Retry budget rides through a transient provider/DNS hiccup that
    clears within a few attempts. Regression for 2026-04-23 morning:
    a ~15s DNS blackout killed tech_analyst because the old 3-attempt
    budget only covered 7s. With the new 5-attempt budget, a short
    blip where calls 1-2 fail and call 3 succeeds must be recoverable
    without tripping the pipeline's no_data fail-safe."""
    # No real sleeping during the test.
    monkeypatch.setattr("time.sleep", lambda s: None)

    calls = {"n": 0}
    good_response = MagicMock()
    good_response.content = [MagicMock(text='{"result": "ok"}')]
    good_response.usage.input_tokens = 10
    good_response.usage.output_tokens = 5

    def side_effect(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise ConnectionError("DNS temporarily unavailable")
        return good_response

    mock_anthropic.messages.create.side_effect = side_effect

    agent = ConcreteAgent(api_key="test-key", model="claude-sonnet-4-6-20250514", max_tokens=1024)
    result = agent.run(data="test")
    assert calls["n"] == 3, f"expected 3 attempts, got {calls['n']}"
    assert result.raw_text == '{"result": "ok"}'


def test_agent_retry_budget_is_seven_attempts_by_default(mock_anthropic, monkeypatch):
    """When every attempt fails, the agent gives up after the full
    7-attempt budget. Bumped from 5 after 2026-04-28+29 RM-stage
    network failures where 5 retries clustered inside ~30s outage
    windows; 7 retries with jitter widen total window to ~140s
    worst case, comfortably surviving observed DNS/OpenAI outages."""
    monkeypatch.setattr("time.sleep", lambda s: None)

    calls = {"n": 0}

    def always_fail(*args, **kwargs):
        calls["n"] += 1
        raise ConnectionError("network is down")

    mock_anthropic.messages.create.side_effect = always_fail

    agent = ConcreteAgent(api_key="test-key", model="claude-sonnet-4-6-20250514", max_tokens=1024)
    with pytest.raises(ConnectionError):
        agent.run(data="test")
    assert calls["n"] == 7, f"expected 7 attempts before giving up, got {calls['n']}"


def test_agent_retry_budget_respects_env_override(mock_anthropic, monkeypatch):
    """QUANT_AGENT_MAX_RETRIES lets tests/deployments tighten or
    loosen the retry budget without touching code."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")

    calls = {"n": 0}

    def always_fail(*args, **kwargs):
        calls["n"] += 1
        raise ConnectionError("x")

    mock_anthropic.messages.create.side_effect = always_fail

    agent = ConcreteAgent(api_key="test-key", model="claude-sonnet-4-6-20250514", max_tokens=1024)
    with pytest.raises(ConnectionError):
        agent.run(data="test")
    assert calls["n"] == 2


def test_retry_backoff_exponential_floor_with_positive_jitter():
    """The backoff helper must produce values in [base, 2*base) where
    base = 2**attempt. The deterministic floor preserves exponential
    spacing (no retry can fire before its expected time) while the
    random ceiling adds spread to decorrelate retries from outage
    timing."""
    from src.agents.base import _retry_backoff_seconds

    for attempt in range(7):
        base = 2 ** attempt
        # 200 samples is enough to cover both ends of [base, 2*base)
        # without flake risk.
        for _ in range(200):
            wait = _retry_backoff_seconds(attempt)
            assert base <= wait < 2 * base, (
                f"attempt={attempt}: expected wait in [{base}, {2 * base}), "
                f"got {wait}"
            )


def test_retry_backoff_decorrelates_across_calls():
    """Two consecutive calls at the same attempt index must produce
    different waits with high probability. This is the property that
    decorrelates retry timing from outage timing — without it, every
    session running the SAME attempt at the SAME wall-clock would
    produce the same retry pattern. With ~50% jitter spread, repeated
    calls should produce distinct values."""
    from src.agents.base import _retry_backoff_seconds

    waits = {_retry_backoff_seconds(3) for _ in range(50)}
    # 50 samples in a continuous range should yield many distinct
    # values; require at least 30 to allow for some collisions but
    # rule out a constant function.
    assert len(waits) >= 30, (
        f"jitter must produce variability across calls; got "
        f"{len(waits)} unique values from 50 samples"
    )


def test_agent_retry_budget_default_constant_is_seven():
    """Pin the constant value so the next refactor can't silently
    revert to 5 (the value that failed against 30s outages)."""
    from src.agents.base import _DEFAULT_MAX_RETRIES

    assert _DEFAULT_MAX_RETRIES == 7


def test_anthropic_client_gets_explicit_http_timeout():
    """LLM clients must pin an explicit per-request HTTP timeout —
    SDK default is 600s, which leaves the morning window exposed to a
    single stalled SSE stream. Regression-guards the _LLM_HTTP_TIMEOUT
    invariant so a future refactor can't silently drop the kwarg."""
    from src.agents.base import _LLM_HTTP_TIMEOUT

    with patch("anthropic.Anthropic") as mock_cls:
        ConcreteAgent(api_key="k", model="claude-sonnet-4-6-20250514", max_tokens=1024)
        # max_retries=0: the SDK's 2 internal retries would silently triple
        # every _execute() attempt — the agent loop is the single retry owner.
        mock_cls.assert_called_once_with(api_key="k", timeout=_LLM_HTTP_TIMEOUT, max_retries=0)


def test_openai_client_gets_explicit_http_timeout():
    """Same invariant for the OpenAI path. Model prefix 'gpt-' routes
    to OpenAI (see _OPENAI_PREFIXES), and tech_analyst runs on gpt-5.4
    — that's the agent that 2026-04-23 morning failed on, so this
    branch is the load-bearing one."""
    from src.agents.base import _LLM_HTTP_TIMEOUT

    with patch("openai.OpenAI") as mock_cls:
        ConcreteAgent(api_key="k", model="gpt-5.4", max_tokens=1024)
        # base_url defaults to None (api.openai.com) unless OPENAI_BASE_URL is set
        # for relay routing — see test_openai_base_url_routes_through_relay.
        mock_cls.assert_called_once_with(api_key="k", base_url=None,
                                         timeout=_LLM_HTTP_TIMEOUT, max_retries=0)


def test_parse_json_prefers_agent_shape_over_larger_fragment():
    """When multiple JSON candidates exist, pick the one with expected keys.

    LLMs sometimes include a 'scratch' object alongside the real output. The
    scratch may be LARGER than the answer. Old behavior: pick largest →
    wrong dict. New behavior: pick the one that looks like an agent output.
    """
    from src.agents.base import AgentResult

    raw = (
        "Here's my thinking first:\n"
        '{"placeholder": "x", "note": "this is a very very very long helper fragment that is bigger than the real output and should NOT be picked by the parser because it does not carry any expected agent keys"}\n\n'
        "Now the real answer:\n"
        '{"decisions": [{"action": "BUY", "symbol": "NVDA"}], "portfolio_view": "bullish"}'
    )
    result = AgentResult(raw_text=raw, tokens_used=0, model="test")
    parsed = result.parse_json()
    assert isinstance(parsed, dict)
    assert "decisions" in parsed
    # The placeholder fragment must NOT win
    assert "placeholder" not in parsed


def test_parse_json_full_text_still_wins_when_clean():
    """Clean full-text JSON parses directly — no candidate search triggered."""
    from src.agents.base import AgentResult

    result = AgentResult(
        raw_text='{"decisions": [], "portfolio_view": "flat"}',
        tokens_used=0, model="test",
    )
    parsed = result.parse_json()
    assert parsed == {"decisions": [], "portfolio_view": "flat"}


def test_parse_json_falls_back_to_largest_when_no_shape_match():
    """When no candidate has expected agent keys, fall back to largest."""
    from src.agents.base import AgentResult

    raw = '{"a": 1} {"b": 2, "c": 3, "d": 4}'
    result = AgentResult(raw_text=raw, tokens_used=0, model="test")
    parsed = result.parse_json()
    # Second object has more keys/larger
    assert parsed == {"b": 2, "c": 3, "d": 4}


def test_parse_json_prefers_later_agent_shaped_correction_over_larger_draft():
    """Earlier drafts should not beat later corrections once both look valid."""
    from src.agents.base import AgentResult

    raw = (
        'Draft:\n'
        '{"approved": true, "reasoning": "this is a much longer draft explanation that should not outrank the corrected answer just because it is larger"}\n'
        'Final:\n'
        '{"approved": false}'
    )
    result = AgentResult(raw_text=raw, tokens_used=0, model="test")
    parsed = result.parse_json()

    assert parsed == {"approved": False}


# === Cost tracking edge cases (R7 self-audit) ===

def test_run_records_cost_for_known_model(monkeypatch):
    """Happy path: tokens land, model is in PRICING, AgentResult carries cost.

    Uses a test-fixture PRICING (input=$10/M, output=$50/M) instead of
    the live PRICING dict. Reading PRICING for BOTH `expected` and
    `actual` is tautological — a regression that wiped PRICING to
    {"input": 0, "output": 0} would pass (both sides agree on $0).
    Pinned fixture rates force a real math check.
    """
    # monkeypatch auto-reverts the PRICING entry at test exit.
    from src import cost_table
    monkeypatch.setitem(
        cost_table.PRICING, "claude-opus-4-7",
        {"input": 10.0, "output": 50.0},
    )

    with patch("anthropic.Anthropic") as mock_cls:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='{"x": 1}')]
        mock_response.usage.input_tokens = 100
        mock_response.usage.output_tokens = 50
        mock_response.usage.cache_creation_input_tokens = 0
        mock_response.usage.cache_read_input_tokens = 0
        mock_client.messages.create.return_value = mock_response
        mock_cls.return_value = mock_client

        agent = ConcreteAgent(api_key="t", model="claude-opus-4-7", max_tokens=128)
        result = agent.run(data="x")
        # 100 × $10/M + 50 × $50/M = $0.001 + $0.0025 = $0.0035
        expected = (100 * 10.0 + 50 * 50.0) / 1_000_000
        assert result.cost_usd is not None
        assert abs(result.cost_usd - expected) < 1e-9
        assert result.input_tokens == 100
        assert result.output_tokens == 50


def test_run_flags_cost_none_for_unknown_model():
    """Model not in PRICING (e.g. typo or new model) → cost_usd=None
    so the operator sees '$?.??' in the push instead of a fake $0.
    Token counts must still land correctly."""
    with patch("anthropic.Anthropic") as mock_cls:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='{"x": 1}')]
        mock_response.usage.input_tokens = 100
        mock_response.usage.output_tokens = 50
        mock_response.usage.cache_creation_input_tokens = 0
        mock_response.usage.cache_read_input_tokens = 0
        mock_client.messages.create.return_value = mock_response
        mock_cls.return_value = mock_client

        agent = ConcreteAgent(api_key="t", model="claude-opus-99-future", max_tokens=128)
        result = agent.run(data="x")
        assert result.cost_usd is None
        assert result.input_tokens == 100
        assert result.output_tokens == 50


def test_run_flags_cost_none_when_usage_is_zero_zero():
    """Rare SDK error path returns 0 input + 0 output tokens. Pre-fix
    code would silently log cost=$0 (the math is correct but the
    SEMANTICS are wrong — we don't actually know what we spent).
    Pin: that case yields cost_usd=None so the operator notices."""
    with patch("anthropic.Anthropic") as mock_cls:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='{"x": 1}')]
        mock_response.usage.input_tokens = 0
        mock_response.usage.output_tokens = 0
        mock_response.usage.cache_creation_input_tokens = 0
        mock_response.usage.cache_read_input_tokens = 0
        mock_client.messages.create.return_value = mock_response
        mock_cls.return_value = mock_client

        agent = ConcreteAgent(api_key="t", model="claude-opus-4-7", max_tokens=128)
        result = agent.run(data="x")
        # cost=None NOT $0.00 — flag missing-usage case as unknown
        # so it doesn't sum into a confident daily total.
        assert result.cost_usd is None
        assert result.tokens_used == 0


def test_run_with_anthropic_caching_sums_input_correctly():
    """Prompt caching is on, so Anthropic splits the prompt into
    input_tokens (uncached) + cache_creation_input_tokens +
    cache_read_input_tokens. The total input COUNT includes all three; the
    cache tiers ride alongside (cache_write_tokens / cache_read_tokens)."""
    with patch("anthropic.Anthropic") as mock_cls:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='{"x": 1}')]
        # Simulate caching: 1000 fresh + 500 cache-written + 3000 cache-hit
        mock_response.usage.input_tokens = 1000
        mock_response.usage.cache_creation_input_tokens = 500
        mock_response.usage.cache_read_input_tokens = 3000
        mock_response.usage.output_tokens = 200
        mock_client.messages.create.return_value = mock_response
        mock_cls.return_value = mock_client

        agent = ConcreteAgent(api_key="t", model="claude-opus-4-7", max_tokens=128)
        result = agent.run(data="x")
        # Token COUNT must include all three input fields.
        assert result.input_tokens == 1000 + 500 + 3000
        assert result.output_tokens == 200
        assert result.cache_write_tokens == 500
        assert result.cache_read_tokens == 3000


# === retry classification / truncation / prompt-cache (audit re-scan) ===

class _FakeStatusError(Exception):
    """Mimics an SDK APIStatusError carrying an HTTP status_code."""
    def __init__(self, status_code, msg="boom"):
        super().__init__(msg)
        self.status_code = status_code


def test_agent_fast_fails_non_retryable_4xx(mock_anthropic, monkeypatch):
    """A 401/400-class error is not transient — retrying burns the budget
    and masks 'your key is dead'. It must fail on the FIRST attempt."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    def auth_fail(*a, **k):
        calls["n"] += 1
        raise _FakeStatusError(401, "invalid x-api-key")

    mock_anthropic.messages.create.side_effect = auth_fail
    agent = ConcreteAgent(api_key="bad", model="claude-sonnet-4-6-20250514", max_tokens=64)
    with pytest.raises(_FakeStatusError):
        agent.run(data="test")
    assert calls["n"] == 1, f"non-retryable error must not retry; got {calls['n']} attempts"


def test_agent_retries_429_and_5xx(mock_anthropic, monkeypatch):
    """429 (rate limit) and 5xx are transient and must still be retried."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}
    good = MagicMock()
    good.content = [MagicMock(text='{"result": "ok"}')]
    good.usage.input_tokens = 1
    good.usage.output_tokens = 1
    good.stop_reason = "end_turn"

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _FakeStatusError(429, "rate limited")
        if calls["n"] == 2:
            raise _FakeStatusError(503, "upstream")
        return good

    mock_anthropic.messages.create.side_effect = flaky
    agent = ConcreteAgent(api_key="k", model="claude-sonnet-4-6-20250514", max_tokens=64)
    result = agent.run(data="test")
    assert calls["n"] == 3
    assert result.raw_text == '{"result": "ok"}'


def test_agent_flags_truncated_response(mock_anthropic):
    """stop_reason='max_tokens' marks the result truncated so a cut-off
    decision isn't mistaken for a deliberate 'no signal'."""
    mock_anthropic.messages.create.return_value.stop_reason = "max_tokens"
    agent = ConcreteAgent(api_key="k", model="claude-sonnet-4-6-20250514", max_tokens=8)
    result = agent.run(data="test")
    assert result.truncated is True
    assert result.finish_reason == "max_tokens"


def test_agent_normal_response_not_flagged_truncated(mock_anthropic):
    mock_anthropic.messages.create.return_value.stop_reason = "end_turn"
    agent = ConcreteAgent(api_key="k", model="claude-sonnet-4-6-20250514", max_tokens=1024)
    result = agent.run(data="test")
    assert result.truncated is False
    assert result.finish_reason == "end_turn"


def test_anthropic_system_prompt_carries_cache_control(mock_anthropic):
    """The static system prompt is sent as an ephemeral cache breakpoint so
    Anthropic reuses the prefix across calls."""
    mock_anthropic.messages.create.return_value.stop_reason = "end_turn"
    agent = ConcreteAgent(api_key="k", model="claude-sonnet-4-6-20250514", max_tokens=64)
    agent.run(data="test")
    _, kwargs = mock_anthropic.messages.create.call_args
    system = kwargs["system"]
    assert isinstance(system, list) and system, "system must be a content-block list"
    assert system[0]["cache_control"] == {"type": "ephemeral"}
    assert system[0]["text"] == "You are a test agent."


# === cross-provider failover (OpenAI primary -> Anthropic fallback) ===

def _good_anthropic_response(text='{"result": "ok"}'):
    r = MagicMock()
    r.content = [MagicMock(text=text)]
    r.usage.input_tokens = 10
    r.usage.output_tokens = 5
    r.stop_reason = "end_turn"
    return r


def test_failover_openai_exhausted_then_anthropic_succeeds(monkeypatch):
    """OpenAI primary fails all retries → ONE Anthropic call with the fallback
    model succeeds → result carries the fallback model (so cost is priced right)."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")
    oai = MagicMock()
    oai.chat.completions.create.side_effect = ConnectionError("openai down")
    anth = MagicMock()
    anth.messages.create.return_value = _good_anthropic_response()
    with patch("openai.OpenAI", return_value=oai), patch("anthropic.Anthropic", return_value=anth):
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64, fallback_api_key="fk")
        result = agent.run(data="x")
    assert result.raw_text == '{"result": "ok"}'
    assert result.model == "claude-opus-4-7"      # actual model used → correct pricing
    anth.messages.create.assert_called_once()       # single-shot failover (no retry)


def test_no_failover_when_fallback_key_empty(monkeypatch):
    """No fallback key → the original OpenAI error propagates; no Anthropic call."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")
    oai = MagicMock()
    oai.chat.completions.create.side_effect = ConnectionError("down")
    with patch("openai.OpenAI", return_value=oai), patch("anthropic.Anthropic") as A:
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64)  # no fallback_api_key
        with pytest.raises(ConnectionError):
            agent.run(data="x")
        A.assert_not_called()


def test_no_failover_when_primary_is_claude(monkeypatch):
    """A Claude primary's fallback would hit the same provider → no failover
    (and construction with a fallback key must NOT raise)."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")
    anth = MagicMock()
    anth.messages.create.side_effect = ConnectionError("anthropic down")
    with patch("anthropic.Anthropic", return_value=anth):
        agent = ConcreteAgent(api_key="k", model="claude-opus-4-7", max_tokens=64, fallback_api_key="fk")
        with pytest.raises(ConnectionError):
            agent.run(data="x")
    assert anth.messages.create.call_count == 2     # 2 primary retries, no extra failover call


def test_failover_both_fail_reraises_original_openai_error(monkeypatch):
    """OpenAI AND Anthropic both fail → the ORIGINAL OpenAI error surfaces (so
    the operator sees the root cause), not the secondary Anthropic error."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")

    class OpenAIDown(ConnectionError):
        pass

    class AnthropicDown(Exception):
        pass

    oai = MagicMock()
    oai.chat.completions.create.side_effect = OpenAIDown("openai")
    anth = MagicMock()
    anth.messages.create.side_effect = AnthropicDown("anthropic")
    with patch("openai.OpenAI", return_value=oai), patch("anthropic.Anthropic", return_value=anth):
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64, fallback_api_key="fk")
        with pytest.raises(OpenAIDown):
            agent.run(data="x")
    anth.messages.create.assert_called_once()


# === DeepSeek provider (OpenAI-compatible API, distinct routing) ===

def _deepseek_oai_mock(content='{"result": "ok"}', finish_reason="stop", reasoning=None):
    """Build a mock OpenAI client whose chat.completions.create returns a
    DeepSeek-shaped (OpenAI-shaped) response."""
    oai = MagicMock()
    resp = MagicMock()
    msg = MagicMock()
    msg.content = content
    if reasoning is not None:
        msg.reasoning_content = reasoning
    choice = MagicMock()
    choice.message = msg
    choice.finish_reason = finish_reason
    resp.choices = [choice]
    resp.usage.prompt_tokens = 100
    resp.usage.completion_tokens = 50
    oai.chat.completions.create.return_value = resp
    return oai


def test_deepseek_routes_to_openai_sdk_with_base_url():
    """A deepseek-* model uses the OpenAI SDK pointed at the DeepSeek base_url,
    NOT Anthropic; _use_deepseek True and _use_openai False."""
    from src.agents.base import _DEEPSEEK_BASE_URL
    with patch("openai.OpenAI") as oai_cls, patch("anthropic.Anthropic") as anth_cls:
        oai_cls.return_value = _deepseek_oai_mock()
        agent = ConcreteAgent(api_key="dk", model="deepseek-v4-flash", max_tokens=4096)
        assert agent._use_deepseek is True
        assert agent._use_openai is False
        anth_cls.assert_not_called()
        _, kwargs = oai_cls.call_args
        assert kwargs.get("base_url") == _DEEPSEEK_BASE_URL == "https://api.deepseek.com"
        assert kwargs.get("api_key") == "dk"


def test_deepseek_sends_max_tokens_not_max_completion_tokens():
    """THE load-bearing fact: DeepSeek honors `max_tokens`, ignores
    `max_completion_tokens`. The OpenAI path must keep sending
    `max_completion_tokens`; the DeepSeek path must send `max_tokens`."""
    with patch("openai.OpenAI") as oai_cls:
        client = _deepseek_oai_mock()
        oai_cls.return_value = client
        agent = ConcreteAgent(api_key="dk", model="deepseek-v4-flash", max_tokens=4096)
        agent.run(data="x")
        _, call_kwargs = client.chat.completions.create.call_args
        assert "max_tokens" in call_kwargs
        assert "max_completion_tokens" not in call_kwargs

    # mirror: the OpenAI path still uses max_completion_tokens (and streams —
    # see the relay-hardening section at the end of this file)
    with patch("openai.OpenAI") as oai_cls:
        client = _openai_stream_mock()
        oai_cls.return_value = client
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=4096)
        agent.run(data="x")
        _, call_kwargs = client.chat.completions.create.call_args
        assert "max_completion_tokens" in call_kwargs
        assert "max_tokens" not in call_kwargs


def test_deepseek_clamps_max_tokens_to_model_ceiling():
    """max_tokens is clamped to the per-model ceiling (DeepSeek rejects, does
    not clamp, an over-ceiling value). v4-flash (384000) passes 128000 through;
    an unknown deepseek-* id clamps to the conservative 8192 default."""
    from src.agents.base import _DEEPSEEK_DEFAULT_CEILING
    # under ceiling → unchanged
    with patch("openai.OpenAI") as oai_cls:
        client = _deepseek_oai_mock()
        oai_cls.return_value = client
        ConcreteAgent(api_key="dk", model="deepseek-v4-flash", max_tokens=128000).run(data="x")
        _, kw = client.chat.completions.create.call_args
        assert kw["max_tokens"] == 128000
    # unknown deepseek id → clamped to conservative default
    with patch("openai.OpenAI") as oai_cls:
        client = _deepseek_oai_mock()
        oai_cls.return_value = client
        ConcreteAgent(api_key="dk", model="deepseek-zzz-unknown", max_tokens=128000).run(data="x")
        _, kw = client.chat.completions.create.call_args
        assert kw["max_tokens"] == _DEEPSEEK_DEFAULT_CEILING == 8192


def test_deepseek_parses_content_and_records_model():
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = _deepseek_oai_mock(content='{"result": "ok"}')
        agent = ConcreteAgent(api_key="dk", model="deepseek-v4-flash", max_tokens=4096)
        result = agent.run(data="x")
        assert result.parse_json() == {"result": "ok"}
        assert result.model == "deepseek-v4-flash"
        assert result.input_tokens == 100 and result.output_tokens == 50


def test_deepseek_empty_content_with_reasoning_returns_empty():
    """A reasoner truncated mid-thought returns empty content + reasoning_content.
    We parse only content → empty string (downstream None distinguishable via the
    truncated flag), and must not crash on the non-standard field."""
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = _deepseek_oai_mock(content="", finish_reason="length", reasoning="thinking...")
        agent = ConcreteAgent(api_key="dk", model="deepseek-reasoner", max_tokens=4096)
        result = agent.run(data="x")
        assert result.raw_text == ""
        assert result.truncated is True  # finish_reason=length


def test_is_deepseek_model_prefix_routing():
    from src.agents.base import _is_deepseek_model, _is_openai_model
    assert _is_deepseek_model("deepseek-v4-flash") is True
    assert _is_deepseek_model("deepseek-chat") is True
    assert _is_openai_model("deepseek-v4-flash") is False   # must NOT be OpenAI
    assert _is_deepseek_model("gpt-5.5") is False
    assert _is_deepseek_model("claude-opus-4-7") is False


def test_insufficient_system_resource_flags_truncated():
    """DeepSeek's resource-interruption finish_reason (200 with a cut-off body)
    is flagged truncated, like a token-limit cutoff."""
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = _deepseek_oai_mock(content='{"x":1}', finish_reason="insufficient_system_resource")
        agent = ConcreteAgent(api_key="dk", model="deepseek-v4-flash", max_tokens=4096)
        assert agent.run(data="x").truncated is True


def test_is_retryable_402_insufficient_balance_fast_fails():
    """DeepSeek 402 'Insufficient Balance' must NOT retry (dead-money, like a
    dead key) so the failover takes over; 429/503 stay retryable."""
    from src.agents.base import _is_retryable

    class Err(Exception):
        def __init__(self, status):
            self.status_code = status
    assert _is_retryable(Err(402)) is False
    assert _is_retryable(Err(429)) is True
    assert _is_retryable(Err(503)) is True
    assert _is_retryable(Err(400)) is False
    assert _is_retryable(Err(401)) is False


def test_deepseek_primary_fails_over_to_anthropic(monkeypatch):
    """DeepSeek primary exhausted → ONE Anthropic failover call; result carries
    the fallback model so cost is priced right."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")
    ds = MagicMock()
    ds.chat.completions.create.side_effect = ConnectionError("deepseek down")
    anth = MagicMock()
    anth.messages.create.return_value = _good_anthropic_response()
    with patch("openai.OpenAI", return_value=ds), patch("anthropic.Anthropic", return_value=anth):
        agent = ConcreteAgent(api_key="dk", model="deepseek-v4-flash", max_tokens=64, fallback_api_key="fk")
        result = agent.run(data="x")
    assert result.raw_text == '{"result": "ok"}'
    assert result.model == "claude-opus-4-7"
    anth.messages.create.assert_called_once()


def test_deepseek_primary_no_failover_without_key(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")
    ds = MagicMock()
    ds.chat.completions.create.side_effect = ConnectionError("down")
    with patch("openai.OpenAI", return_value=ds), patch("anthropic.Anthropic") as A:
        agent = ConcreteAgent(api_key="dk", model="deepseek-v4-flash", max_tokens=64)  # no fallback key
        with pytest.raises(ConnectionError):
            agent.run(data="x")
        A.assert_not_called()


# === OPENAI_BASE_URL relay routing (中转站) ===

def test_openai_base_url_routes_through_relay(monkeypatch):
    """When OPENAI_BASE_URL is set, the OpenAI client is built pointing at the
    relay (same chat/completions wire format, different host)."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://relay.test/v1")
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = MagicMock()
        ConcreteAgent(api_key="relay-key", model="gpt-5.5", max_tokens=64)
        _, kwargs = oai_cls.call_args
        assert kwargs.get("base_url") == "http://relay.test/v1"
        assert kwargs.get("api_key") == "relay-key"


def test_openai_base_url_defaults_none_when_unset(monkeypatch):
    """Unset/empty OPENAI_BASE_URL → base_url=None → SDK default (api.openai.com)."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = MagicMock()
        ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64)
        assert oai_cls.call_args.kwargs.get("base_url") is None
    monkeypatch.setenv("OPENAI_BASE_URL", "   ")  # whitespace → treated as unset
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = MagicMock()
        ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64)
        assert oai_cls.call_args.kwargs.get("base_url") is None


def test_deepseek_base_url_unaffected_by_openai_base_url(monkeypatch):
    """A deepseek-* model keeps its own base_url even if OPENAI_BASE_URL is set."""
    from src.agents.base import _DEEPSEEK_BASE_URL
    monkeypatch.setenv("OPENAI_BASE_URL", "http://relay/v1")
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = MagicMock()
        ConcreteAgent(api_key="dk", model="deepseek-v4-flash", max_tokens=64)
        assert oai_cls.call_args.kwargs.get("base_url") == _DEEPSEEK_BASE_URL


# === OPENAI_CA_BUNDLE — trust a private relay CA (Caddy-internal etc.) ===

def test_openai_ca_bundle_trusts_relay_ca(monkeypatch, tmp_path):
    """With OPENAI_CA_BUNDLE set, the OpenAI client is built with an httpx
    client that verifies against THAT CA (full verification, just a private
    trust anchor) and is passed as http_client."""
    ca = tmp_path / "relay_ca.pem"
    ca.write_text("-----BEGIN CERTIFICATE-----\nfake\n-----END CERTIFICATE-----\n")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://relay.test/v1")
    monkeypatch.setenv("OPENAI_CA_BUNDLE", str(ca))
    with patch("openai.OpenAI") as oai_cls, patch("openai.DefaultHttpxClient") as hc:
        oai_cls.return_value = MagicMock()
        hc.return_value = MagicMock()
        ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64)
        # http client verifies against the pinned CA (NOT verify=False)
        assert hc.call_args.kwargs.get("verify") == str(ca)
        # and it's handed to the OpenAI SDK as the transport
        assert "http_client" in oai_cls.call_args.kwargs
        assert oai_cls.call_args.kwargs.get("base_url") == "https://relay.test/v1"


def test_openai_no_ca_bundle_uses_default_trust(monkeypatch):
    """Unset OPENAI_CA_BUNDLE → no custom http_client → SDK default (public CAs)."""
    monkeypatch.delenv("OPENAI_CA_BUNDLE", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://relay.test/v1")
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = MagicMock()
        ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64)
        assert "http_client" not in oai_cls.call_args.kwargs
        assert oai_cls.call_args.kwargs.get("timeout") is not None


# === streamed OpenAI path + relay hardening (CF-524 / 429 storms / degenerate 200s) ===

def _stream_chunk(piece=None, finish_reason=None, usage=None):
    """One streamed chunk. A usage-only chunk (include_usage's final extra
    chunk) carries an empty choices list."""
    chunk = MagicMock()
    chunk.usage = usage  # explicit None — MagicMock auto-attrs would count as usage
    if piece is None and finish_reason is None and usage is not None:
        chunk.choices = []
        return chunk
    delta = MagicMock()
    delta.content = piece
    choice = MagicMock()
    choice.delta = delta
    choice.finish_reason = finish_reason
    chunk.choices = [choice]
    return chunk


def _stream_usage(prompt=100, completion=50):
    u = MagicMock()
    u.prompt_tokens = prompt
    u.completion_tokens = completion
    return u


def _openai_stream_mock(pieces=('{"result"', ': "ok"}'), finish_reason="stop", usage="default"):
    """Mock OpenAI client whose chat.completions.create returns a streamed
    (iterable-of-chunks) response — the shape _call_openai consumes.
    finish_reason=None simulates a connection cut mid-generation (no final
    chunk ever carries a finish_reason). usage=None simulates a relay that
    ignores stream_options include_usage."""
    oai = MagicMock()
    chunks = [_stream_chunk(piece=p) for p in pieces]
    if finish_reason is not None:
        chunks.append(_stream_chunk(finish_reason=finish_reason))
    if usage == "default":
        usage = _stream_usage()
    if usage is not None:
        chunks.append(_stream_chunk(usage=usage))
    oai.chat.completions.create.return_value = chunks
    return oai


def test_openai_path_streams_and_assembles_content():
    """_call_openai streams (stream=True) on purpose: the relay sits behind
    Cloudflare's ~120s proxy read timeout (HTTP 524), so a non-streamed 120s+
    generation can never succeed through it (2026-06-08/09 outage). Content is
    assembled from the deltas; usage arrives on the include_usage final chunk."""
    with patch("openai.OpenAI") as oai_cls:
        client = _openai_stream_mock()
        oai_cls.return_value = client
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=4096)
        result = agent.run(data="x")
        kw = client.chat.completions.create.call_args.kwargs
        assert kw.get("stream") is True
        assert kw.get("stream_options") == {"include_usage": True}
    assert result.raw_text == '{"result": "ok"}'
    assert result.parse_json() == {"result": "ok"}
    assert result.input_tokens == 100 and result.output_tokens == 50
    assert result.truncated is False


def test_openai_stream_without_usage_estimates_tokens():
    """Relay ignored include_usage → chars/4 estimates, never 0/0 (0/0 would
    flag the call cost-unknown and drop it from daily cost totals)."""
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = _openai_stream_mock(usage=None)
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=4096)
        result = agent.run(data="x")
    assert result.raw_text == '{"result": "ok"}'
    assert result.input_tokens > 0 and result.output_tokens > 0


def test_openai_stream_interrupted_discards_partial_and_retries(monkeypatch):
    """finish_reason never arrives = connection cut mid-generation. Partial
    text must be DISCARDED (a half-emitted PM decision parses like 'no
    trades') and the error must be retryable."""
    from src.agents.base import LLMStreamInterruptedError, _is_retryable
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")
    with patch("openai.OpenAI") as oai_cls:
        client = _openai_stream_mock(pieces=('{"half":',), finish_reason=None, usage=None)
        oai_cls.return_value = client
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64)
        with pytest.raises(LLMStreamInterruptedError):
            agent.run(data="x")
        assert client.chat.completions.create.call_count == 2  # retried, then exhausted
    assert _is_retryable(LLMStreamInterruptedError("x")) is True


def test_openai_empty_content_raises_retryable_not_silent_success(monkeypatch):
    """A degenerate 200 (finish_reason=stop, empty body) must enter the
    retry/failover machinery — previously it returned '' as a SUCCESS,
    masquerading as a deliberate no-signal and burning the agent's one shot
    for the session."""
    from src.agents.base import LLMEmptyResponseError, _is_retryable
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = _openai_stream_mock(pieces=(), finish_reason="stop")
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64)
        with pytest.raises(LLMEmptyResponseError):
            agent.run(data="x")
    assert _is_retryable(LLMEmptyResponseError("x")) is True


def test_openai_empty_content_on_length_is_truncation_not_error():
    """Empty body + truncation-family finish_reason = the whole budget burned
    before any visible text. That's a legit truncation (truncated=True), NOT
    a degenerate response — must not raise / retry / fail over."""
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = _openai_stream_mock(pieces=(), finish_reason="length")
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64)
        result = agent.run(data="x")
    assert result.raw_text == ""
    assert result.truncated is True


def test_openai_empty_content_fails_over_to_anthropic(monkeypatch):
    """The point of raising on empty: the Anthropic failover can rescue the
    session instead of the agent silently contributing a blank."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")
    anth = MagicMock()
    anth.messages.create.return_value = _good_anthropic_response()
    with patch("openai.OpenAI", return_value=_openai_stream_mock(pieces=(), finish_reason="stop")), \
         patch("anthropic.Anthropic", return_value=anth):
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64, fallback_api_key="fk")
        result = agent.run(data="x")
    assert result.raw_text == '{"result": "ok"}'
    assert result.model == "claude-opus-4-7"


def test_anthropic_empty_content_raises_unless_truncation(monkeypatch):
    """Same guard on the Anthropic path: end_turn + empty content raises
    (degenerate 200); max_tokens + empty content is a legit whole-budget
    truncation and returns '' flagged truncated."""
    from src.agents.base import LLMEmptyResponseError
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "1")
    with patch("anthropic.Anthropic") as anth_cls:
        r = _good_anthropic_response()
        r.content = []
        anth_cls.return_value.messages.create.return_value = r
        agent = ConcreteAgent(api_key="k", model="claude-opus-4-7", max_tokens=64)
        with pytest.raises(LLMEmptyResponseError):
            agent.run(data="x")
    with patch("anthropic.Anthropic") as anth_cls:
        r = _good_anthropic_response()
        r.content = []
        r.stop_reason = "max_tokens"
        anth_cls.return_value.messages.create.return_value = r
        agent = ConcreteAgent(api_key="k", model="claude-opus-4-7", max_tokens=64)
        result = agent.run(data="x")
        assert result.raw_text == "" and result.truncated is True


def test_deepseek_empty_content_nontruncation_raises(monkeypatch):
    """DeepSeek mirror of the degenerate-200 guard (the truncation-family
    empty case is covered by test_deepseek_empty_content_with_reasoning...)."""
    from src.agents.base import LLMEmptyResponseError
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "1")
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = _deepseek_oai_mock(content="", finish_reason="stop")
        agent = ConcreteAgent(api_key="dk", model="deepseek-v4-flash", max_tokens=64)
        with pytest.raises(LLMEmptyResponseError):
            agent.run(data="x")


def test_retry_deadline_abandons_primary_for_failover(monkeypatch):
    """The attempt budget alone doesn't bound wall-clock: under the relay's
    CF-524 mode each attempt burned 120-380s, so exhausting 7 attempts
    collided with the wrapper's 1200s kill and the failover below the loop
    never fired (2026-06-08/09 mornings). Past the deadline the primary is
    abandoned with attempts still left, and failover fires."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    # monotonic: loop_start=0; attempt 1 fails at 200s (<480 → retry);
    # attempt 2 fails at 600s (>=480 → abandon primary, fail over).
    ticks = [0.0, 200.0, 600.0]
    monkeypatch.setattr("src.agents.base.time.monotonic",
                        lambda: ticks.pop(0) if ticks else 600.0)
    # Pin the budget: the assertion below counts attempts, so an ambient
    # QUANT_AGENT_MAX_RETRIES override must not change the arithmetic.
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "7")
    oai = MagicMock()
    oai.chat.completions.create.side_effect = ConnectionError("relay 524 storm")
    anth = MagicMock()
    anth.messages.create.return_value = _good_anthropic_response()
    with patch("openai.OpenAI", return_value=oai), patch("anthropic.Anthropic", return_value=anth):
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64, fallback_api_key="fk")
        result = agent.run(data="x")
    assert oai.chat.completions.create.call_count == 2  # NOT the full 7-attempt budget
    assert result.model == "claude-opus-4-7"


def test_retry_deadline_env_override(monkeypatch):
    from src.agents.base import _retry_deadline_s, _DEFAULT_RETRY_DEADLINE_S
    monkeypatch.delenv("QUANT_AGENT_RETRY_DEADLINE_S", raising=False)
    assert _retry_deadline_s() == _DEFAULT_RETRY_DEADLINE_S
    monkeypatch.setenv("QUANT_AGENT_RETRY_DEADLINE_S", "60")
    assert _retry_deadline_s() == 60.0
    monkeypatch.setenv("QUANT_AGENT_RETRY_DEADLINE_S", "garbage")
    assert _retry_deadline_s() == _DEFAULT_RETRY_DEADLINE_S
    monkeypatch.setenv("QUANT_AGENT_RETRY_DEADLINE_S", "0")
    assert _retry_deadline_s() == 1.0  # floor — 0/negative would break the loop


def test_retry_after_hint_extraction():
    from src.agents.base import _retry_after_hint_seconds

    class HeaderErr(Exception):
        pass
    e = HeaderErr("429")
    resp = MagicMock()
    resp.headers = {"retry-after": "37"}
    e.response = resp
    assert _retry_after_hint_seconds(e) == 37.0

    class BodyErr(Exception):
        pass
    b = BodyErr("429")
    b.body = {"retry_after": 15}
    assert _retry_after_hint_seconds(b) == 15.0

    # relay 524 bodies embed the hint in the message text
    m = Exception('Concurrency limit exceeded, "retry_after": 120')
    assert _retry_after_hint_seconds(m) == 120.0

    # bool must not pass the numeric check; plain errors carry no hint
    t = BodyErr("429")
    t.body = {"retry_after": True}
    assert _retry_after_hint_seconds(t) is None
    assert _retry_after_hint_seconds(Exception("plain connection error")) is None


def test_retry_sleeps_at_least_the_server_hint(monkeypatch):
    """Backoff honors a server retry-after hint — sleeping 2s against a
    'come back in 90s' 429 just burns attempts against a closed door. A
    hostile/buggy hint is capped so it can't park the agent past the
    session window."""
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")

    oai = MagicMock()
    oai.chat.completions.create.side_effect = ConnectionError(
        'Concurrency limit exceeded {"retry_after": 90}')
    with patch("openai.OpenAI", return_value=oai):
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64)
        with pytest.raises(ConnectionError):
            agent.run(data="x")
    assert sleeps == [90.0]

    sleeps.clear()
    oai2 = MagicMock()
    oai2.chat.completions.create.side_effect = ConnectionError(
        'slow down {"retry_after": 6000}')
    with patch("openai.OpenAI", return_value=oai2):
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64)
        with pytest.raises(ConnectionError):
            agent.run(data="x")
    assert sleeps == [120.0]  # _RETRY_AFTER_CAP_S


def test_deepseek_client_disables_sdk_internal_retries():
    """max_retries=0 on EVERY SDK client: both SDKs default to 2 internal
    retries on 429/5xx, silently tripling each _execute() attempt and
    invalidating the retry-budget/deadline math. The agent loop is the
    single retry owner. (OpenAI/Anthropic primary constructors are asserted
    in the http-timeout tests above; this covers the DeepSeek constructor.)"""
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = _deepseek_oai_mock()
        ConcreteAgent(api_key="dk", model="deepseek-v4-flash", max_tokens=64)
        assert oai_cls.call_args.kwargs.get("max_retries") == 0


def test_failover_client_disables_sdk_internal_retries(monkeypatch):
    """The failover Anthropic client is single-shot BY DESIGN — SDK-internal
    retries would quietly turn it into 3 shots."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "1")
    oai = MagicMock()
    oai.chat.completions.create.side_effect = ConnectionError("down")
    with patch("openai.OpenAI", return_value=oai), patch("anthropic.Anthropic") as anth_cls:
        anth_cls.return_value.messages.create.return_value = _good_anthropic_response()
        agent = ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64, fallback_api_key="fk")
        agent.run(data="x")
        assert anth_cls.call_args.kwargs.get("max_retries") == 0


def test_llm_semaphore_released_after_success_and_failure(monkeypatch):
    """The per-provider in-flight caps must never leak a slot — a leaked slot
    would permanently shrink OpenAI concurrency for the whole process."""
    from src.agents import base as base_mod
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "1")
    start = base_mod._OPENAI_LLM_SEMAPHORE._value
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = _openai_stream_mock()
        ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64).run(data="x")
    assert base_mod._OPENAI_LLM_SEMAPHORE._value == start
    with patch("openai.OpenAI") as oai_cls:
        oai_cls.return_value = _openai_stream_mock(pieces=('{"half":',), finish_reason=None, usage=None)
        with pytest.raises(Exception):
            ConcreteAgent(api_key="k", model="gpt-5.5", max_tokens=64).run(data="x")
    assert base_mod._OPENAI_LLM_SEMAPHORE._value == start


# --- Claude primary (claude-opus-5-5) + configured cross-provider fallback ---

def test_claude_primary_fails_over_to_configured_openai_model(monkeypatch):
    """Claude primary exhausts retries → ONE call on the configured OpenAI
    fallback model with the fallback key; result carries that model."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")
    anth = MagicMock()
    anth.messages.create.side_effect = ConnectionError("anthropic down")
    oai = _openai_stream_mock()
    with patch("anthropic.Anthropic", return_value=anth), \
         patch("openai.OpenAI", return_value=oai) as oai_cls:
        agent = ConcreteAgent(api_key="ak", model="claude-opus-5-5", max_tokens=64,
                              fallback_api_key="ok", fallback_model="gpt-6.1-sol")
        result = agent.run(data="x")
    assert result.raw_text == '{"result": "ok"}'
    assert result.model == "gpt-6.1-sol"
    assert anth.messages.create.call_count == 2
    oai.chat.completions.create.assert_called_once()
    assert oai.chat.completions.create.call_args.kwargs["model"] == "gpt-6.1-sol"
    assert oai_cls.call_args.kwargs["api_key"] == "ok"


def test_claude_primary_without_fallback_key_does_not_fail_over(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "1")
    anth = MagicMock()
    anth.messages.create.side_effect = ConnectionError("anthropic down")
    oai = _openai_stream_mock()
    with patch("anthropic.Anthropic", return_value=anth), patch("openai.OpenAI", return_value=oai):
        agent = ConcreteAgent(api_key="ak", model="claude-opus-5-5", max_tokens=64,
                              fallback_api_key="", fallback_model="gpt-6.1-sol")
        with pytest.raises(ConnectionError):
            agent.run(data="x")
    oai.chat.completions.create.assert_not_called()


def test_claude_refusal_skips_retries_and_fails_over(monkeypatch):
    """stop_reason=refusal: partial text is discarded, the same prompt is not
    retried, and the configured fallback answers."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    refused = _good_anthropic_response(text='{"decisions": [')
    refused.stop_reason = "refusal"
    anth = MagicMock()
    anth.messages.create.return_value = refused
    oai = _openai_stream_mock()
    with patch("anthropic.Anthropic", return_value=anth), patch("openai.OpenAI", return_value=oai):
        agent = ConcreteAgent(api_key="ak", model="claude-opus-5-5", max_tokens=64,
                              fallback_api_key="ok", fallback_model="gpt-6.1-sol")
        result = agent.run(data="x")
    anth.messages.create.assert_called_once()
    assert result.model == "gpt-6.1-sol"
    assert result.raw_text == '{"result": "ok"}'


def test_anthropic_thinking_blocks_are_not_the_answer(mock_anthropic):
    """Opus 5.5 always thinks: the first content block is a thinking block
    with no `text`. Only text blocks form the answer."""
    from types import SimpleNamespace
    resp = _good_anthropic_response()
    resp.content = [SimpleNamespace(type="thinking", thinking="", signature="sig"),
                    MagicMock(text='{"result": "ok"}')]
    mock_anthropic.messages.create.return_value = resp
    agent = ConcreteAgent(api_key="k", model="claude-opus-5-5", max_tokens=64)
    assert agent.run(data="x").raw_text == '{"result": "ok"}'


def test_anthropic_request_sets_effort_and_no_sampling_params(mock_anthropic, monkeypatch):
    """Opus 5.5 rejects temperature/top_p/budget_tokens and defaults effort to
    medium — effort is sent explicitly (default high, env-overridable)."""
    agent = ConcreteAgent(api_key="k", model="claude-opus-5-5", max_tokens=64)
    agent.run(data="x")
    kwargs = mock_anthropic.messages.create.call_args.kwargs
    assert kwargs["output_config"] == {"effort": "high"}
    for banned in ("temperature", "top_p", "top_k", "thinking"):
        assert banned not in kwargs
    monkeypatch.setenv("QUANT_AGENT_ANTHROPIC_EFFORT", "medium")
    agent.run(data="x")
    assert mock_anthropic.messages.create.call_args.kwargs["output_config"] == {"effort": "medium"}
    monkeypatch.setenv("QUANT_AGENT_ANTHROPIC_EFFORT", "bogus")
    agent.run(data="x")
    assert mock_anthropic.messages.create.call_args.kwargs["output_config"] == {"effort": "high"}


@pytest.mark.real_anthropic_stream
def test_anthropic_call_is_streamed():
    anth = MagicMock()
    stream = anth.messages.stream.return_value.__enter__.return_value
    stream.get_final_message.return_value = _good_anthropic_response()
    with patch("anthropic.Anthropic", return_value=anth):
        agent = ConcreteAgent(api_key="k", model="claude-opus-5-5", max_tokens=128000)
        result = agent.run(data="x")
    assert result.raw_text == '{"result": "ok"}'
    anth.messages.stream.assert_called_once()
    assert anth.messages.stream.call_args.kwargs["max_tokens"] == 128000
    anth.messages.create.assert_not_called()


@pytest.mark.real_anthropic_stream
def test_anthropic_stream_cut_without_stop_reason_is_retryable_error(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("QUANT_AGENT_MAX_RETRIES", "2")
    from src.agents.base import LLMStreamInterruptedError
    cut = _good_anthropic_response()
    cut.stop_reason = None
    anth = MagicMock()
    anth.messages.stream.return_value.__enter__.return_value.get_final_message.return_value = cut
    with patch("anthropic.Anthropic", return_value=anth):
        agent = ConcreteAgent(api_key="k", model="claude-opus-5-5", max_tokens=64)
        with pytest.raises(LLMStreamInterruptedError):
            agent.run(data="x")
    assert anth.messages.stream.call_count == 2


def test_mid_stream_overload_is_retryable_but_bad_request_is_not():
    """SSE `error` events arrive after the HTTP 200 → SDK raises a generic
    APIStatusError with status_code=200; classify by error type instead."""
    from src.agents.base import LLMRefusalError, _is_retryable

    class APIStatusError(Exception):
        def __init__(self, err_type):
            self.status_code = 200
            self.body = {"type": "error", "error": {"type": err_type, "message": "x"}}

    assert _is_retryable(APIStatusError("overloaded_error"))
    assert _is_retryable(APIStatusError("api_error"))
    assert not _is_retryable(APIStatusError("invalid_request_error"))
    assert not _is_retryable(LLMRefusalError("declined"))


def test_explicit_fallback_equal_to_primary_is_disabled():
    with patch("anthropic.Anthropic"):
        agent = ConcreteAgent(api_key="k", model="claude-opus-5-5", max_tokens=64,
                              fallback_api_key="k", fallback_model="claude-opus-5-5")
    assert agent._fallback_model is None


def test_effort_not_sent_to_models_that_reject_it(mock_anthropic):
    agent = ConcreteAgent(api_key="k", model="claude-haiku-4-5", max_tokens=64)
    agent.run(data="x")
    assert "output_config" not in mock_anthropic.messages.create.call_args.kwargs


def test_context_window_stop_reason_counts_as_truncation(mock_anthropic):
    mock_anthropic.messages.create.return_value.stop_reason = "model_context_window_exceeded"
    agent = ConcreteAgent(api_key="k", model="claude-opus-5-5", max_tokens=64)
    assert agent.run(data="x").truncated is True
