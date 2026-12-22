"""One dropped comma must not cost a whole agent output.

2026-12-15: Opus wrote the macro JSON without the comma before "summary".
The full document failed json.loads, the fragment scan then returned the
inner `reasoning_chain` object, MacroAnalysis failed validation, and the PM
traded the day without macro. parse_json now inserts a comma ONLY where one
is structurally missing between two lines.
"""
import json

import pytest

from src.agents.base import AgentResult, load_logged_json


def _parse(text):
    return AgentResult(raw_text=text, tokens_used=0, model="m").parse_json()


MACRO = '''```json
{
  "reasoning_chain": {
    "volatility_analysis": "VIX 23.25",
    "cross_signal": "the 4.88% 10Y level."
  },
  "regime": "transitional",
  "confidence": "medium",
  "override_note": "not visible in the 4.88% 10Y level."
  "summary": "Transitional regime."
}
```'''


def test_missing_comma_between_members_keeps_whole_object():
    out = _parse(MACRO)
    assert out["regime"] == "transitional"
    assert out["summary"] == "Transitional regime."
    assert out["reasoning_chain"]["volatility_analysis"] == "VIX 23.25"
    assert load_logged_json(MACRO) == out


def test_missing_comma_in_tech_array_keeps_every_symbol():
    rows = [json.dumps({"symbol": s, "rating": "neutral"}, indent=1) for s in ("A", "B", "C")]
    text = "```json\n[\n" + rows[0] + "\n" + rows[1] + ",\n" + rows[2] + "\n]\n```"
    assert [r["symbol"] for r in _parse(text)] == ["A", "B", "C"]


def test_repair_applies_to_bare_json_and_several_commas():
    out = _parse('{\n"approved": true\n"a": 1\n"b": [1, 2]\n"c": null\n}')
    assert out == {"approved": True, "a": 1, "b": [1, 2], "c": None}


def test_strings_are_never_altered():
    text = '{\n"regime": "says: \\"x\\"\\n\\"y\\": 1"\n"summary": "ok"\n}'
    assert _parse(text) == {"regime": 'says: "x"\n"y": 1', "summary": "ok"}


@pytest.mark.parametrize("text", [
    # unescaped quotes inside a string: also "Expecting ',' delimiter",
    # but a comma there would invent structure
    '{"summary": "he said "hello" today", "regime": "risk-on"}',
    # truncated output must stay a parse failure
    '{\n"regime": "risk-on"\n"summary": "cut of',
])
def test_other_damage_is_not_repaired(text):
    assert _parse(text) is None


def test_too_many_missing_commas_is_not_repaired():
    body = "\n".join(f'"k{i}": {i}' for i in range(30))
    assert _parse("{\n" + body + "\n}") is None


def test_later_valid_correction_still_wins():
    text = MACRO + '\nCorrected:\n```json\n{"regime": "risk-off", "reasoning_chain": {}}\n```'
    assert _parse(text)["regime"] == "risk-off"


def test_raw_newline_inside_a_string_keeps_every_symbol():
    """2026-12-17 replay: one literal newline in a `trend` string cut a
    25-symbol tech chunk down to a single element."""
    text = ('```json\n[\n{"symbol": "A", "rating": "neutral", "reasoning": "lower highs since 67.\n"},\n'
            '{"symbol": "B", "rating": "buy"}\n{"symbol": "C", "rating": "sell"}\n]\n```')
    out = _parse(text)
    assert [r["symbol"] for r in out] == ["A", "B", "C"]
    assert out[0]["reasoning"] == "lower highs since 67.\n"
