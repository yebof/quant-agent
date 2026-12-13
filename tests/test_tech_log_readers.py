"""Multi-chunk tech_analyst logs must be readable by every memory/digest reader.

A >25-symbol universe is analyzed in chunks and stored in agent_logs as
``--- chunk i/N ---`` + raw chunk text, joined. That is not one JSON document:
load_logged_json's fragment fallback returned ONE chunk (~25 of ~130-156
symbols; 0 before 2026-10-21), so the quarterly digest, the evening
thesis-health trajectory and the missed-ops tech map were blind to ~80% of
the universe (2026-12 audit; Q3 reflection's "tech emitted 0 ratings"
blindspot). Also covers the PM digest counter reading the real
``{portfolio_view, reasoning_chain, targets}`` shape.
"""
import json
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

from src.agents.base import AgentResult, load_logged_tech_analyses
from src.evolution.quarterly_digest import _count_pm_signals, _count_tech_signals
from src.pipeline import TradingPipeline
from src.storage.db import Database
from src.trading_calendar import et_today


def _fenced(obj) -> str:
    return "```json\n" + json.dumps(obj, indent=2) + "\n```"


def _analysis(sym: str, rating: str = "neutral") -> dict:
    return {
        "symbol": sym,
        "rating": rating,
        "conviction": "medium",
        "entry_price": None,
        "reasoning_chain": {"trend": "x", "momentum": "y"},
        "reasoning": f"{sym} analysis",
    }


# 6 chunks shaped like a real Opus morning: 5 x 25 symbols + a 1-symbol tail
# (a 1-element array is the case parse_json's fragment fallback collapses to
# the bare element dict).
_CHUNK_SYMBOLS = [
    [f"S{c}{i:02d}" for i in range(25)] for c in range(1, 6)
] + [["URA"]]
_ALL_SYMBOLS = [s for chunk in _CHUNK_SYMBOLS for s in chunk]
# Ratings spread across chunks so per-chunk loss shows up in the counts.
_RATINGS = {"S101": "buy", "S205": "buy", "S310": "sell", "S424": "strong_buy",
            "S500": "buy", "URA": "sell"}


def _rating(sym: str) -> str:
    return _RATINGS.get(sym, "neutral")


def _opus_chunk_texts() -> list[str]:
    return [_fenced([_analysis(s, _rating(s)) for s in chunk]) for chunk in _CHUNK_SYMBOLS]


def _multi_chunk_log() -> str:
    """Build full_response through the REAL writer (analyze_batch's join)."""
    from src.agents.tech_analyst import TechAnalystAgent

    agent = TechAnalystAgent(api_key="test", model="claude-opus-5-5")
    by_first_symbol = {
        chunk[0]: text for chunk, text in zip(_CHUNK_SYMBOLS, _opus_chunk_texts())
    }

    def _fake_chunk(chunk, *_a, **_k):
        raw = by_first_symbol[chunk[0]["symbol"]]
        return ({}, AgentResult(raw_text=raw, tokens_used=1, model="claude-opus-5-5"))

    symbols_data = [{"symbol": s} for s in _ALL_SYMBOLS]
    with patch.object(TechAnalystAgent, "_analyze_chunk", side_effect=_fake_chunk):
        _, merged_result = agent.analyze_batch(symbols_data)
    return merged_result.raw_text


def test_writer_format_is_chunk_headed():
    text = _multi_chunk_log()
    assert text.startswith("--- chunk 1/6 ---\n```json")
    assert "--- chunk 6/6 ---" in text


def test_load_logged_tech_analyses_recovers_every_chunk():
    analyses = load_logged_tech_analyses(_multi_chunk_log())
    assert [a["symbol"] for a in analyses] == _ALL_SYMBOLS
    assert {a["symbol"]: a["rating"] for a in analyses} == {
        s: _rating(s) for s in _ALL_SYMBOLS
    }


def test_load_logged_tech_analyses_single_document_fallbacks():
    bare = [_analysis("NVDA", "buy"), _analysis("MU")]
    assert [a["symbol"] for a in load_logged_tech_analyses(json.dumps(bare))] == ["NVDA", "MU"]
    wrapped = json.dumps({"analyses": bare})
    assert len(load_logged_tech_analyses(wrapped)) == 2
    assert len(load_logged_tech_analyses(_fenced(bare))) == 2
    keyed = json.dumps({"NVDA": {"rating": "buy"}, "MU": {"rating": "neutral"}})
    assert {a["symbol"] for a in load_logged_tech_analyses(keyed)} == {"NVDA", "MU"}
    # Single-symbol fenced array (parse_json returns the bare element dict).
    assert [a["symbol"] for a in load_logged_tech_analyses(_fenced([_analysis("URA")]))] == ["URA"]
    assert load_logged_tech_analyses(None) == []
    assert load_logged_tech_analyses("") == []
    assert load_logged_tech_analyses("the model said no") == []


def test_load_logged_tech_analyses_skips_only_the_malformed_chunk():
    good1 = _fenced([_analysis("A"), _analysis("B")])
    broken = "```json\n[\n  {\"symbol\": \"C\", \"rating\": \"buy\",,}\n]\n```"
    good3 = _fenced([_analysis("D")])
    text = "\n\n".join(
        f"--- chunk {i}/3 ---\n{t}" for i, t in enumerate([good1, broken, good3], 1)
    )
    assert [a["symbol"] for a in load_logged_tech_analyses(text)] == ["A", "B", "D"]


def test_load_logged_tech_analyses_duplicate_symbol_keeps_last():
    text = "\n\n".join([
        "--- chunk 1/2 ---\n" + _fenced([_analysis("A", "buy"), _analysis("B")]),
        "--- chunk 2/2 ---\n" + _fenced([_analysis("A", "sell")]),
    ])
    out = load_logged_tech_analyses(text)
    assert [(a["symbol"], a["rating"]) for a in out] == [("A", "sell"), ("B", "neutral")]


def _db_with_tech_rows(tmp_path, texts: list[str]) -> Database:
    """Newest row last in `texts`; timestamps hours apart, all today-ish."""
    db = Database(str(tmp_path / "t.db"))
    db.initialize()
    for i, text in enumerate(texts):
        db.insert_agent_log(
            agent_name="tech_analyst", run_id=f"r{i}", input_summary="",
            input_message="", output_summary="", full_response=text,
            model="claude-opus-5-5", tokens_used=1,
        )
        db.conn.execute(
            "UPDATE agent_logs SET timestamp = datetime('now', ?) WHERE run_id = ?",
            (f"-{(len(texts) - i)} minutes", f"r{i}"),
        )
    db.conn.commit()
    return db


def test_quarterly_digest_counts_every_chunk_and_neutral(tmp_path):
    db = _db_with_tech_rows(tmp_path, [_multi_chunk_log()])
    today = date.today()
    tech = _count_tech_signals(db, today - timedelta(days=30), today + timedelta(days=1))
    n = len(_ALL_SYMBOLS)
    assert tech["n_sessions"] == 1
    assert tech["n_ratings_total"] == n == 126
    assert tech["n_buy"] == 3
    assert tech["n_strong_buy"] == 1
    assert tech["n_sell"] == 2
    assert tech["n_neutral"] == n - 6
    # Agent never emits "hold": no n_hold key at all — neither a fake 0
    # (reads as a silent agent) nor a neutral alias (double-renders the
    # same ratings in the reflector's activity line).
    assert "n_hold" not in tech
    assert tech["distinct_symbols_with_buy_call"] == 4


def test_thesis_tech_trajectory_map_sees_every_chunk(tmp_path):
    db = _db_with_tech_rows(tmp_path, [_multi_chunk_log(), _multi_chunk_log()])
    p = TradingPipeline.__new__(TradingPipeline)
    p.db = db
    traj = p._thesis_tech_trajectory_map(lookback_days=40)
    assert set(traj) == set(_ALL_SYMBOLS)
    # S205 lives in chunk 2 — the old reader only ever saw chunk N-1.
    assert traj["S205"] == ["buy", "buy"]
    assert traj["URA"] == ["sell", "sell"]


def test_missed_ops_tech_signal_sees_every_chunk(tmp_path):
    db = _db_with_tech_rows(tmp_path, [_multi_chunk_log()])
    p = TradingPipeline.__new__(TradingPipeline)
    p.db = db
    latest = p._missed_ops_tech_signal(lookback_days=5)
    assert set(latest) == set(_ALL_SYMBOLS)
    assert latest["S101"][0] == "buy"
    assert latest["URA"][0] == "sell"
    assert latest["S101"][1] >= (et_today() - timedelta(days=2)).isoformat()


# ---------------------------------------------------------------------------
# PM digest counter
# ---------------------------------------------------------------------------

def _db_mock(rows_by_agent: dict[str, list[dict]]):
    db = MagicMock()

    def _outputs(agent_name, limit, before_date=None):
        return rows_by_agent.get(agent_name, [])

    db.get_recent_agent_outputs.side_effect = _outputs
    return db


def test_pm_counter_reads_targets_shape():
    """Current PM output has no `decisions` key — counts come from targets."""
    rows = [
        {"timestamp": "2026-12-10 14:40:00", "full_response": _fenced({
            "portfolio_view": "defensive",
            "reasoning_chain": {"macro_filter": "x"},
            "targets": [
                {"symbol": "MA", "target_weight_pct": 5.0, "conviction": "medium",
                 "thesis": "breakout"},
                {"symbol": "V", "target_weight_pct": 5.0, "thesis": "t"},
                {"symbol": "CCJ", "target_weight_pct": 0.0, "thesis": "close"},
            ],
        })},
        {"timestamp": "2026-12-09 14:40:00", "full_response": _fenced({
            "portfolio_view": "defensive", "reasoning_chain": {}, "targets": [],
        })},
    ]
    pm = _count_pm_signals(_db_mock({"portfolio_manager": rows}),
                           date(2026, 10, 1), date(2026, 12, 31))
    assert pm == {
        "n_sessions": 2,
        "n_targets_total": 3,
        "n_positive_weight_targets": 2,
        "n_zero_weight_targets": 1,
        "n_unparsed_weight_targets": 0,
        "n_decisions_total": 3,
    }
    # weight > 0 can be an add, a trim or a restated hold on a held name:
    # it must not be surfaced as a BUY count.
    assert "n_buy_decisions" not in pm


def test_pm_counter_buckets_sum_to_total_with_unparsed_weight():
    rows = [
        {"timestamp": "2026-12-10 14:40:00", "full_response": _fenced({
            "portfolio_view": "x", "reasoning_chain": {},
            "targets": [
                {"symbol": "MA", "target_weight_pct": 5.0},
                {"symbol": "V", "target_weight_pct": "five"},
                {"symbol": "CCJ", "target_weight_pct": 0},
            ],
        })},
    ]
    pm = _count_pm_signals(_db_mock({"portfolio_manager": rows}),
                           date(2026, 10, 1), date(2026, 12, 31))
    assert pm["n_unparsed_weight_targets"] == 1
    assert (pm["n_positive_weight_targets"] + pm["n_zero_weight_targets"]
            + pm["n_unparsed_weight_targets"]) == pm["n_targets_total"] == 3


def test_tech_activity_line_does_not_double_render_neutral(tmp_path):
    from src.agents.meta_reflector import _fmt_agent_activity
    db = _db_with_tech_rows(tmp_path, [_multi_chunk_log()])
    today = date.today()
    tech = _count_tech_signals(db, today - timedelta(days=30), today + timedelta(days=1))
    line = _fmt_agent_activity({"tech_analyst": tech})
    assert f"n_neutral={len(_ALL_SYMBOLS) - 6}" in line
    assert "n_hold" not in line


def test_pm_counter_keeps_legacy_decisions_rows():
    rows = [
        {"timestamp": "2026-03-10 14:40:00", "full_response": json.dumps({
            "decisions": [
                {"symbol": "NVDA", "action": "BUY"},
                {"symbol": "MU", "action": "SELL"},
            ],
        })},
    ]
    pm = _count_pm_signals(_db_mock({"portfolio_manager": rows}),
                           date(2026, 1, 1), date(2026, 3, 31))
    assert pm["n_sessions"] == 1
    assert pm["n_targets_total"] == 0
    assert pm["n_decisions_total"] == 2
    assert pm["n_buy_decisions"] == 1


def test_committed_settings_stage_only_for_evolution():
    """The one-cycle Q3 LIVE-APPLY is over: quarter-end meta must STAGE
    proposals (data/evolution/<period>/proposed_edits.json) for review,
    not auto-commit prompt edits. Flip dry_run only for a deliberate
    EVOLUTION_APPLY_SAVED run, then flip it back."""
    from pathlib import Path

    import yaml

    settings = yaml.safe_load(
        (Path(__file__).resolve().parent.parent / "config" / "settings.yaml").read_text()
    )
    assert settings["evolution"]["enabled"] is True
    assert settings["evolution"]["dry_run"] is True
