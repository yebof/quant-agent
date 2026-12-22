"""The evening filings section must hold this session's filings, dated — not
the ~110 cached analyses going back months (2026-12-21: 17k characters under
"Today's Earnings Filings" on a day with no filing)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.models import MissedOpportunitySnapshot, Position


def _filing(symbol, filing_date, form="10-Q", sentiment="bullish", thesis="Margins up"):
    return {"symbol": symbol, "form_type": form, "filing_date": filing_date, "is_new": False,
            "analysis": {"investment_implications": {
                "sentiment": sentiment, "conviction": "high", "key_thesis": thesis}}}


def _section(earnings, positions=(), missed=(), session_date="2026-12-21"):
    from src.agents.evening_analyst import EveningAnalystAgent
    with patch("anthropic.Anthropic"):
        agent = EveningAnalystAgent(api_key="t", model="claude-opus-4-6")
    msg = agent.build_user_message(
        positions=list(positions), macro_summary={}, total_value=1.0, daily_pnl=0.0,
        daily_return_pct=0.0, earnings_analyses=earnings,
        missed_ops_snapshots=list(missed), session_date=session_date)
    start = msg.index("## Earnings Filings")
    return msg[start:msg.index("## Thesis Health Review")]


def _held(symbol):
    return Position(symbol=symbol, qty=1, avg_entry=1, current_price=1,
                    market_value=1, unrealized_pnl=0, sector="Technology")


def _mover(symbol):
    return MissedOpportunitySnapshot(
        symbol=symbol, move_pct=-12.0, window_days=5, held_during_window=False,
        had_ta_signal=False, had_news_signal=False, had_earnings_signal=False,
        source="universe")


def test_only_the_last_two_trading_days_are_listed_with_form_and_date():
    # Monday 12-21: Friday is the previous trading day, Thursday is not.
    text = _section([
        _filing("AAPL", "2026-11-03", "10-K"), _filing("DE", "2026-12-17", "10-K"),
        _filing("MU", "2026-12-18"), _filing("NKE", "2026-12-21", sentiment="bearish"),
    ])
    assert "- MU: 10-Q filed 2026-12-18 — bullish (high) — Margins up" in text
    assert "- NKE: 10-Q filed 2026-12-21 — bearish (high) — Margins up" in text
    assert "AAPL" not in text and "DE:" not in text


def test_a_market_holiday_does_not_use_up_a_trading_day():
    text = _section([_filing("MU", "2026-12-24")], session_date="2026-12-28")
    assert "- MU: 10-Q filed 2026-12-24" in text


def test_older_filings_stay_as_a_compact_dated_list_for_relevant_names():
    text = _section(
        [_filing("AAPL", "2026-11-03", "10-K"), _filing("FLNC", "2026-11-23", "10-K", "bearish"),
         _filing("KO", "2026-10-27"), _filing("MU", "2026-12-18")],
        positions=[_held("AAPL"), _held("MU")], missed=[_mover("FLNC")])
    older = text.split("Latest older filing")[1]
    assert "- AAPL: 10-K filed 2026-11-03 — bullish (high)\n" in older
    assert "- FLNC: 10-K filed 2026-11-23 — bearish (high)" in older
    assert "MU" not in older and "KO" not in text


def test_queued_filing_is_kept_whatever_its_date():
    text = _section([{"symbol": "ORCL", "analysis": None, "is_new": True, "queued": True,
                      "form_type": "10-Q", "filing_date": "2026-12-15"}])
    assert "- ORCL: JUST FILED 10-Q (2026-12-15) — analysis still running" in text


def test_empty_and_old_only_inputs_say_no_filings():
    assert "No filings today." in _section([])
    assert "No filings today." in _section([_filing("AAPL", "2026-11-03")])
    # an entry without a readable date is not presented as new
    assert "No filings today." in _section([_filing("AAPL", None)])


def test_replay_can_pin_the_session_date():
    from src.agents.evening_analyst import EveningAnalystAgent
    with patch("anthropic.Anthropic"):
        agent = EveningAnalystAgent(api_key="t", model="claude-opus-4-6")
    agent.run = MagicMock(return_value=SimpleNamespace(parse_json=lambda: None))
    agent.analyze(positions=[], macro_summary={}, total_value=1.0, daily_pnl=0.0,
                  daily_return_pct=0.0, session_date="2026-12-21")
    assert agent.run.call_args.kwargs["session_date"] == "2026-12-21"
