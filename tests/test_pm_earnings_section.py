"""PM earnings section — tiered render (audit 2026-12 #8).

The full per-filing dump of every cached 10-Q/10-K was 87% of the PM input
(615k of 706k chars on 2026-12-11). Full blocks now go only to names the
PM can act on today; everything else is one condensed line.
"""
from datetime import date
from unittest.mock import patch

from src.agents.portfolio_manager import (
    EARNINGS_FREE_TEXT_CAP, PortfolioManagerAgent, _render_earnings_section,
)
from src.models import Position, TechAnalysisResult, TechReasoningChain

AS_OF = date(2026, 12, 11)
LONG = "Truncated excerpt caveat. " * 120   # ~3k chars, like real Opus output


def _analysis(sym: str, *, truncated: bool = True, sentiment="neutral",
              conviction="low") -> dict:
    trunc = "[UNSOURCED:truncated]"
    return {
        "symbol": sym,
        "revenue": {"total": trunc if truncated else "$10.0B",
                    "yoy_growth": trunc if truncated else "+12%"},
        "profitability": ({"gross_margin": trunc, "operating_margin": trunc,
                           "eps": trunc} if truncated else
                          {"gross_margin": "45%", "operating_margin": "20%",
                           "eps": "$1.10"}),
        "guidance": "Guidance text " * 20,
        "strategic_direction": {
            "key_initiatives": ["initiative A " * 10, "initiative B " * 10],
            "competitive_positioning": "positioning " * 20,
        },
        "risk_flags": {"strategic_risks": ["risk s " * 20],
                       "operational_risks": ["risk o " * 20]},
        "strategy_consistency": "STRATCONS " + LONG,
        "investment_implications": {
            "sentiment": sentiment, "conviction": conviction,
            "key_thesis": f"{sym} thesis " + "detail " * 40,
        },
        "data_quality": ("DQ excerpt truncated; " + LONG) if truncated
        else "Complete filing text supplied.",
    }


def _ea(sym, filing_date="2026-09-01", **kw) -> dict:
    return {"symbol": sym, "analysis": _analysis(sym, **kw), "is_new": False,
            "form_type": "10-Q", "filing_date": filing_date}


def _ta(sym, rating):
    sell = rating in ("sell", "strong_sell")
    return TechAnalysisResult(
        symbol=sym, rating=rating, entry_price=100.0,
        stop_loss=105.0 if sell else 95.0,
        reference_target=90.0 if sell else 115.0, reasoning="r",
        reasoning_chain=TechReasoningChain(
            trend="x", momentum="x", volatility="x", volume="x",
            support_resistance="x"),
    )


def _filings():
    eas = [_ea(f"OLD{i}") for i in range(40)]            # stale, unheld, neutral
    eas += [
        _ea("HELD"),                                       # held position
        _ea("TBUY"), _ea("TSELL"),                         # actionable Tech today
        _ea("TNEU"),                                       # neutral Tech, old filing
        _ea("FRESH", filing_date="2026-12-05"),            # ≤10 days old
        _ea("CLEAN", truncated=False, sentiment="bullish", conviction="medium"),
        {"symbol": "QUEUED", "analysis": None, "is_new": True, "queued": True,
         "form_type": "10-Q", "filing_date": "2026-12-11"},
    ]
    return eas


def _msg(eas):
    positions = [Position(symbol="HELD", qty=10, avg_entry=100.0,
                          current_price=100.0, market_value=1000.0,
                          unrealized_pnl=0.0, sector="Technology")]
    analyses = [_ta("TBUY", "buy"), _ta("TSELL", "strong_sell"),
                _ta("TNEU", "neutral")]
    with patch("anthropic.Anthropic"):
        agent = PortfolioManagerAgent(api_key="t", model="claude-opus-4-6")
        return agent.build_user_message(
            analyses=analyses, positions=positions, macro_analysis=None,
            cash_balance=5000.0, total_value=10000.0,
            earnings_analyses=eas, as_of_date=AS_OF,
        )


def _section(msg: str) -> str:
    start = msg.index("## Earnings Analysis")
    end = msg.index("\n## ", start + 5)
    return msg[start:end]


def test_section_shrinks_vs_full_dump():
    eas = _filings()
    tiered = _section(_msg(eas))
    every_full = _render_earnings_section(
        eas, full_symbols={e["symbol"] for e in eas}, as_of=AS_OF)
    assert len(tiered) < len(every_full) * 0.25, (len(tiered), len(every_full))


def test_held_actionable_and_recent_keep_full_blocks():
    sec = _section(_msg(_filings()))
    for sym in ("HELD", "TBUY", "TSELL", "FRESH"):
        assert f"### {sym} — 10-Q" in sec, sym
    # Full block content is present for those names...
    held_block = sec.split("### HELD — 10-Q")[1].split("\n### ")[0]
    assert "- Filing guidance:" in held_block
    assert "- Strategic risks:" in held_block
    # ...but the long free-text paragraphs are capped.
    cons = next(l for l in held_block.splitlines() if l.startswith("- Strategy consistency:"))
    dq = next(l for l in held_block.splitlines() if l.startswith("- Data quality:"))
    assert len(cons) <= len("- Strategy consistency: ") + EARNINGS_FREE_TEXT_CAP
    assert len(dq) <= len("- Data quality: ") + EARNINGS_FREE_TEXT_CAP
    assert cons.endswith("…") and dq.endswith("…")


def test_other_filings_are_one_line():
    sec = _section(_msg(_filings()))
    assert "### Other cached filings (condensed" in sec
    for sym in ("OLD0", "OLD39", "TNEU", "CLEAN"):
        assert f"### {sym} —" not in sec, sym
        lines = [l for l in sec.splitlines() if l.startswith(f"- {sym} — ")]
        assert len(lines) == 1, sym
    old0 = next(l for l in sec.splitlines() if l.startswith("- OLD0 — "))
    assert "10-Q (2026-09-01): neutral (low)" in old0
    assert "data: TRUNCATED" in old0
    assert "UNSOURCED" not in old0       # unsourced revenue is omitted
    assert "Rev " not in old0
    clean = next(l for l in sec.splitlines() if l.startswith("- CLEAN — "))
    assert "bullish (medium)" in clean
    assert "Rev $10.0B (YoY +12%)" in clean
    assert "data: OK" in clean
    thesis = clean.split(" | ")[2]
    assert len(thesis) <= 120


def test_queued_placeholder_rendered_verbatim():
    """PM prompt Step 3's 5% hard cap depends on this exact wording."""
    sec = _section(_msg(_filings()))
    assert (
        "### QUEUED — 10-Q (2026-12-11) [JUST FILED — analysis in progress, "
        "not yet ready for this run]\n- Discount any prior-quarter cached data "
        "for QUEUED accordingly." in sec
    )


def test_new_filing_with_analysis_gets_full_block():
    ea = _ea("NEWONE")
    ea["is_new"] = True
    out = _render_earnings_section([ea], full_symbols=set(), as_of=AS_OF)
    assert "### NEWONE — 10-Q (2026-09-01) [new filing]" in out


def test_no_filings_message_unchanged():
    out = _render_earnings_section([], full_symbols=set(), as_of=AS_OF)
    assert out == "## Earnings Analysis\nNo recent earnings filings available."
