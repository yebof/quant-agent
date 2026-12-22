"""PM earnings section — tiered render (audit 2026-12 #8).

The full per-filing dump of every cached 10-Q/10-K was 87% of the PM input
(615k of 706k chars on 2026-12-11). Full blocks now go only to names the
PM can act on today; everything else is one condensed line.
"""
from datetime import date
from unittest.mock import patch

from src.agents.portfolio_manager import (
    EARNINGS_FREE_TEXT_CAP, EARNINGS_FULL_ITEM_CAP, EARNINGS_FULL_METRIC_CAP,
    EARNINGS_RECENT_GUIDANCE_CAP, PortfolioManagerAgent,
    _render_earnings_section,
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


def test_held_and_actionable_keep_full_blocks():
    sec = _section(_msg(_filings()))
    for sym in ("HELD", "TBUY", "TSELL"):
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
    assert "data: UNREAD" in old0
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


def test_recent_unactionable_filing_is_condensed_with_guidance():
    """Review of audit #8: the recency arm put 44-66 full blocks into the
    peak-season PM input. A fresh filing on a name the PM can't act on
    today gets the condensed line plus its guidance, not the full read."""
    sec = _section(_msg(_filings()))
    assert "### FRESH —" not in sec
    assert "### Recent filings (condensed" in sec
    recent = sec.split("### Recent filings (condensed")[1].split("\n### ")[0]
    lines = recent.splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith("- FRESH — "))
    assert "10-Q (2026-12-05): neutral (low)" in lines[i]
    g = lines[i + 1]
    assert g.startswith("  Guidance: Guidance text")
    assert len(g) <= len("  Guidance: ") + EARNINGS_RECENT_GUIDANCE_CAP
    # Old filings stay in the plain condensed tier.
    assert "- OLD0 — " not in recent


def test_recent_filing_without_sourced_guidance_has_no_guidance_line():
    ea = _ea("NOGUIDE", filing_date="2026-12-08")
    ea["analysis"]["guidance"] = "N/A"
    out = _render_earnings_section([ea], full_symbols=set(), as_of=AS_OF)
    assert "- NOGUIDE — " in out
    assert "Guidance:" not in out


def test_peak_season_recent_filings_stay_within_budget():
    """~60 fresh filings on unheld, non-actionable names (the 11/06 shape)
    must not balloon the section the way 66 full blocks (274k chars) did."""
    eas = [_ea(f"R{i}", filing_date="2026-12-08") for i in range(60)]
    out = _render_earnings_section(eas, full_symbols=set(), as_of=AS_OF)
    assert "### R0 —" not in out
    assert len(out) < 60 * 750, len(out)


def test_full_block_fields_are_capped():
    a = _analysis("BIG", truncated=False)
    a["revenue"]["total"] = "$10.0B headline; " + "derivation " * 100
    a["profitability"]["eps"] = "$1.10; " + "derivation " * 100
    a["guidance"] = "G " * 1000
    a["strategic_direction"]["key_initiatives"] = ["I " * 500] * 3
    a["strategic_direction"]["competitive_positioning"] = "C " * 500
    a["risk_flags"] = {"strategic_risks": ["S " * 500] * 2,
                       "operational_risks": ["O " * 500] * 2}
    ea = {"symbol": "BIG", "analysis": a, "is_new": False,
          "form_type": "10-Q", "filing_date": "2026-09-01"}
    out = _render_earnings_section([ea], full_symbols={"BIG"}, as_of=AS_OF)
    lines = {l.split(":")[0]: l for l in out.splitlines() if l.startswith("- ")}
    metrics = lines["- Filing metrics"]
    assert "Revenue $10.0B headline;" in metrics and "EPS $1.10;" in metrics
    assert len(metrics) < 5 * EARNINGS_FULL_METRIC_CAP + 120
    assert len(lines["- Competitive positioning"]) <= (
        len("- Competitive positioning: ") + EARNINGS_FULL_ITEM_CAP)
    assert len(lines["- Strategy"]) <= len("- Strategy: ") + 3 * (EARNINGS_FULL_ITEM_CAP + 2)
    assert len(lines["- Strategic risks"]) <= (
        len("- Strategic risks: ") + 2 * (EARNINGS_FULL_ITEM_CAP + 2))
    assert len(lines["- Filing guidance"]) < 700
    assert len(out) < 4600, len(out)   # uncapped: ~12k


def _flag(rev="$10.0B", eps="$1.10", gm="45%", om="20%", dq="Risk factors section was truncated."):
    from src.agents.portfolio_manager import _earnings_read_state
    return _earnings_read_state({
        "revenue": {"total": rev},
        "profitability": {"eps": eps, "gross_margin": gm, "operating_margin": om},
        "data_quality": dq,
    })


def test_read_state_comes_from_the_fields_not_the_caveat_text():
    """Every filing's data_quality mentions truncation (sections are capped by
    design), so matching that word flagged 119 of 119 filings the same."""
    no = "[UNSOURCED:truncated]"
    assert _flag() == "OK"
    assert _flag(rev=no, eps=no) == "UNREAD"
    assert _flag(rev=no) == "PARTIAL"
    assert _flag(eps="[UNSOURCED:not_in_filing] EPS is not in the excerpt") == "PARTIAL"
    assert _flag(gm=no, om=no) == "PARTIAL"
    # Banks report no gross margin; one missing margin is not a gap.
    assert _flag(gm="[UNSOURCED:not_in_filing]") == "OK"
    # A sourced figure that mentions an unsourced detail is sourced.
    assert _flag(rev="$949M; Q4 standalone is [UNSOURCED:truncated]") == "OK"
    # The analyst's own verdict stands.
    assert _flag(dq="PM should treat this as effectively unread.") == "UNREAD"


def test_read_state_handles_absent_fields():
    from src.agents.portfolio_manager import _earnings_read_state
    assert _earnings_read_state({}) == "UNREAD"
    assert _earnings_read_state({"revenue": None, "profitability": None}) == "UNREAD"


def test_pm_prompt_names_the_same_flags():
    from src.agents.portfolio_manager import PROMPT_PATH
    text = PROMPT_PATH.read_text()
    assert "TRUNCATED" not in text and "filing truncated" not in text
    for flag in ("`OK`", "`PARTIAL`", "`UNREAD`"):
        assert flag in text
