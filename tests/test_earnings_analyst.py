import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.agents.base import AgentResult
from src.agents.earnings_analyst import EarningsAnalystAgent
from src.data.earnings import EarningsReport


def _valid_analysis(report: EarningsReport) -> dict:
    return {
        "symbol": report.symbol,
        "form_type": report.form_type,
        "filing_date": report.filing_date,
        "revenue": {
            "total": "$10.0 billion",
            "yoy_growth": "+5%",
            "segments": [{"name": "Core", "revenue": "$8.0 billion", "growth": "+4%"}],
        },
        "profitability": {
            "gross_margin": "45%",
            "operating_margin": "20%",
            "net_income": "$2.0 billion",
            "eps": "$1.00 diluted",
        },
        "cash_flow": {
            "operating_cf": "$3.0 billion",
            "free_cf": "$2.5 billion",
            "capex": "$0.5 billion",
        },
        "balance_sheet": {
            "cash_and_equivalents": "$4.0 billion",
            "total_debt": "$1.0 billion",
            "assessment": "Healthy balance sheet",
        },
        "management_highlights": ["Demand remained stable across core products"],
        "guidance": "Management did not provide numeric guidance",
        "strategic_direction": {
            "key_initiatives": ["Expanding into cloud services"],
            "capital_allocation": "50% buybacks, 30% R&D, 20% debt reduction",
            "competitive_positioning": "Market leader with 35% share in core segment",
        },
        "risk_flags": {
            "strategic_risks": ["Cloud expansion faces entrenched competitors"],
            "operational_risks": ["FX volatility remains a headwind"],
        },
        "strategy_consistency": "Consistent with prior quarter — cloud expansion on track",
        "investment_implications": {
            "sentiment": "bullish",
            "conviction": "medium",
            "reasoning_chain": {
                "fundamental_quality": "Revenue +5% with margin expansion",
                "growth_trajectory": "Operating leverage building QoQ",
                "strategic_risks": "Cloud competition is real but execution on track",
                "management_execution": "Guidance hit, capex on plan",
                "valuation_context": "Trades at a reasonable forward multiple",
            },
            "key_thesis": "Margins expanded while demand remained resilient",
            "bull_case": "Operating leverage continues",
            "bear_case": "FX pressure worsens",
        },
        "data_quality": "Filing text complete through the financial statements and MD&A.",
    }


@pytest.fixture
def agent():
    with patch("anthropic.Anthropic"):
        yield EarningsAnalystAgent(api_key="test-key", model="claude-sonnet-4-6-20250514")


@pytest.fixture
def report(tmp_path):
    return EarningsReport(
        symbol="AAPL",
        form_type="10-Q",
        filing_date="2026-03-15",
        filing_path=str(tmp_path / "10-Q.html"),
        analysis_path=str(tmp_path / "AAPL" / "analysis_10-Q_2026-03-15.md"),
        text_excerpt="Revenue was $10.0 billion and operating cash flow was $3.0 billion.",
        is_new=True,
    )


def test_extract_text_compresses_standard_10q(tmp_path):
    """Full 10-Q with TOC + all standard sections → structured extraction path."""
    from src.data.earnings import EarningsDataProvider

    filler = "Lorem ipsum dolor sit amet consectetur. " * 50  # ~2000 chars
    html = f"""<html><body>
    <h1>Apple Inc. Q1 2026 Form 10-Q</h1>
    <div>Table of Contents: Item 1. Financial Statements ... Item 2. Management's Discussion and Analysis ... Item 1A. Risk Factors ...</div>
    {"Cover page filler filler filler. " * 400}
    <h2>CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS</h2>
    <p>Net sales: Products $113,743 Services $26,340. Total $140,083.
    Cost of sales 66,025 63,910. Gross margin 74,058 66,825.
    Research and development 8,268 7,696. Operating income $42,832.
    Net income $36,330 $33,916. Diluted EPS $2.40. {filler}</p>
    <h2>Item 2. Management's Discussion and Analysis of Financial Condition</h2>
    <p>Products revenue grew 8% YoY driven by iPhone. Services grew 14%.
    Gross margin expanded 120bps to 46.9%. Guidance implies mid-single-digit
    revenue growth in Q2. {filler}</p>
    <h2>Item 1A. Risk Factors</h2>
    <p>There have been no material changes to the risk factors disclosed in
    our 2025 Form 10-K. {filler}</p>
    </body></html>"""
    html_path = tmp_path / "test.html"
    html_path.write_bytes(html.encode())

    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    out = p._extract_text(str(html_path), max_chars=30000)
    assert "=== FINANCIAL STATEMENTS ===" in out
    assert "=== MDNA ===" in out
    assert "=== RISK FACTORS ===" in out
    assert "113,743" in out
    assert "iPhone" in out
    assert len(out) < len(html) / 2


def test_extract_text_handles_smart_apostrophe(tmp_path):
    """SEC filings commonly use the curly apostrophe U+2019 — regex must match it."""
    from src.data.earnings import EarningsDataProvider

    html = (
        "<html><body>"
        + ("x " * 8000)  # push past TOC threshold
        + "\nItem 2.\nManagement\u2019s Discussion and Analysis\n"
        + "<p>Revenue up 10%. " + ("Lorem ipsum. " * 200) + "</p>"
        + "\nItem 3. Quantitative disclosures\n"
        + "</body></html>"
    )
    html_path = tmp_path / "curly.html"
    html_path.write_bytes(html.encode())

    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    out = p._extract_text(str(html_path))
    # Whether structured or fallback path fires, the key content must be there.
    assert "Revenue up 10%" in out


def test_extract_text_falls_back_to_truncated_when_sections_sparse(tmp_path):
    """A filing with no recognizable section headers → fallback truncated text."""
    from src.data.earnings import EarningsDataProvider

    raw = "This is a filing without standard section markers. " * 4000
    html_path = tmp_path / "nohdr.html"
    html_path.write_bytes(f"<html><body>{raw}</body></html>".encode())

    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    out = p._extract_text(str(html_path), max_chars=5000)
    # No section markers, fallback path
    assert "===" not in out
    assert len(out) <= 5100  # 5000 + small tail marker
    assert "[... truncated ...]" in out


def test_extract_text_skips_toc_for_financial_statements(tmp_path):
    """R6 audit (May 2026): logs showed 58 filings where the regex for
    'Consolidated Statements of Operations' matched the internal TOC /
    Index to Financial Statements before reaching the actual table.
    Result was ~553 chars of TOC entries vs 10,000+ chars of real data.

    Pin: when a TOC entry occurs BEFORE the real section, skip_toc
    strategy picks the later (real) one. Affected real-world filings:
    PG / SBUX / V / ABT / AMZN / CAT / COP / LLY 10-Qs."""
    from src.data.earnings import EarningsDataProvider

    # TOC entry (within first 15K chars) then later real section past 15K.
    # The early "Consolidated Statements of Operations" is a TOC pointer
    # with only ~200 chars of body before the next "Item" stop marker —
    # short enough to be dropped by the >=150 char threshold normally, but
    # NOT short enough if any "Item X" stop is found just after.
    early_toc = (
        "<html><body>"
        "<h1>Procter & Gamble 10-Q</h1>\n"
        "INDEX TO CONSOLIDATED FINANCIAL STATEMENTS\n"
        "Consolidated Statements of Operations\n"
        "(page 3)\n"
        # Filler to push the real section past 15K
        + ("Lorem cover-page boilerplate text padding the front. " * 350)
        # Real financial statement past the 15K threshold
        + "\nCONSOLIDATED STATEMENTS OF OPERATIONS\n"
        + ("Net sales $21,737 Cost of products sold $10,392 "
           "Operating income $5,148 Net earnings $4,103 Diluted EPS $1.66. " * 30)
        + "\nItem 2. Management's Discussion and Analysis\n"
        + ("Sales growth was driven by Beauty +6% and Health +8%. " * 30)
        + "\nItem 3. Quantitative disclosures\n"
        "</body></html>"
    )
    html_path = tmp_path / "pg.html"
    html_path.write_bytes(early_toc.encode())

    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    out = p._extract_text(str(html_path), max_chars=30000)
    # The body of the financial_statements section must include the real
    # numerics, not just the TOC pointer.
    assert "Net sales $21,737" in out
    assert "Diluted EPS $1.66" in out
    assert "=== FINANCIAL STATEMENTS ===" in out


def test_extract_text_finds_financial_dense_region_on_fallback(tmp_path):
    """When structured extraction completely fails (filing layout that
    doesn't match any regex), fall back to the financial-data-rich
    region of the text rather than the front (which is typically
    cover page + XBRL boilerplate for iXBRL 10-Qs)."""
    from src.data.earnings import EarningsDataProvider

    # Front-loaded XBRL/cover boilerplate (no $-amount density), then a
    # rich financial table in the middle. No section headers anywhere
    # to defeat structured extraction entirely.
    boilerplate_front = (
        "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax "
        "contextRef=ctx_2026_q1 dimension=member dei:DocumentType "
        "ifrs-full:Assets fair-value-hierarchy Level1 Level2 Level3 "
    ) * 200
    rich_middle = (
        "Net sales $45,123 Operating income $12,456 Net income $9,876 "
        "Total assets $250,000 Cash $30,000 Diluted EPS $4.32 "
        "Free cash flow $11,234 Capital expenditures $(1,500) "
    ) * 100
    quiet_tail = "Signatures. Exhibit list. Other boilerplate. " * 200

    body = boilerplate_front + rich_middle + quiet_tail
    html_path = tmp_path / "ixbrl.html"
    html_path.write_bytes(f"<html><body>{body}</body></html>".encode())

    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    out = p._extract_text(str(html_path), max_chars=10000)
    # Output must contain the rich-middle financial numbers, NOT the
    # XBRL boilerplate that dominated the front.
    assert "Net sales $45,123" in out
    assert "Diluted EPS $4.32" in out


def test_find_financial_dense_region_preserves_head_when_no_obvious_winner(tmp_path):
    """Tuning guard: if every chunk has similar low financial density
    (e.g., filing is genuinely all narrative — possibly a stub or an
    amendment with no statements), don't relocate. Returning 0 keeps
    backward compat behavior."""
    from src.data.earnings import EarningsDataProvider

    flat = "narrative text with no dollar figures or financial tables. " * 2000
    idx = EarningsDataProvider._find_financial_dense_region(flat, window=5000)
    assert idx == 0


def test_earnings_analyst_accepts_valid_analysis(agent, report):
    agent.run = MagicMock(
        return_value=AgentResult(
            raw_text=json.dumps(_valid_analysis(report)),
            tokens_used=123,
            model="test-model",
        )
    )

    analysis, _ = agent._analyze_new(report)

    assert analysis is not None
    assert analysis["symbol"] == "AAPL"
    assert analysis["investment_implications"]["sentiment"] == "bullish"


def test_earnings_analyst_rejects_metadata_mismatch(agent, report):
    bad = _valid_analysis(report)
    bad["symbol"] = "TSLA"
    agent.run = MagicMock(
        return_value=AgentResult(
            raw_text=json.dumps(bad),
            tokens_used=123,
            model="test-model",
        )
    )

    analysis, _ = agent._analyze_new(report)

    assert analysis is None


def test_earnings_analyst_rejects_invalid_cached_analysis(agent, report):
    bad = _valid_analysis(report)
    bad["filing_date"] = "2026-03-16"

    analysis_path = Path(report.analysis_path)
    analysis_path.parent.mkdir(parents=True, exist_ok=True)
    analysis_path.write_text(
        "# Cached analysis\n\n```json\n" + json.dumps(bad, indent=2) + "\n```\n"
    )

    assert agent._load_analysis(report) is None


# ===========================================================================
# Atomic write tests — _save_analysis must not leave a half-written .md
# ===========================================================================

def test_save_analysis_writes_atomically_via_tmp_rename(agent, report, tmp_path):
    """The save path must use tmp+rename so a SIGKILL mid-write can never
    leave a half-written markdown that _load_analysis would treat as a
    corrupt cache → record_failure() → permanent abandonment after 3 ticks.

    Verifies: after _save_analysis completes, the target file exists and
    contains the expected content. A direct write_text would also pass
    this test — so we additionally verify the .tmp file is cleaned up.
    """
    final_path = tmp_path / "analysis_10-Q_2026-03-15.md"
    valid = _valid_analysis(report)

    agent._save_analysis(str(final_path), report, valid)

    assert final_path.exists()
    assert final_path.with_suffix(final_path.suffix + ".tmp").exists() is False, (
        "tmp file must be renamed away; leftover .tmp suggests non-atomic write"
    )
    body = final_path.read_text()
    assert "# AAPL 10-Q Analysis (2026-03-15)" in body
    assert "Sentiment: bullish" in body
    assert "```json" in body


def test_save_analysis_cleans_tmp_on_rename_failure(agent, report, tmp_path, monkeypatch):
    """If os.replace fails (disk full, permissions, racing rmdir), the
    tmp file must be cleaned up and the exception re-raised — never
    leave both the tmp file AND no canonical file on disk where the
    next session's manifest sync would fall into an ambiguous state.
    """
    final_path = tmp_path / "analysis_10-Q_2026-03-15.md"
    valid = _valid_analysis(report)

    real_replace = __import__("os").replace

    def boom(_src, _dst):
        raise OSError("simulated disk full")

    monkeypatch.setattr("src.agents.earnings_analyst.os.replace", boom)

    with pytest.raises(OSError, match="simulated disk full"):
        agent._save_analysis(str(final_path), report, valid)

    assert final_path.exists() is False, "final file must NOT be created on rename failure"
    assert final_path.with_suffix(final_path.suffix + ".tmp").exists() is False, (
        "tmp file must be cleaned up on failure; leftover tmp would confuse next run"
    )


# --- 2026-12 audit: TOC-landed sections (real iXBRL 10-Q fixtures) --------
#
# Fixtures are the cleaned text of real 10-Qs from data/earnings/, one
# <div> per text line (gzip) — `_extract_text` sees exactly the same text it
# saw on the original filing. In all three the pre-fix extractor fed the LLM
# table-of-contents fragments (0 financial numerics) for financials + MD&A.

import gzip as _gzip
import re as _re
from pathlib import Path as _Path

_FIXTURES = _Path(__file__).parent / "fixtures" / "earnings"
_NUM_RE = _re.compile(r"\$[\d,]+(?:\.\d+)?|\d{1,3}(?:,\d{3})+|\(\d{1,3}(?:,\d{3})*\)")


def _sections(out: str) -> dict[str, str]:
    parts = _re.split(r"(=== [A-Z ]+ ===)", out)
    return {parts[i].strip("= ").strip(): parts[i + 1] for i in range(1, len(parts), 2)}


_FIXTURE_OUT: dict[str, str] = {}


def _extract_fixture(tmp_path, name: str) -> str:
    """Parse each (large) fixture once per test session."""
    if name not in _FIXTURE_OUT:
        from src.data.earnings import EarningsDataProvider
        html_path = tmp_path / name.replace(".gz", "")
        html_path.write_bytes(_gzip.decompress((_FIXTURES / name).read_bytes()))
        p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
        _FIXTURE_OUT[name] = p._extract_text(str(html_path))
    return _FIXTURE_OUT[name]


@pytest.mark.parametrize("name,revenue_marker", [
    ("MA_10-Q_2026-10-29.html.gz", "Net Revenue"),
    ("MRVL_10-Q_2026-12-01.html.gz", "Net revenue"),
    ("TJX_10-Q_2026-12-01.html.gz", "Net sales"),
])
def test_extract_text_real_10q_financials_are_statements_not_toc(tmp_path, name, revenue_marker):
    out = _extract_fixture(tmp_path, name)
    secs = _sections(out)
    fin = secs["FINANCIAL STATEMENTS"]
    # Real income statement: dozens of figures and the revenue line.
    assert len(_NUM_RE.findall(fin)) >= 50
    assert revenue_marker in fin
    # MD&A is the real narrative, not a TOC line + page number.
    mdna = secs["MDNA"]
    assert len(mdna) > 5000
    assert not _re.match(r"\s*and analysis of financial condition and results of operations\s*\n\d+\n",
                         mdna, _re.I)


def test_extract_text_mrvl_picks_statement_over_adjacent_toc_entry(tmp_path):
    """MRVL's TOC entry sits ~2.7K chars before the real statement, so a
    plain 'numerics in the next 3K chars' ranking favoured the TOC. The
    body validation must still land on the statement."""
    out = _extract_fixture(tmp_path, "MRVL_10-Q_2026-12-01.html.gz")
    fin = _sections(out)["FINANCIAL STATEMENTS"]
    assert fin.lstrip().startswith("(In millions, except per share amounts)")


def test_extract_text_ma_mdna_survives_running_page_headers(tmp_path):
    """MA repeats 'PART I / ITEM 2. MANAGEMENT'S DISCUSSION ...' on every
    page; those running headers must not cut MD&A at the first page break."""
    out = _extract_fixture(tmp_path, "MA_10-Q_2026-10-29.html.gz")
    mdna = _sections(out)["MDNA"]
    assert "[... section truncated ...]" in mdna     # ran past the 12K cap


def test_extract_key_sections_rejects_toc_only_financials(tmp_path):
    from src.data.earnings import EarningsDataProvider
    toc = (
        "Index to consolidated financial statements\n"
        "Consolidated Statements of Operations\n3\n"
        "Consolidated Balance Sheets\n4\n"
        "Consolidated Statements of Cash Flows\n5\n"
    )
    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    assert "financial_statements" not in p._extract_key_sections(toc + "x " * 200)


def test_extract_text_toc_financials_use_dense_region_and_keep_mdna(tmp_path):
    """Per-section fallback: the only 'Statements of Operations' heading is
    a TOC entry, but MD&A is a real section. Output keeps the structured
    MD&A AND substitutes the dense numeric region for the financials —
    neither the TOC fragment nor the MD&A-less 30k whole-document slice."""
    from src.data.earnings import EarningsDataProvider
    filler = "Cover page and forward-looking statement boilerplate. " * 300
    table = "".join(
        f"Line item {i} $1{i:02d},{i:03d} $9{i:02d},{i:03d} (1,{i:03d})\n" for i in range(60)
    )
    html = (
        "<html><body>\n"
        "<div>Table of Contents</div>\n"
        "<div>Consolidated Statements of Operations</div><div>3</div>\n"
        "<div>Item 2.</div><div>Management's Discussion and Analysis</div><div>20</div>\n"
        "<div>Item 3.</div><div>Quantitative and Qualitative Disclosures</div><div>30</div>\n"
        f"<div>{filler}</div>\n"
        f"<div>{table}</div>\n"
        "<div>Item 2. Management's Discussion and Analysis of Financial Condition</div>\n"
        + "<div>Revenue grew 21% on cloud ARR of $2.1 billion; guidance raised. "
        + ("Segment commentary continues here. " * 120) + "</div>\n"
        "<div>Item 3. Quantitative and Qualitative Disclosures</div>\n"
        "<div>Market risk is unchanged.</div>\n"
        "</body></html>"
    )
    html_path = tmp_path / "toc_fin.html"
    html_path.write_text(html)
    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    out = p._extract_text(str(html_path), max_chars=30000)
    secs = _sections(out)
    assert "FINANCIAL STATEMENTS" in secs and "MDNA" in secs
    assert "$100,000" in secs["FINANCIAL STATEMENTS"]
    assert "cloud ARR" in secs["MDNA"]


def test_extract_text_long_risk_factors_no_longer_masks_missing_financials(tmp_path):
    """Pre-fix, the ≥3K structured gate looked only at total length, so a
    long risk-factors body alone counted as 'structured' and the
    financial-dense fallback never ran. Without any usable financials (and
    no MD&A), the whole-document dense slice must be used."""
    from src.data.earnings import EarningsDataProvider
    front = "us-gaap:Revenues contextRef dei:DocumentType boilerplate " * 400
    rich = "Net sales $45,123 Operating income $12,456 Net income $9,876 " * 150
    risk = "Item 1A. Risk Factors\n" + ("Competition and supply risks are material. " * 150)
    html_path = tmp_path / "risk_only.html"
    html_path.write_text(f"<html><body><div>{front}</div><div>{rich}</div><div>{risk}</div></body></html>")
    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    out = p._extract_text(str(html_path), max_chars=10000)
    assert "=== RISK FACTORS ===" not in out
    assert "Net sales $45,123" in out
