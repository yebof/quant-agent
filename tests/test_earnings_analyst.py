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


@pytest.mark.parametrize("name,first_line,lines", [
    # Heading split inside a word: "CONDENSED CONSOLIDATED S|TATEMENTS OF OPERATIONS".
    ("ORCL_10-Q_2026-12-15.html.gz", "For the Three and Six Months Ended",
     ["Cloud", "Total operating expenses", "Net income"]),
    # "STATEMENTS|OF|CONSOLIDATED|INCOM|E", with 16.5K zero-width characters.
    ("DE_10-K_2026-12-17.html.gz", "For the Years Ended",
     ["Net sales", "Cost of sales", "Net Income Attributable to Deere"]),
    # "Consolidated Condensed Statements of Operations".
    ("OXY_10-Q_2026-11-09.html.gz", "Occidental Petroleum Corporation",
     ["Net sales", "Oil and gas"]),
    # Single "Consolidated Statement of Comprehensive Income"; the subsidiaries'
    # "Statement of Net Income" pages follow it and must not win.
    ("WMB_10-Q_2026-11-02.html.gz", "(Unaudited)",
     ["Service revenues", "Product sales", "per-share amounts"]),
])
def test_extract_text_finds_primary_statement_under_unusual_heading(
        tmp_path, name, first_line, lines):
    out = _extract_fixture(tmp_path, name)
    fin = _sections(out)["FINANCIAL STATEMENTS"]
    fin = " ".join(fin.split())
    assert fin.startswith(first_line)
    for line in lines:
        assert line in fin[:6000]
    assert not _re.search("[\u200b\u2060\ufeff]", out)


def test_extract_text_income_statement_title_ignores_prose_mentions(tmp_path):
    """MSFT / COP / MS title it "Income Statements". Its prose uses the words
    too ("income statement line items ..."), before a denser table."""
    from src.data.earnings import EarningsDataProvider
    note = ("The standard requires disaggregation, in a separate note, of certain "
            "income statement captions, in millions, for the years ended June 30\n"
            + "".join(f"Row {i}\n1,{i:03d}\n2,{i:03d}\n" for i in range(40)))
    stmt = ("INCOME STATEMENTS\n(In millions, except per share amounts)\n"
            "Three Months Ended\nRevenue\n$\n778\n"
            + "".join(f"Line {i}\n9,{i:03d}\n" for i in range(20)))
    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    fin = p._extract_key_sections(note + stmt)["financial_statements"]
    assert fin.startswith("(In millions, except per share amounts)")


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


# --- review fix: window-cut page numbers + prose mentions (AAPL 10-Q shape) --

def _aapl_like_10q_text() -> str:
    """Trimmed shape of AAPL's 10-Q (2026-07-31): the statement heading's
    300-char caption window ends mid-year ('June 28,\\n202|5'), and a notes
    paragraph later mentions the statement mid-sentence right before a
    small 'Three Months Ended' table."""
    dates = "Three Months Ended\nNine Months Ended\nJune 27,\n2026\nJune 28,\n2025\nJune 27,\n2026\nJune 28,\n2025\n"
    statement = (
        "CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS (Unaudited)\n"
        "(In millions, except number of shares, which are reflected in thousands, and per-share amounts)\n"
        + dates
        + "Net sales:\nProducts\n$\n78,678\n$\n66,613\n$\n272,629\n$\n233,287\n"
        "Services\n30,739\n27,423\n91,728\n80,408\n"
        "Total net sales\n109,417\n94,036\n364,357\n313,695\n"
        "Total cost of sales\n54,647\n50,318\n185,575\n166,835\n"
        "Gross margin\n54,770\n43,718\n178,782\n146,860\n"
    )
    notes = (
        "Note 10 – Share-Based Compensation\n"
        "The following table shows share-based compensation expense and the related income tax "
        "benefit included in the Condensed Consolidated Statements of Operations for the three- "
        "and nine-month periods ended June 27, 2026 and June 28, 2025 (in millions):\n"
        + dates
        + "Share-based compensation expense\n$\n3,401\n$\n3,168\n$\n10,523\n$\n9,680\n"
        "Income tax benefit\n$\n(1,122)\n$\n(795)\n$\n(3,210)\n$\n(2,544)\n"
        "Share-based compensation expense, net of tax\n$\n2,279\n$\n2,373\n$\n7,313\n$\n7,136\n"
    )
    return ("Apple Inc.\nFORM 10-Q\n" + "Cover page boilerplate.\n" * 40
            + "PART I — FINANCIAL INFORMATION\nItem 1.\nFinancial Statements\n"
            + statement + "Notes to Condensed Consolidated Financial Statements\n"
            + "Narrative note text.\n" * 30 + notes)


def test_statement_heading_survives_window_cut_mid_year(tmp_path):
    """The 200-char page-number window used to end on 'June 28,\\n202'; the
    `$` anchor matched the slice end, '202' read as a TOC page number, the
    real heading dropped out of tier 1 and the share-based-comp note won."""
    from src.data.earnings import (
        EarningsDataProvider, _PAGE_NUMBER_LINE_RE, _whole_lines,
    )
    text = _aapl_like_10q_text()
    heading = text.index("CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS")
    end = heading + len("CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS")
    # Precondition: the raw 200-char slice really is cut inside a year.
    assert _PAGE_NUMBER_LINE_RE.search(text[end:end + 200])
    assert not _PAGE_NUMBER_LINE_RE.search(_whole_lines(text, end, 200))

    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    fin = p._extract_key_sections(text)["financial_statements"]
    assert fin.startswith("(Unaudited)\n(In millions")
    assert "Total net sales" in fin


def test_prose_mention_never_outranks_a_heading_line(tmp_path):
    """Even when the heading has no caption at all (tier 2), a mid-sentence
    mention followed by a dense notes table must not win."""
    from src.data.earnings import EarningsDataProvider
    text = _aapl_like_10q_text().replace(
        "CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS (Unaudited)\n"
        "(In millions, except number of shares, which are reflected in thousands, and per-share amounts)\n"
        "Three Months Ended\nNine Months Ended\n",
        "CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS\n", 1,
    )
    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    fin = p._extract_key_sections(text)["financial_statements"]
    assert "Total net sales" in fin
    assert "Share-based compensation expense" not in fin[:200]


def test_prose_mention_still_used_when_no_heading_validates(tmp_path):
    """Tier 3 keeps the old density fallback: with only a TOC entry and a
    prose mention, the dense prose-adjacent table beats the TOC."""
    from src.data.earnings import EarningsDataProvider
    toc = "Condensed Consolidated Statements of Operations\n3\nBalance Sheets\n4\n"
    note = ("Lease cost recognized in our consolidated statements of operations is "
            "summarized as follows (in millions):\n"
            + "".join(f"Item cost {i}\n1,{i:03d}\n2,{i:03d}\n" for i in range(10)))
    p = EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    text = toc + "filler line\n" * 50 + "Item 5. Other Information\n" + note
    fin = p._extract_key_sections(text)["financial_statements"]
    assert fin.startswith("is summarized as follows")


@pytest.mark.parametrize("text,length,expected", [
    ("abc\nJune 28,\n2025\n", 14, "abc\nJune 28,"),   # cut inside '2025'
    ("abc\nJune 28,\n2025\n", 13, "abc\nJune 28,"),   # window ends on '\n'
    ("abc\n12\n", 100, "abc\n12\n"),                  # window past the end
    ("no newline here", 5, ""),                       # one partial line
])
def test_whole_lines_drops_trailing_partial_line(text, length, expected):
    from src.data.earnings import _whole_lines
    assert _whole_lines(text, 0, length) == expected


@pytest.mark.parametrize("line,own", [
    ("CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS (Unaudited)", True),
    ("UNAUDITED CONDENSED CONSOLIDATED STATEMENTS OF INCOME", True),
    ("Johnson & Johnson and subsidiaries consolidated statements of earnings", True),
    ("Consolidated Statements of Earnings for the years ended January 31, 2026, 2025 and 2024", True),
    ("Lease cost recognized in our consolidated statements of operations is summarized as follows (in millions):", False),
    ("The following tables present the amounts affecting the Unaudited Condensed Consolidated Statements of Income:", False),
    ("benefit included in the Condensed Consolidated Statements of Operations for the three- and nine-month periods ended June 27, 2026 and June 28, 2025 (in millions):", False),
])
def test_on_own_line_separates_headings_from_prose(line, own):
    import re as _r
    from src.data.earnings import _on_own_line
    text = "before\n" + line + "\nafter"
    m = _r.search(r"(?i)(?:condensed\s+)?consolidated\s+statements?\s+of\s+(?:operations?|income|earnings)", text)
    assert _on_own_line(text, m) is own
