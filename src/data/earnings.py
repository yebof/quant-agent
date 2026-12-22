"""SEC EDGAR earnings data provider.

Downloads 10-Q and 10-K filings, extracts text, and tracks what's been fetched
via a local manifest so filings are only downloaded once.
"""

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import date, timedelta

from src.util.time import et_now, et_today
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError

from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

SEC_BASE = "https://data.sec.gov"
SEC_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
# SEC fair-access policy asks every client to declare a real organisation /
# contact in its User-Agent ("Sample Company Name AdminContact@<domain>")
# and blocks undeclared ones. The operator's real value lives in the local
# .env as SEC_USER_AGENT — never in the repo. The placeholder below is only
# a fallback, and using it logs one WARNING per process.
USER_AGENT = "quant-agent research@example.com"  # fallback placeholder
_sec_ua_warned = False


def _sec_user_agent() -> str:
    """User-Agent for SEC requests: env SEC_USER_AGENT, else the placeholder
    (with a single warning per process)."""
    global _sec_ua_warned
    ua = (os.environ.get("SEC_USER_AGENT") or "").strip()
    if ua:
        return ua
    if not _sec_ua_warned:
        _sec_ua_warned = True
        logger.warning(
            "SEC_USER_AGENT is not set — SEC EDGAR requests use the placeholder "
            "User-Agent %r. Set SEC_USER_AGENT=\"<org or name> <contact email>\" "
            "in .env (SEC fair-access policy).", USER_AGENT,
        )
    return USER_AGENT
REQUEST_DELAY = 0.12  # SEC rate limit: 10 req/s

# ETFs don't have SEC 10-Q/10-K filings — skip them at the entry point to
# avoid wasting CIK lookups + retry budget on something that will always
# fail. Keep this list in sync with `config/settings.yaml:trading.universe`
# whenever a new ETF is added there.
ETFS = {"SPY", "QQQ", "IWM", "DIA", "XLF", "XLE", "XLV", "XLI", "XLP",
        "XLY", "XLU", "XLRE", "XLB", "SMH", "SOXX", "DRAM", "CHPX",
        "SH", "SDS", "PSQ", "SQQQ",
        # 2026-09-24 universe expansion: macro / international / thematic
        "GLD", "TLT", "IBIT", "EFA", "EEM", "FXI", "INDA", "EWJ", "XBI", "URA",
        # cash-sweep vehicles
        "SGOV", "BOXX"}


# Financial-table numerics: `$1,234`, bare comma thousands `1,234,567`,
# parenthesized negatives `(123)`. Dense in statements, ~absent in cover
# pages, TOCs and XBRL boilerplate. Shared by the dense-region fallback and
# the per-section validators below.
_FIN_NUMERIC_RE = re.compile(r"\$[\d,]+(?:\.\d+)?|\d{1,3}(?:,\d{3})+|\(\d{1,3}(?:,\d{3})*\)")
# A located financial_statements body with fewer numerics than this is a
# table-of-contents fragment, not a statement (2026-12 audit: 68/204 filings
# fed the LLM a 200-2,700-char TOC as "FINANCIAL STATEMENTS", 0 numbers).
_MIN_FIN_NUMERIC_TOKENS = 10
# Window after a heading used to rank financial-statement candidates.
_FIN_DENSITY_WINDOW = 3000
# A narrative heading (MD&A / Risk Factors) followed by another Item heading
# within this many chars is a TOC / page-navigation entry, not the section.
_NARRATIVE_MIN_LEAD = 120
# Caption lines that open a primary financial statement.
_STATEMENT_CAPTION_RE = re.compile(
    r"(?i)\bunaudited\b|\bin\s+(?:millions|thousands|billions)\b|"
    r"\b(?:months|weeks|quarters?|years?)\s+ended\b"
)
# Bare 1-3 digit line = a TOC page reference. Only ever applied to whole
# lines (`_whole_lines`): on a window cut mid-line ("June 28,\n202|5") the
# `$` would match the end of the slice and read the year stub as a page
# number.
_PAGE_NUMBER_LINE_RE = re.compile(r"(?m)^\d{1,3}$")
_SHORT_PAGE_NUMBER_LINE_RE = re.compile(r"(?m)^\d{1,2}$")
# Text before a statement heading on its own line that still makes it a
# heading ("Item 1.", "UNAUDITED", "Johnson & Johnson and subsidiaries"),
# as opposed to a prose mention ("… recognized in our consolidated
# statements of operations …"): short, and not ending in a function word.
_HEADING_PREFIX_MAX_CHARS = 40
_HEADING_SUFFIX_MAX_CHARS = 80
_PROSE_PREFIX_TAIL_RE = re.compile(
    r"(?i)\b(?:the|our|its|their|in|on|of|to|within|from|into|and|or|"
    r"related|selected|accompanying)$"
)
# Zero-width characters some filers put in every empty table cell (DE's 10-K:
# 16,503 of them). str.strip() keeps them, so each one survived as a line.
_ZERO_WIDTH_RE = re.compile("[\u200b\u2060\ufeff]")
# Income-statement headings, matched on whitespace-free text because inline
# tags split them inside words ("CONSOLIDATED S|TATEMENTS OF OPERATIONS",
# "STATEMENTS|OF|CONSOLIDATED|INCOM|E").
_STATEMENT_HEADING_RE = re.compile(
    r"(?i)(?:(?:condensed)?consolidated(?:condensed)?statements?of|"
    r"statements?ofconsolidated)(?:net)?(?:operations?|income|earnings)"
)
# Other titles of the primary statement: "Consolidated Income Statement" (COP,
# MS), "Income Statements" (MSFT), "Statement of Operations" (GE), "Statement
# of Results of Operations" (CAT), "Statement of Comprehensive Income" (WMB). Prose and subsidiary statements
# use these words too, so they count only as a captioned heading line, and only
# when no heading above validates.
_ALT_STATEMENT_HEADING_RE = re.compile(
    r"(?i)(?:consolidated)?incomestatements?|"
    r"statements?of(?:net|resultsof)?(?:operations|income|earnings)|"
    r"consolidatedstatements?ofcomprehensive(?:income|earnings)"
)
# Per-section body cap in the structured output.
_SECTION_MAX_CHARS = 12000


@dataclass(frozen=True)
class _Span:
    """A located heading, with the start()/end() of a regex match."""
    s: int
    e: int

    def start(self) -> int:
        return self.s

    def end(self) -> int:
        return self.e


def _statement_headings(
    text: str, pattern: "re.Pattern[str]" = _STATEMENT_HEADING_RE,
) -> list[_Span]:
    """Statement headings in ``text``, at their original offsets."""
    index = [i for i, ch in enumerate(text) if not ch.isspace()]
    compact = "".join(text[i] for i in index)
    spans = []
    for m in pattern.finditer(compact):
        end = index[m.end() - 1] + 1
        if end < len(text) and text[end].isalnum():
            continue        # "...of incomes", "...of earningsX"
        spans.append(_Span(index[m.start()], end))
    return spans


def _whole_lines(text: str, start: int, length: int) -> str:
    """``text[start:start+length]`` minus a trailing partial line, so
    line-anchored patterns never see a line the window cut in half."""
    end = start + length
    if end >= len(text):
        return text[start:]
    if text[end] == "\n":
        return text[start:end]
    cut = text.rfind("\n", start, end)
    return text[start:cut] if cut != -1 else ""


def _on_own_line(text: str, m: _Span) -> bool:
    """True when a heading match reads as a heading line rather than a
    mention inside a sentence (see _HEADING_PREFIX_MAX_CHARS)."""
    line_start = text.rfind("\n", 0, m.start()) + 1
    line_end = text.find("\n", m.end())
    if line_end == -1:
        line_end = len(text)
    prefix = text[line_start:m.start()].strip()
    suffix = text[m.end():line_end].strip()
    return (len(prefix) <= _HEADING_PREFIX_MAX_CHARS
            and not _PROSE_PREFIX_TAIL_RE.search(prefix)
            and len(suffix) <= _HEADING_SUFFIX_MAX_CHARS)


@dataclass
class FilingInfo:
    symbol: str
    form_type: str  # "10-Q" or "10-K"
    filing_date: str
    accession_number: str
    primary_doc: str  # filename of main document


@dataclass
class EarningsReport:
    symbol: str
    form_type: str
    filing_date: str
    filing_path: str  # local path to raw HTML
    analysis_path: str | None  # local path to analysis markdown
    text_excerpt: str  # extracted text for LLM (truncated)
    is_new: bool  # True if just downloaded this run


class EarningsDataProvider:
    def __init__(self, data_dir: str = "data/earnings", lookback_days: int = 45):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.data_dir / "manifest.json"
        self._manifest_lock = threading.Lock()
        self.manifest = self._load_manifest()
        self.lookback_days = lookback_days
        self._ticker_to_cik: dict[str, str] | None = None

    def _load_manifest(self) -> dict:
        if self.manifest_path.exists():
            try:
                return json.loads(self.manifest_path.read_text())
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Corrupt manifest, starting fresh: %s", e)
        return {}

    def save_manifest(self):
        with self._manifest_lock:
            tmp = self.manifest_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.manifest, indent=2))
            os.replace(str(tmp), str(self.manifest_path))

    def prune(self, keep_days: int = 1000) -> int:
        """Delete raw filing HTML (``{FORM}_{YYYY-MM-DD}.html``) older than
        keep_days. The file-stores had no prune (design-review finding) — raw
        10-K/10-Q HTML (often multiple MB each) accreted per symbol per quarter
        forever.

        Conservative + safe: raw HTML is read ONLY at analysis time; once a
        filing is analyzed, the cached ``analysis_{FORM}_{date}.md`` is the read
        target (``_check_symbol`` globs the LATEST analysis per symbol). So this
        prunes only old raw HTML and leaves ALL analysis markdown untouched
        (small, and the actual money-relevant read target for evening's
        thesis_health). keep_days=1000 retains ~2.7 years of filings; only
        stale orphans go. Best-effort. Returns the count removed.
        """
        cutoff = et_today() - timedelta(days=keep_days)
        removed = 0
        try:
            symbol_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        except OSError as exc:
            logger.warning("earnings prune: cannot list %s: %s", self.data_dir, exc)
            return 0
        for sdir in symbol_dirs:
            for f in sdir.glob("*.html"):
                # filename: '{FORM}_{YYYY-MM-DD}.html' e.g. '10-Q_2026-03-15.html'
                datestr = f.stem.rsplit("_", 1)[-1]
                try:
                    d = date.fromisoformat(datestr)
                except (ValueError, TypeError):
                    continue  # unrecognized name — leave it alone
                if d < cutoff:
                    try:
                        f.unlink()
                        removed += 1
                    except OSError as exc:
                        logger.warning("earnings prune: failed to rm %s: %s", f, exc)
        if removed:
            logger.info(
                "earnings prune: removed %d raw filing HTML older than %s",
                removed, cutoff,
            )
        return removed

    def confirm_filing(self, report: "EarningsReport"):
        """Mark a filing as processed in the manifest. Call after analysis file is written."""
        with self._manifest_lock:
            manifest_key = f"{report.symbol}_{report.form_type}"
            self.manifest[manifest_key] = {
                "filing_date": report.filing_date,
                "form_type": report.form_type,
                "local_path": report.filing_path,
                "analysis_path": report.analysis_path,
                "failed_attempts": 0,
            }
        self.save_manifest()

    def record_failure(self, report: "EarningsReport", max_attempts: int = 3) -> bool:
        """Track a failed LLM analysis attempt. Abandon after `max_attempts`.

        Without bounded retries, a filing whose analysis consistently fails
        (parse error, rate limit, model overloaded) would be re-queued every
        session forever — wasting tokens indefinitely. After max_attempts we
        mark the filing abandoned so _check_symbol skips it and falls back to
        any prior analysis.

        Filing-date scoping: the manifest is keyed by symbol+form_type, but
        a single key spans multiple quarters of 10-Qs. When the entry's
        stored filing_date differs from the incoming report, this is a NEW
        filing — reset failed_attempts and abandoned flag so a one-off
        parse failure on Q1 doesn't pre-abandon Q2 on its first attempt.
        Codex r11 P2: previously the prior quarter's abandoned/attempts
        carried forward, so Q2's first transient failure landed at
        attempts=4 (abandon immediately).

        Returns True when the filing has just been abandoned (caller should
        stop queueing it).
        """
        abandoned = False
        with self._manifest_lock:
            key = f"{report.symbol}_{report.form_type}"
            entry = dict(self.manifest.get(key, {}))
            prior_filing_date = entry.get("filing_date")
            if prior_filing_date and prior_filing_date != report.filing_date:
                # Different filing_date → this is a new quarter. Reset the
                # retry budget; previous failure history doesn't apply.
                entry["failed_attempts"] = 0
                entry.pop("abandoned", None)
                entry.pop("abandoned_at", None)
                logger.info(
                    "Earnings retry budget reset for %s %s: prior filing %s "
                    "→ new filing %s",
                    report.symbol, report.form_type,
                    prior_filing_date, report.filing_date,
                )
            # One strike per filing per ET day (2026-09-24): the wrapper now
            # retries a budget-partial / killed session on every 30-min tick
            # (08:00, 08:30, 09:00 plus the 16:05-19:55 catch-up ticks), so a
            # filing that fails transiently three ticks in a row would be
            # abandoned for the quarter within an hour. Strikes are meant to
            # be "three separate days", so a repeat failure on the same day
            # is logged but does not advance the counter.
            today = et_today().isoformat()
            same_filing = (prior_filing_date == report.filing_date)
            if same_filing and entry.get("last_failed_date") == today \
                    and int(entry.get("failed_attempts", 0) or 0) > 0:
                logger.warning(
                    "Earnings analysis for %s %s (%s) failed again today — strike "
                    "already recorded for %s (attempt %d/%d); not advancing the counter",
                    report.symbol, report.form_type, report.filing_date, today,
                    int(entry.get("failed_attempts", 0) or 0), max_attempts,
                )
                entry["filing_date"] = report.filing_date
                entry["form_type"] = report.form_type
                entry["local_path"] = report.filing_path
                self.manifest[key] = entry
                strike_recorded = False   # save happens AFTER the lock (save_manifest re-locks)
            else:
                strike_recorded = True
            if strike_recorded:
                attempts = int(entry.get("failed_attempts", 0)) + 1
                entry["filing_date"] = report.filing_date
                entry["form_type"] = report.form_type
                entry["local_path"] = report.filing_path
                entry["failed_attempts"] = attempts
                entry["last_failed_date"] = today
                if attempts >= max_attempts:
                    entry["abandoned"] = True
                    entry["abandoned_at"] = et_now().isoformat()
                    abandoned = True
                    logger.error(
                        "Abandoning earnings analysis for %s %s (%s) after %d attempts",
                        report.symbol, report.form_type, report.filing_date, attempts,
                    )
                else:
                    logger.warning(
                        "Earnings analysis for %s %s failed (attempt %d/%d); will retry next session",
                        report.symbol, report.form_type, attempts, max_attempts,
                    )
                self.manifest[key] = entry
        self.save_manifest()
        return abandoned

    def _sec_get(
        self,
        url: str,
        max_retries: int = 3,
        total_timeout_s: float = 45.0,
    ) -> bytes:
        """GET with SEC-required headers, rate limiting, and retry on
        transient SEC errors.

        SEC enforces 10 req/sec via 429 (rate-limited) and returns 503
        when the service is overloaded. Before this retry loop, both
        errors raised HTTPError uncaught — caller's broad `except
        Exception` turned them into a silent empty filing list, which
        propagated to evening's `thesis_health_review` as missing 10-Q
        context (the core input for value-investing thesis decisions).

        Retries 429 / 503 / transient URLError with exponential backoff
        (1s, 2s, 4s). 404 / 400 / other 4xx-5xx propagate immediately —
        those mean the URL itself is wrong (bad CIK, missing filing),
        not a transient rate-limit, and retrying wastes the budget.

        `total_timeout_s` caps the worst-case time the loop can spend.
        Without it, 3 retries on a sustained SEC outage could burn
        REQUEST_DELAY(0.12s) + urlopen(15s) + backoff(1+2+4s) = ~21s × 3
        = ~63s per URL. With 77 stocks × 2 calls (submissions + filing
        body) that's hours of session time on a bad SEC day. 45s default
        keeps any single URL's worst-case bounded and lets the outer
        per-symbol `try: except Exception` move on.
        """
        start = time.time()
        req = Request(url, headers={"User-Agent": _sec_user_agent(), "Accept-Encoding": "identity"})
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            elapsed = time.time() - start
            if elapsed > total_timeout_s:
                logger.warning(
                    "SEC fetch exceeded total_timeout_s=%.0fs for %s "
                    "after %d attempts (elapsed=%.1fs)",
                    total_timeout_s, url, attempt, elapsed,
                )
                if last_exc is not None:
                    raise last_exc
                raise TimeoutError(
                    f"SEC fetch exceeded {total_timeout_s}s for {url}"
                )
            time.sleep(REQUEST_DELAY)
            try:
                with urlopen(req, timeout=15) as resp:
                    return resp.read()
            except HTTPError as e:
                last_exc = e
                if e.code in (429, 503):
                    backoff = 1.0 * (2 ** attempt)  # 1s → 2s → 4s
                    logger.warning(
                        "SEC %d on attempt %d/%d for %s — backing off %.1fs",
                        e.code, attempt + 1, max_retries, url, backoff,
                    )
                    time.sleep(backoff)
                    continue
                # Non-transient HTTP error: don't retry, surface immediately.
                raise
            except URLError as e:
                # Network blip (DNS / connection reset / timeout). Retry
                # since these are typically transient.
                last_exc = e
                backoff = 1.0 * (2 ** attempt)
                logger.warning(
                    "SEC URLError on attempt %d/%d for %s: %s — backing off %.1fs",
                    attempt + 1, max_retries, url, e, backoff,
                )
                time.sleep(backoff)
                continue
        # All retries exhausted; surface the last exception so caller
        # (currently inside a broad except Exception) can log it.
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"SEC fetch failed for {url} without exception")

    def _get_cik(self, ticker: str) -> str | None:
        """Look up CIK number for a ticker symbol."""
        if self._ticker_to_cik is None:
            try:
                data = json.loads(self._sec_get(SEC_TICKERS_URL))
                self._ticker_to_cik = {}
                for entry in data.values():
                    t = entry.get("ticker", "").upper()
                    cik = str(entry.get("cik_str", ""))
                    if t and cik:
                        self._ticker_to_cik[t] = cik
            except Exception as e:
                logger.warning("Failed to fetch SEC ticker map: %s", e)
                self._ticker_to_cik = {}
        return self._ticker_to_cik.get(ticker.upper())

    def _get_recent_filings(self, cik: str, ticker: str) -> list[FilingInfo]:
        """Get recent 10-Q/10-K filings from SEC EDGAR.

        Note on MLPs (master limited partnerships, e.g. EPD): they are SEC
        registrants and DO file 10-Q/10-K via the partnership entity —
        no special handling required. The Schedule K-1 some operators
        associate with MLPs is a tax document mailed to unit holders, not
        a substitute for the corporate filing. EPD shows up on EDGAR with
        regular quarterly 10-Qs that this method will pick up.
        """
        padded_cik = cik.zfill(10)
        url = f"{SEC_BASE}/submissions/CIK{padded_cik}.json"
        try:
            data = json.loads(self._sec_get(url))
        except Exception as e:
            logger.warning("Failed to fetch submissions for %s (CIK %s): %s", ticker, cik, e)
            return []

        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])

        # SEC's submissions JSON returns parallel arrays; in practice they
        # always align, but an upstream truncation or partial response
        # would silently desync them. Index-based access on the previous
        # version checked only forms vs dates length and could IndexError
        # on accessions / primary_docs if those came up short. zip()
        # tolerates whichever array is shortest and exits cleanly — at
        # worst we miss a trailing filing rather than crash mid-scan.
        if not (len(forms) == len(dates) == len(accessions) == len(primary_docs)):
            logger.warning(
                "SEC submissions arrays misaligned for %s (CIK %s): "
                "forms=%d dates=%d accessions=%d primary_docs=%d — "
                "iterating over the shortest",
                ticker, cik, len(forms), len(dates),
                len(accessions), len(primary_docs),
            )

        cutoff = (et_now() - timedelta(days=self.lookback_days)).strftime("%Y-%m-%d")
        filings = []
        for form, filing_date, accession, primary_doc in zip(
            forms, dates, accessions, primary_docs,
        ):
            if form not in ("10-Q", "10-K"):
                continue
            if filing_date < cutoff:
                continue
            filings.append(FilingInfo(
                symbol=ticker,
                form_type=form,
                filing_date=filing_date,
                accession_number=accession,
                primary_doc=primary_doc or "",
            ))
        return filings

    def _download_filing(self, cik: str, filing: FilingInfo) -> str | None:
        """Download filing HTML and save to local file. Returns local path."""
        symbol_dir = self.data_dir / filing.symbol
        symbol_dir.mkdir(parents=True, exist_ok=True)

        accession_clean = filing.accession_number.replace("-", "")
        url = f"{SEC_ARCHIVES}/{cik}/{accession_clean}/{filing.primary_doc}"

        local_path = symbol_dir / f"{filing.form_type}_{filing.filing_date}.html"
        if local_path.exists():
            return str(local_path)

        try:
            content = self._sec_get(url)
            local_path.write_bytes(content)
            logger.info("Downloaded %s %s (%s) → %s", filing.symbol, filing.form_type,
                        filing.filing_date, local_path)
            return str(local_path)
        except Exception as e:
            logger.warning("Failed to download %s %s: %s", filing.symbol, filing.form_type, e)
            return None

    def _extract_text(self, html_path: str, max_chars: int = 30000) -> str:
        """Extract high-signal sections from a SEC 10-Q / 10-K filing.

        A raw 10-K can be 200K+ chars; 70-80% is boilerplate the LLM doesn't
        need (properties listings, mine safety disclosures, legal notes,
        signatures, exhibit indices, XBRL footers). Dumping that to the
        earnings_analyst wastes ~30% of our total token budget and dilutes
        its attention away from what drives the investment call.

        This returns a compressed document with just:
        - Financial statements  (revenue / margins / EPS numbers)
        - MD&A                  (narrative on growth, segments, outlook)
        - Risk factors          (top risks management flagged)

        Falls back to truncated full-text when structured extraction
        can't locate any sections (non-standard filing layout).
        """
        raw = Path(html_path).read_bytes()
        soup = BeautifulSoup(raw, "html.parser")

        for tag in soup(["script", "style", "meta", "link"]):
            tag.decompose()

        text = _ZERO_WIDTH_RE.sub("", soup.get_text(separator="\n"))
        lines = [line.strip() for line in text.splitlines()]
        text = "\n".join(line for line in lines if line)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Structured path
        sections = self._extract_key_sections(text)
        # Per-section fallback (2026-12 audit): when the financial-statements
        # heading only ever led to TOC text (rejected by the numeric check
        # in _extract_key_sections) but MD&A was located, keep the
        # structured MD&A and substitute the densest numeric region for the
        # financials — instead of either feeding the TOC fragment or
        # dropping MD&A for the 30k whole-document slice.
        if "financial_statements" not in sections and "mdna" in sections:
            fin_start = self._find_financial_dense_region(text, _SECTION_MAX_CHARS)
            line_start = text.rfind("\n", 0, fin_start) + 1
            if fin_start - line_start <= 200:       # start on a whole line
                fin_start = line_start
            fin_body = text[fin_start:fin_start + _SECTION_MAX_CHARS].strip()
            if len(_FIN_NUMERIC_RE.findall(fin_body)) >= _MIN_FIN_NUMERIC_TOKENS:
                sections = {"financial_statements": fin_body, **sections}
                logger.info(
                    "Financial statements heading not usable; using dense "
                    "numeric region @ %d for that section", fin_start,
                )
        structured_output = ""
        if sections:
            parts: list[str] = []
            total = 0
            # Order: financials (hard numbers) → MD&A (narrative) → risks (tail)
            order = ("financial_statements", "mdna", "risk_factors")
            for label in order:
                body = sections.get(label)
                if not body:
                    continue
                # Per-section cap — MD&A on a 10-K can run 40K+ on its own.
                if len(body) > _SECTION_MAX_CHARS:
                    body = body[:_SECTION_MAX_CHARS] + "\n[... section truncated ...]"
                header = label.replace("_", " ").upper()
                section_text = f"=== {header} ===\n{body}"
                if total + len(section_text) + 2 > max_chars:
                    remaining = max_chars - total - 30  # 30 chars for tail marker
                    if remaining > 2000:
                        parts.append(section_text[:remaining] + "\n[... truncated ...]")
                    break
                parts.append(section_text)
                total += len(section_text) + 2
            if parts:
                structured_output = "\n\n".join(parts)

        # If structured extraction produced meaningful content (≥3K chars)
        # AND it carries financial numbers, use it. Below that the sections
        # are either sparse ('see 10-K') stubs or our patterns missed the
        # real headers — fall back to the truncated full text so the LLM
        # still has something to work with. The financials requirement is
        # what stops a long risk-factors body from masking an empty
        # financial section (the pre-2026-12 gate only looked at length).
        MIN_STRUCTURED_SIZE = 3000
        if (structured_output and len(structured_output) >= MIN_STRUCTURED_SIZE
                and "financial_statements" in sections):
            logger.info(
                "Extracted %d section(s) from filing → %d chars (down from %d)",
                len(sections), len(structured_output), len(text),
            )
            return structured_output

        # Fallback: truncated full text. The naive "first max_chars" slice
        # is wrong for iXBRL 10-Q filings — the front of the cleaned text is
        # typically cover page + TOC + XBRL boilerplate, and the actual
        # financial tables live 30-50% into the document. R6 log audit
        # found 58 cases where this fallback fed the earnings LLM nothing
        # but XBRL labels and got "data quality: CRITICAL" back. Instead,
        # find the densest $-amount / numeric-table region and slice
        # around it.
        if len(text) > max_chars:
            slice_start = self._find_financial_dense_region(text, max_chars)
            logger.info(
                "Structured extraction too sparse (%d chars); falling back to truncated full text "
                "(%d → %d chars, slice @ %d)",
                len(structured_output), len(text), max_chars, slice_start,
            )
            text = text[slice_start:slice_start + max_chars] + "\n\n[... truncated ...]"
        return text

    @staticmethod
    def _find_financial_dense_region(text: str, window: int) -> int:
        """Return the start index of the `window`-char slice with the
        highest density of financial-table content.

        Heuristic: count dollar-prefixed amounts (`$1,234`), bare
        comma-separated thousands (`1,234,567`), and parenthesized
        negatives (`(123)`). These patterns are dense in income
        statements, balance sheets, and cash flow statements; sparse
        in cover pages, TOCs, and XBRL taxonomy boilerplate.

        Returns 0 when text is shorter than window, or when no
        candidate slice is meaningfully denser than the head — in
        which case the original behavior (head slice) is preserved.
        """
        if len(text) <= window:
            return 0
        # Slide in 10 steps across the document; cheap, ~10 regex passes.
        pattern = _FIN_NUMERIC_RE
        step = max(window // 10, 1000)
        scores: list[tuple[int, int]] = []  # (count, start)
        for start in range(0, len(text) - window + 1, step):
            chunk = text[start:start + window]
            scores.append((len(pattern.findall(chunk)), start))
        if not scores:
            return 0
        best_count, best_start = max(scores, key=lambda x: x[0])
        head_count = scores[0][0]
        # Only relocate if the densest region is meaningfully richer than
        # the head — guards against the "all chunks are equally barren"
        # case where moving the slice doesn't help. 2× threshold tuned
        # against the audit's 58 affected filings: their head chunks had
        # ~5-15 matches while mid-document chunks had 50-300.
        if best_count >= 2 * max(head_count, 5):
            return best_start
        return 0

    def _extract_key_sections(self, text: str) -> dict[str, str]:
        """Locate financial / MD&A / risk-factor section bodies via regex.

        Filings carry a table of contents (and, in many iXBRL 10-Qs, a
        per-Part navigation list and a running page header) that repeat
        every section title. Picking "the first match past 15K chars" used
        to land on those: in iXBRL filings the hidden XBRL + cover text
        alone push the TOC past 15K (2026-12 audit: MA / MRVL / TJX / WMT
        10-Qs fed the LLM a TOC fragment for all three sections). Instead
        each candidate heading is validated on its content:

          - financial_statements: statement headings proper (on their own
            line, followed by a caption such as "(Unaudited)" / "(in
            millions …)" / "Three Months Ended" and no TOC page number) are
            tried first in document order, then the other own-line
            headings, then captioned headings under a less common title
            (_ALT_STATEMENT_HEADING_RE), then mid-sentence prose mentions —
            own-line headings and prose by numeric density in the text after it (up to the next
            same-title heading, ≤3K chars). The first whose (capped) body carries
            ≥ _MIN_FIN_NUMERIC_TOKENS numerics wins. None → the section is
            omitted and `_extract_text` substitutes the dense region.
          - mdna / risk_factors: candidates whose heading is followed by
            another Item heading within _NARRATIVE_MIN_LEAD chars are TOC /
            navigation entries and are skipped; the first remaining one
            wins.

        A body runs from the heading to the next section/stop marker,
        ignoring running page headers (stop lines that repeat ≥ 4 times in
        the document, and stops sitting right on a same-title heading).
        """
        patterns = [
            ("financial_statements", None),     # see _statement_headings
            ("mdna", re.compile(
                # [\u2019'] accepts both ASCII apostrophe and the curly
                # quote U+2019 that SEC HTML filings commonly use.
                r"(?im)^\s*(?:item\s*[27]\.?)\s*management[\u2019']?s?\s+discussion"
            )),
            ("risk_factors", re.compile(
                r"(?im)^\s*(?:item\s*1a\.?)\s*risk\s+factors"
            )),
        ]
        stop_pattern = re.compile(
            r"(?im)^\s*(?:item\s*\d+[a-z]?\.?\s|"
            r"signatures?\s*$|"
            r"exhibit\s+index|"
            r"part\s+(?:i|ii|iii|iv)\b)"
        )
        stop_matches = list(stop_pattern.finditer(text))

        # Running page headers ("PART I", "ITEM 2. MANAGEMENT'S ...") repeat
        # on every page; treating them as section ends cuts a body at the
        # first page break. A stop line seen ≥ 4 times is a header.
        def _line_key(pos: int) -> str:
            end = text.find("\n", pos)
            line = text[pos:end if end != -1 else len(text)]
            return re.sub(r"\s+", " ", line.strip().lower())[:80]

        line_counts: dict[str, int] = {}
        for m in stop_matches:
            k = _line_key(m.start())
            line_counts[k] = line_counts.get(k, 0) + 1
        all_stops = sorted(
            m.start() for m in stop_matches if line_counts[_line_key(m.start())] < 4
        )

        def _near_any(pos: int, starts: list[int], slack: int = 8) -> bool:
            return any(abs(pos - st) <= slack for st in starts)

        def _body_from(chosen, same_starts: list[int]) -> str:
            body_start = chosen.end()
            # Next stop after (body_start + 200) — don't let the header's
            # own "Item X" mention terminate its own body — and not one
            # that is itself a repeat of this section's heading.
            next_stop = None
            for stop in all_stops:
                if stop > body_start + 200 and not _near_any(stop, same_starts):
                    next_stop = stop
                    break
            return (
                text[body_start:next_stop].strip()
                if next_stop else text[body_start:].strip()
            )

        def _lead_chars(chosen, same_starts: list[int]) -> int:
            """Chars between the heading and the next (other) Item / Part
            heading — tiny for TOC and navigation entries."""
            for m in stop_matches:
                if m.start() <= chosen.start() + 2:
                    continue
                if _near_any(m.start(), same_starts):
                    continue
                return max(0, m.start() - chosen.end())
            return len(text) - chosen.end()

        found: dict[str, str] = {}
        for label, pat in patterns:
            matches = list(pat.finditer(text)) if pat else _statement_headings(text)
            if not matches and pat:
                continue
            same_starts = [m.start() for m in matches]
            # Stop-pattern matches begin at the line start, which can sit a
            # few chars before the section regex's own match start.
            line_starts = [text.rfind("\n", 0, st) + 1 for st in same_starts]
            same_starts = sorted(set(same_starts) | set(line_starts))

            if label == "financial_statements":
                def _density(m, _all=matches):
                    later = [o.start() for o in _all if o.start() > m.end()]
                    end = min([m.end() + _FIN_DENSITY_WINDOW] + later)
                    return len(_FIN_NUMERIC_RE.findall(text[m.end():end]))
                # Tier 1 (document order): a statement heading proper — on
                # its own line, followed within 300 chars by a statement
                # caption ("(Unaudited)", "(in millions …)", "Three Months
                # Ended") and no TOC page-number line. Tier 2: other
                # own-line headings by numeric density (unusual captions).
                # Tier 3: prose mentions ("… included in the Consolidated
                # Statements of Operations for …") by density — notes
                # tables are dense too, so they only win when nothing that
                # looks like a heading validates.
                def _is_statement_heading(m, page_ref=_PAGE_NUMBER_LINE_RE):
                    head = text[m.end():m.end() + 300]
                    return (bool(_STATEMENT_CAPTION_RE.search(head))
                            and not page_ref.search(
                                _whole_lines(text, m.end(), 200)))
                own_line = [m for m in matches if _on_own_line(text, m)]
                tier1 = [m for m in own_line if _is_statement_heading(m)]
                tier2 = sorted((m for m in own_line if m not in tier1),
                               key=lambda m: -_density(m))  # stable
                tier3 = sorted((m for m in matches if m not in own_line),
                               key=lambda m: -_density(m))
                # A 3-digit line here is far more often a figure (GE: insurance
                # revenue 778) than a page reference.
                alt = [m for m in _statement_headings(text, _ALT_STATEMENT_HEADING_RE)
                       if _on_own_line(text, m)
                       and _is_statement_heading(m, _SHORT_PAGE_NUMBER_LINE_RE)]
                ranked = tier1 + tier2 + alt + tier3
                for m in ranked:
                    body = _body_from(m, same_starts)
                    # Validate what will actually be sent (the capped head),
                    # not numbers that sit past the per-section cap.
                    head = body[:_SECTION_MAX_CHARS]
                    if len(_FIN_NUMERIC_RE.findall(head)) >= _MIN_FIN_NUMERIC_TOKENS:
                        found[label] = body
                        break
                continue

            for idx, m in enumerate(matches):
                if _lead_chars(m, same_starts) < _NARRATIVE_MIN_LEAD:
                    continue        # TOC / navigation entry
                # TOCs that list sub-sections under the Item (BA: "Item 2.
                # MD&A … 35 / Consolidated Results … 35 / Commercial
                # Airplanes … 4x") pass the lead test; they show up as a run
                # of bare page-number lines. Only skipped when a later
                # candidate exists, so the last heading is never lost.
                if idx < len(matches) - 1:
                    head = _whole_lines(text, m.end(), 300)
                    if len(_PAGE_NUMBER_LINE_RE.findall(head)) >= 3:
                        continue
                body = _body_from(m, same_starts)
                # Low threshold — 10-Q Risk Factors sections often read "No
                # material changes from 10-K" in ~200-400 chars, which is
                # still useful information. Below 150 is almost certainly
                # a false-positive match.
                if len(body) >= 150:
                    found[label] = body
                    break
        return found

    def _get_analysis_path(self, symbol: str, form_type: str, filing_date: str) -> str:
        """Return path for the analysis markdown file."""
        symbol_dir = self.data_dir / symbol
        symbol_dir.mkdir(parents=True, exist_ok=True)
        return str(symbol_dir / f"analysis_{form_type}_{filing_date}.md")

    def check_and_fetch(self, symbols: list[str]) -> list[EarningsReport]:
        """Check for new filings for all symbols. Download new ones, return reports.

        Returns EarningsReport for each symbol that has:
        - A newly downloaded filing (is_new=True), or
        - An existing analysis from a previous run (is_new=False)
        """
        reports: list[EarningsReport] = []
        stocks = [s for s in symbols if s not in ETFS]

        for symbol in stocks:
            try:
                report = self._check_symbol(symbol)
                if report:
                    reports.append(report)
            except Exception as e:
                logger.warning("Error checking earnings for %s: %s", symbol, e)

        logger.info("Earnings check: %d reports (%d new) from %d stocks",
                     len(reports), sum(1 for r in reports if r.is_new), len(stocks))
        return reports

    def _check_symbol(self, symbol: str) -> EarningsReport | None:
        """Check a single symbol for new or existing filings."""
        cik = self._get_cik(symbol)
        if not cik:
            return None

        filings = self._get_recent_filings(cik, symbol)
        if not filings:
            # No recent filings — check for existing analysis (any form)
            return self._get_existing_analysis(symbol)

        # Take the most recent filing
        latest = filings[0]
        manifest_key = f"{symbol}_{latest.form_type}"
        entry = self.manifest.get(manifest_key, {})
        last_known = entry.get("filing_date")

        # Honor the abandoned flag: after N failed analysis attempts we stop
        # re-queueing this specific filing. Fall back to prior analysis if any.
        if entry.get("abandoned") and last_known == latest.filing_date:
            logger.info(
                "Skipping %s %s (%s) — previously abandoned after repeated LLM failures",
                symbol, latest.form_type, latest.filing_date,
            )
            return self._get_existing_analysis(symbol, form_type=latest.form_type)

        # "Already processed" must mean SUCCEEDED, not merely attempted.
        #
        # 2026-07-16 audit: record_failure() writes the new filing_date into
        # the manifest alongside failed_attempts=1 and logs "will retry next
        # session" — but this gate then saw last_known == latest.filing_date,
        # found the PRIOR quarter's analysis on disk, and returned it with
        # is_new=False. The pipeline only re-queues is_new reports, so the
        # filing was never re-analyzed, record_failure never ticked again, the
        # 3-strike budget never reached `abandoned`, and PM was served last
        # quarter's numbers labelled "[from cache]" as if they were current.
        # One transient LLM failure permanently dropped that quarter's filing —
        # for every symbol that already had a same-form analysis on disk, i.e.
        # the whole universe in steady state.
        # confirm_filing() writes failed_attempts=0 on success, so a genuinely
        # processed filing still short-circuits here. Attempts 1-2 now fall
        # through to re-download → is_new=True → re-analysis; on the 3rd
        # failure the `abandoned` branch above takes over as designed.
        try:
            prior_failures = int(entry.get("failed_attempts", 0) or 0)
        except (TypeError, ValueError):
            prior_failures = 0
        if last_known == latest.filing_date and not prior_failures:
            # Already processed this filing — return existing analysis matching this form_type
            existing = self._get_existing_analysis(symbol, form_type=latest.form_type)
            if existing:
                return existing
            # Analysis file missing (e.g. killed mid-analysis) — re-download
        elif last_known == latest.filing_date and prior_failures:
            logger.info(
                "%s %s (%s): retrying after %d failed analysis attempt(s)",
                symbol, latest.form_type, latest.filing_date, prior_failures,
            )

        # New filing — download it
        local_path = self._download_filing(cik, latest)
        if not local_path:
            return self._get_existing_analysis(symbol, form_type=latest.form_type)

        text = self._extract_text(local_path)
        analysis_path = self._get_analysis_path(symbol, latest.form_type, latest.filing_date)

        return EarningsReport(
            symbol=symbol,
            form_type=latest.form_type,
            filing_date=latest.filing_date,
            filing_path=local_path,
            analysis_path=analysis_path,
            text_excerpt=text,
            is_new=True,
        )

    def _get_existing_analysis(
        self, symbol: str, form_type: str | None = None
    ) -> EarningsReport | None:
        """Find the latest existing analysis for a symbol.

        When form_type is given, only analyses of that form are considered; otherwise
        any form's most-recent analysis is returned. Ordering is by filing_date from
        the filename, not by lexicographic sort (so 10-K 2026-03-01 beats 10-Q 2026-02-15).
        """
        symbol_dir = self.data_dir / symbol
        if not symbol_dir.exists():
            return None

        pattern = f"analysis_{form_type}_*.md" if form_type else "analysis_*.md"

        def _filing_date(path: Path) -> str:
            # filename format: analysis_<form_type>_<YYYY-MM-DD>.md
            parts = path.stem.split("_", 2)
            return parts[2] if len(parts) > 2 else ""

        analyses = sorted(symbol_dir.glob(pattern), key=_filing_date, reverse=True)
        if not analyses:
            return None

        analysis_path = str(analyses[0])
        # Parse form type and date from filename: analysis_10-Q_2026-03-15.md
        parts = analyses[0].stem.split("_", 2)
        form_type = parts[1] if len(parts) > 1 else "unknown"
        filing_date = parts[2] if len(parts) > 2 else "unknown"

        return EarningsReport(
            symbol=symbol,
            form_type=form_type,
            filing_date=filing_date,
            filing_path="",
            analysis_path=analysis_path,
            text_excerpt="",  # No text needed — analysis already exists
            is_new=False,
        )
