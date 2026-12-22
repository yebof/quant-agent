import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.request import urlopen, Request
from xml.etree import ElementTree

import feedparser

from src.trading_calendar import et_now

logger = logging.getLogger(__name__)

RSS_FEEDS = {
    # Financial / Markets
    # 2026-12 audit: Reuters (reutersagency.com, HTTP 404), AP (rsshub.app,
    # HTTP 403) and MarketWatch Markets (marketpulse, frozen since
    # 2025-07-03 so the 24h cutoff drops every entry) were removed — none of
    # the three ever produced a single item across 168 snapshots
    # (2026-04-15..12-11). Per-stock coverage now comes from the
    # symbol-tagged Alpaca News source (`fetch_alpaca_symbol_news`).
    "CNBC Top News": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
    "CNBC Economy": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258",
    "MarketWatch Top": "https://feeds.marketwatch.com/marketwatch/topstories/",
    # Macro / Policy / Politics
    "BBC Business": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "NPR Economy": "https://feeds.npr.org/1017/rss.xml",
    # Fed / Treasury
    "Fed Press Releases": "https://www.federalreserve.gov/feeds/press_all.xml",
}

USER_AGENT = "Mozilla/5.0 (quant-agent/0.1)"
FETCH_TIMEOUT = 10
# A feed whose newest entry is older than this is frozen, not quiet
# (MarketWatch Markets answered 200 with a 2025-07 snapshot for months).
# Quiet-but-alive feeds (Fed press releases, NPR/CNBC Economy) routinely
# have 0 items inside a 24h window; they post well within two weeks.
FEED_STALE_DAYS = 14

# Prompt item cap for the general-news block. A normal 24h run carries
# ~56-72 items (2026-04..12 snapshots); the old flat 50 dropped the oldest
# 10-24 on every run and squeezed a Monday 72h window to the newest 50.
# The cap now scales with the lookback (60 per 24h, ceiling 100) and is
# shared out per source (`_select_for_prompt`), so one long-retention feed
# can't crowd the others out of the window.
PROMPT_ITEMS_PER_DAY = 60
PROMPT_ITEMS_MAX = 100

# Alpaca News (symbol-tagged, existing Alpaca keys). Bounded on every axis:
# priority request (held names + recent PM targets) then one request for
# the rest of the universe; short HTTP timeout; any failure degrades to {}.
# Feeds ONLY the news analyst's stock-specific section — never the PM.
ALPACA_NEWS_TIMEOUT_S = 10.0
ALPACA_NEWS_PRIORITY_LIMIT = 30
ALPACA_NEWS_REST_LIMIT = 20
ALPACA_NEWS_MAX_PRIORITY_SYMBOLS = 40
ALPACA_NEWS_PER_SYMBOL = 3
# Market wraps / "stocks to watch" items are tagged with a dozen tickers and
# say nothing specific about any one of them.
ALPACA_NEWS_MAX_TAGS = 4

# Tickers that are ordinary English words / common acronyms. A bare
# uppercase hit on these is not evidence the company is in the news
# ("NOW", "COST", "LOW", "SO", BBC's "MP" = Member of Parliament, "BA" =
# British Airways, "LNG" the commodity, "DRAM" the memory-chip type, "RTX"
# the Nvidia GPU line, "AMT" the tax, "CRM"/"EMR" the software categories,
# "HD" the resolution, "GE Vernova" ≠ GE). They count only in an explicit
# ticker form — cashtag ($NOW), parenthesized (NOW) or exchange-prefixed
# (NYSE: NOW) — or via a company-name alias below.
_AMBIGUOUS_TICKERS = frozenset({
    "NOW", "COST", "SO", "LOW", "NET", "DE", "O", "V", "CAT", "PATH", "MP",
    "SPY", "GE", "MA", "MS", "BA", "HD", "LNG", "RTX", "AMT", "CRM", "EMR",
    "ON", "IT", "ALL", "A", "KO", "SH", "DIS", "PG", "GD", "DRAM",
})

# Company name → ticker aliases (case-sensitive, word-bounded). Headlines
# name companies far more often than they print tickers: across the last 60
# snapshots "Nvidia" appeared in 267 headlines with 0 NVDA tags. Only names
# that are unambiguous when capitalized are listed (no "Visa", "Freeport",
# "Constellation", "Williams"); filtered to the live universe at match time.
_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "NVDA": ("Nvidia", "NVIDIA"),
    "MSFT": ("Microsoft",),
    "GOOGL": ("Alphabet", "Google"),
    "AMZN": (r"Amazon(?!\s+(?:rainforest|river|basin|jungle))",),
    "AAPL": ("Apple",),
    "META": ("Meta Platforms", r"Meta(?![-\w])"),
    "TSLA": ("Tesla",),
    "MU": ("Micron",),
    "AVGO": ("Broadcom",),
    "AMD": ("Advanced Micro Devices",),
    "ORCL": ("Oracle",),
    "CRM": ("Salesforce",),
    "MRVL": ("Marvell",),
    "TSM": ("TSMC", "Taiwan Semiconductor"),
    "PLTR": ("Palantir",),
    "NET": ("Cloudflare",),
    "PATH": ("UiPath",),
    "JPM": ("JPMorgan", "JP Morgan"),
    "GS": ("Goldman Sachs",),
    "MA": ("Mastercard",),
    "BAC": ("Bank of America",),
    "BRK-B": ("Berkshire Hathaway",),
    "UNH": ("UnitedHealth",),
    "JNJ": ("Johnson & Johnson",),
    "LLY": ("Eli Lilly",),
    "PFE": ("Pfizer",),
    "XOM": ("Exxon", "ExxonMobil"),
    "CVX": ("Chevron",),
    "COP": ("ConocoPhillips",),
    "EQNR": ("Equinor",),
    "OXY": ("Occidental Petroleum",),
    "VLO": ("Valero",),
    "COST": ("Costco",),
    "WMT": ("Walmart",),
    "MCD": ("McDonald[\u2019']s",),
    "PG": ("Procter & Gamble",),
    "KO": ("Coca-Cola",),
    "SBUX": ("Starbucks",),
    "NKE": ("Nike",),
    "HD": ("Home Depot",),
    "GME": ("GameStop",),
    "CAT": ("Caterpillar",),
    "GE": ("GE Aerospace",),
    "GEV": ("GE Vernova",),
    "HON": ("Honeywell",),
    "UPS": ("United Parcel Service",),
    "BA": ("Boeing",),
    "DE": ("John Deere", "Deere & Co"),
    "RKLB": ("Rocket Lab",),
    "ZS": ("Zscaler",),
    "NOK": ("Nokia",),
    "NFLX": ("Netflix",),
    "DIS": ("Disney",),
    "CMCSA": ("Comcast",),
    "MP": ("MP Materials",),
    "NEE": ("NextEra",),
    "VST": ("Vistra",),
    "OKLO": ("Oklo",),
    "CEG": ("Constellation Energy",),
    "ENPH": ("Enphase",),
    "CCJ": ("Cameco",),
    "NUE": ("Nucor",),
    "WDC": ("Western Digital",),
    "SNDK": ("SanDisk", "Sandisk"),
    "AMT": ("American Tower",),
    "EQIX": ("Equinix",),
    "NOW": ("ServiceNow",),
    "ADBE": ("Adobe",),
    "PANW": ("Palo Alto Networks",),
    "CRWD": ("CrowdStrike",),
    "AMAT": ("Applied Materials",),
    "LRCX": ("Lam Research",),
    "QCOM": ("Qualcomm",),
    "ANET": ("Arista Networks",),
    "VRT": ("Vertiv",),
    "ABBV": ("AbbVie",),
    "MRK": ("Merck",),
    "TMO": ("Thermo Fisher",),
    "ISRG": ("Intuitive Surgical",),
    "NVO": ("Novo Nordisk",),
    "AXP": ("American Express",),
    "BLK": ("BlackRock",),
    "MS": ("Morgan Stanley",),
    "SPGI": ("S&P Global",),
    "COIN": ("Coinbase",),
    "BKNG": ("Booking Holdings",),
    "LOW": ("Lowe[\u2019']s",),
    "UBER": ("Uber",),
    "PEP": ("PepsiCo",),
    "LMT": ("Lockheed Martin", "Lockheed"),
    "RTX": ("Raytheon", "RTX Corp"),
    "NOC": ("Northrop Grumman", "Northrop"),
    "GD": ("General Dynamics",),
    "EMR": ("Emerson Electric",),
    "UNP": ("Union Pacific",),
    "LNG": ("Cheniere",),
    "KMI": ("Kinder Morgan",),
    "SO": ("Southern Company", "Southern Co"),
    "DUK": ("Duke Energy",),
    "TLN": ("Talen Energy",),
    "FSLR": ("First Solar",),
    "FCX": ("Freeport-McMoRan",),
    "NEM": ("Newmont",),
    "SHW": ("Sherwin-Williams",),
    "O": ("Realty Income",),
    "LIN": ("Linde",),
}


@dataclass
class FeedStatus:
    """Raw outcome of one feed fetch, before the lookback cutoff."""
    raw_entries: int = 0
    newest: datetime | None = None
    error: str | None = None


@dataclass
class NewsItem:
    title: str
    summary: str
    source: str
    published: datetime | None
    link: str


class NewsDataProvider:
    def __init__(self, feeds: dict[str, str] | None = None, lookback_hours: int = 24,
                 alpaca_api_key: str | None = None,
                 alpaca_secret_key: str | None = None):
        # `feeds={}` means "no feeds" (tests) — not "use the defaults".
        self.feeds = RSS_FEEDS if feeds is None else feeds
        self.lookback_hours = lookback_hours
        # Effective lookback of the most recent fetch_news() (72h on
        # Mondays) — drives the prompt item cap and the Alpaca window.
        self.last_lookback_hours = lookback_hours
        # Per-feed item count of the most recent fetch_news() (post-cutoff,
        # pre-dedup). 0 = the feed failed or returned nothing fresh.
        self.last_feed_counts: dict[str, int] = {}
        # Per-feed raw status of the most recent fetch_news(): fetch error,
        # entry count and newest entry time before the cutoff. Separates a
        # dead / frozen feed from one that is merely quiet today.
        self.last_feed_status: dict[str, FeedStatus] = {}
        self._feed_status: dict[str, FeedStatus] = {}
        self._alpaca_api_key = alpaca_api_key or None
        self._alpaca_secret_key = alpaca_secret_key or None
        self._alpaca_news_client = None

    def fetch_news(self, lookback_hours_override: int | None = None,
                   min_lookback_hours: int | None = None) -> list[NewsItem]:
        """Fetch recent news from all RSS feeds.

        Default lookback is 24h, fine for Tue-Fri morning runs. On Monday
        morning the previous trading day was Friday, so a 24h window
        misses ~72h of weekend news (Fed pressers, geopolitical events,
        earnings pre-announcements all routinely land on weekends). The
        Monday-aware path: if today is Monday, automatically extend the
        lookback to cover the gap. The caller can also override via
        `lookback_hours_override` for hand-tuning / replay scenarios.

        `min_lookback_hours` raises the default, never lowers it: the
        pipeline passes the time since the last evening run, which is longer
        than 24h / 72h after a market holiday.
        """
        if lookback_hours_override is not None:
            effective_lookback = lookback_hours_override
        else:
            today = et_now()
            # weekday(): Monday=0 .. Sunday=6. Monday morning needs to
            # cover Fri close → Mon morning ≈ 72h. Market holidays come in
            # through `min_lookback_hours`.
            if today.weekday() == 0:  # Monday
                effective_lookback = max(self.lookback_hours, 72)
                logger.info(
                    "fetch_news: Monday detected — extending lookback "
                    "from %dh to %dh to cover weekend news",
                    self.lookback_hours, effective_lookback,
                )
            else:
                effective_lookback = self.lookback_hours
            if min_lookback_hours is not None and min_lookback_hours > effective_lookback:
                logger.info("fetch_news: extending lookback from %dh to %dh to reach "
                            "the last evening run", effective_lookback, min_lookback_hours)
                effective_lookback = min_lookback_hours
        self.last_lookback_hours = effective_lookback
        cutoff = datetime.now(timezone.utc) - timedelta(hours=effective_lookback)
        all_items: list[NewsItem] = []
        feed_counts: dict[str, int] = {}

        self._feed_status = {}
        for source_name, url in self.feeds.items():
            try:
                items = self._fetch_feed(source_name, url, cutoff)
                all_items.extend(items)
                feed_counts[source_name] = len(items)
            except Exception as e:
                logger.warning("Failed to fetch %s: %s", source_name, e)
                feed_counts[source_name] = 0
                self._feed_status[source_name] = FeedStatus(error=str(e) or type(e).__name__)
        self.last_feed_counts = feed_counts
        self.last_feed_status = dict(self._feed_status)
        self._log_feed_health(feed_counts, self.last_feed_status)

        # Deduplicate by title similarity and sort by time (newest first)
        deduped = self._deduplicate(all_items)
        deduped.sort(key=lambda x: x.published or datetime.min.replace(tzinfo=timezone.utc), reverse=True)

        logger.info("Fetched %d news items from %d sources (after dedup from %d)",
                     len(deduped), len(self.feeds), len(all_items))
        return deduped

    @staticmethod
    def _log_feed_health(feed_counts: dict[str, int],
                         feed_status: dict[str, FeedStatus] | None = None) -> None:
        """One WARNING per run naming every dead or frozen feed.

        Before 2026-12 a dead feed only produced a per-fetch "fetch failed"
        line, and a feed that answers 200 with nothing fresh (MarketWatch
        Markets, frozen since 2025-07) produced nothing at all — three of
        nine feeds were dead for eight months without anyone noticing.

        Dead = fetch / parse failed or 0 raw entries; frozen = newest entry
        older than FEED_STALE_DAYS. A live feed with nothing inside the
        lookback window (Fed press releases on most days) is only quiet:
        INFO, so the WARNING stays a real dead-feed signal instead of
        firing every session.
        """
        feed_status = feed_status or {}
        stale_before = datetime.now(timezone.utc) - timedelta(days=FEED_STALE_DAYS)
        dead: list[str] = []
        quiet: list[str] = []
        for name in sorted(feed_counts):
            if feed_counts[name] > 0:
                continue
            st = feed_status.get(name)
            if st is None:
                quiet.append(name)          # no raw status (e.g. stubbed)
            elif st.error:
                dead.append(f"{name} (error: {st.error[:80]})")
            elif st.raw_entries == 0:
                dead.append(f"{name} (no entries)")
            elif st.newest is not None and st.newest < stale_before:
                dead.append(f"{name} (newest entry {st.newest.date().isoformat()})")
            else:
                quiet.append(name)
        if dead:
            logger.warning(
                "News feed health: %d of %d feeds dead or frozen this run: %s",
                len(dead), len(feed_counts), "; ".join(dead),
            )
        if quiet:
            logger.info(
                "News feeds with no items inside the lookback window: %s",
                ", ".join(quiet),
            )

    def _fetch_feed(self, source_name: str, url: str, cutoff: datetime) -> list[NewsItem]:
        """Fetch and parse a single RSS feed."""
        try:
            req = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(req, timeout=FETCH_TIMEOUT) as resp:
                raw = resp.read()
        except Exception as e:
            logger.warning("Feed %s fetch failed: %s", source_name, e)
            self._feed_status[source_name] = FeedStatus(error=str(e) or type(e).__name__)
            return []

        feed = feedparser.parse(raw)

        if feed.bozo and not feed.entries:
            logger.warning("Feed %s returned no entries: %s", source_name, feed.bozo_exception)
            self._feed_status[source_name] = FeedStatus(
                error=f"unparseable: {feed.bozo_exception}")
            return []

        status = FeedStatus(raw_entries=len(feed.entries))
        self._feed_status[source_name] = status
        items = []
        for entry in feed.entries:
            published = self._parse_date(entry)
            if published and (status.newest is None or published > status.newest):
                status.newest = published
            if published and published < cutoff:
                continue

            title = entry.get("title", "").strip()
            if not title:
                continue

            summary = entry.get("summary", entry.get("description", "")).strip()
            # Truncate long summaries
            if len(summary) > 300:
                summary = summary[:297] + "..."

            items.append(NewsItem(
                title=title,
                summary=summary,
                source=source_name,
                published=published,
                link=entry.get("link", ""),
            ))

        return items

    def _parse_date(self, entry) -> datetime | None:
        """Parse the published date from a feed entry."""
        parsed = entry.get("published_parsed") or entry.get("updated_parsed")
        if parsed:
            try:
                from calendar import timegm
                ts = timegm(parsed)
                return datetime.fromtimestamp(ts, tz=timezone.utc)
            except (ValueError, OverflowError):
                return None
        return None

    @staticmethod
    def _normalize_link(link: str) -> str:
        """Normalize an article URL for cross-source dedup.

        Strip query parameters (utm_*, ?ref=, ?source=) and fragments,
        lowercase the host, drop trailing slashes. Same article syndicated
        across Reuters / CNBC / AP carries a distinct URL per-outlet, BUT
        many outlets republish from the same wire source (AP / Reuters
        feed) with identical underlying URLs differing only in tracking
        params. Stripping those catches the exact-duplicate case before
        the noisier Jaccard pass.
        """
        if not link:
            return ""
        try:
            from urllib.parse import urlsplit, urlunsplit
            parts = urlsplit(link)
            host = (parts.netloc or "").lower()
            path = (parts.path or "").rstrip("/")
            # Drop query (tracking params) and fragment entirely. If two
            # articles legitimately differ only by a query param, we'd
            # rather lose one than have both pollute the prompt.
            return urlunsplit((parts.scheme.lower(), host, path, "", ""))
        except Exception:
            return link.strip().lower()

    def _deduplicate(self, items: list[NewsItem]) -> list[NewsItem]:
        """Remove duplicates: first by normalized URL (catches exact
        cross-source republishes), then by word-level Jaccard on title
        (catches near-duplicates with different URLs).

        Word-Jaccard alone misses URL-identical duplicates because the
        Reuters / CNBC / AP boilerplate dilutes title intersection below
        the 0.7 threshold (e.g., "Stocks rise on Fed pause" vs "Markets
        rally as Fed signals pause" both link to the same AP wire URL
        but score Jaccard ~0.3). URL pre-dedup catches these cheaply.
        """
        # Pass 1: URL dedup
        url_deduped: list[NewsItem] = []
        seen_urls: set[str] = set()
        for item in items:
            key = self._normalize_link(item.link)
            if key and key in seen_urls:
                continue
            if key:
                seen_urls.add(key)
            url_deduped.append(item)

        # Pass 2: word-Jaccard on title for near-duplicates
        unique: list[NewsItem] = []
        seen_word_sets: list[set[str]] = []
        for item in url_deduped:
            words = set(item.title.lower().split())
            if not words:
                continue
            is_dup = False
            for seen in seen_word_sets:
                intersection = len(words & seen)
                union = len(words | seen)
                if union > 0 and intersection / union > 0.7:
                    is_dup = True
                    break
            if not is_dup:
                seen_word_sets.append(words)
                unique.append(item)

        return unique

    @staticmethod
    def _symbol_patterns(universe: list[str]) -> dict[str, list]:
        """Case-sensitive patterns per universe symbol (see tag_symbol_mentions)."""
        import re
        patterns: dict[str, list] = {}
        for s in universe:
            sym = (s or "").strip().upper()
            if not sym or sym in patterns:
                continue
            forms = {sym}
            if "-" in sym:            # BRK-B is printed as BRK.B in the wild
                forms.add(sym.replace("-", "."))
            alt = "|".join(re.escape(f) for f in sorted(forms))
            pats = [
                # Explicit ticker forms — trusted even for English-word tickers.
                re.compile(r"\$(?:" + alt + r")(?![A-Za-z0-9])"),
                re.compile(r"\((?:" + alt + r")\)"),
                re.compile(
                    r"\b(?:NASDAQ|Nasdaq|NYSE(?:\s+American)?|NYSE\s+Arca)\s*:\s*(?:"
                    + alt + r")(?![A-Za-z0-9])"
                ),
            ]
            if sym not in _AMBIGUOUS_TICKERS:
                # Bare uppercase ticker on the ORIGINAL-case text.
                pats.append(re.compile(
                    r"(?<![A-Za-z0-9$])(?:" + alt + r")(?![A-Za-z0-9])"
                ))
            for alias in _NAME_ALIASES.get(sym, ()):
                pats.append(re.compile(r"(?<![\w])" + alias + r"(?![\w])"))
            patterns[sym] = pats
        return patterns

    def tag_symbol_mentions(self, items: list[NewsItem], universe: list[str]) -> dict[str, list[NewsItem]]:
        """Tag which news items mention symbols from the universe.

        Matching runs on the ORIGINAL-case title + summary. The old version
        upper-cased the text first, so every English-word ticker matched
        ordinary prose — "for now" → NOW, "cost of living" → COST, "two-year
        low" → LOW — ~80% of the 'Stock-Specific News' section was noise,
        while "Nvidia" (267 headlines) never produced a single NVDA tag.

        A symbol is tagged when the text contains:
          - an explicit ticker form: $NVDA, (NVDA), NASDAQ: NVDA / NYSE: X;
          - a bare uppercase ticker, unless it is in `_AMBIGUOUS_TICKERS`;
          - a capitalized company-name alias from `_NAME_ALIASES`.
        """
        patterns = self._symbol_patterns(universe)
        result: dict[str, list[NewsItem]] = {}
        for item in items:
            text = f"{item.title} {item.summary}"
            for sym, pats in patterns.items():
                if any(p.search(text) for p in pats):
                    result.setdefault(sym, []).append(item)
        return result

    def _prompt_item_cap(self) -> int:
        """60 items per 24h of lookback, capped at PROMPT_ITEMS_MAX."""
        hours = max(int(self.last_lookback_hours or self.lookback_hours or 24), 24)
        return min(PROMPT_ITEMS_MAX, round(PROMPT_ITEMS_PER_DAY * hours / 24))

    @staticmethod
    def _select_for_prompt(items: list[NewsItem], cap: int) -> list[NewsItem]:
        """Trim to `cap` items with a per-source fair share.

        Round-robin across sources (each source's items in input order,
        newest first), so a source with a handful of items keeps all of
        them and the trimming falls on the oldest items of the heaviest
        sources. The result keeps the input's relative order.
        """
        if cap <= 0:
            return []
        if len(items) <= cap:
            return list(items)
        queues: dict[str, list[int]] = {}
        for idx, item in enumerate(items):
            queues.setdefault(item.source, []).append(idx)
        chosen: set[int] = set()
        while len(chosen) < cap:
            progressed = False
            for q in queues.values():
                if q and len(chosen) < cap:
                    chosen.add(q.pop(0))
                    progressed = True
            if not progressed:
                break
        return [items[i] for i in sorted(chosen)]

    def format_for_prompt(self, items: list[NewsItem], max_items: int | None = None) -> str:
        """Format news items into a text block for the LLM prompt.

        `max_items=None` → lookback-aware cap (`_prompt_item_cap`), trimmed
        with a per-source fair share (`_select_for_prompt`).
        """
        if not items:
            return "No recent news available."

        cap = self._prompt_item_cap() if max_items is None else max_items
        limited = self._select_for_prompt(items, cap)
        if len(limited) < len(items):
            logger.info(
                "format_for_prompt: %d of %d news items kept (cap %d, per-source share)",
                len(limited), len(items), cap,
            )
        lines = []
        for item in limited:
            time_str = item.published.strftime("%Y-%m-%d %H:%M UTC") if item.published else "unknown"
            lines.append(f"[{item.source}] ({time_str}) {item.title}")
            if item.summary:
                lines.append(f"  > {item.summary}")

        return "\n".join(lines)

    # --- Alpaca News (symbol-tagged) -------------------------------------

    def _make_alpaca_news_client(self):
        """Lazily build the Alpaca NewsClient with a short HTTP timeout."""
        if self._alpaca_news_client is not None:
            return self._alpaca_news_client
        from alpaca.data.historical.news import NewsClient
        from src.execution.broker import _install_http_timeout
        client = NewsClient(
            api_key=self._alpaca_api_key, secret_key=self._alpaca_secret_key,
        )
        _install_http_timeout(client, timeout=ALPACA_NEWS_TIMEOUT_S)
        self._alpaca_news_client = client
        return client

    @staticmethod
    def _alpaca_attr(obj, name, default=None):
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    def fetch_alpaca_symbol_news(
        self,
        priority_symbols: list[str],
        universe: list[str],
        lookback_hours: int | None = None,
    ) -> dict[str, list[NewsItem]]:
        """Symbol-tagged news from the Alpaca News API, keyed by universe symbol.

        Two bounded requests: (1) the priority symbols (held names + the
        PM's recent targets, capped at ALPACA_NEWS_MAX_PRIORITY_SYMBOLS),
        (2) the rest of the universe. Roundup items tagged with more than
        ALPACA_NEWS_MAX_TAGS tickers are skipped; at most
        ALPACA_NEWS_PER_SYMBOL items per symbol. No keys, SDK missing, or
        any API error → {} / whatever was collected so far (never raises).
        The output feeds only the news analyst's stock-specific section.
        """
        if not self._alpaca_api_key or not self._alpaca_secret_key:
            return {}
        try:
            from alpaca.data.requests import NewsRequest
            from src.execution.broker import _from_alpaca_symbol, _to_alpaca_symbol
            client = self._make_alpaca_news_client()
        except Exception as e:  # noqa: BLE001 — optional source
            logger.warning("Alpaca news unavailable: %s", e)
            return {}

        universe_set = {(s or "").strip().upper() for s in universe if s}
        seen: set[str] = set()
        priority: list[str] = []
        for s in priority_symbols or []:
            sym = (s or "").strip().upper()
            if sym in universe_set and sym not in seen:
                seen.add(sym)
                priority.append(sym)
        priority = priority[:ALPACA_NEWS_MAX_PRIORITY_SYMBOLS]
        rest = sorted(universe_set - set(priority))

        hours = lookback_hours or self.last_lookback_hours or self.lookback_hours
        start = datetime.now(timezone.utc) - timedelta(hours=hours)
        result: dict[str, list[NewsItem]] = {}
        seen_ids: set = set()
        for batch, limit in ((priority, ALPACA_NEWS_PRIORITY_LIMIT),
                             (rest, ALPACA_NEWS_REST_LIMIT)):
            if not batch:
                continue
            try:
                req = NewsRequest(
                    symbols=",".join(_to_alpaca_symbol(s) for s in batch),
                    start=start, limit=limit, sort="desc",
                    exclude_contentless=False,
                )
                resp = client.get_news(req)
                data = self._alpaca_attr(resp, "data", resp)
                articles = (data or {}).get("news", []) if isinstance(data, dict) else []
            except Exception as e:  # noqa: BLE001 — degrade, never fail the session
                logger.warning("Alpaca news request failed (%d symbols): %s", len(batch), e)
                continue
            for art in articles or []:
                try:
                    aid = self._alpaca_attr(art, "id")
                    if aid is not None and aid in seen_ids:
                        continue
                    seen_ids.add(aid)
                    tags = [
                        _from_alpaca_symbol(str(t).upper())
                        for t in (self._alpaca_attr(art, "symbols") or [])
                    ]
                    if not tags or len(tags) > ALPACA_NEWS_MAX_TAGS:
                        continue
                    headline = (self._alpaca_attr(art, "headline") or "").strip()
                    if not headline:
                        continue
                    summary = (self._alpaca_attr(art, "summary") or "").strip()
                    if len(summary) > 300:
                        summary = summary[:297] + "..."
                    published = self._alpaca_attr(art, "created_at")
                    if isinstance(published, str):
                        published = datetime.fromisoformat(published.replace("Z", "+00:00"))
                    if not isinstance(published, datetime):
                        published = None
                    elif published.tzinfo is None:
                        published = published.replace(tzinfo=timezone.utc)
                    item = NewsItem(
                        title=headline,
                        summary=summary,
                        source=f"Alpaca/{self._alpaca_attr(art, 'source') or 'news'}",
                        published=published,
                        link=self._alpaca_attr(art, "url") or "",
                    )
                except Exception as e:  # noqa: BLE001 — one bad article only
                    logger.debug("Alpaca news: skipping malformed article: %s", e)
                    continue
                for sym in tags:
                    if sym in universe_set:
                        bucket = result.setdefault(sym, [])
                        if len(bucket) < ALPACA_NEWS_PER_SYMBOL:
                            bucket.append(item)
        logger.info(
            "Alpaca news: %d symbol-tagged item(s) across %d symbol(s)",
            len({id(i) for v in result.values() for i in v}), len(result),
        )
        return result


def merge_stock_mentions(
    primary: dict[str, list[NewsItem]] | None,
    secondary: dict[str, list[NewsItem]] | None,
) -> dict[str, list[NewsItem]]:
    """Per-symbol merge: `primary` items first, then `secondary` items whose
    title isn't already present for that symbol. Non-dict inputs are ignored
    (a degraded source must not poison the other)."""
    merged: dict[str, list[NewsItem]] = {}
    for src in (primary, secondary):
        if not isinstance(src, dict):
            continue
        for sym, items in src.items():
            bucket = merged.setdefault(sym, [])
            titles = {getattr(i, "title", "").strip().lower() for i in bucket}
            for it in items or []:
                t = getattr(it, "title", "").strip().lower()
                if t and t in titles:
                    continue
                titles.add(t)
                bucket.append(it)
    return merged
