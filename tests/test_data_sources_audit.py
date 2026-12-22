"""2026-12 data-sources audit: SEC User-Agent, foreign-filer fundamentals
digest, and the pipeline wiring of the Alpaca symbol-tagged news source.

No network: yfinance / Alpaca are mocked or replaced by in-memory frames.
"""

import logging
from datetime import timedelta
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# #40 SEC User-Agent from env
# ---------------------------------------------------------------------------


def test_sec_user_agent_from_env(monkeypatch):
    import src.data.earnings as e
    monkeypatch.setenv("SEC_USER_AGENT", "Example Org ops@example.org")
    assert e._sec_user_agent() == "Example Org ops@example.org"


def test_sec_user_agent_fallback_warns_once(monkeypatch, caplog):
    import src.data.earnings as e
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr(e, "_sec_ua_warned", False)
    with caplog.at_level(logging.WARNING, logger="src.data.earnings"):
        assert e._sec_user_agent() == e.USER_AGENT
        assert e._sec_user_agent() == e.USER_AGENT
    warns = [r for r in caplog.records if "SEC_USER_AGENT is not set" in r.getMessage()]
    assert len(warns) == 1


def test_sec_requests_send_env_user_agent(monkeypatch, tmp_path):
    import src.data.earnings as e
    monkeypatch.setenv("SEC_USER_AGENT", "Example Org ops@example.org")
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def _fake_urlopen(req, timeout=None):
        seen["ua"] = req.get_header("User-agent")
        return _Resp()

    monkeypatch.setattr(e, "urlopen", _fake_urlopen)
    monkeypatch.setattr(e, "REQUEST_DELAY", 0)
    p = e.EarningsDataProvider(data_dir=str(tmp_path / "earnings"))
    p._sec_get("https://data.sec.gov/submissions/CIK0000000001.json")
    assert seen["ua"] == "Example Org ops@example.org"


# ---------------------------------------------------------------------------
# #21 foreign-filer fundamentals digest
# ---------------------------------------------------------------------------

def _income_frame():
    cols = pd.to_datetime(["2026-09-30", "2026-03-31", "2025-12-31", "2025-09-30"])
    # CCJ-shaped: the 2026-06-30 quarter is missing — YoY must match by date.
    return pd.DataFrame(
        {
            cols[0]: [619_064_000.0, 122_236_000.0, 56_793_000.0, 42_717_000.0],
            cols[1]: [845_365_000.0, 301_584_000.0, 164_148_000.0, 130_751_000.0],
            cols[2]: [700_000_000.0, 200_000_000.0, 100_000_000.0, 90_000_000.0],
            cols[3]: [614_555_000.0, 170_250_000.0, 82_511_000.0, 30_000_000.0],
        },
        index=["Operating Revenue", "Gross Profit", "Operating Income", "Net Income"],
    )


def _balance_frame():
    cols = pd.to_datetime(["2026-09-30", "2026-03-31"])
    return pd.DataFrame(
        {cols[0]: [1_200_000_000.0, 1_000_000_000.0], cols[1]: [1.0, 2.0]},
        index=["Cash And Cash Equivalents", "Total Debt"],
    )


def test_build_fundamentals_digest_shape_and_yoy_by_date():
    from src.data.fundamentals_digest import DIGEST_LABEL, build_fundamentals_digest
    d = build_fundamentals_digest("ccj", _income_frame(), _balance_frame(), "cad")
    assert d["symbol"] == "CCJ"
    assert d["source"] == "yfinance_fundamentals"
    assert d["label"] == DIGEST_LABEL == "fundamentals (yfinance, no filing analysis)"
    assert d["period_end"] == "2026-09-30"
    assert d["currency"] == "CAD"
    hl = d["headline"]
    assert "Revenue 619.06M (YoY +0.7%)" in hl          # vs 2025-09-30, not column+4
    assert "QoQ" not in hl                               # no 2026-06-30 column
    assert "Gross margin 19.7%" in hl
    assert "Op margin 9.2%" in hl
    assert "Net income 42.72M (YoY +42.4%)" in hl
    assert "Cash 1.20B" in hl and "Total debt 1.00B" in hl


def test_build_fundamentals_digest_near_zero_base_is_not_meaningful():
    from src.data.fundamentals_digest import build_fundamentals_digest
    df = _income_frame()
    df.loc["Net Income", pd.Timestamp("2025-09-30")] = -141_000.0
    d = build_fundamentals_digest("CCJ", df)
    assert "Net income 42.72M (YoY n/m)" in d["headline"]


def test_build_fundamentals_digest_none_without_revenue():
    from src.data.fundamentals_digest import build_fundamentals_digest
    assert build_fundamentals_digest("X", None) is None
    assert build_fundamentals_digest("X", pd.DataFrame()) is None
    df = pd.DataFrame({pd.Timestamp("2026-09-30"): [1.0]}, index=["Net Income"])
    assert build_fundamentals_digest("X", df) is None


def test_fetch_fundamentals_digest_degrades_on_error():
    from src.data import fundamentals_digest as fd
    with patch("yfinance.Ticker", side_effect=RuntimeError("yahoo down")):
        assert fd.fetch_fundamentals_digest("TSM") is None


def test_fetch_fundamentals_digest_uses_ticker_frames():
    from src.data import fundamentals_digest as fd
    t = MagicMock()
    t.quarterly_income_stmt = _income_frame()
    t.quarterly_balance_sheet = _balance_frame()
    t.info = {"financialCurrency": "TWD"}
    with patch("yfinance.Ticker", return_value=t):
        d = fd.fetch_fundamentals_digest("TSM")
    assert d["currency"] == "TWD" and d["symbol"] == "TSM"


def _thesis_pipeline(tmp_path, manifest):
    from src.pipeline import TradingPipeline
    from src.storage.db import Database
    p = TradingPipeline.__new__(TradingPipeline)
    p.db = Database(str(tmp_path / "t.db"))
    p.db.initialize()
    p.market = MagicMock()
    p.market.get_valuation_metrics.return_value = {
        "trailing_pe": 20, "forward_pe": 18, "ps_ratio": 5,
    }
    p.market.get_fundamentals_digest.return_value = {
        "symbol": "TSM", "source": "yfinance_fundamentals",
        "label": "fundamentals (yfinance, no filing analysis)",
        "period_end": "2026-09-30", "currency": "TWD",
        "headline": "Revenue 1.49T (YoY +50.9%)",
    }
    p.news_store = MagicMock()
    p.news_store.data_dir = None
    p.earnings_provider = MagicMock()
    p.earnings_provider.manifest = manifest
    p.macro_store = MagicMock()
    p.macro_store.load_last_state.return_value = None
    return p


def _pos(sym):
    from src.models import Position
    return Position(symbol=sym, qty=1, avg_entry=100, current_price=110,
                    market_value=110, unrealized_pnl=10, sector="Technology")


def test_thesis_context_uses_digest_for_symbol_without_filings(tmp_path):
    p = _thesis_pipeline(tmp_path, manifest={})
    with patch("src.execution.broker._get_sector", return_value="Technology"):
        out = p._build_thesis_health_context([_pos("TSM")], lookback_weeks=8)
    deep = out["TSM"]["earnings_deep_dive"]
    assert deep["source"] == "yfinance_fundamentals"
    p.market.get_fundamentals_digest.assert_called_once_with("TSM")


def test_thesis_context_no_digest_when_filing_history_exists(tmp_path):
    """A domestic filer whose analysis failed to load keeps None — the
    digest is only for symbols that never had a 10-Q/10-K."""
    p = _thesis_pipeline(tmp_path, manifest={
        "AAPL_10-Q": {"filing_date": "2026-10-30", "analysis_path": None},
    })
    with patch("src.execution.broker._get_sector", return_value="Technology"):
        out = p._build_thesis_health_context([_pos("AAPL")], lookback_weeks=8)
    assert out["AAPL"]["earnings_deep_dive"] is None
    p.market.get_fundamentals_digest.assert_not_called()


def test_thesis_context_no_digest_for_etf(tmp_path):
    p = _thesis_pipeline(tmp_path, manifest={})
    assert p._fundamentals_digest_if_no_filings("XLE") is None
    p.market.get_fundamentals_digest.assert_not_called()


def test_evening_renders_digest_with_label_and_currency():
    from src.agents.evening_analyst import _fmt_thesis_health
    ctx = {
        "TSM": {
            "symbol": "TSM", "entry_price": 100.0, "current_price": 110.0,
            "pnl_pct": 10.0, "days_held": 12, "sector": "Technology",
            "earnings_deep_dive": {
                "symbol": "TSM", "source": "yfinance_fundamentals",
                "label": "fundamentals (yfinance, no filing analysis)",
                "period_end": "2026-09-30", "currency": "TWD",
                "headline": "Revenue 1.49T (YoY +50.9%, QoQ +17.6%)",
            },
        },
    }
    text = _fmt_thesis_health(ctx)
    assert "fundamentals (yfinance, no filing analysis)" in text
    assert "quarter ended 2026-09-30, figures in TWD" in text
    assert "Metrics: Revenue 1.49T (YoY +50.9%, QoQ +17.6%)" in text
    assert "Earnings deep-dive" not in text


# ---------------------------------------------------------------------------
# #10 pipeline wiring of the Alpaca news source
# ---------------------------------------------------------------------------

def _news_pipeline(tmp_path):
    from src.pipeline import TradingPipeline
    from src.storage.db import Database
    p = TradingPipeline.__new__(TradingPipeline)
    p.db = Database(str(tmp_path / "t.db"))
    p.db.initialize()
    p.config = MagicMock()
    p.config.trading.universe = ["NVDA", "MSFT", "COST"]
    p.news_store = MagicMock()
    p.news_store.load_macro_narrative.return_value = None
    p.news_analyst = MagicMock()
    result = MagicMock()
    result.user_message = "u"
    result.raw_text = "{}"
    result.model = "m"
    result.tokens_used = result.input_tokens = result.output_tokens = 0
    result.cost_usd = 0.0
    p.news_analyst.analyze.return_value = (None, result)
    return p


def test_news_priority_symbols_held_then_pm_targets(tmp_path):
    import json
    p = _news_pipeline(tmp_path)
    p.db.get_positions = MagicMock(return_value=[{"symbol": "nvda", "qty": 5}])
    p.db.get_recent_agent_outputs = MagicMock(return_value=[
        {"full_response": json.dumps({"targets": [{"symbol": "MSFT"}, {"symbol": "NVDA"}]})},
        {"full_response": "not json"},
    ])
    assert p._news_priority_symbols() == ["NVDA", "MSFT"]


def test_run_news_update_merges_alpaca_mentions_first(tmp_path):
    from src.data.news import NewsDataProvider, NewsItem
    p = _news_pipeline(tmp_path)
    p.news_provider = NewsDataProvider()
    rss_item = NewsItem("Nvidia rallies", "", "CNBC Top News", None, "")
    alp_item = NewsItem("Nvidia faces class action", "", "Alpaca/benzinga", None, "")
    with patch.object(p.news_provider, "fetch_news", return_value=[rss_item]), \
            patch.object(p.news_provider, "fetch_alpaca_symbol_news",
                         return_value={"NVDA": [alp_item]}) as fa, \
            patch.object(p, "_news_priority_symbols", return_value=["NVDA"]):
        p._run_news_update("run-x", session="morning")
    fa.assert_called_once_with(["NVDA"], ["NVDA", "MSFT", "COST"])
    mentions = p.news_analyst.analyze.call_args.kwargs["stock_mentions"]
    assert [i.title for i in mentions["NVDA"]] == ["Nvidia faces class action", "Nvidia rallies"]
    # The PM-facing general news text is RSS only.
    assert "class action" not in p.news_analyst.analyze.call_args.kwargs["news_text"]


def test_run_news_update_passes_the_holiday_gap_to_the_fetch(tmp_path):
    from src.data.news import NewsDataProvider
    p = _news_pipeline(tmp_path)
    p.news_provider = NewsDataProvider()
    with patch.object(p.news_provider, "fetch_news", return_value=[]) as fetch, \
            patch.object(p.news_provider, "fetch_alpaca_symbol_news", return_value={}), \
            patch.object(p, "_news_priority_symbols", return_value=[]), \
            patch.object(p, "_news_gap_hours", return_value=87):
        p._run_news_update("run-x", session="morning")
    fetch.assert_called_once_with(min_lookback_hours=87)


def test_news_analyst_is_told_the_window_that_was_fetched(tmp_path):
    """87h of holiday headlines under a "last 24 hours" header would be
    misdated, and the prompt keeps older headlines out of state_changes."""
    from src.agents.news_analyst import PROMPT_PATH, NewsAnalystAgent
    from src.data.news import NewsDataProvider
    p = _news_pipeline(tmp_path)
    p.news_provider = NewsDataProvider(feeds={})
    with patch.object(p.news_provider, "fetch_alpaca_symbol_news", return_value={}), \
            patch.object(p, "_news_priority_symbols", return_value=[]), \
            patch.object(p, "_news_gap_hours", return_value=87):
        p._run_news_update("run-x", session="morning")
    kwargs = p.news_analyst.analyze.call_args.kwargs
    assert kwargs["lookback_hours"] == 87

    agent = NewsAnalystAgent.__new__(NewsAnalystAgent)
    assert "## General News (last 87 hours)" in agent.build_user_message(**kwargs)
    kwargs.pop("lookback_hours")
    assert "## General News (last 24 hours)" in agent.build_user_message(**kwargs)
    assert "older than 24h" not in PROMPT_PATH.read_text()


def test_run_news_update_survives_alpaca_failure(tmp_path):
    from src.data.news import NewsDataProvider, NewsItem
    p = _news_pipeline(tmp_path)
    p.news_provider = NewsDataProvider()
    rss_item = NewsItem("Nvidia rallies", "", "CNBC Top News", None, "")
    with patch.object(p.news_provider, "fetch_news", return_value=[rss_item]), \
            patch.object(p.news_provider, "fetch_alpaca_symbol_news",
                         side_effect=RuntimeError("boom")), \
            patch.object(p, "_news_priority_symbols", return_value=[]):
        p._run_news_update("run-x", session="morning")
    mentions = p.news_analyst.analyze.call_args.kwargs["stock_mentions"]
    assert [i.title for i in mentions["NVDA"]] == ["Nvidia rallies"]
