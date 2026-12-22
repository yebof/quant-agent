#!/usr/bin/env python3
"""One-off: re-read cached filings whose analysis carries no financial data.

Before the 2026-12 extractor fixes the analyst got a table of contents instead
of the financial statements for about a quarter of the filings (27 on
2026-12-22, AAPL, GOOGL, META, MA and V among them). Their manifest entry is
confirmed, so no session reads them again before the next quarterly report.

For each symbol whose latest analysis is UNREAD (the PM's own test) this
re-extracts the saved HTML with the current extractor, runs the normal earnings
agent (same prompt, same prior-quarter context) and then commits the way
run_earnings_preprocess does: markdown, agent_log, confirm_filing. Filing date
and form stay the original ones and the manifest entry is never cleared, so no
session sees the name as new / JUST FILED at any point. A failed analysis
records no strike and leaves everything as it was. The old analysis is kept
next to the new one as unread_backup_analysis_{form}_{date}.md.

    set -a; source .env; set +a
    python scripts/reanalyze_unread_filings.py                 # dry run (default)
    python scripts/reanalyze_unread_filings.py --apply
    python scripts/reanalyze_unread_filings.py --apply --hold-session-lock

--apply refuses while a session lock exists, and inside every session window
(earnings_catchup and the 09:30-16:00 intra_check window included) or within 10
minutes of one. --hold-session-lock takes the wrapper's own lock instead, so it
may also run in a window; the one thing it still refuses is the window of a
once-a-day session that has not completed today, because that session would find
the lock and could lose its only tick.

It starts no new batch once --max-cost could be passed, after --max-minutes, or
after the first Ctrl-C / SIGTERM; finished filings are already committed and a
rerun continues with the rest.

Exit status: 0 all done, 1 some analyses failed, 2 refused, 3 stopped early
with filings left.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import signal
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.portfolio_manager import _earnings_read_state  # noqa: E402
from src.data.earnings import (  # noqa: E402
    _FIN_NUMERIC_RE, _MIN_FIN_NUMERIC_TOKENS, ETFS, EarningsDataProvider, EarningsReport,
)
from src.data.earnings_deep_dive import _extract_json_block  # noqa: E402
from src.pipeline_context import RunContext  # noqa: E402
from src.storage.db import Database  # noqa: E402
from src.trading_calendar import SESSION_WINDOWS, et_now, format_window, is_weekday  # noqa: E402
from src.util.session_lock import (  # noqa: E402
    SessionLock, SessionLockHeld, lock_owner, session_done_today,
)

logger = logging.getLogger("reanalyze_unread_filings")

WORKERS = 3
WINDOW_MARGIN_MIN = 10
# Charged for a call that has not finished, failed, or has no price. Opus 5.5
# earnings calls cost 0.24 on average and 0.33 at most (116 calls to 12-18).
RESERVE_USD = 0.35
# Modes that tick every 30 minutes all window long: skipping some is harmless,
# and intra_check ignores the lock anyway.
GUARDLESS_MODES = {"intra_check", "earnings_catchup"}
BACKUP_PREFIX = "unread_backup_"     # must not match the readers' analysis_*.md glob

_ROW_VALUE = r"[^\n]{0,80}\n+[\s$(]*\d[\d,.]+"
_REVENUE_ROW_RE = re.compile(r"(?i)\b(?:revenues?|sales)\b" + _ROW_VALUE)
_NET_INCOME_ROW_RE = re.compile(r"(?i)\bnet\s+(?:income|earnings|loss|\(loss\))" + _ROW_VALUE)


@dataclass
class Target:
    report: EarningsReport
    old: dict

    @property
    def key(self) -> str:
        return f"{self.report.symbol}_{self.report.form_type}"

    @property
    def analysis(self) -> Path:
        return Path(self.report.analysis_path)

    @property
    def backup(self) -> Path:
        return self.analysis.with_name(BACKUP_PREFIX + self.analysis.name)


def has_income_statement(text: str) -> bool:
    """True when the financial-statements section the analyst will get holds a
    revenue row and a net income row, each followed by a figure. Numbers alone
    are not enough: a lease or environmental note is dense in them too."""
    match = re.search(r"=== FINANCIAL STATEMENTS ===\n(.*?)(?=\n=== [A-Z ]+ ===\n|\Z)", text, re.S)
    body = match.group(1) if match else ""
    return (len(_FIN_NUMERIC_RE.findall(body)) >= _MIN_FIN_NUMERIC_TOKENS
            and bool(_REVENUE_ROW_RE.search(body)) and bool(_NET_INCOME_ROW_RE.search(body)))


def _load(path: Path) -> dict | None:
    data = _extract_json_block(path.read_text(), path=path)
    return data if isinstance(data, dict) else None


def find_targets(provider: EarningsDataProvider, symbols: list[str]):
    """(targets, [(symbol, reason)]) for the symbols whose latest analysis is UNREAD."""
    targets, skipped = [], []
    for symbol in symbols:
        latest = None if symbol in ETFS else provider._get_existing_analysis(symbol)
        if latest is None:
            continue
        old = _load(Path(latest.analysis_path))
        if old is None or _earnings_read_state(old) != "UNREAD":
            continue
        entry = provider.manifest.get(f"{symbol}_{latest.form_type}") or {}
        label = f"{latest.form_type} {latest.filing_date}"
        if (entry.get("filing_date") != latest.filing_date or entry.get("failed_attempts")
                or entry.get("abandoned") or not entry.get("local_path")):
            skipped.append((symbol, f"{label}: manifest does not hold it as a confirmed filing "
                                    f"({json.dumps(entry)}), sessions will handle it"))
            continue
        target = Target(EarningsReport(
            symbol=symbol, form_type=latest.form_type, filing_date=latest.filing_date,
            filing_path=entry["local_path"], analysis_path=latest.analysis_path,
            text_excerpt="", is_new=True), old)
        if (target.backup.exists()
                and target.backup.read_bytes() != target.analysis.read_bytes()):
            skipped.append((symbol, f"{label}: already re-analysed and still UNREAD"))
            continue
        if not Path(entry["local_path"]).exists():
            skipped.append((symbol, f"{label}: {entry['local_path']} is missing"))
            continue
        text = provider._extract_text(entry["local_path"])
        if not has_income_statement(text):
            skipped.append((symbol, f"{label}: extracted text ({len(text)} chars) still has no "
                                    "income statement"))
            continue
        target.report.text_excerpt = text
        targets.append(target)
    # Newest filings first: the most useful ones when the budget runs out.
    targets.sort(key=lambda t: t.report.filing_date, reverse=True)
    return targets, skipped


def blocking_window(now: datetime, holds_lock: bool, cache_dir: Path | None) -> str | None:
    """The session window that forbids running at `now`, or None."""
    if not is_weekday(now.date()):
        return None
    minute = now.hour * 60 + now.minute
    for mode, (lo, hi) in SESSION_WINDOWS.items():
        if not lo - WINDOW_MARGIN_MIN <= minute <= hi:
            continue
        if holds_lock and (mode in GUARDLESS_MODES
                           or session_done_today(mode, now.date().isoformat(), cache_dir)):
            continue
        return f"{mode} window {format_window(mode)}"
    return None


def build_agent(config):
    """The earnings analyst exactly as TradingPipeline builds it."""
    from src.agents.base import _is_deepseek_model, _is_openai_model
    from src.agents.earnings_analyst import EarningsAnalystAgent

    def key_for(model: str) -> str:
        if _is_deepseek_model(model):
            return config.api_keys.deepseek
        return config.api_keys.openai if _is_openai_model(model) else config.api_keys.anthropic

    llm, name = config.llm, "earnings_analyst"
    fallback = llm.get_fallback_model(name)
    return EarningsAnalystAgent(
        api_key=key_for(llm.earnings_analyst_model), model=llm.earnings_analyst_model,
        max_tokens=llm.get_max_tokens(name), effort=llm.get_effort(name),
        fallback_model=fallback,
        fallback_api_key=key_for(fallback) if fallback else config.api_keys.anthropic)


class CostMeter:
    """Adds up what every agent.run() cost, failed analyses included (those
    never reach the caller of analyze_reports)."""

    def __init__(self, agent):
        self.spent, self.reserve = 0.0, RESERVE_USD
        self._lock, self._run = threading.Lock(), agent.run
        agent.run = self.run

    def run(self, **kwargs):
        cost = None
        try:
            result = self._run(**kwargs)
            cost = result.cost_usd
            return result
        finally:
            with self._lock:
                self.spent += RESERVE_USD if cost is None else cost
                self.reserve = max(self.reserve, cost or 0.0)

    def affordable(self, limit: float) -> int:
        """How many more filings fit under `limit` at the worst price seen."""
        return max(0, int((limit - self.spent) / self.reserve + 1e-9))


class Interrupt:
    """First SIGINT / SIGTERM / SIGHUP: finish the batch in flight, then stop.
    A second one raises, and the lock is released on the way out."""

    SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def __init__(self):
        self.seen: int | None = None

    def _handle(self, signum, _frame):
        if self.seen is not None:
            raise SystemExit(128 + signum)
        self.seen = signum
        logger.warning("signal %d: stopping after the filings in flight", signum)

    def __enter__(self):
        self._previous = {s: signal.signal(s, self._handle) for s in self.SIGNALS}
        return self

    def __exit__(self, *exc):
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)


def _log_result(db: Database, run_id: str, res: dict, default_model: str) -> None:
    """Same agent_logs row as run_earnings_preprocess._log_result."""
    result, analysis = res["agent_result"], res["analysis"]
    sentiment = (analysis.get("investment_implications") or {}).get("sentiment", "?")
    db.insert_agent_log(
        agent_name="earnings_analyst_preprocess", run_id=run_id,
        input_summary=f"{res['symbol']} {res['form_type']} filed {res['filing_date']}",
        input_message=result.user_message, output_summary=f"sentiment={sentiment}",
        full_response=result.raw_text, model=result.model or default_model,
        tokens_used=result.tokens_used, input_tokens=result.input_tokens,
        output_tokens=result.output_tokens, cost_usd=result.cost_usd,
        cache_write_tokens=result.cache_write_tokens, cache_read_tokens=result.cache_read_tokens)


def _confirm(provider: EarningsDataProvider, target: Target) -> bool:
    """confirm_filing on the manifest as it is on disk now; never replaces an
    entry that has moved on to another filing."""
    fresh = provider._load_manifest()
    if (fresh.get(target.key) or {}).get("filing_date") != target.report.filing_date:
        logger.error("%s: manifest moved to another filing meanwhile, not confirmed", target.key)
        return False
    provider.manifest = fresh
    provider.confirm_filing(target.report)
    return True


def _figures(analysis: dict) -> str:
    revenue = str((analysis.get("revenue") or {}).get("total") or "-")
    eps = str((analysis.get("profitability") or {}).get("eps") or "-")
    impl = analysis.get("investment_implications") or {}
    return (f"{_earnings_read_state(analysis):<8}{impl.get('sentiment', '?')}/"
            f"{impl.get('conviction', '?')}, revenue {revenue[:48]}, EPS {eps[:32]}")


def process(targets: list[Target], provider, agent, db, *, model: str, max_cost: float,
            stop_reason) -> tuple[dict[str, dict], list[Target], str | None, float]:
    """Batches of WORKERS through analyze_reports. Returns
    ({key: new analysis}, failed, why it stopped early, spent)."""
    meter, run_id = CostMeter(agent), RunContext.start("earnings_preprocess").run_id
    done: dict[str, dict] = {}
    failed: list[Target] = []
    queue = list(targets)
    print(f"run_id {run_id}")
    while queue:
        size = min(WORKERS, meter.affordable(max_cost))
        why = stop_reason() or (None if size else f"--max-cost {max_cost:g} USD")
        if why:
            return done, failed, why, meter.spent
        batch, queue = queue[:size], queue[size:]
        by_symbol = {t.report.symbol: t for t in batch}
        for t in batch:
            if not t.backup.exists():
                tmp = t.backup.with_name(t.backup.name + ".tmp")
                tmp.write_bytes(t.analysis.read_bytes())
                os.replace(tmp, t.backup)

        def _commit(res, report):
            target = by_symbol[report.symbol]
            done[target.key] = res["analysis"]
            try:
                _log_result(db, run_id, res, model)      # log before confirm
            except Exception as exc:  # noqa: BLE001 — as in the session
                logger.error("%s: agent_log insert failed: %s", target.key, exc)
            _confirm(provider, target)
            print(f"  done {target.key}: {_figures(res['analysis'])}", flush=True)

        # `outcome` makes this caller own failures: no strike is recorded.
        agent.analyze_reports([t.report for t in batch], on_result=_commit,
                              max_workers=WORKERS, outcome={})
        for t in batch:
            if t.key not in done:
                failed.append(t)
                if t.backup.read_bytes() == t.analysis.read_bytes():
                    t.backup.unlink()
    return done, failed, None, meter.spent


def run(argv: list[str] | None = None, *, agent=None, config=None, now=et_now,
        cache_dir: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="list the filings only (default)")
    mode.add_argument("--apply", action="store_true", help="call the LLM and write")
    parser.add_argument("--hold-session-lock", action="store_true",
                        help="keep sessions out with the wrapper's lock; allowed in a window")
    parser.add_argument("--max-cost", type=float, default=8.0, help="USD, default 8")
    parser.add_argument("--max-minutes", type=float, default=20.0,
                        help="start no batch after this long (default 20: the wrapper takes a "
                             "lock older than 30 minutes for a crashed one)")
    parser.add_argument("--symbols", help="comma-separated subset of the universe")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT,
                        help="directory holding data/ (default: this checkout)")
    args = parser.parse_args(argv)
    os.chdir(args.project_root)     # every stored path is relative to it

    def refusal() -> str | None:
        owner = lock_owner(cache_dir)
        if owner is not None:
            return f"a session lock is held ({owner})"
        return blocking_window(now(), args.hold_session_lock, cache_dir)

    if args.apply and (why := refusal()):
        print(f"REFUSED: {why}", file=sys.stderr)
        return 2
    if config is None:
        from src.config import load_config
        config = load_config(PROJECT_ROOT / "config" / "settings.yaml")
    symbols = list(config.trading.universe)
    if args.symbols:
        wanted = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
        if unknown := wanted - set(symbols):
            parser.error(f"not in the universe: {', '.join(sorted(unknown))}")
        symbols = [s for s in symbols if s in wanted]

    lock = SessionLock("reanalyze_unread_filings", cache_dir) if (
        args.apply and args.hold_session_lock) else None
    with Interrupt() if args.apply else nullcontext() as interrupt:
        try:
            with lock or nullcontext():
                return _run_locked(args, symbols, config, agent, now, cache_dir, lock, interrupt)
        except SessionLockHeld as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 2


def _run_locked(args, symbols, config, agent, now, cache_dir, lock, interrupt) -> int:
    started = time.monotonic()
    provider = EarningsDataProvider()
    entries_before = json.loads(json.dumps(provider.manifest))
    targets, skipped = find_targets(provider, symbols)

    print(f"{'APPLY' if args.apply else 'DRY RUN'}  data={Path('data').resolve()}")
    print(f"{len(targets)} UNREAD filing(s) to re-analyse "
          f"(at most about ${len(targets) * RESERVE_USD:.2f}, --max-cost {args.max_cost:g}):")
    for t in targets:
        text = t.report.text_excerpt
        print(f"  {t.key:<11} {t.report.filing_date}  {len(text):>6} chars, "
              f"{len(_FIN_NUMERIC_RE.findall(text)):>4} figures  | {_figures(t.old)}")
    print(f"{len(skipped)} skipped" + (":" if skipped else ""))
    for symbol, reason in skipped:
        print(f"  {symbol:<6} {reason}")
    if not args.apply:
        print("DRY RUN: no LLM call, nothing written.")
        return 0
    if not targets:
        print("Nothing to do.")
        return 0

    def stop_reason() -> str | None:
        if interrupt.seen is not None:
            return f"signal {interrupt.seen}"
        if time.monotonic() - started > args.max_minutes * 60:
            return f"--max-minutes {args.max_minutes:g}"
        if lock is not None and not lock.still_owned():
            return "the session lock was taken over"
        if lock is None and lock_owner(cache_dir) is not None:
            return "a session started"
        return blocking_window(now(), lock is not None, cache_dir)

    db = Database(config.storage.db_path)
    db.initialize()
    try:
        done, failed, stopped, spent = process(
            targets, provider, agent or build_agent(config), db,
            model=config.llm.earnings_analyst_model, max_cost=args.max_cost,
            stop_reason=stop_reason)
    finally:
        db.close()

    print("\nbefore -> after")
    for t in targets:
        if t.key in done:
            print(f"  {t.key:<11} {_figures(t.old)}\n  {'':<11} {_figures(done[t.key])}")
    left = [t for t in targets if t.key not in done and t not in failed]
    if failed:
        print("failed (old analysis kept, no strike recorded): " + ", ".join(t.key for t in failed))
    if left:
        print(f"stopped early ({stopped}); left for a rerun: " + ", ".join(t.key for t in left))
    entries_now = provider._load_manifest()
    changed = {k for k in entries_before.keys() | entries_now.keys()
               if entries_before.get(k) != entries_now.get(k)}
    print(f"{len(done)} re-analysed, spent ${spent:.2f}. Manifest entries changed: "
          f"{', '.join(sorted(changed)) or 'none (dates, forms and paths as before)'}")
    return 1 if failed else 3 if left else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    sys.exit(run())
