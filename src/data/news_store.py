"""News storage — dated daily reports + persistent macro narrative."""

import json
import logging
import os
import re
import shutil
from datetime import date, timedelta
from pathlib import Path

from src.util.time import et_today

logger = logging.getLogger(__name__)


def _parse_iso_date(s: str) -> date | None:
    """Parse a 'YYYY-MM-DD' string to a date, or None if it isn't one."""
    try:
        return date.fromisoformat(s)
    except (ValueError, TypeError):
        return None


# key_state_tracker bounds (2026-12 audit #18). Under Opus 5.5 the tracker
# grew 17 → 132 keys in 7 weeks: every key kept, values rewritten as
# "Unchanged."/"Carried" placeholders (destroying the state text) or as dated
# event logs — and the whole thing is fed back into all 4 news sessions plus
# macro + PM. The prompt asks for <= ~25 entries of <= 300 chars; these are
# the code-side backstops, deliberately a bit looser than the prompt.
TRACKER_MAX_KEYS = 30
TRACKER_MAX_VALUE_CHARS = 400
# A value is a placeholder only when NOTHING substantive follows the marker:
# "Unchanged.", "Carried from prior session", "Same as before — no change".
# "Unchanged. The UK economy stalled in October…" carries real new state and
# must be kept (36 of 63 live "Unchanged…" values were of that shape), and
# "Carried-interest closure…" is not a marker at all.
_PLACEHOLDER_MARKER_RE = re.compile(
    r"^[\W_]*(?:unchanged|carried(?:\s+(?:forward|over))?|same\s+as\s+before|no\s+change)"
    r"(?![\w-])",
    re.IGNORECASE,
)
# Words that may follow a marker without making the value substantive.
_PLACEHOLDER_FILLER = frozenset({
    "from", "since", "as", "before", "prior", "previous", "yesterday", "last",
    "session", "sessions", "the", "today", "no", "new", "change", "changes",
    "update", "updates", "info", "information", "news", "same", "state",
    "carried", "forward", "over", "unchanged", "see", "above", "morning",
    "midday", "evening", "close", "report", "narrative", "value", "entry",
    # A bare confidence tag ("Unchanged, low.") restates nothing — restoring
    # the previous full state text beats keeping the tag alone.
    "low", "medium", "high", "confidence", "conviction", "inference",
})
_WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# "Unchanged. <restated state>" → "<restated state>": the marker is noise once
# the value is kept. Only a marker followed by sentence punctuation is
# stripped, so "Unchanged thesis, but …" keeps its grammar.
_LEADING_MARKER_RE = re.compile(
    r"^[\W_]*(?:unchanged|carried(?:\s+(?:forward|over))?)\s*[.:;—–]+\s*|"
    r"^[\W_]*(?:unchanged|carried(?:\s+(?:forward|over))?)\s+[-]+\s+",
    re.IGNORECASE,
)
# Sidecar {key: 'YYYY-MM-DD' last changed} — the tracker itself is a flat
# dict[str, str], so without this the key-cap drop order would be arbitrary.
# Deliberately NOT named macro_narrative_*.json (prune() treats those as
# dated backups).
_TRACKER_CHANGED_FILE = "key_state_tracker_changed.json"


def _is_placeholder(value: str) -> bool:
    """True only for a bare marker ("Unchanged.", "Carried from prior
    session") — never when substantive text follows it."""
    m = _PLACEHOLDER_MARKER_RE.match(value or "")
    if m is None:
        return False
    rest = _WORD_RE.findall(value[m.end():].lower())
    return all(w in _PLACEHOLDER_FILLER for w in rest)


def _strip_leading_marker(value: str) -> str:
    """Drop a leading "Unchanged." / "Carried —" from a substantive value."""
    stripped = _LEADING_MARKER_RE.sub("", value, count=1).strip()
    return stripped or value


def _clip(value: str, limit: int = TRACKER_MAX_VALUE_CHARS) -> str:
    value = value.strip()
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def _atomic_write(path: Path, data: str):
    """Write-to-temp-then-rename for crash safety."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    os.replace(str(tmp), str(path))


class NewsStore:
    def __init__(self, data_dir: str = "data/news"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _today_dir(self) -> Path:
        d = self.data_dir / str(et_today())
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ── Macro Narrative (persistent, evolves daily) ──

    def load_macro_narrative(self) -> dict | None:
        path = self.data_dir / "macro_narrative.json"
        if path.exists():
            try:
                return json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                logger.warning("Failed to load macro narrative")
        return None

    def _load_tracker_changed(self) -> dict[str, str]:
        path = self.data_dir / _TRACKER_CHANGED_FILE
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(k): str(v) for k, v in data.items()}

    def _bound_tracker(self, tracker: dict, previous: dict) -> tuple[dict, dict]:
        """Apply the key_state_tracker guards; returns (tracker, last_changed).

        1. A bare placeholder value ("Unchanged." / "Carried from prior
           session") for a key whose previous value is real state keeps the
           OLD text — the placeholder carries no state and would erase the
           real one. A marker followed by substantive text ("Unchanged. VRT
           now bullish…") is NEW state: it is kept, minus the leading marker.
        2. Values are clipped to TRACKER_MAX_VALUE_CHARS.
        3. Over TRACKER_MAX_KEYS keys → keep the most recently CHANGED ones
           (sidecar dates; a key the model changed today counts as today,
           an untracked pre-existing key as oldest), warn on the rest.
        """
        today = str(et_today())
        changed_on = self._load_tracker_changed()
        out: dict[str, str] = {}
        last_changed: dict[str, str] = {}
        carried: list[str] = []
        for raw_key, raw_val in tracker.items():
            key = str(raw_key)
            val = "" if raw_val is None else str(raw_val)
            old = previous.get(key)
            old = None if old is None else str(old)
            if _is_placeholder(val):
                # Never restore an old value that is itself a bare marker.
                if old is not None and not _is_placeholder(old):
                    val = old
                    carried.append(key)
            else:
                val = _strip_leading_marker(val)
            val = _clip(val)
            out[key] = val
            if old is not None and _clip(old) == val:
                last_changed[key] = changed_on.get(key, "")
            else:
                last_changed[key] = today
        if carried:
            logger.info(
                "Macro narrative: %d tracker value(s) were placeholders "
                "('Unchanged'/'Carried') — kept the previous state text: %s",
                len(carried), carried,
            )
        if len(out) > TRACKER_MAX_KEYS:
            order = {k: i for i, k in enumerate(out)}
            ranked = sorted(out, key=lambda k: (last_changed.get(k, ""), -order[k]),
                            reverse=True)
            keep = set(ranked[:TRACKER_MAX_KEYS])
            dropped = [k for k in out if k not in keep]
            logger.warning(
                "Macro narrative key_state_tracker has %d keys (> %d) — dropping "
                "the %d least recently changed: %s",
                len(out), TRACKER_MAX_KEYS, len(dropped), dropped,
            )
            out = {k: v for k, v in out.items() if k in keep}
            last_changed = {k: last_changed[k] for k in out}
        return out, last_changed

    def save_macro_narrative(self, narrative: dict) -> dict:
        """Persist the narrative after bounding its key_state_tracker (see
        _bound_tracker). Returns the narrative as saved so the caller can
        hand every consumer (daily report, PM) the same guarded tracker."""
        path = self.data_dir / "macro_narrative.json"
        if isinstance(narrative, dict) and isinstance(narrative.get("key_state_tracker"), dict):
            previous = self.load_macro_narrative() or {}
            prev_tracker = previous.get("key_state_tracker") if isinstance(previous, dict) else None
            tracker, last_changed = self._bound_tracker(
                narrative["key_state_tracker"],
                prev_tracker if isinstance(prev_tracker, dict) else {},
            )
            narrative = {**narrative, "key_state_tracker": tracker}
            try:
                _atomic_write(self.data_dir / _TRACKER_CHANGED_FILE,
                              json.dumps(last_changed, indent=2, ensure_ascii=False))
            except OSError as exc:
                logger.warning("Failed to write tracker last-changed sidecar: %s", exc)
        # Keep a dated backup before overwriting
        backup = self.data_dir / f"macro_narrative_{et_today()}.json"
        if path.exists() and not backup.exists():
            try:
                backup.write_text(path.read_text())
            except OSError:
                pass
        _atomic_write(path, json.dumps(narrative, indent=2, ensure_ascii=False))
        logger.info("Macro narrative updated → %s", path)
        return narrative

    # ── Daily Reports ──

    def save_daily_report(self, report: dict, session: str | None = None):
        """Save today's news intelligence report.

        Writes full_report.json (latest session wins — consumers that only
        want the latest snapshot read this). When `session` is provided,
        ALSO writes full_report_<session>.json so morning/midday/evening
        snapshots are individually recoverable. Session-tagged copies let
        the next session load the previous one as a diff baseline.
        """
        today_dir = self._today_dir()
        payload = json.dumps(report, indent=2, ensure_ascii=False)
        _atomic_write(today_dir / "full_report.json", payload)
        if session:
            _atomic_write(today_dir / f"full_report_{session}.json", payload)
        logger.info("Daily news report saved → %s (session=%s)", today_dir, session)

    def load_daily_report(self, session: str | None = None) -> dict | None:
        """Load today's news report.

        When `session` is provided, loads full_report_<session>.json. Without
        it, loads the latest (full_report.json). Returns None if the file
        doesn't exist or is corrupt.
        """
        today_dir = self.data_dir / str(et_today())
        name = f"full_report_{session}.json" if session else "full_report.json"
        path = today_dir / name
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to load daily report %s: %s", path, e)
            return None

    def save_stock_alerts(self, stock_news: dict):
        alerts_dir = self._today_dir() / "stock_alerts"
        alerts_dir.mkdir(exist_ok=True)
        for symbol, alerts in stock_news.items():
            path = alerts_dir / f"{symbol}.json"
            _atomic_write(path, json.dumps(alerts, indent=2, ensure_ascii=False))
        logger.info("Stock alerts saved for %d symbols", len(stock_news))

    def save_raw_headlines(self, headlines: list[dict]):
        path = self._today_dir() / "raw_headlines.json"
        _atomic_write(path, json.dumps(headlines, indent=2, ensure_ascii=False))

    def get_report_path(self) -> str:
        return str(self._today_dir())

    def recent_state_changes(self, lookback_days: int = 14, limit: int = 8) -> list[dict]:
        """Scan the last N dated reports for HIGH-conviction state_changes.

        Dedupes by `event` string — same event appearing across multiple days is
        kept as one entry with `first_seen_date` = oldest occurrence. Sorted
        newest-first so PM's prompt shows the most actionable items first.
        """
        from datetime import timedelta
        today = et_today()
        seen: dict[str, dict] = {}
        for days_ago in range(lookback_days):
            d = today - timedelta(days=days_ago)
            report_path = self.data_dir / str(d) / "full_report.json"
            if not report_path.exists():
                continue
            try:
                report = json.loads(report_path.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            for ch in report.get("state_changes", []) or []:
                if ch.get("conviction") != "high":
                    continue
                event = (ch.get("event") or "").strip()
                if not event:
                    continue
                # Oldest first-seen wins (so we know "how long has this been active")
                if event not in seen or seen[event]["first_seen_date"] > str(d):
                    seen[event] = {**ch, "first_seen_date": str(d)}
        return sorted(seen.values(),
                      key=lambda x: x.get("first_seen_date", ""),
                      reverse=True)[:limit]

    def prune(self, keep_days: int = 1000) -> int:
        """Delete dated daily-report dirs + dated macro_narrative backups older
        than `keep_days` (ET). The live ``macro_narrative.json`` is always kept.

        The SQLite side has tested prune_* methods; the file-stores had none,
        so ``data/news/`` accreted ~250 dated dirs/year forever (design-review
        finding). Nothing reads news artifacts older than ~14 days
        (recent_state_changes walks 14d; the quarterly digest reads the DB, not
        these files), so 1000d is very generous headroom.

        Best-effort: a failure on one entry is logged and the sweep continues.
        Returns the count of dated artifacts removed.
        """
        cutoff = et_today() - timedelta(days=keep_days)
        removed = 0
        try:
            entries = list(self.data_dir.iterdir())
        except OSError as exc:
            logger.warning("news prune: cannot list %s: %s", self.data_dir, exc)
            return 0
        for entry in entries:
            name = entry.name
            # Dated daily-report directory: 'YYYY-MM-DD'
            if entry.is_dir():
                d = _parse_iso_date(name)
                if d is not None and d < cutoff:
                    try:
                        shutil.rmtree(entry)
                        removed += 1
                    except OSError as exc:
                        logger.warning("news prune: failed to rm dir %s: %s", entry, exc)
                continue
            # Dated narrative backup: 'macro_narrative_YYYY-MM-DD.json' (never
            # the live 'macro_narrative.json').
            if name.startswith("macro_narrative_") and name.endswith(".json"):
                d = _parse_iso_date(name[len("macro_narrative_"):-len(".json")])
                if d is not None and d < cutoff:
                    try:
                        entry.unlink()
                        removed += 1
                    except OSError as exc:
                        logger.warning("news prune: failed to rm %s: %s", entry, exc)
        if removed:
            logger.info(
                "news prune: removed %d dated artifact(s) older than %s",
                removed, cutoff,
            )
        return removed
