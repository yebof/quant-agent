"""File-store retention for stores added after the 2026-05 prune work.

Two directories grew unbounded (2026-12-13 audit #41):

  * ``data/checkpoints/YYYY-MM-DD-<session>.{json,status,json.tmp}`` — the
    morning decision
    checkpoint (~1.8 MB each). ``decision_checkpoint.load()`` only ever reads
    TODAY's file and rejects anything older than 90 minutes, so files from
    previous days are dead weight. Deleted after ``CHECKPOINT_KEEP_DAYS``;
    today's file is never touched whatever the clock says.
  * ``data/evening_replays/YYYY-MM-DD.json`` — the frozen evening-analyst
    inputs (1-2 MB/day). They are research / paper evidence, so they can be
    gzip-compressed after ``REPLAY_GZIP_AFTER_DAYS`` but are NEVER deleted.
    ``load_evening_replay`` reads either form transparently. Compression is
    OPT-IN (env ``QUANT_AGENT_GZIP_EVENING_REPLAYS=1``, off by default):
    out-of-repo paper scripts read the plain ``<date>.json`` files directly
    and would break on the first evening that compressed them.

Dates come from the file NAME (ET session keys), not mtime, so a copied or
touched file can't be mis-aged. Every function is best-effort per file and
returns a count; callers wrap the whole call in try/except as well.
"""
from __future__ import annotations

import gzip
import json
import logging
import os
import re
import shutil
from datetime import date, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

CHECKPOINT_KEEP_DAYS = 14
REPLAY_GZIP_AFTER_DAYS = 30
EVENING_REPLAY_DIR = Path("data/evening_replays")

# .status = decision_checkpoint.write_status; .json.tmp = a write killed
# mid-flight. Both are dated by name and as dead as an old .json.
_CHECKPOINT_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-[A-Za-z_]+\.(?:json|status|json\.tmp)$")
REPLAY_GZIP_ENV = "QUANT_AGENT_GZIP_EVENING_REPLAYS"
_REPLAY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


def _parse_date(text: str) -> date | None:
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def replay_gzip_enabled() -> bool:
    """True only when ``QUANT_AGENT_GZIP_EVENING_REPLAYS`` is explicitly on."""
    return os.environ.get(REPLAY_GZIP_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def prune_checkpoints(
    checkpoint_dir: Path,
    today: date,
    keep_days: int = CHECKPOINT_KEEP_DAYS,
) -> int:
    """Delete ``<date>-<session>.{json,status,json.tmp}`` older than ``keep_days``.

    Never deletes a file dated today (or later). Unrecognised names are
    left alone.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        return 0
    cutoff = today - timedelta(days=keep_days)
    removed = 0
    for path in checkpoint_dir.iterdir():
        m = _CHECKPOINT_RE.match(path.name)
        if not m or not path.is_file():
            continue
        file_date = _parse_date(m.group(1))
        if file_date is None or file_date >= today or file_date >= cutoff:
            continue
        try:
            path.unlink()
            removed += 1
        except OSError as exc:
            logger.warning("checkpoint prune: could not delete %s: %s", path, exc)
    return removed


def gzip_old_evening_replays(
    replay_dir: Path,
    today: date,
    older_than_days: int = REPLAY_GZIP_AFTER_DAYS,
) -> int:
    """gzip ``<date>.json`` replays older than ``older_than_days``.

    Writes ``<date>.json.gz`` via a tmp file + os.replace, then removes the
    plain file — a crash at any point leaves at least one complete copy.
    Never deletes replay content.
    """
    replay_dir = Path(replay_dir)
    if not replay_dir.is_dir():
        return 0
    cutoff = today - timedelta(days=older_than_days)
    compressed = 0
    for path in sorted(replay_dir.iterdir()):
        m = _REPLAY_RE.match(path.name)
        if not m or not path.is_file():
            continue
        file_date = _parse_date(m.group(1))
        if file_date is None or file_date >= today or file_date >= cutoff:
            continue
        gz_path = path.with_name(path.name + ".gz")
        tmp_path = path.with_name(path.name + ".gz.tmp")
        try:
            with open(path, "rb") as src, gzip.open(tmp_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            os.replace(tmp_path, gz_path)
            path.unlink()
            compressed += 1
        except OSError as exc:
            logger.warning("evening replay gzip failed for %s: %s", path, exc)
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return compressed


def load_evening_replay(replay_dir: Path, date_iso: str) -> dict | None:
    """Read the frozen evening inputs for ``date_iso`` (plain or gzipped).

    Returns None when neither ``<date>.json`` nor ``<date>.json.gz`` exists.
    """
    replay_dir = Path(replay_dir)
    plain = replay_dir / f"{date_iso}.json"
    if plain.exists():
        return json.loads(plain.read_text())
    gz = replay_dir / f"{date_iso}.json.gz"
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return None
