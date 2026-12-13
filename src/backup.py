"""Nightly backup of the trading DB + irreplaceable data/ files (audit #3).

The SQLite ledger (trades / insights / daily_pnl / agent_logs — the BUY-lot
FIFO, PM memory, evolution inputs and the paper dataset) and the LLM-written
file stores lived only on one non-RAID SSD. This module:

  1. takes a WAL-safe online copy of ``data/quant_agent.db`` through the
     sqlite3 backup API from a READ-ONLY connection (never blocks or writes
     the live DB), into ``<backup_dir>/daily/quant_agent-YYYYMMDD.db``;
  2. runs ``PRAGMA integrity_check`` on the copy (a bad copy is deleted and
     the run fails loudly);
  3. keeps one ``weekly/`` copy per ISO week;
  4. incrementally mirrors the irreplaceable data/ subdirs into
     ``<backup_dir>/files/`` (copy-if-changed, rsync -a semantics WITHOUT
     --delete, so files pruned in production stay in the backup). Raw EDGAR
     ``*.html`` filings are skipped — they can be re-downloaded;
  5. rotates to 14 daily + 8 weekly DB copies.

STDLIB ONLY on purpose: the systemd unit runs it with the system
``/usr/bin/python3`` so a broken project venv (2026-12-06) cannot also take
out the backups. Never run inside a trading session — its own timer fires
at 23:30 ET, outside every SESSION_WINDOW.

``newest_backup_age_hours`` is shared with the evening push, which shows a
warning line when the newest DB copy is older than ``STALE_AFTER_HOURS``.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import time
from datetime import date, datetime
from pathlib import Path

DEFAULT_PRIMARY_DIR = Path("/mnt/data/yebo/backups/quant-agent")
DEFAULT_FALLBACK_DIR = Path.home() / "quant-agent-backups"
DAILY_KEEP = 14
WEEKLY_KEEP = 8
STALE_AFTER_HOURS = 48.0
DB_PREFIX = "quant_agent-"
DB_SUFFIX = ".db"

# data/ subdirectories mirrored into <backup_dir>/files/. Everything an LLM
# wrote or a session decided is here; pricing_cache.json and the raw EDGAR
# filings are re-fetchable and skipped.
MIRROR_SUBDIRS = (
    "evolution", "checkpoints", "evening_replays", "news", "macro", "tech",
    "earnings", "alpaca",
)
# Inside data/earnings only the LLM analyses + provider state are kept.
_EARNINGS_KEEP_SUFFIXES = (".md", ".json")
_SKIP_SUFFIXES = (".html", ".htm", ".tmp")
_SKIP_NAMES = (".DS_Store",)


class BackupError(RuntimeError):
    pass


def read_dotenv_value(dotenv_path: Path, key: str) -> str | None:
    """Return ``key``'s value from a bash-style ``.env`` (``[export ]K=V``,
    optional matching quotes), or None. Never raises.

    The backup timer runs without the wrapper (which sources .env), so a
    QUANT_AGENT_BACKUP_DIR set only in .env would otherwise send the copies
    to the default dir while the evening staleness check — which DOES see
    .env — looks at the override and reports a permanent false STALE.
    Only this one key is read; no other .env content enters the process.
    """
    try:
        lines = Path(dotenv_path).read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    value = None
    for raw in lines:
        line = raw.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, sep, rest = line.partition("=")
        if not sep or name.strip() != key:
            continue
        rest = rest.strip()
        if len(rest) >= 2 and rest[0] == rest[-1] and rest[0] in "'\"":
            rest = rest[1:-1]
        value = rest  # last assignment wins, as when bash sources the file
    return value


def resolve_backup_dir(env: dict | None = None) -> Path:
    """QUANT_AGENT_BACKUP_DIR if set; else the RAID1 path when its parent is
    writable; else ~/quant-agent-backups."""
    env = os.environ if env is None else env
    override = (env.get("QUANT_AGENT_BACKUP_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    primary = DEFAULT_PRIMARY_DIR
    probe = primary if primary.exists() else primary.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if probe.exists() and os.access(probe, os.W_OK):
        return primary
    return DEFAULT_FALLBACK_DIR


def _db_name(day: date) -> str:
    return f"{DB_PREFIX}{day.strftime('%Y%m%d')}{DB_SUFFIX}"


def _parse_db_date(name: str) -> date | None:
    if not (name.startswith(DB_PREFIX) and name.endswith(DB_SUFFIX)):
        return None
    stamp = name[len(DB_PREFIX):-len(DB_SUFFIX)]
    try:
        return datetime.strptime(stamp, "%Y%m%d").date()
    except ValueError:
        return None


def backup_database(db_path: Path, dest: Path) -> None:
    """WAL-safe online copy of ``db_path`` to ``dest`` + integrity check.

    Copies into ``dest.tmp`` then renames, so a crash never leaves a
    half-written file under the final name. Raises BackupError on any
    failure (the partial copy is removed).
    """
    db_path = Path(db_path)
    dest = Path(dest)
    if not db_path.exists():
        raise BackupError(f"database not found: {db_path}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            dst = sqlite3.connect(str(tmp))
            try:
                src.backup(dst)
                # The live DB is WAL; the copy is a standalone file — switch
                # it to a rollback journal so it never needs -wal/-shm
                # side files to be read (or restored).
                dst.execute("PRAGMA journal_mode=DELETE")
            finally:
                dst.close()
        finally:
            src.close()
        check = sqlite3.connect(f"file:{tmp}?mode=ro", uri=True)
        try:
            rows = check.execute("PRAGMA integrity_check").fetchall()
        finally:
            check.close()
        if rows != [("ok",)]:
            raise BackupError(f"integrity_check failed on copy: {rows[:5]}")
        os.replace(tmp, dest)
    except BaseException as exc:
        try:
            tmp.unlink()
        except OSError:
            pass
        if isinstance(exc, BackupError):
            raise
        if isinstance(exc, Exception):
            raise BackupError(f"backup of {db_path} failed: {exc}") from exc
        raise


def _wanted(rel: Path, top: str) -> bool:
    name = rel.name
    if name in _SKIP_NAMES or name.endswith(_SKIP_SUFFIXES):
        return False
    if top == "earnings":
        return name.endswith(_EARNINGS_KEEP_SUFFIXES)
    return True


def mirror_data_files(data_dir: Path, dest_root: Path,
                      subdirs: tuple[str, ...] = MIRROR_SUBDIRS) -> int:
    """Copy new/changed files from ``data_dir/<subdir>`` into ``dest_root``.

    rsync -a semantics without --delete: a file is copied when it is missing
    in the backup or its size / mtime differ; nothing in the backup is ever
    removed. Returns the number of files copied.
    """
    data_dir = Path(data_dir)
    dest_root = Path(dest_root)
    copied = 0
    for top in subdirs:
        src_top = data_dir / top
        if not src_top.is_dir():
            continue
        for path in src_top.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(data_dir)
            if not _wanted(rel, top):
                continue
            target = dest_root / rel
            try:
                st = path.stat()
                if target.exists():
                    tst = target.stat()
                    if tst.st_size == st.st_size and int(tst.st_mtime) == int(st.st_mtime):
                        continue
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + ".bak-tmp")
                shutil.copy2(path, tmp)
                os.replace(tmp, target)
                copied += 1
            except OSError:
                # A file vanishing mid-walk (a prune / atomic rename racing
                # us) must not fail the whole backup.
                continue
    return copied


def rotate(directory: Path, keep: int) -> list[Path]:
    """Keep the ``keep`` newest dated DB copies in ``directory``; delete the
    rest. Files that don't match the naming scheme are never touched."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    dated = sorted(
        ((d, p) for p in directory.iterdir()
         if p.is_file() and (d := _parse_db_date(p.name)) is not None),
        key=lambda item: item[0],
        reverse=True,
    )
    removed: list[Path] = []
    for _, path in dated[keep:]:
        try:
            path.unlink()
            removed.append(path)
        except OSError:
            pass
    return removed


def ensure_weekly(daily_copy: Path, weekly_dir: Path, today: date) -> Path | None:
    """Keep one weekly copy per ISO week (the first successful run of the
    week). Returns the new weekly path, or None when this week already has
    one."""
    weekly_dir = Path(weekly_dir)
    weekly_dir.mkdir(parents=True, exist_ok=True)
    this_week = today.isocalendar()[:2]
    for p in weekly_dir.iterdir():
        d = _parse_db_date(p.name)
        if d is not None and d.isocalendar()[:2] == this_week:
            return None
    target = weekly_dir / _db_name(today)
    tmp = target.with_name(target.name + ".tmp")
    shutil.copy2(daily_copy, tmp)
    os.replace(tmp, target)
    return target


def run_backup(project_root: Path, backup_dir: Path, today: date,
               daily_keep: int = DAILY_KEEP, weekly_keep: int = WEEKLY_KEEP) -> dict:
    """Full nightly backup. Raises BackupError if the DB copy fails; the
    file mirror is best-effort and reported in the summary."""
    project_root = Path(project_root)
    backup_dir = Path(backup_dir)
    data_dir = project_root / "data"
    daily_dir = backup_dir / "daily"
    weekly_dir = backup_dir / "weekly"

    started = time.monotonic()
    daily_copy = daily_dir / _db_name(today)
    backup_database(data_dir / "quant_agent.db", daily_copy)
    weekly = ensure_weekly(daily_copy, weekly_dir, today)
    mirror_error = None
    try:
        copied = mirror_data_files(data_dir, backup_dir / "files")
    except Exception as exc:  # noqa: BLE001
        copied = 0
        mirror_error = str(exc)
    removed = rotate(daily_dir, daily_keep) + rotate(weekly_dir, weekly_keep)
    return {
        "db_copy": str(daily_copy),
        "db_bytes": daily_copy.stat().st_size,
        "weekly_copy": str(weekly) if weekly else None,
        "files_copied": copied,
        "mirror_error": mirror_error,
        "rotated_out": [p.name for p in removed],
        "elapsed_s": round(time.monotonic() - started, 1),
    }


def newest_backup_age_hours(backup_dir: Path | None = None,
                            now: float | None = None) -> float | None:
    """Age in hours of the newest DB copy (daily/ or weekly/), or None when
    there is no copy at all. Never raises."""
    try:
        backup_dir = resolve_backup_dir() if backup_dir is None else Path(backup_dir)
        newest = None
        for sub in ("daily", "weekly"):
            d = backup_dir / sub
            if not d.is_dir():
                continue
            for p in d.iterdir():
                if p.is_file() and _parse_db_date(p.name) is not None:
                    m = p.stat().st_mtime
                    newest = m if newest is None or m > newest else newest
        if newest is None:
            return None
        now = time.time() if now is None else now
        return max(0.0, (now - newest) / 3600.0)
    except Exception:  # noqa: BLE001
        return None


def backup_staleness_warning(backup_dir: Path | None = None,
                             now: float | None = None) -> str | None:
    """One-line evening warning when the newest backup is missing or older
    than STALE_AFTER_HOURS; None (silent) otherwise. Never raises."""
    try:
        resolved = resolve_backup_dir() if backup_dir is None else Path(backup_dir)
        age = newest_backup_age_hours(resolved, now=now)
        if age is None:
            return f"no DB backup found in {resolved}"
        if age > STALE_AFTER_HOURS:
            return f"newest DB backup is {age:.0f}h old ({resolved})"
        return None
    except Exception:  # noqa: BLE001
        return None
