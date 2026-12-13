#!/usr/bin/env python3
"""Nightly backup of data/quant_agent.db + irreplaceable data/ files.

Run by scripts/systemd/quant-agent-backup.{service,timer} (Mon-Sat 23:30 ET,
outside every session window) with the SYSTEM python3 — the logic in
src/backup.py is stdlib-only so a broken project venv can't stop backups.

    python3 scripts/backup_db.py                # default backup dir
    QUANT_AGENT_BACKUP_DIR=/path python3 scripts/backup_db.py
    python3 scripts/backup_db.py --backup-dir /path --project-root /repo

Default backup dir: /mnt/data/yebo/backups/quant-agent (RAID1) when
writable, else ~/quant-agent-backups. The evening push warns when the newest
copy there is older than 48h. To override the dir, set
QUANT_AGENT_BACKUP_DIR in the project .env: the evening check sees it via the
wrapper, and this script reads that ONE key from .env itself when it is not
already in the environment, so both sides always resolve the same dir.
(--backup-dir is for manual one-off copies and is NOT seen by the check.)

Restore: stop the timers, copy daily/quant_agent-YYYYMMDD.db over
data/quant_agent.db (remove any stale -wal/-shm first), restart.
Exit status: 0 ok, 1 DB copy / integrity failure.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import os  # noqa: E402

from src.backup import (  # noqa: E402
    BackupError,
    read_dotenv_value,
    resolve_backup_dir,
    run_backup,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--backup-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    env = dict(os.environ)
    if not (env.get("QUANT_AGENT_BACKUP_DIR") or "").strip():
        from_dotenv = read_dotenv_value(args.project_root / ".env", "QUANT_AGENT_BACKUP_DIR")
        if from_dotenv:
            env["QUANT_AGENT_BACKUP_DIR"] = from_dotenv
    backup_dir = args.backup_dir or resolve_backup_dir(env)
    # Date the copy by the ET session date, like everything else.
    today = datetime.now(ZoneInfo("America/New_York")).date()
    try:
        summary = run_backup(args.project_root, backup_dir, today)
    except BackupError as exc:
        print(f"quant-agent backup FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"backup_dir": str(backup_dir), **summary}))
    if summary.get("mirror_error"):
        print(f"file mirror error: {summary['mirror_error']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
