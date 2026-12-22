"""The cross-mode session lock of scripts/run_if_et_window.sh, for python.

One-off maintenance scripts use it to keep trading sessions out while they
write data/. Same directory, same owner-file line, so the wrapper sees a held
lock as "another session is active" and its stale rules (age, dead pid, other
boot) apply unchanged. Unlike the wrapper, an existing lock is never reclaimed
here: a maintenance script can always be run again later.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from src.trading_calendar import session_date_key

_BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")


class SessionLockHeld(RuntimeError):
    pass


def default_cache_dir() -> Path:
    """Where the wrapper keeps its lock and last-run markers."""
    override = (os.environ.get("LAST_RUN_DIR_OVERRIDE") or "").strip()
    return Path(override) if override else Path.home() / ".cache" / "quant-agent"


def lock_dir(cache_dir: Path | None = None) -> Path:
    return Path(cache_dir or default_cache_dir()) / "active-session.lock"


def lock_owner(cache_dir: Path | None = None) -> str | None:
    """The owner line while the lock exists ("unknown" when unreadable), else None."""
    directory = lock_dir(cache_dir)
    if not directory.exists():
        return None
    try:
        return (directory / "owner").read_text().strip() or "unknown"
    except OSError:
        return "unknown"


def session_done_today(mode: str, et_date: str, cache_dir: Path | None = None) -> bool:
    """True when the wrapper's last-run marker says `mode` completed on `et_date`."""
    try:
        marker = (Path(cache_dir or default_cache_dir()) / f"last-{mode}").read_text()
    except OSError:
        return False
    return marker.split()[:1] == [et_date]


class SessionLock:
    """`with SessionLock(name):` — raises SessionLockHeld when already taken."""

    def __init__(self, name: str, cache_dir: Path | None = None):
        self.name = name
        self.dir = lock_dir(cache_dir)
        self._line: str | None = None

    def acquire(self) -> None:
        self.dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.dir.mkdir()
        except FileExistsError:
            raise SessionLockHeld(
                f"session lock is held ({lock_owner(self.dir.parent)}): {self.dir}"
            ) from None
        try:
            boot_id = _BOOT_ID_PATH.read_text().strip()
        except OSError:
            boot_id = ""        # macOS: the wrapper leaves it empty too
        line = f"{self.name} {session_date_key()} {int(time.time())} {os.getpid()} {boot_id}\n"
        try:
            (self.dir / "owner").write_text(line)
        except BaseException:
            (self.dir / "owner").unlink(missing_ok=True)
            self.dir.rmdir()
            raise
        self._line = line

    def still_owned(self) -> bool:
        """False once the wrapper reclaimed the lock (its 1800s age rule)."""
        try:
            return self._line is not None and (self.dir / "owner").read_text() == self._line
        except OSError:
            return False

    def release(self) -> None:
        if self.still_owned():
            (self.dir / "owner").unlink(missing_ok=True)
            try:
                self.dir.rmdir()
            except OSError:
                pass
        self._line = None

    def __enter__(self) -> "SessionLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()
