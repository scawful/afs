"""Filesystem watcher and lease/work-claim watchdog loops for ``afsd``.

``_WatchMixin`` is mixed into :class:`afs.daemon.server.Afsd`; it only relies on
attributes that ``Afsd.__init__`` sets, declared below for type checkers.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import logging
import os
import stat
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .protocol import (
    LOG_FILENAME,
    MAX_CHANGED_PATHS,
    MAX_WATCH_ENTRIES,
    _now_iso,
    _now_utc,
)

logger = logging.getLogger("afs.afsd")


def _has_watchfiles() -> bool:
    if "watchfiles" in sys.modules:
        return sys.modules["watchfiles"] is not None
    try:
        return importlib.util.find_spec("watchfiles") is not None
    except (ImportError, ValueError):
        return False


def _watchfiles_available() -> bool:
    # Honour ``monkeypatch.setattr(afs.afsd, "_has_watchfiles", ...)`` applied via
    # the legacy facade without importing it when nobody has loaded it.
    facade = sys.modules.get("afs.afsd")
    probe = getattr(facade, "_has_watchfiles", _has_watchfiles)
    return bool(probe())


def _snapshot_tree(
    roots: Sequence[Path],
    *,
    ignore_paths: frozenset[str],
    max_entries: int = MAX_WATCH_ENTRIES,
) -> dict[str, tuple[int, int]]:
    snapshot: dict[str, tuple[int, int]] = {}
    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames.sort()
            filenames.sort()
            for filename in filenames:
                full = os.path.join(dirpath, filename)
                if full in ignore_paths:
                    continue
                try:
                    st = os.lstat(full)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                snapshot[full] = (st.st_mtime_ns, st.st_size)
                if len(snapshot) >= max_entries:
                    return snapshot
    return snapshot


def _diff_snapshots(
    previous: dict[str, tuple[int, int]],
    current: dict[str, tuple[int, int]],
) -> list[str]:
    changed = [key for key in previous.keys() | current.keys() if previous.get(key) != current.get(key)]
    changed.sort()
    return changed


class _WatchMixin:
    """Watcher thread (``watchfiles`` or ``mtime_ns`` polling) plus reclaim watchdog."""

    context_path: Path
    socket_path: Path
    pid_file: Path
    watch_enabled: bool
    watch_interval_s: float
    watchdog_interval_s: float
    watch_paths: tuple[Path, ...]
    lease_dirs: tuple[Path, ...]
    lease_paths: tuple[Path, ...]
    watcher_backend: str
    stop_event: threading.Event
    _watcher_thread: threading.Thread | None
    _watchdog_lock: threading.Lock
    _stats_lock: threading.Lock
    _watchdog_runs: int
    _watchdog_last_run_at: str | None
    _watchdog_reclaimed_leases: int
    _watchdog_reclaimed_work_claims: int

    if TYPE_CHECKING:  # Provided by Afsd; declared for type checkers only.

        def publish_event(self, event: str, payload: dict[str, Any] | None = None) -> int: ...

    def _ignored_watch_paths(self) -> frozenset[str]:
        candidates = {
            os.fspath(self.socket_path),
            os.fspath(self.socket_path.resolve()),
            os.fspath(self.pid_file),
            os.fspath(self.pid_file.resolve()),
            os.fspath(self.pid_file.parent / LOG_FILENAME),
            os.fspath(self.socket_path.parent.resolve() / LOG_FILENAME),
        }
        return frozenset(candidates)

    def _start_watcher_unlocked(self) -> None:
        if not self.watch_enabled or self.watch_interval_s <= 0.0 or not self.watch_paths:
            self.watcher_backend = "disabled"
            return
        existing_roots = [path for path in self.watch_paths if path.exists()]
        use_watchfiles = bool(existing_roots) and _watchfiles_available()
        self.watcher_backend = "watchfiles" if use_watchfiles else "poll"
        watcher_thread = threading.Thread(
            target=self._watcher_loop,
            args=(self.watcher_backend,),
            name="afsd-watcher",
            daemon=True,
        )
        watcher_thread.start()
        self._watcher_thread = watcher_thread

    def _watchdog_loop(self) -> None:
        while not self.stop_event.wait(self.watchdog_interval_s):
            try:
                self.run_watchdog()
            except Exception:  # noqa: BLE001 - background watchdog must survive transient errors.
                logger.warning("afsd watchdog sweep failed", exc_info=True)

    def _watcher_loop(self, backend: str) -> None:
        if backend == "watchfiles":
            if self._run_watchfiles_loop():
                return
            if self.stop_event.is_set():
                return
            self.watcher_backend = "poll"
        self._run_poll_loop()

    def _publish_changed(self, changed: list[str], backend: str) -> None:
        self.publish_event(
            "fs.changed",
            {"paths": changed[:MAX_CHANGED_PATHS], "count": len(changed), "backend": backend},
        )

    def _run_watchfiles_loop(self) -> bool:
        try:
            watchfiles_mod = importlib.import_module("watchfiles")
            watch_fn = watchfiles_mod.watch
        except (ImportError, AttributeError):
            return False
        roots = [str(path) for path in self.watch_paths if path.exists()]
        if not roots:
            return False
        ignored = self._ignored_watch_paths()
        debounce_ms = max(50, int(self.watch_interval_s * 1000))
        try:
            for changes in watch_fn(
                *roots,
                debounce=debounce_ms,
                stop_event=self.stop_event,
                yield_on_timeout=False,
            ):
                if self.stop_event.is_set():
                    return True
                changed = sorted(
                    {
                        str(path)
                        for _change, path in changes
                        if str(path) not in ignored
                        and str(Path(path).resolve()) not in ignored
                    }
                )
                if changed:
                    self._publish_changed(changed, "watchfiles")
            return True
        except Exception:  # noqa: BLE001 - fall back to polling if optional watchfiles fails.
            logger.warning("afsd watchfiles backend failed; falling back to poll", exc_info=True)
            return False

    def _run_poll_loop(self) -> None:
        ignored = self._ignored_watch_paths()
        previous = _snapshot_tree(self.watch_paths, ignore_paths=ignored)
        while not self.stop_event.wait(self.watch_interval_s):
            try:
                current = _snapshot_tree(self.watch_paths, ignore_paths=ignored)
                changed = _diff_snapshots(previous, current)
                previous = current
                if changed:
                    self._publish_changed(changed, "poll")
            except Exception:  # noqa: BLE001 - background watcher must survive transient errors.
                logger.warning("afsd poll watcher iteration failed", exc_info=True)

    def _lease_candidates(self) -> list[Path]:
        candidates: list[Path] = []
        seen: set[Path] = set()
        for explicit in self.lease_paths:
            if explicit not in seen:
                seen.add(explicit)
                candidates.append(explicit)
        for directory in self.lease_dirs:
            if directory.is_symlink() or not directory.is_dir():
                continue
            try:
                entries = sorted(directory.iterdir(), key=lambda item: item.name)
            except OSError:
                continue
            for entry in entries:
                if entry.name.endswith(".lock") and entry not in seen:
                    seen.add(entry)
                    candidates.append(entry)
        return candidates

    def _reclaim_leases(self) -> int:
        candidates = self._lease_candidates()
        if not candidates:
            return 0
        from .. import leases

        reclaimed = 0
        for candidate in candidates:
            try:
                st = os.lstat(candidate)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                continue
            try:
                result = leases.reclaim(candidate, apply=True)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.debug("watchdog skipped lease %s: %s", candidate, exc)
                continue
            if result.get("reclaimed"):
                reclaimed += 1
        return reclaimed

    def _reclaim_work_claims(self) -> int:
        import sqlite3

        from ..work_claims import WorkClaimStore

        store = WorkClaimStore(self.context_path)
        now = _now_utc()
        now_iso = now.isoformat()
        try:
            readonly = store._connect_readonly()
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            logger.debug("watchdog skipped work_claims readonly check: %s", exc)
            return 0
        if readonly is None:
            return 0
        try:
            with contextlib.closing(readonly) as conn:
                row = conn.execute(
                    "SELECT COUNT(*) FROM work_claims "
                    "WHERE status='claimed' AND lease_until!='' AND lease_until<?",
                    (now_iso,),
                ).fetchone()
                expired_count = int(row[0]) if row is not None else 0
        except sqlite3.OperationalError:
            return 0
        except (sqlite3.Error, ValueError) as exc:
            logger.debug("watchdog work_claims scan error: %s", exc)
            return 0
        if expired_count <= 0:
            return 0
        with contextlib.closing(store._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                reclaimed = store._expire_unlocked(conn, now)
                conn.execute("COMMIT")
            finally:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
        return int(reclaimed)

    def run_watchdog(self) -> dict[str, int]:
        """Run one active reclaim sweep across stale leases and expired work claims."""
        with self._watchdog_lock:
            reclaimed_leases = self._reclaim_leases()
            reclaimed_work_claims = self._reclaim_work_claims()
            counts = {
                "leases": reclaimed_leases,
                "work_claims": reclaimed_work_claims,
            }
            stamp = _now_iso()
            with self._stats_lock:
                self._watchdog_runs += 1
                self._watchdog_last_run_at = stamp
                self._watchdog_reclaimed_leases += reclaimed_leases
                self._watchdog_reclaimed_work_claims += reclaimed_work_claims
        if reclaimed_leases > 0 or reclaimed_work_claims > 0:
            self.publish_event("watchdog.reclaimed", {"reclaimed": dict(counts)})
        return counts
