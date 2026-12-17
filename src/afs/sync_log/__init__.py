"""Sync-safe per-host ULID event log and idempotent SQLite projection.

Submodules, in dependency order:

- :mod:`.ulid`: canonical ULIDs and the monotonic generator.
- :mod:`.log`: the :class:`SyncEvent` envelope and per-host append-only writer.
- :mod:`.segments`: read-only segment discovery, parsing and diagnostics.
- :mod:`.reducer`: projection schema and commutative per-event merge rules.
- :mod:`.folder`: incremental, idempotent fold of segments into SQLite.

The stable public import path is :mod:`afs.sync_event_log`. This package
imports nothing eagerly so ``import afs.sync_log.ulid`` stays cheap.
"""
