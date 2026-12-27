from __future__ import annotations

from typing import Any

__all__ = ["_PreloadBridge"]

from frontrun import _sql_parsing
from frontrun._dpor_core.utils import stable_str_key
from frontrun._real_threading import lock as real_lock
from frontrun._redis_client import is_redis_endpoint_suppressed, is_redis_tid_suppressed
from frontrun._sql_db_scope import _normalize_table_identity
from frontrun._sql_endpoint_suppression import (
    _clear_active_sql_io_context,
    _clear_all_active_sql_io_contexts,
    clear_suppressed_sql_writes_for_tid,
    consume_suppressed_sql_write,
    get_active_sql_io_context,
    is_sql_endpoint_suppressed,
    is_tid_suppressed,
)

_share_skip_locked = getattr(_sql_parsing.LockIntent, "SHARE_SKIP_LOCKED", None)
_ROW_LOCK_INTENTS: tuple[_sql_parsing.LockIntent, ...] = (
    (
        _sql_parsing.LockIntent.UPDATE,
        _sql_parsing.LockIntent.UPDATE_SKIP_LOCKED,
        _share_skip_locked,
    )
    if isinstance(_share_skip_locked, _sql_parsing.LockIntent)
    else (
        _sql_parsing.LockIntent.UPDATE,
        _sql_parsing.LockIntent.UPDATE_SKIP_LOCKED,
    )
)


def _sql_write_to_dpor_accesses(raw_sql: str, *, db_scope: str | None = None) -> list[tuple[str, str]]:
    """Map an unsuppressed raw PostgreSQL wire SQL statement to sound DPOR accesses.

    Hashing raw SQL text directly under-merges: two distinct queries touching the
    same table (e.g. ``UPDATE accounts SET balance = balance - 10`` vs ``- 20``)
    would get disjoint keys and DPOR would silently prune their race.

    Matches ``_sql_cursor.py`` resource identities: normalizes table names,
    attaches ``:db=<db_scope>`` when known, emits ``sql:__database__`` as a
    ``"read"`` intent lock for normal table statements, and emits
    ``sql:__database__`` as a conservative ``"write"`` whenever the statement is
    opaque or unparseable (even alongside parsed tables or compound TX control).
    """
    access = _sql_parsing.parse_sql_access(raw_sql)
    scope_suffix = f":db={db_scope}" if db_scope else ""
    db_resource = f"sql:__database__{scope_suffix}"

    write_sources = set(access.write_tables)
    # Row-locking SELECTs (FOR UPDATE / FOR NO KEY UPDATE / SHARE SKIP LOCKED,
    # including NOWAIT) contend on lock ownership like writes.
    if access.lock_intent in _ROW_LOCK_INTENTS:
        write_sources.update(access.read_tables)
    write_tables = sorted({_normalize_table_identity(t) for t in write_sources})
    write_set = set(write_tables)
    read_tables = sorted({_normalize_table_identity(t) for t in access.read_tables} - write_set)

    pairs: list[tuple[str, str]] = [(f"sql:{table}{scope_suffix}", "write") for table in write_tables]
    pairs.extend((f"sql:{table}{scope_suffix}", "read") for table in read_tables)

    if db_scope:
        # Cross-layer bridge: unscoped raw wire SQL (unknown database scope)
        # emits strong table/database accesses, while scoped accesses emit weak
        # unscoped mirrors. Two distinct scoped databases stay independent
        # (weak vs weak), while unscoped raw SQL conflicts with every scoped DB.
        pairs.extend((f"sql:{table}", "weak_write") for table in write_tables)
        pairs.extend((f"sql:{table}", "weak_read") for table in read_tables)

    if access.opaque:
        pairs.append((db_resource, "write"))
        if db_scope:
            pairs.append(("sql:__database__", "weak_write"))
        return pairs
    if pairs:
        pairs.append((db_resource, "read"))
        if db_scope:
            pairs.append(("sql:__database__", "weak_read"))
        return pairs
    # Pure transaction control statements (BEGIN/COMMIT/ROLLBACK) with opaque=False
    # have no table accesses of their own; everything else fails closed to a
    # database-wide write.
    if access.tx_op is not None:
        return []
    result = [(db_resource, "write")]
    if db_scope:
        result.append(("sql:__database__", "weak_write"))
    return result


class _PreloadBridge:
    """Routes I/O events from the LD_PRELOAD library to DPOR threads.

    The LD_PRELOAD library intercepts C-level ``send()``/``recv()`` calls
    (e.g. from psycopg2's libpq) and writes events to a pipe.  An
    :class:`~frontrun._preload_io.IOEventDispatcher` reads the pipe in a
    background thread and invokes :meth:`listener` for each event.

    This bridge maps OS thread IDs to DPOR logical thread IDs and buffers
    events in per-thread lists.  The DPOR scheduler drains these buffers
    at each scheduling point via :meth:`drain`.
    """

    def __init__(self, dispatcher: Any = None) -> None:
        self._lock = real_lock()
        self._tid_to_dpor: dict[int, int] = {}
        self._pending: dict[int, list[tuple[int, str, str, str | None, list[str] | None]]] = {}
        self._active = False
        self._dispatcher = dispatcher  # IOEventDispatcher (for poll())

    def register_thread(self, os_tid: int, dpor_id: int) -> None:
        """Map an OS thread ID to a DPOR logical thread ID."""
        with self._lock:
            self._tid_to_dpor[os_tid] = dpor_id
            self._pending.setdefault(dpor_id, [])
            self._active = True

    def unregister_thread(self, os_tid: int) -> None:
        """Remove an OS thread ID mapping."""
        with self._lock:
            self._tid_to_dpor.pop(os_tid, None)
            if not self._tid_to_dpor:
                self._active = False
        _clear_active_sql_io_context(os_tid)
        clear_suppressed_sql_writes_for_tid(os_tid)

    def clear(self) -> None:
        """Clear all mappings and pending events (between executions)."""
        with self._lock:
            self._tid_to_dpor.clear()
            self._pending.clear()
            self._active = False
        _clear_all_active_sql_io_contexts()

    def listener(self, event: Any) -> None:
        """IOEventDispatcher callback — buffer the event for the right thread."""
        if not self._active:
            return
        if event.kind == "close":
            return
        is_socket = event.resource_id.startswith("socket:")
        if is_socket and (
            is_sql_endpoint_suppressed(event.resource_id) or is_redis_endpoint_suppressed(event.resource_id)
        ):
            return
        if event.kind == "sql_write" and consume_suppressed_sql_write(event.resource_id, event.tid):
            return
        if is_socket and not getattr(event, "syscall_tid_checked", False):
            if is_tid_suppressed(event.tid):
                return
            if is_redis_tid_suppressed(event.tid):
                return

        if event.kind == "sql_write":
            mapped = _sql_write_to_dpor_accesses(event.resource_id)
            if not mapped:
                return
            detail, call_chain = get_active_sql_io_context(event.tid)
            if detail is None:
                compact = " ".join(event.resource_id.split())
                detail = f"SQL: {compact[:157]}..." if len(compact) > 160 else f"SQL: {compact}"
            with self._lock:
                dpor_id = self._tid_to_dpor.get(event.tid)
                if dpor_id is None:
                    return
                bucket = self._pending.setdefault(dpor_id, [])
                for res_id, kind in mapped:
                    obj_key = stable_str_key(res_id)
                    bucket.append((obj_key, kind, res_id, detail, call_chain))
            return

        with self._lock:
            dpor_id = self._tid_to_dpor.get(event.tid)
            if dpor_id is None:
                return
            kind = "write" if event.kind == "write" else "read"
            obj_key = stable_str_key(event.resource_id)
            # Only attach SQL trace context to socket I/O (not unrelated file I/O).
            detail, call_chain = get_active_sql_io_context(event.tid) if is_socket else (None, None)
            self._pending.setdefault(dpor_id, []).append((obj_key, kind, event.resource_id, detail, call_chain))

    def drain(self, dpor_id: int) -> list[tuple[int, str, str, str | None, list[str] | None]]:
        """Return and clear buffered events for a DPOR thread."""
        if self._dispatcher is not None:
            self._dispatcher.poll()
        with self._lock:
            events = self._pending.get(dpor_id)
            if events:
                self._pending[dpor_id] = []
                return events
            return []
