from __future__ import annotations

from typing import Any

__all__ = ["_PreloadBridge"]

from frontrun._opcode_observer import _make_object_key
from frontrun._real_threading import lock as real_lock
from frontrun._redis_client import is_redis_endpoint_suppressed, is_redis_tid_suppressed
from frontrun._sql_endpoint_suppression import (
    _clear_active_sql_io_context,
    _clear_all_active_sql_io_contexts,
    get_active_sql_io_context,
    is_sql_endpoint_suppressed,
    is_sql_write_suppressed,
    is_tid_suppressed,
)


def _sql_write_to_dpor_accesses(raw_sql: str) -> list[tuple[str, str]]:
    """Map an unsuppressed raw PostgreSQL wire SQL statement to sound DPOR accesses.

    Hashing raw SQL text directly under-merges: two distinct queries touching the
    same table (e.g. ``UPDATE accounts SET balance = balance - 10`` vs ``- 20``)
    would get disjoint keys and DPOR would silently prune their race.

    Instead, parse the SQL into table-level read/write resources (``sql:<table>``).
    Unparseable or opaque statements fall back conservatively to a database-wide
    write (``sql:__database__``) per the over-merge soundness invariant.
    """
    from frontrun._sql_parsing import parse_sql_access

    access = parse_sql_access(raw_sql)
    pairs: list[tuple[str, str]] = [(f"sql:{table}", "write") for table in sorted(access.write_tables)]
    pairs.extend((f"sql:{table}", "read") for table in sorted(access.read_tables - access.write_tables))
    if pairs:
        return pairs
    # Transaction control statements (BEGIN/COMMIT/ROLLBACK) have no table
    # accesses of their own; everything else (e.g. CALL proc(), DDL, parse
    # failures) is conservatively treated as a database-wide write.
    if access.tx_op is not None:
        return []
    return [("sql:__database__", "write")]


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
        if is_sql_endpoint_suppressed(event.resource_id) or is_redis_endpoint_suppressed(event.resource_id):
            return
        if event.kind == "sql_write" and is_sql_write_suppressed(event.resource_id):
            return
        if is_socket and is_tid_suppressed(event.tid):
            return
        if is_socket and is_redis_tid_suppressed(event.tid):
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
                    obj_key = _make_object_key(hash(res_id), res_id)
                    bucket.append((obj_key, kind, res_id, detail, call_chain))
            return

        with self._lock:
            dpor_id = self._tid_to_dpor.get(event.tid)
            if dpor_id is None:
                return
            kind = "write" if event.kind == "write" else "read"
            obj_key = _make_object_key(hash(event.resource_id), event.resource_id)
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
