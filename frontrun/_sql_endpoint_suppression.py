"""LD_PRELOAD endpoint/thread suppression for SQL drivers.

The SQL interception layer reports DB I/O at table/row granularity. The
LD_PRELOAD bridge would otherwise also report the underlying socket
events for the same calls, which would be redundant and noisy. This
module owns the per-thread and per-endpoint suppression registries the
bridge listener consults.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import weakref
from collections.abc import Generator
from typing import Any

from frontrun._io_detection import EndpointIOSuppression, format_socket_peer_resource_id
from frontrun._sql_params import resolve_parameters
from frontrun._trace_format import build_call_chain
from frontrun._tracing import should_trace_file as _should_trace_file

__all__ = [
    "_clear_all_active_sql_io_contexts",
    "_clear_active_sql_io_context",
    "_set_active_sql_io_context",
    "_suppress_endpoint_io",
    "_suppress_lock",
    "_suppress_tids",
    "clear_permanent_suppressions",
    "get_active_sql_io_context",
    "is_sql_endpoint_suppressed",
    "is_sql_write_suppressed",
    "is_tid_suppressed",
    "suppress_sql_endpoint",
    "suppress_sql_write",
    "suppress_tid_permanently",
    "unsuppress_tid_permanently",
]


# ---------------------------------------------------------------------------
# Suppression infrastructure
# ---------------------------------------------------------------------------

_endpoint_io_suppression = EndpointIOSuppression()
_suppress_tids = _endpoint_io_suppression.tids
_suppress_lock = _endpoint_io_suppression.lock
_ACTIVE_SQL_IO_CONTEXTS: dict[int, tuple[str | None, list[str] | None]] = {}

_suppressed_sql_endpoints: set[str] = set()
_suppressed_sql_writes: set[str] = set()

# Reference-counted connect-time native-TID suppression (nesting-safe).
_permanently_suppressed_tid_depths: dict[int, int] = {}

# Cache `(conn -> (fd, resource_id))` for resolved socket endpoints only (never
# caches None so transient getpeername failures retry).
_conn_endpoint_cache: weakref.WeakKeyDictionary[Any, tuple[int, str]] = weakref.WeakKeyDictionary()
_MAX_SUPPRESSED_SQL_WRITES = 4096


def _summarize_sql_for_trace(operation: Any, parameters: Any, paramstyle: str) -> str | None:
    """Return a short SQL summary suitable for trace output."""
    if not isinstance(operation, str):
        return None
    sql = operation
    try:
        if parameters is not None:
            sql = resolve_parameters(operation, parameters, paramstyle)
    except Exception:
        sql = operation
    sql = " ".join(sql.split())
    if len(sql) > 160:
        sql = f"{sql[:157]}..."
    return f"SQL: {sql}"


def _current_user_call_chain() -> list[str] | None:
    """Return a best-effort call chain rooted at the first traced user frame."""
    frame = sys._getframe(1)
    while frame is not None and not _should_trace_file(frame.f_code.co_filename):
        frame = frame.f_back
    if frame is None:
        return None
    return build_call_chain(frame, filter_fn=_should_trace_file)


def _set_active_sql_io_context(operation: Any, parameters: Any, paramstyle: str) -> None:
    """Remember the current SQL statement for C-level socket I/O trace rendering."""
    tid = threading.get_native_id()
    summary = _summarize_sql_for_trace(operation, parameters, paramstyle)
    chain = _current_user_call_chain()
    with _suppress_lock:
        _ACTIVE_SQL_IO_CONTEXTS[tid] = (summary, chain)


def _clear_active_sql_io_context(tid: int | None = None) -> None:
    """Forget trace-only SQL context when an OS thread leaves the bridge."""
    if tid is None:
        tid = threading.get_native_id()
    with _suppress_lock:
        _ACTIVE_SQL_IO_CONTEXTS.pop(tid, None)


def _clear_all_active_sql_io_contexts() -> None:
    """Forget trace-only SQL context for every retired bridge thread."""
    with _suppress_lock:
        _ACTIVE_SQL_IO_CONTEXTS.clear()


def get_active_sql_io_context(tid: int) -> tuple[str | None, list[str] | None]:
    """Return the most recent SQL trace context for a native thread id."""
    with _suppress_lock:
        return _ACTIVE_SQL_IO_CONTEXTS.get(tid, (None, None))


@contextlib.contextmanager
def _suppress_endpoint_io(*, suppress_native_tid: bool = True) -> Generator[None, None, None]:
    """Suppress duplicate socket I/O in this call's thread/task context."""
    with _endpoint_io_suppression.scope(suppress_native_tid=suppress_native_tid):
        yield


def is_tid_suppressed(tid: int) -> bool:
    """Check if a thread ID is currently suppressed (for LD_PRELOAD bridge)."""
    with _suppress_lock:
        return tid in _suppress_tids or tid in _permanently_suppressed_tid_depths


def _socket_resource_id_from_peer(peer: object) -> str | None:
    """Return the resource identity emitted by the preload socket interceptor."""
    return format_socket_peer_resource_id(peer)


def _peer_from_fd(fd: int) -> object | None:
    """Return ``getpeername()`` for a duped socket fd, or ``None``."""
    import socket as _socket

    try:
        dup_fd = os.dup(fd)
    except OSError:
        return None
    try:
        try:
            sock = _socket.socket(fileno=dup_fd)
        except OSError:
            return None
        try:
            return sock.getpeername()
        except (OSError, ValueError):
            return None
        finally:
            sock.detach()
    finally:
        try:
            os.close(dup_fd)
        except OSError:
            pass


def _socket_resource_id_from_fd(fd: int) -> str | None:
    """Derive the LD_PRELOAD-style resource_id from a socket file descriptor.

    Returns ``None`` if the fd is not a connected socket or cannot be duped.
    """
    peer = _peer_from_fd(fd)
    return _socket_resource_id_from_peer(peer) if peer is not None else None


def _resolve_conn_endpoint(conn: Any) -> str | None:
    """Extract the LD_PRELOAD-compatible socket resource_id from a DB connection.

    Caches only successfully resolved ``(fd, resource_id)`` pairs so transient
    ``getpeername()`` failures are retried rather than permanently pinned.
    """
    fileno_fn = getattr(conn, "fileno", None)
    if fileno_fn is None:
        return None
    try:
        fd = fileno_fn()
    except Exception:
        return None
    if not isinstance(fd, int) or fd < 0:
        return None

    with _suppress_lock:
        try:
            cached = _conn_endpoint_cache.get(conn)
        except TypeError:
            cached = None
        if cached is not None and cached[0] == fd:
            return cached[1]

    resource_id = _socket_resource_id_from_fd(fd)
    if resource_id is not None:
        with _suppress_lock:
            try:
                _conn_endpoint_cache[conn] = (fd, resource_id)
            except TypeError:
                pass
    return resource_id


def _resource_id_from_connection(conn: Any) -> str | None:
    """Alias for :func:`_resolve_conn_endpoint`."""
    return _resolve_conn_endpoint(conn)


def suppress_sql_endpoint(conn: Any) -> None:
    """Register a SQL connection's socket endpoint for LD_PRELOAD suppression."""
    resource_id = _resource_id_from_connection(conn)
    if resource_id is not None:
        with _suppress_lock:
            _suppressed_sql_endpoints.add(resource_id)


def suppress_sql_write(operation: Any, parameters: Any = None, paramstyle: str = "format") -> None:
    """Register raw PostgreSQL wire SQL text that the SQL layer already models."""
    if not isinstance(operation, str):
        return
    candidates = {operation}
    try:
        candidates.add(resolve_parameters(operation, parameters, paramstyle))
    except Exception:
        pass
    with _suppress_lock:
        if len(_suppressed_sql_writes) >= _MAX_SUPPRESSED_SQL_WRITES:
            _suppressed_sql_writes.clear()
        _suppressed_sql_writes.update(candidates)


def suppress_tid_permanently(tid: int | None = None) -> None:
    """Increment connect-time native-thread suppression depth (nesting-safe)."""
    if tid is None:
        tid = threading.get_native_id()
    with _suppress_lock:
        _permanently_suppressed_tid_depths[tid] = _permanently_suppressed_tid_depths.get(tid, 0) + 1


def unsuppress_tid_permanently(tid: int | None = None) -> None:
    """Decrement connect-time native-thread suppression depth."""
    if tid is None:
        tid = threading.get_native_id()
    with _suppress_lock:
        depth = _permanently_suppressed_tid_depths.get(tid, 0)
        if depth <= 1:
            _permanently_suppressed_tid_depths.pop(tid, None)
        else:
            _permanently_suppressed_tid_depths[tid] = depth - 1


def is_sql_endpoint_suppressed(resource_id: str) -> bool:
    """Check if a resource_id matches a known SQL socket endpoint."""
    with _suppress_lock:
        return resource_id in _suppressed_sql_endpoints


def is_sql_write_suppressed(resource_id: str) -> bool:
    """Check if a raw ``sql_write`` resource has a SQL-level model."""
    with _suppress_lock:
        return resource_id in _suppressed_sql_writes


def clear_permanent_suppressions() -> None:
    """Clear all permanent SQL and Redis suppressions (between DPOR executions)."""
    with _suppress_lock:
        _permanently_suppressed_tid_depths.clear()
        _suppressed_sql_endpoints.clear()
        _suppressed_sql_writes.clear()
        _ACTIVE_SQL_IO_CONTEXTS.clear()
        _conn_endpoint_cache.clear()
    from frontrun._redis_client import clear_permanent_redis_suppressions

    clear_permanent_redis_suppressions()
