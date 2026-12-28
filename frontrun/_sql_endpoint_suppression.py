"""LD_PRELOAD endpoint/thread suppression for SQL drivers.

The SQL interception layer reports DB I/O at table/row granularity. The
LD_PRELOAD bridge would otherwise also report the underlying socket
events for the same calls, which would be redundant and noisy. This
module owns the per-thread and per-endpoint suppression registries the
bridge listener consults.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import socket as _socket
import struct
import sys
import threading
import weakref
from collections import deque
from collections.abc import Generator, Iterator
from typing import Any

from frontrun._io_detection import EndpointIOSuppression, format_socket_peer_resource_id
from frontrun._preload_io import set_preload_socket_suppress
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
    "clear_suppressed_sql_writes_for_tid",
    "consume_suppressed_sql_write",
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
_suppressed_sql_writes: dict[int, deque[frozenset[str]]] = {}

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
        if parameters is not None and not isinstance(parameters, Iterator):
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


_libc_getpeername: Any = None
_libc_getpeername_resolved = False


def _get_libc_getpeername() -> Any:
    global _libc_getpeername, _libc_getpeername_resolved
    if not _libc_getpeername_resolved:
        with _suppress_lock:
            if not _libc_getpeername_resolved:
                try:
                    libc = ctypes.CDLL(None)
                    fn = libc.getpeername
                    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
                    fn.restype = ctypes.c_int
                    _libc_getpeername = fn
                except (OSError, AttributeError):
                    _libc_getpeername = None
                _libc_getpeername_resolved = True
    return _libc_getpeername


def _peer_from_fd(fd: int) -> object | None:
    """Return ``getpeername()`` for socket *fd* without mutating its blocking mode.

    Uses ``libc.getpeername`` directly so ``socket.setdefaulttimeout()`` can
    never flip ``O_NONBLOCK`` on the shared open file description via
    ``socket.socket(fileno=dup_fd)``.
    """
    fn = _get_libc_getpeername()
    if fn is not None:
        buf = ctypes.create_string_buffer(128)
        addrlen = ctypes.c_uint32(len(buf))
        if fn(fd, buf, ctypes.byref(addrlen)) != 0:
            return None
        raw = buf.raw[: addrlen.value]
        if len(raw) < 2:
            return None
        if sys.platform == "darwin":
            family = raw[1]
        else:
            family = struct.unpack("=H", raw[:2])[0]
        if family == _socket.AF_INET and len(raw) >= 8:
            port = struct.unpack("!H", raw[2:4])[0]
            host = _socket.inet_ntop(_socket.AF_INET, raw[4:8])
            return (host, port)
        if family == _socket.AF_INET6 and len(raw) >= 24:
            port = struct.unpack("!H", raw[2:4])[0]
            host = _socket.inet_ntop(_socket.AF_INET6, raw[8:24])
            return (host, port, 0, 0)
        af_unix = getattr(_socket, "AF_UNIX", -1)
        if family == af_unix and len(raw) > 2:
            path_bytes = raw[2:]
            if path_bytes[0] == 0:
                return path_bytes
            nul = path_bytes.find(b"\x00")
            if nul >= 0:
                path_bytes = path_bytes[:nul]
            return os.fsdecode(path_bytes) if path_bytes else None
        return None

    try:
        dup_fd = os.dup(fd)
    except OSError:
        return None
    was_blocking: bool | None = None
    try:
        try:
            was_blocking = os.get_blocking(dup_fd)
        except OSError:
            was_blocking = None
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
        if was_blocking is not None:
            try:
                os.set_blocking(dup_fd, was_blocking)
            except OSError:
                pass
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


def suppress_sql_write(
    operation: Any,
    parameters: Any = None,
    paramstyle: str = "format",
    *,
    tid: int | None = None,
) -> None:
    """Register raw PostgreSQL wire SQL text that the SQL layer already models.

    Scoped to the originating native OS thread ID so a traced connection on one
    worker cannot hide raw SQL writes issued by another worker.
    """
    if not isinstance(operation, str):
        return
    if tid is None:
        tid = threading.get_native_id()
    candidates = {operation}
    if parameters is not None and not isinstance(parameters, Iterator):
        try:
            candidates.add(resolve_parameters(operation, parameters, paramstyle))
        except Exception:
            pass
    candidate_set = frozenset(candidates)
    with _suppress_lock:
        bucket = _suppressed_sql_writes.get(tid)
        if bucket is None:
            bucket = deque(maxlen=_MAX_SUPPRESSED_SQL_WRITES)
            _suppressed_sql_writes[tid] = bucket
        bucket.append(candidate_set)


def suppress_tid_permanently(tid: int | None = None) -> None:
    """Increment connect-time native-thread suppression depth (nesting-safe)."""
    current_tid = threading.get_native_id()
    if tid is None:
        tid = current_tid
    with _suppress_lock:
        _permanently_suppressed_tid_depths[tid] = _permanently_suppressed_tid_depths.get(tid, 0) + 1
    if tid == current_tid:
        set_preload_socket_suppress(1)


def unsuppress_tid_permanently(tid: int | None = None) -> None:
    """Decrement connect-time native-thread suppression depth."""
    current_tid = threading.get_native_id()
    if tid is None:
        tid = current_tid
    decremented = False
    with _suppress_lock:
        depth = _permanently_suppressed_tid_depths.get(tid, 0)
        if depth > 0:
            decremented = True
            if depth == 1:
                _permanently_suppressed_tid_depths.pop(tid, None)
            else:
                _permanently_suppressed_tid_depths[tid] = depth - 1
    if decremented and tid == current_tid:
        set_preload_socket_suppress(-1)


def is_sql_endpoint_suppressed(resource_id: str) -> bool:
    """Check if a resource_id matches a known SQL socket endpoint."""
    with _suppress_lock:
        return resource_id in _suppressed_sql_endpoints


def is_sql_write_suppressed(resource_id: str, tid: int | None = None) -> bool:
    """Check if a raw ``sql_write`` resource has a SQL-level model for *tid* (non-mutating)."""
    if tid is None:
        tid = threading.get_native_id()
    with _suppress_lock:
        bucket = _suppressed_sql_writes.get(tid)
        return bucket is not None and any(resource_id in candidates for candidates in bucket)


def consume_suppressed_sql_write(resource_id: str, tid: int | None = None) -> bool:
    """Consume and return True if *resource_id* matches a pending suppressed ``sql_write`` for *tid*."""
    if tid is None:
        tid = threading.get_native_id()
    with _suppress_lock:
        bucket = _suppressed_sql_writes.get(tid)
        if not bucket:
            return False
        for idx, candidates in enumerate(bucket):
            if resource_id in candidates:
                del bucket[idx]
                if not bucket:
                    _suppressed_sql_writes.pop(tid, None)
                return True
        return False


def clear_suppressed_sql_writes_for_tid(tid: int) -> None:
    """Clear any unconsumed suppressed ``sql_write`` entries for *tid*."""
    with _suppress_lock:
        _suppressed_sql_writes.pop(tid, None)


def clear_permanent_suppressions() -> None:
    """Clear all permanent SQL and Redis suppressions (between DPOR executions)."""
    current_tid = threading.get_native_id()
    with _suppress_lock:
        perm_depth = _permanently_suppressed_tid_depths.pop(current_tid, 0)
        _permanently_suppressed_tid_depths.clear()
        _suppressed_sql_endpoints.clear()
        _suppressed_sql_writes.clear()
        _ACTIVE_SQL_IO_CONTEXTS.clear()
        _conn_endpoint_cache.clear()
    if perm_depth > 0:
        set_preload_socket_suppress(-perm_depth)
    from frontrun._redis_client import clear_permanent_redis_suppressions

    clear_permanent_redis_suppressions()
