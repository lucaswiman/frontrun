"""Auto-detection of I/O operations (sockets, files) for concurrency testing.

Patches ``socket.socket`` methods, ``builtins.open``, and ``io.open`` to report
resource accesses to the active scheduler through a task-aware / per-thread
callback.

Resource identity is derived from the socket's canonical peer address (matching
``crates/io/src/lib.rs``) or the file's resolved path.  Two threads accessing
the same endpoint or file are reported as conflicting; different endpoints are
independent.
"""

from __future__ import annotations

import builtins
import contextvars
import errno
import io
import ipaddress
import os
import socket
import sys
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

from frontrun import _real_threading as _rt
from frontrun._preload_io import set_preload_socket_suppress

# ---------------------------------------------------------------------------
# Per-thread IO reporter callback (set by scheduler)
# ---------------------------------------------------------------------------

_io_tls = threading.local()

# ---------------------------------------------------------------------------
# Task-aware DPOR context (contextvars) — takes precedence over _io_tls.
# ---------------------------------------------------------------------------

_UNSET: Any = object()

_io_reporter_var: contextvars.ContextVar[Any] = contextvars.ContextVar("_io_reporter_var", default=_UNSET)
_dpor_scheduler_var: contextvars.ContextVar[Any] = contextvars.ContextVar("_dpor_scheduler_var", default=_UNSET)
_dpor_thread_id_var: contextvars.ContextVar[Any] = contextvars.ContextVar("_dpor_thread_id_var", default=_UNSET)

# SQL and Redis interceptors replace coarse socket events with higher-level
# table/key accesses. This state is scoped to both originating thread identity
# AND asyncio Task identity so neither spawned free-threaded child threads nor
# child asyncio tasks created inside a suppression scope inherit suppression.
_endpoint_io_suppression_state: contextvars.ContextVar[tuple[int, int | None, int] | None] = contextvars.ContextVar(
    "_endpoint_io_suppression_state", default=None
)


def _current_suppression_owner() -> tuple[int, int | None]:
    thread_ident = threading.get_ident()
    task_id: int | None = None
    asyncio_mod = sys.modules.get("asyncio")
    if asyncio_mod is not None:
        try:
            task = asyncio_mod.current_task()
        except RuntimeError:
            task = None
        if task is not None:
            task_id = id(task)
    return thread_ident, task_id


class EndpointIOSuppression:
    """Shared nest-safe Python/native endpoint suppression state.

    Python socket monkey-patch suppression is task-local.  Native TID state is
    optional because an async scope may yield while unrelated tasks run on the
    same OS thread; only non-yielding sync driver calls may safely use it.
    """

    def __init__(self) -> None:
        self.tids: set[int] = set()
        self.lock = _rt.lock()
        self._tid_depths: dict[int, int] = {}

    @contextmanager
    def scope(self, *, suppress_native_tid: bool = True) -> Generator[None]:
        thread_ident, task_id = _current_suppression_owner()
        state = _endpoint_io_suppression_state.get()
        depth = state[2] if state is not None and state[0] == thread_ident and state[1] == task_id else 0
        token = _endpoint_io_suppression_state.set((thread_ident, task_id, depth + 1))
        tid_added = False
        preload_suppressed = False
        tid = 0
        try:
            if suppress_native_tid:
                tid = threading.get_native_id()
                with self.lock:
                    self._tid_depths[tid] = self._tid_depths.get(tid, 0) + 1
                    self.tids.add(tid)
                    tid_added = True
                set_preload_socket_suppress(1)
                preload_suppressed = True
            yield
        finally:
            if preload_suppressed:
                set_preload_socket_suppress(-1)
            if tid_added:
                with self.lock:
                    cur = self._tid_depths.get(tid, 0)
                    if cur <= 1:
                        self._tid_depths.pop(tid, None)
                        self.tids.discard(tid)
                    else:
                        self._tid_depths[tid] = cur - 1
            _endpoint_io_suppression_state.reset(token)

    def is_tid_suppressed(self, tid: int) -> bool:
        with self.lock:
            return tid in self.tids


def is_endpoint_io_suppressed() -> bool:
    """Return whether this thread or asyncio task is in a high-level I/O call."""
    state = _endpoint_io_suppression_state.get()
    if state is None or state[2] <= 0:
        return False
    thread_ident, task_id = _current_suppression_owner()
    return state[0] == thread_ident and state[1] == task_id


# Callback signature: (resource_id: str, kind: str) -> None
IOReporter = Callable[[str, str], None]

# Cross-process workers are one logical DPOR actor even when user code hands
# work to a joined child thread.
_process_dpor_context: tuple[Any, int, IOReporter] | None = None


def set_process_dpor_context(scheduler: Any, thread_id: int, reporter: IOReporter) -> None:
    """Install the xproc worker context inherited by otherwise-unset threads."""
    global _process_dpor_context
    _process_dpor_context = (scheduler, thread_id, reporter)


def get_io_reporter() -> IOReporter | None:
    """Return the task-aware or per-thread I/O reporter, or ``None``."""
    reporter = _io_reporter_var.get()
    if reporter is not _UNSET:
        return reporter
    reporter = getattr(_io_tls, "io_reporter", _UNSET)
    if reporter is not _UNSET:
        return reporter
    return _process_dpor_context[2] if _process_dpor_context is not None else None


def set_io_reporter(reporter: IOReporter | None) -> None:
    """Install a per-thread IO reporter (or clear with ``None``)."""
    _io_tls.io_reporter = reporter


def set_io_reporter_task(reporter: IOReporter | None) -> None:
    """Install a task-aware reporter that follows copied async contexts."""
    _io_reporter_var.set(reporter)


def clear_io_reporter_task() -> None:
    """Remove the task override so reporter lookup falls back to thread state."""
    _io_reporter_var.set(_UNSET)


def get_dpor_scheduler() -> Any:
    """Return the active DPOR scheduler reference, or ``None``."""
    scheduler = _dpor_scheduler_var.get()
    if scheduler is not _UNSET:
        return scheduler
    scheduler = getattr(_io_tls, "_dpor_scheduler", _UNSET)
    if scheduler is not _UNSET:
        return scheduler
    return _process_dpor_context[0] if _process_dpor_context is not None else None


def set_dpor_scheduler(scheduler: Any) -> None:
    """Install a per-thread DPOR scheduler reference (or clear with ``None``)."""
    _io_tls._dpor_scheduler = scheduler


def set_dpor_scheduler_task(scheduler: Any) -> None:
    """Install the DPOR scheduler in the task-aware contextvar (async DPOR)."""
    _dpor_scheduler_var.set(scheduler)


def clear_dpor_scheduler_task() -> None:
    """Remove the task-level DPOR scheduler override."""
    _dpor_scheduler_var.set(_UNSET)


def get_dpor_thread_id() -> int | None:
    """Return the active DPOR thread/task ID, or ``None``."""
    thread_id = _dpor_thread_id_var.get()
    if thread_id is not _UNSET:
        return thread_id
    thread_id = getattr(_io_tls, "_dpor_thread_id", _UNSET)
    if thread_id is not _UNSET:
        return thread_id
    return _process_dpor_context[1] if _process_dpor_context is not None else None


def set_dpor_thread_id(thread_id: int | None) -> None:
    """Install a per-thread DPOR thread ID (or clear with ``None``)."""
    _io_tls._dpor_thread_id = thread_id


def set_dpor_thread_id_task(thread_id: int | None) -> None:
    """Install the DPOR thread/task ID in the task-aware contextvar (async DPOR)."""
    _dpor_thread_id_var.set(thread_id)


def clear_dpor_thread_id_task() -> None:
    """Remove the task-level DPOR thread ID override."""
    _dpor_thread_id_var.set(_UNSET)


# ---------------------------------------------------------------------------
# Task-aware SQL transaction state
# ---------------------------------------------------------------------------


class _TxStore:
    """Per-task attribute bag for SQL transaction state (async DPOR)."""


_tx_store_var: contextvars.ContextVar[Any] = contextvars.ContextVar("_tx_store_var", default=_UNSET)


def tx_store() -> Any:
    """Return the active SQL transaction-state store."""
    store = _tx_store_var.get()
    if store is not _UNSET:
        return store
    return _io_tls


def set_tx_store_task() -> Any:
    """Install a fresh per-task transaction-state store and return it."""
    store = _TxStore()
    _tx_store_var.set(store)
    return store


def clear_tx_store_task() -> None:
    """Remove the task-level SQL transaction-state store override."""
    _tx_store_var.set(_UNSET)


def push_task_dpor_context(
    *,
    scheduler: Any = _UNSET,
    thread_id: Any = _UNSET,
    io_reporter: Any = _UNSET,
    tx_store: bool = False,
) -> tuple[list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]], Any]:
    """Install task-local DPOR contextvars and return ``(tokens, store)`` for exact restore."""
    tokens: list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]] = []
    if scheduler is not _UNSET:
        tokens.append((_dpor_scheduler_var, _dpor_scheduler_var.set(scheduler)))
    if thread_id is not _UNSET:
        tokens.append((_dpor_thread_id_var, _dpor_thread_id_var.set(thread_id)))
    if io_reporter is not _UNSET:
        tokens.append((_io_reporter_var, _io_reporter_var.set(io_reporter)))
    store: Any = None
    if tx_store:
        store = _TxStore()
        tokens.append((_tx_store_var, _tx_store_var.set(store)))
    return tokens, store


def pop_task_dpor_context(
    tokens: list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]] | None,
) -> None:
    """Restore task-local DPOR contextvars captured by ``push_task_dpor_context``."""
    if tokens is None:
        clear_dpor_scheduler_task()
        clear_dpor_thread_id_task()
        clear_io_reporter_task()
        clear_tx_store_task()
        return
    for var, token in reversed(tokens):
        try:
            var.reset(token)
        except ValueError:
            var.set(_UNSET)


def get_dpor_context() -> tuple[Any, int] | None:
    """Return ``(scheduler, thread_id)`` if DPOR is active, else ``None``."""
    scheduler = get_dpor_scheduler()
    if scheduler is None:
        return None
    thread_id = get_dpor_thread_id()
    if thread_id is None:
        return None
    return scheduler, thread_id


@contextmanager
def external_operation_scope() -> Generator[None, None, None]:
    """Hold an xproc worker's one-actor guard across one physical operation."""
    ctx = get_dpor_context()
    begin = getattr(ctx[0], "begin_external_operation", None) if ctx is not None else None
    end = getattr(ctx[0], "end_external_operation", None) if ctx is not None else None
    if not callable(begin) or not callable(end):
        yield
        return
    begin()
    try:
        yield
    finally:
        end()


# ---------------------------------------------------------------------------
# Resource identity helpers (canonical format shared with crates/io/src/lib.rs)
# ---------------------------------------------------------------------------


def _hex_escape_bytes(data: bytes) -> str:
    """Mirror ``crates/io/src/lib.rs::hex_escape_bytes``."""
    out: list[str] = []
    for b in data:
        if b == 0x5C:  # backslash
            out.append("\\\\")
        elif 0x20 <= b <= 0x7E:
            out.append(chr(b))
        else:
            out.append(f"\\x{b:02x}")
    return "".join(out)


def _format_ipv6_canonical(host: str) -> str | None:
    """Format an IPv6 address as eight zero-padded lowercase 16-bit hex groups.

    Uses ``IPv6Address.packed`` (not ``.exploded``) so IPv4-mapped IPv6
    addresses like ``::ffff:127.0.0.1`` render as
    ``[0000:0000:0000:0000:0000:ffff:7f00:0001]``, matching ``crates/io``.
    """
    try:
        packed = ipaddress.IPv6Address(host.split("%", 1)[0]).packed
    except ipaddress.AddressValueError:
        return None
    groups = [f"{packed[i]:02x}{packed[i + 1]:02x}" for i in range(0, 16, 2)]
    return f"[{':'.join(groups)}]"


def format_socket_peer_resource_id(peer: object) -> str | None:
    """Return the canonical ``socket:...`` resource ID matching ``crates/io``.

    Handles IPv4 tuples ``(host, port)``, IPv6 tuples ``(host, port, ...)``,
    Unix domain socket paths (``str``), and Linux abstract Unix socket names
    (``bytes`` starting with ``b"\\x00"``).
    """
    if peer is None:
        return None
    if isinstance(peer, bytes):
        if not peer:
            return None
        if peer[0] == 0:
            return f"socket:unix:abstract:{_hex_escape_bytes(peer[1:])}"
        nul = peer.find(0)
        path_bytes = peer if nul < 0 else peer[:nul]
        return f"socket:unix:{_hex_escape_bytes(path_bytes)}" if path_bytes else None
    if isinstance(peer, str):
        if not peer:
            return None
        return f"socket:unix:{_hex_escape_bytes(os.fsencode(peer))}"
    if isinstance(peer, tuple) and len(peer) >= 2:
        host, port = peer[0], peer[1]
        if not isinstance(host, str):
            return None
        if ":" in host:
            canonical = _format_ipv6_canonical(host)
            if canonical is None:
                return None
            return f"socket:{canonical}:{port}"
        return f"socket:{host}:{port}"
    return f"socket:{peer}"


def _socket_resource_id(sock: socket.socket) -> str | None:
    """Derive a canonical resource ID from a socket's peer address."""
    try:
        peer = sock.getpeername()
    except (OSError, AttributeError):
        return None
    return format_socket_peer_resource_id(peer)


def _address_resource_id(addr: Any) -> str | None:
    """Derive a canonical resource ID from an explicit peer address."""
    return format_socket_peer_resource_id(addr)


_IGNORED_DEVICE_PATHS = frozenset({"/dev/null", "/dev/zero", "/dev/urandom", "/dev/random"})


def _file_resource_id(path: str) -> str | None:
    """Derive a resource ID from a file path, ignoring stateless device files."""
    try:
        resolved = os.path.realpath(path)
    except (OSError, ValueError):
        resolved = path
    if resolved in _IGNORED_DEVICE_PATHS:
        return None
    return f"file:{resolved}"


# ---------------------------------------------------------------------------
# Layer 1: Socket monkey-patching
# ---------------------------------------------------------------------------

_real_socket_connect = socket.socket.connect
_real_socket_connect_ex = socket.socket.connect_ex
_real_socket_send = socket.socket.send
_real_socket_sendall = socket.socket.sendall
_real_socket_sendto = socket.socket.sendto
_real_socket_sendmsg = getattr(socket.socket, "sendmsg", None)
_real_socket_recv = socket.socket.recv
_real_socket_recv_into = socket.socket.recv_into
_real_socket_recvfrom = socket.socket.recvfrom
_real_socket_recvfrom_into = socket.socket.recvfrom_into
_real_socket_recvmsg = getattr(socket.socket, "recvmsg", None)
_real_socket_recvmsg_into = getattr(socket.socket, "recvmsg_into", None)


def _active_socket_reporter() -> IOReporter | None:
    """Return the active I/O reporter unless socket endpoint I/O is suppressed."""
    if is_endpoint_io_suppressed():
        return None
    return get_io_reporter()


def _emit_socket_io(resource_id: str | None, kind: str) -> None:  # pyright: ignore[reportUnusedFunction]  # imported by tests/test_endpoint_suppression.py
    """Report a resolved socket resource ID to the per-thread reporter."""
    if resource_id is None:
        return
    reporter = _active_socket_reporter()
    if reporter is not None:
        reporter(resource_id, kind)


def _report_socket_io(sock: socket.socket, kind: str) -> None:
    """Report a socket I/O event to the per-thread reporter, if installed."""
    reporter = _active_socket_reporter()
    if reporter is None:
        return
    resource_id = _socket_resource_id(sock)
    if resource_id is not None:
        reporter(resource_id, kind)


def _make_traced_socket_method(
    real_method: Callable[..., Any],
    kind: str,
    *,
    report_after: bool = False,
) -> Callable[..., Any]:
    """Create a traced wrapper for a ``socket.socket`` method."""

    def traced(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
        if not report_after:
            _report_socket_io(self, kind)
        result = real_method(self, *args, **kwargs)
        if report_after:
            _report_socket_io(self, kind)
        return result

    return traced


def _traced_connect(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
    """Traced ``socket.connect`` — also reports non-blocking ``EINPROGRESS`` connects."""
    try:
        result = _real_socket_connect(self, *args, **kwargs)
    except BlockingIOError:
        reporter = _active_socket_reporter()
        if reporter is not None:
            res_id = _socket_resource_id(self) or (format_socket_peer_resource_id(args[0]) if args else None)
            if res_id is not None:
                reporter(res_id, "write")
        raise
    reporter = _active_socket_reporter()
    if reporter is not None:
        res_id = _socket_resource_id(self) or (format_socket_peer_resource_id(args[0]) if args else None)
        if res_id is not None:
            reporter(res_id, "write")
    return result


def _traced_connect_ex(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
    """Traced ``socket.connect_ex`` — reports both immediate and ``EINPROGRESS`` connects."""
    result = _real_socket_connect_ex(self, *args, **kwargs)
    if result in (0, errno.EINPROGRESS, errno.EWOULDBLOCK):
        reporter = _active_socket_reporter()
        if reporter is not None:
            res_id = _socket_resource_id(self) or (format_socket_peer_resource_id(args[0]) if args else None)
            if res_id is not None:
                reporter(res_id, "write")
    return result


_traced_send = _make_traced_socket_method(_real_socket_send, "write")
_traced_sendall = _make_traced_socket_method(_real_socket_sendall, "write")
_traced_recv = _make_traced_socket_method(_real_socket_recv, "read")
_traced_recv_into = _make_traced_socket_method(_real_socket_recv_into, "read")


def _traced_sendmsg_impl(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
    """Traced ``socket.sendmsg`` — prefers explicit destination address when supplied."""
    assert _real_socket_sendmsg is not None
    reporter = _active_socket_reporter()
    if reporter is not None:
        explicit_addr = args[3] if len(args) >= 4 else kwargs.get("address")
        resource_id = _address_resource_id(explicit_addr) if explicit_addr is not None else None
        if resource_id is None:
            resource_id = _socket_resource_id(self)
        if resource_id is not None:
            reporter(resource_id, "write")
    return _real_socket_sendmsg(self, *args, **kwargs)


def _traced_recvmsg_impl(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
    """Traced ``socket.recvmsg`` — reports source peer on unconnected sockets."""
    assert _real_socket_recvmsg is not None
    reporter = _active_socket_reporter()
    if reporter is None:
        return _real_socket_recvmsg(self, *args, **kwargs)
    resource_id = _socket_resource_id(self)
    if resource_id is not None:
        reporter(resource_id, "read")
        return _real_socket_recvmsg(self, *args, **kwargs)
    result = _real_socket_recvmsg(self, *args, **kwargs)
    peer = result[3] if len(result) >= 4 else None
    peer_id = _address_resource_id(peer)
    if peer_id is not None:
        reporter(peer_id, "read")
    return result


def _traced_recvmsg_into_impl(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
    """Traced ``socket.recvmsg_into`` — reports source peer on unconnected sockets."""
    assert _real_socket_recvmsg_into is not None
    reporter = _active_socket_reporter()
    if reporter is None:
        return _real_socket_recvmsg_into(self, *args, **kwargs)
    resource_id = _socket_resource_id(self)
    if resource_id is not None:
        reporter(resource_id, "read")
        return _real_socket_recvmsg_into(self, *args, **kwargs)
    result = _real_socket_recvmsg_into(self, *args, **kwargs)
    peer = result[3] if len(result) >= 4 else None
    peer_id = _address_resource_id(peer)
    if peer_id is not None:
        reporter(peer_id, "read")
    return result


_traced_sendmsg = _traced_sendmsg_impl if _real_socket_sendmsg else None
_traced_recvmsg = _traced_recvmsg_impl if _real_socket_recvmsg else None
_traced_recvmsg_into = _traced_recvmsg_into_impl if _real_socket_recvmsg_into else None


def _traced_sendto(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
    """Traced ``socket.sendto`` — prefers explicit destination address even on connected UDP."""
    reporter = _active_socket_reporter()
    if reporter is not None:
        explicit_addr = args[-1] if len(args) >= 2 else kwargs.get("address")
        resource_id = _address_resource_id(explicit_addr) if explicit_addr is not None else None
        if resource_id is None:
            resource_id = _socket_resource_id(self)
        if resource_id is not None:
            reporter(resource_id, "write")
    return _real_socket_sendto(self, *args, **kwargs)


def _traced_recvfrom(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
    """Traced ``socket.recvfrom`` — handles unconnected UDP sockets."""
    reporter = _active_socket_reporter()
    if reporter is None:
        return _real_socket_recvfrom(self, *args, **kwargs)
    resource_id = _socket_resource_id(self)
    if resource_id is not None:
        reporter(resource_id, "read")
        return _real_socket_recvfrom(self, *args, **kwargs)
    result = _real_socket_recvfrom(self, *args, **kwargs)
    peer = result[1] if len(result) >= 2 else None
    peer_id = _address_resource_id(peer)
    if peer_id is not None:
        reporter(peer_id, "read")
    return result


def _traced_recvfrom_into(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
    """Traced ``socket.recvfrom_into`` — handles unconnected UDP sockets."""
    reporter = _active_socket_reporter()
    if reporter is None:
        return _real_socket_recvfrom_into(self, *args, **kwargs)
    resource_id = _socket_resource_id(self)
    if resource_id is not None:
        reporter(resource_id, "read")
        return _real_socket_recvfrom_into(self, *args, **kwargs)
    result = _real_socket_recvfrom_into(self, *args, **kwargs)
    peer = result[1] if len(result) >= 2 else None
    peer_id = _address_resource_id(peer)
    if peer_id is not None:
        reporter(peer_id, "read")
    return result


# ---------------------------------------------------------------------------
# Layer 1: File open monkey-patching (builtins.open and io.open)
# ---------------------------------------------------------------------------

_real_open = builtins.open
_real_io_open = io.open


def _make_traced_open(real_fn: Callable[..., Any]) -> Callable[..., Any]:
    def traced_open(*args: Any, **kwargs: Any) -> Any:
        reporter = get_io_reporter()
        if reporter is not None:
            file_arg = args[0] if args else kwargs.get("file")
            if file_arg is not None and isinstance(file_arg, (str, bytes, os.PathLike)):
                path = os.fsdecode(file_arg)
                resource_id = _file_resource_id(path)
                if resource_id is not None:
                    mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
                    if isinstance(mode, str) and any(c in mode for c in "wax+"):
                        reporter(resource_id, "write")
                    else:
                        reporter(resource_id, "read")
        return real_fn(*args, **kwargs)

    return traced_open


_traced_open = _make_traced_open(_real_open)
_traced_io_open = _make_traced_open(_real_io_open)


# ---------------------------------------------------------------------------
# Patching / unpatching API (reference-counted and thread-safe)
# ---------------------------------------------------------------------------

_io_patch_lock = _rt.lock()
_io_patch_count = 0


def _restore_io_patches() -> None:
    socket.socket.connect = _real_socket_connect  # type: ignore[assignment]
    socket.socket.connect_ex = _real_socket_connect_ex  # type: ignore[assignment]
    socket.socket.send = _real_socket_send  # type: ignore[assignment]
    socket.socket.sendall = _real_socket_sendall  # type: ignore[assignment]
    socket.socket.sendto = _real_socket_sendto  # type: ignore[assignment]
    socket.socket.recv = _real_socket_recv  # type: ignore[assignment]
    socket.socket.recv_into = _real_socket_recv_into  # type: ignore[assignment]
    socket.socket.recvfrom = _real_socket_recvfrom  # type: ignore[assignment]
    socket.socket.recvfrom_into = _real_socket_recvfrom_into  # type: ignore[assignment]
    if _real_socket_sendmsg is not None:
        socket.socket.sendmsg = _real_socket_sendmsg  # type: ignore[assignment]
    if _real_socket_recvmsg is not None:
        socket.socket.recvmsg = _real_socket_recvmsg  # type: ignore[assignment]
    if _real_socket_recvmsg_into is not None:
        socket.socket.recvmsg_into = _real_socket_recvmsg_into  # type: ignore[assignment]
    builtins.open = _real_open
    io.open = _real_io_open


def patch_io() -> None:
    """Replace socket and open with traced versions (reference-counted)."""
    global _io_patch_count  # noqa: PLW0603
    with _io_patch_lock:
        if _io_patch_count > 0:
            _io_patch_count += 1
            return
        try:
            socket.socket.connect = _traced_connect  # type: ignore[assignment]
            socket.socket.connect_ex = _traced_connect_ex  # type: ignore[assignment]
            socket.socket.send = _traced_send  # type: ignore[assignment]
            socket.socket.sendall = _traced_sendall  # type: ignore[assignment]
            socket.socket.sendto = _traced_sendto  # type: ignore[assignment]
            socket.socket.recv = _traced_recv  # type: ignore[assignment]
            socket.socket.recv_into = _traced_recv_into  # type: ignore[assignment]
            socket.socket.recvfrom = _traced_recvfrom  # type: ignore[assignment]
            socket.socket.recvfrom_into = _traced_recvfrom_into  # type: ignore[assignment]
            if _traced_sendmsg is not None:
                socket.socket.sendmsg = _traced_sendmsg  # type: ignore[assignment]
            if _traced_recvmsg is not None:
                socket.socket.recvmsg = _traced_recvmsg  # type: ignore[assignment]
            if _traced_recvmsg_into is not None:
                socket.socket.recvmsg_into = _traced_recvmsg_into  # type: ignore[assignment]
            builtins.open = _traced_open  # type: ignore[assignment]
            io.open = _traced_io_open  # type: ignore[assignment]
        except Exception:
            try:
                _restore_io_patches()
            except Exception:
                pass
            raise
        _io_patch_count = 1


def unpatch_io() -> None:
    """Restore original socket and open implementations when refcount reaches 0."""
    global _io_patch_count  # noqa: PLW0603
    with _io_patch_lock:
        if _io_patch_count <= 0:
            return
        _io_patch_count -= 1
        if _io_patch_count > 0:
            return
        _restore_io_patches()
