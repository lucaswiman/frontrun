"""Bridge between the LD_PRELOAD I/O interception library and frontrun.

The preload library (``libfrontrun_io.so`` / ``libfrontrun_io.dylib``)
intercepts libc I/O functions and reports events back to Python.

Transport mechanism:

**Pipe transport:**  :class:`IOEventDispatcher` creates an
``os.pipe()``, passes the write-end fd to the preload library via
``frontrun_io_set_pipe_fd`` (and exports a PID-scoped ``FRONTRUN_IO_FD``
of the form ``<pid>:<fd>`` so child processes ignore inherited ``O_CLOEXEC``
descriptors), and reads events from the read end in a background thread.
Registered listener callbacks are invoked for each event as it arrives.
The pipe's FIFO ordering provides a natural total order without timestamps.

Event format (tab-separated)::

    <kind>\\t<resource_id>\\t<fd>\\t<pid>\\t<tid>

Where *kind* is one of: ``connect``, ``read``, ``write``, ``sql_write``, ``close``.
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import selectors
import threading
from collections.abc import Callable
from dataclasses import dataclass

from frontrun._real_threading import lock as real_lock


@dataclass
class PreloadIOEvent:
    """A single I/O event captured by the preload library."""

    kind: str  # "connect", "read", "write", "sql_write", "close"
    resource_id: str  # e.g. "socket:127.0.0.1:5432", "file:/tmp/data.db"
    fd: int
    pid: int
    tid: int


# Callback type for I/O event listeners.
# Signature: (event: PreloadIOEvent) -> None
IOEventListener = Callable[[PreloadIOEvent], None]


def _unescape_resource(resource: str) -> str:
    r"""Reverse the Rust side's resource escaping.

    The preload library escapes ``\``, ``\t``, and ``\n`` in the resource
    field (see ``crates/io/src/lib.rs::escape_resource``) so that raw SQL or
    odd file paths cannot corrupt the tab/newline TSV framing.  We unescape
    exactly once, left-to-right, so an escaped literal backslash (``\\``) is
    never re-interpreted as part of a following ``\t``/``\n`` sequence.
    """
    if "\\" not in resource:
        return resource
    out: list[str] = []
    i = 0
    n = len(resource)
    while i < n:
        ch = resource[i]
        if ch == "\\" and i + 1 < n:
            nxt = resource[i + 1]
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_event_line(line: str) -> PreloadIOEvent | None:
    """Parse a single tab-separated event line, or return None if malformed."""
    line = line.rstrip("\n")
    if not line:
        return None
    parts = line.split("\t")
    if len(parts) != 5:
        return None
    try:
        return PreloadIOEvent(
            kind=parts[0],
            resource_id=_unescape_resource(parts[1]),
            fd=int(parts[2]),
            pid=int(parts[3]),
            tid=int(parts[4]),
        )
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Direct pipe-fd setters via ctypes
# ---------------------------------------------------------------------------


def _call_preload_fd_setter(symbol_name: str, fd: int) -> bool:
    """Invoke a ``void (*)(int)`` setter exported by the preload library."""
    try:
        lib = ctypes.CDLL(None)
        func = getattr(lib, symbol_name)
        func.argtypes = [ctypes.c_int]
        func.restype = None
        func(fd)
        return True
    except (OSError, AttributeError):
        return False


def _set_preload_pipe_fd(fd: int) -> bool:
    """Directly set the pipe write fd in the LD_PRELOAD library."""
    return _call_preload_fd_setter("frontrun_io_set_pipe_fd", fd)


def _set_preload_pipe_read_fd(fd: int) -> bool:
    """Tell the LD_PRELOAD library which fd is the pipe read end."""
    return _call_preload_fd_setter("frontrun_io_set_pipe_read_fd", fd)


# ---------------------------------------------------------------------------
# Pipe-based transport with listener callbacks
# ---------------------------------------------------------------------------


class IOEventDispatcher:
    """Stream I/O events from the preload library via a pipe.

    Creates an ``os.pipe()`` and configures the Rust preload library to write
    events to the write end.  A daemon thread reads the pipe using
    :mod:`selectors` (avoiding ``select.select``'s 1024 fd limit) and
    dispatches events to registered listeners.

    Pass ``record_events=False`` when listeners consume events directly (such
    as DPOR exploration) so :attr:`events` does not accumulate every event for
    the lifetime of the run.
    """

    def __init__(self, *, record_events: bool = True) -> None:
        self._read_fd: int | None = None
        self._write_fd: int | None = None
        self._reader_thread: threading.Thread | None = None
        self._listeners: list[IOEventListener] = []
        # Use real (non-cooperative) locks so the background reader thread
        # is never affected by frontrun's cooperative lock patching.
        self._lock = real_lock()
        self._dispatch_lock = real_lock()  # establishes FIFO order + delivery barrier for poll()
        self._pipe_lock = real_lock()  # serialises pipe reads/close between reader thread and poll()
        self._buf = b""  # partial-line buffer, protected by _pipe_lock
        self._started = False
        self._stopped = False
        self._record_events = record_events
        self._events: list[PreloadIOEvent] = []
        self._errors: list[str] = []
        self._env_token: str | None = None

    def add_listener(self, listener: IOEventListener) -> None:
        """Register a callback invoked for each arriving I/O event."""
        with self._lock:
            self._listeners.append(listener)

    def remove_listener(self, listener: IOEventListener) -> None:
        """Unregister a previously registered listener."""
        with self._lock:
            self._listeners.remove(listener)

    @property
    def events(self) -> list[PreloadIOEvent]:
        """All events received so far (thread-safe snapshot)."""
        with self._lock:
            return list(self._events)

    @property
    def error_count(self) -> int:
        """Number of listener or transport errors encountered so far."""
        with self._lock:
            return len(self._errors)

    @property
    def errors(self) -> tuple[str, ...]:
        """Immutable snapshot of listener/transport error descriptions."""
        with self._lock:
            return tuple(self._errors)

    def _record_error(self, message: str) -> None:
        with self._lock:
            self._errors.append(message)

    def start(self) -> None:
        """Create the pipe, activate the preload transport, and start the reader thread."""
        if self._started:
            return
        r, w = os.pipe()
        # Make the read end non-blocking so poll() and the reader thread
        # can share it safely under _pipe_lock without blocking each other.
        flags = fcntl.fcntl(r, fcntl.F_GETFL)
        fcntl.fcntl(r, fcntl.F_SETFL, flags | os.O_NONBLOCK)

        self._read_fd = r
        self._write_fd = w
        # PID-scope the env var so any subprocess spawned while the dispatcher
        # is active ignores this O_CLOEXEC fd number in its own address space.
        self._env_token = f"{os.getpid()}:{w}"
        os.environ["FRONTRUN_IO_FD"] = self._env_token
        # Tell the LD_PRELOAD library which fd is the pipe read end BEFORE
        # enabling writes, so reads on `r` always bypass interception.
        _set_preload_pipe_read_fd(r)
        _set_preload_pipe_fd(w)

        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="frontrun-io-reader",
            daemon=True,
        )
        self._started = True
        self._reader_thread.start()

    def stop(self) -> None:
        """Close the write end and wait for the reader thread to drain."""
        if not self._started or self._stopped:
            return
        self._stopped = True

        # Disable writes and wait for in-flight Rust writers to finish BEFORE
        # closing self._write_fd (prevents TOCTOU write-into-reused-fd).
        _set_preload_pipe_fd(-1)

        # Close write end so the reader sees EOF.
        if self._write_fd is not None:
            try:
                os.close(self._write_fd)
            except OSError:
                pass
            self._write_fd = None

        if self._env_token is not None and os.environ.get("FRONTRUN_IO_FD") == self._env_token:
            os.environ.pop("FRONTRUN_IO_FD", None)
        self._env_token = None

        reader_exited = True
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=5.0)
            reader_exited = not self._reader_thread.is_alive()

        # Clear PIPE_READ_FD and close read_fd only AFTER the reader thread has
        # drained and exited, and guard _read_fd closure under _pipe_lock so a
        # concurrent poll() never reads a closed or reused fd.
        if reader_exited:
            _set_preload_pipe_read_fd(-1)
            with self._pipe_lock:
                if self._read_fd is not None:
                    try:
                        os.close(self._read_fd)
                    except OSError:
                        pass
                    self._read_fd = None

    def _read_parse_dispatch(self) -> tuple[list[PreloadIOEvent], bool, bool]:
        """Read pipe data, parse events, and dispatch to listeners in strict FIFO order.

        Holding ``_dispatch_lock`` across both reading and listener delivery
        guarantees that ``poll()`` acts as a true delivery barrier: when
        ``poll()`` returns, every event already in the pipe (including any
        batch being dispatched by the background reader) has been delivered to
        all registered listeners.

        Returns ``(events, got_data, eof)``.
        """
        with self._dispatch_lock:
            with self._pipe_lock:
                read_fd = self._read_fd
                if read_fd is None:
                    return [], False, True
                got_data = False
                eof = False
                chunks: list[bytes] = []
                while True:
                    try:
                        chunk = os.read(read_fd, 65536)
                    except BlockingIOError:
                        break
                    except OSError as exc:
                        if not self._stopped:
                            self._record_error(f"pipe read error: {type(exc).__name__}: {exc}")
                        eof = True
                        break
                    if not chunk:
                        eof = True
                        break
                    got_data = True
                    chunks.append(chunk)
                if not chunks:
                    return [], got_data, eof

                buf = self._buf + (chunks[0] if len(chunks) == 1 else b"".join(chunks))
                if b"\n" not in buf:
                    self._buf = buf
                    return [], got_data, eof

                lines = buf.split(b"\n")
                self._buf = lines.pop()
                events: list[PreloadIOEvent] = []
                for line_bytes in lines:
                    line = line_bytes.decode("utf-8", errors="replace")
                    event = _parse_event_line(line)
                    if event is not None:
                        events.append(event)

                if events:
                    with self._lock:
                        if self._record_events:
                            self._events.extend(events)
                        listeners = list(self._listeners)
                else:
                    listeners = []
            for event in events:
                for listener in listeners:
                    try:
                        listener(event)
                    except Exception as exc:
                        # Record the failure so exploration certification fails
                        # closed, without killing the daemon reader thread.
                        self._record_error(f"listener error: {type(exc).__name__}: {exc}")
            return events, got_data, eof

    def _reader_loop(self) -> None:
        """Background thread: wait for pipe data via selectors, then read and dispatch."""
        read_fd = self._read_fd
        if read_fd is None:
            return
        try:
            selector = selectors.DefaultSelector()
            selector.register(read_fd, selectors.EVENT_READ)
        except (OSError, ValueError) as exc:
            if not self._stopped:
                self._record_error(f"selector init error: {type(exc).__name__}: {exc}")
            return
        try:
            while True:
                try:
                    ready = selector.select(timeout=0.05)
                except (OSError, ValueError) as exc:
                    if not self._stopped:
                        self._record_error(f"selector poll error: {type(exc).__name__}: {exc}")
                    break
                if not ready:
                    if self._stopped and self._write_fd is None:
                        _events, _got_data, eof = self._read_parse_dispatch()
                        if eof:
                            break
                    continue
                _events, _got_data, eof = self._read_parse_dispatch()
                if eof:
                    break
        finally:
            try:
                selector.close()
            except Exception:
                pass

    def poll(self) -> None:
        """Synchronously flush pipe data and dispatch events."""
        if self._stopped or self._read_fd is None:
            return
        self._read_parse_dispatch()

    def __enter__(self) -> IOEventDispatcher:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
