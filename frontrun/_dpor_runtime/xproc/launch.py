"""Real-subprocess launcher for cross-process exploration.

``SubprocessLauncher`` spawns one OS process per worker, each running
``python -m frontrun._dpor_runtime.xproc.worker_main`` with the coordinator
socket path, worker id, and ``module:callable`` target passed through the
environment. It implements the shared ``WorkerSet`` launch/join port, so the
coordinator's scheduling logic is identical across thread-backed functional
tests and real subprocess runs.
"""

from __future__ import annotations

import base64
import json
import marshal
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import ChainMap
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from types import CodeType
from typing import Any

from frontrun._dpor_core.worker import WorkerTarget

from . import protocol as proto

_WORKER_MODULE = "frontrun._dpor_runtime.xproc.worker_main"


class WorkerSerializationError(RuntimeError):
    """``(worker_fn, state)`` could not be serialised for a subprocess worker.

    Raised only by :func:`_dumps_worker` (dill missing, or a payload even dill
    cannot serialise), so coordinators can convert exactly this failure into a
    structured ``worker_error`` result without also swallowing unrelated
    ``TypeError`` / ``ImportError`` bugs from the launch machinery.
    """


class WorkerTerminationError(RuntimeError):
    """Poisoned worker processes survived forced termination."""


@dataclass(frozen=True)
class _ProcessOps:
    wait: Callable[[Any, float], None]
    alive: Callable[[Any], bool]
    exit_code: Callable[[Any], int | None]


def _popen_wait(proc: Any, timeout: float) -> None:
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass


_MP_OPS = _ProcessOps(
    wait=lambda proc, timeout: proc.join(timeout),
    alive=lambda proc: bool(proc.is_alive()),
    exit_code=lambda proc: proc.exitcode,
)
_POPEN_OPS = _ProcessOps(
    wait=_popen_wait,
    alive=lambda proc: proc.poll() is None,
    exit_code=lambda proc: proc.poll(),
)


def _wait_alive(procs: Sequence[Any], timeout: float, ops: _ProcessOps, *, best_effort: bool = False) -> list[Any]:
    """Wait against one shared deadline and return survivors at that deadline."""
    deadline = time.monotonic() + max(0.0, timeout)
    for proc in procs:
        try:
            ops.wait(proc, max(0.0, deadline - time.monotonic()))
        except Exception:
            if not best_effort:
                raise
    return [proc for proc in procs if ops.alive(proc)]


def _retire_procs(procs: Sequence[Any], timeout: float, ops: _ProcessOps, *, terminate_first: bool) -> None:
    """Signal, reap against shared deadlines, and reject surviving workers."""
    procs = list(procs)
    for proc in procs:
        try:
            (proc.terminate if terminate_first else proc.kill)()
        except Exception:
            pass
    survivors = _wait_alive(procs, timeout, ops, best_effort=True)
    if terminate_first and survivors:
        for proc in survivors:
            try:
                proc.kill()
            except Exception:
                pass
        survivors = _wait_alive(survivors, timeout, ops, best_effort=True)
    if survivors:
        action = "terminate/kill" if terminate_first else "kill"
        raise WorkerTerminationError(
            f"{len(survivors)} worker process(es) still alive after {action}; refusing to relaunch"
        )


def _terminate_procs(procs: Sequence[Any], timeout: float = 1.0) -> None:
    """Terminate/kill multiprocessing children and reject survivors."""
    _retire_procs(procs, timeout, _MP_OPS, terminate_first=True)


def _make_stderr_file(worker_id: int) -> str:
    """Create an empty temp file to capture one child's stderr; return its path.

    A file, not a pipe: nobody drains the capture while the child runs, so a
    PIPE would block a worker that writes more than the pipe buffer (~64 KiB on
    Linux) — it would never finish, and join() would kill it and misreport a
    hang. Files absorb unbounded stderr without back-pressure.
    """
    fd, path = tempfile.mkstemp(prefix="frontrun-xproc-stderr-", suffix=f".w{worker_id}")
    os.close(fd)  # children reopen by path (os.dup2) or inherit a fresh handle
    return path


# Serialises MpLauncher.launch's temporary os.environ scrub (see launch()).
_env_scrub_lock = threading.Lock()

# Matches a traceback's final "SomeError: message" line (possibly dotted, e.g.
# "pkg.mod.SomeError: ..."), so trailing post-crash output does not hide it.
_TRACEBACK_ERROR_RE = re.compile(r"^[\w.]*\w(Error|Exception)\b")


_STDERR_TAIL_BYTES = 65_536


def _stderr_last_line(path: str | None) -> str | None:
    """Return the most diagnostic captured stderr line, or ``None`` if unreadable/empty.

    Prefers the last line that looks like a traceback's error line — a crashing
    child can print more after its traceback (atexit handlers, multiprocessing
    teardown chatter) — falling back to the last non-blank line. Only the
    trailing 64 KiB are read so a noisy worker cannot exhaust parent memory.
    """
    if not path:
        return None
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            start = max(0, size - _STDERR_TAIL_BYTES)
            fh.seek(start, os.SEEK_SET)
            raw = fh.read()
    except OSError:
        return None
    text = raw.decode("utf-8", errors="replace").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    for line in reversed(lines):
        if _TRACEBACK_ERROR_RE.match(line):
            return line
    return lines[-1]


def _unlink_all(paths: Sequence[str]) -> None:
    """Best-effort removal of stderr capture files."""
    for path in paths:
        try:
            os.unlink(path)
        except OSError:
            pass


def _diagnose_processes(handles: Sequence[Any], stderr_files: Sequence[str], ops: _ProcessOps) -> str | None:
    """Describe nonzero worker exits, preferring captured traceback details."""
    parts: list[str] = []
    for i, proc in enumerate(handles):
        code = ops.exit_code(proc)
        if code in (None, 0):
            continue
        path = stderr_files[i] if i < len(stderr_files) else None
        detail = _stderr_last_line(path) or f"process exited with code {code}"
        parts.append(f"worker {i}: {detail}")
    return "; ".join(parts) or None


class _ProcessLifecycle:
    _ops: _ProcessOps
    _stderr_files: list[str]

    def any_exited(self, handles: Any) -> bool:
        """Whether any worker crashed; clean exits do not count."""
        return any(self._ops.exit_code(proc) not in (None, 0) for proc in handles)

    def all_exited(self, handles: Any) -> bool:
        """Whether every worker exited, including clean exits."""
        return all(self._ops.exit_code(proc) is not None for proc in handles)

    def diagnose(self, handles: Any) -> str | None:
        return _diagnose_processes(handles, self._stderr_files, self._ops)

    def _cleanup_stderr_files(self) -> None:
        _unlink_all(self._stderr_files)
        self._stderr_files = []

    def __del__(self) -> None:
        try:
            self._cleanup_stderr_files()
        except Exception:  # noqa: BLE001 - interpreter-shutdown best effort
            pass


def _save_worker_code(pickler: Any, code: CodeType) -> None:
    pickler.save_reduce(marshal.loads, (marshal.dumps(code),), obj=code)


def _dumps_worker(worker_fn: Callable[[Any], Any], state: Any) -> bytes:
    """Serialise ``(worker_fn, state)`` with dill, raising a clear error on failure.

    dill (unlike stdlib pickle, which ``multiprocessing`` uses) can serialise
    closures and lambdas, so ``execution="process"`` workers need not be
    module-level — matching what thread execution already accepts.
    """
    try:
        import dill
    except ImportError as exc:
        raise WorkerSerializationError(
            "explore(execution='process') needs the 'dill' package to serialise worker "
            "callables; install it with `pip install frontrun[process]`."
        ) from exc
    try:
        if sys.version_info >= (3, 15):
            # dill 0.4.1 reads co_lnotab, removed in Python 3.15. Remove this
            # reducer once the minimum dill version includes the upstream fix.
            # MpLauncher spawns with sys.executable, so marshal code always
            # round-trips in the same interpreter version, including line tables.
            with BytesIO() as buffer:
                pickler = dill.Pickler(buffer, protocol=dill.settings["protocol"])
                # A live overlay preserves reducers dill registers lazily, e.g. NumPy.
                pickler.dispatch = ChainMap({CodeType: _save_worker_code}, pickler.dispatch)
                pickler.dump((worker_fn, state))
                return buffer.getvalue()
        return dill.dumps((worker_fn, state))
    except Exception as exc:  # noqa: BLE001 - surface any serialisation failure clearly
        raise WorkerSerializationError(
            "explore(execution='process') could not serialise a worker or the setup() state "
            f"(even with dill): {exc}. Avoid capturing unpicklable objects such as open "
            "connections, sockets, or locks in the worker or the setup() return value."
        ) from exc


def _require_file_backed_main() -> None:
    """Fail clearly when multiprocessing spawn cannot re-import ``__main__``."""
    main = sys.modules.get("__main__")
    main_file = getattr(main, "__file__", None)
    if isinstance(main_file, str) and main_file and not main_file.startswith("<") and os.path.exists(main_file):
        return
    raise RuntimeError(
        "explore(execution='process') uses multiprocessing 'spawn', which requires the parent "
        "program to run from a file-backed Python module. It cannot be launched from stdin, "
        "`python -c`, or a REPL/notebook cell; put the test in a .py file or use "
        "frontrun.explore_processes() with importable module:callable targets."
    )


def _mp_worker_entry(
    socket_path: str,
    worker_id: int,
    payload: bytes,
    reuse: bool = False,
    stderr_path: str | None = None,
) -> None:
    """multiprocessing entry: connect, install interception, run ``worker_fn(state)``.

    Runs in the spawned child. ``payload`` is the dill-serialised ``(worker_fn,
    state)`` pair (dill, not stdlib pickle, so closures/lambdas survive). With
    ``reuse`` the child stays alive and re-runs the target per ITER_START.

    When ``stderr_path`` is given, fd 2 is redirected to that file *before* any
    work (including ``dill.loads``) so that a pre-HELLO crash — which
    multiprocessing children would otherwise print to the parent's inherited
    stderr — is captured where ``MpLauncher.diagnose`` can recover its real
    cause. The redirect is at the fd level (``os.dup2``) so the interpreter's
    own fatal-traceback writer is captured, not just Python-level ``sys.stderr``.
    """
    if stderr_path:
        fd = os.open(stderr_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.dup2(fd, 2)
        os.close(fd)

    import dill

    from .worker import _connect_and_serve, _serve_persistent
    from .worker_main import _install_interception, _reject_deferred_worker_result, _reset_iteration_state

    worker_fn: Callable[[Any], Any] | None = None
    state: Any = None

    def run_target(proxy: Any) -> None:
        if worker_fn is None:
            raise RuntimeError("worker payload was not loaded for this iteration")
        result = worker_fn(state)
        _reject_deferred_worker_result(result, repr(worker_fn))

    if reuse:

        def refresh_iteration(iter_msg: dict[str, Any]) -> None:
            nonlocal worker_fn, state
            _reset_iteration_state()
            encoded = iter_msg.get("payload")
            if isinstance(encoded, str):
                worker_fn, state = dill.loads(base64.b64decode(encoded.encode("ascii")))

        _serve_persistent(
            socket_path,
            worker_id,
            run_target,
            on_connect=lambda proxy: _install_interception(proxy, worker_id),
            before_iteration=refresh_iteration,
        )
    else:

        def body(proxy: Any) -> None:
            nonlocal worker_fn, state
            _install_interception(proxy, worker_id)
            # User reducers may import modules or touch external state. Load
            # only after the scheduler context and SQL/Redis patches exist.
            worker_fn, state = dill.loads(payload)
            run_target(proxy)

        _connect_and_serve(socket_path, worker_id, body)


class MpLauncher(_ProcessLifecycle):
    """Spawn Python worker callables via ``multiprocessing`` (the primary backend).

    ``worker_fns`` are callables serialised with dill, so closures and lambdas
    work as well as module-level functions (same as thread execution);
    ``state_fn`` yields the current state produced by ``setup()``, serialised to
    each worker. Uses the ``spawn`` start method and scrubs ``LD_PRELOAD`` /
    ``FRONTRUN_IO_FD`` so children do not inherit the C-level I/O preload (whose
    event pipe has no reader here).
    """

    _ops = _MP_OPS

    def __init__(
        self,
        worker_fns: Sequence[Callable[[Any], Any]],
        state_fn: Callable[[], Any],
        *,
        reuse: bool = False,
    ) -> None:
        self._worker_fns = list(worker_fns)
        self._state_fn = state_fn
        self._reuse = reuse
        self._ctx = multiprocessing.get_context("spawn")
        self._procs: list[Any] | None = None
        # Per-worker temp files capturing each child's stderr (parallel to the
        # launched procs), so diagnose() can surface a pre-HELLO crash the way
        # SubprocessLauncher does from its stderr pipe. multiprocessing children
        # otherwise inherit the parent's stderr, hiding the real cause.
        self._stderr_files: list[str] = []

    def launch(self, targets: Sequence[WorkerTarget]) -> list[Any]:
        _require_file_backed_main()
        # Reuse mode spawns each worker once; later iterations reconnect the same
        # long-lived processes via ITER_START rather than respawning.
        if self._reuse and self._procs is not None:
            return self._procs
        targets = list(targets)
        socket_path = str(targets[0].args[0]) if targets else ""
        state = None if self._reuse else self._state_fn()
        # Fresh per-worker stderr capture files for this launch (drop the
        # previous iteration's so they do not accumulate).
        self._cleanup_stderr_files()
        try:
            for target in targets:
                self._stderr_files.append(_make_stderr_file(target.worker_id))
            # Serialise with dill up front (raises a clear error for genuinely
            # unserialisable workers/state) so children receive plain bytes that
            # multiprocessing's own stdlib pickling handles trivially.
            procs = [
                self._ctx.Process(
                    target=_mp_worker_entry,
                    args=(
                        socket_path,
                        target.worker_id,
                        _dumps_worker(self._worker_fns[target.worker_id], state),
                        self._reuse,
                        self._stderr_files[idx],
                    ),
                    daemon=True,
                )
                for idx, target in enumerate(targets)
            ]
        except BaseException:
            self._cleanup_stderr_files()
            raise
        # Scrub the C-level preload from the children's environment. This must
        # happen parent-side: multiprocessing has no per-child env parameter,
        # and a child-side scrub would come too late — LD_PRELOAD is consumed
        # by the dynamic loader at exec, and the preload library reads
        # FRONTRUN_IO_FD lazily at the first intercepted call (crates/io
        # get_pipe_fd), which fires during the child interpreter's own startup
        # file reads, long before any Python-level code runs. The module lock
        # serialises concurrent launches so one launch's restore cannot clobber
        # another's scrub (os.environ is process-global).
        with _env_scrub_lock:
            scrubbed = {
                k: os.environ.pop(k)
                for k in ("LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "FRONTRUN_IO_FD", "FRONTRUN_IO_LOG")
                if k in os.environ
            }
            try:
                started: list[Any] = []
                try:
                    for p in procs:
                        p.start()
                        started.append(p)
                except BaseException:
                    # A spawn failed mid-loop (e.g. resource exhaustion): the
                    # already-started children would otherwise leak — their worker
                    # socket blocks forever awaiting a GRANT — because the exception
                    # escapes launch() before returning handles for the caller's
                    # try/finally to join. Reap them here before re-raising.
                    _terminate_procs(started)
                    raise
            finally:
                os.environ.update(scrubbed)
        if self._reuse:
            self._procs = procs
        return procs

    def iter_start_message(self, worker_id: int) -> dict[str, Any]:
        """Build the ITER_START frame for one reused multiprocessing worker."""
        state = self._state_fn()
        payload = _dumps_worker(self._worker_fns[worker_id], state)
        return {"t": proto.ITER_START, "payload": base64.b64encode(payload).decode("ascii")}

    def join(self, handles: Any, timeout: float) -> list[Any]:
        alive = _wait_alive(handles, timeout, _MP_OPS)
        if alive:
            # Terminate the whole set concurrently, then reap against one
            # shared deadline; cleanup must not scale as timeout * workers.
            _terminate_procs(alive, min(max(0.0, timeout), 1.0))
        return alive

    def terminate(self, handles: Any, timeout: float) -> None:
        """Forcibly retire poisoned persistent children so they can be replaced."""
        _terminate_procs(handles, timeout)
        if handles is self._procs:
            self._procs = None


@dataclass(frozen=True)
class Subprocess:
    """A worker to spawn: a ``"module:callable"`` target and its positional args.

    ``args`` are passed to the spawned process as JSON through the environment,
    so they must be JSON-serialisable **and survive a JSON round-trip**: a tuple
    arrives as a list and a dict with non-string keys comes back string-keyed.
    Pass plain scalars / lists / string-keyed dicts, or use
    ``frontrun.explore(execution="process")`` (which pickles) for richer args.
    The callable must be synchronous; async/awaitable targets are rejected.
    It runs in the child with frontrun's SQL interception routed to the
    coordinator.
    """

    target: str
    args: tuple[Any, ...] = field(default_factory=tuple)


class SubprocessLauncher(_ProcessLifecycle):
    _ops = _POPEN_OPS

    def __init__(self, specs: list[Subprocess], *, reuse: bool = False) -> None:
        self._specs = specs
        self._reuse = reuse
        # Per-worker temp files capturing each child's stderr (parallel to the
        # launched procs). Files, not PIPEs: an undrained PIPE blocks a child
        # that writes more than the pipe buffer, deadlocking the exploration.
        self._stderr_files: list[str] = []

    def launch(self, targets: Sequence[WorkerTarget]) -> list[subprocess.Popen[bytes]]:
        base_env = self._child_env_base()
        self._cleanup_stderr_files()
        procs: list[subprocess.Popen[bytes]] = []
        try:
            for target in targets:
                wid = target.worker_id
                socket_path = str(target.args[0])
                spec = self._specs[wid]
                env = dict(base_env)
                env["FRONTRUN_XPROC_SOCKET"] = socket_path
                env["FRONTRUN_XPROC_WORKER_ID"] = str(wid)
                env["FRONTRUN_XPROC_TARGET"] = spec.target
                env["FRONTRUN_XPROC_ARGS"] = json.dumps(list(spec.args))
                if self._reuse:
                    env["FRONTRUN_XPROC_REUSE"] = "1"
                self._stderr_files.append(_make_stderr_file(wid))
                with open(self._stderr_files[-1], "wb") as stderr_fh:
                    procs.append(subprocess.Popen([sys.executable, "-m", _WORKER_MODULE], env=env, stderr=stderr_fh))
        except BaseException:
            # A Popen failed mid-loop: kill and reap the children that did start
            # so they cannot leak and hang on a GRANT that never arrives (the
            # exception escapes launch() before the caller can join them).
            self._reap_partial(procs)
            raise
        return procs

    @staticmethod
    def _reap_partial(procs: Sequence[subprocess.Popen[bytes]]) -> None:
        _retire_procs(procs, 2.0, _POPEN_OPS, terminate_first=False)

    def join(self, handles: Any, timeout: float) -> list[subprocess.Popen[bytes]]:
        alive = _wait_alive(handles, timeout, _POPEN_OPS)
        if alive:
            _retire_procs(alive, min(max(0.0, timeout), 2.0), _POPEN_OPS, terminate_first=False)
        return alive

    def terminate(self, handles: Any, timeout: float) -> None:
        """Forcibly retire poisoned persistent children so they can be replaced."""
        _retire_procs(handles, timeout, _POPEN_OPS, terminate_first=False)

    @staticmethod
    def _child_env_base() -> dict[str, str]:
        env = dict(os.environ)
        # Let children import whatever the parent can (target modules on sys.path).
        parent_paths = os.pathsep.join(p for p in sys.path if p)
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(x for x in (parent_paths, existing) if x)
        # Phase 1 workers do their interception in Python and talk to the
        # coordinator over the socket; the LD_PRELOAD C-level interception is
        # neither needed nor wanted (its event pipe belongs to the parent CLI
        # wrapper). Scrub it so a worker spawned under `frontrun pytest` cannot
        # block writing preload events nobody is draining.
        env.pop("LD_PRELOAD", None)
        env.pop("DYLD_INSERT_LIBRARIES", None)
        env.pop("FRONTRUN_IO_FD", None)
        env.pop("FRONTRUN_IO_LOG", None)
        return env
