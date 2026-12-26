"""Second-pass regression tests (RED phase) for xproc, CLI, trace markers, report, and trace format."""

from __future__ import annotations

import json
import linecache
import os
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from frontrun import _report, _trace_format, cli
from frontrun._deadlock import get_wait_for_graph
from frontrun._dpor_core import IterationCustomizer, TerminableWorkerSet, WorkerSet, WorkerTarget
from frontrun._dpor_runtime.xproc import coordinator as coord_mod
from frontrun._dpor_runtime.xproc import dpor_coordinator as dpor_coord_mod
from frontrun._dpor_runtime.xproc import protocol as proto
from frontrun._dpor_runtime.xproc.launch import WorkerSerializationError
from frontrun._marker_coordination import MarkerRegistry, ThreadCoordinator
from frontrun._trace_marker_runtime import build_trace_function
from frontrun.common import Schedule, Step
from frontrun.trace_markers import TraceExecutor, explore_marker_interleavings

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_unix_listener(tmp_path: Path, name: str = "s") -> tuple[socket.socket, str]:
    path = str(tmp_path / name)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen(4)
    return listener, path


class _FakeEngine:
    def __init__(self) -> None:
        self.synced_io: list[tuple[int, int, str]] = []
        self.io: list[tuple[int, int, str]] = []
        self.groups: list[tuple[int, int]] = []

    def report_synced_io_access(self, execution: Any, wid: int, obj_key: int, kind: str) -> None:
        self.synced_io.append((wid, obj_key, kind))

    def report_io_access(self, execution: Any, wid: int, obj_key: int, kind: str) -> None:
        self.io.append((wid, obj_key, kind))

    def register_resource_group(self, obj_key: int, group_key: int) -> None:
        self.groups.append((obj_key, group_key))


class _RecordingScheduler:
    """Minimal mock scheduler recording the exact call sequence made by _relay_loop."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._engine_lock = threading.Lock()
        self._lock_depth_by_thread: dict[int, int] = {}
        self._pending_io_by_thread: dict[int, list[tuple[int, str, bool]]] = {}
        self.engine = _FakeEngine()
        self.execution = object()
        self._finished = False
        self._error: BaseException | None = None
        self._active_io_thread: int | None = None
        self.calls: list[tuple[Any, ...]] = []
        self.errors: list[BaseException] = []

    def before_sync_retry(self, wid: int) -> bool:
        self.calls.append(("before_sync_retry", wid))
        return True

    def after_sync_retry(self, wid: int) -> None:
        self.calls.append(("after_sync_retry", wid))

    def acquire_row_locks(self, wid: int, resources: list[Any]) -> None:
        self.calls.append(("acquire_row_locks", wid, list(resources)))

    def release_row_locks(self, wid: int, resources: Any) -> None:
        self.calls.append(("release_row_locks", wid, resources))

    def before_io(self, wid: int, rid: str) -> None:
        self.calls.append(("before_io", wid, rid))
        with self._condition:
            self._active_io_thread = wid

    def after_io(self, wid: int, rid: str) -> None:
        self.calls.append(("after_io", wid, rid))
        with self._condition:
            self._active_io_thread = None

    def report_error(self, err: BaseException) -> None:
        self.errors.append(err)
        with self._condition:
            if self._error is None:
                self._error = err

    def mark_done(self, wid: int) -> None:
        self.calls.append(("mark_done", wid))


def _run_relay_with_socks(
    scheduler: _RecordingScheduler,
    worker_id: int,
    server_sock: socket.socket,
) -> tuple[threading.Thread, dict[int, str], set[int]]:
    accesses: list[tuple[int, str, str]] = []
    accesses_lock = threading.Lock()
    worker_errors: dict[int, str] = {}
    unclean: set[int] = set()
    t = threading.Thread(
        target=dpor_coord_mod._relay_loop,
        args=(scheduler, worker_id, server_sock, accesses, accesses_lock, worker_errors, unclean),
        kwargs={"recv_timeout": 2.0},
        daemon=True,
    )
    t.start()
    return t, worker_errors, unclean


def _run_node(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. dpor_coordinator.py relay: held SQL sync turn vs ACQUIRE_LOCKS / RELEASE_LOCKS
# ---------------------------------------------------------------------------


def test_relay_acquire_locks_during_held_sync_turn_does_not_release_turn() -> None:
    sched = _RecordingScheduler()
    s_coord, s_worker = socket.socketpair()
    t, worker_errors, _unclean = _run_relay_with_socks(sched, 0, s_coord)
    try:
        proto.send_msg(s_worker, {"t": proto.REPORT_AND_WAIT})
        assert proto.recv_msg(s_worker) == {"t": proto.GRANT}

        proto.send_msg(s_worker, {"t": proto.ACQUIRE_LOCKS, "res": ["row:1"]})
        assert proto.recv_msg(s_worker) == {"t": proto.GRANT}

        proto.send_msg(s_worker, {"t": proto.AFTER_SYNC})
        proto.send_msg(s_worker, {"t": proto.DONE})
    finally:
        t.join(timeout=2.0)
        s_coord.close()
        s_worker.close()

    assert worker_errors == {}
    acq_idx = next(i for i, c in enumerate(sched.calls) if c[0] == "acquire_row_locks")
    after_indices = [i for i, c in enumerate(sched.calls) if c[0] == "after_sync_retry"]
    assert all(i > acq_idx for i in after_indices), (
        f"after_sync_retry was called prematurely before acquire_row_locks: {sched.calls}"
    )


def test_relay_release_locks_during_held_sync_turn_does_not_release_turn() -> None:
    sched = _RecordingScheduler()
    s_coord, s_worker = socket.socketpair()
    t, worker_errors, _unclean = _run_relay_with_socks(sched, 0, s_coord)
    try:
        proto.send_msg(s_worker, {"t": proto.REPORT_AND_WAIT})
        assert proto.recv_msg(s_worker) == {"t": proto.GRANT}

        proto.send_msg(s_worker, {"t": proto.RELEASE_LOCKS, "res": ["row:1"]})
        proto.send_msg(s_worker, {"t": proto.RELEASE_LOCKS, "res": ["row:2"]})
        proto.send_msg(s_worker, {"t": proto.AFTER_SYNC})
        proto.send_msg(s_worker, {"t": proto.DONE})
    finally:
        t.join(timeout=2.0)
        s_coord.close()
        s_worker.close()

    assert worker_errors == {}
    rel_indices = [i for i, c in enumerate(sched.calls) if c[0] == "release_row_locks"]
    assert len(rel_indices) == 2
    after_indices = [i for i, c in enumerate(sched.calls) if c[0] == "after_sync_retry"]
    assert after_indices, f"expected after_sync_retry on AFTER_SYNC: {sched.calls}"
    assert all(i > rel_indices[-1] for i in after_indices), (
        f"after_sync_retry was called prematurely before all RELEASE_LOCKS completed: {sched.calls}"
    )


# ---------------------------------------------------------------------------
# 2. DporCrossProcessCoordinator finally cleanup & no double-terminate
# ---------------------------------------------------------------------------


def test_dpor_coordinator_finally_no_double_terminate_and_cleans_up() -> None:
    class _FailingTerminateWorkerSet(TerminableWorkerSet):
        def __init__(self) -> None:
            self.terminate_calls = 0

        def launch(self, targets: list[WorkerTarget]) -> list[threading.Thread]:
            threads: list[threading.Thread] = []
            for tgt in targets:
                sock_path = tgt.args[0]

                def _worker(sp: str = sock_path, wid: int = tgt.worker_id) -> None:
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    sock.connect(sp)
                    proto.send_msg(sock, {"t": proto.HELLO, "w": wid})
                    _ = proto.recv_msg(sock)  # ITER_START
                    # Disconnect uncleanly without DONE/ERROR so coordinator terminates set.
                    sock.close()

                th = threading.Thread(target=_worker, daemon=True)
                th.start()
                threads.append(th)
            return threads

        def join(self, handles: Any, timeout: float) -> None:
            for th in handles:
                th.join(timeout=timeout)

        def terminate(self, handles: Any, timeout: float) -> None:
            self.terminate_calls += 1
            for th in handles:
                th.join(timeout=min(timeout, 0.5))
            raise RuntimeError("terminate boom")

    ws = _FailingTerminateWorkerSet()
    coord = dpor_coord_mod.DporCrossProcessCoordinator(
        num_workers=1,
        deadlock_timeout=1.0,
        max_executions=1,
        stop_on_first=False,
        reuse_workers=True,
    )
    own_dir = coord._own_dir
    assert own_dir is not None

    with pytest.raises(RuntimeError, match="terminate boom"):
        coord.explore(worker_set=ws, setup=lambda: None, invariant=lambda: True)

    graph_leaked = get_wait_for_graph() is not None
    dir_leaked = os.path.exists(own_dir)
    # Clean up leaked state after capturing assertions so later tests stay isolated.
    if graph_leaked:
        from frontrun._deadlock import uninstall_wait_for_graph

        uninstall_wait_for_graph()
    if dir_leaked:
        coord._cleanup_socket()

    assert ws.terminate_calls == 1, f"expected single terminate call, got {ws.terminate_calls}"
    assert not graph_leaked, "global wait-for graph was leaked after terminate() raised"
    assert not dir_leaked, f"socket temp directory {own_dir!r} was leaked after terminate() raised"


def test_dpor_coordinator_finally_cleans_up_when_join_raises() -> None:
    class _FailingJoinWorkerSet(WorkerSet):
        def launch(self, targets: list[WorkerTarget]) -> list[threading.Thread]:
            threads: list[threading.Thread] = []
            for tgt in targets:
                sock_path = tgt.args[0]

                def _worker(sp: str = sock_path, wid: int = tgt.worker_id) -> None:
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    sock.connect(sp)
                    proto.send_msg(sock, {"t": proto.HELLO, "w": wid})
                    _ = proto.recv_msg(sock)  # ITER_START
                    proto.send_msg(sock, {"t": proto.DONE})
                    _ = proto.recv_msg(sock)  # SHUTDOWN
                    sock.close()

                th = threading.Thread(target=_worker, daemon=True)
                th.start()
                threads.append(th)
            return threads

        def join(self, handles: Any, timeout: float) -> None:
            for th in handles:
                th.join(timeout=timeout)
            raise RuntimeError("join boom")

    ws = _FailingJoinWorkerSet()
    coord = dpor_coord_mod.DporCrossProcessCoordinator(
        num_workers=1,
        deadlock_timeout=1.0,
        max_executions=1,
        reuse_workers=True,
    )
    own_dir = coord._own_dir
    assert own_dir is not None

    with pytest.raises(RuntimeError, match="join boom"):
        coord.explore(worker_set=ws, setup=lambda: None, invariant=lambda: True)

    graph_leaked = get_wait_for_graph() is not None
    dir_leaked = os.path.exists(own_dir)
    if graph_leaked:
        from frontrun._deadlock import uninstall_wait_for_graph

        uninstall_wait_for_graph()
    if dir_leaked:
        coord._cleanup_socket()

    assert not graph_leaked, "global wait-for graph was leaked after join() raised"
    assert not dir_leaked, f"socket temp directory {own_dir!r} was leaked after join() raised"


# ---------------------------------------------------------------------------
# 3. accept_hello_live fails promptly on protocol OSError
# ---------------------------------------------------------------------------


def test_accept_hello_live_fails_promptly_on_non_hello_frame(tmp_path: Path) -> None:
    listener, path = _make_unix_listener(tmp_path, "non_hello.sock")
    try:

        def _bad_client() -> None:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(path)
                proto.send_msg(s, {"t": "not_hello"})
                time.sleep(0.05)
            finally:
                s.close()

        client = threading.Thread(target=_bad_client, daemon=True)
        client.start()

        start = time.monotonic()
        with pytest.raises(OSError, match="expected HELLO"):
            coord_mod.accept_hello_live(listener, object(), None, connect_budget=2.0)
        elapsed = time.monotonic() - start
        client.join(timeout=1.0)
        assert elapsed < 1.0, f"accept_hello_live spun for {elapsed:.2f}s instead of failing promptly"
    finally:
        listener.close()


def test_accept_hello_live_fails_promptly_on_oversized_frame(tmp_path: Path) -> None:
    listener, path = _make_unix_listener(tmp_path, "oversized.sock")
    try:

        def _bad_client() -> None:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(path)
                s.sendall(struct.pack(">I", proto.MAX_FRAME_BYTES + 1))
                time.sleep(0.05)
            finally:
                s.close()

        client = threading.Thread(target=_bad_client, daemon=True)
        client.start()

        start = time.monotonic()
        with pytest.raises(OSError, match="exceeds"):
            coord_mod.accept_hello_live(listener, object(), None, connect_budget=2.0)
        elapsed = time.monotonic() - start
        client.join(timeout=1.0)
        assert elapsed < 1.0, f"accept_hello_live spun for {elapsed:.2f}s instead of failing promptly"
    finally:
        listener.close()


# ---------------------------------------------------------------------------
# 4. Frame schema validation in dpor_coordinator.py and coordinator.py
# ---------------------------------------------------------------------------


def test_dpor_relay_rejects_string_res_in_acquire_locks() -> None:
    sched = _RecordingScheduler()
    s_coord, s_worker = socket.socketpair()
    t, worker_errors, _unclean = _run_relay_with_socks(sched, 0, s_coord)
    try:
        proto.send_msg(s_worker, {"t": proto.ACQUIRE_LOCKS, "res": "abc"})
        reply = proto.recv_msg(s_worker)
        assert reply is None or reply.get("t") != proto.GRANT, f"malformed ACQUIRE_LOCKS must not be granted: {reply}"
    finally:
        t.join(timeout=2.0)
        s_coord.close()
        s_worker.close()

    assert worker_errors, "expected protocol validation error in worker_errors"
    assert not any(c[0] == "acquire_row_locks" for c in sched.calls), (
        f"acquire_row_locks must not be called with string res: {sched.calls}"
    )


def test_dpor_relay_rejects_string_res_in_release_locks() -> None:
    sched = _RecordingScheduler()
    s_coord, s_worker = socket.socketpair()
    t, worker_errors, _unclean = _run_relay_with_socks(sched, 0, s_coord)
    try:
        proto.send_msg(s_worker, {"t": proto.RELEASE_LOCKS, "res": "abc"})
        s_worker.shutdown(socket.SHUT_WR)
    finally:
        t.join(timeout=2.0)
        s_coord.close()
        s_worker.close()

    assert worker_errors, "expected protocol validation error in worker_errors"
    assert not any(c[0] == "release_row_locks" for c in sched.calls), (
        f"release_row_locks must not iterate string res: {sched.calls}"
    )


@pytest.mark.parametrize(
    "frame",
    [
        {"t": proto.ACCESS, "kind": "write"},  # missing rid
        {"t": proto.ACCESS, "rid": 123, "kind": "write"},  # non-str rid
        {"t": proto.ACCESS, "rid": "sql:t"},  # missing kind
        {"t": proto.ACCESS, "rid": "sql:t", "kind": 42},  # non-str kind
    ],
)
def test_dpor_relay_rejects_invalid_access_schema(frame: dict[str, Any]) -> None:
    sched = _RecordingScheduler()
    s_coord, s_worker = socket.socketpair()
    t, worker_errors, _unclean = _run_relay_with_socks(sched, 0, s_coord)
    try:
        proto.send_msg(s_worker, frame)
        s_worker.shutdown(socket.SHUT_WR)
    finally:
        t.join(timeout=2.0)
        s_coord.close()
        s_worker.close()

    assert 0 in worker_errors, f"expected malformed frame error for {frame!r}"
    assert "malformed" in worker_errors[0].lower() or "invalid" in worker_errors[0].lower(), (
        f"expected descriptive protocol validation error, got {worker_errors[0]!r}"
    )


def test_exhaustive_coordinator_rejects_string_res_in_release_locks() -> None:
    from frontrun._dpor_core import RowLockRegistry

    coord = coord_mod.CrossProcessCoordinator(num_workers=1)
    s_coord, s_worker = socket.socketpair()
    s_coord.settimeout(1.0)
    conn = coord_mod._Conn(0, s_coord)
    registry = RowLockRegistry()
    try:
        proto.send_msg(s_worker, {"t": proto.RELEASE_LOCKS, "res": "abc"})
        s_worker.shutdown(socket.SHUT_WR)
        coord._advance(conn, [], registry)
    finally:
        s_coord.close()
        s_worker.close()

    assert conn.error is not None and "malformed" in conn.error.lower(), (
        f"expected malformed frame error for string res in RELEASE_LOCKS, got {conn.error!r}"
    )


# ---------------------------------------------------------------------------
# 5. coordinator.py accept_hello rejects bool and float worker ids
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_w", [True, False, 1.9])
def test_accept_hello_rejects_bool_and_float_worker_id(tmp_path: Path, bad_w: Any) -> None:
    listener, path = _make_unix_listener(tmp_path, f"hello_{type(bad_w).__name__}_{bad_w}.sock")
    try:

        def _client() -> None:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(path)
                proto.send_msg(s, {"t": proto.HELLO, "w": bad_w})
                time.sleep(0.05)
            finally:
                s.close()

        th = threading.Thread(target=_client, daemon=True)
        th.start()
        accepted_sock: socket.socket | None = None
        try:
            with pytest.raises(OSError, match="non-integer|invalid"):
                accepted_sock, _wid = coord_mod.accept_hello(listener, timeout=2.0)
        finally:
            if accepted_sock is not None:
                accepted_sock.close()
            th.join(timeout=1.0)
    finally:
        listener.close()


# ---------------------------------------------------------------------------
# 6. _run_reused builds all iter_start_message payloads before sending any
# ---------------------------------------------------------------------------


def test_run_reused_builds_all_iter_start_messages_before_sending() -> None:
    class _PartialFailCustomizer(WorkerSet, IterationCustomizer):
        def launch(self, targets: list[WorkerTarget]) -> Any:
            return []

        def join(self, handles: Any, timeout: float) -> None:
            return None

        def iter_start_message(self, worker_id: int) -> dict[str, Any]:
            if worker_id == 1:
                raise WorkerSerializationError("cannot serialize worker 1")
            return {"t": proto.ITER_START, "payload": "ok"}

    c0, w0 = socket.socketpair()
    c1, w1 = socket.socketpair()
    try:
        coord = dpor_coord_mod.DporCrossProcessCoordinator(num_workers=2, reuse_workers=True)
        sched = _RecordingScheduler()
        with pytest.raises(WorkerSerializationError, match="worker 1"):
            coord._run_reused(
                {0: c0, 1: c1},
                _PartialFailCustomizer(),
                sched,  # type: ignore[arg-type]
                [],
                {},
                set(),
            )
        readable, _, _ = select.select([w0], [], [], 0.05)
        assert not readable, "worker 0 must NOT receive ITER_START when worker 1 serialization fails"
    finally:
        for s in (c0, w0, c1, w1):
            s.close()


# ---------------------------------------------------------------------------
# 7. _run_spawned closes accepted sockets before join/terminate on total timeout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("terminable", [False, True])
def test_run_spawned_total_timeout_closes_accepted_sockets_before_reap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminable: bool,
) -> None:
    listener, _path = _make_unix_listener(tmp_path, f"spawn_{terminable}.sock")
    s0_coord, s0_worker = socket.socketpair()
    socket_closed_before_reap: list[bool] = []

    class _BaseSpy(WorkerSet):
        def launch(self, targets: list[WorkerTarget]) -> list[int]:
            return [0, 1]

        def join(self, handles: Any, timeout: float) -> None:
            socket_closed_before_reap.append(s0_coord.fileno() == -1)

    class _TermSpy(_BaseSpy, TerminableWorkerSet):
        def terminate(self, handles: Any, timeout: float) -> None:
            socket_closed_before_reap.append(s0_coord.fileno() == -1)

    ws: WorkerSet = _TermSpy() if terminable else _BaseSpy()
    calls = 0

    def _fake_accept(
        _listener: socket.socket,
        _ws: WorkerSet,
        _handles: Any,
        _budget: float,
        _total_deadline: float | None,
        _total_timeout: float | None,
    ) -> tuple[socket.socket, int]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return s0_coord, 0
        raise dpor_coord_mod._TotalTimeoutExpiredError("total_timeout expired")

    monkeypatch.setattr(dpor_coord_mod, "_accept_hello_before_total_deadline", _fake_accept)

    coord = dpor_coord_mod.DporCrossProcessCoordinator(num_workers=2, deadlock_timeout=0.5, total_timeout=0.5)
    try:
        with pytest.raises(dpor_coord_mod._TotalTimeoutExpiredError):
            coord._run_spawned(
                listener,
                ws,
                _RecordingScheduler(),  # type: ignore[arg-type]
                [],
                {},
                set(),
                total_deadline=time.monotonic() + 0.5,
            )
    finally:
        listener.close()
        s0_coord.close()
        s0_worker.close()

    assert socket_closed_before_reap == [True], (
        f"expected accepted socket to be closed before join/terminate, got {socket_closed_before_reap}"
    )


# ---------------------------------------------------------------------------
# 8. frontrun/cli.py
# ---------------------------------------------------------------------------


def test_cli_find_preload_library_rejects_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(cli.FRONTRUN_PRELOAD_LIB_ENV, str(tmp_path))
    found = cli._find_preload_library()
    assert found != tmp_path, "_find_preload_library() must reject a directory path"


def test_cli_build_env_deduplicates_whitespace_ld_preload(monkeypatch: pytest.MonkeyPatch) -> None:
    if cli.platform.system() == "Darwin":
        pytest.skip("LD_PRELOAD whitespace parsing test targets Linux")
    lib = Path("/opt/frontrun/libfrontrun_io.so")
    monkeypatch.setenv("LD_PRELOAD", f"{lib} /usr/lib/other.so")
    env = cli._build_env(lib)
    entries = [e for e in re.split(r"[:\s]+", env["LD_PRELOAD"]) if e]
    assert entries.count(str(lib)) == 1, f"expected {str(lib)!r} once in LD_PRELOAD, got {env['LD_PRELOAD']!r}"
    assert "/usr/lib/other.so" in entries


def test_cli_build_env_removes_stale_preload_lib_when_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(cli.FRONTRUN_PRELOAD_LIB_ENV, "/stale/libfrontrun_io.so")
    env = cli._build_env(None)
    assert cli.FRONTRUN_PRELOAD_LIB_ENV not in env, (
        f"stale {cli.FRONTRUN_PRELOAD_LIB_ENV} must be removed when preload_lib is None"
    )


def test_cli_main_forwards_sigterm_to_child(tmp_path: Path) -> None:
    ready_file = tmp_path / "ready"
    marker_file = tmp_path / "got_sigterm"
    pid_file = tmp_path / "child.pid"
    child_code = (
        "import os, signal, time\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "got = False\n"
        "def h(sig, frame):\n"
        "    global got\n"
        f"    open({str(marker_file)!r}, 'w').write('sigterm')\n"
        "    got = True\n"
        "signal.signal(signal.SIGTERM, h)\n"
        f"open({str(ready_file)!r}, 'w').write('ready')\n"
        "deadline = time.monotonic() + 3.0\n"
        "while not got and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "frontrun.cli", sys.executable, "-c", child_code],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready_file.exists(), "child process did not become ready in time"

        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=3.0)

        marker_deadline = time.monotonic() + 1.0
        while not marker_file.exists() and time.monotonic() < marker_deadline:
            time.sleep(0.02)
        assert marker_file.exists(), "frontrun CLI did not forward SIGTERM to child subprocess"
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text().strip()), signal.SIGKILL)
            except (OSError, ValueError):
                pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# 9. _marker_coordination.py _ConditionLock.acquire() wakes on report_error
# ---------------------------------------------------------------------------


def test_condition_lock_acquire_wakes_on_report_error() -> None:
    coord = ThreadCoordinator(Schedule([Step("t1", "a")]), deadlock_timeout=5.0)
    assert coord._execution_lock.acquire()
    entered = threading.Event()
    finished = threading.Event()

    def _waiter() -> None:
        entered.set()
        try:
            coord._execution_lock.acquire()
        except Exception:
            pass
        finally:
            finished.set()

    t = threading.Thread(target=_waiter, daemon=True)
    t.start()
    try:
        assert entered.wait(timeout=1.0)
        time.sleep(0.05)  # let waiter enter condition.wait()
        coord.report_error(RuntimeError("boom"))
        assert finished.wait(timeout=1.0), "_ConditionLock.acquire() stayed blocked after coordinator.report_error()"
        t.join(timeout=1.0)
        assert not t.is_alive(), "_ConditionLock.acquire() stayed blocked after coordinator.report_error()"
    finally:
        coord._execution_lock.release()
        t.join(timeout=1.0)


# ---------------------------------------------------------------------------
# 10. trace_markers.py & _trace_marker_runtime.py
# ---------------------------------------------------------------------------


def test_explore_marker_interleavings_empty_threads_raises_value_error() -> None:
    with pytest.raises(ValueError):
        explore_marker_interleavings(
            setup=lambda: None,
            threads={},
            invariant=lambda _state: True,
        )


def test_explore_marker_interleavings_stop_on_first_populates_failures() -> None:
    def _worker(state: list[int]) -> None:
        state.append(1)  # frontrun: m

    result = explore_marker_interleavings(
        setup=list,
        threads={"t1": (_worker, ["m"])},
        invariant=lambda state: False,
        stop_on_first=True,
    )
    assert result.property_holds is False
    assert result.counterexample is not None
    assert len(result.failures) == 1, (
        f"expected failures to be populated with stop_on_first=True, got {result.failures}"
    )
    assert result.failures[0][1] == result.counterexample


def test_trace_executor_async_exposes_threads_and_thread_errors() -> None:
    async def _boom() -> None:
        raise RuntimeError("async task failed")  # frontrun: m

    ex = TraceExecutor(Schedule([Step("t1", "m")]))
    with pytest.raises(RuntimeError, match="async task failed"):
        ex.run({"t1": _boom}, timeout=5.0)

    assert len(ex.threads) == 1, f"expected async TraceExecutor.threads to expose worker thread, got {ex.threads}"
    assert "t1" in ex.thread_errors, (
        f"expected async TraceExecutor.thread_errors to contain 't1', got {ex.thread_errors}"
    )


def test_trace_marker_runtime_per_frame_prev_line_no_double_fire_after_call(tmp_path: Path) -> None:
    src_file = tmp_path / "sample.py"
    src_file.write_text(
        "# frontrun: m\n"  # line 1 (standalone marker)
        "x = helper()\n"  # line 2 (gated by marker m)
        "y = 1\n"  # line 3
        "def helper():\n"  # line 4
        "    return 42\n",  # line 5
        encoding="utf-8",
    )
    fname = str(src_file)
    linecache.checkcache(fname)

    class _FakeCoord:
        def __init__(self) -> None:
            self.error = None
            self.waits: list[tuple[str, str]] = []
            self._execution_lock = threading.Lock()
            self._execution_lock.acquire()

        def wait_for_turn(self, name: str, marker: str, *, _reacquire_execution_lock: bool = False) -> None:
            self.waits.append((name, marker))
            self._execution_lock.acquire()

        def report_error(self, err: Exception) -> None:
            self.error = err

    class _FakeFrame:
        def __init__(self, filename: str, lineno: int) -> None:
            self.f_code = SimpleNamespace(co_filename=filename)
            self.f_lineno = lineno

    coord = _FakeCoord()
    reg = MarkerRegistry()
    trace_fn = build_trace_function(coord, reg, "t1", include_previous_line=True)

    outer = _FakeFrame(fname, 2)
    helper = _FakeFrame(fname, 5)

    # Outer frame hits line 2 (gated by standalone marker 'm' on line 1).
    trace_fn(outer, "line", None)
    # Call into helper() executes line 5 (must NOT clear outer's _last_prev_line_fired).
    trace_fn(helper, "call", None)
    trace_fn(helper, "line", None)
    trace_fn(helper, "return", None)
    # Returning to outer frame emits another line event at line 2.
    trace_fn(outer, "line", None)

    assert coord.waits == [("t1", "m")], (
        f"standalone marker 'm' double-fired after returning from helper call: {coord.waits}"
    )


# ---------------------------------------------------------------------------
# 11. _report.py & _report_template.html
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_generate_html_report_rejects_or_sanitizes_nan_and_infinity(tmp_path: Path, bad_val: float) -> None:
    report = _report.ExplorationReport(
        num_threads=2,
        thread_names=["t0", "t1"],
        executions=[
            _report.ExecutionRecord(
                index=0,
                schedule_trace=[0, 1],
                switch_points=[],
                invariant_held=False,
                was_deadlock=False,
                race_info=[{"prev_step": 0, "current_step": 1, "score": bad_val}],
            )
        ],
    )
    out = tmp_path / "report.html"
    try:
        _report.generate_html_report(report, str(out))
    except ValueError:
        return  # rejected via allow_nan=False

    html = out.read_text(encoding="utf-8")
    m = re.search(r'<script type="application/json" id="dpor-data">(.*?)</script>', html, re.DOTALL)
    assert m is not None

    def _reject_constant(val: str) -> Any:
        raise AssertionError(f"report emitted invalid JSON constant {val!r}")

    json.loads(m.group(1), parse_constant=_reject_constant)


def test_report_template_toggle_failed_handles_empty_executions() -> None:
    template = Path(_report._TEMPLATE_PATH).read_text(encoding="utf-8")
    m = re.search(r"(class DporNav extends HTMLElement \{.*?\n\})\ncustomElements\.define", template, re.DOTALL)
    assert m is not None, "could not extract DporNav class from _report_template.html"
    nav_class_src = m.group(1)

    js = f"""
global.HTMLElement = class HTMLElement {{}};
global.window = {{ innerWidth: 1200 }};
global.CustomEvent = class CustomEvent {{ constructor(t, o) {{ this.type = t; this.detail = o && o.detail; }} }};
global.DATA = {{ executions: [] }};
{nav_class_src}
const listeners = {{}};
const toggleBtn = {{ addEventListener(ev, fn) {{ listeners[ev] = fn; }} }};
const nav = new DporNav();
nav._showFailed = false;
nav._page = 0;
nav.getAttribute = () => '0';
nav.dispatchEvent = () => {{}};
nav.shadowRoot = {{
  host: {{ offsetWidth: 1200 }},
  innerHTML: '',
  getElementById: (id) => id === 'toggle-failed' ? toggleBtn : null,
  querySelectorAll: () => [],
}};
nav.render();
listeners.click();
console.log('OK');
"""
    proc = _run_node(js)
    assert proc.returncode == 0, f"DporNav toggle-failed crashed on empty executions:\n{proc.stderr}"


def test_report_template_parses_row_lock_deadlock_cycles() -> None:
    template = Path(_report._TEMPLATE_PATH).read_text(encoding="utf-8")
    m_parse = re.search(r"(function parseLockRef\(lockStr\) \{.*?\n\})", template, re.DOTALL)
    assert m_parse is not None, "could not extract parseLockRef from _report_template.html"
    parse_lock_ref_src = m_parse.group(1)

    # Also verify both deadlock cycle loops accept 'row_lock ' (not only 'lock ').
    js = f"""
{parse_lock_ref_src}
const val = parseLockRef('row_lock 42');
if (val !== 42) {{
  console.error('parseLockRef returned', val, 'for row_lock 42');
  process.exit(1);
}}
const valHex = parseLockRef('row_lock 0x1a');
if (valHex !== 26) {{
  console.error('parseLockRef returned', valHex, 'for row_lock 0x1a');
  process.exit(1);
}}
console.log('OK');
"""
    proc = _run_node(js)
    assert proc.returncode == 0, f"parseLockRef does not support row_lock references:\n{proc.stderr}"
    assert "row_lock " in template, "_report_template.html deadlock cycle parsers must handle 'row_lock ' nodes"


# ---------------------------------------------------------------------------
# 12. _trace_format.py
# ---------------------------------------------------------------------------


def test_deduplicate_to_source_lines_merges_read_write_and_preserves_detail() -> None:
    events_r_rw = [
        _trace_format.TraceEvent(0, 0, "a.py", 10, "f", "OP1", access_type="read", attr_name="x", obj_type_name="IO"),
        _trace_format.TraceEvent(
            1, 0, "a.py", 10, "f", "OP2", access_type="read+write", attr_name="x", obj_type_name="IO", detail="SELECT 1"
        ),
    ]
    out1 = _trace_format.deduplicate_to_source_lines(events_r_rw)
    assert len(out1) == 1
    assert out1[0].access_type == "read+write", f"expected read+write, got {out1[0].access_type!r}"
    assert out1[0].detail == "SELECT 1", f"expected detail preserved, got {out1[0].detail!r}"

    events_w_rw = [
        _trace_format.TraceEvent(0, 0, "a.py", 10, "f", "OP1", access_type="write", attr_name="x", obj_type_name="IO"),
        _trace_format.TraceEvent(
            1, 0, "a.py", 10, "f", "OP2", access_type="read+write", attr_name="x", obj_type_name="IO", detail="UPDATE t"
        ),
    ]
    out2 = _trace_format.deduplicate_to_source_lines(events_w_rw)
    assert len(out2) == 1
    assert out2[0].access_type == "read+write", f"expected read+write, got {out2[0].access_type!r}"
    assert out2[0].detail == "UPDATE t", f"expected detail preserved, got {out2[0].detail!r}"


def test_merge_consecutive_keeps_distinct_attr_keys_on_same_line() -> None:
    ev1 = _trace_format.SourceLineEvent(
        thread_id=0,
        filename="a.py",
        lineno=10,
        function_name="f",
        source_line="a.balance = a.version",
        access_type="write",
        attr_name="balance",
        obj_type_name="Account",
    )
    ev2 = _trace_format.SourceLineEvent(
        thread_id=0,
        filename="a.py",
        lineno=10,
        function_name="f",
        source_line="a.balance = a.version",
        access_type="read",
        attr_name="version",
        obj_type_name="Account",
    )
    merged = _trace_format._merge_consecutive([ev1, ev2])
    assert len(merged) == 2, f"distinct (obj_type_name, attr_name) pairs must not be merged: {merged}"
    assert [(e.obj_type_name, e.attr_name) for e in merged] == [
        ("Account", "balance"),
        ("Account", "version"),
    ]
