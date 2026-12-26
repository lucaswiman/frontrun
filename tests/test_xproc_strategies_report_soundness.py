"""Regression tests for cross-process, trace-marker, bytecode, report, CLI, plugin, and trace-format fixes."""

from __future__ import annotations

import gc
import io
import json
import linecache
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from frontrun._certificate import FrontrunInternalError
from frontrun._dpor_runtime.xproc import protocol as proto
from frontrun._dpor_runtime.xproc.coordinator import CrossProcessCoordinator, CrossProcessResult
from frontrun._dpor_runtime.xproc.dpor_coordinator import DporCrossProcessCoordinator, _relay_loop
from frontrun._dpor_runtime.xproc.launch import MpLauncher, SubprocessLauncher
from frontrun._dpor_runtime.xproc.worker import PersistentThreadLauncher, ThreadLauncher, _serve_persistent
from frontrun._marker_coordination import MarkerRegistry, ThreadCoordinator, finalize_marker_executor_run
from frontrun._report import ExecutionRecord, ExplorationReport, StepEvent, SwitchPoint, generate_html_report
from frontrun._trace_format import TraceEvent, TraceRecorder, _get_instruction, _instr_cache, format_trace
from frontrun._trace_marker_runtime import _is_non_executable_line, build_trace_function
from frontrun.bytecode import BytecodeShuffler, OpcodeScheduler
from frontrun.cli import FRONTRUN_PRELOAD_LIB_ENV, _build_env, _find_preload_library
from frontrun.cli import main as cli_main
from frontrun.common import Schedule, Step, compute_serializable_states
from frontrun.cross_process import _to_interleaving_result
from frontrun.trace_markers import TraceExecutor

# ---------------------------------------------------------------------------
# 1. Cross-process protocol, coordinators, worker, launch, cross_process
# ---------------------------------------------------------------------------


def test_protocol_recv_msg_wraps_corrupt_json_and_non_dict_as_oserror() -> None:
    for raw in (b"{not json", b"\xff\xfe", b"[1, 2, 3]", b'"hello"'):
        a, b = socket.socketpair()
        try:
            a.sendall(struct.pack(">I", len(raw)) + raw)
            a.close()
            with pytest.raises(OSError):
                proto.recv_msg(b)
        finally:
            b.close()


def test_protocol_send_msg_rejects_oversized_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proto, "MAX_FRAME_BYTES", 32)
    a, b = socket.socketpair()
    try:
        with pytest.raises(OSError, match="frame length"):
            proto.send_msg(a, {"t": proto.ERROR, "msg": "x" * 100})
    finally:
        a.close()
        b.close()


def test_xproc_exhaustive_max_iterations_zero_fails_closed() -> None:
    """Zero iterations must return ok=None (inconclusive), never ok=True."""
    coord = CrossProcessCoordinator(num_workers=1, deadlock_timeout=2.0)
    result = coord.explore(
        worker_set=ThreadLauncher([lambda _p: None]),
        setup=lambda: None,
        invariant=lambda: True,
        max_iterations=0,
    )
    assert result.ok is None
    assert result.iterations == 0
    assert result.exhausted is False


def test_xproc_coordinators_raise_internal_error_on_contradictory_workers_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claiming ok=True with iterations>0 when a worker never completed must raise FrontrunInternalError."""
    from frontrun._dpor_runtime.xproc.coordinator import _Outcome

    coord = CrossProcessCoordinator(num_workers=2, deadlock_timeout=2.0)
    monkeypatch.setattr(
        coord,
        "_run_once",
        lambda *_args, **_kwargs: _Outcome(
            schedule=[],
            branch_points=[],
            accesses=[],
            stop=None,
            errors={},
            timeouts={},
            completed={0},  # Worker 1 never completed!
        ),
    )
    with pytest.raises(FrontrunInternalError):
        coord.explore(
            worker_set=ThreadLauncher([lambda _p: None, lambda _p: None]),
            setup=lambda: None,
            invariant=lambda: True,
            max_iterations=1,
        )

    dpor_coord = DporCrossProcessCoordinator(num_workers=2, deadlock_timeout=2.0, max_executions=1)
    monkeypatch.setattr(dpor_coord, "_run_spawned", lambda *_args, **_kwargs: None)
    with pytest.raises(FrontrunInternalError):
        dpor_coord.explore(
            worker_set=ThreadLauncher([lambda _p: None, lambda _p: None]),
            setup=lambda: None,
            invariant=lambda: True,
        )


def test_xproc_to_interleaving_result_sets_explanation_on_inconclusive() -> None:
    res = CrossProcessResult(ok=None, iterations=0, exhausted=False, truncation="budget expired")
    ir = _to_interleaving_result(res)
    assert ir.property_holds is None
    assert ir.inconclusive_reason == "budget expired"
    assert ir.explanation == "budget expired"


def test_xproc_dpor_relay_aborts_when_acquire_row_locks_returns_after_error() -> None:
    """If scheduler._error is set while acquire_row_locks waits, relay must send ABORT, not GRANT."""

    class FakeScheduler:
        def __init__(self) -> None:
            self._condition = threading.Condition()
            self._engine_lock = threading.Lock()
            self._lock_depth_by_thread: dict[int, int] = {}
            self._pending_io_by_thread: dict[int, list[Any]] = {}
            self._finished = False
            self._error: Exception | None = None
            self.engine = object()
            self.execution = object()
            self.after_sync_calls: list[int] = []
            self.mark_done_calls: list[int] = []

        def before_sync_retry(self, wid: int) -> bool:
            return True

        def acquire_row_locks(self, wid: int, resources: list[str]) -> list[str]:
            # Simulate DporScheduler.acquire_row_locks returning early when a peer errored.
            self._error = RuntimeError("peer failed")
            return []

        def after_sync_retry(self, wid: int) -> None:
            self.after_sync_calls.append(wid)

        def mark_done(self, wid: int) -> None:
            self.mark_done_calls.append(wid)

    worker_sock, relay_sock = socket.socketpair()
    sched = FakeScheduler()
    accesses: list[tuple[int, str, str]] = []
    worker_errors: dict[int, str] = {}
    unclean: set[int] = set()
    try:
        proto.send_msg(worker_sock, {"t": proto.ACQUIRE_LOCKS, "w": 0, "res": ["sql:t:id=1"]})
        t = threading.Thread(
            target=_relay_loop,
            args=(sched, 0, relay_sock, accesses, threading.Lock(), worker_errors, unclean),
            daemon=True,
        )
        t.start()
        reply = proto.recv_msg(worker_sock)
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert reply == {"t": proto.ABORT}
        assert sched.after_sync_calls == [0]
    finally:
        worker_sock.close()
        relay_sock.close()


def test_xproc_dpor_relay_notifies_scheduler_on_worker_disconnect() -> None:
    """A mid-run disconnect must wake peers via scheduler.report_error instead of stalling."""

    class FakeScheduler:
        def __init__(self) -> None:
            self._condition = threading.Condition()
            self._engine_lock = threading.Lock()
            self._lock_depth_by_thread: dict[int, int] = {}
            self._pending_io_by_thread: dict[int, list[Any]] = {}
            self._finished = False
            self._error: Exception | None = None
            self.engine = object()
            self.execution = object()
            self.reported_errors: list[Exception] = []

        def report_error(self, err: Exception) -> None:
            self.reported_errors.append(err)
            if self._error is None:
                self._error = err

        def mark_done(self, wid: int) -> None:
            pass

    worker_sock, relay_sock = socket.socketpair()
    sched = FakeScheduler()
    worker_errors: dict[int, str] = {}
    try:
        worker_sock.close()
        t = threading.Thread(
            target=_relay_loop,
            args=(sched, 0, relay_sock, [], threading.Lock(), worker_errors, set()),
            daemon=True,
        )
        t.start()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert worker_errors == {0: "worker disconnected"}
        assert len(sched.reported_errors) == 1
    finally:
        worker_sock.close()
        relay_sock.close()


def test_xproc_dpor_relay_releases_before_io_turn_on_disconnect() -> None:
    """Disconnecting between BEFORE_IO and AFTER_IO must call scheduler.after_io in finally."""

    class FakeScheduler:
        def __init__(self) -> None:
            self._condition = threading.Condition()
            self._engine_lock = threading.Lock()
            self._lock_depth_by_thread: dict[int, int] = {}
            self._pending_io_by_thread: dict[int, list[Any]] = {}
            self._active_io_thread: int | None = None
            self._finished = False
            self._error: Exception | None = None
            self.engine = object()
            self.execution = object()
            self.after_io_calls: list[tuple[int, str]] = []
            self.reported_errors: list[Exception] = []

        def before_io(self, wid: int, rid: str) -> None:
            self._active_io_thread = wid

        def after_io(self, wid: int, rid: str) -> None:
            self.after_io_calls.append((wid, rid))
            self._active_io_thread = None

        def report_error(self, err: Exception) -> None:
            self.reported_errors.append(err)
            if self._error is None:
                self._error = err

        def mark_done(self, wid: int) -> None:
            pass

    worker_sock, relay_sock = socket.socketpair()
    sched = FakeScheduler()
    worker_errors: dict[int, str] = {}
    unclean: set[int] = set()
    try:
        proto.send_msg(worker_sock, {"t": proto.BEFORE_IO, "w": 0, "rid": "redis:k"})
        t = threading.Thread(
            target=_relay_loop,
            args=(sched, 0, relay_sock, [], threading.Lock(), worker_errors, unclean),
            daemon=True,
        )
        t.start()
        assert proto.recv_msg(worker_sock) == {"t": proto.GRANT}
        # Crash/disconnect without sending AFTER_IO
        worker_sock.close()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert sched.after_io_calls == [(0, "redis:k")]
        assert sched.reported_errors
    finally:
        worker_sock.close()
        relay_sock.close()


def test_xproc_dpor_relay_rejects_unknown_frame_instead_of_looping() -> None:
    def bad_worker(proxy: Any) -> None:
        proto.send_msg(proxy._sock, {"t": "bogus_unknown_frame", "w": 0})
        # Wait for relay to reject; don't send DONE.
        time.sleep(0.5)

    coord = DporCrossProcessCoordinator(num_workers=1, deadlock_timeout=2.0)
    result = coord.explore(
        worker_set=ThreadLauncher([bad_worker]),
        setup=lambda: None,
        invariant=lambda: True,
    )
    assert result.ok is False
    assert result.failure_kind == "worker_error"
    assert "bogus_unknown_frame" in (result.failure or "")


def test_xproc_dpor_relay_flushes_pending_io_before_releasing_sync_turn() -> None:
    """Trailing pending_io reported before DONE must flush BEFORE after_sync_retry releases the turn."""
    call_order: list[str] = []

    class FakeEngine:
        def report_synced_io_access(self, _ex: Any, _wid: int, _key: int, _kind: str) -> None:
            call_order.append("flush_io")

    class FakeScheduler:
        def __init__(self) -> None:
            self._condition = threading.Condition()
            self._engine_lock = threading.Lock()
            self._lock_depth_by_thread: dict[int, int] = {}
            self._pending_io_by_thread: dict[int, list[Any]] = {}
            self._finished = False
            self._error: Exception | None = None
            self.engine = FakeEngine()
            self.execution = object()

        def before_sync_retry(self, wid: int) -> bool:
            call_order.append("before_sync")
            return True

        def after_sync_retry(self, wid: int) -> None:
            call_order.append("after_sync")

        def mark_done(self, wid: int) -> None:
            call_order.append("mark_done")

    worker_sock, relay_sock = socket.socketpair()
    sched = FakeScheduler()
    try:
        t = threading.Thread(
            target=_relay_loop,
            args=(sched, 0, relay_sock, [], threading.Lock(), {}, set()),
            daemon=True,
        )
        t.start()
        proto.send_msg(worker_sock, {"t": proto.REPORT_AND_WAIT, "w": 0})
        assert proto.recv_msg(worker_sock) == {"t": proto.GRANT}
        # Trailing access reported after grant, followed immediately by DONE
        proto.send_msg(worker_sock, {"t": proto.ACCESS, "w": 0, "rid": "sql:t:id=1", "kind": "write"})
        proto.send_msg(worker_sock, {"t": proto.DONE, "w": 0})
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert call_order.index("flush_io") < call_order.index("after_sync")
    finally:
        worker_sock.close()
        relay_sock.close()


def test_xproc_serve_persistent_reports_on_connect_error_and_marks_unclean(tmp_path: Path) -> None:
    """If on_connect raises in reuse mode, worker sends ERROR (with real message) and is marked unclean."""
    sock_path = str(tmp_path / "s")

    class FailingConnectLauncher:
        def launch(self, targets: Any) -> list[threading.Thread]:
            threads: list[threading.Thread] = []
            for tgt in targets:

                def on_connect(_proxy: Any) -> None:
                    raise RuntimeError("sqlglot missing during bootstrap")

                t = threading.Thread(
                    target=_serve_persistent,
                    args=(str(tgt.args[0]), tgt.worker_id, lambda _p: None),
                    kwargs={"on_connect": on_connect},
                    daemon=True,
                )
                t.start()
                threads.append(t)
            return threads

        def join(self, handles: Any, timeout: float) -> list[threading.Thread]:
            for t in handles:
                t.join(timeout)
            return [t for t in handles if t.is_alive()]

    coord = DporCrossProcessCoordinator(num_workers=1, socket_path=sock_path, deadlock_timeout=2.0, reuse_workers=True)
    result = coord.explore(
        worker_set=FailingConnectLauncher(),
        setup=lambda: None,
        invariant=lambda: True,
    )
    assert result.ok is False
    assert result.failure_kind == "worker_error"
    assert "sqlglot missing during bootstrap" in (result.failure or "")


def test_xproc_startup_error_does_not_double_join_and_closes_sockets_first() -> None:
    """Startup timeout/error must close accepted sockets before join() and only join once."""
    for coord_cls in (CrossProcessCoordinator, DporCrossProcessCoordinator):
        join_calls: list[bool] = []
        accepted_closed_before_join: list[bool] = []
        w0_saw_eof = threading.Event()

        class TrackingWorkerSet:
            def launch(self, targets: Any) -> list[threading.Thread]:
                sock_path = str(targets[0].args[0])

                def good_worker() -> None:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.connect(sock_path)
                    try:
                        proto.send_msg(s, {"t": proto.HELLO, "w": 0})
                        # Block reading until coordinator closes the socket
                        s.settimeout(2.0)
                        try:
                            msg = proto.recv_msg(s)
                            if msg is None:
                                w0_saw_eof.set()
                        except OSError:
                            w0_saw_eof.set()
                    finally:
                        s.close()

                # Worker 1 never connects (causes startup timeout).
                t = threading.Thread(target=good_worker, daemon=True)
                t.start()
                return [t]

            def join(self, handles: Any, timeout: float) -> list[threading.Thread]:
                join_calls.append(True)
                accepted_closed_before_join.append(w0_saw_eof.wait(timeout=0.5))
                for t in handles:
                    t.join(timeout)
                return [t for t in handles if t.is_alive()]

        coord = coord_cls(num_workers=2, deadlock_timeout=0.2)
        if isinstance(coord, DporCrossProcessCoordinator):
            coord._connect_budget = 0.2
        result = coord.explore(
            worker_set=TrackingWorkerSet(),
            setup=lambda: None,
            invariant=lambda: True,
        )
        assert result.ok is False
        assert len(join_calls) == 1, f"{coord_cls.__name__} called join {len(join_calls)} times"
        assert accepted_closed_before_join == [True], f"{coord_cls.__name__} did not close accepted sockets before join"


def test_xproc_launch_scrubs_dyld_and_io_log(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LD_PRELOAD", "/tmp/fake.so")
    monkeypatch.setenv("DYLD_INSERT_LIBRARIES", "/tmp/fake.dylib")
    monkeypatch.setenv("FRONTRUN_IO_FD", "99")
    monkeypatch.setenv("FRONTRUN_IO_LOG", "/tmp/io.log")

    env = SubprocessLauncher._child_env_base()
    for key in ("LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "FRONTRUN_IO_FD", "FRONTRUN_IO_LOG"):
        assert key not in env

    # Verify MpLauncher scrubs the same keys around Process.start()
    seen_env: dict[str, str | None] = {}

    class FakeProc:
        def start(self) -> None:
            for key in ("LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "FRONTRUN_IO_FD", "FRONTRUN_IO_LOG"):
                seen_env[key] = os.environ.get(key)

    class FakeCtx:
        def Process(self, **_kwargs: Any) -> FakeProc:  # noqa: N802
            return FakeProc()

    mp = MpLauncher([lambda _s: None], state_fn=lambda: None)
    monkeypatch.setattr(mp, "_ctx", FakeCtx())
    monkeypatch.setattr("frontrun._dpor_runtime.xproc.launch._require_file_backed_main", lambda: None)
    from frontrun._dpor_core.worker import WorkerTarget

    mp.launch([WorkerTarget(worker_id=0, args=("/tmp/s",))])
    for key in ("LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "FRONTRUN_IO_FD", "FRONTRUN_IO_LOG"):
        assert seen_env[key] is None
        assert key in os.environ  # restored in parent


def test_xproc_reused_send_error_enriches_with_diagnose() -> None:
    """OSError during _run_reused ITER_START send must include WorkerSet.diagnose() details."""

    class DiagnosingPersistentSet(PersistentThreadLauncher):
        def any_exited(self, handles: Any) -> bool:
            return True

        def all_exited(self, handles: Any) -> bool:
            return False

        def diagnose(self, handles: Any) -> str | None:
            return "worker 0: BoomFatalError: crashed between iterations"

    calls = 0

    def flaky_worker(proxy: Any) -> None:
        nonlocal calls
        calls += 1
        proxy.io_report("sql:t:id=1", "write")
        proxy.report_and_wait(None, 0)
        # Close socket after DONE so the 2nd iteration's ITER_START send hits OSError
        if calls == 1:
            proxy.mark_done()
            proxy._sock.close()
            # Prevent _run_iteration from sending another DONE on the closed socket
            proxy._aborted = True

    coord = DporCrossProcessCoordinator(num_workers=2, deadlock_timeout=2.0, reuse_workers=True)
    result = coord.explore(
        worker_set=DiagnosingPersistentSet(
            [flaky_worker, lambda p: (p.io_report("sql:t:id=1", "write"), p.report_and_wait(None, 1), None)[-1]]
        ),
        setup=lambda: None,
        invariant=lambda: True,
    )
    assert result.ok is False
    assert result.failure_kind == "worker_error"
    assert "BoomFatalError: crashed between iterations" in (result.failure or "")


# ---------------------------------------------------------------------------
# 2. Trace markers, Bytecode, common.py
# ---------------------------------------------------------------------------


def test_thread_coordinator_stall_does_not_deadlock_report_error() -> None:
    """When thread A holds _execution_lock and stalls, thread B's stall timeout must not block report_error."""
    schedule = Schedule([Step("t1", "never_hit"), Step("t2", "m")])
    coord = ThreadCoordinator(schedule, deadlock_timeout=0.1)

    t1_holding = threading.Event()
    t1_release = threading.Event()

    def thread_a() -> None:
        coord._execution_lock.acquire()
        t1_holding.set()
        t1_release.wait(timeout=3.0)
        try:
            coord._execution_lock.release()
        except RuntimeError:
            pass

    def thread_b() -> None:
        assert t1_holding.wait(timeout=2.0)
        coord.wait_for_turn("t2", "m", _reacquire_execution_lock=True)

    ta = threading.Thread(target=thread_a, daemon=True)
    tb = threading.Thread(target=thread_b, daemon=True)
    ta.start()
    tb.start()
    try:
        # thread_b should hit deadlock_timeout (~0.1s) and return promptly WITHOUT blocking on _execution_lock
        tb.join(timeout=1.5)
        assert not tb.is_alive(), "wait_for_turn deadlocked trying to acquire _execution_lock while holding condition"
        assert isinstance(coord.error, TimeoutError)

        # And report_error must not block AND must preserve the first error (first-wins).
        root_err = coord.error
        err_done = threading.Event()

        def call_report() -> None:
            coord.report_error(RuntimeError("secondary"))
            err_done.set()

        tr = threading.Thread(target=call_report, daemon=True)
        tr.start()
        assert err_done.wait(timeout=1.0), "report_error deadlocked on condition lock"
        assert coord.error is root_err
    finally:
        t1_release.set()
        ta.join(timeout=1.0)


def test_finalize_marker_executor_run_notifies_coordinator_on_timeout() -> None:
    """On join timeout, finalize_marker_executor_run must wake blocked threads via coordinator.report_error."""
    schedule = Schedule([Step("t1", "never"), Step("t2", "m")])
    coord = ThreadCoordinator(schedule, deadlock_timeout=10.0)
    unblocked = threading.Event()

    def blocked_worker() -> None:
        coord.wait_for_turn("t2", "m")
        unblocked.set()

    t = threading.Thread(target=blocked_worker, name="t2", daemon=True)
    t.start()
    time.sleep(0.05)

    try:
        with pytest.raises(TimeoutError, match="timed out"):
            finalize_marker_executor_run(
                threads=[t],
                timeout=0.05,
                task_errors={},
                coordinator=coord,
                timeout_message=lambda _alive: "timed out",
            )

        assert isinstance(coord.error, TimeoutError)
        assert unblocked.wait(timeout=1.0), "blocked worker was not woken on timeout"
    finally:
        coord.report_error(RuntimeError("cleanup"))
        t.join(timeout=1.0)


def test_trace_marker_runtime_pops_frame_on_return_and_skips_stdlib_and_updates_linecache() -> None:
    fname = "dynamic_linecache_edit_test.py"
    try:
        linecache.cache[fname] = (0, None, ["x = 1\n", "# frontrun: m\n"], fname)
        assert _is_non_executable_line(fname, 1) is False
        assert _is_non_executable_line(fname, 2) is True

        # Edit linecache in-place: stale lru_cache previously returned wrong result
        linecache.cache[fname] = (0, None, ["# now a comment\n", "y = 2\n"], fname)
        assert _is_non_executable_line(fname, 1) is True
        assert _is_non_executable_line(fname, 2) is False
    finally:
        linecache.cache.pop(fname, None)

    # Verify stdlib frames are skipped on call event and _last_executed is cleaned up on return
    coord = ThreadCoordinator(Schedule([Step("t1", "m")]))
    reg = MarkerRegistry()
    trace_fn = build_trace_function(coord, reg, "t1", include_previous_line=True)

    class StdlibCode:
        co_filename = threading.__file__

    class StdlibFrame:
        f_code = StdlibCode()
        f_lineno = 1

    assert trace_fn(StdlibFrame(), "call", None) is None

    # Verify return event pops _last_executed entry
    class UserCode:
        co_filename = "/tmp/user_code_for_return_cleanup.py"

    class UserFrame:
        f_code = UserCode()
        f_lineno = 10

    uf = UserFrame()
    assert trace_fn(uf, "call", None) is trace_fn
    trace_fn(uf, "line", None)
    # Grab _last_executed closure dict
    closure_dicts = [c.cell_contents for c in (trace_fn.__closure__ or ()) if isinstance(c.cell_contents, dict)]
    assert any(id(uf) in d for d in closure_dicts)
    trace_fn(uf, "return", None)
    assert all(id(uf) not in d for d in closure_dicts)


def test_trace_executor_exposes_async_coordinator_and_rejects_mixed_sync_async() -> None:
    import asyncio

    async def w1() -> None:
        # frontrun: step_a
        await asyncio.sleep(0)

    async def w2() -> None:
        # frontrun: step_b
        await asyncio.sleep(0)

    sched = Schedule([Step("t1", "step_a"), Step("t2", "step_b")])
    executor = TraceExecutor(sched)
    executor.run({"t1": w1, "t2": w2})
    assert executor.coordinator.current_step == 2
    assert executor.marker_registry._scanned_files

    def sync_worker() -> None:
        pass

    mixed = TraceExecutor(Schedule([Step("t1", "step_a")]))
    with pytest.raises(TypeError, match="async|sync|awaitable"):
        mixed.run({"t1": w1, "t2": sync_worker})


def test_bytecode_shuffler_records_opcodes_in_scheduled_order() -> None:
    """TraceRecorder must record opcodes AFTER wait_for_turn so event order matches execution order."""

    class Box:
        def __init__(self) -> None:
            self.a = 0
            self.b = 0

    box = Box()

    def t0() -> None:
        box.a = 1

    def t1() -> None:
        # Take enough local opcodes before box.b = 2 so t0 definitely reaches
        # STORE_ATTR 'a' and blocks in wait_for_turn while t1 is running.
        x = 0
        for i in range(15):
            x += i
        box.b = x

    # Give thread 0 just enough turns to push onto box.a = 1, then run thread 1
    # to completion BEFORE thread 0 executes STORE_ATTR 'a'!
    # Better: run thread 1 for 200 ops first; thread 0 starts immediately and
    # stalls at its very first opcode (LOAD_DEREF) or we give t0 2 ops so it stalls AT STORE_ATTR!
    # Run with offsets 0..5 for t0's prefix so at least one stalls right at STORE_ATTR.
    misordered = False
    for prefix in range(6):
        box = Box()
        schedule = [0] * prefix + [1] * 200 + [0] * 50
        recorder = TraceRecorder()
        scheduler = OpcodeScheduler(schedule, num_threads=2, trace_recorder=recorder)
        runner = BytecodeShuffler(scheduler, detect_io=False)
        runner.run([t0, t1], timeout=5.0)
        writes = [(ev.thread_id, ev.attr_name) for ev in recorder.events if ev.access_type == "write"]
        if writes != [(1, "b"), (0, "a")]:
            # Check physical execution order: with prefix <= 2, t0 cannot have executed STORE_ATTR yet!
            if prefix <= 2:
                misordered = True
                break
    assert not misordered, f"Opcode recorded before wait_for_turn: {writes}"


def test_compute_serializable_states_rejects_deferred_coroutine() -> None:
    async def coro(_s: Any) -> None:
        pass

    with pytest.raises(TypeError, match="awaitable"):
        compute_serializable_states(dict, [lambda s: coro(s)])  # type: ignore[arg-type, return-value]


# ---------------------------------------------------------------------------
# 3. HTML report, CLI, pytest plugin, lazy __init__, trace_format
# ---------------------------------------------------------------------------


def test_report_html_escapes_script_and_html_and_hoists_parse_lock_ref(tmp_path: Path) -> None:
    report = ExplorationReport(
        num_threads=2,
        thread_names=["T0<img src=x onerror=alert(1)>", "T1"],
        executions=[
            ExecutionRecord(
                index=0,
                schedule_trace=[0, 1],
                switch_points=[
                    SwitchPoint(
                        schedule_index=1,
                        from_thread=0,
                        to_thread=1,
                        filename="</script><!--evil-->.py",
                        lineno=1,
                        function_name="fn",
                        opcode="LOAD_ATTR",
                        source_line="x = '</script>'",
                        shadow_stack_top5=[],
                    )
                ],
                invariant_held=False,
                was_deadlock=True,
                deadlock_cycle_description="thread 0 -> lock 1 -> thread 1 -> lock 2",
                step_events={
                    0: StepEvent(0, "a.py", 1, "f", "LOAD_ATTR", "x"),
                    1: StepEvent(1, "a.py", 2, "f", "STORE_ATTR", "y"),
                },
                race_info=[{"thread_id": 1, "prev_step": 0, "current_step": 1, "object": "<b>obj</b>"}],
            )
        ],
    )
    out = tmp_path / "report.html"
    generate_html_report(report, str(out))
    html = out.read_text(encoding="utf-8")

    # Embedded JSON must escape '<' as \u003c so </script> and <!-- cannot break out
    marker = '<script type="application/json" id="dpor-data">'
    start = html.index(marker) + len(marker)
    end = html.index("</script>", start)
    embedded = html[start:end]
    assert "</script>" not in embedded
    assert "<!--" not in embedded
    parsed = json.loads(embedded)
    assert parsed["thread_names"][0] == "T0<img src=x onerror=alert(1)>"

    # parseLockRef must be defined at top level (before DporNav / outside DporTimeline.render)
    script_body = html[end + len("</script>") :]
    assert "function parseLockRef(" in script_body
    assert script_body.index("function parseLockRef(") < script_body.index("class DporTimeline")
    # DporReport.render should NOT replace <dpor-nav> innerHTML on every execution change
    # and DporModal should register its keydown listener cleanly in connectedCallback/disconnectedCallback
    assert "disconnectedCallback()" in script_body
    # Thread names in timeline header must be escaped
    assert "escapeHtml(DATA.thread_names[t])" in script_body or "_escapeHtml(DATA.thread_names[t])" in script_body


def test_report_to_json_prunes_unreferenced_step_events_before_asdict(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unreferenced StepEvents should not be converted via asdict() only to be discarded."""
    import dataclasses

    step_events = {i: StepEvent(0, "a.py", i + 1, "f", "NOP", "pass") for i in range(50)}
    report = ExplorationReport(
        num_threads=1,
        thread_names=["T0"],
        executions=[
            ExecutionRecord(
                index=0,
                schedule_trace=[0] * 50,
                switch_points=[],
                invariant_held=True,
                was_deadlock=False,
                step_events=step_events,
                race_info=[{"thread_id": 0, "prev_step": 1, "current_step": 2}],
            )
        ],
    )
    orig_inner = dataclasses._asdict_inner  # type: ignore[attr-defined]
    step_event_conversions = 0

    def counting_inner(obj: Any, dict_factory: Any) -> Any:
        nonlocal step_event_conversions
        if isinstance(obj, StepEvent):
            step_event_conversions += 1
        return orig_inner(obj, dict_factory)

    monkeypatch.setattr(dataclasses, "_asdict_inner", counting_inner)
    data = json.loads(report.to_json())
    assert set(data["executions"][0]["step_events"].keys()) == {"1", "2"}
    # Only the 2 referenced step events (not all 50) should be converted
    assert step_event_conversions <= 2


def test_cli_nonexistent_preload_override_warns_and_permission_and_signal_exit_codes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = str(tmp_path / "does_not_exist.so")
    monkeypatch.setenv(FRONTRUN_PRELOAD_LIB_ENV, missing)
    stderr = io.StringIO()
    with patch.object(sys, "stderr", stderr):
        _find_preload_library()
    assert missing in stderr.getvalue()

    # Deduplicate LD_PRELOAD entries on nested calls
    fake_lib = tmp_path / "libfrontrun_io.so"
    monkeypatch.setenv("LD_PRELOAD", f"{fake_lib}:/other/lib.so")
    monkeypatch.setattr("platform.system", lambda: "Linux")
    env = _build_env(fake_lib)
    assert env["LD_PRELOAD"].split(":").count(str(fake_lib)) == 1

    # PermissionError -> 126
    with patch("subprocess.run", side_effect=PermissionError("denied")), patch.object(sys, "stderr", io.StringIO()):
        assert cli_main(["/non_exec"]) == 126

    # Negative signal returncode -> 128 + sig
    fake_completed = subprocess.CompletedProcess(["cmd"], returncode=-15)
    with patch("subprocess.run", return_value=fake_completed), patch.object(sys, "stderr", io.StringIO()):
        assert cli_main(["cmd"]) == 143


def test_pytest_plugin_unconfigure_does_not_import_report_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    from frontrun import pytest_plugin

    class FakeConfig:
        pass

    saved = sys.modules.pop("frontrun._report", None)
    try:
        pytest_plugin.pytest_unconfigure(FakeConfig())  # type: ignore[arg-type]
        assert "frontrun._report" not in sys.modules
    finally:
        if saved is not None:
            sys.modules["frontrun._report"] = saved


def test_frontrun_top_level_import_defers_trace_markers() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, frontrun; print('frontrun.trace_markers' in sys.modules, hasattr(frontrun, 'TraceExecutor'))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "False True"


def test_trace_format_empty_thread_names_weak_cache_and_show_opcodes_no_duplication() -> None:
    # 1. Empty thread_names must not crash with ValueError: max() iterable argument is empty
    events = [
        TraceEvent(0, 0, "a.py", 10, "f", "LOAD_ATTR", "read", "x", "Obj"),
        TraceEvent(1, 0, "a.py", 10, "f", "STORE_ATTR", "write", "x", "Obj"),
    ]
    out = format_trace(events, num_threads=0, thread_names=[], show_opcodes=True)
    assert "Thread 0" in out

    # 2. show_opcodes=True must NOT duplicate opcodes across repeated visits to the same line
    loop_events = [
        TraceEvent(0, 0, "a.py", 10, "f", "LOAD_ATTR", "read", "x", "Obj"),
        TraceEvent(1, 1, "a.py", 10, "f", "LOAD_ATTR", "read", "x", "Obj"),
        TraceEvent(2, 0, "a.py", 10, "f", "STORE_ATTR", "write", "x", "Obj"),
        TraceEvent(3, 1, "a.py", 10, "f", "STORE_ATTR", "write", "x", "Obj"),
    ]
    out_loop = format_trace(loop_events, num_threads=2, show_opcodes=True)
    # Each of the 4 SourceLineEvents had 1 opcode, so LOAD_ATTR appears twice total (once per thread), not 4 times
    assert out_loop.count("LOAD_ATTR .x") == 2
    assert out_loop.count("STORE_ATTR .x") == 2

    # 3. _instr_cache must not strongly retain GC'd code objects
    code = compile("x = 1", "<weak_cache_test>", "exec")
    _get_instruction(code, 0)
    assert code in _instr_cache
    del code
    gc.collect()
    assert not any(c.co_filename == "<weak_cache_test>" for c in list(_instr_cache.keys()))
