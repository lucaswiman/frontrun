"""Third-pass regression tests (RED phase) for xproc, trace markers, HTML reports, and trace formatting."""

from __future__ import annotations

import json
import re
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import frontrun
from frontrun import _report, _trace_format, cross_process
from frontrun._deadlock import WaitForGraph, format_cycle
from frontrun._dpor_runtime.xproc import launch as launch_mod
from frontrun._dpor_runtime.xproc import protocol as proto
from frontrun._dpor_runtime.xproc.coordinator import CrossProcessCoordinator
from frontrun._dpor_runtime.xproc.dpor_coordinator import DporCrossProcessCoordinator, _relay_loop
from frontrun._dpor_runtime.xproc.launch import MpLauncher, Subprocess, SubprocessLauncher, WorkerSerializationError
from frontrun._dpor_runtime.xproc.worker import ThreadLauncher
from frontrun._marker_coordination import MarkerRegistry, ThreadCoordinator
from frontrun._trace_marker_runtime import build_trace_function, run_traced_callable
from frontrun.common import Schedule, Step
from frontrun.trace_markers import TraceExecutor, all_marker_schedules, explore_marker_interleavings

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


class _DenyScheduler:
    """Minimal mock scheduler that denies before_sync_retry."""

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

    def before_sync_retry(self, wid: int) -> bool:
        return False

    def after_sync_retry(self, wid: int) -> None:
        pass

    def acquire_row_locks(self, wid: int, resources: list[Any]) -> None:
        pass

    def release_row_locks(self, wid: int, resources: Any) -> None:
        pass

    def before_io(self, wid: int, rid: str) -> None:
        pass

    def after_io(self, wid: int, rid: str) -> None:
        pass

    def report_error(self, err: BaseException) -> None:
        with self._condition:
            if self._error is None:
                self._error = err

    def mark_done(self, wid: int) -> None:
        pass


class _Unreducible:
    def __reduce__(self) -> Any:
        raise TypeError("cannot pickle _Unreducible")


class _FailingLaunchWorkerSet:
    """WorkerSet whose launch() always raises WorkerSerializationError."""

    def launch(self, targets: Any) -> list[Any]:
        raise WorkerSerializationError("simulated dill failure")

    def join(self, handles: Any, timeout: float) -> list[Any]:
        return []


# ---------------------------------------------------------------------------
# CRITICAL #1 — xproc DPOR mismatched predicate column sets
# ---------------------------------------------------------------------------


def test_xproc_dpor_mismatched_predicate_colsets_conflict() -> None:
    """DPOR must treat sql:t:(('id', '1'),) write and sql:t:(('code', '2'),) read as conflicting."""
    db: dict[str, int] = {"v": 0}
    observed: list[int] = [-1]

    def setup() -> None:
        db["v"] = 0
        observed[0] = -1

    def w0(proxy: Any) -> None:
        proxy.io_report("sql:t", "read")
        proxy.io_report("sql:t:(('id', '1'),)", "write")
        proxy.report_and_wait(None, 0)
        db["v"] = 1

    def w1(proxy: Any) -> None:
        proxy.io_report("sql:t", "read")
        proxy.io_report("sql:t:(('code', '2'),)", "read")
        proxy.report_and_wait(None, 0)
        observed[0] = db["v"]

    coord = DporCrossProcessCoordinator(num_workers=2, preemption_bound=None, deadlock_timeout=2.0)
    res = coord.explore(worker_set=ThreadLauncher([w0, w1]), setup=setup, invariant=lambda: observed[0] == 1)

    assert res.ok is False, (
        f"xproc DPOR missed the conflicting interleaving between id=1 and code=2 predicates: {res!r}"
    )


# ---------------------------------------------------------------------------
# CRITICAL #2 — multiline statement under # frontrun: append
# ---------------------------------------------------------------------------


def test_multiline_statement_under_marker_consumes_one_step() -> None:
    """A multiline statement under a standalone marker must consume only one step."""

    def a(state: list[Any]) -> None:
        for i in range(2):
            # fmt: off
            # frontrun: append
            state.append(  # noqa: PERF402
                i
            )
            # fmt: on

    def b(state: list[Any]) -> None:
        state.append("b")  # frontrun: append

    result = explore_marker_interleavings(
        setup=list,
        threads={
            "a": (a, ["append", "append"]),
            "b": (b, ["append"]),
        },
        invariant=lambda s: s != [0, 1, "b"],
        stop_on_first=False,
        deadlock_timeout=2.0,
        timeout=2.0,
    )
    assert result.property_holds is False, (
        f"multiline statement consumed extra marker step and missed [0, 1, 'b']: {result!r}"
    )


# ---------------------------------------------------------------------------
# CRITICAL #3 — _safe_repr must not call user-defined __repr__
# ---------------------------------------------------------------------------


def test_safe_repr_does_not_call_user_repr() -> None:
    """_safe_repr() must not invoke custom __repr__ methods with potential side effects."""
    calls: list[str] = []

    class LazyPayload:
        def __repr__(self) -> str:
            calls.append("repr_called")
            return "LazyPayload(initialized)"

    obj = LazyPayload()
    _ = _report._safe_repr(obj)
    assert calls == [], f"_safe_repr invoked user-defined __repr__: {calls!r}"


# ---------------------------------------------------------------------------
# HIGH #4 — xproc coordinators must not certify early-ending replay branches
# ---------------------------------------------------------------------------


def test_xproc_exhaustive_does_not_certify_early_replay_exit() -> None:
    """Exhaustive coordinator must not certify exhausted=True when replay ends before prefix."""
    iteration = [0]

    def setup() -> None:
        iteration[0] += 1

    def make_worker() -> Any:
        def worker(proxy: Any) -> None:
            if iteration[0] == 1:
                proxy.io_report("sql:t", "write")
                proxy.report_and_wait(None, 0)

        return worker

    coord = CrossProcessCoordinator(num_workers=2, deadlock_timeout=2.0)
    res = coord.explore(
        worker_set=ThreadLauncher([make_worker(), make_worker()]),
        setup=setup,
        invariant=lambda: True,
    )
    assert not (res.ok is True and res.exhausted is True), (
        f"exhaustive coordinator falsely certified early-ending replay branch: {res!r}"
    )


def test_xproc_dpor_does_not_certify_early_replay_exit() -> None:
    """DPOR coordinator must not certify exhausted=True when replay ends before planned steps."""
    iteration = [0]

    def setup() -> None:
        iteration[0] += 1

    def make_worker() -> Any:
        def worker(proxy: Any) -> None:
            if iteration[0] == 1:
                proxy.io_report("sql:t", "write")
                proxy.report_and_wait(None, 0)

        return worker

    coord = DporCrossProcessCoordinator(num_workers=2, preemption_bound=None, deadlock_timeout=2.0)
    res = coord.explore(
        worker_set=ThreadLauncher([make_worker(), make_worker()]),
        setup=setup,
        invariant=lambda: True,
    )
    assert not (res.ok is True and res.exhausted is True), (
        f"DPOR coordinator falsely certified early-ending replay branch: {res!r}"
    )


# ---------------------------------------------------------------------------
# HIGH #5 — reused xproc worker JSON arguments isolated per iteration
# ---------------------------------------------------------------------------


def test_xproc_reused_worker_json_args_isolated_per_iteration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutating a JSON list arg in iteration 1 of a reused subprocess must not affect iteration 2."""
    import sqlite3

    worker_mod = tmp_path / "reuse_json_worker_mod.py"
    log_file = tmp_path / "seen.jsonl"
    db_file = tmp_path / "shared.db"
    worker_mod.write_text(
        "import json, sqlite3\n"
        "from pathlib import Path\n"
        "def run_worker(stmts, log_path, db_path, wid):\n"
        "    before = list(stmts)\n"
        "    Path(log_path).open('a', encoding='utf-8').write(json.dumps([wid, before]) + '\\n')\n"
        "    if stmts:\n"
        "        sql = stmts.pop(0)\n"
        "        conn = sqlite3.connect(db_path)\n"
        "        conn.execute(sql)\n"
        "        conn.commit()\n"
        "        conn.close()\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    def setup() -> None:
        conn = sqlite3.connect(str(db_file))
        conn.execute("CREATE TABLE IF NOT EXISTS t (x INT)")
        conn.execute("DELETE FROM t")
        conn.commit()
        conn.close()

    specs = [
        Subprocess("reuse_json_worker_mod:run_worker", (["INSERT INTO t VALUES (1)"], str(log_file), str(db_file), 0)),
        Subprocess("reuse_json_worker_mod:run_worker", (["INSERT INTO t VALUES (2)"], str(log_file), str(db_file), 1)),
    ]
    launcher = SubprocessLauncher(specs, reuse=True)
    coord = DporCrossProcessCoordinator(num_workers=2, preemption_bound=None, reuse_workers=True, deadlock_timeout=5.0)
    res = coord.explore(worker_set=launcher, setup=setup, invariant=lambda: True)
    assert res.iterations >= 2, f"expected at least 2 iterations to test reuse isolation, got {res!r}"

    entries = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert entries, "worker did not record any entries"
    empty_seen = [e for e in entries if not e[1]]
    assert not empty_seen, f"reused worker saw mutated/empty JSON args across iterations: {entries!r}"


# ---------------------------------------------------------------------------
# HIGH #7 — explore_marker_interleavings timeout is inconclusive and stops
# ---------------------------------------------------------------------------


def test_explore_marker_interleavings_timeout_inconclusive_and_stops() -> None:
    """Timeout in explore_marker_interleavings must return property_holds=None and stop launching schedules."""
    blocker = threading.Event()
    done_a = threading.Event()
    done_b = threading.Event()
    setup_calls = [0]

    def setup() -> list[int]:
        setup_calls[0] += 1
        return []

    def worker_a(state: list[int]) -> None:
        try:
            state.append(1)  # frontrun: m1
            blocker.wait()
            state.append(2)  # frontrun: m2
        finally:
            done_a.set()

    def worker_b(state: list[int]) -> None:
        try:
            state.append(3)  # frontrun: m1
            state.append(4)  # frontrun: m2
        finally:
            done_b.set()

    try:
        res = explore_marker_interleavings(
            setup=setup,
            threads={
                "a": (worker_a, ["m1", "m2"]),
                "b": (worker_b, ["m1", "m2"]),
            },
            invariant=lambda _s: True,
            stop_on_first=False,
            deadlock_timeout=0.5,
            timeout=0.03,
        )
    finally:
        blocker.set()
        done_a.wait(timeout=2.0)
        done_b.wait(timeout=2.0)

    assert res.property_holds is None, f"marker timeout fabricated verdict {res.property_holds!r}: {res!r}"
    assert setup_calls[0] == 1, f"kept launching {setup_calls[0]} schedules after timed-out worker remained alive"


# ---------------------------------------------------------------------------
# HIGH #8 — aborted marker gate must not execute ungranted line
# ---------------------------------------------------------------------------


def test_aborted_marker_gate_raises_instead_of_executing_line() -> None:
    """When a marker gate aborts with a coordinator error, the gated line must not execute."""
    out: list[str] = []
    schedule = Schedule([Step("a", "go")])
    coord = ThreadCoordinator(schedule, deadlock_timeout=0.2)

    orig_wait = coord.wait_for_turn

    def aborting_wait(execution_name: str, marker_name: str, *, _reacquire_execution_lock: bool = False) -> None:
        coord.report_error(ValueError("peer failed"))
        orig_wait(execution_name, marker_name, _reacquire_execution_lock=_reacquire_execution_lock)

    coord.wait_for_turn = aborting_wait  # type: ignore[method-assign]

    def gated_body() -> None:
        # frontrun: go
        out.append("a")

    registry = MarkerRegistry()
    trace_fn = build_trace_function(coord, registry, "a", include_previous_line=True)
    errors: dict[str, BaseException] = {}
    run_traced_callable(coord, "a", gated_body, errors, trace_function=trace_fn)

    assert "a" not in out, f"aborted marker gate swallowed error and executed protected line: out={out!r}"


# ---------------------------------------------------------------------------
# HIGH #9 — _ConditionLock.acquire respects deadlock_timeout
# ---------------------------------------------------------------------------


def test_condition_lock_acquire_respects_deadlock_timeout() -> None:
    """Manual TraceExecutor must not hang indefinitely when one worker waits holding _execution_lock."""
    event = threading.Event()

    def worker_a() -> None:
        event.wait()  # frontrun: wait

    def worker_b() -> None:
        event.set()  # frontrun: signal

    schedule = Schedule([Step("a", "wait"), Step("b", "signal")])
    executor = TraceExecutor(schedule, deadlock_timeout=0.03)
    outcome: dict[str, BaseException | None] = {"err": None}

    def run_exec() -> None:
        try:
            executor.run({"a": worker_a, "b": worker_b})
        except BaseException as exc:  # noqa: BLE001
            outcome["err"] = exc

    t = threading.Thread(target=run_exec, daemon=True)
    t.start()
    t.join(timeout=0.4)
    still_hung = t.is_alive()
    event.set()
    t.join(timeout=1.0)
    for worker_thread in executor.threads:
        worker_thread.join(timeout=1.0)

    assert not still_hung, "TraceExecutor hung past deadlock_timeout because _ConditionLock.acquire waited forever"
    assert outcome["err"] is not None, "expected deadlock_timeout error"


# ---------------------------------------------------------------------------
# HIGH #11 — post-DONE non-zero child exit code must not certify ok=True
# ---------------------------------------------------------------------------


def _write_atexit_worker(tmp_path: Path) -> None:
    (tmp_path / "atexit_exit7_worker.py").write_text(
        "import atexit, os, sqlite3\n"
        "def run_worker():\n"
        "    atexit.register(os._exit, 7)\n"
        "    conn = sqlite3.connect(':memory:')\n"
        "    conn.execute('SELECT 1').fetchall()\n"
        "    conn.close()\n",
        encoding="utf-8",
    )


def test_xproc_exhaustive_post_done_nonzero_exit_not_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exhaustive coordinator must not certify ok=True when a child exits with status 7 after DONE."""
    _write_atexit_worker(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    launcher = SubprocessLauncher([Subprocess("atexit_exit7_worker:run_worker")])
    coord = CrossProcessCoordinator(num_workers=1, deadlock_timeout=5.0)
    res = coord.explore(worker_set=launcher, setup=lambda: None, invariant=lambda: True)
    assert res.ok is not True, f"exhaustive coordinator certified ok=True despite post-DONE os._exit(7): {res!r}"


def test_xproc_dpor_post_done_nonzero_exit_not_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DPOR coordinator must not certify ok=True when a child exits with status 7 after DONE."""
    _write_atexit_worker(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    launcher = SubprocessLauncher([Subprocess("atexit_exit7_worker:run_worker")])
    coord = DporCrossProcessCoordinator(num_workers=1, deadlock_timeout=5.0)
    res = coord.explore(worker_set=launcher, setup=lambda: None, invariant=lambda: True)
    assert res.ok is not True, f"DPOR coordinator certified ok=True despite post-DONE os._exit(7): {res!r}"


# ---------------------------------------------------------------------------
# HIGH #12 — failed coordinator init must not unlink preexisting socket path
# ---------------------------------------------------------------------------


def test_coordinator_cleanup_does_not_unlink_preexisting_socket(tmp_path: Path) -> None:
    """Coordinator cleanup must not unlink an unrelated pre-existing path on bind/init failure."""
    occupied = tmp_path / "occupied.sock"
    occupied.write_text("do not delete", encoding="utf-8")

    coord = CrossProcessCoordinator(num_workers=1, socket_path=str(occupied))
    with pytest.raises(OSError):
        coord.explore(worker_set=ThreadLauncher([lambda _p: None]), setup=lambda: None, invariant=lambda: True)
    assert occupied.exists(), "CrossProcessCoordinator unlinked a pre-existing path when bind() failed"

    dpor_coord = DporCrossProcessCoordinator(num_workers=1, socket_path=str(occupied), search="nonexistent-strategy")
    with pytest.raises(ValueError):
        dpor_coord.explore(worker_set=ThreadLauncher([lambda _p: None]), setup=lambda: None, invariant=lambda: True)
    assert occupied.exists(), "DporCrossProcessCoordinator unlinked a pre-existing path before bind() ran"


# ---------------------------------------------------------------------------
# MEDIUM #14 — in-flight total_timeout returns inconclusive (ok=None)
# ---------------------------------------------------------------------------


def test_xproc_dpor_inflight_total_timeout_returns_inconclusive() -> None:
    """In-flight total_timeout after one completed execution must return ok=None, not ok=True."""
    iteration = [0]

    def setup() -> None:
        iteration[0] += 1

    def make_worker() -> Any:
        def worker(proxy: Any) -> None:
            proxy.io_report("sql:t", "write")
            proxy.report_and_wait(None, 0)
            if iteration[0] >= 2:
                time.sleep(0.25)

        return worker

    coord = DporCrossProcessCoordinator(
        num_workers=2,
        preemption_bound=None,
        deadlock_timeout=1.0,
        total_timeout=0.12,
    )
    res = coord.explore(
        worker_set=ThreadLauncher([make_worker(), make_worker()]),
        setup=setup,
        invariant=lambda: True,
    )
    assert res.ok is None, f"in-flight total_timeout returned ok={res.ok!r} instead of None: {res!r}"


# ---------------------------------------------------------------------------
# MEDIUM #15 — record accesses on GRANT, not receipt/denied request
# ---------------------------------------------------------------------------


def test_xproc_exhaustive_records_accesses_in_grant_order() -> None:
    """Exhaustive coordinator must record accesses on grant order, not receipt order."""

    def make_worker() -> Any:
        def worker(proxy: Any) -> None:
            proxy.io_report("sql:t", "write")
            proxy.report_and_wait(None, 0)
            proxy.io_report("sql:t", "write")
            proxy.report_and_wait(None, 0)

        return worker

    coord = CrossProcessCoordinator(num_workers=2, deadlock_timeout=2.0)
    res = coord.explore(
        worker_set=ThreadLauncher([make_worker(), make_worker()]),
        setup=lambda: None,
        invariant=lambda: False,
    )
    assert res.failing_schedule == [0, 0, 1, 1], f"unexpected schedule {res.failing_schedule!r}"
    access_wids = [wid for wid, _, _ in res.accesses]
    assert access_wids == [0, 0, 1, 1], (
        f"accesses recorded in receipt order {access_wids!r} instead of grant order [0, 0, 1, 1]"
    )


def test_xproc_dpor_relay_does_not_publish_accesses_for_denied_request() -> None:
    """DPOR relay must not publish buffered accesses when before_sync_retry denies the grant."""
    sched = _DenyScheduler()
    accesses: list[tuple[int, str, str]] = []
    accesses_lock = threading.Lock()
    worker_errors: dict[int, str] = {}
    unclean: set[int] = set()
    client, server = socket.socketpair()
    try:
        t = threading.Thread(
            target=_relay_loop,
            args=(sched, 1, server, accesses, accesses_lock, worker_errors, unclean),
            daemon=True,
        )
        t.start()
        proto.send_msg(client, {"t": proto.ACCESS, "rid": "sql:t", "kind": "write"})
        proto.send_msg(client, {"t": proto.REPORT_AND_WAIT})
        reply = proto.recv_msg(client)
        assert reply == {"t": proto.ABORT}
        client.close()
        t.join(timeout=2.0)
    finally:
        client.close()
        server.close()

    assert accesses == [], f"denied request published unexecuted access: {accesses!r}"


# ---------------------------------------------------------------------------
# MEDIUM #16 — TraceExecutor reuse must reject or reset cleanly
# ---------------------------------------------------------------------------


def test_trace_executor_rejects_reuse_or_resets_cleanly() -> None:
    """Calling TraceExecutor.run() twice must not silently stop enforcing the schedule."""
    order: list[str] = []

    def worker_a() -> None:
        order.append("A")  # frontrun: go

    def worker_b() -> None:
        order.append("B")  # frontrun: go

    executor = TraceExecutor(Schedule([Step("B", "go"), Step("A", "go")]), deadlock_timeout=2.0)
    executor.run({"A": worker_a, "B": worker_b})
    assert order == ["B", "A"]

    order.clear()
    try:
        executor.run({"A": worker_a, "B": worker_b})
    except (RuntimeError, ValueError):
        return
    assert order == ["B", "A"], f"reused TraceExecutor silently ran unenforced order {order!r}"


# ---------------------------------------------------------------------------
# MEDIUM #18 — serialization failure must not produce property_holds=False, counterexample=None
# ---------------------------------------------------------------------------


def test_xproc_worker_serialization_error_not_counterexample_verdict() -> None:
    """Worker serialization failure must not adapt to property_holds=False with counterexample=None."""
    coord = DporCrossProcessCoordinator(num_workers=1, deadlock_timeout=2.0)
    raw = coord.explore(worker_set=_FailingLaunchWorkerSet(), setup=_Unreducible, invariant=lambda: True)
    adapted = cross_process._to_interleaving_result(raw)
    assert not (adapted.property_holds is False and adapted.counterexample is None), (
        f"serialization failure produced failure verdict without counterexample: {adapted!r}"
    )


# ---------------------------------------------------------------------------
# MEDIUM #19 — protocol.py total deadline across fragmented recv() chunks
# ---------------------------------------------------------------------------


def test_xproc_protocol_recv_msg_enforces_total_deadline() -> None:
    """accept_hello/recv_msg must enforce a total deadline instead of resetting per recv() chunk."""
    payload = b'{"t":"hello","w":0}'
    frame = struct.pack(">I", len(payload)) + payload
    client, server = socket.socketpair()
    done_sending = threading.Event()

    def drip() -> None:
        try:
            client.sendall(frame[:4])
            for i in range(4, len(frame), 4):
                time.sleep(0.03)
                client.sendall(frame[i : i + 4])
        except OSError:
            pass
        finally:
            done_sending.set()

    writer = threading.Thread(target=drip, daemon=True)
    writer.start()
    try:
        server.settimeout(0.08)
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            _ = proto.recv_msg(server)
            elapsed = time.monotonic() - t0
            pytest.fail(f"recv_msg succeeded after {elapsed:.3f}s despite 0.08s timeout on fragmented frame")
    finally:
        client.close()
        server.close()
        done_sending.wait(timeout=1.0)


# ---------------------------------------------------------------------------
# MEDIUM #21 — report cap must retain late counterexample or truncation info
# ---------------------------------------------------------------------------


def test_report_cap_retains_late_counterexample_or_truncation_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTML report must not silently drop a counterexample occurring past _MAX_RECORDED_EXECUTIONS."""
    monkeypatch.setattr(_report, "_MAX_RECORDED_EXECUTIONS", 1)
    report_file = tmp_path / "report.html"
    monkeypatch.setattr(_report, "_global_report_path", str(report_file))

    class State:
        def __init__(self) -> None:
            self.x = 0

    def w(s: State) -> None:
        s.x += 1

    res = frontrun.explore(
        setup=State,
        workers=[w, w],
        invariant=lambda s: s.x == 2,
        preemption_bound=None,
        max_executions=50,
        detect_io=False,
        reproduce_on_failure=0,
    )
    assert res.property_holds is False
    assert res.num_explored > 1, f"expected failure after exec 1 to test cap, got {res.num_explored}"

    html = report_file.read_text(encoding="utf-8")
    m = re.search(r'<script type="application/json" id="dpor-data">(.*?)</script>', html, re.DOTALL)
    assert m is not None, "could not find embedded report JSON"
    data = json.loads(m.group(1))
    has_failure = any(not ex["invariant_held"] for ex in data["executions"])
    has_truncation = bool(data.get("truncated") or data.get("omitted_executions"))
    assert has_failure or has_truncation, (
        f"report silently dropped late counterexample (exec {res.num_explored}) with no truncation metadata"
    )


# ---------------------------------------------------------------------------
# MEDIUM #23 — StepEvent.value_repr captures actual receiver instance
# ---------------------------------------------------------------------------


def test_step_event_value_repr_matches_receiver_instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """StepEvent.value_repr must capture the receiver object's attribute value, not first same-type local."""
    report_file = tmp_path / "val_report.html"
    monkeypatch.setattr(_report, "_global_report_path", str(report_file))

    class Account:
        def __init__(self, balance: int) -> None:
            self.balance = balance

    class State:
        def __init__(self) -> None:
            self.left = Account(100)
            self.right = Account(200)

    def worker(s: State) -> None:
        left = s.left
        right = s.right
        if left.balance > 0:
            right.balance += 1

    res = frontrun.explore(
        setup=State,
        workers=[worker, worker],
        invariant=lambda s: s.right.balance == 202,
        preemption_bound=None,
        max_executions=50,
        detect_io=False,
        reproduce_on_failure=0,
    )
    assert res.property_holds is False

    html = report_file.read_text(encoding="utf-8")
    m = re.search(r'<script type="application/json" id="dpor-data">(.*?)</script>', html, re.DOTALL)
    assert m is not None
    data = json.loads(m.group(1))

    wrong_values = [
        ev["value_repr"]
        for ex in data["executions"]
        for ev in ex.get("step_events", {}).values()
        if "right.balance" in ev.get("source_line", "") and ev.get("value_repr") == "100"
    ]
    assert not wrong_values, f"StepEvent misattributed left.balance (100) to right.balance: {wrong_values!r}"


# ---------------------------------------------------------------------------
# MEDIUM #24 — _report_template.html deadlock parser handles row_lock names
# ---------------------------------------------------------------------------


def test_report_template_deadlock_parser_handles_row_lock_names() -> None:
    """HTML deadlock viewer must parse row_lock names and not repeat the start thread twice."""
    wfg = WaitForGraph()
    wfg.add_holding(0, 101, kind="row_lock")
    wfg.add_waiting(1, 101, kind="row_lock")
    wfg.add_holding(1, 102, kind="row_lock")
    cycle = wfg.add_waiting(0, 102, kind="row_lock")
    assert cycle is not None
    desc = format_cycle(cycle, lock_names={101: "sql:accounts:id=1", 102: "sql:accounts:id=2"})

    template_path = Path(_report._TEMPLATE_PATH)
    template = template_path.read_text(encoding="utf-8")
    m_parse = re.search(r"function parseLockRef\(lockStr\) \{.*?\n\}", template, re.DOTALL)
    m_render = re.search(r"  _renderDeadlock\(\) \{.*?\n  \}", template, re.DOTALL)
    assert m_parse is not None and m_render is not None

    js = (
        f"const DATA = {{ thread_names: ['T0', 'T1'], executions: [{{ lock_events: [], "
        f"deadlock_cycle_description: {json.dumps(desc)} }}] }};\n"
        f"const LOCK_ID_TO_LABEL = new Map();\n"
        f"function escapeHtml(v) {{ return String(v); }}\n"
        f"{m_parse.group(0)}\n"
        f"const viewer = {{\n"
        f"  _execIdx: 0,\n"
        f"  _escapeHtml: escapeHtml,\n"
        f"  _modalStyles: () => '',\n"
        f"  shadowRoot: {{ innerHTML: '', getElementById: () => ({{ addEventListener() {{}} }}) }},\n"
        f"  _close() {{}},\n"
        f"  {m_render.group(0)}\n"
        f"}};\n"
        f"viewer._renderDeadlock();\n"
        f"console.log(viewer.shadowRoot.innerHTML);\n"
    )
    proc = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
    rendered = proc.stdout
    assert "No lock state recorded." not in rendered, f"deadlock viewer failed to parse row_lock names from {desc!r}"
    start_thread_count = rendered.count(">thread 0<")
    assert start_thread_count == 2, (
        f"expected closed cycle to render 'thread 0' twice (start and end), got {start_thread_count} in {desc!r}"
    )


# ---------------------------------------------------------------------------
# Performance — lazy marker schedule generation & deep single thread
# ---------------------------------------------------------------------------


def test_explore_marker_interleavings_is_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    """explore_marker_interleavings must not materialize all 1,680 Schedule objects before first setup()."""
    import frontrun.trace_markers as tm_mod

    orig_schedule = tm_mod.Schedule
    created_before_first_setup = [0]
    saw_first_setup = [False]

    def counting_schedule(steps: Any) -> Any:
        if not saw_first_setup[0]:
            created_before_first_setup[0] += 1
        return orig_schedule(steps)

    monkeypatch.setattr(tm_mod, "Schedule", counting_schedule)

    def setup() -> list[int]:
        saw_first_setup[0] = True
        return []

    def make_worker() -> Any:
        def w(state: list[int]) -> None:
            for _ in range(3):
                # frontrun: m
                state.append(1)  # noqa: PERF401

        return w

    explore_marker_interleavings(
        setup=setup,
        threads={
            "t1": (make_worker(), ["m", "m", "m"]),
            "t2": (make_worker(), ["m", "m", "m"]),
            "t3": (make_worker(), ["m", "m", "m"]),
        },
        invariant=lambda _s: False,
        stop_on_first=True,
        deadlock_timeout=2.0,
        timeout=2.0,
    )
    assert created_before_first_setup[0] < 10, (
        f"materialized {created_before_first_setup[0]} Schedule objects before first setup() call"
    )


def test_all_marker_schedules_handles_deep_single_thread() -> None:
    """1,100 markers in a single thread have 1 ordering and must not hit RecursionError."""
    schedules = all_marker_schedules({"t1": ["m"] * 1100})
    assert len(schedules) == 1
    assert len(schedules[0].steps) == 1100


# ---------------------------------------------------------------------------
# LOW — lost update misclassification & partial stderr-file leak
# ---------------------------------------------------------------------------


def test_trace_format_classifies_augmented_assign_as_lost_update() -> None:
    """Two s.a += 1 workers with schedule [0, 1, 1, 1, 0, 0] must classify as lost_update."""
    # Step order mirrors [0, 1, 1, 1, 0, 0] where each thread reads then writes s.a on the same line:
    # t0 read, t1 read, t1 write (same line as t1 read), t0 write.
    events = [
        _trace_format.TraceEvent(0, 0, "mod.py", 10, "w", "LOAD_ATTR", "read", "a", "State"),
        _trace_format.TraceEvent(1, 1, "mod.py", 10, "w", "LOAD_ATTR", "read", "a", "State"),
        _trace_format.TraceEvent(2, 1, "mod.py", 10, "w", "STORE_ATTR", "write", "a", "State"),
        _trace_format.TraceEvent(3, 0, "mod.py", 10, "w", "STORE_ATTR", "write", "a", "State"),
    ]
    deduped = _trace_format.deduplicate_to_source_lines(events)
    info = _trace_format.classify_conflict(deduped)
    assert info.pattern == "lost_update", f"canonical s.a += 1 race misclassified as {info.pattern!r}: {info.summary}"


def test_mp_launcher_cleans_up_partial_stderr_on_alloc_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If allocating stderr for worker 1 fails in MpLauncher, worker 0's capture file must be tracked/cleaned."""
    created: list[Path] = []
    calls = [0]

    def flaky_stderr(wid: int) -> str:
        calls[0] += 1
        if calls[0] == 2:
            raise OSError("disk full")
        p = tmp_path / f"stderr_w{wid}.log"
        p.write_bytes(b"")
        created.append(p)
        return str(p)

    monkeypatch.setattr(launch_mod, "_require_file_backed_main", lambda: None)
    monkeypatch.setattr(launch_mod, "_make_stderr_file", flaky_stderr)

    launcher = MpLauncher([lambda _s: None, lambda _s: None], state_fn=lambda: None)
    from frontrun._dpor_core.worker import WorkerTarget

    with pytest.raises(OSError, match="disk full"):
        launcher.launch(
            [
                WorkerTarget(worker_id=0, func=lambda: None, args=(str(tmp_path / "s"),)),
                WorkerTarget(worker_id=1, func=lambda: None, args=(str(tmp_path / "s"),)),
            ]
        )

    assert created, "expected first stderr file to be allocated"
    assert not created[0].exists() or str(created[0]) in launcher._stderr_files, (
        f"partial stderr file leaked (not unlinked and absent from _stderr_files): {created[0]}"
    )
