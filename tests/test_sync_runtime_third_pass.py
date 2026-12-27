"""Red regression tests from third-pass sync runtime audit (Shard 3).

Each test targets a verified defect in sync DPOR, opcode observation,
cooperative primitives, virtual clock handling, or reporting.
"""

from __future__ import annotations

import datetime
import json
import operator
import pickle
import queue
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import frontrun
import frontrun._report
from frontrun._cooperative import CooperativeCondition, CooperativeSemaphore, get_context
from frontrun._dpor_core.engine import make_dpor_engine


def _extract_report_data(html: str) -> dict[str, Any]:
    start_marker = '<script type="application/json" id="dpor-data">'
    start = html.index(start_marker) + len(start_marker)
    end = html.index("</script>", start)
    return json.loads(html[start:end])


# ---------------------------------------------------------------------------
# CRITICAL #1: Unknown receiver loses object identity
# ---------------------------------------------------------------------------


def test_unknown_receiver_detects_lost_update() -> None:
    def identity(obj: Any) -> Any:
        return obj

    def direct(s: SimpleNamespace) -> None:
        s.x += 1

    def indirect(s: SimpleNamespace) -> None:
        identity(s).x += 1

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(x=0),
        workers=[direct, indirect],
        invariant=lambda s: s.x == 2,
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected lost update, got {result}"


# ---------------------------------------------------------------------------
# CRITICAL #3: SQL row locks and Python locks collide on sync IDs
# ---------------------------------------------------------------------------


def test_row_locks_and_python_lock_do_not_collide_on_sync_ids() -> None:
    def writer(s: SimpleNamespace) -> None:
        with s.lock:
            s.x = 1

    def reader(s: SimpleNamespace) -> None:
        ctx = get_context()
        assert ctx is not None
        scheduler, thread_id = ctx
        scheduler.acquire_row_locks(thread_id, ["a", "b"])
        try:
            _ = s.x
        finally:
            scheduler.release_row_locks(thread_id)

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(lock=threading.Lock(), x=0),
        workers=[writer, reader],
        invariant=lambda s: True,
        preemption_bound=None,
        error_on_any_race=True,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected data race despite unrelated row locks, got {result}"


# ---------------------------------------------------------------------------
# CRITICAL #4: User __hash__ inside scheduler lock deadlocks and double-calls
# ---------------------------------------------------------------------------


def test_sleeping_custom_hash_in_dict_subscript_does_not_deadlock() -> None:
    script = """
import time
from types import SimpleNamespace
import frontrun

class Key:
    def __hash__(self):
        time.sleep(0)
        return 1

def setup():
    k = Key()
    return SimpleNamespace(key=k, d={k: 123}, val=None)

def worker(s):
    s.val = s.d[s.key]

result = frontrun.explore(
    setup=setup,
    workers=[worker],
    invariant=lambda s: s.val == 123,
    deadlock_timeout=0.5,
    timeout_per_run=1.0,
    reproduce_on_failure=0,
)
assert result.property_holds is True, result
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("Scheduler deadlocked when __hash__ called time.sleep(0) during dict subscript")
    assert proc.returncode == 0, f"Subprocess failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"


def test_custom_hash_not_invoked_extra_times_by_observer() -> None:
    def run_once(use_dpor: bool) -> int:
        calls = 0

        class Key:
            def __hash__(self) -> int:
                nonlocal calls
                calls += 1
                return 1

        def setup() -> SimpleNamespace:
            k = Key()
            return SimpleNamespace(key=k, d={k: 123}, val=None)

        def worker(s: SimpleNamespace) -> None:
            s.val = s.d[s.key]

        if not use_dpor:
            s = setup()
            worker(s)
            return calls

        result = frontrun.explore(
            setup=setup,
            workers=[worker],
            invariant=lambda s: s.val == 123,
            max_executions=1,
            reproduce_on_failure=0,
        )
        assert result.property_holds is True
        return calls

    native_calls = run_once(False)
    dpor_calls = run_once(True)
    assert dpor_calls == native_calls, f"__hash__ called {dpor_calls} times under DPOR vs {native_calls} natively"


# ---------------------------------------------------------------------------
# HIGH: Counting Semaphore(2) must allow concurrent critical sections
# ---------------------------------------------------------------------------


def test_semaphore_2_detects_lost_update() -> None:
    def worker(s: SimpleNamespace) -> None:
        with s.sem:
            s.x += 1

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(sem=threading.Semaphore(2), x=0),
        workers=[worker, worker],
        invariant=lambda s: s.x == 2,
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected lost update under Semaphore(2), got {result}"


# ---------------------------------------------------------------------------
# HIGH: queue.Queue FIFO ordering, empty/get_nowait probes, per-item HB
# ---------------------------------------------------------------------------


def test_queue_fifo_consumers_explore_both_orderings() -> None:
    def setup() -> SimpleNamespace:
        q: queue.Queue[int] = queue.Queue()
        q.put(1)
        q.put(2)
        return SimpleNamespace(q=q, left=None, right=None)

    def consumer_left(s: SimpleNamespace) -> None:
        s.left = s.q.get_nowait()

    def consumer_right(s: SimpleNamespace) -> None:
        s.right = s.q.get_nowait()

    result = frontrun.explore(
        setup=setup,
        workers=[consumer_left, consumer_right],
        invariant=lambda s: s.left == 1,
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected FIFO consumer interleaving where left == 2, got {result}"


def test_queue_empty_probe_races_put() -> None:
    def reader(s: SimpleNamespace) -> None:
        s.was_empty = s.q.empty()

    def writer(s: SimpleNamespace) -> None:
        s.q.put(1)

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(q=queue.Queue(), was_empty=None),
        workers=[reader, writer],
        invariant=lambda s: bool(s.was_empty),
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected q.empty() to observe False after put, got {result}"


def test_queue_get_nowait_empty_races_put() -> None:
    def reader(s: SimpleNamespace) -> None:
        try:
            s.got = s.q.get_nowait()
        except queue.Empty:
            s.got = None

    def writer(s: SimpleNamespace) -> None:
        s.q.put(1)

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(q=queue.Queue(), got=None),
        workers=[reader, writer],
        invariant=lambda s: s.got is None,
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected get_nowait() to observe item after put, got {result}"


def test_queue_multi_producer_per_item_happens_before() -> None:
    def producer_a(s: SimpleNamespace) -> None:
        s.q.put("A")

    def producer_b(s: SimpleNamespace) -> None:
        s.y = 1
        s.q.put("B")

    def consumer(s: SimpleNamespace) -> None:
        item = s.q.get()
        s.observed = (item, s.y)

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(q=queue.Queue(), y=0, observed=None),
        workers=[producer_a, producer_b, consumer],
        invariant=lambda s: s.observed != ("A", 0),
        preemption_bound=None,
        clock="virtual",
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected consumer to observe ('A', 0), got {result}"


# ---------------------------------------------------------------------------
# HIGH: Event state observations and lost wakeup under immediate clear
# ---------------------------------------------------------------------------


def test_event_wait_zero_races_set() -> None:
    def reader(s: SimpleNamespace) -> None:
        s.seen = s.event.wait(0)

    def setter(s: SimpleNamespace) -> None:
        s.event.set()

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(event=threading.Event(), seen=None),
        workers=[reader, setter],
        invariant=lambda s: not s.seen,
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected event.wait(0) to observe True after set(), got {result}"


def test_event_is_set_races_set() -> None:
    def reader(s: SimpleNamespace) -> None:
        s.seen = s.event.is_set()

    def setter(s: SimpleNamespace) -> None:
        s.event.set()

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(event=threading.Event(), seen=None),
        workers=[reader, setter],
        invariant=lambda s: not s.seen,
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected event.is_set() to observe True after set(), got {result}"


def test_event_set_then_clear_does_not_lose_parked_waiter_under_virtual_clock() -> None:
    def waiter(s: SimpleNamespace) -> None:
        s.seen = s.event.wait(10.0)

    def signaler(s: SimpleNamespace) -> None:
        time.sleep(1.0)
        s.event.set()
        s.event.clear()

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(event=threading.Event(), seen=False),
        workers=[waiter, signaler],
        invariant=lambda s: s.seen,
        clock="virtual",
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is True, f"Parked waiter lost wakeup on set(); clear(), got {result}"


# ---------------------------------------------------------------------------
# HIGH: Lock.locked() invisible to DPOR
# ---------------------------------------------------------------------------


def test_lock_locked_races_release() -> None:
    def setup() -> SimpleNamespace:
        lock = threading.Lock()
        lock.acquire()
        return SimpleNamespace(lock=lock, was_locked=None)

    def observer(s: SimpleNamespace) -> None:
        s.was_locked = s.lock.locked()

    def releaser(s: SimpleNamespace) -> None:
        s.lock.release()

    result = frontrun.explore(
        setup=setup,
        workers=[observer, releaser],
        invariant=lambda s: bool(s.was_locked),
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected Lock.locked() to observe False after release(), got {result}"


# ---------------------------------------------------------------------------
# HIGH: Mutable args to C methods, unbound builtin methods, operator.setitem
# ---------------------------------------------------------------------------


def test_dict_update_tracks_mutable_source_arg() -> None:
    def copier(s: SimpleNamespace) -> None:
        s.b.update(s.a)

    def mutator(s: SimpleNamespace) -> None:
        s.a["x"] = 1

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(a={}, b={}),
        workers=[copier, mutator],
        invariant=lambda s: not s.b,
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected dict.update to observe concurrent write to arg, got {result}"


def test_list_extend_tracks_mutable_source_arg() -> None:
    def copier(s: SimpleNamespace) -> None:
        s.b.extend(s.a)

    def mutator(s: SimpleNamespace) -> None:
        s.a[0] = 1

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(a=[0], b=[]),
        workers=[copier, mutator],
        invariant=lambda s: s.b == [0],
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected list.extend to observe concurrent write to arg, got {result}"


def test_unbound_builtin_method_is_tracked() -> None:
    def reader(s: SimpleNamespace) -> None:
        s.v = len(s.a)

    def writer(s: SimpleNamespace) -> None:
        list.append(s.a, 1)

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(a=[], v=None),
        workers=[reader, writer],
        invariant=lambda s: s.v == 0,
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected list.append(s.a, 1) to conflict with len(s.a), got {result}"


def test_operator_setitem_conflicts_with_dict_get() -> None:
    def reader(s: SimpleNamespace) -> None:
        s.v = s.d.get("x", 0)

    def writer(s: SimpleNamespace) -> None:
        operator.setitem(s.d, "x", 1)

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(d={}, v=None),
        workers=[reader, writer],
        invariant=lambda s: s.v == 0,
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected operator.setitem to conflict with dict.get, got {result}"


# ---------------------------------------------------------------------------
# HIGH: Class attribute read and explicit __dict__ tracking
# ---------------------------------------------------------------------------


def test_class_attribute_read_conflicts_with_class_write() -> None:
    def setup() -> Any:
        class Box:
            x = 0

        return Box()

    def reader(s: Any) -> None:
        s.seen = s.x

    def writer(s: Any) -> None:
        s.__class__.x = 1

    result = frontrun.explore(
        setup=setup,
        workers=[reader, writer],
        invariant=lambda s: s.seen == 0,
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected s.x read to conflict with s.__class__.x write, got {result}"


def test_dunder_dict_read_conflicts_with_setattr() -> None:
    def reader(s: SimpleNamespace) -> None:
        s.seen = s.__dict__["x"]

    def writer(s: SimpleNamespace) -> None:
        setattr(s, "x", 0)  # noqa: B010

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(x=1, seen=None),
        workers=[reader, writer],
        invariant=lambda s: s.seen == 1,
        preemption_bound=None,
        track_dunder_dict_accesses=True,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected __dict__['x'] read to conflict with setattr, got {result}"


def test_dunder_dict_read_conflicts_with_delattr() -> None:
    def reader(s: SimpleNamespace) -> None:
        try:
            s.seen = s.__dict__["x"]
        except KeyError:
            s.seen = None

    def writer(s: SimpleNamespace) -> None:
        del s.x

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(x=1, seen=None),
        workers=[reader, writer],
        invariant=lambda s: s.seen == 1,
        preemption_bound=None,
        track_dunder_dict_accesses=True,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Expected __dict__['x'] read to conflict with del s.x, got {result}"


# ---------------------------------------------------------------------------
# HIGH: Default CooperativeCondition() must be reentrant
# ---------------------------------------------------------------------------


def test_default_cooperative_condition_is_reentrant() -> None:
    cv = CooperativeCondition()
    with cv:
        acquired = cv.acquire(False)
        if acquired:
            cv.release()
    assert acquired is True, "Default CooperativeCondition() must use a reentrant lock"


# ---------------------------------------------------------------------------
# HIGH: Real-clock producer/consumer queue must not exhaust branch budget
# ---------------------------------------------------------------------------


def test_real_clock_producer_consumer_completes_without_truncation() -> None:
    def consumer(s: SimpleNamespace) -> None:
        s.val = s.q.get()

    def producer(s: SimpleNamespace) -> None:
        s.q.put(42)

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(q=queue.Queue(), val=None),
        workers=[consumer, producer],
        invariant=lambda s: s.val == 42,
        clock="real",
        max_branches=500,
        deadlock_timeout=1.0,
        timeout_per_run=2.0,
        reproduce_on_failure=0,
    )
    assert result.property_holds is True, f"Producer/consumer exhausted branches or failed: {result}"


# ---------------------------------------------------------------------------
# HIGH: Bytecode-strategy invariant sleeps against virtual clock
# ---------------------------------------------------------------------------


def test_bytecode_strategy_invariant_sleep_advances_virtual_clock() -> None:
    def invariant(s: SimpleNamespace) -> bool:
        t0 = time.monotonic()
        time.sleep(0.04)
        elapsed = time.monotonic() - t0
        return elapsed < 0.02

    result = frontrun.explore(
        strategy="random",
        setup=lambda: SimpleNamespace(x=0),
        workers=[lambda s: None],
        invariant=invariant,
        clock="virtual",
        max_attempts=1,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, (
        f"Expected invariant time.sleep(0.04) to advance virtual clock by 0.04s, got {result}"
    )


# ---------------------------------------------------------------------------
# MEDIUM: Negative semaphore timeout returns False immediately
# ---------------------------------------------------------------------------


def test_negative_semaphore_timeout_returns_false_immediately() -> None:
    sem = CooperativeSemaphore(0)
    t0 = time.monotonic()
    assert sem.acquire(timeout=-1) is False
    assert time.monotonic() - t0 < 0.2

    def worker(s: SimpleNamespace) -> None:
        s.acquired = s.sem.acquire(timeout=-1)

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(sem=threading.Semaphore(0), acquired=None),
        workers=[worker],
        invariant=lambda s: s.acquired is False,
        clock="virtual",
        deadlock_timeout=0.5,
        timeout_per_run=1.0,
        reproduce_on_failure=0,
    )
    assert result.property_holds is True, f"Negative semaphore timeout hung or deadlocked: {result}"


# ---------------------------------------------------------------------------
# MEDIUM: pickle.dumps(datetime.datetime(...)) under virtual clock
# ---------------------------------------------------------------------------


def test_pickle_datetime_succeeds_under_virtual_clock() -> None:
    def worker(s: SimpleNamespace) -> None:
        s.data = pickle.dumps(datetime.datetime(2020, 1, 1))

    result = frontrun.explore(
        setup=lambda: SimpleNamespace(data=None),
        workers=[worker],
        invariant=lambda s: isinstance(s.data, bytes) and len(s.data) > 0,
        clock="virtual",
        reproduce_on_failure=0,
    )
    assert result.property_holds is True, f"pickle.dumps(datetime) failed under virtual clock: {result}"


# ---------------------------------------------------------------------------
# MEDIUM: Cancelled CooperativeCondition tickets do not accumulate unboundedly
# ---------------------------------------------------------------------------


def test_cancelled_condition_tickets_do_not_accumulate_when_no_waiters() -> None:
    cv = CooperativeCondition()
    for _ in range(1000):
        with cv:
            cv.wait(0)
    assert len(cv._cancelled) < 100, f"Cancelled tickets leaked: {len(cv._cancelled)}"


# ---------------------------------------------------------------------------
# MEDIUM: Truncated execution in HTML report is not marked invariant_held=True
# ---------------------------------------------------------------------------


def test_truncated_execution_report_not_marked_passing(tmp_path: Any) -> None:
    report_path = str(tmp_path / "truncated_report.html")
    prev = frontrun._report._global_report_path
    frontrun._report._global_report_path = report_path
    try:

        def worker(s: SimpleNamespace) -> None:
            s.x += 1
            s.x += 1
            s.x += 1

        result = frontrun.explore(
            setup=lambda: SimpleNamespace(x=0),
            workers=[worker, worker],
            invariant=lambda s: s.x == 6,
            max_branches=1,
            reproduce_on_failure=0,
        )
    finally:
        frontrun._report._global_report_path = prev

    assert result.property_holds is None
    with open(report_path, encoding="utf-8") as f:
        data = _extract_report_data(f.read())
    assert data["executions"], "Expected truncated execution to be recorded"
    exec_rec = data["executions"][0]
    assert exec_rec.get("invariant_held") is not True or exec_rec.get("was_truncated") is True, (
        f"Truncated execution recorded as passing: {exec_rec}"
    )


# ---------------------------------------------------------------------------
# MEDIUM: PyExecution exposes schedule_len without copying schedule_trace
# ---------------------------------------------------------------------------


def test_py_execution_exposes_schedule_len() -> None:
    engine = make_dpor_engine(
        num_threads=2,
        preemption_bound=None,
        max_branches=100,
        max_executions=10,
    )
    execution = engine.begin_execution()
    assert hasattr(execution, "schedule_len"), "PyExecution should expose schedule_len"
    assert execution.schedule_len == 0
    chosen = engine.schedule(execution)
    assert chosen is not None
    assert execution.schedule_len == 1
    assert execution.schedule_len == len(execution.schedule_trace)
