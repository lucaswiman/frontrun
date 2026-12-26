"""Regression tests for sync DPOR soundness, opcode observer, cooperative primitives, and certificate invariants."""

from __future__ import annotations

import collections
import queue
import threading
import time
from typing import Any

import pytest

import frontrun
from frontrun._certificate import PassEvidence, certify_pass
from frontrun._cooperative import CooperativeLock, patch_locks, unpatch_locks
from frontrun._dpor_core.concurrency import ReplayEngine, ReplayExecution
from frontrun._dpor_core.row_locks import RowLockRegistry
from frontrun._dpor_core.utils import make_deadline
from frontrun._opcode_observer import StableObjectIds, _safe_getattr
from frontrun._real_threading import condition as real_condition
from frontrun._real_threading import lock as real_lock
from frontrun._virtual_clock import VirtualClock, clock_scope, real_monotonic
from frontrun.common import InterleavingResult

# ---------------------------------------------------------------------------
# C1: __slots__ and namedtuple support
# ---------------------------------------------------------------------------


class _SlottedInner:
    __slots__ = ("count",)

    def __init__(self) -> None:
        self.count = 0


class _SlottedState:
    __slots__ = ("inner",)

    def __init__(self) -> None:
        self.inner = _SlottedInner()


_NamedState = collections.namedtuple("_NamedState", ["box"])


class _Box:
    def __init__(self) -> None:
        self.count = 0


class TestSlotsAndNamedtuple:
    def test_safe_getattr_reads_slots_and_namedtuple(self) -> None:
        st = _SlottedState()
        assert _safe_getattr(st, "inner") is st.inner
        assert _safe_getattr(st.inner, "count") == 0

        nt = _NamedState(box=_Box())
        assert _safe_getattr(nt, "box") is nt.box

    def test_stable_ids_preregisters_slotted_children(self) -> None:
        st = _SlottedState()
        sids = StableObjectIds()
        sids.pre_register(st)
        assert sids.is_preregistered(st)
        assert sids.is_preregistered(st.inner)

    def test_dpor_detects_race_through_slotted_attribute(self) -> None:
        def worker(s: _SlottedState) -> None:
            v = s.inner.count
            s.inner.count = v + 1

        res = frontrun.explore(
            setup=_SlottedState,
            workers=[worker, worker],
            invariant=lambda s: s.inner.count == 2,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False

    def test_dpor_detects_race_through_namedtuple_attribute(self) -> None:
        def worker(s: Any) -> None:
            v = s.box.count
            s.box.count = v + 1

        res = frontrun.explore(
            setup=lambda: _NamedState(box=_Box()),
            workers=[worker, worker],
            invariant=lambda s: s.box.count == 2,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False


# ---------------------------------------------------------------------------
# C2: Missing shared-memory opcodes
# ---------------------------------------------------------------------------


class TestMissingOpcodes:
    def test_contains_op_check_then_act_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.seen: dict[str, int] = {}
                self.winners = 0

        def worker(s: State) -> None:
            d = s.seen
            if "job" not in d:
                d["job"] = 1
                s.winners += 1

        res = frontrun.explore(
            setup=State,
            workers=[worker, worker],
            invariant=lambda s: s.winners == 1,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False

    def test_to_bool_on_container_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.data: dict[str, int] = {}
                self.claimed = 0

        def worker(s: State) -> None:
            d = s.data
            if not d:
                d["owner"] = 1
                s.claimed += 1

        res = frontrun.explore(
            setup=State,
            workers=[worker, worker],
            invariant=lambda s: s.claimed == 1,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False

    def test_unpack_sequence_torn_read_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.pair = [0, 0]
                self.observed: tuple[int, int] | None = None

        def writer(s: State) -> None:
            p = s.pair
            p[0] = 1
            p[1] = 1

        def reader(s: State) -> None:
            p = s.pair
            a, b = p
            s.observed = (a, b)

        res = frontrun.explore(
            setup=State,
            workers=[writer, reader],
            invariant=lambda s: s.observed in ((0, 0), (1, 1)),
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False

    def test_inplace_list_iadd_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.items: list[int] = []
                self.observed_len = 0

        def writer(s: State) -> None:
            items = s.items
            items += [1]
            items += [2]

        def reader(s: State) -> None:
            items = s.items
            s.observed_len = len(items)

        res = frontrun.explore(
            setup=State,
            workers=[writer, reader],
            invariant=lambda s: s.observed_len in (0, 2),
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False

    def test_dict_update_starstar_torn_snapshot_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.data = {"a": 0, "b": 0}
                self.snap: dict[str, int] = {}

        def writer(s: State) -> None:
            d = s.data
            d["a"] = 1
            d["b"] = 1

        def reader(s: State) -> None:
            d = s.data
            s.snap = {**d}

        res = frontrun.explore(
            setup=State,
            workers=[writer, reader],
            invariant=lambda s: s.snap["a"] == s.snap["b"],
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False


# ---------------------------------------------------------------------------
# C3: BINARY_SUBSCR / BINARY_OP[] value propagation & unknown-object fail-closed
# ---------------------------------------------------------------------------


def _get_box(s: Any) -> _Box:
    return s.box


class TestSubscriptPropagationAndFailClosed:
    def test_chained_subscript_then_attribute_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.buckets = [_Box()]

        def worker(s: State) -> None:
            v = s.buckets[0].count
            s.buckets[0].count = v + 1

        res = frontrun.explore(
            setup=State,
            workers=[worker, worker],
            invariant=lambda s: s.buckets[0].count == 2,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False

    def test_chained_call_return_attribute_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.box = _Box()

        def worker(s: State) -> None:
            v = _get_box(s).count
            _get_box(s).count = v + 1

        res = frontrun.explore(
            setup=State,
            workers=[worker, worker],
            invariant=lambda s: s.box.count == 2,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False


# ---------------------------------------------------------------------------
# C4: Distinct closures sharing a nonlocal cell
# ---------------------------------------------------------------------------


class TestDistinctClosuresNonlocal:
    def test_two_distinct_closures_sharing_nonlocal_race(self) -> None:
        def setup() -> dict[str, Any]:
            count = 0

            def inc_a(_s: Any) -> None:
                nonlocal count
                tmp = count
                count = tmp + 1

            def inc_b(_s: Any) -> None:
                nonlocal count
                tmp = count
                count = tmp + 1

            return {"a": inc_a, "b": inc_b, "get": lambda: count}

        res = frontrun.explore(
            setup=setup,
            workers=[lambda s: s["a"](s), lambda s: s["b"](s)],
            invariant=lambda s: s["get"]() == 2,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False


# ---------------------------------------------------------------------------
# C5: CALL / CALL_KW / CALL_FUNCTION_EX / dict view iteration
# ---------------------------------------------------------------------------


class TestCallOpcodeFixes:
    def test_call_function_ex_dict_update_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.d: dict[str, int] = {"a": 0, "b": 0}
                self.snap: tuple[int, int] = (0, 0)

        def writer(s: State) -> None:
            d = s.d
            args: tuple[Any, ...] = ()
            kw1 = {"a": 1}
            kw2 = {"b": 1}
            d.update(*args, **kw1)
            d.update(*args, **kw2)

        def reader(s: State) -> None:
            d = s.d
            s.snap = (d["a"], d["b"])

        res = frontrun.explore(
            setup=State,
            workers=[writer, reader],
            invariant=lambda s: s.snap[0] == s.snap[1],
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False

    def test_setattr_with_type_constructor_arg_not_misidentified(self) -> None:
        class State:
            def __init__(self) -> None:
                self.fn: Any = tuple
                self.seen: list[Any] = []

        def writer(s: State) -> None:
            setattr(s, "fn", list)  # noqa: B010

        def reader(s: State) -> None:
            s.seen.append(getattr(s, "fn"))  # noqa: B009

        observed: set[Any] = set()

        def inv(s: State) -> bool:
            observed.add(s.seen[0])
            return True

        res = frontrun.explore(
            setup=State,
            workers=[writer, reader],
            invariant=inv,
            stop_on_first=False,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is True
        assert observed == {tuple, list}

    def test_dict_items_mid_iteration_race(self) -> None:
        class MidLoopState:
            def __init__(self) -> None:
                self.d = {"a": 0, "b": 0}
                self.mid_seen = False

        def writer(s: MidLoopState) -> None:
            d = s.d
            d["b"] = 1

        def reader(s: MidLoopState) -> None:
            d = s.d
            for k, v in d.items():
                if k == "a" and d["b"] == 1:
                    return  # writer already ran before loop started
                if k == "b" and v == 1:
                    s.mid_seen = True

        res = frontrun.explore(
            setup=MidLoopState,
            workers=[writer, reader],
            invariant=lambda s: not s.mid_seen,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False


# ---------------------------------------------------------------------------
# C6: STORE_SLICE conflict, negative list index, numeric/bool key aliasing
# ---------------------------------------------------------------------------


class TestSubscriptKeySoundness:
    def test_store_slice_conflicts_with_store_subscr(self) -> None:
        class State:
            def __init__(self) -> None:
                self.buf = [0, 0, 0]

        def slice_writer(s: State) -> None:
            b = s.buf
            b[0:2] = [1, 1]

        def elem_writer(s: State) -> None:
            b = s.buf
            b[1] = 2

        observed: set[tuple[int, ...]] = set()

        def inv(s: State) -> bool:
            observed.add(tuple(s.buf))
            return True

        res = frontrun.explore(
            setup=State,
            workers=[slice_writer, elem_writer],
            invariant=inv,
            stop_on_first=False,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is True
        assert observed == {(1, 2, 0), (1, 1, 0)}

    def test_negative_list_index_conflicts_with_positive_index(self) -> None:
        class State:
            def __init__(self) -> None:
                self.buf = [0, 0]

        def pos_writer(s: State) -> None:
            b = s.buf
            b[1] = 10

        def neg_writer(s: State) -> None:
            b = s.buf
            b[-1] = 20

        observed: set[int] = set()

        def inv(s: State) -> bool:
            observed.add(s.buf[1])
            return True

        res = frontrun.explore(
            setup=State,
            workers=[pos_writer, neg_writer],
            invariant=inv,
            stop_on_first=False,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is True
        assert observed == {10, 20}

    def test_bool_and_int_dict_keys_conflict(self) -> None:
        class State:
            def __init__(self) -> None:
                self.d: dict[Any, str] = {}

        def int_writer(s: State) -> None:
            d = s.d
            d[1] = "int"

        def bool_writer(s: State) -> None:
            d = s.d
            d[True] = "bool"

        observed: set[str] = set()

        def inv(s: State) -> bool:
            observed.add(s.d[1])
            return True

        res = frontrun.explore(
            setup=State,
            workers=[int_writer, bool_writer],
            invariant=inv,
            stop_on_first=False,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is True
        assert observed == {"int", "bool"}


# ---------------------------------------------------------------------------
# C7: Caught exception unwinds ShadowStack cleanly
# ---------------------------------------------------------------------------


class TestExceptionShadowStackUnwind:
    def test_caught_exception_inside_loop_preserves_iterator_shadow_stack(self) -> None:
        class State:
            def __init__(self) -> None:
                self.items = [0, 0]
                self.lookup: dict[str, int] = {}
                self.mid_seen = False

        def writer(s: State) -> None:
            items = s.items
            items[1] = 1

        def reader(s: State) -> None:
            items = s.items
            for idx, x in enumerate(items):
                if idx == 0:
                    if items[1] == 1:
                        return  # writer ran before loop
                    try:
                        _ = (1, 2, 3, s.lookup["missing"])
                    except KeyError:
                        pass
                elif x == 1:
                    s.mid_seen = True

        res = frontrun.explore(
            setup=State,
            workers=[writer, reader],
            invariant=lambda s: not s.mid_seen,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False


# ---------------------------------------------------------------------------
# C8: Thread-local bypass in _real_threading (zero lock leaks under concurrency)
# ---------------------------------------------------------------------------


class TestRealThreadingNoGlobalLeak:
    def test_with_real_threading_primitives_is_thread_local(self) -> None:
        from frontrun._real_threading import _with_real_threading_primitives

        patch_locks()
        try:
            entered = threading.Event()
            release = threading.Event()
            other_lock_type: list[type] = []

            def holder() -> None:
                with _with_real_threading_primitives():
                    entered.set()
                    release.wait(timeout=2.0)

            t = threading.Thread(target=holder)
            t.start()
            try:
                assert entered.wait(timeout=2.0)
                lk = threading.Lock()
                other_lock_type.append(type(lk))
            finally:
                release.set()
                t.join(timeout=2.0)

            assert other_lock_type == [CooperativeLock], (
                f"Another thread saw non-cooperative lock {other_lock_type[0]} while peer was inside "
                "_with_real_threading_primitives()"
            )
        finally:
            unpatch_locks()


# ---------------------------------------------------------------------------
# C10: DporScheduler.acquire_row_locks handles spurious condition wakeups
# ---------------------------------------------------------------------------


class TestRowLockSpuriousWakeup:
    def test_spurious_notify_all_does_not_unblock_row_lock_waiter(self) -> None:
        from frontrun.dpor import DporScheduler

        class TrackingExecution(ReplayExecution):
            def __init__(self) -> None:
                self.unblock_calls: list[int] = []

            def unblock_thread(self, thread_id: int) -> None:
                self.unblock_calls.append(thread_id)

        class Host:
            def __init__(self) -> None:
                self.deadlock_timeout = 2.0
                self._lock = real_lock()
                self._condition = real_condition(self._lock)
                self._engine_lock = real_lock()
                self.engine = ReplayEngine()
                self.execution = TrackingExecution()
                self._finished = False
                self._error: Exception | None = None
                self._current_thread: int | None = 0
                self._row_lock_registry = RowLockRegistry()
                self._active_row_locks = self._row_lock_registry._active_row_locks
                self._thread_row_locks = self._row_lock_registry._task_row_locks
                self._row_lock_ids = self._row_lock_registry._row_lock_ids
                self._row_lock_blocked: dict[int, int] = {}
                self._row_lock_redirected = False
                self._active_sync_thread: int | None = None
                self._next_thread_after_sync: int | None = None

            acquire_row_locks = DporScheduler.acquire_row_locks
            release_row_locks = DporScheduler.release_row_locks
            _release_row_locks_unlocked = DporScheduler._release_row_locks_unlocked
            _row_lock_int_id = DporScheduler._row_lock_int_id
            _engine_block_thread = DporScheduler._engine_block_thread
            _engine_unblock_thread = DporScheduler._engine_unblock_thread

            def _wait_for_row_lock_turn_unlocked(self, _thread_id: int) -> bool:
                return True

        host = Host()
        host.acquire_row_locks(0, ["sql:users:1"])

        done = threading.Event()

        def waiter() -> None:
            host.acquire_row_locks(1, ["sql:users:1"])
            done.set()

        t = threading.Thread(target=waiter, daemon=True)
        t.start()
        try:
            deadline = real_monotonic() + 1.0
            while 1 not in host._row_lock_blocked and real_monotonic() < deadline:
                time.sleep(0.005)
            assert 1 in host._row_lock_blocked

            # Send spurious notifications while thread 0 still holds the row lock.
            for _ in range(5):
                with host._condition:
                    host._condition.notify_all()
                time.sleep(0.01)

            assert host.execution.unblock_calls == [], (
                f"Spurious notify_all prematurely unblocked row-lock waiter: {host.execution.unblock_calls}"
            )
            assert 1 in host._row_lock_blocked
        finally:
            host.release_row_locks(0)
            t.join(timeout=2.0)
        assert done.is_set()


# ---------------------------------------------------------------------------
# C11: max_branches truncation aborts promptly and reports inconclusive
# ---------------------------------------------------------------------------


class TestMaxBranchesTruncation:
    def test_max_branches_truncation_does_not_timeout_and_is_inconclusive(self) -> None:
        class State:
            def __init__(self) -> None:
                self.a = 0
                self.b = 0
                self.c = 0

        def worker(s: State) -> None:
            s.a = s.a + 1
            s.b = s.b + 1
            s.c = s.c + 1

        t0 = real_monotonic()
        res = frontrun.explore(
            setup=State,
            workers=[worker, worker],
            invariant=lambda s: True,
            max_branches=2,
            max_executions=10,
            deadlock_timeout=3.0,
            timeout_per_run=3.0,
            detect_io=False,
            reproduce_on_failure=0,
        )
        elapsed = real_monotonic() - t0
        assert elapsed < 2.0, f"max_branches truncation waited {elapsed:.2f}s (likely hit deadlock_timeout)"
        assert res.property_holds is None
        assert res.exhausted is False
        assert res.inconclusive_reason is not None
        assert "max_branches" in res.inconclusive_reason


# ---------------------------------------------------------------------------
# C12: CooperativeEvent & CooperativeQueue happens-before under error_on_any_race
# ---------------------------------------------------------------------------


class TestCooperativeHappensBefore:
    def test_event_set_to_fast_wait_has_no_false_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.data = 0
                self.ready = threading.Event()
                self.observed = 0

        def producer(s: State) -> None:
            s.data = 42
            s.ready.set()

        def consumer(s: State) -> None:
            s.ready.wait()
            s.observed = s.data

        res = frontrun.explore(
            setup=State,
            workers=[producer, consumer],
            invariant=lambda s: s.observed == 42,
            error_on_any_race=True,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is True, f"False race on Event HB: {res.explanation}"

    def test_queue_put_to_get_has_no_false_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.data = 0
                self.q: queue.Queue[int] = queue.Queue()
                self.observed = 0

        def producer(s: State) -> None:
            s.data = 99
            s.q.put(1)

        def consumer(s: State) -> None:
            s.q.get()
            s.observed = s.data

        res = frontrun.explore(
            setup=State,
            workers=[producer, consumer],
            invariant=lambda s: s.observed == 99,
            error_on_any_race=True,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert res.property_holds is True, f"False race on Queue HB: {res.explanation}"


# ---------------------------------------------------------------------------
# C13 & C14: Certificate exhaustion demotion, virtual-clock make_deadline, replay edge cases
# ---------------------------------------------------------------------------


class TestCertificateAndRuntimeHelpers:
    def test_inconclusive_demotes_exhausted_true_to_false(self) -> None:
        res = certify_pass(
            evidence=PassEvidence(
                executions=2,
                workers_executed=[True, True],
                degradation_events=["execution truncated"],
                exhausted_claim=True,
            ),
            result=InterleavingResult(property_holds=None, num_explored=2),
        )
        assert res.property_holds is None
        assert res.exhausted is False

    def test_make_deadline_uses_real_monotonic_under_virtual_clock(self) -> None:
        vc = VirtualClock()
        with clock_scope(vc):
            before = real_monotonic()
            deadline = make_deadline(1.0)
            after = real_monotonic()
        assert deadline is not None
        assert before + 1.0 <= deadline <= after + 1.0

    def test_reproduce_zero_or_negative_does_not_disable_preload_pipe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from frontrun._dpor_runtime.replay import _reproduce_dpor_counterexample

        calls: list[int] = []
        monkeypatch.setattr("frontrun._preload_io._set_preload_pipe_fd", calls.append)

        assert _reproduce_dpor_counterexample(
            schedule_list=[0],
            setup=object,
            threads=[lambda _s: None],
            timeout_per_run=1.0,
            deadlock_timeout=1.0,
            reproduce_on_failure=0,
            lock_timeout=None,
        ) == (0, 0)
        assert _reproduce_dpor_counterexample(
            schedule_list=[0],
            setup=object,
            threads=[lambda _s: None],
            timeout_per_run=1.0,
            deadlock_timeout=1.0,
            reproduce_on_failure=-3,
            lock_timeout=None,
        ) == (0, 0)
        assert calls == []
