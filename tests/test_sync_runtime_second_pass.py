"""Second-pass regression tests for sync opcode observer, cooperative primitives, and sync DPOR runtime."""

from __future__ import annotations

import collections
import threading
import types
from typing import Any

import pytest

import frontrun
from frontrun import _cooperative as coop
from frontrun import _real_threading as rt
from frontrun import _tracing as tracing
from frontrun._deadlock import SchedulerAbort
from frontrun._dpor_core.clock_port import VirtualClockPort
from frontrun._dpor_runtime.scheduler import DporScheduler, _IOAnchoredReplayScheduler
from frontrun._opcode_observer import StableObjectIds, _safe_getattr

# ---------------------------------------------------------------------------
# CRITICAL #1-#4: Live-verified false passes in _opcode_observer.py
# ---------------------------------------------------------------------------


class TestOpcodeObserverSecondPassCritical:
    def test_computed_dict_subscript_key_write_write_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.d: dict[str, int] = {"a": 0}

        def w1(s: State) -> None:
            s.d[str("a")] = 1  # noqa: UP018

        def w2(s: State) -> None:
            s.d["a"] = 2

        res = frontrun.explore(
            setup=State,
            workers=[w1, w2],
            invariant=lambda s: s.d["a"] == 2,
            detect_io=False,
            preemption_bound=None,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False

    def test_computed_list_subscript_key_write_write_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.lst: list[int] = [0]

        def w1(s: State) -> None:
            s.lst[int(0)] = 1  # noqa: UP018

        def w2(s: State) -> None:
            s.lst[0] = 2

        res = frontrun.explore(
            setup=State,
            workers=[w1, w2],
            invariant=lambda s: s.lst[0] == 2,
            detect_io=False,
            preemption_bound=None,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False

    def test_call_function_ex_setattr_star_args_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.x = 0

        def w1(s: State) -> None:
            args = (s, "x", 1)
            setattr(*args)  # noqa: B010

        def w2(s: State) -> None:
            s.x = 2

        res = frontrun.explore(
            setup=State,
            workers=[w1, w2],
            invariant=lambda s: s.x == 2,
            detect_io=False,
            preemption_bound=None,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False

    def test_setattr_computed_attr_name_race(self) -> None:
        class State:
            def __init__(self) -> None:
                self.x = 0

        def w1(s: State) -> None:
            k = "x"
            setattr(s, k + "", 1)  # noqa: B010

        def w2(s: State) -> None:
            s.x = 2

        res = frontrun.explore(
            setup=State,
            workers=[w1, w2],
            invariant=lambda s: s.x == 2,
            detect_io=False,
            preemption_bound=None,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False

    def test_setattr_on_module_type_race(self) -> None:
        def setup() -> types.ModuleType:
            m = types.ModuleType("dyn_mod")
            m.x = 0  # type: ignore[attr-defined]
            return m

        def w1(m: types.ModuleType) -> None:
            setattr(m, "x", 1)  # noqa: B010

        def w2(m: types.ModuleType) -> None:
            m.x = 2  # type: ignore[attr-defined]

        res = frontrun.explore(
            setup=setup,
            workers=[w1, w2],
            invariant=lambda m: m.x == 2,  # type: ignore[attr-defined]
            detect_io=False,
            preemption_bound=None,
            reproduce_on_failure=0,
        )
        assert res.property_holds is False


# ---------------------------------------------------------------------------
# HIGH #19-#24: Cooperative primitives & _safe_getattr
# ---------------------------------------------------------------------------


class _AbortSchedulerStub:
    def __init__(self) -> None:
        self._error: BaseException | None = RuntimeError("aborted")
        self._finished = False

    def before_sync_retry(self, _tid: int) -> bool:
        return False

    def after_sync_retry(self, _tid: int) -> None:
        pass

    def wait_for_turn(self, _tid: int) -> None:
        raise SchedulerAbort("scheduler aborted")


class TestCooperativeSecondPassHigh:
    def test_cooperative_lock_acquire_raises_scheduler_abort_on_error(self) -> None:
        lk = coop.CooperativeLock()
        assert lk._lock.acquire(blocking=False)
        sched = _AbortSchedulerStub()
        coop.set_context(sched, 0)  # type: ignore[arg-type]
        try:
            with pytest.raises(SchedulerAbort):
                with lk:
                    pytest.fail("must not enter with-body when scheduler aborted")
            # The other holder's physical lock must still be locked!
            assert lk._lock.locked()
        finally:
            coop.clear_context()
            if lk._lock.locked():
                lk._lock.release()

    def test_cooperative_rlock_acquire_raises_scheduler_abort_on_error(self) -> None:
        rlk = coop.CooperativeRLock()
        holder_acquired = threading.Event()
        release_holder = threading.Event()

        def hold() -> None:
            rlk._lock.acquire()
            holder_acquired.set()
            release_holder.wait(5.0)
            rlk._lock.release()

        t = threading.Thread(target=hold)
        t.start()
        holder_acquired.wait(5.0)
        sched = _AbortSchedulerStub()
        coop.set_context(sched, 0)  # type: ignore[arg-type]
        try:
            with pytest.raises(SchedulerAbort):
                with rlk:
                    pytest.fail("must not enter with-body when scheduler aborted")
        finally:
            coop.clear_context()
            release_holder.set()
            t.join(timeout=5.0)

    def test_cooperative_semaphore_respects_in_dpor_machinery(self) -> None:
        events: list[str] = []
        sem = coop.CooperativeSemaphore(1)
        prev_reporter = coop.get_sync_reporter()
        coop.set_sync_reporter(lambda _obj, ev: events.append(ev))
        coop._scheduler_tls._in_dpor_machinery = True
        try:
            assert sem.acquire() is True
            sem.release()
            assert events == []
        finally:
            coop._scheduler_tls._in_dpor_machinery = False
            coop.set_sync_reporter(prev_reporter)

    def test_cooperative_condition_nested_rlock_abort_unwind(self) -> None:
        rlk = coop.CooperativeRLock()
        cond = coop.CooperativeCondition(rlk)
        sched = _AbortSchedulerStub()
        coop.set_context(sched, 0)  # type: ignore[arg-type]
        try:
            with pytest.raises(SchedulerAbort):
                with cond:
                    with cond:
                        cond.wait()
        finally:
            coop.clear_context()

    @pytest.mark.timeout(2)
    def test_cooperative_condition_wait_for_nan_does_not_hang(self) -> None:
        cond = coop.CooperativeCondition()
        with cond:
            assert cond.wait_for(lambda: False, timeout=float("nan")) is False

    def test_safe_getattr_does_not_invoke_custom_dunder_getattr(self) -> None:
        calls: list[str] = []

        class Dynamic:
            def __getattr__(self, name: str) -> Any:
                calls.append(name)
                return 123

        obj = Dynamic()
        assert _safe_getattr(obj, "foo") is None
        assert calls == []

    def test_cooperative_queue_honors_bypass_cooperative_primitives(self) -> None:
        with rt._with_real_threading_primitives():
            q = coop.CooperativeQueue()
        assert type(q) is rt.queue_


# ---------------------------------------------------------------------------
# MEDIUM: StableObjectIds, replay bijection, scheduler truncation, tracing, clock
# ---------------------------------------------------------------------------


class TestSyncRuntimeSecondPassMedium:
    def test_stable_object_ids_mixed_dict_keys_and_deque_children(self) -> None:
        class Weird:
            def __init__(self) -> None:
                self.__dict__[1] = "int_key"  # type: ignore[index]
                self.__dict__["a"] = "str_key"
                self.q: collections.deque[object] = collections.deque([object()])

        w = Weird()
        sids = StableObjectIds()
        sids.pre_register(w)
        assert sids.is_preregistered(w)
        assert sids.is_preregistered(w.q[0])

    def test_io_anchored_replay_enforces_bijection_on_exact_match(self) -> None:
        sched = _IOAnchoredReplayScheduler(
            io_schedule=[],
            num_threads=2,
        )
        assert sched._anchors_match("redis\x1fGET\x1fabc\x1fdb0", "redis\x1fGET\x1fxyz\x1fdb0") is True
        # abc is already bound to xyz, so exact match (abc, abc) must violate bijection!
        assert sched._anchors_match("redis\x1fGET\x1fabc\x1fdb0", "redis\x1fGET\x1fabc\x1fdb0") is False

    def test_before_sync_retry_and_before_io_return_false_on_truncation(self) -> None:
        from frontrun._dpor import PyDporEngine

        engine = PyDporEngine(2, preemption_bound=None, max_branches=1, max_executions=10)
        execution = engine.begin_execution()
        sched = DporScheduler(engine, execution, 2, deadlock_timeout=1.0)
        # First step consumes max_branches=1; next _schedule_next truncates.
        sched._schedule_next()
        assert sched.before_sync_retry(0) is False
        assert sched._truncated is True

        engine2 = PyDporEngine(2, preemption_bound=None, max_branches=1, max_executions=10)
        execution2 = engine2.begin_execution()
        sched2 = DporScheduler(engine2, execution2, 2, deadlock_timeout=1.0)
        sched2._schedule_next()
        assert sched2.before_io(0, "sql:t") is False
        assert sched2._truncated is True

    def test_trace_filter_scope_none_does_not_pin_default_filter(self) -> None:
        prev = tracing._active_filter
        tracing.set_active_trace_filter(None)
        try:
            with tracing.trace_filter_scope(None):
                pass
            assert tracing._active_filter is None
        finally:
            tracing.set_active_trace_filter(prev)

    def test_virtual_clock_port_note_spin_release_skips_unnecessary_notify(self) -> None:
        class CountingCondition:
            def __init__(self) -> None:
                self.notifies = 0

            def __enter__(self) -> CountingCondition:
                return self

            def __exit__(self, *_args: object) -> None:
                pass

            def notify_all(self) -> None:
                self.notifies += 1

        cond = CountingCondition()
        port = VirtualClockPort(condition=cond)
        port.note_spin_release(12345)
        assert cond.notifies == 0
