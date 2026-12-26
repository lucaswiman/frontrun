"""Regression tests for async DPOR, async cooperative primitives, virtual timeouts, and async shuffler."""

from __future__ import annotations

import asyncio
import math
import threading
import types
from typing import Any

import pytest

import frontrun
from frontrun._async_autopause import _AutoPauseIterator
from frontrun._async_cooperative import _CooperativeAsyncLock, _CooperativeAsyncQueue
from frontrun._async_dpor_replay import _ReplayAsyncScheduler
from frontrun._async_row_locks import AsyncRowLockProtocol
from frontrun._deadlock import DeadlockError
from frontrun._dpor_core import RowLockRegistry
from frontrun._virtual_clock import VirtualClock
from frontrun.async_dpor import AsyncDporScheduler, _explore_async_dpor
from frontrun.async_scheduler import InterleavedLoop, SchedulerTimeoutError
from frontrun.async_shuffler import explore_async_random

# ---------------------------------------------------------------------------
# C1: _CooperativeAsyncLock must use stable_ids (not raw id(self))
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_lock_uses_stable_ids_not_raw_id() -> None:
    """Two executions with freshly allocated Locks must report identical sync_ids."""
    reported_sync_ids: list[list[int]] = []

    for _ in range(2):
        # Allocate and hold garbage objects so fresh locks get different id() addresses
        garbage = [asyncio.Lock() for _ in range(50)]
        del garbage

        class State:
            def __init__(self) -> None:
                self.lock = asyncio.Lock()
                self.x = 0

        from frontrun._dpor_core import make_dpor_engine
        from frontrun._opcode_observer import StableObjectIds

        stable_ids = StableObjectIds()
        engine = make_dpor_engine(num_threads=1, preemption_bound=None, max_branches=1000, max_executions=1)
        execution = engine.begin_execution()
        seen: list[int] = []

        class RecordingScheduler(AsyncDporScheduler):
            def report_task_sync(self, task_id: int, event_type: str, sync_id: int) -> None:
                if event_type in ("lock_acquire", "lock_release"):
                    seen.append(sync_id)
                super().report_task_sync(task_id, event_type, sync_id)

        from frontrun._async_cooperative import (
            _patch_asyncio_lock,
            _reset_async_lock_state,
            _unpatch_asyncio_lock,
        )

        _patch_asyncio_lock()
        try:
            _reset_async_lock_state()
            scheduler = RecordingScheduler(engine, execution, 1, stable_ids=stable_ids)
            state = State()
            stable_ids.pre_register(state)
            expected_id = stable_ids.get(state.lock)

            async def worker() -> None:
                async with state.lock:
                    state.x += 1

            await scheduler.run_all([worker])
            assert seen, "lock_acquire/lock_release were never reported"
            assert all(sid == expected_id for sid in seen), (
                f"expected stable id {expected_id}, got {seen} (raw id={id(state.lock)})"
            )
            reported_sync_ids.append(seen)
        finally:
            _unpatch_asyncio_lock()

    assert reported_sync_ids[0] == reported_sync_ids[1]


# ---------------------------------------------------------------------------
# C2: Uncontended asyncio.Lock acquire must be a DPOR scheduling point
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_three_tasks_single_lock_explores_all_six_orders() -> None:
    """Three tasks acquiring one asyncio.Lock (no inner await) must explore all 3! = 6 distinct orders."""
    observed_orders: set[tuple[int, int, int]] = set()

    class State:
        def __init__(self) -> None:
            self.lock = asyncio.Lock()
            self.order: list[int] = []

    def make_worker(idx: int):
        async def worker(s: State) -> None:
            async with s.lock:
                s.order.append(idx)

        return worker

    def invariant(s: State) -> bool:
        observed_orders.add(tuple(s.order))  # type: ignore[arg-type]
        return True

    result = await frontrun.explore(
        setup=State,
        workers=[make_worker(0), make_worker(1), make_worker(2)],
        invariant=invariant,
        preemption_bound=None,
        reproduce_on_failure=0,
    )
    assert result.property_holds is True
    assert len(observed_orders) == 6, (
        f"Expected all 6 lock acquisition orders, got {len(observed_orders)}: {sorted(observed_orders)}"
    )


@pytest.mark.asyncio
async def test_async_multi_lock_atomicity_without_inner_await() -> None:
    """Two tasks acquiring lock_a then lock_b (no inner awaits) must allow interleaving between locks."""

    class State:
        def __init__(self) -> None:
            self.lock_a = asyncio.Lock()
            self.lock_b = asyncio.Lock()
            self.a = 0
            self.b = 0
            self.saw_mismatch = False

    async def writer(s: State) -> None:
        async with s.lock_a:
            s.a = 1
        async with s.lock_b:
            s.b = 1

    async def reader(s: State) -> None:
        async with s.lock_a:
            a = s.a
        async with s.lock_b:
            b = s.b
        if a != b:
            s.saw_mismatch = True

    result = await frontrun.explore(
        setup=State,
        workers=[writer, reader],
        invariant=lambda s: not s.saw_mismatch,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, (
        f"Async DPOR missed interleaving between lock_a and lock_b ({result.num_explored} traces)"
    )


# ---------------------------------------------------------------------------
# H1: Contended _CooperativeAsyncLock.acquire() must wait to be scheduled after unblock
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_contended_async_lock_waits_for_schedule_after_unblock() -> None:
    """A task unblocking from a contended asyncio.Lock must call wait_until_scheduled_after_block."""
    from frontrun._async_autopause import wrap_auto_paused_tasks
    from frontrun._async_cooperative import (
        _patch_asyncio_lock,
        _reset_async_lock_state,
        _unpatch_asyncio_lock,
    )

    wait_calls: list[tuple[int, str]] = []

    class SpyReplayScheduler(_ReplayAsyncScheduler):
        async def wait_until_scheduled_after_block(self, task_id: int, reason: str) -> None:
            wait_calls.append((task_id, reason))
            await super().wait_until_scheduled_after_block(task_id, reason)

    _patch_asyncio_lock()
    try:
        _reset_async_lock_state()
        # Schedule: task 0 enters, acquires lock, and yields at inner sleep(0);
        # task 1 enters and contends on lock (blocks); task 0 resumes and releases;
        # task 1 unblocks and waits for schedule before acquiring.
        scheduler = SpyReplayScheduler([0, 1, 0, 1, 1], num_tasks=2)
        lock = asyncio.Lock()

        async def holder() -> None:
            async with lock:
                await asyncio.sleep(0)

        async def contender() -> None:
            async with lock:
                await asyncio.sleep(0)

        wrapped = wrap_auto_paused_tasks({0: holder, 1: contender}, scheduler)
        await scheduler.run_all(wrapped)
        assert any(reason == "lock acquire" for _, reason in wait_calls), (
            f"contended asyncio.Lock acquire never called wait_until_scheduled_after_block: {wait_calls}"
        )
    finally:
        _unpatch_asyncio_lock()


# ---------------------------------------------------------------------------
# H5: error_on_any_race=True must not false-positive on Lock/Event/Queue
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_error_on_any_race_no_false_positive_on_async_lock() -> None:
    """Properly asyncio.Lock-synchronized shared state must pass error_on_any_race=True."""

    class State:
        def __init__(self) -> None:
            self.lock = asyncio.Lock()
            self.value = 0

    async def worker(s: State) -> None:
        async with s.lock:
            v = s.value
            await asyncio.sleep(0)
            s.value = v + 1

    result = await frontrun.explore(
        setup=State,
        workers=[worker, worker],
        invariant=lambda s: s.value == 2,
        error_on_any_race=True,
        reproduce_on_failure=0,
    )
    assert result.property_holds is True, f"False race on asyncio.Lock: {result.explanation}"


@pytest.mark.asyncio
async def test_error_on_any_race_no_false_positive_on_async_event_fast_path() -> None:
    """Event.set() -> fast-path Event.wait() must establish happens-before."""

    class State:
        def __init__(self) -> None:
            self.ev = asyncio.Event()
            self.data = 0
            self.seen = 0

    async def producer(s: State) -> None:
        s.data = 42
        s.ev.set()

    async def consumer(s: State) -> None:
        await s.ev.wait()
        s.seen = s.data

    result = await frontrun.explore(
        setup=State,
        workers=[producer, consumer],
        invariant=lambda s: s.seen == 42,
        error_on_any_race=True,
        reproduce_on_failure=0,
    )
    assert result.property_holds is True, f"False race on asyncio.Event fast path: {result.explanation}"


@pytest.mark.asyncio
async def test_error_on_any_race_no_false_positive_on_async_queue_fast_path() -> None:
    """Queue.put() -> uncontended Queue.get() must establish happens-before."""

    class State:
        def __init__(self) -> None:
            self.q: asyncio.Queue[int] = asyncio.Queue()
            self.payload = 0
            self.observed = 0

    async def producer(s: State) -> None:
        s.payload = 99
        await s.q.put(1)

    async def consumer(s: State) -> None:
        await s.q.get()
        s.observed = s.payload

    result = await frontrun.explore(
        setup=State,
        workers=[producer, consumer],
        invariant=lambda s: s.observed == 99,
        error_on_any_race=True,
        reproduce_on_failure=0,
    )
    assert result.property_holds is True, f"False race on asyncio.Queue fast path: {result.explanation}"


# ---------------------------------------------------------------------------
# H6: asyncio.locks.* submodule patching + Semaphore / BoundedSemaphore / Barrier
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_asyncio_locks_submodule_patched_and_semaphore_barrier_supported() -> None:
    """asyncio.locks.{Lock,Event,Condition,Semaphore,BoundedSemaphore,Barrier} must be cooperative."""
    import asyncio.locks

    class State:
        def __init__(self) -> None:
            self.sem = asyncio.locks.Semaphore(1)
            self.bsem = asyncio.locks.BoundedSemaphore(1)
            self.barrier = asyncio.locks.Barrier(2)
            self.in_cs = 0
            self.overlap = False
            self.arrivals = 0
            self.locks_patched = (
                asyncio.locks.Lock is asyncio.Lock
                and asyncio.locks.Event is asyncio.Event
                and asyncio.locks.Condition is asyncio.Condition
                and asyncio.locks.Semaphore is asyncio.Semaphore
                and asyncio.locks.BoundedSemaphore is asyncio.BoundedSemaphore
                and asyncio.locks.Barrier is asyncio.Barrier
            )

    async def worker(s: State) -> None:
        await s.barrier.wait()
        async with s.sem:
            s.in_cs += 1
            if s.in_cs > 1:
                s.overlap = True
            await asyncio.sleep(0)
            s.in_cs -= 1
        async with s.bsem:
            s.arrivals += 1

    result = await frontrun.explore(
        setup=State,
        workers=[worker, worker],
        invariant=lambda s: s.locks_patched and not s.overlap and s.arrivals == 2,
        timeout_per_run=2.0,
        deadlock_timeout=1.0,
        reproduce_on_failure=0,
    )
    assert result.property_holds is True, f"Semaphore/Barrier/asyncio.locks failed: {result.explanation}"


# ---------------------------------------------------------------------------
# C3: should_proceed must not set _finished=True while live tasks remain
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_should_proceed_does_not_finish_when_current_task_is_none_and_tasks_alive() -> None:
    """When _current_task is None (e.g., pending autojump) but tasks remain, should_proceed must not finish."""
    from frontrun._dpor_core import make_dpor_engine

    engine = make_dpor_engine(num_threads=2, preemption_bound=None, max_branches=100, max_executions=1)
    execution = engine.begin_execution()
    scheduler = AsyncDporScheduler(engine, execution, 2)
    # Simulate all tasks temporarily blocked -> _current_task becomes None while 0 tasks are done.
    execution.block_thread(0)
    execution.block_thread(1)
    scheduler._current_task = None
    assert not scheduler._finished

    proceed = scheduler.should_proceed(0)
    assert not scheduler._finished, "should_proceed falsely marked scheduler._finished = True with live tasks"
    assert proceed is False


# ---------------------------------------------------------------------------
# C4: _AutoPauseIterator must not engine-block on yielded None (asyncio.sleep(0))
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_autopause_does_not_block_on_bare_sleep_zero_inside_virtual_timeout() -> None:
    """await asyncio.sleep(0) yields None and is immediately runnable; must not engine-block."""

    class State:
        def __init__(self) -> None:
            self.steps = 0
            self.timed_out = False

    async def worker(s: State) -> None:
        try:
            async with asyncio.timeout(5.0):
                for _ in range(3):
                    await asyncio.sleep(0)
                    s.steps += 1
        except TimeoutError:
            s.timed_out = True

    # Under clock="virtual" (autojump), a pure yield (sleep(0)) inside timeout(5.0)
    # must NEVER block the task or trigger a premature timeout when a peer sleeps.
    async def peer(_s: State) -> None:
        await asyncio.sleep(1.0)

    result = await frontrun.explore(
        setup=State,
        workers=[worker, peer],
        invariant=lambda s: not s.timed_out and s.steps == 3,
        clock="virtual",
        reproduce_on_failure=0,
    )
    assert result.property_holds is True, f"False timeout on asyncio.sleep(0): {result.explanation}"


@pytest.mark.asyncio
async def test_autopause_does_not_notify_suspended_for_yielded_none() -> None:
    """_AutoPauseIterator must not mark task naturally suspended when inner yields None."""
    suspended_calls: list[Any] = []

    class DummyScheduler:
        async def pause(self, _task_id: int) -> None:
            return None

        def on_task_suspended(self, task_id: int, yielded: Any = None) -> None:
            suspended_calls.append((task_id, yielded))

    async def coro() -> None:
        await asyncio.sleep(0)

    c = coro()
    it = _AutoPauseIterator(c, 0, DummyScheduler())
    try:
        y = it.send(None)
        assert y is None
        assert not it._naturally_blocked, "Task yielding None (sleep(0)) must not be marked _naturally_blocked"
    finally:
        it.close()


# ---------------------------------------------------------------------------
# H2: Helper thread spawned in execution 1 must not trigger false exact deadlock in execution 2
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_helper_thread_spawned_in_earlier_execution_does_not_false_deadlock() -> None:
    """Baseline OS threads must be snapshotted once per exploration, not per execution."""
    from frontrun._cooperative import _real_time_sleep

    requests: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
    stop_flag = {"stop": False}
    helper_box: list[threading.Thread] = []

    def _serve() -> None:
        while not stop_flag["stop"]:
            if not requests:
                _real_time_sleep(0.005)
                continue
            loop, ev = requests.pop()
            _real_time_sleep(0.08)
            if not loop.is_closed():
                loop.call_soon_threadsafe(ev.set)

    class State:
        def __init__(self) -> None:
            self.ev = asyncio.Event()
            self.x = 0

    async def task_a(s: State) -> None:
        if not helper_box:
            t = threading.Thread(target=_serve, daemon=True)
            t.start()
            helper_box.append(t)
        s.x += 1
        requests.append((asyncio.get_running_loop(), s.ev))
        await s.ev.wait()

    async def task_b(s: State) -> None:
        s.x += 1
        await asyncio.sleep(0)

    try:
        result = await frontrun.explore(
            setup=State,
            workers=[task_a, task_b],
            invariant=lambda s: s.x == 2,
            clock="virtual",
            deadlock_timeout=1.0,
            timeout_per_run=3.0,
            reproduce_on_failure=0,
        )
        assert result.property_holds is True, f"False deadlock from helper thread: {result.explanation}"
    finally:
        stop_flag["stop"] = True
        for t in helper_box:
            t.join(timeout=1.0)


# ---------------------------------------------------------------------------
# H3 & H4: AsyncRowLockProtocol.release() unblocks immediately & max_branches truncation fails closed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_row_lock_release_unblocks_waiter_immediately() -> None:
    """AsyncRowLockProtocol.release() must clear _event_blocked/_lock_blocked and unblock_thread immediately."""
    from frontrun._dpor_core import make_dpor_engine

    engine = make_dpor_engine(num_threads=2, preemption_bound=None, max_branches=100, max_executions=1)
    execution = engine.begin_execution()
    scheduler = AsyncDporScheduler(engine, execution, 2)
    registry = RowLockRegistry()
    protocol = AsyncRowLockProtocol(scheduler, registry)

    # Task 0 holds row lock; task 1 parks on it.
    registry.record_acquire(0, "sql:t:1", None)
    fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    protocol.waiters["sql:t:1"] = [(1, fut)]
    scheduler._event_blocked.add(1)
    scheduler._lock_blocked[1] = 0
    execution.block_thread(1)

    assert 1 not in execution.runnable_threads()
    protocol.release(0, ["sql:t:1"])
    assert fut.done()
    assert 1 not in scheduler._event_blocked, "release() left woken waiter in _event_blocked"
    assert 1 not in scheduler._lock_blocked, "release() left woken waiter in _lock_blocked"
    assert 1 in execution.runnable_threads(), "release() did not immediately unblock woken waiter in engine"


@pytest.mark.asyncio
async def test_async_dpor_max_branches_truncation_is_inconclusive() -> None:
    """Truncating an execution at max_branches must produce property_holds=None and exhausted=False."""

    class State:
        def __init__(self) -> None:
            self.n = 0

    async def worker(s: State) -> None:
        for _ in range(10):
            s.n += 1
            await asyncio.sleep(0)

    result = await frontrun.explore(
        setup=State,
        workers=[worker, worker],
        invariant=lambda s: True,
        max_branches=3,
        reproduce_on_failure=0,
    )
    assert result.property_holds is None, f"Truncated async DPOR certified {result.property_holds!r}"
    assert result.exhausted is False


# ---------------------------------------------------------------------------
# H7: _virtual_asyncio_wait_for cancels inner immediately on fire & rejects NaN
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_virtual_wait_for_cancels_inner_on_fire() -> None:
    """When virtual wait_for expires, inner must be cancelled in on_fire before it can run more steps."""
    from frontrun._async_autopause import _scheduler_var, _task_id_var
    from frontrun._async_virtual_timeouts import _virtual_asyncio_wait_for

    clock = VirtualClock()
    captured: dict[str, Any] = {}

    class StubScheduler:
        def __init__(self) -> None:
            self.virtual_clock = clock
            self._event_blocked: set[int] = set()
            self._error = None

        def add_timeout_deadline(self, task_id: int, deadline: float, token: Any) -> None:
            captured["token"] = token

        def remove_timeout_deadline(self, task_id: int, token: Any) -> None:
            pass

        async def pause(self, _task_id: int) -> None:
            await asyncio.sleep(0)

        def park_timed_wait(self, _task_id: int) -> None:
            pass

        def unpark_timed_wait(self, _task_id: int) -> None:
            pass

        async def kick_stalled_schedule(self, _task_id: int) -> None:
            pass

        async def wait_until_scheduled_after_block(self, _task_id: int, _reason: str) -> None:
            # Yield once before returning; if inner wasn't cancelled in on_fire, inner would run here!
            await asyncio.sleep(0)

    sched = StubScheduler()
    t1 = _scheduler_var.set(sched)
    t2 = _task_id_var.set(0)
    mutated_after_fire = False
    ev = asyncio.Event()

    async def inner_coro() -> None:
        nonlocal mutated_after_fire
        await ev.wait()
        mutated_after_fire = True

    try:
        wf_task = asyncio.create_task(_virtual_asyncio_wait_for(inner_coro(), 1.0))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        token = captured["token"]
        # Fire the virtual timeout, then simultaneously set ev before wf_task gets to run again
        token.fire()
        ev.set()
        with pytest.raises(TimeoutError):
            await wf_task
        assert not mutated_after_fire, "inner ran and mutated state after virtual timeout token.fire()"
    finally:
        _scheduler_var.reset(t1)
        _task_id_var.reset(t2)


@pytest.mark.asyncio
async def test_virtual_timeouts_reject_nan() -> None:
    """NaN timeout in virtual wait_for / timeout / timeout_at must raise ValueError cleanly."""

    class State:
        def __init__(self) -> None:
            self.errors: list[str] = []

    async def worker(s: State) -> None:
        for label, fn in [
            ("wait_for", lambda: asyncio.wait_for(asyncio.sleep(1.0), float("nan"))),
            ("timeout", lambda: asyncio.timeout(float("nan"))),
            ("timeout_at", lambda: asyncio.timeout_at(float("nan"))),
        ]:
            try:
                res: Any = fn()
                if hasattr(res, "__aenter__"):
                    async with res:
                        await asyncio.sleep(0)
                else:
                    await res
                s.errors.append(f"{label} did not raise ValueError")
            except ValueError:
                pass

    result = await frontrun.explore(
        setup=State,
        workers=[worker],
        invariant=lambda s: not s.errors,
        clock="virtual",
        reproduce_on_failure=0,
    )
    assert result.property_holds is True, f"NaN timeout was not rejected: {result.explanation}"


# ---------------------------------------------------------------------------
# H8: InterleavedLoop.run_all() must cancel worker tasks on external cancellation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interleaved_loop_run_all_cancels_workers_on_external_cancel() -> None:
    """Cancelling the task awaiting run_all() must cancel and clean up all worker tasks."""
    worker_cancelled = False
    started = asyncio.Event()

    class AllowAllLoop(InterleavedLoop):
        def should_proceed(self, task_id: Any, marker: Any = None) -> bool:
            return True

        def on_proceed(self, task_id: Any, marker: Any = None) -> None:
            pass

    async def forever_worker() -> None:
        nonlocal worker_cancelled
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            worker_cancelled = True
            raise

    loop_sched = AllowAllLoop()
    outer = asyncio.create_task(loop_sched.run_all([forever_worker], timeout=10.0))
    await started.wait()
    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outer
    assert worker_cancelled, "Worker task was leaked when run_all() was externally cancelled"


# ---------------------------------------------------------------------------
# H9: explore_async_random SchedulerTimeoutError -> inconclusive & real_monotonic total_timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_explore_async_random_total_timeout_uses_real_clock_not_virtual() -> None:
    """Virtual asyncio.sleep(10.0) must not expire total_timeout=0.5 in explore_async_random."""

    class State:
        def __init__(self) -> None:
            self.done = False

    async def sleeper(s: State) -> None:
        await asyncio.sleep(10.0)
        s.done = True

    result = await explore_async_random(
        setup=State,
        tasks=[sleeper],
        invariant=lambda s: s.done,
        max_attempts=5,
        total_timeout=0.5,
        clock="virtual",
        seed=1,
    )
    assert result.property_holds is True, f"Virtual sleep tripped real total_timeout: {result.explanation}"
    assert result.num_explored == 5, f"Expected all 5 attempts, got {result.num_explored}"


@pytest.mark.asyncio
async def test_explore_async_random_scheduler_timeout_is_inconclusive_not_deadlock() -> None:
    """A plain SchedulerTimeoutError (not DeadlockError) must be inconclusive, not property_holds=False."""

    class State:
        pass

    async def slow_unmanaged(_s: State) -> None:
        # Block on an unmanaged future while peer sleeps with no finite deadline;
        # peer's sleep_until hits deadlock_timeout and sets SchedulerTimeoutError.
        await asyncio.get_running_loop().create_future()

    async def peer(_s: State) -> None:
        await asyncio.sleep(math.inf)

    result = await explore_async_random(
        setup=State,
        tasks=[slow_unmanaged, peer],
        invariant=lambda _s: True,
        max_attempts=2,
        max_ops=20,
        timeout_per_run=0.3,
        deadlock_timeout=0.05,
        clock="virtual",
        seed=1,
    )
    assert result.property_holds is None, (
        f"Unmanaged stall / SchedulerTimeoutError should be inconclusive (None), got {result.property_holds!r}: "
        f"{result.explanation}"
    )


# ---------------------------------------------------------------------------
# H10: Internal scheduler error must propagate (not be misreported as Task crash)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_internal_scheduler_error_propagates_from_async_dpor(monkeypatch: pytest.MonkeyPatch) -> None:
    """An internal error inside _setup_task_context must propagate, not become a counterexample."""

    class InternalBoomError(RuntimeError):
        pass

    def broken_setup_ctx(self: Any, task_id: Any) -> None:
        raise InternalBoomError("internal frontrun bug")

    monkeypatch.setattr(AsyncDporScheduler, "_setup_task_context", broken_setup_ctx)

    async def worker(_s: object) -> None:
        await asyncio.sleep(0)

    with pytest.raises(InternalBoomError, match="internal frontrun bug"):
        await _explore_async_dpor(
            setup=object,
            tasks=[worker],
            invariant=lambda _s: True,
            reproduce_on_failure=0,
        )


# ---------------------------------------------------------------------------
# M1 / M6 / M8: throw() yield notification, GenericAlias, replay inf-sleep deadlock,
# wait_until_scheduled_after_block timeout calls _on_error_set, exception unwinding
# ---------------------------------------------------------------------------


def test_cooperative_async_queue_class_getitem_returns_generic_alias() -> None:
    """_CooperativeAsyncQueue[int] must return a types.GenericAlias, not the raw class."""
    alias = _CooperativeAsyncQueue[int]
    assert isinstance(alias, types.GenericAlias)
    assert alias.__origin__ is _CooperativeAsyncQueue
    assert alias.__args__ == (int,)


@pytest.mark.asyncio
async def test_autopause_throw_notifies_task_yielded_when_coro_catches_and_yields() -> None:
    """When inner catches a thrown exception and yields again, on_task_yielded must be called."""
    yielded_events: list[int] = []

    class SpyScheduler:
        async def pause(self, _task_id: int) -> None:
            return None

        def on_task_yielded(self, task_id: int) -> None:
            yielded_events.append(task_id)

    ev1 = asyncio.Event()
    ev2 = asyncio.Event()

    async def catching_coro() -> None:
        try:
            await ev1.wait()
        except ValueError:
            await ev2.wait()

    c = catching_coro()
    it = _AutoPauseIterator(c, 7, SpyScheduler())
    try:
        # Advance to first yield (ev1.wait())
        it.send(None)
        yielded_events.clear()
        # Throw ValueError into the suspended inner coroutine; it catches and awaits ev2.wait()
        it.throw(ValueError("caught"))
        assert yielded_events == [7], f"on_task_yielded not called after throw() resumed and yielded: {yielded_events}"
    finally:
        it.close()


@pytest.mark.asyncio
async def test_replay_async_scheduler_perpetual_sleep_raises_deadlock() -> None:
    """Replay with all live tasks sleeping forever (math.inf) must raise DeadlockError when expected."""
    clock = VirtualClock()
    sched = _ReplayAsyncScheduler(
        schedule=[0],
        num_tasks=1,
        deadlock_timeout=0.1,
        virtual_clock=clock,
        clock_actor_id=1,
        expected_deadlock=True,
    )

    async def forever_sleeper() -> None:
        await sched.sleep_until(0, deadline=math.inf)

    with pytest.raises(DeadlockError):
        await sched.run_all([forever_sleeper], timeout=0.5)


@pytest.mark.asyncio
async def test_wait_until_scheduled_after_block_timeout_calls_on_error_set() -> None:
    """Timing out inside wait_until_scheduled_after_block must invoke _on_error_set()."""
    from frontrun._dpor_core import make_dpor_engine

    called = False

    class SpyScheduler(AsyncDporScheduler):
        def _on_error_set(self) -> None:
            nonlocal called
            called = True
            super()._on_error_set()

    engine = make_dpor_engine(num_threads=2, preemption_bound=None, max_branches=100, max_executions=1)
    execution = engine.begin_execution()
    sched = SpyScheduler(engine, execution, 2, deadlock_timeout=0.05)
    # Current task is 0; ask task 1 to wait for schedule -> times out after 0.05s.
    await sched.wait_until_scheduled_after_block(1, "test reason")
    assert isinstance(sched._error, SchedulerTimeoutError)
    assert called, "wait_until_scheduled_after_block timeout did not call _on_error_set()"


@pytest.mark.asyncio
async def test_async_dpor_shadow_stack_unwinds_on_caught_exception() -> None:
    """Caught exceptions in async workers must unwind the opcode observer shadow stack."""

    class State:
        def __init__(self) -> None:
            self.items: list[int] = [0]

    def _boom() -> int:
        raise ValueError("boom")

    async def worker(s: State) -> None:
        # Push s.items onto the eval stack, then raise while evaluating the subscript index.
        # Without EXCEPTION_HANDLED unwinding in async_dpor, the shadow stack retains stale
        # entries that shift subsequent container method/subscript resolution.
        try:
            _ = s.items[_boom()]
        except ValueError:
            pass
        val = s.items[0]
        await asyncio.sleep(0)
        s.items[0] = val + 1

    # Also verify directly that AsyncDporScheduler wires on_exception_handled into start_opcode_trace
    import inspect

    src = inspect.getsource(AsyncDporScheduler._start_opcode_trace)
    assert "on_exception_handled" in src, "AsyncDporScheduler._start_opcode_trace does not wire on_exception_handled"

    result = await frontrun.explore(
        setup=State,
        workers=[worker, worker],
        invariant=lambda s: s.items[0] == 2,
        reproduce_on_failure=0,
    )
    assert result.property_holds is False, f"Shadow stack corruption hid lost update: {result.explanation}"


# Keep _CooperativeAsyncLock imported for direct unit coverage
def test_cooperative_async_lock_no_dead_global_owners_dict() -> None:
    """Dead _async_lock_owners global should not be retained."""
    import frontrun._async_cooperative as ac

    assert not hasattr(ac, "_async_lock_owners"), "_async_lock_owners is dead global state and should be removed"
    assert _CooperativeAsyncLock is not None
