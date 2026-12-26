"""Phase 1 red regression tests for async runtime second-pass audit findings.

Covers audit findings #25-#34 and async MEDIUM/LOW items.
"""

from __future__ import annotations

import asyncio
import asyncio.tasks
import asyncio.timeouts
import inspect
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

import frontrun._async_cooperative as async_cooperative
import frontrun._async_virtual_timeouts as virtual_timeouts
import frontrun.async_dpor as async_dpor_mod
import frontrun.async_shuffler as async_shuffler_mod
from frontrun._async_autopause import _in_scheduler_pause, _scheduler_var, _task_id_var
from frontrun._async_cooperative import (
    _advance_and_pause,
    _async_task_held_locks,
    _CooperativeAsyncBarrier,
    _CooperativeAsyncEvent,
    _CooperativeAsyncLock,
    _CooperativeAsyncSemaphore,
    _patch_asyncio_lock,
    _patch_asyncio_semaphore_barrier,
    _release_task_async_locks,
    _reset_async_lock_state,
    _unpatch_asyncio_lock,
    _unpatch_asyncio_semaphore_barrier,
)
from frontrun._async_dpor_replay import _ReplayAsyncScheduler
from frontrun._async_virtual_timeouts import (
    _patch_asyncio_sleep,
    _patch_asyncio_timeouts,
    _unpatch_asyncio_sleep,
    _unpatch_asyncio_timeouts,
    _virtual_asyncio_wait_for,
)
from frontrun._deadlock import DeadlockError
from frontrun._dpor_core import make_dpor_engine
from frontrun._io_detection import _io_reporter_var, pop_task_dpor_context
from frontrun._virtual_clock import DeadlineCoordinator, VirtualClock
from frontrun.async_dpor import AsyncDporScheduler
from frontrun.async_scheduler import InterleavedLoop
from frontrun.async_shuffler import AwaitScheduler, explore_async_random


class _FakeExecution:
    def __init__(self, runnable: list[int] | None = None) -> None:
        self.blocked: set[int] = set()
        self._runnable = list(runnable) if runnable is not None else [0, 1]

    def block_thread(self, tid: int) -> None:
        self.blocked.add(tid)

    def unblock_thread(self, tid: int) -> None:
        self.blocked.discard(tid)

    def runnable_threads(self) -> list[int]:
        return [t for t in self._runnable if t not in self.blocked]

    def finish_thread(self, tid: int) -> None:
        self.blocked.discard(tid)
        if tid in self._runnable:
            self._runnable.remove(tid)


class _FakeEngine:
    def __init__(self) -> None:
        self.accesses: list[tuple[str, int, int, str]] = []
        self.syncs: list[tuple[int, str, int, int | None]] = []
        self.synced_io: list[tuple[Any, ...]] = []
        self.synced_io_at: list[tuple[Any, ...]] = []
        self.registered_groups: list[tuple[int, int]] = []

    def report_access(self, _exec: Any, tid: int, obj_id: int, kind: str) -> None:
        self.accesses.append(("access", tid, obj_id, kind))

    def report_first_access(self, _exec: Any, tid: int, obj_id: int, kind: str) -> None:
        self.accesses.append(("first_access", tid, obj_id, kind))

    def report_sync(self, _exec: Any, tid: int, event_type: str, sync_id: int, path_id: int | None = None) -> None:
        self.syncs.append((tid, event_type, sync_id, path_id))

    def report_synced_io_access(self, _exec: Any, tid: int, obj_key: int, kind: str) -> None:
        self.synced_io.append((_exec, tid, obj_key, kind))

    def report_synced_io_access_at(self, _exec: Any, tid: int, obj_key: int, kind: str, path_id: int) -> None:
        self.synced_io_at.append((_exec, tid, obj_key, kind, path_id))

    def register_resource_group(self, obj_key: int, group_id: int) -> None:
        self.registered_groups.append((obj_key, group_id))

    def schedule(self, execution: _FakeExecution) -> int | None:
        runnable = execution.runnable_threads()
        return runnable[0] if runnable else None


class _FakeScheduler:
    """Minimal active DPOR scheduler stub for cooperative-primitive unit tests."""

    def __init__(self, *, num_tasks: int = 2, virtual_clock: VirtualClock | None = None) -> None:
        self.engine = _FakeEngine()
        self.execution = _FakeExecution(list(range(num_tasks)))
        self._error: BaseException | None = None
        self._num_engine_tasks = num_tasks
        self._event_blocked: set[int] = set()
        self._lock_blocked: dict[int, int] = {}
        self._condition = asyncio.Condition()
        self._deadlines = DeadlineCoordinator()
        self.virtual_clock = virtual_clock
        self.sync_events: list[tuple[int, str, int]] = []
        self.access_events: list[tuple[str, int, int, str]] = []
        self.wait_after_block_hook: Callable[[int, str], Awaitable[None]] | None = None
        self.on_yielded_hook: Callable[[int], None] | None = None

    def report_task_sync(self, task_id: int, event_type: str, sync_id: int) -> None:
        self.sync_events.append((task_id, event_type, sync_id))

    def report_task_access(self, task_id: int, object_id: int, kind: str) -> None:
        self.access_events.append(("access", task_id, object_id, kind))

    def report_task_first_access(self, task_id: int, object_id: int, kind: str) -> None:
        self.access_events.append(("first_access", task_id, object_id, kind))

    async def kick_stalled_schedule(self, _task_id: int) -> None:
        return None

    async def wait_until_scheduled_after_block(self, task_id: int, reason: str) -> None:
        if self.wait_after_block_hook is not None:
            await self.wait_after_block_hook(task_id, reason)

    async def _report_error(self, error: BaseException) -> None:
        if self._error is None:
            self._error = error

    async def pause(self, _task_id: int, _marker: Any = None) -> None:
        return None

    def on_task_yielded(self, task_id: int) -> None:
        if self.on_yielded_hook is not None:
            self.on_yielded_hook(task_id)

    def has_turn_sync(self, _task_id: int) -> bool:
        return True

    def add_timeout_deadline(self, task_id: int, deadline: float, token: object) -> None:
        self._deadlines.add_timeout(task_id, deadline, token)

    def remove_timeout_deadline(self, task_id: int, token: object) -> None:
        self._deadlines.cancel(task_id, token)


def _make_real_scheduler(
    num_tasks: int = 2,
    *,
    bridge_sync_io: bool = False,
    detect_sql: bool = False,
    clock: VirtualClock | None = None,
) -> AsyncDporScheduler:
    engine = make_dpor_engine(num_threads=num_tasks, preemption_bound=2, max_branches=1000, max_executions=10)
    execution = engine.begin_execution()
    return AsyncDporScheduler(
        engine,
        execution,
        num_tasks,
        deadlock_timeout=0.5,
        bridge_sync_io=bridge_sync_io,
        detect_sql=detect_sql,
        virtual_clock=clock,
    )


def _set_context(scheduler: Any, task_id: int) -> tuple[Any, Any]:
    return _scheduler_var.set(scheduler), _task_id_var.set(task_id)


def _reset_context(tokens: tuple[Any, Any]) -> None:
    sched_tok, tid_tok = tokens
    _scheduler_var.reset(sched_tok)
    _task_id_var.reset(tid_tok)


def _cleanup_task_ctx(scheduler: AsyncDporScheduler, task_id: int) -> None:
    pop_task_dpor_context(scheduler._task_ctx_tokens.pop(task_id, None))
    _scheduler_var.set(None)
    _task_id_var.set(None)


# ---------------------------------------------------------------------------
# 1. _CooperativeAsyncLock.acquire() cancellation & immediate ownership (#25)
# ---------------------------------------------------------------------------


def test_cooperative_lock_cancel_during_wait_until_scheduled_does_not_leak() -> None:
    """Cancelling acquire() during wait_until_scheduled_after_block() must release _lock."""

    async def scenario() -> None:
        _patch_asyncio_lock()
        try:
            sched = _FakeScheduler(num_tasks=2)
            lock = _CooperativeAsyncLock()
            t0 = _set_context(sched, 0)
            try:
                await lock.acquire()
            finally:
                _reset_context(t0)

            entered_wait = asyncio.Event()

            async def _cancel_wait(_tid: int, _reason: str) -> None:
                entered_wait.set()
                await asyncio.Event().wait()

            sched.wait_after_block_hook = _cancel_wait

            async def waiter() -> None:
                tok = _set_context(sched, 1)
                try:
                    await lock.acquire()
                finally:
                    _reset_context(tok)

            waiter_task = asyncio.create_task(waiter())
            await asyncio.sleep(0)
            await asyncio.sleep(0)

            t0 = _set_context(sched, 0)
            try:
                lock.release()
            finally:
                _reset_context(t0)

            await entered_wait.wait()
            waiter_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter_task

            assert not lock._lock.locked(), f"lock leaked locked={lock._lock.locked()} owner={lock._owner!r}"
            assert lock._owner is None
            assert lock not in _async_task_held_locks.get(1, set())
        finally:
            _reset_async_lock_state()
            _unpatch_asyncio_lock()

    asyncio.run(scenario())


def test_cooperative_lock_records_ownership_before_wait_until_scheduled() -> None:
    """Ownership and held-locks must be recorded immediately once _lock.acquire() succeeds."""

    async def scenario() -> None:
        _patch_asyncio_lock()
        try:
            sched = _FakeScheduler(num_tasks=2)
            lock = _CooperativeAsyncLock()
            observed: dict[str, Any] = {}

            t0 = _set_context(sched, 0)
            try:
                await lock.acquire()
            finally:
                _reset_context(t0)

            async def _inspect(_tid: int, _reason: str) -> None:
                observed["owner"] = lock._owner
                observed["held"] = lock in _async_task_held_locks.get(1, set())

            sched.wait_after_block_hook = _inspect

            async def waiter() -> None:
                tok = _set_context(sched, 1)
                try:
                    await lock.acquire()
                finally:
                    _reset_context(tok)

            waiter_task = asyncio.create_task(waiter())
            await asyncio.sleep(0)
            await asyncio.sleep(0)

            t0 = _set_context(sched, 0)
            try:
                lock.release()
            finally:
                _reset_context(t0)

            await waiter_task
            assert observed == {"owner": 1, "held": True}
        finally:
            _reset_async_lock_state()
            _unpatch_asyncio_lock()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 2. _CooperativeAsyncBarrier (#26)
# ---------------------------------------------------------------------------


def test_cooperative_barrier_reset_breaks_parked_waiters() -> None:
    """reset() must make already-parked waiters raise BrokenBarrierError."""

    async def scenario() -> None:
        _patch_asyncio_semaphore_barrier()
        try:
            sched = _FakeScheduler(num_tasks=2)
            barrier = _CooperativeAsyncBarrier(2)

            async def waiter() -> int:
                tok = _set_context(sched, 0)
                try:
                    return await barrier.wait()
                finally:
                    _reset_context(tok)

            task = asyncio.create_task(waiter())
            await asyncio.sleep(0)
            await asyncio.sleep(0)

            tok = _set_context(sched, 1)
            try:
                await barrier.reset()
            finally:
                _reset_context(tok)

            with pytest.raises(asyncio.BrokenBarrierError):
                await task
        finally:
            _reset_async_lock_state()
            _unpatch_asyncio_semaphore_barrier()

    asyncio.run(scenario())


def test_cooperative_barrier_abort_after_completion_does_not_break_completed_waiter() -> None:
    """abort() called after a generation completes must not spuriously break its waiters."""

    async def scenario() -> None:
        _patch_asyncio_semaphore_barrier()
        try:
            sched = _FakeScheduler(num_tasks=3)
            barrier = _CooperativeAsyncBarrier(2)
            woken_released = asyncio.Event()

            async def _hold_before_resume(_tid: int, _reason: str) -> None:
                await woken_released.wait()

            sched.wait_after_block_hook = _hold_before_resume

            async def party(tid: int) -> int:
                tok = _set_context(sched, tid)
                try:
                    return await barrier.wait()
                finally:
                    _reset_context(tok)

            t0 = asyncio.create_task(party(0))
            await asyncio.sleep(0)
            await asyncio.sleep(0)

            # Party 1 completes generation 0 and wakes party 0.
            idx1 = await party(1)
            assert idx1 == 1
            await asyncio.sleep(0)

            # Now abort the barrier for the *next* generation before party 0 resumes.
            tok2 = _set_context(sched, 2)
            try:
                await barrier.abort()
            finally:
                _reset_context(tok2)

            woken_released.set()
            idx0 = await t0
            assert idx0 == 0
        finally:
            _reset_async_lock_state()
            _unpatch_asyncio_semaphore_barrier()

    asyncio.run(scenario())


def test_cooperative_barrier_cancel_completed_waiter_does_not_corrupt_next_generation() -> None:
    """Cancelling a woken gen-0 waiter must not decrement gen-1's waiting count."""

    async def scenario() -> None:
        _patch_asyncio_semaphore_barrier()
        try:
            sched = _FakeScheduler(num_tasks=3)
            barrier = _CooperativeAsyncBarrier(2)
            gen0_woken = asyncio.Event()

            async def _hold_gen0(tid: int, _reason: str) -> None:
                if tid == 0:
                    gen0_woken.set()
                    await asyncio.Event().wait()

            sched.wait_after_block_hook = _hold_gen0

            async def party(tid: int) -> int:
                tok = _set_context(sched, tid)
                try:
                    return await barrier.wait()
                finally:
                    _reset_context(tok)

            t0 = asyncio.create_task(party(0))
            await asyncio.sleep(0)
            await asyncio.sleep(0)

            # Complete generation 0.
            await party(1)
            await gen0_woken.wait()

            # Start generation 1 with party 2 parked.
            t2 = asyncio.create_task(party(2))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert barrier.n_waiting == 1

            # Cancel the woken gen-0 waiter; gen-1 count must stay 1.
            t0.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t0

            assert barrier.n_waiting == 1
            t2.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t2
        finally:
            _reset_async_lock_state()
            _unpatch_asyncio_semaphore_barrier()

    asyncio.run(scenario())


def test_cooperative_barrier_action_callback_invoked_once_per_generation() -> None:
    """_CooperativeAsyncBarrier must accept action= and run it once per completed generation."""

    async def scenario() -> None:
        _patch_asyncio_semaphore_barrier()
        try:
            sched = _FakeScheduler(num_tasks=2)
            calls: list[int] = []

            def on_trip() -> None:
                calls.append(1)

            barrier = _CooperativeAsyncBarrier(2, action=on_trip)  # type: ignore[call-arg]

            async def party(tid: int) -> None:
                tok = _set_context(sched, tid)
                try:
                    await barrier.wait()
                    await barrier.wait()
                finally:
                    _reset_context(tok)

            await asyncio.gather(party(0), party(1))
            assert len(calls) == 2
        finally:
            _reset_async_lock_state()
            _unpatch_asyncio_semaphore_barrier()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 3. _internal_error masking and timeout error overwrites (#27)
# ---------------------------------------------------------------------------


def test_async_dpor_run_all_does_not_mask_internal_error() -> None:
    """AsyncDporScheduler.run_all() must raise _internal_error even when _error is DeadlockError."""

    async def scenario() -> None:
        scheduler = _make_real_scheduler(num_tasks=1)
        internal_exc = RuntimeError("internal scheduler boom")
        scheduler._internal_error = internal_exc
        scheduler._error = DeadlockError("secondary deadlock", "t0 -> t0")

        async def noop() -> None:
            return None

        with pytest.raises(RuntimeError, match="internal scheduler boom") as exc_info:
            await scheduler.run_all([noop], timeout=0.5)
        assert exc_info.value is internal_exc

    asyncio.run(scenario())


def test_timeout_handlers_do_not_overwrite_existing_error() -> None:
    """Timeout/all-waiting handlers must preserve an existing non-timeout self._error."""

    async def scenario() -> None:
        original = ValueError("original worker error")

        dpor_sched = _make_real_scheduler(num_tasks=2)
        dpor_sched._error = original
        async with dpor_sched._condition:
            dpor_sched._handle_timeout(0, marker="m")
        assert dpor_sched._error is original

        base_sched = InterleavedLoop(deadlock_timeout=0.1)
        base_sched._num_tasks = 2
        base_sched._error = original
        async with base_sched._condition:
            base_sched._handle_timeout(0, marker="m")
        assert base_sched._error is original

        async with base_sched._condition:
            base_sched._handle_all_waiting_deadlock(0, marker="m")
        assert base_sched._error is original

    asyncio.run(scenario())


def test_sleep_until_timeout_does_not_overwrite_existing_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """sleep_until() TimeoutError handlers must not clobber an already-set self._error."""

    async def scenario() -> None:
        original = ValueError("prior error")

        async def _fail_with_prior(sched: Any, awaitable: Any, timeout: float | None = None) -> Any:
            _ = timeout
            if asyncio.iscoroutine(awaitable):
                awaitable.close()
            sched._error = original
            raise TimeoutError

        # AsyncDporScheduler.sleep_until
        clock = VirtualClock()
        dpor_sched = _make_real_scheduler(num_tasks=2, clock=clock)
        monkeypatch.setattr(
            async_dpor_mod,
            "frontrun_wait_for",
            lambda aw, timeout=None: _fail_with_prior(dpor_sched, aw, timeout),
        )
        await dpor_sched.sleep_until(0, duration=1.0)
        assert dpor_sched._error is original

        # _ReplayAsyncScheduler.sleep_until
        import frontrun._async_dpor_replay as replay_mod

        replay_sched = _ReplayAsyncScheduler([0, 1], num_tasks=2, virtual_clock=VirtualClock())
        monkeypatch.setattr(
            replay_mod,
            "frontrun_wait_for",
            lambda aw, timeout=None: _fail_with_prior(replay_sched, aw, timeout),
        )
        await replay_sched.sleep_until(0, duration=1.0)
        assert replay_sched._error is original

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 4. on_task_yielded clears _current_task / _current_path_id when None (#28)
# ---------------------------------------------------------------------------


def test_on_task_yielded_clears_current_task_and_path_id_when_schedule_returns_none() -> None:
    """When _schedule_next() returns None, _current_task and _current_path_id must be cleared."""

    async def scenario() -> None:
        scheduler = _make_real_scheduler(num_tasks=2)
        scheduler._current_task = 0
        scheduler._current_path_id = 7
        scheduler._current_task_consumed = True
        scheduler._active_path_ids[0] = 7
        scheduler._schedule_next = lambda: None  # type: ignore[method-assign]

        scheduler.on_task_yielded(0)

        assert scheduler._current_task is None
        assert scheduler._current_path_id is None

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 5. Stale kick_stalled_schedule from on_task_suspended (#29)
# ---------------------------------------------------------------------------


def test_stale_kick_from_on_task_suspended_does_not_kick_resumed_task() -> None:
    """A kick queued by on_task_suspended() must be a no-op if the task already resumed."""

    async def scenario() -> None:
        scheduler = _make_real_scheduler(num_tasks=2, bridge_sync_io=True)
        scheduler._active_path_ids[0] = 42
        schedule_calls = 0
        orig_schedule_next = scheduler._schedule_next

        def _counting_schedule_next() -> int | None:
            nonlocal schedule_calls
            schedule_calls += 1
            return orig_schedule_next()

        scheduler._schedule_next = _counting_schedule_next  # type: ignore[method-assign]

        pending: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        scheduler.on_task_suspended(0, pending)
        scheduler.on_task_resumed(0)

        # Let the scheduled kick task execute.
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert scheduler._active_path_ids.get(0) == 42
        assert schedule_calls == 0

    asyncio.run(scenario())


def test_on_task_suspended_kick_tasks_cancelled_on_run_all_cleanup() -> None:
    """Pending kick tasks created by on_task_suspended() must be cancelled in run_all cleanup."""

    async def scenario() -> None:
        scheduler = _make_real_scheduler(num_tasks=1, bridge_sync_io=True)
        kick_started = asyncio.Event()
        kick_cancelled = False
        created_kick: asyncio.Task[None] | None = None

        async def _blocking_kick(_tid: int) -> None:
            nonlocal kick_cancelled, created_kick
            created_kick = asyncio.current_task()
            kick_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                kick_cancelled = True
                raise

        scheduler.kick_stalled_schedule = _blocking_kick  # type: ignore[method-assign]

        async def worker() -> None:
            pending: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            scheduler.on_task_suspended(0, pending)
            await kick_started.wait()
            scheduler.on_task_resumed(0)

        await scheduler.run_all([worker], timeout=0.5)
        assert created_kick is not None
        assert created_kick.done()
        assert kick_cancelled is True

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 6. explore_async_random classifies DeadlockError properly (#30)
# ---------------------------------------------------------------------------


def test_explore_async_random_classifies_deadlock_error() -> None:
    """explore_async_random must report DeadlockError via its deadlock branch, not 'Task crash'."""

    async def scenario() -> None:
        async def deadlock_task(_state: object) -> None:
            sched = _scheduler_var.get()
            assert sched is not None
            await sched._report_error(DeadlockError("Async lock deadlock detected: t0 -> t1 -> t0", "t0 -> t1 -> t0"))
            await asyncio.sleep(0)

        result = await explore_async_random(
            setup=object,
            tasks=[deadlock_task, deadlock_task],
            invariant=lambda _s: True,
            max_attempts=1,
            seed=42,
        )
        assert result.property_holds is False
        assert "Deadlock detected" in result.explanation
        assert "Task crash" not in result.explanation

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 7. _ReplayAsyncScheduler._naturally_timeout_blocked (#32)
# ---------------------------------------------------------------------------


def test_replay_scheduler_treats_naturally_timeout_blocked_as_blocked() -> None:
    """_ReplayAsyncScheduler must include _naturally_timeout_blocked in _blocked_tasks()."""

    async def scenario() -> None:
        scheduler = _ReplayAsyncScheduler([0, 1], num_tasks=2, virtual_clock=VirtualClock())
        scheduler.add_timeout_deadline(0, 10.0, object())
        pending: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        scheduler.on_task_suspended(0, pending)

        assert 0 in scheduler._naturally_timeout_blocked
        assert 0 in scheduler._blocked_tasks()
        scheduler._advance()
        assert scheduler._current_task == 1

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 8. _CooperativeAsyncSemaphore FIFO handoff & deadlock detection (#33)
# ---------------------------------------------------------------------------


def test_cooperative_semaphore_preserves_fifo_handoff() -> None:
    """A newcomer must not steal a permit handed off to a queued FIFO waiter."""

    async def scenario() -> None:
        _patch_asyncio_semaphore_barrier()
        try:
            sched = _FakeScheduler(num_tasks=3)
            sem = _CooperativeAsyncSemaphore(1)
            order: list[int] = []

            t0 = _set_context(sched, 0)
            try:
                await sem.acquire()
            finally:
                _reset_context(t0)

            async def waiter1() -> None:
                tok = _set_context(sched, 1)
                try:
                    await sem.acquire()
                    order.append(1)
                    sem.release()
                finally:
                    _reset_context(tok)

            w1 = asyncio.create_task(waiter1())
            await asyncio.sleep(0)
            await asyncio.sleep(0)

            # Release hands off to waiter 1; before yielding to the event loop,
            # newcomer 2 immediately tries to acquire synchronously.
            t0 = _set_context(sched, 0)
            try:
                sem.release()
            finally:
                _reset_context(t0)

            t2 = _set_context(sched, 2)
            try:
                coro2 = sem.acquire()
                try:
                    # On current buggy code, self._value == 1 lets task 2 steal
                    # the permit synchronously without parking.
                    coro2.send(None)
                except StopIteration:
                    order.append(2)
                    sem.release()
                else:
                    # Task 2 properly parked behind waiter 1 instead of stealing
                    # the permit synchronously. Close the manually stepped
                    # coroutine and drive task 2 normally as a task to verify
                    # full FIFO completion order.
                    coro2.close()

                    async def _finish_newcomer() -> None:
                        tok = _set_context(sched, 2)
                        try:
                            await sem.acquire()
                            order.append(2)
                            sem.release()
                        finally:
                            _reset_context(tok)

                    w2 = asyncio.create_task(_finish_newcomer())
                    await asyncio.wait_for(asyncio.gather(w1, w2), timeout=0.5)
                    assert order == [1, 2], f"permit stolen by newcomer: order={order}"
                    return
            finally:
                _reset_context(t2)

            await asyncio.wait_for(w1, timeout=0.5)
            assert order == [1, 2], f"permit stolen by newcomer: order={order}"
        finally:
            _reset_async_lock_state()
            _unpatch_asyncio_semaphore_barrier()

    asyncio.run(scenario())


def test_cooperative_semaphore_registers_wait_for_graph_deadlock_edges() -> None:
    """Semaphore(1) + Lock cycle must raise DeadlockError via WaitForGraph."""

    async def scenario() -> None:
        _patch_asyncio_lock()
        _patch_asyncio_semaphore_barrier()
        try:
            sched = _FakeScheduler(num_tasks=2)
            sem = _CooperativeAsyncSemaphore(1)
            lock = _CooperativeAsyncLock()
            both_acquired_first = asyncio.Barrier(2)

            async def task0() -> None:
                tok = _set_context(sched, 0)
                try:
                    await sem.acquire()
                    await both_acquired_first.wait()
                    await lock.acquire()
                finally:
                    _reset_context(tok)

            async def task1() -> None:
                tok = _set_context(sched, 1)
                try:
                    await lock.acquire()
                    await both_acquired_first.wait()
                    await sem.acquire()
                finally:
                    _reset_context(tok)

            with pytest.raises(DeadlockError):
                await asyncio.wait_for(asyncio.gather(task0(), task1()), timeout=0.2)
        finally:
            _reset_async_lock_state()
            _unpatch_asyncio_semaphore_barrier()
            _unpatch_asyncio_lock()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 9. _advance_and_pause() drains woken lock waiters before yielding (#34)
# ---------------------------------------------------------------------------


def test_advance_and_pause_after_lock_release_unblocks_woken_waiter() -> None:
    """Woken lock waiters must be unblocked before on_task_yielded schedules the next step."""

    async def scenario() -> None:
        _patch_asyncio_lock()
        try:
            sched = _FakeScheduler(num_tasks=2)
            lock = _CooperativeAsyncLock()
            waiter_blocked_at_yield: dict[str, bool] = {}

            t0 = _set_context(sched, 0)
            try:
                await lock.acquire()
            finally:
                _reset_context(t0)

            async def waiter() -> None:
                tok = _set_context(sched, 1)
                try:
                    await lock.acquire()
                finally:
                    _reset_context(tok)

            w_task = asyncio.create_task(waiter())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert 1 in sched.execution.blocked

            def _check_unblocked(_tid: int) -> None:
                waiter_blocked_at_yield["blocked"] = 1 in sched.execution.blocked
                waiter_blocked_at_yield["lock_blocked"] = 1 in sched._lock_blocked

            sched.on_yielded_hook = _check_unblocked

            t0 = _set_context(sched, 0)
            try:
                lock.release()
                await _advance_and_pause(sched, 0, ("after_release", 0), force=True)
            finally:
                _reset_context(t0)

            await asyncio.wait_for(w_task, timeout=0.5)
            assert waiter_blocked_at_yield == {"blocked": False, "lock_blocked": False}
        finally:
            _reset_async_lock_state()
            _unpatch_asyncio_lock()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 10. _async_virtual_timeouts.py (MEDIUM)
# ---------------------------------------------------------------------------


def test_virtual_timeout_zero_registers_in_deadlines_until_fired() -> None:
    """asyncio.timeout(0) must register in _deadlines until it fires so _in_virtual_timed_wait is True."""

    async def scenario() -> None:
        clock = VirtualClock()
        sched = _FakeScheduler(num_tasks=1, virtual_clock=clock)
        _patch_asyncio_timeouts()
        tok = _set_context(sched, 0)
        try:
            async with asyncio.timeout(0):
                assert async_cooperative._in_virtual_timed_wait(sched, 0) is True
        finally:
            _reset_context(tok)
            _unpatch_asyncio_timeouts()

    asyncio.run(scenario())


def test_virtual_wait_for_keeps_pause_depth_during_inner_cancellation_cleanup() -> None:
    """_virtual_asyncio_wait_for must keep _in_scheduler_pause elevated while cancelling inner."""

    async def scenario() -> None:
        clock = VirtualClock()
        sched = _FakeScheduler(num_tasks=1, virtual_clock=clock)
        started = asyncio.Event()
        cleanup_depths: list[int] = []

        async def inner() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cleanup_depths.append(_in_scheduler_pause.get())
                await asyncio.sleep(0)
                raise

        tok = _set_context(sched, 0)
        try:
            base_depth = _in_scheduler_pause.get()
            task = asyncio.create_task(_virtual_asyncio_wait_for(inner(), 1.0))
            await started.wait()
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert cleanup_depths, "inner CancelledError handler never ran"
            assert cleanup_depths[0] > base_depth
        finally:
            _reset_context(tok)

    asyncio.run(scenario())


def test_patch_asyncio_sleep_and_timeouts_cover_submodule_aliases() -> None:
    """_patch_asyncio_sleep/_patch_asyncio_timeouts must patch asyncio.tasks.* and asyncio.timeouts.*."""
    orig_tasks_sleep = asyncio.tasks.sleep
    orig_tasks_wait_for = asyncio.tasks.wait_for
    orig_timeouts_timeout = asyncio.timeouts.timeout
    orig_timeouts_timeout_at = asyncio.timeouts.timeout_at

    _patch_asyncio_sleep()
    _patch_asyncio_timeouts()
    try:
        assert asyncio.tasks.sleep is virtual_timeouts._cooperative_async_sleep
        assert asyncio.tasks.wait_for is virtual_timeouts._virtual_asyncio_wait_for
        assert asyncio.timeouts.timeout is virtual_timeouts._virtual_timeout_context
        assert asyncio.timeouts.timeout_at is virtual_timeouts._virtual_timeout_at_context
    finally:
        _unpatch_asyncio_timeouts()
        _unpatch_asyncio_sleep()

    assert asyncio.tasks.sleep is orig_tasks_sleep
    assert asyncio.tasks.wait_for is orig_tasks_wait_for
    assert asyncio.timeouts.timeout is orig_timeouts_timeout
    assert asyncio.timeouts.timeout_at is orig_timeouts_timeout_at


# ---------------------------------------------------------------------------
# 11. _CooperativeAsyncEvent.__repr__ & _release_task_async_locks (MEDIUM)
# ---------------------------------------------------------------------------


def test_cooperative_event_repr_does_not_mutate_dpor_state() -> None:
    """__repr__() on _CooperativeAsyncEvent must not report accesses or sync edges."""

    async def scenario() -> None:
        sched = _FakeScheduler(num_tasks=1)
        event = _CooperativeAsyncEvent()
        tok = _set_context(sched, 0)
        try:
            event.set()
            sched.access_events.clear()
            sched.sync_events.clear()

            text = repr(event)
            assert "True" in text
            assert sched.access_events == []
            assert sched.sync_events == []
        finally:
            _reset_context(tok)

    asyncio.run(scenario())


def test_release_task_async_locks_reports_lock_release_sync_edge() -> None:
    """_release_task_async_locks() must report lock_release sync edges for force-released locks."""

    async def scenario() -> None:
        _patch_asyncio_lock()
        try:
            sched = _FakeScheduler(num_tasks=1)
            lock = _CooperativeAsyncLock()
            tok = _set_context(sched, 0)
            try:
                await lock.acquire()
                sched.sync_events.clear()
                _release_task_async_locks(0)
                assert any(ev[0] == 0 and ev[1] == "lock_release" for ev in sched.sync_events)
            finally:
                _reset_context(tok)
        finally:
            _reset_async_lock_state()
            _unpatch_asyncio_lock()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 12. AsyncDporScheduler.acquire_row_locks() deadlock sets _error / _on_error_set
# ---------------------------------------------------------------------------


def test_acquire_row_locks_sync_cycle_sets_error_and_calls_on_error_set() -> None:
    """acquire_row_locks() raising DeadlockError must set self._error and call _on_error_set()."""

    async def scenario() -> None:
        _patch_asyncio_lock()
        try:
            scheduler = _make_real_scheduler(num_tasks=2)
            graph = async_cooperative._async_wait_graph
            assert graph is not None
            called = False
            orig_on_error_set = scheduler._on_error_set

            def _spy_on_error_set() -> None:
                nonlocal called
                called = True
                orig_on_error_set()

            scheduler._on_error_set = _spy_on_error_set  # type: ignore[method-assign]

            scheduler.acquire_row_locks(0, ["r1"])
            scheduler.acquire_row_locks(1, ["r2"])
            graph.add_waiting(1, scheduler._row_lock_int_id("r1"), kind="row_lock")

            with pytest.raises(DeadlockError):
                scheduler.acquire_row_locks(0, ["r2"])

            assert isinstance(scheduler._error, DeadlockError)
            assert called is True
        finally:
            _reset_async_lock_state()
            _unpatch_asyncio_lock()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 13. _io_reporter caching, _flush_pending_io path_id, PYTHONHASHSEED determinism
# ---------------------------------------------------------------------------


def test_io_reporter_caches_register_resource_group() -> None:
    """_io_reporter() must cache register_resource_group() calls per resource/group."""

    async def scenario() -> None:
        scheduler = _make_real_scheduler(num_tasks=1, detect_sql=True)
        spy = _FakeEngine()
        scheduler.engine = spy
        scheduler._setup_task_context(0)
        try:
            reporter = _io_reporter_var.get()
            assert callable(reporter)
            reporter("sql:users:1", "write")
            reporter("sql:users:1", "read")
            assert len(spy.registered_groups) == 1
        finally:
            _cleanup_task_ctx(scheduler, 0)

    asyncio.run(scenario())


def test_flush_pending_io_uses_explicit_path_id_attribution() -> None:
    """_flush_pending_io() must attribute buffered accesses to the task's pinned path_id."""

    async def scenario() -> None:
        scheduler = _make_real_scheduler(num_tasks=1, detect_sql=True)
        spy = _FakeEngine()
        scheduler.engine = spy
        scheduler._active_path_ids[0] = 3
        with scheduler._pending_io_lock:
            scheduler._pending_io[0].append((12345, "write"))

        scheduler._flush_pending_io(0)

        assert spy.synced_io_at == [(scheduler.execution, 0, 12345, "write", 3)]
        assert spy.synced_io == []

    asyncio.run(scenario())


def test_await_scheduler_default_extension_seed_independent_of_hash_seed() -> None:
    """AwaitScheduler default extension_seed must not depend on salted hash()."""
    src = inspect.getsource(AwaitScheduler.__init__)
    assert "hash(tuple(schedule))" not in src


def test_explore_async_random_seen_schedules_does_not_use_salted_hash() -> None:
    """async_shuffler.explore_async_random must not store Python's salted hash(tuple(schedule))."""
    src = inspect.getsource(async_shuffler_mod.explore_async_random)
    assert "hash(tuple(schedule))" not in src
