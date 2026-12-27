"""Deterministic regression tests (red-phase TDD) for PR #293 async runtime findings."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from frontrun import _async_cooperative, async_scheduler
from frontrun._async_autopause import _in_scheduler_pause, _scheduler_var, _task_id_var
from frontrun._async_cooperative import (
    _CooperativeAsyncBoundedSemaphore,
    _CooperativeAsyncLock,
    _in_real_timed_wait,
    _real_asyncio_sleep,
)
from frontrun._async_dpor_replay import _ReplayAsyncScheduler
from frontrun._async_row_locks import AsyncRowLockProtocol
from frontrun._deadlock import WaitForGraph
from frontrun._dpor_core import RowLockRegistry
from frontrun._virtual_clock import VirtualClock
from frontrun.async_scheduler import frontrun_wait_for


class _RecordingExecution:
    def __init__(self) -> None:
        self.blocked: set[int] = set()
        self.unblock_calls: list[int] = []

    def block_thread(self, task_id: int) -> None:
        self.blocked.add(task_id)

    def unblock_thread(self, task_id: int) -> None:
        self.unblock_calls.append(task_id)
        self.blocked.discard(task_id)


class _DummyAsyncScheduler:
    def __init__(self, num_tasks: int = 2) -> None:
        self.engine = object()
        self.execution = _RecordingExecution()
        self._finished = False
        self._error: BaseException | None = None
        self._event_blocked: set[int] = set()
        self._lock_blocked: dict[int, int] = {}
        self._num_engine_tasks = num_tasks
        self._deadlines: Any = None

    def report_task_sync(self, _task_id: int, _kind: str, _sync_id: int) -> None:
        return None

    def report_task_first_access(self, _task_id: int, _key: Any, _kind: str) -> None:
        return None

    async def kick_stalled_schedule(self, _task_id: int) -> None:
        return None

    async def wait_until_scheduled_after_block(self, _task_id: int, _reason: str) -> None:
        return None

    async def _report_error(self, error: BaseException) -> None:
        self._error = error


def test_async_bounded_semaphore_over_release_during_pending_handoff_raises() -> None:
    """A second release() while a handoff permit is pending in _granted must raise ValueError."""

    async def scenario() -> None:
        scheduler = _DummyAsyncScheduler(num_tasks=2)
        sem = _CooperativeAsyncBoundedSemaphore(1)
        prev_sched = _scheduler_var.set(scheduler)
        prev_tid = _task_id_var.set(0)
        prev_pause = _in_scheduler_pause.set(1)
        waiter_task: asyncio.Task[bool] | None = None
        try:
            await sem.acquire()

            async def waiter() -> bool:
                _task_id_var.set(1)
                return await sem.acquire()

            waiter_task = asyncio.create_task(waiter())
            await _real_asyncio_sleep(0)
            assert len(sem._waiters) == 1

            # First release hands off the sole permit into _granted; _value remains 0.
            sem.release()
            assert sem._value == 0
            assert len(sem._granted) == 1

            # Second release exceeds the bound of 1 even before waiter resumes.
            with pytest.raises(ValueError):
                sem.release()
        finally:
            if waiter_task is not None and not waiter_task.done():
                waiter_task.cancel()
                try:
                    await waiter_task
                except BaseException:
                    pass
            _in_scheduler_pause.reset(prev_pause)
            _task_id_var.reset(prev_tid)
            _scheduler_var.reset(prev_sched)
            _async_cooperative._async_parked_semaphores.discard(sem)
            _async_cooperative._async_task_held_semaphores.clear()

    asyncio.run(scenario())


def test_async_lock_acquire_rechecks_locked_after_kick_stalled_schedule() -> None:
    """If holder releases and a 3rd task re-locks during kick_stalled_schedule, waiter stays blocked."""

    async def scenario() -> None:
        lock = _CooperativeAsyncLock()
        observed_blocked: bool | None = None
        observed_lock_blocked: int | None = None

        class _RacingScheduler(_DummyAsyncScheduler):
            async def kick_stalled_schedule(self, task_id: int) -> None:
                nonlocal observed_blocked, observed_lock_blocked
                assert task_id in self.execution.blocked
                assert self._lock_blocked.get(task_id) == 0
                # Holder (task 0) releases, waking task 1 and clearing _lock_blocked[1].
                lock.release()
                # Task 2 immediately acquires the underlying lock before task 1 reaches
                # ``await self._lock.acquire()``.
                assert not lock._lock.locked()
                await lock._lock.acquire()
                lock._owner = 2
                # Snapshot blocking state right as task 1 is about to await self._lock.acquire().
                orig_acquire = lock._lock.acquire

                async def _spy_acquire() -> bool:
                    nonlocal observed_blocked, observed_lock_blocked
                    observed_blocked = task_id in self.execution.blocked
                    observed_lock_blocked = self._lock_blocked.get(task_id)
                    # Release from task 2 shortly after so the test terminates cleanly.
                    loop = asyncio.get_running_loop()
                    loop.call_soon(lock.release)
                    return await orig_acquire()

                lock._lock.acquire = _spy_acquire  # type: ignore[method-assign]

        scheduler = _RacingScheduler(num_tasks=3)
        prev_graph = _async_cooperative._async_wait_graph
        _async_cooperative._async_wait_graph = WaitForGraph()
        prev_sched = _scheduler_var.set(scheduler)
        prev_tid = _task_id_var.set(0)
        prev_pause = _in_scheduler_pause.set(1)
        try:
            # Task 0 holds the lock.
            await lock.acquire()
            assert lock._owner == 0

            # Task 1 contends on the lock and experiences the kick-window race.
            _task_id_var.set(1)
            await lock.acquire()

            assert observed_blocked is True, (
                "waiter task must remain engine-blocked when entering self._lock.acquire() after re-lock"
            )
            assert observed_lock_blocked == 2, (
                "waiter task must be recorded in scheduler._lock_blocked pointing at the new holder"
            )
        finally:
            _in_scheduler_pause.reset(prev_pause)
            _task_id_var.reset(prev_tid)
            _scheduler_var.reset(prev_sched)
            _async_cooperative._async_wait_graph = prev_graph
            _async_cooperative._async_task_held_locks.clear()

    asyncio.run(scenario())


def test_replay_async_scheduler_sleep_until_does_not_skip_past_fired_timeout() -> None:
    """After firing another task's timeout at t=5.0, sleep_until must yield instead of advancing to t=10.0."""

    async def scenario() -> None:
        clock = VirtualClock()
        start = clock.now()
        scheduler = _ReplayAsyncScheduler(
            schedule=[1, 0],
            num_tasks=2,
            deadlock_timeout=2.0,
            virtual_clock=clock,
        )
        observed_time: float | None = None

        class _CancelToken:
            def __init__(self, target: asyncio.Task[None]) -> None:
                self._target = target

            def fire(self) -> None:
                self._target.cancel()

        async def task1_body() -> None:
            nonlocal observed_time
            current = asyncio.current_task()
            assert current is not None
            token = _CancelToken(current)
            scheduler.add_timeout_deadline(1, start + 5.0, token)
            try:
                await scheduler.sleep_until(1, duration=100.0)
            except asyncio.CancelledError:
                observed_time = clock.now()
            finally:
                scheduler.remove_timeout_deadline(1, token)
                await scheduler._mark_done(1)

        async def task0_body() -> None:
            try:
                await scheduler.sleep_until(0, duration=10.0)
            finally:
                await scheduler._mark_done(0)

        t1 = asyncio.create_task(task1_body())
        t0 = asyncio.create_task(task0_body())
        await asyncio.gather(t1, t0)

        assert observed_time == start + 5.0, (
            f"expected timeout handler to observe t={start + 5.0}, got t={observed_time}"
        )

    asyncio.run(scenario())


def test_in_real_timed_wait_detects_ready_timeout_handle() -> None:
    """_in_real_timed_wait() must detect a non-cancelled Timeout._on_timeout handle already moved to loop._ready."""

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        ready_handle: asyncio.Handle | None = None
        async with asyncio.timeout(10.0) as cm:
            # Cancel the scheduled handle so it is ignored in loop._scheduled,
            # and place a live Timeout._on_timeout handle in loop._ready.
            orig_handle = cm._timeout_handler  # type: ignore[attr-defined]
            assert orig_handle is not None
            orig_handle.cancel()
            ready_handle = asyncio.Handle(cm._on_timeout, (), loop)  # type: ignore[attr-defined]
            loop._ready.append(ready_handle)  # type: ignore[attr-defined]
            try:
                assert _in_real_timed_wait() is True
            finally:
                ready_handle.cancel()

    asyncio.run(scenario())


def test_frontrun_wait_for_no_spurious_yield_when_cancelling_without_must_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """frontrun_wait_for must not call _real_asyncio_sleep(0) when cancelling() > 0 but _must_cancel is False."""
    sleep_calls: list[float] = []

    async def _spy_sleep(delay: float, result: Any = None) -> Any:
        sleep_calls.append(delay)
        return await _real_asyncio_sleep(delay, result)

    monkeypatch.setattr(async_scheduler, "_real_asyncio_sleep", _spy_sleep)

    async def scenario() -> None:
        started = asyncio.Event()
        gate = asyncio.Event()
        checked: dict[str, Any] = {}

        async def ready_coro() -> str:
            return "ok"

        async def worker() -> None:
            task = asyncio.current_task()
            assert task is not None
            try:
                started.set()
                await gate.wait()
            except asyncio.CancelledError:
                checked["cancelling"] = task.cancelling()
                checked["must_cancel"] = getattr(task, "_must_cancel", False)
                checked["result"] = await frontrun_wait_for(ready_coro(), timeout=1.0)
                raise

        t = asyncio.create_task(worker())
        await started.wait()
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

        assert checked["cancelling"] > 0
        assert checked["must_cancel"] is False
        assert checked["result"] == "ok"
        assert sleep_calls == [], f"unexpected spurious yield via _real_asyncio_sleep: {sleep_calls}"

    asyncio.run(scenario())


@pytest.mark.parametrize("completion", ["result", "cancel"])
def test_async_row_lock_release_skips_already_done_waiter_future(completion: str) -> None:
    """AsyncRowLockProtocol.release must not unblock waiters whose future is already done/cancelled."""

    async def scenario() -> None:
        host = _DummyAsyncScheduler(num_tasks=2)
        host._event_blocked = {1}
        host._lock_blocked = {1: 0}
        registry = RowLockRegistry()
        protocol = AsyncRowLockProtocol(host, registry)
        registry.record_acquire(0, "r1", None)

        waiter_future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        if completion == "result":
            waiter_future.set_result(None)
        else:
            waiter_future.cancel()
        protocol.waiters["r1"] = [(1, waiter_future)]

        protocol.release(0, ["r1"])

        assert 1 in host._event_blocked
        assert host._lock_blocked == {1: 0}
        assert host.execution.unblock_calls == []

    asyncio.run(scenario())
