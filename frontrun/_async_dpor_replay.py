"""Replay scheduler for async DPOR counterexample reproduction.

Async mirror of the sync ``_dpor_runtime/replay.py``: ``_ReplayAsyncScheduler``
drives the tasks along a *recorded* schedule (the ``schedule_trace`` of a
failing exploration run) instead of asking the DPOR engine at each step, so a
counterexample can be replayed deterministically.

It shares the condition-gated park/wake skeleton with the exploration scheduler
via :class:`~frontrun.async_scheduler._AsyncSchedulerBase`; only the
next-task decision differs (walking the recorded schedule through ``_advance``
rather than the engine's ``_schedule_next``).
"""

from __future__ import annotations

import asyncio
import math
import threading
from typing import Any

from frontrun import _async_cooperative
from frontrun._async_autopause import _in_scheduler_pause, _scheduler_var, _task_id_var
from frontrun._async_cooperative import (
    _real_asyncio_sleep,
    _release_task_async_locks,
)
from frontrun._async_row_locks import AsyncRowLockProtocol
from frontrun._deadlock import DeadlockError
from frontrun._dpor_core import (
    ReplayEngine,
    ReplayExecution,
    RowLockRegistry,
    advance_and_dispatch,
    advance_replay_index,
    extend_replay_schedule,
    wake_sync_id,
)
from frontrun._virtual_clock import DeadlineCoordinator, VirtualClock, WakeEvent
from frontrun.async_scheduler import SchedulerTimeoutError, _AsyncSchedulerBase, frontrun_wait_for

__all__ = ["_ReplayAsyncScheduler"]


class _ReplayAsyncScheduler(_AsyncSchedulerBase):
    """Replay a fixed schedule for async counterexample reproduction."""

    #: Watchdog error prefix distinguishes replay deadlocks from exploration.
    _deadlock_prefix = "Replay deadlock"

    def __init__(
        self,
        schedule: list[int],
        num_tasks: int,
        *,
        deadlock_timeout: float = 5.0,
        virtual_clock: VirtualClock | None = None,
        clock_actor_id: int | None = None,
        detect_sql: bool = False,
        detect_redis: bool = False,
        bridge_sync_io: bool = False,
        expected_deadlock: bool = False,
    ) -> None:
        super().__init__(deadlock_timeout=deadlock_timeout)
        self._event_loop_thread_id = threading.get_ident()
        self._replay_schedule = list(schedule)
        # Start at index 1 because schedule[0] is consumed as the initial _current_task.
        self._replay_index = 1 if schedule else 0
        self._replay_max_ops = len(self._replay_schedule) * 10 + 10_000
        self._num_replay_tasks = num_tasks
        self._num_engine_tasks = num_tasks
        # Virtual clock replay state (see AsyncDporScheduler): recorded
        # clock-actor entries in the schedule become clock advances.
        self.virtual_clock = virtual_clock
        self._clock_actor_id = clock_actor_id
        self._deadlines = DeadlineCoordinator()
        self._naturally_timeout_blocked: set[int] = set()
        self._bridge_sync_io = bridge_sync_io
        self._sleepers: dict[int, float] = {}
        # Recorded actor entries reached before any deadline was registered
        # (drift): the owed advance is performed at the next registration.
        self._pending_clock_advances = 0
        self._event_blocked: set[int] = set()  # pyright: ignore[reportIncompatibleVariableOverride]
        self._detect_sql = detect_sql
        self._detect_redis = detect_redis
        self._expected_deadlock = expected_deadlock
        self._row_lock_registry = RowLockRegistry()
        self._active_row_locks = self._row_lock_registry._active_row_locks
        self._row_lock_protocol = AsyncRowLockProtocol(self, self._row_lock_registry)
        self._lock_blocked: dict[int, int] = {}
        self._current_task: int | None = None
        self._current_task_consumed = False
        if schedule:
            first = schedule[0]
            if clock_actor_id is not None and first == clock_actor_id:
                # A leading actor entry cannot advance anything yet (no
                # deadlines registered — a stale wakeup-tree step); skip it
                # without owing an advance.
                self._current_task = None
                self._replay_index = 0
                self._advance()
                self._pending_clock_advances = 0
            else:
                self._current_task = first
        # Stubs so the patched cooperative asyncio.Lock can call
        # engine.report_sync / execution.block_thread without crashing during
        # replay using the same lock-acquire code path.
        self.engine: Any = ReplayEngine()
        self.execution: Any = ReplayExecution()

    def _blocked_tasks(self) -> set[int]:
        """Tasks unavailable on cooperative primitives or perpetual sleeps during replay."""
        perpetual = {tid for tid, deadline in self._sleepers.items() if deadline == math.inf}
        return self._event_blocked | self._naturally_timeout_blocked | self._lock_blocked.keys() | perpetual

    def _extend_schedule(self) -> bool:
        return extend_replay_schedule(
            self._replay_schedule,
            self._replay_index,
            self._replay_max_ops,
            self._num_replay_tasks,
            self._tasks_done | self._blocked_tasks(),
        )

    def _on_clock_sleep(self, event: WakeEvent) -> None:
        """Sleep-arm of a replay clock advance: drop the sleeper (no engine)."""
        self._sleepers.pop(event.actor_id, None)

    def on_task_suspended(self, task_id: int, yielded: Any = None) -> None:
        if yielded is None or (isinstance(yielded, asyncio.Future) and yielded.done()):
            return
        if self._deadlines.in_timed_wait(task_id):
            self._naturally_timeout_blocked.add(task_id)
            self.execution.block_thread(task_id)
        elif self._bridge_sync_io:
            self._event_blocked.add(task_id)
            self._notify_waiters_soon()

    def on_task_resumed(self, task_id: int) -> None:
        self._event_blocked.discard(task_id)
        if task_id in self._naturally_timeout_blocked:
            self._naturally_timeout_blocked.discard(task_id)
            self.execution.unblock_thread(task_id)

    def _on_clock_timeout(self, event: WakeEvent) -> None:
        """Timeout-arm of a replay clock advance: fire the token, scrub blocked sets."""
        fire = getattr(event.token, "fire", None)
        if fire is not None:
            fire()
        self._naturally_timeout_blocked.discard(event.actor_id)
        self._lock_blocked.pop(event.actor_id, None)
        self._event_blocked.discard(event.actor_id)

    def _replay_advance_clock(self, target: float | None = None) -> bool:
        """Advance the virtual clock during replay and wake due deadlines.

        Returns ``True`` if any timeout-kind deadline fired.
        """
        clock = self.virtual_clock
        if clock is None:
            return False
        due = advance_and_dispatch(
            self._deadlines, clock, target, on_sleep=self._on_clock_sleep, on_timeout=self._on_clock_timeout
        )
        return any(event.kind == "timeout" for event in due)

    def add_timeout_deadline(self, task_id: int, deadline: float, token: object) -> None:
        self._deadlines.add_timeout(task_id, deadline, token)
        if self._pending_clock_advances > 0:
            self._pending_clock_advances -= 1
            self._replay_advance_clock()

    def remove_timeout_deadline(self, task_id: int, token: object) -> None:
        self._deadlines.cancel(task_id, token)

    def _advance(self) -> None:
        """Advance ``_replay_index`` and ``_current_task`` to the next live actor."""
        while True:
            self._replay_index, next_actor = advance_replay_index(
                self._replay_schedule,
                self._replay_index,
                self._extend_schedule,
                self._tasks_done | self._blocked_tasks(),
            )
            if next_actor is not None and self._clock_actor_id is not None and next_actor == self._clock_actor_id:
                # Recorded clock-actor step: advance the clock and keep going.
                if self._deadlines.has_pending():
                    self._replay_advance_clock()
                else:
                    # Drift: the sleeper has not registered yet — owe the
                    # advance and perform it on registration (sleep_until).
                    self._pending_clock_advances += 1
                continue
            break
        self._current_task = next_actor
        self._current_task_consumed = False
        if next_actor is None:
            blocked = self._blocked_tasks() - self._tasks_done
            if (
                self._expected_deadlock
                and blocked
                and len(self._tasks_done | blocked) == self._num_replay_tasks
                and not self._deadlines.has_pending()
            ):
                description = "all unfinished replay tasks are blocked on modeled cooperative primitives"
                self._error = DeadlockError(f"Replay deadlock: {description}", description)
                self._on_error_set()
            else:
                self._finished = True

    async def sleep_until(self, task_id: int, deadline: float | None = None, *, duration: float | None = None) -> None:
        """Replay counterpart of ``AsyncDporScheduler.sleep_until``."""
        task = asyncio.current_task()
        cancelling_before = task.cancelling() if task is not None else 0
        depth = _in_scheduler_pause.get()
        _in_scheduler_pause.set(depth + 1)
        try:
            await _real_asyncio_sleep(0)
            self._progress += 1
            async with self._condition:
                if deadline is None:
                    if duration is None or self.virtual_clock is None:
                        raise TypeError("sleep_until needs either deadline= or duration= (with a virtual clock)")
                    deadline = float(self.virtual_clock.now()) + duration
                if self._finished or self._error:
                    return
                self._sleepers[task_id] = deadline
                self._deadlines.add_sleep(task_id, deadline, wake_sync_id(task_id))
                if self._pending_clock_advances > 0:
                    # Replay owed us an actor step that arrived before this
                    # registration (drift): perform it now.
                    self._pending_clock_advances -= 1
                    self._replay_advance_clock()
                if self._current_task == task_id:
                    self._advance()
                self._condition.notify_all()
                try:
                    while task_id in self._sleepers:
                        if self._finished or self._error:
                            return
                        if task is not None and task.cancelling() > cancelling_before:
                            # A virtual timeout fired while we were sleeping:
                            # yield immediately so asyncio delivers the
                            # CancelledError instead of advancing to our sleep
                            # deadline and swallowing the timeout.
                            await _real_asyncio_sleep(0)
                            continue
                        alive = [t for t in range(self._num_replay_tasks) if t not in self._tasks_done]
                        if alive and all(t in self._sleepers or t in self._blocked_tasks() for t in alive):
                            # Every live task is asleep or blocked: only a finite deadline can move time.
                            next_deadline = self._deadlines.next_deadline()
                            if next_deadline is not None:
                                fired_timeout = self._replay_advance_clock(next_deadline)
                                self._condition.notify_all()
                                if not fired_timeout or task_id not in self._sleepers:
                                    continue
                                # A virtual timeout fired at next_deadline while we are still sleeping:
                                # fall through to self._condition.wait() so the event loop delivers
                                # CancelledError and runs the timed-out task's handler at next_deadline
                                # before advancing time further.
                            if self._expected_deadlock:
                                description = (
                                    "all unfinished replay tasks are blocked on perpetual sleeps or primitives"
                                )
                                self._error = DeadlockError(f"Replay deadlock: {description}", description)
                                self._on_error_set()
                                self._condition.notify_all()
                                return
                        try:
                            await frontrun_wait_for(self._condition.wait(), timeout=self.deadlock_timeout)
                        except TimeoutError:
                            if self._error is None:
                                self._error = SchedulerTimeoutError(
                                    f"Replay deadlock: task {task_id} sleeping until t={deadline} was never woken"
                                )
                                self._on_error_set()
                            self._condition.notify_all()
                            return
                    if task is not None and task.cancelling() > cancelling_before:
                        await _real_asyncio_sleep(0)
                    while not (self._finished or self._error) and self._current_task != task_id:
                        if self._current_task in self._event_blocked:
                            self._advance()
                            self._condition.notify_all()
                            continue
                        try:
                            await frontrun_wait_for(self._condition.wait(), timeout=self.deadlock_timeout)
                        except TimeoutError:
                            if self._error is None:
                                self._error = SchedulerTimeoutError(
                                    f"Replay deadlock: task {task_id} woke from sleep but was never scheduled"
                                )
                                self._on_error_set()
                            self._condition.notify_all()
                            return
                    if not (self._finished or self._error):
                        self._current_task_consumed = True
                finally:
                    self._sleepers.pop(task_id, None)
                    self._deadlines.cancel_sleep(task_id)
                    self._condition.notify_all()
        finally:
            _in_scheduler_pause.set(depth)

    def should_proceed(self, task_id: Any, marker: Any = None) -> bool:
        # Schedule-drift safety net: if replay scheduled a sleeping task,
        # time must pass before it can move — jump to its deadline.
        cur = self._current_task
        if cur in self._event_blocked:
            self._advance()
            self._condition.notify_all()
            cur = self._current_task
        if cur is not None and self.virtual_clock is not None and cur in self._sleepers:
            deadline = self._deadlines.sleep_deadline(cur)
            if deadline is not None:
                self._replay_advance_clock(deadline)
                self._condition.notify_all()
        if self._current_task is None:
            self._finished = True
            return True
        if self._current_task == task_id:
            return True
        # Mirror AsyncDporScheduler.should_proceed: if the currently-scheduled
        # task is blocked on a lock held by task_id, let task_id proceed so it
        # can release the lock.  The recorded schedule contains the engine's
        # raw pick of the blocked task (the exploration-time holder override is
        # not written to the trace), so without this override the picked task is
        # stuck inside the real lock.acquire() and replay deadlocks.
        if self._current_task in self._lock_blocked:
            holder = self._lock_blocked[self._current_task]
            if holder == task_id:
                return True
        return False

    # -- _AsyncSchedulerBase scheduling hooks ----------------------------

    def _should_kick(self, task_id: int) -> bool:
        return self._current_task == task_id or self._current_task in self._event_blocked

    def _perform_kick(self, task_id: int) -> None:
        self._advance()

    def _recover_stalled_schedule(self) -> bool:
        if self._current_task in self._event_blocked:
            self._advance()
            self._condition.notify_all()
            return True
        return False

    def _on_error_set(self) -> None:
        _async_cooperative._wake_parked_async_primitive_waiters()
        if isinstance(self._error, (DeadlockError, SchedulerTimeoutError)):
            for tid in list(self._tasks_done):
                _release_task_async_locks(tid)
        self._row_lock_protocol.wake_all()

    async def acquire_row_locks_async(self, task_id: int, resource_ids: list[str]) -> list[str]:
        return await self._row_lock_protocol.acquire(task_id, resource_ids)

    def release_row_locks(self, task_id: int, resources: list[str] | None = None) -> None:
        self._row_lock_protocol.release(task_id, resources)

    def report_and_wait(self, _frame: Any, _task_id: int) -> bool:
        """Match the SQL interception scheduler port during replay.

        Await-point scheduling already controls replay; this synchronous hook
        exists so SQL interception can complete the same boundary handshake it
        uses during exploration.
        """
        return True

    def on_proceed(self, task_id: Any, marker: Any = None) -> None:
        self._current_task_consumed = True

    def on_task_yielded(self, task_id: int) -> None:
        if self._finished or self._error:
            return
        if self._current_task == task_id and self._current_task_consumed:
            self._advance()
            self._notify_waiters_soon()

    def _setup_task_context(self, task_id: Any) -> None:
        _scheduler_var.set(self)
        _task_id_var.set(task_id)
        if self._detect_sql or self._detect_redis:
            from frontrun._io_detection import push_task_dpor_context

            def _noop_io_reporter(_resource_id: str, _kind: str) -> None:
                return None

            tokens, store = push_task_dpor_context(
                scheduler=self,
                thread_id=task_id,
                io_reporter=_noop_io_reporter,
                tx_store=True,
            )
            self._task_ctx_tokens[task_id] = tokens
            store._in_transaction = False
            store._is_autobegin = False
            store._tx_buffer = []
            store._tx_savepoints = {}

    def _cleanup_task_context(self, task_id: Any) -> None:
        # Release any asyncio.Lock objects still held when a task crashed, was
        # cancelled, or the scheduler aborted.  On normal completion leave them
        # locked so leaked locks remain observable and fail invariants.
        if self._error is not None or task_id in self._tasks_failed:
            _release_task_async_locks(task_id)
        self.release_row_locks(task_id)
        _scheduler_var.set(None)
        _task_id_var.set(None)
        if self._detect_sql or self._detect_redis:
            from frontrun._io_detection import pop_task_dpor_context

            pop_task_dpor_context(self._task_ctx_tokens.pop(task_id, None))

    async def _mark_done(self, task_id: Any) -> None:
        """Mark a task as finished and update _current_task if needed."""
        async with self._condition:
            self._tasks_done.add(task_id)
            if isinstance(task_id, int):
                self._naturally_timeout_blocked.discard(task_id)
            if self._current_task == task_id:
                # Advance to the next scheduled task so other tasks can proceed.
                self._advance()
            self._condition.notify_all()
