"""Async DPOR (Dynamic Partial Order Reduction) for frontrun.

Combines the DPOR engine's systematic interleaving exploration with the
async scheduler's await-point-level control.  Instead of the random
schedule sampling used by ``async_shuffler.py``, this module uses the
Rust DPOR engine to explore every meaningfully distinct interleaving
exactly once.

The approach:
1. A Rust DPOR engine (frontrun._dpor) manages the exploration tree,
   vector clocks, and wakeup tree exploration.
2. Python drives execution: each task's coroutine is wrapped with
   ``_AutoPauseCoroutine`` which intercepts every ``await`` yield and
   inserts a DPOR scheduling decision.  No user code changes needed.
3. At each yield, the scheduler reports the access to the DPOR engine
   and asks it which task to run next.
4. ``asyncio.Lock`` is monkey-patched to a cooperative version with
   deadlock detection (WaitForGraph) and explicit scheduling points.
5. SQL queries are intercepted via async cursor patching and reported
   as I/O resource accesses to the DPOR engine.

Usage::

    import asyncio
    import frontrun

    class Counter:
        def __init__(self):
            self.value = 0

        async def increment(self):
            temp = self.value
            await asyncio.sleep(0)  # any natural await works
            self.value = temp + 1

    result = await frontrun.explore(
        setup=lambda: Counter(),
        workers=Counter.increment,
        count=2,
        invariant=lambda c: c.value == 2,
    )
    assert result.property_holds, result.explanation  # fails — lost update!
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import threading
import weakref
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, TypeVar

# Cooperative asyncio primitives (Lock/Event/Queue/Condition) live in
# _async_cooperative.  Import the module for the rebindable _async_wait_graph
# global (patch/unpatch reassign it, so it must be read through the module),
# and re-export the stable names other modules and tests reach for here.
from frontrun import _async_cooperative
from frontrun._async_autopause import (
    _in_scheduler_pause,
    _scheduler_var,
    _task_id_var,
    await_point,  # noqa: F401
    wrap_auto_paused_tasks,
)
from frontrun._async_cooperative import (
    _async_parked_conditions,  # noqa: F401  # re-exported for tests
    _async_parked_events,  # noqa: F401  # re-exported for tests
    _async_parked_queues,  # noqa: F401  # re-exported for tests
    _async_task_held_locks,
    _CooperativeAsyncCondition,  # noqa: F401  # re-exported for tests
    _CooperativeAsyncEvent,  # noqa: F401  # re-exported for tests
    _CooperativeAsyncLock,  # noqa: F401  # re-exported for tests
    _CooperativeAsyncQueue,  # noqa: F401  # re-exported for tests
    _guard_async_exploration,
    _patch_asyncio_event,
    _patch_asyncio_lock,
    _patch_asyncio_queue_condition,
    _patch_asyncio_semaphore_barrier,
    _real_asyncio_sleep,
    _release_task_async_locks,
    _reset_async_lock_state,
    _unpatch_asyncio_event,
    _unpatch_asyncio_lock,
    _unpatch_asyncio_queue_condition,
    _unpatch_asyncio_semaphore_barrier,
    _wake_parked_async_primitive_waiters,
)
from frontrun._async_dpor_replay import _ReplayAsyncScheduler
from frontrun._async_row_locks import AsyncRowLockProtocol
from frontrun._async_virtual_timeouts import (
    _patch_asyncio_sleep,
    _patch_asyncio_timeouts,
    _unpatch_asyncio_sleep,
    _unpatch_asyncio_timeouts,
)
from frontrun._certificate import PassEvidence, certify_pass
from frontrun._deadlock import DeadlockError, format_cycle
from frontrun._dpor_core import (
    NoOpLock,
    RowLockRegistry,
    advance_and_dispatch,
    apply_lock_blocked_override,
    can_autojump,
    compute_serializable_baseline_async,
    dpor_exploration_iter,
    format_exact_deadlock_desc,
    format_race_failure_explanation,
    group_schedule_runs,
    is_reproduction_run,
    make_deadline,
    make_dpor_engine,
    record_dpor_failure,
    report_clock_sleep_wake,
    retire_actor_if_done,
    sync_clock_actor,
    wake_sync_id,
)
from frontrun._dpor_core.utils import stable_str_key
from frontrun._opcode_observer import (
    OpcodeTraceHandle,
    ShadowStack,
    StableObjectIds,
    _make_object_key,
    _process_opcode,
    install_thread_opcode_trace,
    start_opcode_trace,
    stop_opcode_trace,
    uninstall_thread_opcode_trace,
    unwind_shadow_stack_for_exception,
)
from frontrun._redis_client_async import patch_redis_async, unpatch_redis_async
from frontrun._sql_cursor import clear_sql_metadata, get_lock_timeout, patch_sql, set_lock_timeout, unpatch_sql
from frontrun._sql_cursor_async import patch_sql_async, unpatch_sql_async
from frontrun._sql_insert_tracker import ensure_no_uncaptured_inserts
from frontrun._threaded_runner import PatchScope
from frontrun._tracing import trace_filter_scope
from frontrun._virtual_clock import (
    ClockConfig,
    ClockMode,
    DeadlineCoordinator,
    VirtualClock,
    WakeEvent,
    clock_context,
    patch_time,
    real_monotonic,
    unpatch_time,
    warn_if_captured_time_reference,
)
from frontrun.async_scheduler import (
    SchedulerTimeoutError,
    _AsyncSchedulerBase,
    _install_frontrun_timer_tagging,
    _pin_loop_time,
    frontrun_wait_for,
)
from frontrun.common import (
    InterleavingResult,
    _call_sync_setup,
    check_invariant,
    check_serializability_violation,
)

try:
    from frontrun._dpor import PyDporEngine, PyExecution  # type: ignore[reportAttributeAccessIssue]
except ModuleNotFoundError as _err:
    raise ModuleNotFoundError(
        "frontrun.explore with async workers requires the frontrun._dpor Rust extension.\n"
        "Build it with:  make build-dpor-3.14   (or build-dpor-3.11 / build-dpor-3.14t)\n"
        "Or install from source:  pip install -e ."
    ) from _err

T = TypeVar("T")


# Guards against re-entering async opcode tracing while _process_opcode()
# is already running for the current task.
_in_trace_processing: contextvars.ContextVar[bool] = contextvars.ContextVar("_in_trace_processing", default=False)


# ---------------------------------------------------------------------------
# Object key helper (shared with sync _dpor_runtime)
# ---------------------------------------------------------------------------


# Synchronization acquisition points must still be explored even when the
# individual lock resources differ, because future blocking can make those
# orderings observably distinct (deadlock, starvation, etc.).
_SHARED_SYNC_ACQUIRE_KEY = _make_object_key(0, "__async_dpor_sync_acquire__")


class _PathPinnedEngine:
    """Engine adapter that attributes memory accesses to a saved schedule slot."""

    __slots__ = ("_engine", "_path_id")

    def __init__(self, engine: Any, path_id: int) -> None:
        self._engine = engine
        self._path_id = path_id

    def report_access(self, execution: Any, thread_id: int, object_id: int, kind: str) -> Any:
        report_at = getattr(self._engine, "report_access_at", None)
        if report_at is not None:
            return report_at(execution, thread_id, object_id, kind, self._path_id)
        return self._engine.report_access(execution, thread_id, object_id, kind)

    def report_first_access(self, execution: Any, thread_id: int, object_id: int, kind: str) -> Any:
        report_at = getattr(self._engine, "report_first_access_at", None)
        if report_at is not None:
            return report_at(execution, thread_id, object_id, kind, self._path_id)
        return self._engine.report_first_access(execution, thread_id, object_id, kind)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)


# ---------------------------------------------------------------------------
# Async DPOR Scheduler
# ---------------------------------------------------------------------------


class AsyncDporScheduler(_AsyncSchedulerBase):
    """Controls async task execution at await-point granularity using DPOR.

    Instead of following a fixed schedule, uses the Rust DPOR engine to
    decide which task runs next.  Shared-memory accesses inside each
    await-delimited block are traced at opcode/instruction granularity
    and reported to the engine before the next scheduling decision.
    """

    def __init__(
        self,
        engine: PyDporEngine,
        execution: PyExecution,
        num_tasks: int,
        *,
        deadlock_timeout: float = 5.0,
        detect_sql: bool = False,
        detect_redis: bool = False,
        bridge_sync_io: bool = False,
        stable_ids: StableObjectIds | None = None,
        virtual_clock: VirtualClock | None = None,
        clock_mode: str = "real",
        clock_actor_id: int | None = None,
        user_timers_pending: Callable[[], bool] | None = None,
        clock_diagnostics: bool = False,
        baseline_threads: list[threading.Thread] | None = None,
    ) -> None:
        super().__init__(deadlock_timeout=deadlock_timeout)
        self.engine: Any = engine
        self._pinned_engine = _PathPinnedEngine(engine, 0)
        self.execution = execution
        self._num_engine_tasks = num_tasks
        self._truncated = False
        self._row_lock_redirected = False
        # Exact deadlock detection (virtual clock only): a pending confirm
        # task re-checks a "nobody engine-runnable, no deadline pending"
        # observation after the loop's in-flight wake callbacks have drained.
        self._user_timers_pending = user_timers_pending
        self._deadlock_confirm_pending = False
        self._deadlock_confirm_task: asyncio.Task[None] | None = None
        self._autojump_pending = False
        self._autojump_task: asyncio.Task[None] | None = None
        self._autojump_seq_at_arm = 0
        self._schedule_seq = 0
        self._deadlock_confirm_progress: int | None = None
        # Baseline OS threads alive before the exploration began (passed in
        # from _explore_async_dpor so a helper thread spawned during execution
        # 1 stays classified as an external thread in execution 2+).
        self._baseline_thread_keys: weakref.WeakSet[threading.Thread] = weakref.WeakSet(
            baseline_threads if baseline_threads is not None else (t for t in threading.enumerate() if t.is_alive())
        )
        # Free-threaded CPython inherits contextvars into new Thread objects by
        # default.  A worker-spawned external thread can therefore inherit this
        # scheduler's task id/context even though async DPOR only owns the event
        # loop thread.  sys.monitoring is interpreter-global, so reject such
        # threads here or they can report opcodes into the PyO3 engine
        # concurrently and trigger a mutable-borrow failure.
        self._event_loop_thread_id = threading.get_ident()
        # Virtual clock (ideas/virtual_clock.md), mirroring the sync
        # DporScheduler: an extra engine thread (the clock actor) whose steps
        # advance the clock to the earliest pending deadline.  "virtual" =
        # autojump (actor enabled only when nothing is runnable); "explored" =
        # the advance is a schedulable choice whenever a deadline is pending.
        self.virtual_clock = virtual_clock
        self._clock_mode = clock_mode
        self._clock_actor_id = clock_actor_id
        self._clock_diagnostics = clock_diagnostics
        self._deadlines = DeadlineCoordinator()
        self._naturally_blocked: set[int] = set()
        self._kick_tasks: set[asyncio.Task[None]] = set()
        self._registered_groups: set[tuple[int, int]] = set()
        self._last_scheduled_path_id: int | None = None
        self._current_path_id: int | None = None
        self._current_task_consumed = False
        self._active_path_ids: dict[int, int] = {}
        # task_id → virtual deadline for tasks parked in sleep_until().
        # Non-sleep async timeouts live only in _deadlines because their
        # tokens own the cancellation/expiry state.
        self._sleepers: dict[int, float] = {}
        self._timeout_cancel_pending: set[int] = set()
        self._current_task: int | None = None
        self._detect_sql = detect_sql
        self._detect_redis = detect_redis
        self._bridge_sync_io = bridge_sync_io
        self._engine_lock = NoOpLock()
        self.trace_recorder = None
        self._shadow_stacks: dict[int, ShadowStack] = {}
        self._opcode_handle: OpcodeTraceHandle | None = None
        self._stable_ids = stable_ids if stable_ids is not None else StableObjectIds()
        # Pending I/O accesses per task (from SQL interception)
        self._pending_io: dict[int, list[tuple[int, str]]] = {i: [] for i in range(num_tasks)}
        self._pending_io_lock = threading.Lock()

        # Track tasks blocked on asyncio.Lock: task_id → lock-holder task_id.
        # When DPOR schedules a blocked task, override to run the holder.
        self._lock_blocked: dict[int, int] = {}
        # Tasks parked inside cooperative asyncio.Event.wait().  Write-only in
        # this exploration scheduler (it relies on execution.block_thread() to
        # hide parked waiters from the engine); it exists because the shared
        # cooperative-primitive code populates ``scheduler._event_blocked`` on
        # either scheduler, and the replay scheduler reads it to skip drifted
        # positional schedule slots that point at a parked waiter.
        self._event_blocked: set[int] = set()  # pyright: ignore[reportIncompatibleVariableOverride]

        # Row lock tracking: state and _row_lock_int_id() live in RowLockRegistry;
        # alias dicts into this namespace so the rest of the class is unchanged.
        self._row_lock_registry = RowLockRegistry()
        self._active_row_locks: dict[str, int] = self._row_lock_registry._active_row_locks
        self._task_row_locks: dict[int, set[str]] = self._row_lock_registry._task_row_locks
        self._row_lock_protocol = AsyncRowLockProtocol(self, self._row_lock_registry)

        # The clock actor starts blocked; it becomes runnable only when a
        # deadline is pending (see _sync_clock_actor / _schedule_next).
        if self._clock_actor_id is not None:
            self.execution.block_thread(self._clock_actor_id)

        # Request the first scheduling decision
        self._set_current_task(self._schedule_next())

    # -- Virtual clock ---------------------------------------------------

    def _has_pending_deadlines(self) -> bool:
        return self._deadlines.has_pending()

    def _has_live_external_threads(self) -> bool:
        # WeakSet auto-drops dead baseline threads, so resolving ids here never
        # subtracts a stale id that a new external thread might have reused.
        baseline_ids = {id(t) for t in self._baseline_thread_keys}
        current = {id(t) for t in threading.enumerate() if t.is_alive()}
        return bool(current - baseline_ids)

    def _sync_clock_actor(self) -> None:
        """Keep the clock actor's enabledness in step with pending deadlines."""
        has_pending = self._has_pending_deadlines() and not self._timeout_cancel_pending
        sync_clock_actor(self.execution, self._clock_actor_id, self._clock_mode, has_pending)

    def _prefer_clock_actor(self) -> None:
        """Prioritize a newly armed explored timeout at the next new branch."""
        if self._clock_mode != "explored" or self._clock_actor_id is None:
            return
        prefer = getattr(self.engine, "prefer_next_thread", None)
        if prefer is not None:
            prefer(self._clock_actor_id)

    def _set_current_task(self, task_id: int | None) -> None:
        self._current_task = task_id
        self._current_path_id = self._last_scheduled_path_id if task_id is not None else None
        self._current_task_consumed = False
        if task_id is not None:
            # Every real turn hand-out bumps this; the deferred autojump uses
            # it to tell whether the jump it was armed for is still owed.
            self._schedule_seq += 1

    async def _kick_suspended_task(self, task_id: int) -> None:
        if task_id not in self._naturally_blocked:
            return
        await self.kick_stalled_schedule(task_id)

    def on_task_suspended(self, task_id: int, yielded: Any = None) -> None:
        if yielded is None or (isinstance(yielded, asyncio.Future) and yielded.done()):
            return
        if self._deadlines.in_timed_wait(task_id) or self._bridge_sync_io:
            self._naturally_blocked.add(task_id)
            self.execution.block_thread(task_id)
            kick_task = asyncio.get_running_loop().create_task(self._kick_suspended_task(task_id))
            self._kick_tasks.add(kick_task)
            kick_task.add_done_callback(self._kick_tasks.discard)

    def on_task_resumed(self, task_id: int) -> None:
        if task_id in self._naturally_blocked:
            self._naturally_blocked.discard(task_id)
            self.execution.unblock_thread(task_id)

    def _activate_current_task_path(self, task_id: int) -> None:
        if self._current_task == task_id and self._current_path_id is not None:
            self._active_path_ids[task_id] = self._current_path_id

    def on_task_yielded(self, task_id: int) -> None:
        if self._finished or self._error:
            return
        if self._current_task == task_id and self._current_task_consumed:
            self._active_path_ids.pop(task_id, None)
            next_task = self._schedule_next()
            if next_task is not None:
                self._set_current_task(next_task)
            else:
                self._current_task = None
                self._current_path_id = None
                self._current_task_consumed = False
            self._notify_waiters_soon()

    def _on_clock_sleep_wake(self, event: WakeEvent) -> None:
        """Sleep-arm of a clock advance: drop the sleeper, close the wake edge."""
        self._sleepers.pop(event.actor_id, None)
        report_clock_sleep_wake(
            self.engine.report_sync,
            self.execution,
            self._clock_actor_id,
            event,
            self._last_scheduled_path_id,
        )

    def _on_clock_timeout(self, event: WakeEvent) -> None:
        """Timeout-arm of a clock advance: fire the token, scrub blocked sets."""
        tid = event.actor_id
        fire = getattr(event.token, "fire", None)
        if fire is not None:
            fire()
        if tid in self._sleepers:
            # Keep the clock actor blocked until the sleeping task processes
            # its pending CancelledError, preventing consecutive synchronous
            # clock advances from jumping past the expired deadline.
            self._timeout_cancel_pending.add(tid)
        self._naturally_blocked.discard(tid)
        self._lock_blocked.pop(tid, None)
        self._event_blocked.discard(tid)
        self.execution.unblock_thread(tid)

    def _advance_virtual_clock(self) -> bool:
        """One clock-actor step: jump to the earliest deadline, wake sleepers."""
        clock = self.virtual_clock
        if clock is None:
            return False
        due = advance_and_dispatch(
            self._deadlines, clock, None, on_sleep=self._on_clock_sleep_wake, on_timeout=self._on_clock_timeout
        )
        self._sync_clock_actor()
        return bool(due)

    def add_timeout_deadline(self, task_id: int, deadline: float, token: object) -> None:
        """Register a non-sleep virtual timeout for an async wrapper."""
        self._deadlines.add_timeout(task_id, deadline, token)
        self._sync_clock_actor()
        self._prefer_clock_actor()

    def remove_timeout_deadline(self, task_id: int, token: object) -> None:
        self._deadlines.cancel(task_id, token)
        self._sync_clock_actor()

    async def sleep_until(self, task_id: int, deadline: float | None = None, *, duration: float | None = None) -> None:
        """Block *task_id* until the virtual clock reaches *deadline*.

        With ``duration=`` the deadline is computed under ``_condition`` after
        the fairness yield (which spans a full loop pass during which other
        tasks can advance the clock — a caller-side ``now()`` read would then
        register an already-stale deadline).

        Mirrors the sync ``DporScheduler.sleep_until``: register the
        deadline, block in the engine, release the turn, then wait for the
        clock-actor advance and for the engine to schedule us again.
        """
        task = asyncio.current_task()
        cancelling_before = task.cancelling() if task is not None else 0
        depth = _in_scheduler_pause.get()
        _in_scheduler_pause.set(depth + 1)
        try:
            # Let any previously-notified tasks process their wakeups first
            # (same fairness yield as pause()).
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
                self.execution.block_thread(task_id)
                self._active_path_ids.pop(task_id, None)
                self._sync_clock_actor()
                # Reschedule if we held the turn — or if nothing is engine-
                # runnable anymore (e.g. every other task is parked on an
                # asyncio.Lock we hold: they have no scheduling points, so
                # no one else will ever call _schedule_next and the run
                # would die by deadlock timeout instead of autojumping).
                cur = self._current_task
                if cur == task_id or cur is None or not self.execution.runnable_threads():
                    next_task = self._schedule_next()
                    if next_task is not None:
                        self._set_current_task(next_task)
                self._condition.notify_all()
                try:
                    # Phase 1: wait for the clock advance that removes us.
                    while task_id in self._sleepers:
                        if self._finished or self._error:
                            self._sleepers.pop(task_id, None)
                            self._timeout_cancel_pending.discard(task_id)
                            self._deadlines.cancel_sleep(task_id)
                            self.execution.unblock_thread(task_id)
                            self._sync_clock_actor()
                            return
                        if task is not None and task.cancelling() > cancelling_before:
                            await _real_asyncio_sleep(0)
                            continue
                        try:
                            await frontrun_wait_for(self._condition.wait(), timeout=self.deadlock_timeout)
                        except TimeoutError:
                            if self._error is None:
                                self._error = SchedulerTimeoutError(
                                    f"Deadlock: task {task_id} sleeping until t={deadline} was never woken"
                                )
                                self._on_error_set()
                            self._condition.notify_all()
                            self._sleepers.pop(task_id, None)
                            self._timeout_cancel_pending.discard(task_id)
                            self._deadlines.cancel_sleep(task_id)
                            self.execution.unblock_thread(task_id)
                            return
                    if task is not None and task.cancelling() > cancelling_before:
                        await _real_asyncio_sleep(0)
                    # Phase 2: woken — wait until the engine schedules us again.
                    while not (self._finished or self._error) and self._current_task != task_id:
                        try:
                            await frontrun_wait_for(self._condition.wait(), timeout=self.deadlock_timeout)
                        except TimeoutError:
                            if self._error is None:
                                self._error = SchedulerTimeoutError(
                                    f"Deadlock: task {task_id} woke at t={deadline} but was never rescheduled"
                                )
                                self._on_error_set()
                            self._condition.notify_all()
                            return
                except BaseException:
                    # A virtual timeout (asyncio.wait_for / timeout) cancelling
                    # this task lands here while it is parked; scrub its sleeper
                    # entry and sleep deadline so a stale deadline can't make a
                    # later genuine deadlock look like a pending timer (and be
                    # misreported as an inconclusive scheduler timeout).
                    self._sleepers.pop(task_id, None)
                    self._timeout_cancel_pending.discard(task_id)
                    self._deadlines.cancel_sleep(task_id)
                    self.execution.unblock_thread(task_id)
                    self._sync_clock_actor()
                    self._condition.notify_all()
                    raise
                if self._finished or self._error:
                    return
                # Close the wake happens-before edge (clock advance → resume).
                self._activate_current_task_path(task_id)
                self.engine.report_sync(
                    self.execution,
                    task_id,
                    "lock_acquire",
                    wake_sync_id(task_id),
                    self._current_path_id,
                )
                self._current_task_consumed = True
        finally:
            _in_scheduler_pause.set(depth)

    def _should_kick(self, task_id: int) -> bool:
        # Kick unless the turn is held by a different, still-runnable task: if
        # this task held the turn — or nothing is engine-runnable anymore — no
        # other code path would drive ``_schedule_next`` (whose runnable-empty
        # branch performs the virtual-clock autojump).
        cur = self._current_task
        return not (cur != task_id and cur is not None and self.execution.runnable_threads())

    def _perform_kick(self, task_id: int) -> None:
        self._active_path_ids.pop(task_id, None)
        next_task = self._schedule_next()
        if next_task is not None:
            self._set_current_task(next_task)

    def _recover_stalled_schedule(self) -> bool:
        if self._current_task is None:
            next_task = self._schedule_next()
            if next_task is not None:
                self._set_current_task(next_task)
                self._condition.notify_all()
                return True
        return False

    def _on_scheduled_after_block(self, task_id: int) -> None:
        self._activate_current_task_path(task_id)
        self._current_task_consumed = True

    def _maybe_confirm_exact_deadlock(self) -> None:
        """Arm a deferred exact-deadlock check (virtual clock only).

        Called from ``_schedule_next`` when nothing is engine-runnable and no
        deadline is pending.  That state is a *candidate* deadlock, not a
        proven one: engine-unblock happens lazily when a woken task resumes
        (in the lock/event wrappers' ``finally``), so a wake callback may
        still be sitting in the loop's ready queue.  The confirm task yields
        twice to drain in-flight wakes, then re-checks under the condition.
        """
        if self.virtual_clock is None or self._deadlock_confirm_pending:
            return
        if self._error is not None or self._finished:
            return
        if len(self._tasks_done) >= self._num_engine_tasks:
            return
        self._deadlock_confirm_pending = True
        self._deadlock_confirm_progress = self._progress
        self._deadlock_confirm_task = asyncio.get_running_loop().create_task(self._confirm_exact_deadlock())

    async def _confirm_exact_deadlock(self) -> None:
        handed_off = False
        try:
            snapshot = self._deadlock_confirm_progress
            while True:
                for _ in range(2):
                    await _real_asyncio_sleep(0)
                async with self._condition:
                    if self._error is not None or self._finished:
                        return
                    if snapshot is not None and self._progress != snapshot:
                        # The run made progress after this check was armed. A
                        # new idle state created in that window could not arm
                        # its own watcher; transfer to a fresh one (see
                        # _rearm_idle_watchers).
                        self._deadlock_confirm_pending = False
                        self._deadlock_confirm_progress = None
                        handed_off = True
                        self._rearm_idle_watchers()
                        return
                    if len(self._tasks_done) >= self._num_engine_tasks:
                        return
                    if self.execution.runnable_threads():
                        return
                    if self._has_pending_deadlines():
                        return
                    checker = self._user_timers_pending
                    if (checker is not None and checker()) or self._has_live_external_threads():
                        # A pending user timer (e.g. asyncio.wait_for) or a live
                        # external OS thread (which may call
                        # loop.call_soon_threadsafe) can still wake a parked
                        # task. Recheck shortly instead of reporting a stale
                        # exact deadlock or waiting for timeout_per_run.
                        pass
                    else:
                        desc = format_exact_deadlock_desc(
                            noun="tasks",
                            sleepers=sorted(self._sleepers),
                            done=sorted(self._tasks_done),
                        )
                        if self._error is None:
                            self._error = DeadlockError(f"Deadlock detected by virtual clock: {desc}", desc)
                            # Wake tasks parked on cooperative events so they
                            # free-run to completion and run_all can raise the
                            # DeadlockError (tasks parked on cooperative locks
                            # unstick when their holders finish and force-release).
                            self._on_error_set()
                        self._condition.notify_all()
                        return
                await _real_asyncio_sleep(min(0.01, max(0.001, self.deadlock_timeout / 10.0)))
        finally:
            if not handed_off:
                self._deadlock_confirm_pending = False
                self._deadlock_confirm_progress = None

    def _maybe_deferred_autojump(self) -> None:
        """Arm a deferred autojump (virtual clock, nothing engine-runnable).

        Idempotent while a jump is already pending.  The jump itself runs in
        :meth:`_deferred_autojump` after draining the loop's ready queue.
        """
        if self._autojump_pending or self._error is not None or self._finished:
            return
        self._autojump_pending = True
        self._autojump_seq_at_arm = self._schedule_seq
        self._autojump_task = asyncio.get_running_loop().create_task(self._deferred_autojump())

    def _rearm_idle_watchers(self) -> None:
        """Re-arm the idle-state watcher matching the *current* run state.

        Called under ``self._condition`` when a stale deferred autojump (or
        exact-deadlock confirm) aborts because a real turn was handed out
        after it was armed.  A new "nothing runnable" state created in that
        window could not arm its own watcher — the pending flag was still
        held by the stale task — so the owed clock advance or deadlock check
        would otherwise be dropped and a correct program would stall until
        ``timeout_per_run``.  The caller must have cleared its own pending
        flag (and must not clobber it afterwards: the flag now belongs to the
        freshly armed task).
        """
        if self._error is not None or self._finished:
            return
        if self.execution.runnable_threads():
            # Someone is genuinely runnable; the normal _schedule_next path
            # re-arms when the run next goes idle.
            return
        if can_autojump(self.virtual_clock, self._clock_actor_id, self._has_pending_deadlines()):
            self._maybe_deferred_autojump()
        else:
            self._maybe_confirm_exact_deadlock()

    async def _deferred_autojump(self) -> None:
        """Advance the clock once in-flight wakes have had a chance to land.

        Drain until the event loop's ready queue is actually quiescent.  User
        callbacks may form an arbitrarily long ``call_soon`` chain before
        resolving a future; a fixed pass count can fire a virtual timeout in
        the middle of that live chain and manufacture a false counterexample.
        """
        handed_off = False
        try:
            while True:
                await _real_asyncio_sleep(0)
                async with self._condition:
                    if self._error is not None or self._finished:
                        return
                    if self._schedule_seq != self._autojump_seq_at_arm:
                        # Someone else was handed a real turn since this jump
                        # was armed (note: _current_task alone is not a valid
                        # signal — it retains the *stale* previous holder, e.g.
                        # the parked sleeper whose registration armed us).  If
                        # that turn already re-parked the run idle again, the
                        # owed advance transfers to a fresh watcher.
                        self._autojump_pending = False
                        handed_off = True
                        self._rearm_idle_watchers()
                        return
                    if self.execution.runnable_threads():
                        break
                    ready = getattr(asyncio.get_running_loop(), "_ready", None)
                    if ready is None:
                        # A non-stdlib loop whose readiness cannot be observed
                        # cannot safely certify quiescence.  Keep draining; the
                        # outer wall timeout remains the fail-closed backstop.
                        continue
                    if any(not handle.cancelled() for handle in ready):
                        continue
                    break
            async with self._condition:
                if self._error is not None or self._finished:
                    return
                if self._schedule_seq != self._autojump_seq_at_arm:
                    self._autojump_pending = False
                    handed_off = True
                    self._rearm_idle_watchers()
                    return
                if not self.execution.runnable_threads():
                    if not can_autojump(self.virtual_clock, self._clock_actor_id, self._has_pending_deadlines()):
                        # The pending deadlines were cancelled while draining;
                        # fall back to the exact-deadlock candidate path.
                        self._maybe_confirm_exact_deadlock()
                        return
                    self.execution.unblock_thread(self._clock_actor_id)
                # Clear the flag *before* rescheduling so _schedule_next can
                # arm a fresh (freshly-draining) deferred jump if this advance
                # leaves the run idle again with another deadline pending.
                # After that point the flag belongs to the new task — the
                # finally below must not clobber it.
                self._autojump_pending = False
                handed_off = True
                next_task = self._schedule_next()
                if next_task is not None:
                    self._set_current_task(next_task)
                self._condition.notify_all()
        finally:
            if not handed_off:
                self._autojump_pending = False

    def _schedule_next(self) -> int | None:
        """Ask the DPOR engine which task to run next.

        If the engine picks a task blocked on an asyncio.Lock, override
        the decision to schedule the lock holder instead.  This prevents
        the scheduler from cycling between a blocked task and the event
        loop, causing false deadlock timeouts.

        Clock-actor steps are handled inline: when the engine schedules the
        actor, the clock advances to the earliest deadline and the loop asks
        the engine again (see the sync DporScheduler._schedule_next).
        """
        while True:
            runnable = self.execution.runnable_threads()
            if not runnable:
                if can_autojump(self.virtual_clock, self._clock_actor_id, self._has_pending_deadlines()):
                    # Autojump candidate: everything is engine-blocked and
                    # timers are pending.  Do NOT jump synchronously — engine
                    # unblock happens lazily when a woken task resumes, so a
                    # wake callback (e.g. a wait_for future resolved by a task
                    # that then finished) may still sit in the loop's ready
                    # queue.  Jumping now would fire a timeout that in fact
                    # lost the race: a successful instant wait would observe
                    # its full timeout in virtual time (a false counterexample
                    # that also offsets every later deadline).  Defer the jump
                    # until the event-loop ready queue is quiescent so every
                    # in-flight wake lands first.
                    self._maybe_deferred_autojump()
                    self._last_scheduled_path_id = None
                    return None
                self._maybe_confirm_exact_deadlock()
                self._last_scheduled_path_id = None
                return None
            scheduled = self.engine.schedule(self.execution)
            if scheduled is None and (
                getattr(self.execution, "truncated", False) or getattr(self.execution, "aborted", False)
            ):
                if getattr(self.execution, "truncated", False):
                    self._truncated = True
                self._finished = True
                self._last_scheduled_path_id = None
                return None
            path_position = getattr(self.engine, "path_position", None)
            self._last_scheduled_path_id = path_position - 1 if path_position is not None else None
            if scheduled is not None and scheduled == self._clock_actor_id:
                if not self._advance_virtual_clock():
                    if hasattr(self.engine, "discard_last_schedule_step"):
                        self.engine.discard_last_schedule_step(self.execution, scheduled)
                    else:
                        self.execution.discard_last_schedule_step(scheduled)
                continue
            # Shared with the sync scheduler: redirect to the lock holder when the
            # engine picks a lock-blocked task, or drop a stale entry whose holder
            # has finished.
            overridden = apply_lock_blocked_override(scheduled, self._lock_blocked, self._tasks_done)
            if overridden != scheduled and scheduled is not None:
                self._row_lock_redirected = True
            return overridden

    # -- InterleavedLoop policy -----------------------------------------

    def should_proceed(self, task_id: Any, marker: Any = None) -> bool:
        if self._current_task is None:
            if len(self._tasks_done) >= self._num_engine_tasks:
                self._finished = True
                return True
            next_task = self._schedule_next()
            if next_task is not None:
                self._set_current_task(next_task)
                self._condition.notify_all()
            else:
                return False
        if self._current_task == task_id:
            return True
        # If the currently-scheduled task is blocked on a lock held by
        # task_id, let task_id proceed so it can release the lock.
        if self._current_task in self._lock_blocked:
            holder = self._lock_blocked[self._current_task]
            if holder == task_id:
                return True
        return False

    def on_proceed(self, task_id: Any, marker: Any = None) -> None:
        # Flush any pending I/O accesses before advancing
        self._flush_pending_io(task_id)
        if isinstance(task_id, int):
            self._activate_current_task_path(task_id)
        if isinstance(marker, tuple) and marker and marker[0] == "lock_acquire":
            # When SQL/Redis detection is active, opcode-level tracing is
            # disabled, so the only way to create cross-resource conflicts
            # (asyncio.Lock vs row lock) is via _SHARED_SYNC_ACQUIRE_KEY.
            # Without it, DPOR won't explore interleavings needed to find
            # cross-resource deadlocks.
            #
            # When SQL/Redis detection is NOT active, skip this write.
            # The Rust engine's process_sync("lock_acquire") already creates
            # a virtual lock-object Write access WITH the happens-before
            # join from the prior release applied first.  Reporting
            # _SHARED_SYNC_ACQUIRE_KEY here (before report_sync runs)
            # creates a write-write conflict that isn't ordered by the
            # lock's HB, causing spurious trace exploration (e.g. 4 traces
            # instead of 2 for two tasks with a single lock).
            already_holds_lock = isinstance(task_id, int) and bool(_async_task_held_locks.get(task_id))
            if self._detect_sql or self._detect_redis or already_holds_lock:
                self.report_task_first_access(task_id, _SHARED_SYNC_ACQUIRE_KEY, "write")

        self._current_task_consumed = True

    def _on_error_set(self) -> None:
        # Wake tasks parked on cooperative Event/Queue/Condition wrappers so
        # they free-run to completion instead of hanging until timeout_per_run.
        # Routed through the base _on_error_set hook so every abort path — the
        # watchdog _handle_timeout, the base _handle_all_waiting_deadlock /
        # _wait_watching_progress, sleep_until, and the exact-deadlock confirm —
        # goes through one mechanism.
        _wake_parked_async_primitive_waiters()
        if isinstance(self._error, (DeadlockError, SchedulerTimeoutError)):
            for tid in list(self._tasks_done):
                _release_task_async_locks(tid)
        protocol = getattr(self, "_row_lock_protocol", None)
        if protocol is not None:
            protocol.wake_all()

    def _handle_timeout(self, task_id: Any, marker: Any = None) -> bool:
        if self._error is None:
            self._error = SchedulerTimeoutError(
                f"Deadlock: DPOR async scheduler wants task {self._current_task} "
                f"but task {task_id} is waiting at marker {marker!r}"
            )
            self._on_error_set()
        self._condition.notify_all()
        return True

    def _setup_task_context(self, task_id: Any) -> None:
        _scheduler_var.set(self)
        _task_id_var.set(task_id)
        # Set up IO reporter context so SQL interception can report to us.
        # Async DPOR runs all tasks on one event-loop thread, so the DPOR
        # scheduler/thread-id and transaction state must be task-aware
        # (contextvar-backed) rather than per-thread.
        from frontrun._io_detection import _UNSET, push_task_dpor_context

        io_reporter: Any = _UNSET
        if self._detect_sql or self._detect_redis:

            def _io_reporter(resource_id: str, kind: str) -> None:
                # Attribute accesses to the current task, falling back to the
                # creator when invoked outside a managed task context.
                current_task = _task_id_var.get()
                if current_task is None:
                    current_task = task_id
                object_key = _make_object_key(stable_str_key(resource_id), resource_id)
                with self._pending_io_lock:
                    self._pending_io.setdefault(current_task, []).append((object_key, kind))
                if resource_id.startswith("sql:") and threading.get_ident() == self._event_loop_thread_id:
                    parts = resource_id.split(":")
                    if len(parts) >= 2:
                        table_name = parts[1]
                        group_str = f"sql_group:{table_name}"
                        group_id = _make_object_key(stable_str_key(group_str), group_str)
                        pair = (object_key, group_id)
                        if pair not in self._registered_groups:
                            self._registered_groups.add(pair)
                            self.engine.register_resource_group(object_key, group_id)

            io_reporter = _io_reporter

        # Reset transaction state for this task in a fresh per-task store.
        tokens, store = push_task_dpor_context(
            scheduler=self,
            thread_id=task_id,
            io_reporter=io_reporter,
            tx_store=True,
        )
        self._task_ctx_tokens[task_id] = tokens
        store._in_transaction = False
        store._is_autobegin = False
        store._tx_buffer = []
        store._tx_savepoints = {}

    async def run_all(
        self,
        task_funcs: dict[Any, Callable[..., Awaitable[None]]] | list[Callable[..., Awaitable[None]]],
        timeout: float = 10.0,
        *,
        detect_external_deadlock: bool = False,
    ) -> None:
        """Run tasks with DPOR-controlled interleaving.

        Each task's coroutine is wrapped with ``_AutoPauseCoroutine``,
        which automatically inserts a DPOR scheduling point before every
        step of the inner coroutine (i.e. at every natural ``await``).
        No explicit ``await await_point()`` calls are needed.
        """
        if isinstance(task_funcs, list):
            task_funcs = dict(enumerate(task_funcs))

        wrapped = wrap_auto_paused_tasks(task_funcs, self)
        self._start_opcode_trace()
        try:
            await super().run_all(wrapped, timeout=timeout, detect_external_deadlock=detect_external_deadlock)
        except Exception:
            if self._internal_error is not None:
                raise self._internal_error from None
            # A scheduler abort makes the remaining tasks free-run to completion
            # under false pretenses (for example, parked event waits return on an
            # unset event). The base run_all surfaces resulting task errors before
            # self._error, so reassert the scheduler abort's priority.
            if isinstance(self._error, (DeadlockError, SchedulerTimeoutError)):
                raise self._error from None
            raise
        finally:
            try:
                pending_kicks = list(self._kick_tasks)
                self._kick_tasks.clear()
                for background in (self._deadlock_confirm_task, self._autojump_task, *pending_kicks):
                    if background is not None and not background.done():
                        background.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await background
            finally:
                self._stop_opcode_trace()
                self._shadow_stacks.clear()

    async def _mark_done(self, task_id: Any) -> None:
        """Mark a task as finished in both InterleavedLoop and the DPOR engine."""
        self._progress += 1
        if isinstance(task_id, int):
            self._active_path_ids.pop(task_id, None)
        self.execution.finish_thread(task_id)
        # If this was the current task, schedule the next one
        async with self._condition:
            self._tasks_done.add(task_id)
            if isinstance(task_id, int):
                self._naturally_blocked.discard(task_id)
            # Drop stale virtual-clock deadlines (safety net) and retire the
            # clock actor once every real task finished.
            if self.virtual_clock is not None:
                self._sleepers.pop(task_id, None)
                self._timeout_cancel_pending.discard(task_id)
                self._deadlines.cancel(task_id)
                self._sync_clock_actor()
            retire_actor_if_done(self.execution, self._clock_actor_id, len(self._tasks_done), self._num_engine_tasks)
            if self._current_task == task_id:
                next_task = self._schedule_next()
                self._set_current_task(next_task)
            if len(self._tasks_done) >= self._num_engine_tasks:
                self._finished = True
            self._condition.notify_all()

    def _cleanup_task_context(self, task_id: Any) -> None:
        # Flush any remaining pending I/O before cleanup
        self._flush_pending_io(task_id)
        if isinstance(task_id, int):
            self._active_path_ids.pop(task_id, None)

        # Release any row locks still held (task finished without COMMIT)
        self.release_row_locks(task_id)

        # Release any asyncio.Lock objects still held when a task crashed, was
        # cancelled, or the scheduler aborted.  On normal completion leave them
        # locked so leaked locks remain observable and fail invariants.
        if self._error is not None or task_id in self._tasks_failed:
            _release_task_async_locks(task_id)

        _scheduler_var.set(None)
        _task_id_var.set(None)
        from frontrun._io_detection import pop_task_dpor_context

        # Restore this task's prior task-aware DPOR contextvars so cleanup
        # neither leaves stale None overrides nor unmasks an outer None mask.
        pop_task_dpor_context(self._task_ctx_tokens.pop(task_id, None))

    def get_shadow_stack(self, frame_id: int) -> ShadowStack:
        stack = self._shadow_stacks.get(frame_id)
        if stack is None:
            stack = ShadowStack()
            self._shadow_stacks[frame_id] = stack
        return stack

    def remove_shadow_stack(self, frame_id: int) -> None:
        self._shadow_stacks.pop(frame_id, None)

    def _get_task_id(self) -> int | None:
        if threading.get_ident() == self._event_loop_thread_id and _scheduler_var.get() is self:
            return _task_id_var.get()
        return None

    def _path_id_for_task(self, task_id: int) -> int | None:
        return self._active_path_ids.get(task_id)

    def report_task_access(self, task_id: int, object_id: int, kind: str) -> None:
        if self._finished:
            return
        path_id = self._path_id_for_task(task_id)
        if path_id is not None:
            report_at = getattr(self.engine, "report_access_at", None)
            if report_at is not None:
                report_at(self.execution, task_id, object_id, kind, path_id)
                return
        self.engine.report_access(self.execution, task_id, object_id, kind)

    def report_task_first_access(self, task_id: int, object_id: int, kind: str) -> None:
        if self._finished:
            return
        path_id = self._path_id_for_task(task_id)
        if path_id is not None:
            report_at = getattr(self.engine, "report_first_access_at", None)
            if report_at is not None:
                report_at(self.execution, task_id, object_id, kind, path_id)
                return
        self.engine.report_first_access(self.execution, task_id, object_id, kind)

    def report_task_sync(self, task_id: int, event_type: str, sync_id: int) -> None:
        if self._finished:
            return
        self._turn_had_sync.add(task_id)
        self.engine.report_sync(self.execution, task_id, event_type, sync_id, self._path_id_for_task(task_id))

    def _on_opcode(self, code: Any, offset: int, frame: Any, task_id: int) -> bool:
        if _in_trace_processing.get():
            return False
        if self._clock_diagnostics:
            warn_if_captured_time_reference(frame)
        token = _in_trace_processing.set(True)
        try:
            path_id = self._path_id_for_task(task_id)
            if path_id is None:
                _process_opcode(frame, self, task_id)  # type: ignore[arg-type]
            else:
                engine = self.engine
                pinned = self._pinned_engine
                pinned._engine = engine
                pinned._path_id = path_id
                self.engine = pinned
                try:
                    _process_opcode(frame, self, task_id)  # type: ignore[arg-type]
                finally:
                    self.engine = engine
        finally:
            _in_trace_processing.reset(token)
        return False  # async never yields at opcode level

    def _on_exception_handled(self, code: Any, offset: int, frame: Any, _task_id: int) -> None:
        unwind_shadow_stack_for_exception(code, offset, frame, self)

    def _start_opcode_trace(self) -> None:
        """Install the opcode tracer and activate it for the event-loop thread.

        Async DPOR runs all tasks on a single event-loop thread, so we install
        the per-thread trace exactly once (on sys.settrace; no-op on
        sys.monitoring, which is global).
        """
        self._opcode_handle = start_opcode_trace(
            get_thread_id=self._get_task_id,
            on_opcode=self._on_opcode,
            remove_shadow_stack=self.remove_shadow_stack,
            on_exception_handled=self._on_exception_handled,
            detect_io=self._detect_sql or self._detect_redis,
            is_active=lambda: not (self._finished or self._error),
            tool_name="frontrun.async_dpor",
        )
        install_thread_opcode_trace(self._opcode_handle)

    def _stop_opcode_trace(self) -> None:
        """Uninstall the per-thread tracer and tear down backend resources."""
        handle = getattr(self, "_opcode_handle", None)
        if handle is None:
            return
        uninstall_thread_opcode_trace(handle)
        stop_opcode_trace(handle)
        self._opcode_handle = None

    def _row_lock_int_id(self, res_id: str) -> int:
        """Return a stable integer ID for *res_id* (allocated on first call)."""
        return self._row_lock_registry._row_lock_int_id(res_id)

    def acquire_row_locks(self, thread_id: int, resource_ids: list[str]) -> None:
        """Track SQL row locks in the async WaitForGraph for cross-resource deadlock detection.

        In the async single-threaded context we cannot block waiting for a
        holder to release.  Instead we:
        - Record the holding edge when the lock is free (or already ours).
        - Detect cycles instantly via WaitForGraph when another task holds
          the lock, raising DeadlockError so frontrun.explore reports it.
        """
        graph = _async_cooperative._async_wait_graph
        on_loop_thread = threading.get_ident() == self._event_loop_thread_id
        if on_loop_thread:
            self.report_task_first_access(thread_id, _SHARED_SYNC_ACQUIRE_KEY, "write")
        for res_id in resource_ids:
            lock_int_id = self._row_lock_int_id(res_id)
            holder = self._active_row_locks.get(res_id)
            if holder is not None and holder != thread_id:
                # Another task holds this — check for deadlock cycle
                if graph is not None:
                    cycle = graph.add_waiting(thread_id, lock_int_id, kind="row_lock")
                    if cycle is not None:
                        graph.remove_waiting(thread_id, lock_int_id, kind="row_lock")
                        desc = format_cycle(cycle, self._row_lock_registry.id_to_resource())
                        error = DeadlockError(f"Row-lock deadlock detected: {desc}", desc)
                        if self._error is None:
                            self._error = error
                            self._on_error_set()
                        raise error
                    # No cycle but contention — remove waiting edge (we can't
                    # actually block in async), let the SQL proceed.  The DB
                    # will handle the actual blocking and lock_timeout safety
                    # net prevents indefinite hangs.
                    graph.remove_waiting(thread_id, lock_int_id, kind="row_lock")
                # Even without a graph, record ownership optimistically so
                # that the DPOR engine can explore alternative interleavings.
            # Record ownership and notify graph — shared logic via registry.
            self._row_lock_registry.record_acquire(thread_id, res_id, graph)
            if on_loop_thread and self._error is None:
                self.report_task_sync(thread_id, "lock_acquire", lock_int_id)

    async def acquire_row_locks_async(self, task_id: int, resource_ids: list[str]) -> list[str]:
        """Park on contended modeled row locks without entering the real DB call.

        A wait edge must remain in the unified graph while parked: another task
        can subsequently wait on an asyncio lock held by this task and close a
        cross-resource cycle.  The old synchronous path removed the edge and
        optimistically transferred ownership before awaiting the driver, which
        hid that future cycle and let SQLite/PostgreSQL block outside the model.
        """
        self.report_task_first_access(task_id, _SHARED_SYNC_ACQUIRE_KEY, "write")
        return await self._row_lock_protocol.acquire(task_id, resource_ids)

    def release_row_locks(self, thread_id: int, resources: list[str] | None = None) -> None:
        """Release selected row locks, or all locks on COMMIT/ROLLBACK."""
        self._row_lock_protocol.release(thread_id, resources)

    def _flush_pending_io(self, task_id: int) -> None:
        """Flush pending I/O accesses to the DPOR engine."""
        with self._pending_io_lock:
            pending = self._pending_io.get(task_id, [])
            self._pending_io[task_id] = []
        path_id = self._path_id_for_task(task_id)
        report_at = getattr(self.engine, "report_synced_io_access_at", None) if path_id is not None else None
        for obj_key, kind in pending:
            if report_at is not None and path_id is not None:
                report_at(self.execution, task_id, obj_key, kind, path_id)
            else:
                self.engine.report_synced_io_access(self.execution, task_id, obj_key, kind)

    def report_and_wait(self, frame: Any, thread_id: int) -> bool:
        """Compatibility method for SQL cursor interception.

        The sync ``_sql_cursor.py`` and ``_sql_cursor_async.py`` call
        ``dpor_ctx[0].report_and_wait(None, thread_id)`` to force a
        scheduling point after SQL operations.  For async DPOR, we
        flush pending I/O but the actual scheduling happens at await
        points.  Returns True to indicate the task should continue.
        """
        if threading.get_ident() == self._event_loop_thread_id:
            self._flush_pending_io(thread_id)
        return True

    def finish_task(self, task_id: int) -> None:
        """Mark a task as finished in the DPOR engine."""
        self.execution.finish_thread(task_id)


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------


def _format_async_trace(schedule: list[int], num_tasks: int) -> str:
    """Generate a human-readable explanation of an async DPOR interleaving.

    Converts the raw schedule (list of task IDs at each scheduling point)
    into a readable description of task switches, making it easier to
    understand the interleaving that caused an invariant violation.
    """
    if not schedule:
        return "Invariant violation detected (empty schedule)."

    lines: list[str] = []
    lines.append("Invariant violation found after exploring interleaving schedule.")
    lines.append(f"Tasks: {num_tasks}, Schedule steps: {len(schedule)}")
    lines.append("")
    lines.append("Task interleaving (task ID at each scheduling point):")

    runs = group_schedule_runs(schedule)

    for i, (tid, count) in enumerate(runs):
        step_label = "step" if count == 1 else "steps"
        lines.append(f"  [{i + 1}] Task {tid}: {count} {step_label}")

    return "\n".join(lines)


async def _reproduce_async_counterexample(
    schedule_list: list[int],
    setup: Callable[[], T],
    tasks: list[Callable[[T], Coroutine[Any, Any, None]]],
    invariant: Callable[[T], bool] | None,
    num_tasks: int,
    reproduce_on_failure: int,
    timeout_per_run: float,
    deadlock_timeout: float,
    clock: ClockMode = "real",
    detect_sql: bool = False,
    detect_redis: bool = False,
    bridge_sync_io: bool = False,
    expected_task_error: tuple[type[Exception], str] | None = None,
) -> tuple[int, int]:
    """Measure how often an async DPOR counterexample reproduces."""
    successes = 0
    clock_config = ClockConfig(mode=clock)
    for _ in range(reproduce_on_failure):
        # Clear cooperative-lock global state before each replay attempt.
        _reset_async_lock_state()

        replay_clock = clock_config.new_clock()
        scheduler = _ReplayAsyncScheduler(
            schedule_list,
            num_tasks,
            deadlock_timeout=deadlock_timeout,
            virtual_clock=replay_clock,
            clock_actor_id=clock_config.actor_id(num_tasks),
            detect_sql=detect_sql,
            detect_redis=detect_redis,
            bridge_sync_io=bridge_sync_io,
            expected_deadlock=invariant is None and expected_task_error is None,
        )
        # One clock_context owns the time.* patch across setup + tasks +
        # invariant for this replay attempt.
        with clock_context(replay_clock):
            state = _call_sync_setup(setup)
            task_funcs: dict[int, Callable[..., Awaitable[None]]] = {}
            for i, task in enumerate(tasks):

                def _make_task(task_fn: Callable[[T], Coroutine[Any, Any, None]]) -> Callable[..., Awaitable[None]]:
                    def _wrapped_task() -> Awaitable[None]:
                        return task_fn(state)

                    return _wrapped_task

                task_funcs[i] = _make_task(task)

            task_funcs = wrap_auto_paused_tasks(task_funcs, scheduler)

            deadlocked = False
            try:
                await scheduler.run_all(task_funcs, timeout=timeout_per_run)
            except DeadlockError:
                deadlocked = True
            except SchedulerTimeoutError:
                # Run didn't complete within the budget — a failed reproduction.
                continue
            except Exception as exc:
                if expected_task_error is not None:
                    expected_type, expected_message = expected_task_error
                    if type(exc) is expected_type and str(exc) == expected_message:
                        successes += 1
                        continue
                if isinstance(exc, (AttributeError, TypeError, NameError)):
                    # Programming errors in our own replay plumbing (e.g. a
                    # missing scheduler attribute) must not be hidden. A task
                    # error of one of these types is accepted only when it
                    # exactly matches the finding being replayed above.
                    raise
                # Programming errors in our own replay plumbing (e.g. a missing
                # scheduler attribute) aside, a different user task failure is
                # not a reproduction of this counterexample.
                continue
            if expected_task_error is not None:
                continue
            inv_failed, _ = (
                check_invariant(invariant, state) if (invariant is not None and not deadlocked) else (False, None)
            )
        if is_reproduction_run(deadlocked=deadlocked, has_invariant=invariant is not None, invariant_failed=inv_failed):
            successes += 1
    return reproduce_on_failure, successes


@_guard_async_exploration
async def _explore_async_dpor(  # pyright: ignore[reportUnusedFunction]  # called cross-module by frontrun._strategy and contrib helpers
    setup: Callable[[], T],
    tasks: list[Callable[[T], Coroutine[Any, Any, None]]],
    invariant: Callable[[T], bool],
    max_executions: int | None = None,
    preemption_bound: int | None = 2,
    max_branches: int = 100_000,
    timeout_per_run: float = 5.0,
    stop_on_first: bool = True,
    deadlock_timeout: float = 5.0,
    detect_sql: bool = False,
    detect_redis: bool = False,
    trace_packages: list[str] | None = None,
    reproduce_on_failure: int = 10,
    total_timeout: float | None = None,
    warn_nondeterministic_sql: bool = True,
    lock_timeout: int | None = None,
    patch_sleep: bool = True,
    serializable_invariant: Callable[[T], Any] | bool = False,
    error_on_any_race: bool = False,
    clock: ClockMode = "real",
    clock_diagnostics: bool = False,
    _bridge_sync_io: bool = False,
) -> InterleavingResult:
    """Systematically explore async interleavings using DPOR.

    Async DPOR implementation; called via :func:`frontrun.explore` with async
    workers.  Instead of threads, it runs async tasks with ``await_point()`` as
    the scheduling granularity.
    The Rust DPOR engine systematically explores every distinct interleaving,
    using vector clocks to prune redundant orderings.

    When ``detect_sql=True``, async database drivers (asyncpg, aiosqlite,
    psycopg AsyncCursor, aiomysql) are monkey-patched to report SQL
    table-level accesses to the DPOR engine.  This enables DPOR to detect
    SQL-level conflicts (e.g. two tasks writing the same table) and explore
    their orderings.

    When ``detect_redis=True``, async Redis clients (redis.asyncio, coredis)
    are monkey-patched to report key-level accesses to the DPOR engine.

    Args:
        setup: Creates fresh shared state for each execution.
        tasks: List of async callables, each receiving the shared state.
        invariant: Predicate over shared state; must be True after all
            tasks complete.
        max_executions: Safety limit on total executions (None = unlimited).
        preemption_bound: Limit on preemptions per execution. 2 catches most
            bugs. None = unbounded (full DPOR).
        max_branches: Maximum scheduling points per execution.
        timeout_per_run: Timeout for each individual run.
        stop_on_first: If True (default), stop on first invariant violation.
        deadlock_timeout: Seconds to wait before declaring a deadlock.
        detect_sql: If True, patch async DBAPI drivers for SQL tracking.
        detect_redis: If True, patch async Redis clients for key-level
            conflict detection.
        trace_packages: List of package name patterns (fnmatch syntax) to
            trace in addition to user code.  By default, code in
            site-packages is skipped.  Use this to include specific
            installed packages, e.g. ``["django_*", "mylib.*"]``.
        reproduce_on_failure: When a counterexample is found, replay the
            same schedule this many times to measure reproducibility.
            Set to 0 to skip.
        total_timeout: Maximum total time in seconds for the entire
            exploration.  None means no global deadline.
        warn_nondeterministic_sql: If True (default), raise
            :class:`~frontrun.common.NondeterministicSQLError` when SQL
            INSERT statements are detected but ``lastrowid`` capture
            failed (e.g. psycopg2 without RETURNING).  Set to False to
            suppress.  When capture succeeds, INSERTs use stable
            indexical resource IDs automatically.
        lock_timeout: If set, automatically execute
            ``SET lock_timeout = '<N>ms'`` on every new PostgreSQL
            connection created through the patched ``psycopg2.connect``
            (or ``psycopg.connect``).  This prevents the cooperative
            scheduler from deadlocking when two tasks contend on the
            same PostgreSQL row lock.  Value is in milliseconds;
            2000 (2 seconds) is a good default.
        patch_sleep: If True (default), ``asyncio.sleep`` yields to the
            scheduler instead of waiting.  Required for ``clock != "real"``.
        serializable_invariant: Check serializability against sequential
            runs.  Cannot be combined with a virtual clock.
        error_on_any_race: Treat unsynchronized races as failures.
        clock: ``"real"`` (default), ``"virtual"`` (autojump virtual clock),
            or ``"explored"`` (clock advances become schedulable DPOR steps
            via a synthetic clock-actor task). ``asyncio.wait_for``,
            ``asyncio.timeout``, and ``asyncio.timeout_at`` inside explored
            tasks use virtual deadlines. See :doc:`/virtual_clock`.
        clock_diagnostics: With a virtual clock, warn when traced worker frames
            hold captured real ``time.*`` clock-read functions.

    Returns:
        InterleavingResult with exploration statistics and any counterexample.
    """
    clock_config = ClockConfig(mode=clock, diagnostics=clock_diagnostics).validate(
        patch_sleep=patch_sleep,
        serializable_invariant=serializable_invariant,
    )
    clock = clock_config.mode
    with trace_filter_scope(trace_packages):
        serial_valid_states, serial_hash_fn = await compute_serializable_baseline_async(
            setup, tasks, serializable_invariant
        )

    num_tasks = len(tasks)
    # With a virtual clock the engine gets one extra thread — the clock actor
    # (id == num_tasks); see AsyncDporScheduler.
    clock_actor_id = clock_config.actor_id(num_tasks)
    engine = make_dpor_engine(
        num_threads=num_tasks + (1 if clock_actor_id is not None else 0),
        preemption_bound=preemption_bound,
        max_branches=max_branches,
        max_executions=max_executions,
    )

    # Verdict-less accumulator: the pass verdict is only stamped by
    # certify_pass() at the end, from evidence gathered below.  ``result.exhausted``
    # stays False (fail-closed) until the search loop finishes cleanly without
    # bounds, early stops, truncation, deadlocks/crashes, or schedule divergence.
    result = InterleavingResult(property_holds=None)
    exhausted = preemption_bound is None
    workers_entered = [False] * num_tasks
    decisive_executions = 0
    inconclusive_timeouts = 0
    degradation_events: list[str] = []
    stable_ids = StableObjectIds()
    total_deadline = make_deadline(total_timeout)
    # Snapshot baseline OS threads ONCE for the whole exploration (mirroring
    # sync explore.py) so a helper thread spawned during execution 1 stays
    # classified as a live external thread in execution 2+.
    baseline_threads = [t for t in threading.enumerate() if t.is_alive()]

    clear_sql_metadata()

    # Inject SET lock_timeout on new PG connections (defect #6 workaround).
    prev_lock_timeout = get_lock_timeout()
    if lock_timeout is not None:
        set_lock_timeout(lock_timeout)

    async def _record_reproduction(
        schedule_list: list[int],
        invariant_fn: Callable[[T], bool] | None,
        task_error: Exception | None = None,
    ) -> None:
        if reproduce_on_failure <= 0 or result.reproduction_attempts != 0:
            return
        if result.counterexample is not schedule_list:
            return
        attempts, successes = await _reproduce_async_counterexample(
            schedule_list=schedule_list,
            setup=setup,
            tasks=tasks,
            invariant=invariant_fn,
            num_tasks=num_tasks,
            reproduce_on_failure=reproduce_on_failure,
            timeout_per_run=timeout_per_run,
            deadlock_timeout=deadlock_timeout,
            clock=clock,
            detect_sql=detect_sql,
            detect_redis=detect_redis,
            bridge_sync_io=_bridge_sync_io,
            expected_task_error=(type(task_error), str(task_error)) if task_error is not None else None,
        )
        result.reproduction_attempts = attempts
        result.reproduction_successes = successes

    # Single-threaded async DPOR doesn't need a real engine lock; the
    # shared NoOpLock keeps the dpor_exploration_iter contract uniform
    # across the sync (threading.Lock) and async drivers.
    engine_lock = NoOpLock()

    # With a virtual clock, pin the event loop's own clock to real monotonic
    # time.  ``BaseEventLoop.time()`` calls ``time.monotonic()``, which is
    # patched; without the pin, a loop timer scheduled from a task context
    # (where the contextvar-gated patch resolves to virtual time) would carry
    # a virtual ``when`` that the loop compares against wall-clock time —
    # deadlock-timeout timers would then never fire.  Raw loop timers stay on
    # the wall clock; asyncio.wait_for / asyncio.timeout / asyncio.timeout_at
    # are patched directly inside explored tasks.
    _loop = asyncio.get_running_loop()
    _restore_loop_time: Callable[[], None] | None = None
    _user_timers_check: Callable[[], bool] | None = None
    _untag_timers: Callable[[], None] | None = None
    if clock != "real":
        _restore_loop_time = _pin_loop_time(_loop)
        # Tag frontrun's own watchdog timers so exact deadlock detection can
        # tell them apart from user timers (see _install_frontrun_timer_tagging).
        _user_timers_check, _untag_timers = _install_frontrun_timer_tagging(_loop)

    try:
        with trace_filter_scope(trace_packages), PatchScope() as patch_scope:
            patch_scope.add(
                patch_sql,
                unpatch_sql,
                enabled=detect_sql and _bridge_sync_io,
            )
            patch_scope.add(patch_sql_async, unpatch_sql_async, enabled=detect_sql)
            patch_scope.add(patch_redis_async, unpatch_redis_async, enabled=detect_redis)
            patch_scope.add(_patch_asyncio_lock, _unpatch_asyncio_lock)
            patch_scope.add(_patch_asyncio_event, _unpatch_asyncio_event)
            patch_scope.add(_patch_asyncio_queue_condition, _unpatch_asyncio_queue_condition)
            patch_scope.add(_patch_asyncio_semaphore_barrier, _unpatch_asyncio_semaphore_barrier)
            patch_scope.add(_patch_asyncio_sleep, _unpatch_asyncio_sleep, enabled=patch_sleep)
            patch_scope.add(_patch_asyncio_timeouts, _unpatch_asyncio_timeouts, enabled=clock != "real")
            patch_scope.add(patch_time, unpatch_time, enabled=clock != "real")

            for step in dpor_exploration_iter(
                engine=engine,
                engine_lock=engine_lock,
                stable_ids=stable_ids,
                total_deadline=total_deadline,
            ):
                execution = step.execution

                # Clear wait-for graph and held-locks tracking between executions
                _reset_async_lock_state()

                # Fresh virtual clock per execution so every interleaving
                # starts from the same deterministic epoch.
                virtual_clock = clock_config.new_clock()
                scheduler = AsyncDporScheduler(
                    engine,
                    execution,
                    num_tasks,
                    deadlock_timeout=deadlock_timeout,
                    detect_sql=detect_sql,
                    detect_redis=detect_redis,
                    bridge_sync_io=_bridge_sync_io,
                    stable_ids=stable_ids,
                    virtual_clock=virtual_clock,
                    clock_mode=clock,
                    clock_actor_id=clock_actor_id,
                    user_timers_pending=_user_timers_check,
                    clock_diagnostics=clock_diagnostics,
                    baseline_threads=baseline_threads,
                )

                # One clock_context owns the time.* patch for this execution
                # across setup + tasks + invariant; worker tasks created by
                # run_all inherit the contextvar (contexts copy at create_task
                # time), so they see the same virtual time as the driver.
                with clock_context(virtual_clock):
                    state = _call_sync_setup(setup)
                    stable_ids.pre_register(state)

                    def make_task_func(
                        idx: int, task: Callable[[T], Coroutine[Any, Any, None]], s: T
                    ) -> Callable[[], Coroutine[Any, Any, None]]:
                        async def wrapper() -> None:
                            # Pass-certificate evidence: this task's body was
                            # entered (awaiting the coroutine runs its body up
                            # to the first suspension in the same step).
                            workers_entered[idx] = True
                            await task(s)

                        return wrapper

                    task_funcs: dict[int, Callable[..., Coroutine[Any, Any, None]]] = {
                        i: make_task_func(i, t, state) for i, t in enumerate(tasks)
                    }

                    deadlock_error: DeadlockError | None = None
                    task_error: Exception | None = None
                    timed_out = False
                    try:
                        await scheduler.run_all(task_funcs, timeout=timeout_per_run)  # type: ignore[arg-type]
                    except DeadlockError as e:
                        deadlock_error = e
                    except SchedulerTimeoutError:
                        timed_out = True
                    except Exception as e:
                        # Internal errors in frontrun's own scheduler plumbing
                        # must propagate rather than being disguised as a user
                        # task counterexample.
                        if scheduler._internal_error is not None and e is scheduler._internal_error:
                            raise
                        # Task raised an exception (not deadlock/timeout).
                        # This is a valid exploration outcome — the cleanup already
                        # happened in _run's finally block, so lock state is clean.
                        # Record it and check the invariant below.
                        task_error = e

                    # Mark any unfinished tasks as done in the DPOR engine
                    unfinished = [i for i in range(num_tasks) if i not in scheduler._tasks_done]
                    for i in unfinished:
                        scheduler.finish_task(i)

                    result.num_explored += 1
                    result.unique_interleavings = result.num_explored

                    if scheduler._row_lock_redirected:
                        exhausted = False
                        result.exhausted = False

                    if scheduler._truncated:
                        exhausted = False
                        result.exhausted = False
                        trunc_msg = (
                            f"Async DPOR execution {result.num_explored} was truncated at max_branches={max_branches} "
                            "(inconclusive); increase max_branches to explore the full execution."
                        )
                        if not degradation_events:
                            degradation_events.append(trunc_msg)
                        break

                    # Check for deadlock: explicit DeadlockError from wait-for
                    # graph cycle detection / exact virtual-clock detection.  A
                    # plain SchedulerTimeoutError is only an inconclusive partial
                    # run: the task may simply be waiting on a wall-clock awaitable
                    # the scheduler does not model, so do not score it as a
                    # constructive deadlock.
                    is_deadlock = False
                    deadlock_explanation = ""
                    if deadlock_error is not None:
                        is_deadlock = True
                        deadlock_explanation = f"Deadlock detected: {deadlock_error.cycle_description}"

                    if timed_out and not is_deadlock:
                        exhausted = False
                        result.exhausted = False
                        inconclusive_timeouts += 1
                        continue
                    decisive_executions += 1

                    if is_deadlock:
                        exhausted = False
                        schedule_list = record_dpor_failure(
                            result, list(execution.schedule_trace), deadlock_explanation
                        )
                        await _record_reproduction(schedule_list, None)
                        if stop_on_first:
                            return result
                    elif task_error is not None:
                        exhausted = False
                        exc_type = type(task_error).__name__
                        schedule_list = record_dpor_failure(
                            result,
                            list(execution.schedule_trace),
                            f"Task crash in execution {result.num_explored}: {exc_type}: {task_error}",
                        )
                        await _record_reproduction(schedule_list, None, task_error)
                        if stop_on_first:
                            return result

                    if warn_nondeterministic_sql:
                        ensure_no_uncaptured_inserts()

                    # --- error_on_any_race: treat unsynchronized races as failures ---
                    if error_on_any_race and not is_deadlock and task_error is None:
                        raw_races_check = engine.attribute_races()
                        if raw_races_check:
                            record_dpor_failure(
                                result,
                                list(execution.schedule_trace),
                                format_race_failure_explanation(
                                    result.num_explored,
                                    len(raw_races_check),
                                    actor_plural="tasks",
                                ),
                                races_detected=True,
                            )
                            if stop_on_first:
                                return result

                    # --- serializable_invariant: check against sequential baselines ---
                    if serial_valid_states is not None and not is_deadlock and task_error is None:
                        ser_explanation = check_serializability_violation(
                            state, serial_valid_states, serial_hash_fn, result.num_explored
                        )
                        if ser_explanation is not None:
                            record_dpor_failure(result, list(execution.schedule_trace), ser_explanation)
                            if stop_on_first:
                                return result

                    if not is_deadlock and task_error is None:
                        invariant_failed, assertion_msg = check_invariant(invariant, state)
                        if invariant_failed:
                            schedule_list = list(execution.schedule_trace)
                            trace_explanation = _format_async_trace(schedule_list, num_tasks)
                            explanation = (
                                f"AssertionError: {assertion_msg}\n\n{trace_explanation}"
                                if assertion_msg
                                else trace_explanation
                            )
                            schedule_list = record_dpor_failure(result, schedule_list, explanation)
                            await _record_reproduction(schedule_list, invariant)
                            if stop_on_first:
                                return result
            else:
                if max_executions is not None and result.num_explored >= max_executions:
                    exhausted = False
                elif total_deadline is not None and real_monotonic() > total_deadline:
                    exhausted = False
    finally:
        set_lock_timeout(prev_lock_timeout)
        if _untag_timers is not None:
            _untag_timers()
        if _restore_loop_time is not None:
            _restore_loop_time()

    result.exhausted = exhausted
    if result.property_holds is False:
        # Failures recorded with stop_on_first=False fall through to here.
        return result
    # No failure found: certify (or honestly refuse to certify) the pass.
    degradation = list(degradation_events)
    if inconclusive_timeouts > 0 and decisive_executions > 0:
        degradation.append(
            f"Async DPOR completed {decisive_executions} interleaving(s), but {inconclusive_timeouts} additional "
            "execution(s) timed out before completion. The search is inconclusive and cannot prove the property; "
            "increase timeout_per_run/deadlock_timeout or remove unmanaged wall-clock blocking from explored tasks."
        )
    if inconclusive_timeouts > 0 and decisive_executions == 0:
        vacuous_reason = (
            f"Async DPOR checked no completed interleavings: all {inconclusive_timeouts} explored execution(s) "
            "timed out before completion. This is inconclusive, not a deadlock counterexample; increase "
            "timeout_per_run/deadlock_timeout or remove unmanaged wall-clock blocking from explored tasks."
        )
    else:
        vacuous_reason = (
            f"total_timeout={total_timeout!r}s elapsed before any interleaving completed; "
            "increase total_timeout or reduce the workload"
        )
    return certify_pass(
        result=result,
        evidence=PassEvidence(
            executions=decisive_executions,
            workers_executed=workers_entered,
            degradation_events=degradation,
            exhausted_claim=exhausted,
            vacuous_reason=vacuous_reason,
        ),
    )
