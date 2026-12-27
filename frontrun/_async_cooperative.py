"""Cooperative asyncio primitives for async DPOR / random exploration.

Async mirror of the sync ``_cooperative.py``: drop-in replacements for
``asyncio.Lock`` / ``asyncio.Event`` / ``asyncio.Queue`` / ``asyncio.Condition``
whose blocking points are made visible to the DPOR (or replay) scheduler.

A task parked on a stock async primitive is invisible to the engine: it still
looks runnable, so the scheduler keeps picking it, no other task ever gets the
turn, and the run dies by wall timeout — scored as a false deadlock
counterexample.  These wrappers engine-block their waiters, hand the turn
onward, and report the wake happens-before edge so the exploration stays
faithful.

The scheduler is reached through ``_scheduler_var`` (async DPOR runs every task
on one event-loop thread, so scheduler identity is contextvar- rather than
thread-backed).  Scheduler methods used here are looked up with ``getattr`` so
the same primitive code drives both the exploration scheduler and the replay
scheduler.
"""

from __future__ import annotations

import asyncio
import asyncio.locks
import asyncio.timeouts
import functools
import inspect
import itertools
import types
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from typing import Any, ParamSpec, TypeVar

from frontrun import _real_threading as _rt
from frontrun._async_autopause import _in_scheduler_pause, _scheduler_var, _task_id_var
from frontrun._deadlock import DeadlockError, WaitForGraph, format_cycle
from frontrun._dpor_core import event_wake_sync_id
from frontrun._opcode_observer import _make_object_key
from frontrun.async_scheduler import SchedulerTimeoutError

__all__ = [
    "_CooperativeAsyncBarrier",
    "_CooperativeAsyncBoundedSemaphore",
    "_CooperativeAsyncCondition",
    "_CooperativeAsyncEvent",
    "_CooperativeAsyncLock",
    "_CooperativeAsyncQueue",
    "_CooperativeAsyncSemaphore",
    "_async_parked_barriers",
    "_async_parked_conditions",
    "_async_parked_events",
    "_async_parked_queues",
    "_async_parked_semaphores",
    "_async_task_held_locks",
    "_async_wake_sync_id",
    "_guard_async_exploration",
    "_patch_asyncio_event",
    "_patch_asyncio_lock",
    "_patch_asyncio_queue_condition",
    "_patch_asyncio_semaphore_barrier",
    "_real_asyncio_condition",
    "_real_asyncio_sleep",
    "_release_task_async_locks",
    "_reset_async_lock_state",
    "_unpatch_asyncio_event",
    "_unpatch_asyncio_lock",
    "_unpatch_asyncio_queue_condition",
    "_unpatch_asyncio_semaphore_barrier",
    "_wake_parked_async_event_waiters",
    "_wake_parked_async_primitive_waiters",
]

_P = ParamSpec("_P")
_R = TypeVar("_R")
_async_exploration_lock = _rt.lock()


def _guard_async_exploration(func: Callable[_P, Awaitable[_R]]) -> Callable[_P, Coroutine[Any, Any, _R]]:
    """Reject overlapping async explorations before global patching begins."""

    @functools.wraps(func)
    async def guarded(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        if not _async_exploration_lock.acquire(blocking=False):
            raise RuntimeError(
                "concurrent async exploration is unsupported because asyncio patches and scheduler state are process-wide"
            )
        try:
            return await func(*args, **kwargs)
        finally:
            _async_exploration_lock.release()

    return guarded


# Saved originals, captured before any patching runs (used internally by
# cooperative wrappers).  The ``_saved_*`` globals below capture whatever was
# installed when the outermost patch scope started so teardown restores it.
_real_asyncio_lock = asyncio.Lock
_real_asyncio_event = asyncio.Event
_real_asyncio_queue = asyncio.Queue
_real_asyncio_lifo_queue = asyncio.LifoQueue
_real_asyncio_priority_queue = asyncio.PriorityQueue
_real_asyncio_condition = asyncio.Condition
_real_asyncio_semaphore = asyncio.Semaphore
_real_asyncio_bounded_semaphore = asyncio.BoundedSemaphore
_real_asyncio_barrier = asyncio.Barrier
_real_asyncio_sleep = asyncio.sleep

_saved_asyncio_lock = asyncio.Lock
_saved_asyncio_locks_lock = asyncio.locks.Lock
_saved_asyncio_event = asyncio.Event
_saved_asyncio_locks_event = asyncio.locks.Event
_saved_asyncio_queue = asyncio.Queue
_saved_asyncio_lifo_queue = asyncio.LifoQueue
_saved_asyncio_priority_queue = asyncio.PriorityQueue
_saved_asyncio_queues_queue = asyncio.queues.Queue
_saved_asyncio_queues_lifo_queue = asyncio.queues.LifoQueue
_saved_asyncio_queues_priority_queue = asyncio.queues.PriorityQueue
_saved_asyncio_condition = asyncio.Condition
_saved_asyncio_locks_condition = asyncio.locks.Condition
_saved_asyncio_semaphore = asyncio.Semaphore
_saved_asyncio_bounded_semaphore = asyncio.BoundedSemaphore
_saved_asyncio_barrier = asyncio.Barrier
_saved_asyncio_locks_semaphore = asyncio.locks.Semaphore
_saved_asyncio_locks_bounded_semaphore = asyncio.locks.BoundedSemaphore
_saved_asyncio_locks_barrier = asyncio.locks.Barrier

_async_lock_patch_count = 0
_async_event_patch_count = 0
_async_queue_condition_patch_count = 0
_async_semaphore_barrier_patch_count = 0
_async_patch_lock = _rt.lock()

# Per-lock wait-for graph for async DPOR deadlock detection.
_async_wait_graph: WaitForGraph | None = None
# Reverse map: task_id → set of lock objects held by that task.
# Used to force-release locks when a task finishes without calling release().
_async_task_held_locks: dict[int, set[Any]] = {}
# Reverse map: task_id → set of binary semaphores held by that task.
_async_task_held_semaphores: dict[int, set[_CooperativeAsyncSemaphore]] = {}


def _in_virtual_timed_wait(scheduler: Any, task_id: int) -> bool:
    """Whether *task_id* is guarded by a pending virtual timeout deadline.

    True while an enclosing ``asyncio.timeout`` / ``asyncio.wait_for`` has a
    timeout-kind deadline registered with the scheduler's coordinator: the
    clock actor will cancel the task at that virtual deadline, so a lock wait
    it performs cannot be a *permanent* deadlock (timeout-based avoidance).
    """
    deadlines = getattr(scheduler, "_deadlines", None)
    return deadlines is not None and bool(deadlines.in_timed_wait(task_id))


def _in_real_timed_wait() -> bool:
    """Whether the current task is guarded by a pending real-clock asyncio timeout.

    On Python 3.12+ both ``asyncio.timeout`` and ``asyncio.wait_for`` schedule
    a ``Timeout._on_timeout`` timer handle targeting the current task.  On
    Python 3.11 ``asyncio.wait_for`` instead schedules a ``_release_waiter``
    timer handle whose waiter Future is also bound in a ``functools.partial``
    done-callback on the wrapped child task.
    """
    from frontrun.async_scheduler import _in_frontrun_timer

    if _in_frontrun_timer.get():
        return False
    try:
        loop = asyncio.get_running_loop()
        task = asyncio.current_task(loop)
    except RuntimeError:
        return False
    if task is None:
        return False
    scheduled = getattr(loop, "_scheduled", None)
    ready = getattr(loop, "_ready", None)
    if scheduled is None and ready is None:
        return False
    timeout_cls = asyncio.timeouts.Timeout
    wait_for_waiters: set[Any] = set()
    for handle in itertools.chain(scheduled or (), ready or ()):
        if handle.cancelled():
            continue
        callback = getattr(handle, "_callback", None)
        owner = getattr(callback, "__self__", None)
        if isinstance(owner, timeout_cls) and getattr(owner, "_task", None) is task:
            return True
        if getattr(callback, "__name__", None) == "_release_waiter":
            args = getattr(handle, "_args", ())
            if args:
                wait_for_waiters.add(args[0])
    if wait_for_waiters:
        for cb, _ctx in getattr(task, "_callbacks", None) or ():
            if (
                isinstance(cb, functools.partial)
                and getattr(cb.func, "__name__", None) == "_release_waiter"
                and cb.args
                and cb.args[0] in wait_for_waiters
            ):
                return True
    return False


# Cooperative primitives that currently have at least one task parked in a
# blocking call.  When an abort (exact deadlock / watchdog timeout) fires,
# these waiters must be woken so the tasks free-run to completion and the
# outer driver surfaces the real error instead of hanging to the wall timeout.
_async_parked_events: set[_CooperativeAsyncEvent] = set()
_async_parked_queues: set[_CooperativeAsyncQueue[Any]] = set()
_async_parked_conditions: set[_CooperativeAsyncCondition] = set()
_async_parked_semaphores: set[_CooperativeAsyncSemaphore] = set()
_async_parked_barriers: set[_CooperativeAsyncBarrier] = set()


# ---------------------------------------------------------------------------
# Active-scheduler context (single "is async-DPOR active for this task?" gate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _AsyncDporContext:
    """Bundle of the scheduler state a cooperative primitive needs to engage.

    Async DPOR / replay runs every task on one event-loop thread, so both the
    scheduler and the logical ``task_id`` are contextvar-backed rather than
    thread-backed.  A cooperative primitive only participates in exploration
    when *all three* of {scheduler set, engine present, task_id set} hold; any
    partial state means "no active context, fall through to stock behaviour".
    This type makes that a single value instead of a re-open-coded conjunction.

    ``_error`` is deliberately *not* folded into the presence check: it is a
    mid-flight abort flag whose fallback differs per site (some return, some
    raise, some skip only the sync-edge report, and ``Lock.acquire``'s
    scheduling point ignores it entirely).  Sites read it explicitly via
    :attr:`errored`.
    """

    scheduler: Any
    engine: Any
    task_id: int

    @property
    def errored(self) -> bool:
        """Whether the scheduler has aborted (exact deadlock / watchdog timeout)."""
        return self.scheduler._error is not None


def _active_dpor_context() -> _AsyncDporContext | None:
    """Return the active async-DPOR/replay context, or ``None`` if inactive.

    Returns a context only when a scheduler is installed in the contextvar, it
    carries a DPOR/replay ``engine``, and a logical ``task_id`` is set — the
    conjunction every cooperative primitive open-coded before.  The ``engine``
    term is always satisfiable here: these primitives run only while patched by
    the async-DPOR path (``async_dpor._patch_asyncio_*``), whose active
    scheduler is always the exploration or replay scheduler (both hold a
    non-None ``engine``).  The random shuffler — the one engine-less scheduler —
    never patches these primitives, so it never reaches this code.
    """
    scheduler = _scheduler_var.get()
    if scheduler is None or getattr(scheduler, "_finished", False):
        return None
    engine = getattr(scheduler, "engine", None)
    if engine is None:
        return None
    task_id = _task_id_var.get()
    if task_id is None:
        return None
    return _AsyncDporContext(scheduler, engine, task_id)


# ---------------------------------------------------------------------------
# Shared state-access / wake-sync helpers (single copy, shared by all primitives)
# ---------------------------------------------------------------------------


def _stable_obj_id(scheduler: Any, obj: object) -> int:
    """Return a schedule-stable object ID when available, falling back to ``id(obj)``."""
    stable_ids = getattr(scheduler, "_stable_ids", None)
    return stable_ids.get(obj) if stable_ids is not None else id(obj)


def _report_state_access(obj: object, suffix: str, kind: str) -> None:
    """Report a non-attribute synthetic access to a primitive's ``__*_state__`` object.

    Uses ``report_task_first_access`` (non-attribute race) so synthetic state
    conflicts drive DPOR exploration without tripping ``error_on_any_race=True``.
    """
    ctx = _active_dpor_context()
    if ctx is None or ctx.errored:
        return
    scheduler = ctx.scheduler
    obj_id = _stable_obj_id(scheduler, obj)
    key = _make_object_key(obj_id, suffix)
    report = getattr(scheduler, "report_task_first_access", None) or scheduler.report_task_access
    report(ctx.task_id, key, kind)


def _async_wake_sync_id(scheduler: Any, obj: object, waiter: int) -> int:
    return event_wake_sync_id(_stable_obj_id(scheduler, obj), waiter)


def _publish_peer_sync_edges(scheduler: Any, sender_task_id: int, obj: object) -> None:
    """Publish happens-before ``lock_release`` edges for all peer tasks.

    Used by Event.set() and Queue.put_nowait() so fast-path consumers that do
    not park in ``_engine_parked_wait`` still join the producer's vector clock.
    """
    num_tasks = getattr(scheduler, "_num_engine_tasks", 0)
    for peer in range(num_tasks):
        if peer != sender_task_id:
            scheduler.report_task_sync(sender_task_id, "lock_release", _async_wake_sync_id(scheduler, obj, peer))


async def _advance_and_pause(scheduler: Any, task_id: int, marker: Any, *, force: bool = False) -> None:
    """Close any in-progress turn segment, then pause at a fresh scheduling point.

    When ``force`` is False and the task has not yet emitted any sync event in
    its current turn (e.g. immediately after entering the task or resuming from
    an ``await``), skip advancing so DPOR does not split an empty prefix turn
    before the primitive operation (which degrades Mazurkiewicz trace counts).
    """
    pause = getattr(scheduler, "pause", None)
    if pause is None:
        return
    if not force:
        has_turn_sync = getattr(scheduler, "has_turn_sync", None)
        if has_turn_sync is not None and not has_turn_sync(task_id):
            return
    on_task_yielded = getattr(scheduler, "on_task_yielded", None)
    if on_task_yielded is not None:
        depth = _in_scheduler_pause.get()
        _in_scheduler_pause.set(depth + 1)
        try:
            async with scheduler._condition:
                on_task_yielded(task_id)
                scheduler._condition.notify_all()
        finally:
            _in_scheduler_pause.set(depth)
    await pause(task_id, marker)


def _unblock_primitive_waiter(scheduler: Any, waiter: int) -> None:
    """Make a physically-woken primitive waiter replay-runnable immediately.

    The engine unblock and the replay scheduler's ``_event_blocked`` view are
    one logical transition.  Waiting until the future resumes to update the
    latter lets replay skip the waiter's recorded slot even though exploration
    can schedule it immediately after the engine unblock.
    """
    event_blocked = getattr(scheduler, "_event_blocked", None)
    if event_blocked is not None:
        event_blocked.discard(waiter)
    scheduler.execution.unblock_thread(waiter)


async def _engine_parked_wait(
    scheduler: Any,
    task_id: int,
    fut: Awaitable[Any],
    *,
    parked_set: set[Any],
    obj: Any,
    reason: str,
    cleanup: Callable[[], None],
    on_wake: Callable[[], Awaitable[None]] | None = None,
    on_finally: Callable[[], Awaitable[None]] | None = None,
) -> Any:
    """Shared park/wake protocol for cooperative Event/Queue/Condition waits.

    Centralises the sequence that was copy-pasted across ``Event.wait`` /
    ``Queue.get`` / ``Queue.put`` / ``Condition.wait``: register in *parked_set*
    → engine-``block_thread`` → bump ``_in_scheduler_pause`` → ``kick`` the turn
    onward → ``await`` the physical wake *fut* → ``unblock_thread`` →
    ``wait_until_scheduled_after_block`` → report the ``lock_acquire`` wake edge,
    with a finally that runs *cleanup*, unblocks if the wake never landed, runs
    *on_finally*, and finally restores the pause depth.

    The caller performs any primitive-specific setup (registering its waiter,
    and for ``Condition`` releasing its lock) *before* calling, and passes:

    - *cleanup*: removes the caller's waiter and drops *obj* from *parked_set*
      when none remain; runs exactly once in the finally.
    - *on_wake*: optional hook run after the physical unblock and before the
      reschedule wait — this is where ``Condition.wait`` re-acquires its lock
      (kept in the caller, not inlined here) and ``Event.wait`` self-removes its
      waiter before a possible concurrent ``set()``.
    - *on_finally*: optional hook run in the finally after the unblock-if-needed
      and before the pause-depth restore, still under the elevated pause depth —
      this is where ``Condition.wait`` runs its exception-safe lock re-acquire.
    """
    parked_set.add(obj)
    event_blocked = scheduler._event_blocked
    if event_blocked is not None:
        event_blocked.add(task_id)
    scheduler.execution.block_thread(task_id)
    depth = _in_scheduler_pause.get()
    _in_scheduler_pause.set(depth + 1)
    unblocked = False
    try:
        await scheduler.kick_stalled_schedule(task_id)
        result = await fut
        scheduler.execution.unblock_thread(task_id)
        unblocked = True
        if event_blocked is not None:
            event_blocked.discard(task_id)
        if on_wake is not None:
            await on_wake()
        if scheduler._error is None:
            await scheduler.wait_until_scheduled_after_block(task_id, reason)
        if scheduler._error is None:
            scheduler.report_task_sync(task_id, "lock_acquire", _async_wake_sync_id(scheduler, obj, task_id))
        return result
    finally:
        cleanup()
        if event_blocked is not None:
            event_blocked.discard(task_id)
        if not unblocked:
            scheduler.execution.unblock_thread(task_id)
        if on_finally is not None:
            await on_finally()
        _in_scheduler_pause.set(depth)


def _reset_async_lock_state() -> None:
    """Clear all cooperative-lock global state (graph edges, owners, held sets).

    Must run before each exploration execution AND each replay attempt: stale
    wait-for edges / lock owners / held-locks from a prior run (compounded by
    id() reuse) leak into the next one and cause spurious DeadlockError or
    phantom ownership.
    """
    if _async_wait_graph is not None:
        _async_wait_graph.clear()
    _async_task_held_locks.clear()
    _async_task_held_semaphores.clear()
    _async_parked_events.clear()
    _async_parked_queues.clear()
    _async_parked_conditions.clear()
    _async_parked_semaphores.clear()
    _async_parked_barriers.clear()


def _wake_parked_async_event_waiters() -> None:
    for event in list(_async_parked_events):
        event._event.set()


def _wake_parked_async_primitive_waiters() -> None:
    _wake_parked_async_event_waiters()
    for queue_obj in list(_async_parked_queues):
        queue_obj._wake_all_for_abort()
    for condition in list(_async_parked_conditions):
        condition._wake_all_for_abort()
    for sem in list(_async_parked_semaphores):
        sem._wake_all_for_abort()
    for barrier in list(_async_parked_barriers):
        barrier._wake_all_for_abort()


# ---------------------------------------------------------------------------
# Cooperative asyncio.Lock with deadlock detection
# ---------------------------------------------------------------------------


class _CooperativeAsyncLock:
    """Drop-in asyncio.Lock replacement with wait-for graph deadlock detection.

    When a task tries to acquire a held lock, registers a waiting edge
    in the global WaitForGraph.  If adding the edge creates a cycle,
    raises DeadlockError immediately instead of blocking forever.

    Every acquire() is also a DPOR scheduling point (via await_point()).
    This is necessary because asyncio.Lock.acquire() on a free lock
    completes synchronously without yielding, which would prevent DPOR
    from interleaving lock acquisitions across tasks.
    """

    def __init__(self) -> None:
        self._lock = _real_asyncio_lock()
        self._owner: int | None = None
        # asyncio.Lock preserves waiter fairness: after release() wakes the
        # first queued waiter, locked() is briefly false but a new acquire
        # still queues behind that waiter.  Keep the corresponding task order
        # so DPOR models that handoff as blocking instead of scheduling the
        # new acquirer while its real coroutine is parked.
        self._waiters: list[int] = []

    def locked(self) -> bool:
        result = self._lock.locked()
        _report_state_access(self, "__lock_state__", "read")
        return result

    async def acquire(self) -> bool:
        task_id = _task_id_var.get()
        graph = _async_wait_graph

        # Make lock acquisition a DPOR scheduling point so the engine
        # can interleave different tasks' lock acquisitions.  Without
        # this, asyncio.Lock.acquire() on a free lock completes
        # synchronously and DPOR never sees the interleaving where
        # two tasks hold conflicting locks simultaneously.
        #
        # The scheduler.pause() call sets _in_scheduler_pause so the
        # coroutine wrapper won't insert a redundant scheduling point
        # for the pause's own yields.
        scheduler = _scheduler_var.get()
        ctx = _active_dpor_context()
        # Every lock acquisition is a DPOR scheduling boundary BEFORE acquiring
        # the underlying lock so both acquisition orders and inter-critical-section
        # interleavings (including synchronous critical sections with no inner
        # awaits) are directly reachable.
        needs_cross_resource_pause = bool(
            scheduler is not None
            and (getattr(scheduler, "_detect_sql", False) or getattr(scheduler, "_detect_redis", False))
        )
        already_holds_lock = bool(task_id is not None and _async_task_held_locks.get(task_id))
        if ctx is not None and _in_scheduler_pause.get() == 0:
            stable_id = _stable_obj_id(ctx.scheduler, self)
            await _advance_and_pause(
                ctx.scheduler,
                ctx.task_id,
                ("lock_acquire", stable_id),
                force=already_holds_lock or needs_cross_resource_pause,
            )

        lock_was_held = self._lock.locked()
        handoff_owner = self._waiters[0] if self._waiters else None
        acquire_will_block = lock_was_held or handoff_owner is not None
        if task_id is not None and graph is not None and acquire_will_block:
            graph_lock_id = id(self)
            # A waiter guarded by a *virtual* timeout (asyncio.timeout /
            # wait_for registered a timeout-kind deadline for this task)
            # cannot participate in a permanent deadlock: the clock actor
            # cancels it at the deadline and its unwind releases whatever it
            # holds — the classic timeout-based avoidance pattern.  It must
            # therefore register no wait-for-graph edge (mirroring the sync
            # rule in _cooperative._timed_acquire_state); an edge here scores
            # a provably-recovering program as a DeadlockError counterexample.
            timed_wait = _in_virtual_timed_wait(scheduler, task_id) or _in_real_timed_wait()
            if not timed_wait:
                # Register: this task is waiting for this lock
                cycle = graph.add_waiting(task_id, graph_lock_id)
                if cycle is not None:
                    graph.remove_waiting(task_id, graph_lock_id)
                    desc = format_cycle(cycle)
                    error = DeadlockError(f"Async lock deadlock detected: {desc}", desc)
                    # Put the scheduler into abort mode before unwinding user
                    # context managers. Their cleanup awaits (for example an
                    # aiosqlite rollback/close) must free-run; continuing to
                    # schedule cleanup after the cycle is proven can strand a
                    # physical transaction and leave its worker thread blocked.
                    if scheduler is not None:
                        await scheduler._report_error(error)
                    raise error
            # Mark this task as blocked in the DPOR execution so the engine
            # won't schedule it while it's waiting for the lock.  Also track
            # the lock holder so _schedule_next can redirect to the holder
            # if needed.
            if scheduler is not None:
                scheduler.execution.block_thread(task_id)
                effective_owner = self._owner if self._owner is not None else handoff_owner
                if effective_owner is not None:
                    scheduler._lock_blocked[task_id] = effective_owner
            # Set _in_scheduler_pause so the AutoPauseCoroutine passes
            # the lock's internal yields through to the event loop without
            # inserting scheduling points.  Without this, the DPOR scheduler
            # would try to schedule at every yield of the lock's acquire,
            # creating a deadlock (the blocked task can't proceed but the
            # scheduler keeps picking it).
            depth = _in_scheduler_pause.get()
            _in_scheduler_pause.set(depth + 1)
            self._waiters.append(task_id)
            try:
                # If blocking ourselves left nothing engine-runnable (the
                # holder may be parked in sleep_until with no scheduling
                # points until the clock advances), hand the turn onward now
                # — otherwise no one ever calls _schedule_next and the run
                # dies by deadlock timeout: a false deadlock counterexample.
                if scheduler is not None:
                    await scheduler.kick_stalled_schedule(task_id)
                    if self._lock.locked():
                        # If the previous holder released and another task
                        # acquired the lock while kick_stalled_schedule yielded,
                        # _wake_next_waiter may have unblocked us and cleared
                        # _lock_blocked[task_id].  Re-establish both before
                        # entering self._lock.acquire().
                        scheduler.execution.block_thread(task_id)
                        new_owner = self._owner
                        if new_owner is None:
                            new_owner = next((w for w in self._waiters if w != task_id), None)
                        if new_owner is not None:
                            scheduler._lock_blocked[task_id] = new_owner
                result = await self._lock.acquire()
            finally:
                _in_scheduler_pause.set(depth)
                self._waiters.remove(task_id)
                if not timed_wait:
                    graph.remove_waiting(task_id, graph_lock_id)
                if scheduler is not None:
                    scheduler.execution.unblock_thread(task_id)
                    scheduler._lock_blocked.pop(task_id, None)
            # Wait until DPOR schedules this woken task before reporting
            # lock_acquire and entering the critical section (skipped when
            # called nested inside Condition.wait's elevated pause, which runs
            # its own wait_until_scheduled_after_block).
            #
            # Record ownership immediately once the physical lock is acquired
            # so deadlock detection and cleanup see the real holder even if
            # waiting to be rescheduled is cancelled.
            self._owner = task_id
            _async_task_held_locks.setdefault(task_id, set()).add(self)
            graph.add_holding(task_id, graph_lock_id)
            if scheduler is not None and scheduler._error is None and _in_scheduler_pause.get() == 0:
                try:
                    await scheduler.wait_until_scheduled_after_block(task_id, "lock acquire")
                except BaseException:
                    if self._owner == task_id:
                        self._owner = None
                    held = _async_task_held_locks.get(task_id)
                    if held is not None:
                        held.discard(self)
                    graph.remove_holding(task_id, graph_lock_id)
                    if self._lock.locked():
                        self._lock.release()
                    self._wake_next_waiter(scheduler, task_id)
                    raise
            if scheduler is not None:
                stable_id = _stable_obj_id(scheduler, self)
                scheduler.report_task_sync(task_id, "lock_acquire", stable_id)
                _report_state_access(self, "__lock_state__", "weak_write")
            return result
        else:
            result = await self._lock.acquire()

        # Record ownership
        if task_id is not None and graph is not None:
            graph_lock_id = id(self)
            self._owner = task_id
            _async_task_held_locks.setdefault(task_id, set()).add(self)
            graph.add_holding(task_id, graph_lock_id)
            scheduler = _scheduler_var.get()
            if scheduler is not None:
                stable_id = _stable_obj_id(scheduler, self)
                scheduler.report_task_sync(task_id, "lock_acquire", stable_id)
                _report_state_access(self, "__lock_state__", "weak_write")

        return result

    def _wake_next_waiter(self, scheduler: Any, prev_owner: int | None) -> None:
        """Synchronously unblock the waiter woken by ``self._lock.release()``."""
        if not self._waiters or scheduler is None:
            return
        next_waiter = self._waiters[0]
        next_idx = 0
        real_waiters = getattr(self._lock, "_waiters", None)
        if real_waiters is not None and len(real_waiters) == len(self._waiters):
            for idx, (waiter_tid, waiter_fut) in enumerate(zip(self._waiters, real_waiters, strict=True)):
                if not waiter_fut.cancelled():
                    next_waiter = waiter_tid
                    next_idx = idx
                    break
        _unblock_primitive_waiter(scheduler, next_waiter)
        lock_blocked = getattr(scheduler, "_lock_blocked", None)
        if lock_blocked is not None:
            lock_blocked.pop(next_waiter, None)
            if prev_owner is not None:
                for other_waiter in self._waiters[next_idx + 1 :]:
                    if lock_blocked.get(other_waiter) == prev_owner:
                        lock_blocked[other_waiter] = next_waiter

    def release(self) -> None:
        graph = _async_wait_graph
        owner_task_id = self._owner
        scheduler = _scheduler_var.get()
        if owner_task_id is not None:
            caller_task_id = _task_id_var.get()
            sync_task_id = caller_task_id if caller_task_id is not None else owner_task_id
            graph_lock_id = id(self)
            if graph is not None:
                graph.remove_holding(owner_task_id, graph_lock_id)
            held = _async_task_held_locks.get(owner_task_id)
            if held is not None:
                held.discard(self)
            if scheduler is not None:
                stable_id = _stable_obj_id(scheduler, self)
                scheduler.report_task_sync(sync_task_id, "lock_release", stable_id)
                _report_state_access(self, "__lock_state__", "weak_write")
            self._owner = None
        self._lock.release()
        self._wake_next_waiter(scheduler, owner_task_id)

    async def __aenter__(self) -> None:
        await self.acquire()
        return None

    async def __aexit__(self, *args: Any) -> None:
        self.release()


def _release_task_async_locks(task_id: int) -> None:
    """Force-release all asyncio.Lock objects held by *task_id*.

    Called when a task finishes (normally or via exception) without
    explicitly releasing its locks.  Cleans up both the WaitForGraph
    holding edges and the underlying real asyncio.Lock objects.
    """
    graph = _async_wait_graph
    scheduler = _scheduler_var.get()
    held_sems = _async_task_held_semaphores.pop(task_id, None)
    if held_sems:
        for sem_obj in list(held_sems):
            if graph is not None:
                graph.remove_holding(task_id, id(sem_obj))
            sem_obj._holder_counts.pop(task_id, None)
    held = _async_task_held_locks.pop(task_id, None)
    if not held:
        return
    for lock_obj in list(held):
        lock_id = id(lock_obj)
        if graph is not None:
            graph.remove_holding(task_id, lock_id)
        if scheduler is not None:
            stable_id = _stable_obj_id(scheduler, lock_obj)
            report_sync = getattr(scheduler, "report_task_sync", None)
            if report_sync is not None:
                report_sync(task_id, "lock_release", stable_id)
        lock_obj._owner = None
        if lock_obj._lock.locked():
            lock_obj._lock.release()
            lock_obj._wake_next_waiter(scheduler, task_id)


def _patch_asyncio_lock() -> None:
    """Replace asyncio.Lock with cooperative deadlock-detecting version."""
    global _async_lock_patch_count, _async_wait_graph  # noqa: PLW0603
    global _saved_asyncio_lock, _saved_asyncio_locks_lock  # noqa: PLW0603
    with _async_patch_lock:
        _async_lock_patch_count += 1
        if _async_lock_patch_count > 1:
            return
        _saved_asyncio_lock = asyncio.Lock
        _saved_asyncio_locks_lock = asyncio.locks.Lock
        _async_wait_graph = WaitForGraph()
        asyncio.Lock = _CooperativeAsyncLock  # type: ignore[assignment,misc]
        asyncio.locks.Lock = _CooperativeAsyncLock  # type: ignore[assignment,misc]


def _unpatch_asyncio_lock() -> None:
    """Restore previous asyncio.Lock."""
    global _async_lock_patch_count, _async_wait_graph  # noqa: PLW0603
    with _async_patch_lock:
        if _async_lock_patch_count <= 0:
            return
        _async_lock_patch_count -= 1
        if _async_lock_patch_count > 0:
            return
        asyncio.Lock = _saved_asyncio_lock  # type: ignore[assignment,misc]
        asyncio.locks.Lock = _saved_asyncio_locks_lock  # type: ignore[assignment,misc]
        _reset_async_lock_state()
        _async_wait_graph = None


# ---------------------------------------------------------------------------
# Cooperative asyncio.Event
# ---------------------------------------------------------------------------


class _CooperativeAsyncEvent:
    """Drop-in asyncio.Event replacement that engine-blocks its waiters.

    A task parked on a stock ``asyncio.Event`` is invisible to the DPOR
    engine: it still looks runnable, so the scheduler keeps picking it, no
    other task ever gets the turn, and the run dies by wall timeout — scored
    as a false deadlock counterexample (the event analogue of a task parked
    on an ``asyncio.Lock``).  Blocking the waiter in the engine hands the
    turn onward, and ``set()`` / wake report the ``set() → wait()-return``
    happens-before edge (mirroring the sync ``CooperativeEvent``).
    """

    def __init__(self) -> None:
        self._event = _real_asyncio_event()
        # task_ids currently engine-blocked in wait(), in park order.
        self._waiters: list[int] = []

    def is_set(self) -> bool:
        result = self._event.is_set()
        _report_state_access(self, "__event_state__", "read")
        if result:
            ctx = _active_dpor_context()
            if ctx is not None and not ctx.errored:
                ctx.scheduler.report_task_sync(
                    ctx.task_id, "lock_acquire", _async_wake_sync_id(ctx.scheduler, self, ctx.task_id)
                )
        return result

    def clear(self) -> None:
        _report_state_access(self, "__event_state__", "write")
        self._event.clear()

    async def wait(self) -> bool:
        ctx = _active_dpor_context()

        # Same scheduling point as _CooperativeAsyncLock.acquire: without it
        # the set()/wait() ordering on an already-set event is never a DPOR
        # choice (Event.wait on a set event completes synchronously).
        if ctx is not None and _in_scheduler_pause.get() == 0:
            await _advance_and_pause(ctx.scheduler, ctx.task_id, ("event_wait", _stable_obj_id(ctx.scheduler, self)))

        # Report the state read before branching so a waiter that blocks still
        # records its dependency on set()/clear() (otherwise [waiter, pulse]
        # misses the deadlocking [pulse, waiter] interleaving).
        _report_state_access(self, "__event_state__", "read")
        if self._event.is_set():
            if ctx is not None and not ctx.errored:
                ctx.scheduler.report_task_sync(
                    ctx.task_id, "lock_acquire", _async_wake_sync_id(ctx.scheduler, self, ctx.task_id)
                )
            return True
        # A scheduler-detected deadlock/timeout aborts the run: tasks free-run
        # to completion (see InterleavedLoop.run_all), so waiting here would
        # hang until the outer wall timeout.  Deliberately broader than the
        # active-context gate below: this fires whenever a scheduler is set and
        # has errored, even in the defensive state where no task_id is bound —
        # so an aborted run always free-runs rather than parking.
        scheduler = _scheduler_var.get()
        if scheduler is not None and scheduler._error is not None:
            return True

        if ctx is None:
            return await self._event.wait()
        task_id = ctx.task_id
        scheduler = ctx.scheduler

        # Between the is_set() probe above and block_thread below there are
        # no awaits, and async DPOR is single-threaded — no set() can slip
        # in unobserved (the sync CooperativeEvent needs an engine-lock
        # dance for the same guarantee).
        self._waiters.append(task_id)

        def _drop_waiter() -> None:
            # set() iterates _waiters without removing, so a woken waiter must
            # self-remove before a possible concurrent second set() re-reports it.
            if task_id in self._waiters:
                self._waiters.remove(task_id)
            if not self._waiters:
                _async_parked_events.discard(self)

        async def _on_wake() -> None:
            _drop_waiter()

        return await _engine_parked_wait(
            scheduler,
            task_id,
            self._event.wait(),
            parked_set=_async_parked_events,
            obj=self,
            reason="event wait",
            cleanup=_drop_waiter,
            on_wake=_on_wake,
        )

    def set(self) -> None:
        ctx = _active_dpor_context()
        if ctx is not None and not ctx.errored:
            scheduler = ctx.scheduler
            _report_state_access(self, "__event_state__", "write")
            # Publish happens-before edges for all peers so fast-path wait() /
            # is_set() consumers join the setter's vector clock.  Skip any
            # waiter in self._waiters that was already removed from
            # _event_blocked (e.g. a virtual wait_for timeout that fired before
            # its cancelled inner Event.wait removed itself) so we do not
            # manufacture a spurious edge for that stale waiter.
            stale_waiters = {w for w in self._waiters if w not in scheduler._event_blocked}
            emitted: set[int] = set()
            num_tasks = getattr(scheduler, "_num_engine_tasks", 0)
            for peer in range(num_tasks):
                if peer != ctx.task_id and peer not in stale_waiters:
                    scheduler.report_task_sync(ctx.task_id, "lock_release", _async_wake_sync_id(scheduler, self, peer))
                    emitted.add(peer)
            for waiter in list(self._waiters):
                if waiter in stale_waiters:
                    continue
                if waiter not in emitted:
                    scheduler.report_task_sync(
                        ctx.task_id, "lock_release", _async_wake_sync_id(scheduler, self, waiter)
                    )
                    emitted.add(waiter)
                _unblock_primitive_waiter(scheduler, waiter)
        self._event.set()

    def __repr__(self) -> str:
        return f"<_CooperativeAsyncEvent set={self._event.is_set()}>"


def _patch_asyncio_event() -> None:
    global _async_event_patch_count, _saved_asyncio_event, _saved_asyncio_locks_event  # noqa: PLW0603
    with _async_patch_lock:
        _async_event_patch_count += 1
        if _async_event_patch_count == 1:
            _saved_asyncio_event = asyncio.Event
            _saved_asyncio_locks_event = asyncio.locks.Event
            asyncio.Event = _CooperativeAsyncEvent  # type: ignore[assignment,misc]
            asyncio.locks.Event = _CooperativeAsyncEvent  # type: ignore[assignment,misc]


def _unpatch_asyncio_event() -> None:
    global _async_event_patch_count  # noqa: PLW0603
    with _async_patch_lock:
        if _async_event_patch_count <= 0:
            return
        _async_event_patch_count -= 1
        if _async_event_patch_count > 0:
            return
        asyncio.Event = _saved_asyncio_event  # type: ignore[assignment,misc]
        asyncio.locks.Event = _saved_asyncio_locks_event  # type: ignore[assignment,misc]
        _async_parked_events.clear()


# ---------------------------------------------------------------------------
# Cooperative asyncio.Queue / asyncio.Condition
# ---------------------------------------------------------------------------


class _AsyncWaiters(OrderedDict[asyncio.Future[None], int]):
    """Identity-keyed FIFO shared by cooperative Queue and Condition."""

    def add(self, task_id: int, fut: asyncio.Future[None]) -> None:
        self[fut] = task_id

    def discard(self, fut: asyncio.Future[None]) -> None:
        self.pop(fut, None)

    def wake_one_future(self, ctx: _AsyncDporContext | None, owner: Any) -> asyncio.Future[None] | None:
        while self:
            fut, task_id = self.popitem(last=False)
            if fut.done():
                continue
            if ctx is not None:
                ctx.scheduler.report_task_sync(
                    ctx.task_id, "lock_release", _async_wake_sync_id(ctx.scheduler, owner, task_id)
                )
                lock_blocked = getattr(ctx.scheduler, "_lock_blocked", None)
                if lock_blocked is not None:
                    lock_blocked.pop(task_id, None)
                _unblock_primitive_waiter(ctx.scheduler, task_id)
            fut.set_result(None)
            return fut
        return None

    def wake_one(self, ctx: _AsyncDporContext | None, owner: Any) -> bool:
        return self.wake_one_future(ctx, owner) is not None


class _CooperativeAsyncQueue(_real_asyncio_queue):  # type: ignore[misc,valid-type]
    """asyncio.Queue wrapper whose get/put waiters are visible to DPOR."""

    def __init__(self, maxsize: int = 0) -> None:
        super().__init__(maxsize=maxsize)
        # Queue.join() waits on this event.  The stdlib Queue constructs a raw
        # asyncio.Event internally, bypassing our module-level Event patch, so
        # replace it with the same cooperative abstraction used elsewhere.
        self._finished = _CooperativeAsyncEvent()
        self._finished.set()
        self._frontrun_get_waiters = _AsyncWaiters()
        self._frontrun_put_waiters = _AsyncWaiters()

    @classmethod
    def __class_getitem__(cls, item: Any) -> Any:
        return types.GenericAlias(cls, item)

    def _wake_all_for_abort(self) -> None:
        for waiters in (self._frontrun_get_waiters, self._frontrun_put_waiters):
            for fut in waiters:
                if not fut.done():
                    fut.set_result(None)

    async def _yield_after_handoff(self, scheduler: Any, task_id: int, operation: str) -> None:
        """End the releaser segment after making a parked peer runnable."""
        await scheduler.pause(task_id, (operation, id(self), "wake"))
        on_task_yielded = getattr(scheduler, "on_task_yielded", None)
        if on_task_yielded is not None:
            on_task_yielded(task_id)
        await _real_asyncio_sleep(0)

    def qsize(self) -> int:
        _report_state_access(self, "__queue_state__", "read")
        return super().qsize()

    def empty(self) -> bool:
        _report_state_access(self, "__queue_state__", "read")
        return super().empty()

    def full(self) -> bool:
        _report_state_access(self, "__queue_state__", "read")
        return super().full()

    def get_nowait(self) -> Any:
        # The items live in the stdlib deque, which opcode tracing never sees;
        # without this the engine treats concurrent queue operations as
        # commuting and never explores their orderings.
        _report_state_access(self, "__queue_state__", "write")
        item = super().get_nowait()
        ctx = _active_dpor_context()
        active_ctx = ctx if ctx is not None and not ctx.errored else None
        if active_ctx is not None:
            active_ctx.scheduler.report_task_sync(
                active_ctx.task_id, "lock_acquire", _async_wake_sync_id(active_ctx.scheduler, self, active_ctx.task_id)
            )
            _publish_peer_sync_edges(active_ctx.scheduler, active_ctx.task_id, self)
        self._frontrun_put_waiters.wake_one(active_ctx, self)
        if not self._frontrun_get_waiters and not self._frontrun_put_waiters:
            _async_parked_queues.discard(self)
        return item

    def put_nowait(self, item: Any) -> None:
        _report_state_access(self, "__queue_state__", "write")
        super().put_nowait(item)
        ctx = _active_dpor_context()
        active_ctx = ctx if ctx is not None and not ctx.errored else None
        if active_ctx is not None:
            _publish_peer_sync_edges(active_ctx.scheduler, active_ctx.task_id, self)
        self._frontrun_get_waiters.wake_one(active_ctx, self)
        if not self._frontrun_get_waiters and not self._frontrun_put_waiters:
            _async_parked_queues.discard(self)

    def task_done(self) -> None:
        _report_state_access(self, "__queue_state__", "write")
        super().task_done()

    async def join(self) -> None:
        ctx = _active_dpor_context()
        if ctx is not None and _in_scheduler_pause.get() == 0:
            await _advance_and_pause(ctx.scheduler, ctx.task_id, ("queue_join", _stable_obj_id(ctx.scheduler, self)))
        _report_state_access(self, "__queue_state__", "read")
        unfinished: int = getattr(self, "_unfinished_tasks", 0)
        if unfinished > 0:
            await self._finished.wait()
        elif ctx is not None and not ctx.errored:
            # Join the vector clock of any prior task_done() that set _finished.
            self._finished.is_set()

    async def get(self) -> Any:
        ctx = _active_dpor_context()
        if ctx is None:
            return await super().get()
        scheduler = ctx.scheduler
        task_id = ctx.task_id
        await _advance_and_pause(scheduler, task_id, ("queue_get", _stable_obj_id(scheduler, self)))
        while self.empty():
            if getattr(self, "_is_shutdown", False):
                raise asyncio.QueueShutDown
            if ctx.errored:
                raise SchedulerTimeoutError("queue get aborted by scheduler")
            fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._frontrun_get_waiters.add(task_id, fut)

            def _cleanup(fut: asyncio.Future[None] = fut) -> None:
                self._frontrun_get_waiters.discard(fut)
                if not self._frontrun_get_waiters and not self._frontrun_put_waiters:
                    _async_parked_queues.discard(self)

            try:
                await _engine_parked_wait(
                    scheduler,
                    task_id,
                    fut,
                    parked_set=_async_parked_queues,
                    obj=self,
                    reason="queue get",
                    cleanup=_cleanup,
                )
            except BaseException:
                # If this waiter was already notified (not cancelled while still
                # waiting) and aborted before consuming an item, hand the wakeup
                # off to the next waiting getter.
                if fut.done() and not fut.cancelled() and not self.empty() and not ctx.errored:
                    self._frontrun_get_waiters.wake_one(ctx, self)
                raise
            if not self.empty():
                break
        woke_putter = any(not fut.done() for fut in self._frontrun_put_waiters)
        item = self.get_nowait()
        if woke_putter:
            await self._yield_after_handoff(scheduler, task_id, "queue_get")
        return item

    async def put(self, item: Any) -> None:
        ctx = _active_dpor_context()
        if ctx is None:
            await super().put(item)
            return
        scheduler = ctx.scheduler
        task_id = ctx.task_id
        await _advance_and_pause(scheduler, task_id, ("queue_put", _stable_obj_id(scheduler, self)))
        if getattr(self, "_is_shutdown", False):
            raise asyncio.QueueShutDown
        while self.full():
            if getattr(self, "_is_shutdown", False):
                raise asyncio.QueueShutDown
            if ctx.errored:
                raise SchedulerTimeoutError("queue put aborted by scheduler")
            fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._frontrun_put_waiters.add(task_id, fut)

            def _cleanup(fut: asyncio.Future[None] = fut) -> None:
                self._frontrun_put_waiters.discard(fut)
                if not self._frontrun_get_waiters and not self._frontrun_put_waiters:
                    _async_parked_queues.discard(self)

            try:
                await _engine_parked_wait(
                    scheduler,
                    task_id,
                    fut,
                    parked_set=_async_parked_queues,
                    obj=self,
                    reason="queue put",
                    cleanup=_cleanup,
                )
            except BaseException:
                # Transfer unused wakeup to the next waiting putter if cancelled
                # after being notified but before inserting an item.
                if fut.done() and not fut.cancelled() and not self.full() and not ctx.errored:
                    self._frontrun_put_waiters.wake_one(ctx, self)
                raise
        woke_getter = any(not fut.done() for fut in self._frontrun_get_waiters)
        self.put_nowait(item)
        if woke_getter:
            await self._yield_after_handoff(scheduler, task_id, "queue_put")

    if hasattr(_real_asyncio_queue, "shutdown"):

        def shutdown(self, immediate: bool = False) -> None:
            """Shut down the queue and wake waiters parked in the DPOR engine."""
            _report_state_access(self, "__queue_state__", "write")
            super().shutdown(immediate=immediate)
            ctx = _active_dpor_context()
            wake_ctx = ctx if ctx is not None and not ctx.errored else None
            while self._frontrun_get_waiters:
                self._frontrun_get_waiters.wake_one(wake_ctx, self)
            while self._frontrun_put_waiters:
                self._frontrun_put_waiters.wake_one(wake_ctx, self)
            _async_parked_queues.discard(self)


class _CooperativeAsyncLifoQueue(_CooperativeAsyncQueue):
    """Cooperative queue preserving stdlib LIFO storage semantics."""

    _init = _real_asyncio_lifo_queue._init
    _put = _real_asyncio_lifo_queue._put
    _get = _real_asyncio_lifo_queue._get


class _CooperativeAsyncPriorityQueue(_CooperativeAsyncQueue):
    """Cooperative queue preserving stdlib heap storage semantics."""

    _init = _real_asyncio_priority_queue._init
    _put = _real_asyncio_priority_queue._put
    _get = _real_asyncio_priority_queue._get


class _CooperativeAsyncCondition:
    """asyncio.Condition wrapper with engine-visible wait/notify."""

    def __init__(self, lock: Any | None = None) -> None:
        # Default to an engine-visible cooperative lock: since patching makes
        # asyncio.Condition() produce this class, a raw asyncio.Lock default
        # would be invisible to the DPOR engine, so a task contending on
        # `async with cond:` would park in an unmodelled acquire while the
        # engine still treats it as runnable (inconclusive timeout / false
        # counterexample).  A user-supplied lock is honoured as-is.
        self._lock = lock if lock is not None else _CooperativeAsyncLock()
        # _CooperativeAsyncLock duck-types asyncio.Lock (used only on the
        # no-scheduler-context fallback path).
        self._real_condition = _real_asyncio_condition(self._lock)  # type: ignore[arg-type]
        self._waiters = _AsyncWaiters()

    def locked(self) -> bool:
        locked = getattr(self._lock, "locked", None)
        return bool(locked()) if locked is not None else False

    async def acquire(self) -> bool:
        return await self._lock.acquire()

    def release(self) -> None:
        self._lock.release()

    async def __aenter__(self) -> None:
        await self.acquire()
        return None

    async def __aexit__(self, *args: Any) -> None:
        self.release()

    def _wake_all_for_abort(self) -> None:
        for fut in self._waiters:
            if not fut.done():
                fut.set_result(None)

    async def wait(self) -> bool:
        if not self.locked():
            raise RuntimeError("cannot wait on un-acquired lock")
        ctx = _active_dpor_context()
        if ctx is None:
            return await self._real_condition.wait()
        scheduler = ctx.scheduler
        task_id = ctx.task_id
        if ctx.errored:
            # Raise (mirroring Queue.get/put) instead of returning True:
            # returning completes synchronously with zero await points, so a
            # predicate loop (wait_for, or ``while not pred: await wait()``)
            # whose predicate never turns true spins without yielding and
            # starves the event loop -- no timeout can ever fire.
            raise SchedulerTimeoutError("condition wait aborted by scheduler")
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.add(task_id, fut)
        # Release before parking so a notifier can take the lock; re-acquired on
        # the way out (below).  The park/block/report protocol is shared via
        # _engine_parked_wait; only the lock re-acquire stays here.
        self.release()
        acquired = False

        async def _reacquire_on_wake() -> None:
            nonlocal acquired
            await self.acquire()
            acquired = True

        def _cleanup() -> None:
            self._waiters.discard(fut)
            if not self._waiters:
                _async_parked_conditions.discard(self)

        async def _reacquire_exception_safe() -> None:
            if acquired:
                return
            # Mirror stock asyncio.Condition.wait: always re-acquire the lock
            # before propagating, even under cancellation.  Only this task's own
            # re-acquire counts — checking locked() is wrong because it reports
            # whether ANYONE holds the lock, so skipping re-acquire while another
            # task holds it would let the caller's `async with cond:` __aexit__
            # release that other task's lock.  Loop to shield the acquire itself
            # from cancellation, re-raising the caught CancelledError after.
            # _in_scheduler_pause stays elevated (_engine_parked_wait restores it
            # only after this hook) so the cooperative lock re-acquires without
            # inserting a fresh scheduling point.
            err: BaseException | None = None
            while True:
                try:
                    await self.acquire()
                    break
                except asyncio.CancelledError as exc:  # noqa: PERF203
                    err = exc
            if err is not None:
                try:
                    raise err
                finally:
                    err = None

        try:
            await _engine_parked_wait(
                scheduler,
                task_id,
                fut,
                parked_set=_async_parked_conditions,
                obj=self,
                reason="condition wait",
                cleanup=_cleanup,
                on_wake=_reacquire_on_wake,
                on_finally=_reacquire_exception_safe,
            )
        except BaseException:
            # Transfer an unused notify(1) wakeup if this waiter was cancelled
            # after being notified.
            if fut.done() and not fut.cancelled() and not ctx.errored:
                self._waiters.wake_one(ctx, self)
            raise
        if ctx.errored:
            # Woken by an abort (_wake_all_for_abort), not a notify: the lock
            # was re-acquired above, so raising here keeps the stock
            # Condition.wait contract (lock held on exit) while terminating
            # predicate loops that would otherwise re-enter wait() and spin.
            raise SchedulerTimeoutError("condition wait aborted by scheduler")
        return True

    async def wait_for(self, predicate: Callable[[], bool], timeout: float | None = None) -> Any:
        # ``timeout=`` is a frontrun extension (stdlib asyncio.Condition
        # .wait_for has no timeout parameter).  Both paths return the last
        # *evaluated* predicate result — stdlib behavior — rather than calling
        # the possibly side-effecting predicate one extra time on the way out.
        result = predicate()
        if result or timeout is None:
            while not result:
                await self.wait()
                result = predicate()
            return result

        # Guard the wait loop with ``asyncio.wait_for``: it is patched to the
        # virtual-deadline implementation under a virtual clock.  On timeout the inner coroutine is cancelled
        # while parked in wait(), whose cancellation path re-acquires the
        # lock before propagating — same contract as the previous
        # asyncio.timeout-based guard.
        async def _wait_until_true() -> Any:
            # The predicate was just evaluated falsy above, so wait first.
            while True:
                await self.wait()
                wait_result = predicate()
                if wait_result:
                    return wait_result

        return await asyncio.wait_for(_wait_until_true(), timeout)

    def _wake_cooperative_waiters(self, n: int, ctx: _AsyncDporContext | None) -> None:
        woke = 0
        wake_ctx = ctx if ctx is not None and not ctx.errored else None
        while woke < n and self._waiters.wake_one(wake_ctx, self):
            woke += 1
        if not self._waiters:
            _async_parked_conditions.discard(self)

    def notify(self, n: int = 1) -> None:
        if not self.locked():
            raise RuntimeError("cannot notify on un-acquired lock")
        ctx = _active_dpor_context()
        real_waiters = getattr(self._real_condition, "_waiters", ())
        pending_before = sum(1 for waiter_fut in real_waiters if not waiter_fut.done())
        self._real_condition.notify(n)
        pending_after = sum(1 for waiter_fut in real_waiters if not waiter_fut.done())
        budget = max(0, n - (pending_before - pending_after))
        self._wake_cooperative_waiters(budget, ctx)

    def notify_all(self) -> None:
        ctx = _active_dpor_context()
        if not self.locked():
            raise RuntimeError("cannot notify on un-acquired lock")
        self._real_condition.notify_all()
        self._wake_cooperative_waiters(len(self._waiters), ctx)


def _patch_asyncio_queue_condition() -> None:
    global _async_queue_condition_patch_count  # noqa: PLW0603
    global _saved_asyncio_queue, _saved_asyncio_lifo_queue, _saved_asyncio_priority_queue  # noqa: PLW0603
    global _saved_asyncio_queues_queue, _saved_asyncio_queues_lifo_queue, _saved_asyncio_queues_priority_queue  # noqa: PLW0603
    global _saved_asyncio_condition, _saved_asyncio_locks_condition  # noqa: PLW0603
    with _async_patch_lock:
        _async_queue_condition_patch_count += 1
        if _async_queue_condition_patch_count == 1:
            _saved_asyncio_queue = asyncio.Queue
            _saved_asyncio_lifo_queue = asyncio.LifoQueue
            _saved_asyncio_priority_queue = asyncio.PriorityQueue
            _saved_asyncio_queues_queue = asyncio.queues.Queue
            _saved_asyncio_queues_lifo_queue = asyncio.queues.LifoQueue
            _saved_asyncio_queues_priority_queue = asyncio.queues.PriorityQueue
            _saved_asyncio_condition = asyncio.Condition
            _saved_asyncio_locks_condition = asyncio.locks.Condition
            asyncio.Queue = _CooperativeAsyncQueue  # type: ignore[assignment,misc]
            asyncio.LifoQueue = _CooperativeAsyncLifoQueue  # type: ignore[assignment,misc]
            asyncio.PriorityQueue = _CooperativeAsyncPriorityQueue  # type: ignore[assignment,misc]
            asyncio.queues.Queue = _CooperativeAsyncQueue  # type: ignore[assignment,misc]
            asyncio.queues.LifoQueue = _CooperativeAsyncLifoQueue  # type: ignore[assignment,misc]
            asyncio.queues.PriorityQueue = _CooperativeAsyncPriorityQueue  # type: ignore[assignment,misc]
            asyncio.Condition = _CooperativeAsyncCondition  # type: ignore[assignment,misc]
            asyncio.locks.Condition = _CooperativeAsyncCondition  # type: ignore[assignment,misc]


def _unpatch_asyncio_queue_condition() -> None:
    global _async_queue_condition_patch_count  # noqa: PLW0603
    with _async_patch_lock:
        if _async_queue_condition_patch_count <= 0:
            return
        _async_queue_condition_patch_count -= 1
        if _async_queue_condition_patch_count > 0:
            return
        asyncio.Queue = _saved_asyncio_queue  # type: ignore[assignment,misc]
        asyncio.LifoQueue = _saved_asyncio_lifo_queue  # type: ignore[assignment,misc]
        asyncio.PriorityQueue = _saved_asyncio_priority_queue  # type: ignore[assignment,misc]
        asyncio.queues.Queue = _saved_asyncio_queues_queue  # type: ignore[assignment,misc]
        asyncio.queues.LifoQueue = _saved_asyncio_queues_lifo_queue  # type: ignore[assignment,misc]
        asyncio.queues.PriorityQueue = _saved_asyncio_queues_priority_queue  # type: ignore[assignment,misc]
        asyncio.Condition = _saved_asyncio_condition  # type: ignore[assignment,misc]
        asyncio.locks.Condition = _saved_asyncio_locks_condition  # type: ignore[assignment,misc]
        _async_parked_queues.clear()
        _async_parked_conditions.clear()


# ---------------------------------------------------------------------------
# Cooperative asyncio.Semaphore / BoundedSemaphore / Barrier
# ---------------------------------------------------------------------------


class _CooperativeAsyncSemaphore:
    """Drop-in ``asyncio.Semaphore`` replacement whose waits are engine-visible."""

    def __init__(self, value: int = 1) -> None:
        if value < 0:
            raise ValueError("Semaphore initial value must be >= 0")
        self._initial_value = value
        self._value = value
        self._waiters = _AsyncWaiters()
        # Futures that received a directly handed-off permit from release() so
        # newcomers cannot steal the permit before the woken FIFO waiter runs.
        self._granted: set[asyncio.Future[None]] = set()
        # Track active holders for WaitForGraph deadlock detection on binary
        # semaphores (initial value == 1).
        self._holder_counts: dict[int, int] = {}
        self._real_semaphore = _real_asyncio_semaphore(value)

    def locked(self) -> bool:
        _report_state_access(self, "__sem_state__", "read")
        return self._value == 0 or bool(self._waiters)

    def _wake_all_for_abort(self) -> None:
        for fut in self._waiters:
            if not fut.done():
                fut.set_result(None)

    def _record_holder(self, task_id: int) -> None:
        if self._initial_value != 1:
            return
        graph = _async_wait_graph
        if graph is None:
            return
        self._holder_counts[task_id] = self._holder_counts.get(task_id, 0) + 1
        _async_task_held_semaphores.setdefault(task_id, set()).add(self)
        graph.add_holding(task_id, id(self))

    def _release_holder(self, task_id: int | None) -> None:
        if not self._holder_counts:
            return
        graph = _async_wait_graph
        target_tid: int | None = None
        if task_id is not None and task_id in self._holder_counts:
            target_tid = task_id
        elif self._initial_value == 1 and len(self._holder_counts) == 1:
            target_tid = next(iter(self._holder_counts))
        if target_tid is None:
            return
        remaining = self._holder_counts.get(target_tid, 0) - 1
        if remaining <= 0:
            self._holder_counts.pop(target_tid, None)
            held = _async_task_held_semaphores.get(target_tid)
            if held is not None:
                held.discard(self)
            if graph is not None:
                graph.remove_holding(target_tid, id(self))
        else:
            self._holder_counts[target_tid] = remaining

    def _handoff_or_increment(self, active_ctx: _AsyncDporContext | None) -> None:
        """Reserve a released permit for the oldest queued waiter, or increment ``_value``."""
        woken_fut = self._waiters.wake_one_future(active_ctx, self)
        if woken_fut is not None:
            self._granted.add(woken_fut)
        else:
            self._value += 1
        if not self._waiters:
            _async_parked_semaphores.discard(self)

    async def acquire(self) -> bool:
        ctx = _active_dpor_context()
        if ctx is None:
            result = await self._real_semaphore.acquire()
            self._value = max(0, self._value - 1)
            return result
        scheduler = ctx.scheduler
        task_id = ctx.task_id
        if _in_scheduler_pause.get() == 0:
            await _advance_and_pause(scheduler, task_id, ("sem_acquire", _stable_obj_id(scheduler, self)))
        graph = _async_wait_graph
        graph_sem_id = id(self)
        granted = False
        while self._value <= 0 or self._waiters:
            if ctx.errored:
                raise SchedulerTimeoutError("semaphore acquire aborted by scheduler")
            timed_wait = _in_virtual_timed_wait(scheduler, task_id) or _in_real_timed_wait()
            use_graph = graph is not None and self._initial_value == 1 and not timed_wait
            if use_graph and graph is not None:
                cycle = graph.add_waiting(task_id, graph_sem_id)
                if cycle is not None:
                    graph.remove_waiting(task_id, graph_sem_id)
                    desc = format_cycle(cycle)
                    error = DeadlockError(f"Async lock deadlock detected: {desc}", desc)
                    await scheduler._report_error(error)
                    raise error
            lock_blocked = getattr(scheduler, "_lock_blocked", None)
            if lock_blocked is not None and self._initial_value == 1 and len(self._holder_counts) == 1:
                holder = next(iter(self._holder_counts))
                if holder != task_id:
                    lock_blocked[task_id] = holder
            fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._waiters.add(task_id, fut)

            def _cleanup(
                fut: asyncio.Future[None] = fut,
                use_graph: bool = use_graph,
                lock_blocked: Any = lock_blocked,
            ) -> None:
                self._waiters.discard(fut)
                if use_graph and graph is not None:
                    graph.remove_waiting(task_id, graph_sem_id)
                if lock_blocked is not None:
                    lock_blocked.pop(task_id, None)
                if not self._waiters:
                    _async_parked_semaphores.discard(self)

            try:
                await _engine_parked_wait(
                    scheduler,
                    task_id,
                    fut,
                    parked_set=_async_parked_semaphores,
                    obj=self,
                    reason="semaphore acquire",
                    cleanup=_cleanup,
                )
            except BaseException:
                if fut in self._granted:
                    self._granted.discard(fut)
                    self._handoff_or_increment(ctx if not ctx.errored else None)
                raise
            if fut in self._granted:
                self._granted.discard(fut)
                if ctx.errored:
                    self._handoff_or_increment(None)
                    raise SchedulerTimeoutError("semaphore acquire aborted by scheduler")
                granted = True
                break
            if ctx.errored:
                raise SchedulerTimeoutError("semaphore acquire aborted by scheduler")
        if not granted:
            self._value -= 1
        self._record_holder(task_id)
        if not ctx.errored:
            scheduler.report_task_sync(task_id, "lock_acquire", _stable_obj_id(scheduler, self))
            _report_state_access(self, "__sem_state__", "write")
        return True

    def release(self) -> None:
        ctx = _active_dpor_context()
        if ctx is None:
            self._value += 1
            self._real_semaphore.release()
            return
        self._release_holder(ctx.task_id)
        active_ctx = ctx if not ctx.errored else None
        if active_ctx is not None:
            active_ctx.scheduler.report_task_sync(
                active_ctx.task_id, "lock_release", _stable_obj_id(active_ctx.scheduler, self)
            )
            _report_state_access(self, "__sem_state__", "write")
        self._handoff_or_increment(active_ctx)

    async def __aenter__(self) -> None:
        await self.acquire()

    async def __aexit__(self, *args: Any) -> None:
        self.release()


class _CooperativeAsyncBoundedSemaphore(_CooperativeAsyncSemaphore):
    """Drop-in ``asyncio.BoundedSemaphore`` replacement raising on over-release."""

    def __init__(self, value: int = 1) -> None:
        super().__init__(value)
        self._bound_value = value
        self._real_semaphore = _real_asyncio_bounded_semaphore(value)

    def release(self) -> None:
        ctx = _active_dpor_context()
        if ctx is None:
            self._real_semaphore.release()
            self._value += 1
            return
        if self._value + len(self._granted) >= self._bound_value:
            raise ValueError("BoundedSemaphore released too many times")
        super().release()


class _BarrierGeneration:
    """Per-generation state so reset/abort/cancel only affect their own generation."""

    __slots__ = ("broken", "count", "reset", "waiters")

    def __init__(self) -> None:
        self.count = 0
        self.broken = False
        self.reset = False
        self.waiters = _AsyncWaiters()


class _CooperativeAsyncBarrier:
    """Drop-in ``asyncio.Barrier`` replacement whose waits are engine-visible."""

    def __init__(self, parties: int, action: Callable[[], Any] | None = None) -> None:
        if parties < 1:
            raise ValueError("parties must be >= 1")
        self._parties = parties
        self._action = action
        self._broken = False
        self._generation = _BarrierGeneration()
        self._real_barrier = _real_asyncio_barrier(parties)

    @property
    def parties(self) -> int:
        return self._parties

    @property
    def n_waiting(self) -> int:
        _report_state_access(self, "__barrier_state__", "read")
        if self._broken:
            return 0
        return self._generation.count

    @property
    def broken(self) -> bool:
        _report_state_access(self, "__barrier_state__", "read")
        return self._broken

    def _wake_all_for_abort(self) -> None:
        for fut in self._generation.waiters:
            if not fut.done():
                fut.set_result(None)

    def _release_generation(self, gen: _BarrierGeneration, ctx: _AsyncDporContext | None) -> None:
        active_ctx = ctx if ctx is not None and not ctx.errored else None
        while gen.waiters:
            gen.waiters.wake_one(active_ctx, self)
        if not self._generation.waiters:
            _async_parked_barriers.discard(self)

    async def wait(self) -> int:
        ctx = _active_dpor_context()
        if ctx is None:
            return await self._real_barrier.wait()
        scheduler = ctx.scheduler
        task_id = ctx.task_id
        if _in_scheduler_pause.get() == 0:
            await _advance_and_pause(scheduler, task_id, ("barrier_wait", _stable_obj_id(scheduler, self)))
        if self._broken:
            _report_state_access(self, "__barrier_state__", "read")
            raise asyncio.BrokenBarrierError("Barrier is broken")
        _report_state_access(self, "__barrier_state__", "write")
        gen = self._generation
        index = gen.count
        gen.count += 1
        if index + 1 == self._parties:
            # Last party completes this generation and starts a fresh one.
            self._generation = _BarrierGeneration()
            # Acquire earlier parties' pre-barrier release edges before running
            # the barrier action or returning so all participants synchronize.
            if not ctx.errored:
                scheduler.report_task_sync(task_id, "lock_acquire", _async_wake_sync_id(scheduler, self, task_id))
            if self._action is not None:
                try:
                    action_result = self._action()
                    if inspect.isawaitable(action_result):
                        await action_result
                except BaseException:
                    gen.broken = True
                    self._broken = True
                    self._release_generation(gen, ctx)
                    raise
            if not ctx.errored:
                _publish_peer_sync_edges(scheduler, task_id, self)
            self._release_generation(gen, ctx)
            return index
        # Park until the last party arrives or this generation breaks/resets.
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        gen.waiters.add(task_id, fut)
        if not ctx.errored:
            _publish_peer_sync_edges(scheduler, task_id, self)

        def _cleanup(fut: asyncio.Future[None] = fut, gen: _BarrierGeneration = gen) -> None:
            gen.waiters.discard(fut)
            if not self._generation.waiters:
                _async_parked_barriers.discard(self)

        try:
            await _engine_parked_wait(
                scheduler,
                task_id,
                fut,
                parked_set=_async_parked_barriers,
                obj=self,
                reason="barrier wait",
                cleanup=_cleanup,
            )
        except BaseException:
            if gen is self._generation and not gen.broken and not gen.reset and gen.count > 0:
                gen.count -= 1
            raise
        if ctx.errored:
            raise SchedulerTimeoutError("barrier wait aborted by scheduler")
        if gen.broken or gen.reset:
            raise asyncio.BrokenBarrierError("Barrier is broken")
        return index

    async def reset(self) -> None:
        ctx = _active_dpor_context()
        if ctx is None:
            await self._real_barrier.reset()
            return
        scheduler = ctx.scheduler
        task_id = ctx.task_id
        if _in_scheduler_pause.get() == 0:
            await _advance_and_pause(scheduler, task_id, ("barrier_reset", _stable_obj_id(scheduler, self)))
        _report_state_access(self, "__barrier_state__", "write")
        old_gen = self._generation
        self._generation = _BarrierGeneration()
        self._broken = False
        if old_gen.count > 0 or old_gen.waiters:
            old_gen.reset = True
            old_gen.count = 0
            if not ctx.errored:
                _publish_peer_sync_edges(scheduler, task_id, self)
            self._release_generation(old_gen, ctx)

    async def abort(self) -> None:
        ctx = _active_dpor_context()
        if ctx is None:
            await self._real_barrier.abort()
            return
        scheduler = ctx.scheduler
        task_id = ctx.task_id
        if _in_scheduler_pause.get() == 0:
            await _advance_and_pause(scheduler, task_id, ("barrier_abort", _stable_obj_id(scheduler, self)))
        _report_state_access(self, "__barrier_state__", "write")
        old_gen = self._generation
        self._broken = True
        old_gen.broken = True
        old_gen.count = 0
        if not ctx.errored:
            _publish_peer_sync_edges(scheduler, task_id, self)
        self._release_generation(old_gen, ctx)

    async def __aenter__(self) -> int:
        return await self.wait()

    async def __aexit__(self, *args: Any) -> None:
        pass


def _patch_asyncio_semaphore_barrier() -> None:
    global _async_semaphore_barrier_patch_count  # noqa: PLW0603
    global _saved_asyncio_semaphore, _saved_asyncio_bounded_semaphore, _saved_asyncio_barrier  # noqa: PLW0603
    global _saved_asyncio_locks_semaphore, _saved_asyncio_locks_bounded_semaphore, _saved_asyncio_locks_barrier  # noqa: PLW0603
    with _async_patch_lock:
        _async_semaphore_barrier_patch_count += 1
        if _async_semaphore_barrier_patch_count == 1:
            _saved_asyncio_semaphore = asyncio.Semaphore
            _saved_asyncio_bounded_semaphore = asyncio.BoundedSemaphore
            _saved_asyncio_barrier = asyncio.Barrier
            _saved_asyncio_locks_semaphore = asyncio.locks.Semaphore
            _saved_asyncio_locks_bounded_semaphore = asyncio.locks.BoundedSemaphore
            _saved_asyncio_locks_barrier = asyncio.locks.Barrier
            asyncio.Semaphore = _CooperativeAsyncSemaphore  # type: ignore[assignment,misc]
            asyncio.BoundedSemaphore = _CooperativeAsyncBoundedSemaphore  # type: ignore[assignment,misc]
            asyncio.Barrier = _CooperativeAsyncBarrier  # type: ignore[assignment,misc]
            asyncio.locks.Semaphore = _CooperativeAsyncSemaphore  # type: ignore[assignment,misc]
            asyncio.locks.BoundedSemaphore = _CooperativeAsyncBoundedSemaphore  # type: ignore[assignment,misc]
            asyncio.locks.Barrier = _CooperativeAsyncBarrier  # type: ignore[assignment,misc]


def _unpatch_asyncio_semaphore_barrier() -> None:
    global _async_semaphore_barrier_patch_count  # noqa: PLW0603
    with _async_patch_lock:
        if _async_semaphore_barrier_patch_count <= 0:
            return
        _async_semaphore_barrier_patch_count -= 1
        if _async_semaphore_barrier_patch_count > 0:
            return
        asyncio.Semaphore = _saved_asyncio_semaphore  # type: ignore[assignment,misc]
        asyncio.BoundedSemaphore = _saved_asyncio_bounded_semaphore  # type: ignore[assignment,misc]
        asyncio.Barrier = _saved_asyncio_barrier  # type: ignore[assignment,misc]
        asyncio.locks.Semaphore = _saved_asyncio_locks_semaphore  # type: ignore[assignment,misc]
        asyncio.locks.BoundedSemaphore = _saved_asyncio_locks_bounded_semaphore  # type: ignore[assignment,misc]
        asyncio.locks.Barrier = _saved_asyncio_locks_barrier  # type: ignore[assignment,misc]
        _async_parked_semaphores.clear()
        _async_parked_barriers.clear()
