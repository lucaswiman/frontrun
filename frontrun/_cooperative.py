"""
Shared cooperative threading primitives for frontrun.

Both bytecode.py (random exploration) and _dpor_runtime (systematic DPOR) need
cooperative versions of threading/queue primitives that yield scheduler
turns instead of blocking in C.  This module provides a single set of
implementations used by both.

The key idea: when ``acquire()`` or ``wait()`` would block (lock held,
queue empty, event not set, …) the cooperative wrapper spins with
non-blocking attempts, calling ``scheduler.wait_for_turn(thread_id)``
between each attempt.  This gives the lock-holding / event-setting /
queue-producing thread a chance to execute opcodes and make progress.

An optional *sync reporter* callback (stored in thread-local storage)
lets DPOR report ``lock_acquire`` / ``lock_release`` events to the Rust
happens-before engine without changing the core spin-yield logic.

**Deadlock detection** — cooperative Lock and RLock register waiting/holding
edges in a global :class:`~frontrun._deadlock.WaitForGraph`.  If adding a
waiting edge creates a cycle, a :class:`~frontrun._deadlock.DeadlockError`
is raised immediately.  All spin loops also check ``scheduler._error``
eagerly (before each iteration) and bail via
:class:`~frontrun._deadlock.SchedulerAbort` when the scheduler has been
torn down.
"""

import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from frontrun import _real_threading as _rt
from frontrun._deadlock import DeadlockError, SchedulerAbort, format_cycle

# The saved C-level time.monotonic itself (not the real_monotonic() wrapper):
# these deadline checks run in every spin-loop iteration.
from frontrun._virtual_clock import _active_virtual_clock, _real_monotonic

# ---------------------------------------------------------------------------
# Real (non-cooperative) factories, saved before any patching happens.
# ---------------------------------------------------------------------------

real_lock = _rt.lock
real_rlock = _rt.rlock
real_semaphore = _rt.semaphore
real_bounded_semaphore = _rt.bounded_semaphore
real_event = _rt.event
real_condition = _rt.condition
real_queue = _rt.queue_
real_lifo_queue = _rt.lifo_queue
real_priority_queue = _rt.priority_queue
make_real_event = _rt.make_event
make_real_queue = _rt.make_queue
make_real_lifo_queue = _rt.make_lifo_queue
make_real_priority_queue = _rt.make_priority_queue

# ---------------------------------------------------------------------------
# Thread-local scheduler context
# ---------------------------------------------------------------------------

_scheduler_tls = threading.local()


def get_context() -> tuple[Any, int] | None:
    """Return ``(scheduler, thread_id)`` from TLS, or ``None``."""
    scheduler = getattr(_scheduler_tls, "scheduler", None)
    thread_id = getattr(_scheduler_tls, "thread_id", None)
    if scheduler is not None and thread_id is not None:
        return scheduler, thread_id
    return None


def set_context(scheduler: Any, thread_id: int) -> None:
    """Store the active scheduler and thread id in TLS."""
    _scheduler_tls.scheduler = scheduler
    _scheduler_tls.thread_id = thread_id


def clear_context() -> None:
    """Remove the scheduler context from TLS."""
    _scheduler_tls.scheduler = None
    _scheduler_tls.thread_id = None


# ---------------------------------------------------------------------------
# Optional sync reporter (used by DPOR for happens-before tracking)
# ---------------------------------------------------------------------------

SyncReporter = Callable[[str, int, object], None]  # (event_name, object_id, lock_object) -> None


def get_sync_reporter() -> SyncReporter | None:
    """Return the per-thread sync reporter, or ``None``."""
    return getattr(_scheduler_tls, "sync_reporter", None)


def set_sync_reporter(reporter: SyncReporter | None) -> None:
    """Install a per-thread sync reporter (or clear with ``None``)."""
    _scheduler_tls.sync_reporter = reporter


def suppress_sync_reporting() -> None:
    """Suppress sync reporting for the current thread (for SQL internal locks).

    Supports nesting: each call increments a counter, and reporting is
    suppressed as long as the counter is positive.
    """
    depth = getattr(_scheduler_tls, "_sync_suppress_depth", 0)
    _scheduler_tls._sync_suppress_depth = depth + 1


def unsuppress_sync_reporting() -> None:
    """Decrement the sync suppression counter for the current thread."""
    depth = getattr(_scheduler_tls, "_sync_suppress_depth", 0)
    _scheduler_tls._sync_suppress_depth = max(0, depth - 1)


def is_sync_suppressed() -> bool:
    """Check if sync reporting is suppressed for the current thread."""
    return getattr(_scheduler_tls, "_sync_suppress_depth", 0) > 0


def _in_dpor_machinery() -> bool:
    """Return ``True`` if the current thread is already inside DPOR machinery.

    When this is set, cooperative locks fall back to real blocking to avoid
    reentrancy deadlocks (e.g., when GC triggers ``__del__`` during
    ``_process_opcode``, ``_sync_reporter``, or any ``scheduler._condition``
    critical section).
    """
    return bool(getattr(_scheduler_tls, "_in_dpor_machinery", False)) or (
        getattr(_scheduler_tls, "_dpor_condition_depth", 0) > 0
    )


def _set_owner_and_report(primitive: "CooperativeLock | CooperativeRLock", event: str) -> None:
    """Set a lock-like primitive's owner from TLS and report the event."""
    from frontrun._deadlock import get_wait_for_graph

    ctx = get_context()
    if ctx is not None:
        _, thread_id = ctx
        primitive._owner_thread_id = thread_id
        graph = get_wait_for_graph()
        if graph is not None:
            graph.add_holding(thread_id, primitive._object_id)
    primitive._report(event)


def _report_sync_event(
    primitive: "CooperativeLock | CooperativeRLock | CooperativeSemaphore | CooperativeEvent | CooperativeCondition",
    event: str,
) -> bool:
    """Report a primitive event with the DPOR reentrancy guard."""
    if is_sync_suppressed():
        return False
    reporter = get_sync_reporter()
    if reporter is not None:
        prev = getattr(_scheduler_tls, "_in_dpor_machinery", False)
        _scheduler_tls._in_dpor_machinery = True
        try:
            reporter(event, primitive._object_id, primitive)
        finally:
            _scheduler_tls._in_dpor_machinery = prev
        return True
    return False


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------


def _check_lock_cycle(graph: Any, thread_id: int, object_id: int, scheduler: Any) -> None:
    """If *graph* contains a cycle after adding a waiting edge, raise SchedulerAbort.

    Must be called before the spin loop.  Removes the waiting edge and reports
    a :class:`~frontrun._deadlock.DeadlockError` via the scheduler if a cycle
    is found.
    """
    cycle = graph.add_waiting(thread_id, object_id)
    if cycle is not None:
        graph.remove_waiting(thread_id, object_id)
        # Pass the stable-ID mapping so the cycle description uses the same
        # integer lock IDs as the lock-event timeline in HTML reports.
        lock_id_map = getattr(getattr(scheduler, "_stable_ids", None), "_map", None)
        desc = format_cycle(cycle, lock_id_map=lock_id_map)
        scheduler.report_error(DeadlockError(f"Lock-ordering deadlock detected: {desc}", desc))
        raise SchedulerAbort(desc)


def _validate_lock_timeout(blocking: bool, timeout: float) -> None:
    """Preserve CPython's Lock/RLock argument validation."""
    if math.isnan(timeout):
        raise ValueError("Invalid value NaN (not a number)")
    if math.isinf(timeout):
        raise OverflowError("timestamp out of range for platform time_t")
    if not blocking and timeout != -1:
        raise ValueError("can't specify a timeout for a non-blocking call")
    if timeout < 0 and timeout != -1:
        raise ValueError("timeout value must be a non-negative number")


def _timed_acquire_state(
    timeout: float, scheduler: Any = None, thread_id: int | None = None, resource: object | None = None
) -> tuple[float | None, Any, Any]:
    """Return ``(deadline, graph, clock)`` for a contended acquire.

    A timed acquire (``timeout >= 0``) cannot participate in a deadlock: it
    gives up after its deadline, which releases whatever locks the caller
    holds (the classic timeout-based avoidance pattern).  So it must NOT
    register a wait edge in the wait-for graph (that would create a spurious
    cycle) and must honor the deadline by returning ``False``.  ``graph`` is
    therefore ``None`` for timed acquires, suppressing all wait-edge
    bookkeeping in the spin loop.

    When the active scheduler owns a :class:`~frontrun._virtual_clock.VirtualClock`,
    the deadline is *virtual*: it is registered with the scheduler as a timed
    wait so the clock can advance to it when nothing else is runnable, making
    the timeout deterministic instead of host-speed-dependent.  ``clock`` is
    the virtual clock in that case (``None`` for wall-clock acquires).
    """
    from frontrun._deadlock import get_wait_for_graph

    if timeout == math.inf:
        raise OverflowError("timestamp out of range for platform time_t")
    if timeout == -math.inf:
        return -math.inf, None, None
    if timeout >= 0:
        clock = getattr(scheduler, "virtual_clock", None) if scheduler is not None else None
        if clock is not None and thread_id is not None:
            add_timed_wait = getattr(scheduler, "add_timed_wait", None)
            if add_timed_wait is None:
                # Degrading to a wall-clock deadline here would silently make
                # the timeout host-speed-dependent under a clock that promises
                # determinism.  Every shipped scheduler with a virtual clock
                # implements add_timed_wait, so this is a contract violation.
                raise RuntimeError(
                    f"scheduler {type(scheduler).__name__} exposes virtual_clock but not add_timed_wait; "
                    "virtual timed waits need both"
                )
            # Relative registration: the scheduler computes now+timeout under
            # its serialising lock, so a concurrent explored-mode clock
            # advance landing between a caller-side now() read and the
            # registration cannot hand back an already-expired deadline.
            if resource is None:
                deadline = add_timed_wait(thread_id, timeout=timeout)
            else:
                deadline = add_timed_wait(thread_id, timeout=timeout, resource=resource)
            return deadline, None, clock
        return _real_monotonic() + timeout, None, None
    return None, get_wait_for_graph(), None


def _timed_acquire_expired(deadline: float | None, clock: Any) -> bool:
    """Whether a timed acquire's deadline has passed (virtual or wall clock)."""
    if deadline is None:
        return False
    now = clock.now() if clock is not None else _real_monotonic()
    return now >= deadline


def _timed_acquire_cleanup(scheduler: Any, thread_id: int, clock: Any, *, gave_up: bool) -> None:
    """Deregister a virtual timed wait; on give-up, clear any engine block.

    A DPOR lock waiter is marked blocked in the engine (via the ``lock_wait``
    sync event); a waiter that acquires the lock is unblocked by the
    ``lock_acquire`` event, but one that *gives up* must unblock itself or the
    engine would never schedule it again.
    """
    if clock is None:
        return
    if gave_up:
        # Prefer the atomic unblock+deregister so the waiter is never left
        # engine-blocked with no pending deadline (a spurious exact-deadlock
        # window).  Fall back to the two-call path for schedulers that lack it.
        give_up_timed_wait = getattr(scheduler, "give_up_timed_wait", None)
        if give_up_timed_wait is not None:
            give_up_timed_wait(thread_id)
            return
        remove_timed_wait = getattr(scheduler, "remove_timed_wait", None)
        if remove_timed_wait is not None:
            remove_timed_wait(thread_id)
        clear_engine_block = getattr(scheduler, "clear_engine_block", None)
        if clear_engine_block is not None:
            clear_engine_block(thread_id)
        return
    remove_timed_wait = getattr(scheduler, "remove_timed_wait", None)
    if remove_timed_wait is not None:
        remove_timed_wait(thread_id)


def _finish_virtual_timed_wait(scheduler: Any, thread_id: int, deadline: float | None, clock: Any) -> bool:
    """Resolve a virtual timed wait once the scheduler has finished.

    After the random scheduler exhausts its schedule/op budget it grants no
    more turns, and the spin loops fall back to real waits.  Under a virtual
    clock that would freeze the clock and run the timeout on wall time, so the
    wait must instead observe its own virtual deadline: advance the clock to
    it (firing earlier due deadlines in order) and deregister the wait.
    Returns True when resolved virtually — the caller then takes its timeout
    branch — and False when no virtual deadline is registered or the scheduler
    lacks the advance hook (DPOR is engine-driven, with no positional budget
    to exhaust, and keeps its existing finished-path behaviour).
    """
    if clock is None or deadline is None:
        return False
    advance = getattr(scheduler, "advance_clock_after_finish", None)
    if advance is None:
        return False
    advance(deadline)
    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
    return True


def _timed_wait_deadline(
    timeout: float | None, scheduler: Any, thread_id: int, resource: object | None = None
) -> tuple[float, Any]:
    """Return ``(deadline, clock)`` for Event/Condition/Queue waits."""
    if timeout is None:
        return math.inf, None
    if timeout < 0:
        return _real_monotonic() + timeout, None
    deadline, _, clock = _timed_acquire_state(timeout, scheduler, thread_id, resource)
    assert deadline is not None
    return deadline, clock


def _spin_hook_for_wait(scheduler: Any, timeout: float | None, clock: Any) -> Any | None:
    """Untimed waits and virtual timed waits must be visible as blocked spins.

    Virtual timed waits pass ``timed=True`` so a flag queued behind an autojump
    that already fired the wait's deadline is refused rather than landing stale
    (see ``VirtualClockPort.note_blocking_spin``).
    """
    if timeout is None or clock is not None:
        return _spin_note_hook(scheduler, timed=timeout is not None)
    return None


# Records, per resource and thread, the scheduler a managed waiter flagged a
# blocking spin with.  release()/set()/put() resolve from this recording rather
# than from the releaser's TLS context, so unmanaged helper threads can still
# clear random-strategy autojump flags and DPOR timed-wait engine blocks.
_spin_flag_schedulers: dict[int, dict[int, Any]] = {}
_spin_flag_lock = real_lock()


def _record_spin_scheduler(resource_id: int, thread_id: int, scheduler: Any) -> None:
    with _spin_flag_lock:
        _spin_flag_schedulers.setdefault(resource_id, {})[thread_id] = scheduler


def _forget_spin_scheduler(resource_id: int, thread_id: int) -> None:
    with _spin_flag_lock:
        schedulers = _spin_flag_schedulers.get(resource_id)
        if schedulers is None:
            return
        schedulers.pop(thread_id, None)
        if not schedulers:
            _spin_flag_schedulers.pop(resource_id, None)


def _purge_spin_schedulers(scheduler: Any) -> None:  # pyright: ignore[reportUnusedFunction]  # used by DPOR scheduler teardown
    """Drop registry entries that could retain or route to a finished scheduler."""
    with _spin_flag_lock:
        for resource_id, schedulers in list(_spin_flag_schedulers.items()):
            for thread_id, sched in list(schedulers.items()):
                if sched is scheduler:
                    del schedulers[thread_id]
            if not schedulers:
                del _spin_flag_schedulers[resource_id]


def _spin_schedulers_for(resource_id: int) -> list[Any]:
    """Distinct schedulers a waiter flagged a spin on *resource_id* with."""
    with _spin_flag_lock:
        found = list(_spin_flag_schedulers.get(resource_id, {}).values())
    deduped: dict[int, Any] = {}
    for scheduler in found:
        deduped.setdefault(id(scheduler), scheduler)
    return list(deduped.values())


def _spin_note_hook(scheduler: Any, *, timed: bool = False) -> Any | None:
    """``note_blocking_spin`` hook, if the scheduler has one *and* runs a
    virtual clock (random-strategy autojump needs to know about untimed
    spinners; see OpcodeScheduler._spin_waiters).  ``None`` otherwise.

    The returned hook records/forgets the scheduler on the shared spin-flag
    registry alongside flagging the spin, so a later release from an unmanaged
    thread can still resolve the scheduler that must clear it.  ``timed=True``
    (virtual timed waits) lets the scheduler refuse a flag whose deadline has
    already fired."""
    if getattr(scheduler, "virtual_clock", None) is None:
        return None
    note = getattr(scheduler, "note_blocking_spin", None)
    if note is None:
        return None

    def _hook(thread_id: int, resource_id: int, waiting: bool) -> None:
        if waiting:
            _record_spin_scheduler(resource_id, thread_id, scheduler)
        else:
            _forget_spin_scheduler(resource_id, thread_id)
        note(thread_id, resource_id, waiting, timed_wait=timed)

    return _hook


def _note_spin_release(resource_id: int) -> None:
    """Clear blocking-spin flags for *resource_id* on every scheduler a waiter
    recorded, so spinners re-probe before counting as blocked — and so an
    *unmanaged* releaser (no scheduler in TLS) still reaches them."""
    for scheduler in _spin_schedulers_for(resource_id):
        note = getattr(scheduler, "note_spin_release", None)
        if note is not None:
            note(resource_id)


def _notify_sync_waiters() -> None:
    """Wake scheduler waiters outside primitive internal locks to avoid AB-BA deadlocks."""
    if _in_dpor_machinery():
        return
    ctx = get_context()
    if ctx is None:
        return
    notify = getattr(ctx[0], "notify_sync_waiters", None)
    if notify is not None:
        notify()


def _record_holding(thread_id: int, object_id: int) -> None:
    """Add a holding edge for a just-acquired lock.

    Done even after a timed acquire (which registered no wait edge), so that
    other threads waiting on this holder are tracked correctly.
    """
    from frontrun._deadlock import get_wait_for_graph

    graph = get_wait_for_graph()
    if graph is not None:
        graph.add_holding(thread_id, object_id)


# ---------------------------------------------------------------------------
# Cooperative Lock
# ---------------------------------------------------------------------------


class CooperativeLock:
    """A Lock replacement that yields scheduler turns instead of blocking.

    When ``acquire()`` would block (lock held by another thread), this
    spins with non-blocking attempts, calling
    ``scheduler.wait_for_turn()`` between each attempt.  This gives the
    lock-holding thread a chance to execute opcodes and release the lock.

    Registers edges in the global :class:`WaitForGraph` so that lock-
    ordering deadlocks are detected instantly via cycle detection.
    """

    def __new__(cls) -> "CooperativeLock":
        if cls is CooperativeLock and _rt.is_bypassing_cooperative_primitives():
            return real_lock()  # type: ignore[return-value]
        return super().__new__(cls)

    def __init__(self) -> None:
        self._lock = real_lock()
        # Serialises lock acquisition/release with DPOR happens-before reporting
        # so free-threaded builds cannot report lock_acquire before the prior
        # holder's lock_release, nor wake a waiter before self._lock is released.
        self._hb_lock = real_lock()
        self._object_id = id(self)
        self._owner_thread_id: int | None = None  # frontrun thread_id, not OS tid

    def _try_acquire_and_report(
        self,
        *,
        is_trylock: bool = False,
        graph: Any = None,
        thread_id: int | None = None,
        record_holding: bool = False,
    ) -> bool:
        with self._hb_lock:
            acquired = self._lock.acquire(blocking=False)
            if acquired:
                if graph is not None and thread_id is not None:
                    graph.remove_waiting(thread_id, self._object_id)
                if record_holding and thread_id is not None:
                    _record_holding(thread_id, self._object_id)
                    self._owner_thread_id = thread_id
                    self._report("lock_acquire")
                else:
                    self._set_owner_and_report("lock_acquire")
                if is_trylock:
                    # Mark this acquire as a trylock so the DPOR engine's
                    # release backtracking explores the ordering where the
                    # attempt lands while the lock is still held (and fails).
                    self._report("lock_attempt_ok")
                return True
            if is_trylock:
                # A failed trylock is observable behavior (the caller takes
                # a different branch); report it so DPOR can explore the
                # orderings a real C-level lock would admit.
                self._report("lock_attempt_fail")
            return False

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        _validate_lock_timeout(blocking, timeout)
        # Reentrancy guard: if we're already inside DPOR machinery (e.g.,
        # _sync_reporter or _process_opcode), GC-triggered __del__ chains
        # must not re-enter the scheduler.  Fall back to real blocking.
        if _in_dpor_machinery():
            result = self._lock.acquire(blocking=blocking, timeout=timeout if timeout >= 0 else -1)
            return result

        if not blocking or timeout == 0:
            return self._try_acquire_and_report(is_trylock=True)

        ctx = get_context()
        if ctx is None:
            if self._try_acquire_and_report():
                return True
            result = self._lock.acquire(blocking=blocking, timeout=timeout)
            if result:
                with self._hb_lock:
                    self._set_owner_and_report("lock_acquire")
            return result

        scheduler, thread_id = ctx
        before_sync_retry = getattr(scheduler, "before_sync_retry", None)
        after_sync_retry = getattr(scheduler, "after_sync_retry", None)

        # For a timed acquire on an uncontended lock, succeed immediately at
        # t = now without arming a timeout deadline (otherwise clock="explored"
        # can advance the clock past the deadline before the first probe!).
        # Report as a trylock attempt so DPOR still explores placing the timed
        # acquire before an earlier holder's release (where contention + timeout
        # can genuinely happen).
        if timeout >= 0 and self._try_acquire_and_report(is_trylock=True, graph=None, thread_id=thread_id):
            return True

        # Arm the timeout before the scheduler preselects the transition after
        # our first contended probe.  Under clock="explored" the clock actor
        # must be runnable at that scheduling boundary; registering only after
        # ``before_sync_retry`` let a zero-time holder's release win by fiat.
        deadline, graph, clock = _timed_acquire_state(timeout, scheduler, thread_id, self)
        if graph is not None:
            _check_lock_cycle(graph, thread_id, self._object_id, scheduler)
        if before_sync_retry is not None:
            assert after_sync_retry is not None
            if before_sync_retry(thread_id):
                acquired = False
                expired = False
                try:
                    if _timed_acquire_expired(deadline, clock):
                        expired = True
                    else:
                        acquired = self._try_acquire_and_report(graph=graph, thread_id=thread_id)
                finally:
                    after_sync_retry(thread_id)
                if expired:
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                    return False
                if acquired:
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                    return True
            elif scheduler._error:
                # Allow uncontended locks (e.g. DB/Redis connection-pool cleanup
                # locks during __exit__/finally teardown after DeadlockError) to
                # succeed without blocking; genuinely contended locks still abort
                # immediately so we never hang on a deadlocked holder.
                if graph is not None:
                    graph.remove_waiting(thread_id, self._object_id)
                _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                with self._hb_lock:
                    if self._lock.acquire(blocking=False):
                        self._owner_thread_id = thread_id
                        return True
                raise SchedulerAbort("scheduler aborted")
        elif self._try_acquire_and_report(graph=graph, thread_id=thread_id):
            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
            return True

        note_spin = _spin_note_hook(scheduler) if timeout < 0 else None
        spin_flagged = False
        holding_sync_turn = False
        try:
            while True:
                if _timed_acquire_expired(deadline, clock):
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                    return False
                if before_sync_retry is not None:
                    assert after_sync_retry is not None
                    if not before_sync_retry(thread_id):
                        if graph is not None:
                            graph.remove_waiting(thread_id, self._object_id)
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        if scheduler._error:
                            raise SchedulerAbort("scheduler aborted")
                        result = self._lock.acquire(blocking=blocking, timeout=1.0)
                        if result:
                            with self._hb_lock:
                                self._set_owner_and_report("lock_acquire")
                        return result
                    holding_sync_turn = True
                    if _timed_acquire_expired(deadline, clock):
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                        return False
                    if self._try_acquire_and_report(graph=graph, thread_id=thread_id, record_holding=True):
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        return True
                    try:
                        if clock is None and deadline is not None:
                            # Real-clock timed wait: do not permanently engine-block
                            # because there is no virtual clock actor to unblock us on
                            # wall-clock expiry.
                            pass
                        else:
                            self._report("lock_wait")
                        release_nested = getattr(scheduler, "release_nested_turn", None)
                        if release_nested is not None:
                            release_nested(thread_id)
                    finally:
                        holding_sync_turn = False
                        after_sync_retry(thread_id)
                    if clock is None and deadline is not None:
                        remaining = deadline - _real_monotonic()
                        if remaining > 0:
                            _real_time_sleep(min(0.0005, remaining))
                else:
                    self._report("lock_wait")
                    if scheduler._error:
                        raise SchedulerAbort("scheduler aborted")
                    if scheduler._finished:
                        if graph is not None:
                            graph.remove_waiting(thread_id, self._object_id)
                        if _finish_virtual_timed_wait(scheduler, thread_id, deadline, clock):
                            return False
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        result = self._lock.acquire(blocking=blocking, timeout=1.0)
                        if result:
                            with self._hb_lock:
                                self._set_owner_and_report("lock_acquire")
                        return result
                    if note_spin is not None:
                        # Flag the untimed spin for the virtual-clock autojump,
                        # then re-probe: an acquire here closes the race where
                        # the lock was released just before we flagged.
                        note_spin(thread_id, self._object_id, True)
                        spin_flagged = True
                        if self._try_acquire_and_report(graph=graph, thread_id=thread_id, record_holding=True):
                            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                            return True
                    scheduler.wait_for_turn(thread_id)
                    if self._try_acquire_and_report(graph=graph, thread_id=thread_id, record_holding=True):
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        return True
                    if clock is None and deadline is not None:
                        remaining = deadline - _real_monotonic()
                        if remaining > 0:
                            _real_time_sleep(min(0.0005, remaining))
        except BaseException:
            if graph is not None:
                graph.remove_waiting(thread_id, self._object_id)
            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
            raise
        finally:
            if holding_sync_turn and after_sync_retry is not None:
                after_sync_retry(thread_id)
            if spin_flagged and note_spin is not None:
                note_spin(thread_id, self._object_id, False)

    def release(self) -> None:
        from frontrun._deadlock import get_wait_for_graph

        # Reentrancy guard: skip scheduler interaction during GC __del__
        if _in_dpor_machinery():
            owner = self._owner_thread_id
            self._owner_thread_id = None
            if owner is not None:
                graph = get_wait_for_graph()
                if graph is not None:
                    graph.remove_holding(owner, self._object_id)
            self._lock.release()
            return

        ctx = get_context()
        scheduler = ctx[0] if ctx is not None else None
        thread_id = ctx[1] if ctx is not None else None
        before_sync_retry = getattr(scheduler, "before_sync_retry", None)
        after_sync_retry = getattr(scheduler, "after_sync_retry", None)
        reserved_turn = False
        # A virtual clock derives runnable/blocked state from cooperative
        # probes, so release must not race a contender's physical probe after
        # the scheduler handoff.  Real-clock DPOR does not use that blockedness
        # model; adding a release boundary there exposes library-internal locks
        # (notably SQLAlchemy/driver locks) as redundant trace dimensions.
        if getattr(scheduler, "virtual_clock", None) is not None and before_sync_retry is not None:
            assert thread_id is not None
            assert after_sync_retry is not None
            reserved_turn = before_sync_retry(thread_id)

        owner = self._owner_thread_id
        try:
            with self._hb_lock:
                self._owner_thread_id = None
                # Remove holding edge BEFORE releasing the underlying lock so a
                # newly woken acquirer cannot observe a stale holding edge and
                # fabricate a deadlock cycle.
                if owner is not None:
                    graph = get_wait_for_graph()
                    if graph is not None:
                        graph.remove_holding(owner, self._object_id)
                self._lock.release()
                self._report("lock_release")
            _notify_sync_waiters()
            _note_spin_release(self._object_id)
        finally:
            if reserved_turn:
                assert after_sync_retry is not None
                assert thread_id is not None
                after_sync_retry(thread_id)

    def locked(self) -> bool:
        if _in_dpor_machinery():
            return self._lock.locked()
        self._report("lock_probe")
        return self._lock.locked()

    def __enter__(self) -> "CooperativeLock":
        self.acquire()
        return self

    def __exit__(self, *args: Any) -> None:
        self.release()

    def _set_owner_and_report(self, event: str) -> None:
        _set_owner_and_report(self, event)

    def _report(self, event: str) -> None:
        _report_sync_event(self, event)

    def __repr__(self) -> str:
        return f"<CooperativeLock locked={self._lock.locked()}>"


# ---------------------------------------------------------------------------
# Cooperative RLock
# ---------------------------------------------------------------------------


class CooperativeRLock:
    """A reentrant lock that yields scheduler turns instead of blocking.

    Tracks the owning thread and recursion count.  The same thread can
    acquire multiple times without blocking; other threads spin-yield.

    Like :class:`CooperativeLock`, registers edges in the global
    :class:`WaitForGraph` for instant deadlock cycle detection.
    """

    def __new__(cls) -> "CooperativeRLock":
        if cls is CooperativeRLock and _rt.is_bypassing_cooperative_primitives():
            return real_rlock()  # type: ignore[return-value]
        return super().__new__(cls)

    def __init__(self) -> None:
        self._lock = real_lock()
        self._hb_lock = real_lock()
        self._owner: int | None = None
        self._count = 0
        self._object_id = id(self)
        self._owner_thread_id: int | None = None  # frontrun thread_id
        self._acquired_during_dpor_machinery = False

    def _try_acquire_and_report(
        self,
        me: int,
        *,
        is_trylock: bool = False,
        graph: Any = None,
        thread_id: int | None = None,
        record_holding: bool = False,
    ) -> bool:
        with self._hb_lock:
            acquired = self._lock.acquire(blocking=False)
            if acquired:
                self._owner = me
                self._count = 1
                if graph is not None and thread_id is not None:
                    graph.remove_waiting(thread_id, self._object_id)
                if record_holding and thread_id is not None:
                    _record_holding(thread_id, self._object_id)
                    self._owner_thread_id = thread_id
                    self._report("lock_acquire")
                else:
                    self._set_owner_and_report("lock_acquire")
                if is_trylock:
                    self._report("lock_attempt_ok")
                return True
            if is_trylock:
                self._report("lock_attempt_fail")
            return False

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        _validate_lock_timeout(blocking, timeout)
        me = threading.get_ident()
        if self._owner == me:
            self._count += 1
            return True

        # Reentrancy guard: if we're already inside DPOR machinery (e.g.,
        # GC-triggered __del__ during _process_opcode or _sync_reporter),
        # fall back to real blocking to avoid re-entering the scheduler.
        if _in_dpor_machinery():
            result = self._lock.acquire(blocking=blocking, timeout=timeout if timeout >= 0 else -1)
            if result:
                self._owner = me
                self._count = 1
                self._owner_thread_id = None
                self._acquired_during_dpor_machinery = True
            return result

        if not blocking or timeout == 0:
            return self._try_acquire_and_report(me, is_trylock=True)

        ctx = get_context()
        if ctx is None:
            if self._try_acquire_and_report(me):
                return True
            result = self._lock.acquire(blocking=blocking, timeout=timeout)
            if result:
                with self._hb_lock:
                    self._owner = me
                    self._count = 1
                    self._set_owner_and_report("lock_acquire")
            return result

        scheduler, thread_id = ctx
        before_sync_retry = getattr(scheduler, "before_sync_retry", None)
        after_sync_retry = getattr(scheduler, "after_sync_retry", None)

        # Uncontended timed acquire succeeds immediately at t = now without
        # arming a virtual timeout that clock="explored" could fire early.
        # Report as a trylock attempt so DPOR still reverses against an earlier
        # release to test the contended timeout branch.
        if timeout >= 0 and self._try_acquire_and_report(me, is_trylock=True, graph=None, thread_id=thread_id):
            return True

        # See CooperativeLock.acquire: register before the first scheduler
        # preselection so explored timeouts race the holder's next transition.
        deadline, graph, clock = _timed_acquire_state(timeout, scheduler, thread_id, self)
        if graph is not None:
            _check_lock_cycle(graph, thread_id, self._object_id, scheduler)

        if before_sync_retry is not None:
            assert after_sync_retry is not None
            if before_sync_retry(thread_id):
                acquired = False
                expired = False
                try:
                    if _timed_acquire_expired(deadline, clock):
                        expired = True
                    else:
                        acquired = self._try_acquire_and_report(me, graph=graph, thread_id=thread_id)
                finally:
                    after_sync_retry(thread_id)
                if expired:
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                    return False
                if acquired:
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                    return True
            elif scheduler._error:
                if graph is not None:
                    graph.remove_waiting(thread_id, self._object_id)
                _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                with self._hb_lock:
                    if self._lock.acquire(blocking=False):
                        self._owner = me
                        self._count = 1
                        self._owner_thread_id = thread_id
                        return True
                raise SchedulerAbort("scheduler aborted")
        elif self._try_acquire_and_report(me, graph=graph, thread_id=thread_id):
            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
            return True

        note_spin = _spin_note_hook(scheduler) if timeout < 0 else None
        spin_flagged = False
        holding_sync_turn = False
        try:
            while True:
                if _timed_acquire_expired(deadline, clock):
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                    return False
                if before_sync_retry is not None:
                    assert after_sync_retry is not None
                    if not before_sync_retry(thread_id):
                        if graph is not None:
                            graph.remove_waiting(thread_id, self._object_id)
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        if scheduler._error:
                            raise SchedulerAbort("scheduler aborted")
                        result = self._lock.acquire(blocking=blocking, timeout=1.0)
                        if result:
                            with self._hb_lock:
                                self._owner = me
                                self._count = 1
                                self._set_owner_and_report("lock_acquire")
                        return result
                    holding_sync_turn = True
                    if _timed_acquire_expired(deadline, clock):
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                        return False
                    if self._try_acquire_and_report(me, graph=graph, thread_id=thread_id, record_holding=True):
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        return True
                    try:
                        if clock is None and deadline is not None:
                            # Real-clock timed wait: do not permanently engine-block
                            # because there is no virtual clock actor to unblock us on
                            # wall-clock expiry.
                            pass
                        else:
                            self._report("lock_wait")
                        release_nested = getattr(scheduler, "release_nested_turn", None)
                        if release_nested is not None:
                            release_nested(thread_id)
                    finally:
                        holding_sync_turn = False
                        after_sync_retry(thread_id)
                    if clock is None and deadline is not None:
                        remaining = deadline - _real_monotonic()
                        if remaining > 0:
                            _real_time_sleep(min(0.0005, remaining))
                else:
                    self._report("lock_wait")
                    if scheduler._error:
                        raise SchedulerAbort("scheduler aborted")
                    if scheduler._finished:
                        if graph is not None:
                            graph.remove_waiting(thread_id, self._object_id)
                        if _finish_virtual_timed_wait(scheduler, thread_id, deadline, clock):
                            return False
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        result = self._lock.acquire(blocking=blocking, timeout=1.0)
                        if result:
                            with self._hb_lock:
                                self._owner = me
                                self._count = 1
                                self._set_owner_and_report("lock_acquire")
                        return result
                    if note_spin is not None:
                        # See CooperativeLock.acquire: flag the untimed spin
                        # for the virtual-clock autojump, then re-probe.
                        note_spin(thread_id, self._object_id, True)
                        spin_flagged = True
                        if self._try_acquire_and_report(me, graph=graph, thread_id=thread_id, record_holding=True):
                            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                            return True
                    scheduler.wait_for_turn(thread_id)
                    if self._try_acquire_and_report(me, graph=graph, thread_id=thread_id, record_holding=True):
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        return True
                    if clock is None and deadline is not None:
                        remaining = deadline - _real_monotonic()
                        if remaining > 0:
                            _real_time_sleep(min(0.0005, remaining))
        except BaseException:
            if graph is not None:
                graph.remove_waiting(thread_id, self._object_id)
            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
            raise
        finally:
            if holding_sync_turn and after_sync_retry is not None:
                after_sync_retry(thread_id)
            if spin_flagged and note_spin is not None:
                note_spin(thread_id, self._object_id, False)

    def release(self) -> None:
        from frontrun._deadlock import get_wait_for_graph

        if self._owner != threading.get_ident():
            raise RuntimeError("cannot release un-acquired lock")
        self._count -= 1
        if self._count == 0:
            owner_tid = self._owner_thread_id
            acquired_during_dpor_machinery = self._acquired_during_dpor_machinery
            # Reentrancy guard: skip scheduler interaction during GC __del__
            # (same guard as CooperativeLock.release — see defect #7 / #11).
            if _in_dpor_machinery():
                self._owner = None
                self._owner_thread_id = None
                self._acquired_during_dpor_machinery = False
                if owner_tid is not None:
                    graph = get_wait_for_graph()
                    if graph is not None:
                        graph.remove_holding(owner_tid, self._object_id)
                self._lock.release()
                return

            ctx = get_context()
            scheduler = ctx[0] if ctx is not None else None
            thread_id = ctx[1] if ctx is not None else None
            before_sync_retry = getattr(scheduler, "before_sync_retry", None)
            after_sync_retry = getattr(scheduler, "after_sync_retry", None)
            reserved_turn = False
            if (
                not acquired_during_dpor_machinery
                and getattr(scheduler, "virtual_clock", None) is not None
                and before_sync_retry is not None
            ):
                assert thread_id is not None
                assert after_sync_retry is not None
                reserved_turn = before_sync_retry(thread_id)

            try:
                with self._hb_lock:
                    self._owner = None
                    self._owner_thread_id = None
                    self._acquired_during_dpor_machinery = False
                    if owner_tid is not None:
                        graph = get_wait_for_graph()
                        if graph is not None:
                            graph.remove_holding(owner_tid, self._object_id)
                    self._lock.release()
                    if not acquired_during_dpor_machinery:
                        self._report("lock_release")
                if not acquired_during_dpor_machinery:
                    _notify_sync_waiters()
                    _note_spin_release(self._object_id)
            finally:
                if reserved_turn:
                    assert after_sync_retry is not None
                    assert thread_id is not None
                    after_sync_retry(thread_id)

    def locked(self) -> bool:
        if _in_dpor_machinery():
            return self._lock.locked()
        self._report("lock_probe")
        return self._lock.locked()

    def __enter__(self) -> "CooperativeRLock":
        self.acquire()
        return self

    def __exit__(self, *args: Any) -> None:
        self.release()

    def _is_owned(self) -> bool:
        return self._owner == threading.get_ident()

    def _set_owner_and_report(self, event: str) -> None:
        _set_owner_and_report(self, event)

    def _report(self, event: str) -> None:
        _report_sync_event(self, event)

    def __repr__(self) -> str:
        return f"<CooperativeRLock owner={self._owner} count={self._count}>"


# ---------------------------------------------------------------------------
# Cooperative Semaphore
# ---------------------------------------------------------------------------


class CooperativeSemaphore:
    """A Semaphore that yields scheduler turns instead of blocking.

    Implemented with a real lock and counter rather than delegating to
    ``threading.Semaphore``, because the real Semaphore's ``__init__``
    references Condition/Lock from ``threading``'s globals which may be
    patched.

    Reports ``lock_acquire``/``lock_release`` sync events to the DPOR
    engine so that it establishes happens-before edges between release
    and subsequent acquire, preventing false-positive race reports on
    Semaphore-protected critical sections.
    """

    _value: int
    _lock: Any

    def __new__(cls, *args: Any, **kwargs: Any) -> "CooperativeSemaphore":
        if cls is CooperativeSemaphore and _rt.is_bypassing_cooperative_primitives():
            return real_semaphore(*args, **kwargs)  # type: ignore[return-value]
        return super().__new__(cls)

    def __init__(self, value: int = 1) -> None:
        if value < 0:
            raise ValueError("semaphore initial value must be >= 0")
        self._value = value
        # Per-permit happens-before tracking: initial permits have no prior
        # releaser (no HB edge when acquired), while each released permit gets
        # a unique deterministic sequence ID so Semaphore(N>1) never invents
        # fictitious HB between concurrent permit holders.
        self._initial_permits = value
        self._next_permit_seq = 0
        self._released_permits: deque[int] = deque()
        self._last_acquire_permit_seq: dict[int, int | None] = {}
        self._last_release_permit_seqs: dict[int, list[int]] = {}
        self._lock = real_lock()
        self._object_id = id(self)

    def _report(self, event: str) -> bool:
        return not _in_dpor_machinery() and _report_sync_event(self, event)

    def _pop_last_acquire_permit(self, thread_id: int) -> int | None:
        return self._last_acquire_permit_seq.pop(thread_id, None)

    def _pop_last_release_permits(self, thread_id: int) -> list[int]:
        return self._last_release_permit_seqs.pop(thread_id, [])

    def _try_acquire(self) -> bool:
        """Attempt a non-blocking decrement; return True on success."""
        with self._lock:
            if self._value > 0:
                self._value -= 1
                if self._initial_permits > 0:
                    self._initial_permits -= 1
                elif self._released_permits:
                    self._released_permits.popleft()
                return True
            return False

    def _try_acquire_and_report(self, *, is_trylock: bool = False) -> bool:
        """Atomically decrement and publish DPOR happens-before under ``_lock``."""
        with self._lock:
            if self._value > 0:
                self._value -= 1
                if self._initial_permits > 0:
                    self._initial_permits -= 1
                    permit_seq: int | None = None
                elif self._released_permits:
                    permit_seq = self._released_permits.popleft()
                else:
                    permit_seq = None
                ctx = get_context()
                if ctx is not None:
                    self._last_acquire_permit_seq[ctx[1]] = permit_seq
                self._report("sem_acquire")
                if is_trylock:
                    self._report("lock_attempt_ok")
                return True
            if is_trylock:
                self._report("lock_attempt_fail")
            return False

    def _drain_until(self, deadline: float) -> bool:
        """Spin on ``_try_acquire_and_report`` until *deadline*.

        Must use the *real* sleep: this runs after the scheduler finished, when
        the patched ``time.sleep`` is an instant no-op for managed threads —
        the 1 s drain window would otherwise busy-spin a full CPU core.
        """
        while _real_monotonic() < deadline:
            if self._try_acquire_and_report():
                return True
            _real_time_sleep(0.001)
        return False

    def acquire(self, blocking: bool = True, timeout: float | None = None) -> bool:
        if not blocking and timeout is not None:
            raise ValueError("can't specify timeout for non-blocking acquire")
        immediate_timeout = timeout is not None and (timeout <= 0 or math.isnan(timeout))
        if _in_dpor_machinery():
            if self._try_acquire():
                return True
            if not blocking or immediate_timeout:
                return False
            deadline_re = _real_monotonic() + timeout if timeout is not None else math.inf
            while True:
                if self._try_acquire():
                    return True
                if _real_monotonic() >= deadline_re:
                    return False
                _real_time_sleep(0.001)

        # Fast path: try to decrement counter
        is_trylock = (not blocking) or immediate_timeout
        if self._try_acquire_and_report(is_trylock=is_trylock):
            return True

        if is_trylock:
            return False

        ctx = get_context()
        if ctx is None:
            # Unmanaged thread: spin with real sleep.  A single loop handles
            # both timeout and no-timeout via a sentinel (math.inf) deadline.
            deadline = _real_monotonic() + timeout if timeout is not None else math.inf
            while True:
                if self._try_acquire_and_report():
                    return True
                if _real_monotonic() >= deadline:
                    return False
                # Real sleep: the patched sleep is a no-op / clock-advance for
                # the driver thread under clock_scope, which would make this
                # poll a hot spin that also inflates the virtual clock.
                _real_time_sleep(0.001)

        # Spin-yield loop for managed threads.  A timeout is honoured through
        # _timed_acquire_state below: under a virtual clock it registers a
        # schedulable deadline with the scheduler; otherwise the deadline is
        # checked against the wall clock on every probe.  Shutdown drains via
        # ``_finished`` below.
        scheduler, thread_id = ctx
        before_sync_retry = getattr(scheduler, "before_sync_retry", None)
        after_sync_retry = getattr(scheduler, "after_sync_retry", None)
        deadline, _, clock = (
            _timed_acquire_state(timeout, scheduler, thread_id, self) if timeout is not None else (None, None, None)
        )
        if before_sync_retry is not None:
            assert after_sync_retry is not None
            try:
                while True:
                    if _timed_acquire_expired(deadline, clock):
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                        return False
                    if scheduler._error:
                        raise SchedulerAbort("scheduler aborted")
                    if scheduler._finished:
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        return self._drain_until(_real_monotonic() + 1.0)
                    if not before_sync_retry(thread_id):
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        if scheduler._error:
                            raise SchedulerAbort("scheduler aborted")
                        return False
                    try:
                        if _timed_acquire_expired(deadline, clock):
                            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                            return False
                        if self._try_acquire_and_report():
                            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                            return True
                        if clock is None and deadline is not None:
                            # Real-clock timed wait: do not permanently block in engine.
                            pass
                        else:
                            self._report("lock_wait")
                        release_nested = getattr(scheduler, "release_nested_turn", None)
                        if release_nested is not None:
                            release_nested(thread_id)
                    finally:
                        after_sync_retry(thread_id)
                    if clock is None and deadline is not None:
                        remaining = deadline - _real_monotonic()
                        if remaining > 0:
                            _real_time_sleep(min(0.0005, remaining))
            except BaseException:
                _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                raise

        # Bytecode scheduling relies on re-probing after each scheduler
        # turn; reporting wait without retrying can wedge a waiter forever.
        self._report("lock_wait")
        note_spin = _spin_note_hook(scheduler) if timeout is None else None
        try:
            while True:
                if _timed_acquire_expired(deadline, clock):
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                    return False
                if scheduler._error:
                    raise SchedulerAbort("scheduler aborted")
                if self._try_acquire_and_report():
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                    return True
                if scheduler._finished:
                    if _finish_virtual_timed_wait(scheduler, thread_id, deadline, clock):
                        return False
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                    return self._drain_until(_real_monotonic() + 1.0)
                if note_spin is not None:
                    # See CooperativeLock.acquire: flag the spin for the
                    # virtual-clock autojump, then re-probe.
                    note_spin(thread_id, self._object_id, True)
                    if self._try_acquire_and_report():
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        return True
                scheduler.wait_for_turn(thread_id)
        finally:
            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
            if note_spin is not None:
                note_spin(thread_id, self._object_id, False)

    def _release_permits_locked(self, n: int) -> bool:
        """Increment counter and record per-permit release tokens (caller holds ``self._lock``)."""
        self._value += n
        ctx = get_context()
        if ctx is not None and not _in_dpor_machinery() and get_sync_reporter() is not None:
            seqs: list[int] = []
            for _ in range(n):
                self._next_permit_seq += 1
                self._released_permits.append(self._next_permit_seq)
                seqs.append(self._next_permit_seq)
            self._last_release_permit_seqs[ctx[1]] = seqs
            return self._report("sem_release")
        # Release outside DPOR (e.g. setup) creates initial-style permits with no HB edge.
        self._initial_permits += n
        return False

    def release(self, n: int = 1) -> None:
        if n < 1:
            raise ValueError("n must be one or more")
        if _in_dpor_machinery():
            with self._lock:
                self._value += n
                self._initial_permits += n
            return
        with self._lock:
            reported = self._release_permits_locked(n)
        if reported:
            _notify_sync_waiters()
        _note_spin_release(self._object_id)

    def __enter__(self) -> "CooperativeSemaphore":
        self.acquire()
        return self

    def __exit__(self, *args: Any) -> None:
        self.release()

    def __repr__(self) -> str:
        return f"<CooperativeSemaphore value={self._value}>"


# ---------------------------------------------------------------------------
# Cooperative BoundedSemaphore
# ---------------------------------------------------------------------------


class CooperativeBoundedSemaphore(CooperativeSemaphore):
    """A BoundedSemaphore that yields scheduler turns instead of blocking.

    Like ``CooperativeSemaphore`` but raises ``ValueError`` on
    over-release.
    """

    _initial_value: int

    def __new__(cls, *args: Any, **kwargs: Any) -> "CooperativeBoundedSemaphore":
        if cls is CooperativeBoundedSemaphore and _rt.is_bypassing_cooperative_primitives():
            return real_bounded_semaphore(*args, **kwargs)  # type: ignore[return-value]
        return object.__new__(cls)

    def __init__(self, value: int = 1) -> None:
        super().__init__(value)
        self._initial_value = value

    def release(self, n: int = 1) -> None:
        if n < 1:
            raise ValueError("n must be one or more")
        if _in_dpor_machinery():
            with self._lock:
                if self._value + n > self._initial_value:
                    raise ValueError("Semaphore released too many times")
                self._value += n
                self._initial_permits += n
            return
        with self._lock:
            if self._value + n > self._initial_value:
                raise ValueError("Semaphore released too many times")
            reported = self._release_permits_locked(n)
        if reported:
            _notify_sync_waiters()
        _note_spin_release(self._object_id)

    def __repr__(self) -> str:
        return f"<CooperativeBoundedSemaphore value={self._value}/{self._initial_value}>"


# ---------------------------------------------------------------------------
# Cooperative Event
# ---------------------------------------------------------------------------


class CooperativeEvent:
    """An Event that yields scheduler turns instead of blocking on wait().

    Under a DPOR scheduler, an untimed ``wait()`` on an unset event reports
    ``event_wait`` — blocking the thread in the engine until ``set()`` reports
    ``event_set`` — instead of spin-probing.  A spinning waiter looks like
    useful work to the DPOR engine, so exploration branches that schedule the
    waiter before the setter would run it unboundedly until the deadlock
    timeout kills the branch.  Blocking also gives the engine the
    set() → wait()-return happens-before edge, which the spin never reported.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> "CooperativeEvent":
        if cls is CooperativeEvent and _rt.is_bypassing_cooperative_primitives():
            return real_event(*args, **kwargs)  # type: ignore[return-value]
        return super().__new__(cls)

    def __init__(self) -> None:
        self._event = make_real_event()
        self._object_id = id(self)
        # Generation counter incremented on every set() so a waiter parked
        # before set(); clear() observes the wakeup (matching threading.Event).
        self._gen_lock = real_lock()
        self._set_generation = 0
        self._waiter_start_gen: dict[int, int] = {}
        # Waiters currently engine-blocked: thread_id → scheduler.  Lets a
        # set() from an *unmanaged* thread (no sync reporter in TLS) unblock
        # them via scheduler.clear_engine_block.
        self._engine_blocked: dict[int, Any] = {}

    def _report(self, event: str) -> bool:
        return not _in_dpor_machinery() and _report_sync_event(self, event)

    def _is_set_for_waiter(self, thread_id: int) -> bool:
        with self._gen_lock:
            if self._event.is_set():
                return True
            start_gen = self._waiter_start_gen.get(thread_id)
            return start_gen is not None and self._set_generation != start_gen

    def wait(self, timeout: float | None = None) -> bool:
        with self._gen_lock:
            was_set = self._event.is_set()
            start_gen = self._set_generation
        if was_set:
            self._report("event_read")
            self._report("event_wake")
            return True

        if timeout is not None and math.isnan(timeout):
            timeout = -1.0

        # timeout == 0 is a pure probe (matches threading.Event.wait(0)): report
        # the state read so DPOR explores set() before wait(0), then return False.
        if timeout == 0:
            self._report("event_read")
            return False

        ctx = get_context()
        if ctx is None:
            return self._event.wait(timeout=timeout)

        scheduler, thread_id = ctx
        self._report("event_read")
        before_sync_retry = getattr(scheduler, "before_sync_retry", None)
        after_sync_retry = getattr(scheduler, "after_sync_retry", None)
        if timeout is None and before_sync_retry is not None and get_sync_reporter() is not None:
            # DPOR path: engine-block until set() (see class docstring).
            assert after_sync_retry is not None
            with self._gen_lock:
                self._waiter_start_gen[thread_id] = start_gen
            self._engine_blocked[thread_id] = scheduler
            try:
                while True:
                    if scheduler._error:
                        raise SchedulerAbort("scheduler aborted")
                    if scheduler._finished:
                        if self._is_set_for_waiter(thread_id):
                            return True
                        return self._event.wait(timeout=1.0)
                    if not before_sync_retry(thread_id):
                        if scheduler._error:
                            raise SchedulerAbort("scheduler aborted")
                        if self._is_set_for_waiter(thread_id):
                            return True
                        return self._event.wait(timeout=1.0)
                    try:
                        if self._is_set_for_waiter(thread_id):
                            # Close the set() → wake happens-before edge.
                            self._report("event_wake")
                            return True
                        self._report("event_wait")
                        release_nested = getattr(scheduler, "release_nested_turn", None)
                        if release_nested is not None:
                            release_nested(thread_id)
                    finally:
                        after_sync_retry(thread_id)
            finally:
                self._engine_blocked.pop(thread_id, None)
                with self._gen_lock:
                    self._waiter_start_gen.pop(thread_id, None)

        # Bytecode/marker schedulers, and timed waits: spin-yield, probing
        # after each turn.  Under a virtual-clock scheduler, timed waits
        # register a virtual deadline so timeout branches are schedulable.
        deadline, clock = _timed_wait_deadline(timeout, scheduler, thread_id, self)
        note_spin = _spin_hook_for_wait(scheduler, timeout, clock)
        try:
            while True:
                with self._gen_lock:
                    if self._event.is_set() or self._set_generation != start_gen:
                        break
                if scheduler._error:
                    raise SchedulerAbort("scheduler aborted")
                if scheduler._finished:
                    if _finish_virtual_timed_wait(scheduler, thread_id, deadline, clock):
                        with self._gen_lock:
                            return self._event.is_set() or self._set_generation != start_gen
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                    return self._event.wait(timeout=1.0)
                if _timed_acquire_expired(deadline, clock):
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                    return False
                if note_spin is not None:
                    # Flag the spin for the virtual-clock autojump, then
                    # re-probe: a set() just before the flag must win.
                    note_spin(thread_id, self._object_id, True)
                    with self._gen_lock:
                        if self._event.is_set() or self._set_generation != start_gen:
                            break
                scheduler.wait_for_turn(thread_id)
            self._report("event_wake")
            return True
        finally:
            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
            if note_spin is not None:
                note_spin(thread_id, self._object_id, False)

    def set(self) -> None:
        # Publish happens-before BEFORE flipping the OS-visible event flag so a
        # fast-path waiter (even on free-threaded Python) that observes is_set()
        # is guaranteed to join our vector clock.
        self._report("event_publish")
        with self._gen_lock:
            self._set_generation += 1
            self._event.set()
        self._report("event_write")
        if not self._report("event_set"):
            # Unmanaged setter (no sync reporter): engine-blocked waiters must
            # still be unblocked, or they would sit until the deadlock timeout.
            for tid, sched in list(self._engine_blocked.items()):
                clear = getattr(sched, "clear_engine_block", None)
                if clear is not None:
                    clear(tid)
        # Random-strategy spinners waiting on this event must re-probe before
        # counting as hopeless for a virtual-clock autojump.
        _note_spin_release(self._object_id)

    def clear(self) -> None:
        with self._gen_lock:
            self._event.clear()
        self._report("event_write")

    def is_set(self) -> bool:
        self._report("event_read")
        result = self._event.is_set()
        if result:
            self._report("event_wake")
        return result

    def __repr__(self) -> str:
        return f"<CooperativeEvent set={self._event.is_set()}>"


# ---------------------------------------------------------------------------
# Cooperative Condition
# ---------------------------------------------------------------------------


class CooperativeCondition:
    """A Condition that yields scheduler turns instead of blocking on wait().

    Uses a ticket-based notification system instead of polling a real
    Condition.  Each ``wait()`` takes a sequential ticket; ``notify(n)``
    advances the served counter by exactly ``n``, waking only ``n``
    waiters.  ``notify_all()`` advances by the number of current waiters.

    This avoids both the lost-notification bug (notifications before any
    thread is in ``wait()``) and the broadcast-instead-of-signal bug
    (``notify(1)`` waking all waiters that share the same snapshot).

    Under a real-clock DPOR scheduler, an untimed ``wait()`` reports
    ``cond_wait`` -- blocking the thread in the engine until a ``notify()``
    that serves its ticket reports ``cond_notify`` -- instead of
    spin-probing.  A spinning waiter looks like useful work to the DPOR
    engine, which prefers to keep scheduling the current thread, so the
    branch that runs the waiter before the notifier would spin it until the
    deadlock timeout killed the execution (defect #22 made that branch
    reachable; before it the waiter always lost the lock race).  Under a
    virtual clock the spin is already engine-blocked via
    ``note_blocking_spin`` and that path is unchanged.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> "CooperativeCondition":
        if cls is CooperativeCondition and _rt.is_bypassing_cooperative_primitives():
            return real_condition(*args, **kwargs)  # type: ignore[return-value]
        return super().__new__(cls)

    def __init__(self, lock: "CooperativeLock | CooperativeRLock | None" = None) -> None:
        if lock is None:
            lock = CooperativeRLock()
        self._lock: CooperativeLock | CooperativeRLock = lock
        # Managed waiters' tickets, thread_id -> ticket, for the engine-block
        # path: the sync reporter asks ``_wake_pending(thread_id)`` whether a
        # waiter's ticket has been served.  Mutated while holding self._lock.
        self._managed_tickets: dict[int, int] = {}
        # Waiters currently engine-blocked: thread_id -> scheduler, so a
        # notify() from an *unmanaged* thread (no sync reporter) can still
        # unblock them via scheduler.clear_engine_block (as CooperativeEvent).
        self._engine_blocked: dict[int, Any] = {}
        # Ticket-based notification system.
        # _next_ticket: next ticket to assign to a waiter (incremented in wait())
        # _served: how many tickets have been served (incremented in notify())
        # A waiter with ticket T wakes when T < _served.
        # Both are modified while holding self._lock, so updates are serialized.
        self._next_ticket = 0
        self._served = 0
        # Tickets abandoned by waiters that left wait() without being served
        # (timeout or SchedulerAbort) while still un-served.  These must NOT
        # absorb a future notify(): a real threading.Condition removes timed-out
        # waiters from the wait queue.  Only ever holds un-served ticket ids
        # (ticket >= _served); once _served advances past a cancelled ticket it
        # is discarded.  All mutations happen while holding self._lock.
        self._cancelled: set[int] = set()
        # Tickets held by unmanaged waiters (no scheduler context) that block
        # in self._real_cond.wait() instead of spinning on the ticket system.
        # notify()/notify_all() wake real_cond only for these tickets, so a
        # notification meant for a managed (ticket-spinning) waiter does not
        # also spuriously wake an unmanaged waiter (over-waking beyond n).
        # All mutations happen while holding self._lock.
        self._real_cond_tickets: set[int] = set()
        # Retained for legacy test hooks that inspect/bump _waiters directly.
        self._waiters = 0
        self._object_id = id(self)
        # Fallback real condition for non-managed threads (no scheduler)
        self._real_cond = real_condition(real_lock())
        # Thread ID -> remaining unreacquired lock nesting depth when exiting
        # wait() without re-acquiring self._lock (e.g. SchedulerAbort unwind),
        # so paired release() / __exit__() calls become no-ops instead of
        # raising RuntimeError or releasing another thread's lock.
        self._unreacquired_counts: dict[int, int] = {}
        self._unreacquired_lock = real_lock()

    def acquire(self, *args: Any, **kwargs: Any) -> bool:
        if self._unreacquired_counts:
            with self._unreacquired_lock:
                self._unreacquired_counts.pop(threading.get_ident(), None)
        return self._lock.acquire(*args, **kwargs)  # type: ignore[arg-type]

    def release(self) -> None:
        if self._unreacquired_counts:
            tid = threading.get_ident()
            with self._unreacquired_lock:
                count = self._unreacquired_counts.get(tid, 0)
                if count > 0:
                    if count == 1:
                        self._unreacquired_counts.pop(tid, None)
                    else:
                        self._unreacquired_counts[tid] = count - 1
                    return
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()

    def __enter__(self) -> "CooperativeCondition":
        self.acquire()
        return self

    def __exit__(self, *args: Any) -> None:
        self.release()

    def _ticket_served(self, ticket: int) -> bool:
        """Whether *ticket* has been served (woken) by a notify call.

        A ticket is served when ``_served`` has advanced past it.  Cancelled
        tickets are never "served" (no live waiter owns them).
        """
        return ticket < self._served and ticket not in self._cancelled

    def _wake_pending(self, thread_id: int) -> bool:
        """Whether managed waiter *thread_id* has been served (engine-block path).

        Called by the DPOR sync reporter under the engine lock, both when the
        waiter is about to block (a notify that already served it must not be
        lost) and when a notifier decides which blocked waiters to wake.
        """
        ticket = self._managed_tickets.get(thread_id)
        return ticket is not None and self._ticket_served(ticket)

    def _report(self, event: str) -> bool:
        return not _in_dpor_machinery() and _report_sync_event(self, event)

    def _poll_served_after_finish(self, my_ticket: int, window: float) -> bool:
        """Give notifications a bounded real-time window to land once the
        scheduler is finished.  Real sleep, not the patched one: post-_finished
        the patched sleep is an instant no-op for managed threads, which would
        turn this poll into a hot spin."""
        end = _real_monotonic() + window
        while my_ticket >= self._served and _real_monotonic() < end:
            _real_time_sleep(0.001)
        return my_ticket < self._served

    def _wait_engine_blocked(self, scheduler: Any, thread_id: int, my_ticket: int) -> bool:
        """Real-clock DPOR path of :meth:`wait`: engine-block until served.

        Each probe runs inside a ``before_sync_retry`` turn.  The reporter
        re-checks ``_wake_pending`` under the engine lock before blocking, and
        ``notify()`` advances ``_served`` before it reports ``cond_notify``
        under the same lock, so a notification landing between our check and
        our block is never lost.
        """
        before_sync_retry = scheduler.before_sync_retry
        after_sync_retry = scheduler.after_sync_retry
        self._engine_blocked[thread_id] = scheduler
        try:
            while True:
                if scheduler._error:
                    raise SchedulerAbort("scheduler aborted")
                if scheduler._finished:
                    return self._poll_served_after_finish(my_ticket, 1.0)
                if not before_sync_retry(thread_id):
                    if scheduler._error:
                        raise SchedulerAbort("scheduler aborted")
                    return self._poll_served_after_finish(my_ticket, 1.0)
                try:
                    if self._ticket_served(my_ticket):
                        return True
                    self._report("cond_wait")
                    release_nested = getattr(scheduler, "release_nested_turn", None)
                    if release_nested is not None:
                        release_nested(thread_id)
                finally:
                    after_sync_retry(thread_id)
        finally:
            self._engine_blocked.pop(thread_id, None)

    def _cancel_ticket(self, ticket: int) -> None:
        """Mark an un-served ticket as abandoned (caller holds self._lock).

        Recorded so that ``notify``/``notify_all`` skip it instead of letting
        it absorb a notification meant for a live waiter.  If the ticket has
        already been served, this is a no-op (handled by the caller).
        """
        if ticket >= self._served:
            self._cancelled.add(ticket)
            # Fast-forward _served past any contiguous cancelled prefix so
            # repeated wait(0) / timed-out waits with no live waiters never
            # accumulate unboundedly in _cancelled.
            while self._served in self._cancelled:
                self._cancelled.discard(self._served)
                self._served += 1

    def _advance_served(self, n: int) -> int:
        """Advance ``_served`` to wake up to *n* live (non-cancelled) tickets.

        Skip cancelled tickets without consuming the notify budget. Return the
        number of unmanaged waiters to notify on the real condition. The caller
        holds the underlying lock.
        """
        woken = 0
        real_woken = 0
        while woken < n and self._served < self._next_ticket:
            ticket = self._served
            self._served += 1
            if ticket in self._cancelled:
                self._cancelled.discard(ticket)
                continue
            woken += 1
            if ticket in self._real_cond_tickets:
                real_woken += 1
        return real_woken

    def _release_save(self) -> int:
        """Fully release the underlying lock, returning saved recursion depth.

        Mirrors ``threading.Condition._release_save`` so a reentrant lock held
        multiple times is fully released while waiting (otherwise a notifier on
        another thread could never acquire it).
        """
        lock = self._lock
        if isinstance(lock, CooperativeRLock):
            count = lock._count
            for _ in range(count):
                lock.release()
            return count
        lock.release()
        return 1

    def _acquire_restore(self, saved: int) -> bool:
        """Re-acquire the lock to the recursion depth saved by _release_save."""
        lock = self._lock
        if not lock.acquire():
            return False
        if isinstance(lock, CooperativeRLock):
            # acquire() set count to 1; restore the remaining recursion levels.
            for _ in range(saved - 1):
                lock.acquire()
        return True

    def wait(self, timeout: float | None = None) -> bool:

        if timeout is not None and math.isnan(timeout):
            timeout = -1.0

        # Ticket assignment is written while we hold
        # self._lock (the caller must hold it per the Condition API).
        my_ticket = self._next_ticket
        self._next_ticket += 1
        # Determine the wakeup mechanism while we still hold the lock so the
        # ticket's population (managed spin vs. real_cond) is recorded
        # atomically with its assignment.
        ctx = get_context()
        if ctx is None:
            self._real_cond_tickets.add(my_ticket)
        else:
            self._managed_tickets[ctx[1]] = my_ticket
        saved = 0
        served = False
        reacquired = False
        try:
            if ctx is None:
                # Acquire _real_cond BEFORE releasing self._lock (matching
                # notify()'s self._lock -> _real_cond lock order) so a
                # concurrent notify() cannot slip between _release_save() and
                # _real_cond.wait() and cause a lost wakeup.
                with self._real_cond:
                    saved = self._release_save()
                    served = self._real_cond.wait(timeout=timeout)
                    return served

            # Fully release a reentrant lock (all recursion levels) so a notifier
            # on another thread can acquire it.  Releasing only one level would
            # leave count >= 1 and guarantee a stall (finding 9c).
            saved = self._release_save()

            scheduler, thread_id = ctx
            if timeout == 0:
                # Pure probe (matches threading.Condition.wait(0)): a freshly
                # taken ticket can only be served if a notify already passed it,
                # so return now without registering a zero-length virtual
                # deadline.  The lock is already released (``_release_save``
                # above); the outer ``finally`` re-acquires it and reconciles the
                # ticket exactly as the spin path would on immediate expiry.
                served = my_ticket < self._served
                return served
            deadline, clock = _timed_wait_deadline(timeout, scheduler, thread_id, self)
            note_spin = _spin_hook_for_wait(scheduler, timeout, clock)
            if (
                note_spin is None
                and timeout is None
                and getattr(scheduler, "before_sync_retry", None) is not None
                and get_sync_reporter() is not None
            ):
                # Real-clock DPOR: engine-block instead of spinning (see the
                # class docstring).  Virtual clocks flag the spin via
                # note_spin and take the loop below.
                served = self._wait_engine_blocked(scheduler, thread_id, my_ticket)
                return served

            # The spin-loop reads of _served below are intentionally
            # done WITHOUT holding self._lock.  This is safe because
            # _served is monotonically increasing: a stale read can
            # only cause one extra spin iteration, never a missed wakeup.

            try:
                while my_ticket >= self._served:
                    if scheduler._error:
                        raise SchedulerAbort("scheduler aborted")
                    if scheduler._finished:
                        if _finish_virtual_timed_wait(scheduler, thread_id, deadline, clock):
                            served = my_ticket < self._served
                            return served
                        # When the scheduler is done, give notifications a
                        # brief window to land (bounded by the remaining
                        # user timeout, if any).  Matches the previous
                        # per-branch behaviour: timeout case slept once for
                        # min(0.01, remaining); no-timeout case polled for up
                        # to 1s.  We unify with a bounded poll loop.
                        now = clock.now() if clock is not None else _real_monotonic()
                        served = self._poll_served_after_finish(my_ticket, min(1.0, max(0.0, deadline - now)))
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        return served
                    if _timed_acquire_expired(deadline, clock):
                        served = False
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                        return False
                    if note_spin is not None:
                        note_spin(thread_id, self._object_id, True)
                        if my_ticket < self._served:
                            break
                    scheduler.wait_for_turn(thread_id)
            finally:
                _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                if note_spin is not None:
                    note_spin(thread_id, self._object_id, False)
            served = True
            return True
        finally:
            if saved > 0:
                try:
                    if ctx is not None and ctx[0]._error is not None:
                        self._managed_tickets.pop(ctx[1], None)
                    elif self._acquire_restore(saved):
                        reacquired = True
                        if ctx is None:
                            self._real_cond_tickets.discard(my_ticket)
                        else:
                            self._managed_tickets.pop(ctx[1], None)
                        # Reconcile the ticket: if we are leaving WITHOUT having observed a
                        # wakeup, either the ticket is still un-served (cancel it so it does
                        # not absorb a future notify), or it was served between our timeout
                        # decision and re-acquiring the lock (the notification is wasted —
                        # pass it on to another live waiter).
                        if not served:
                            if my_ticket >= self._served:
                                self._cancel_ticket(my_ticket)
                            else:
                                # Already served but we are abandoning the wakeup; hand it
                                # to the next live waiter so no notification is lost.
                                self.notify()
                    elif ctx is not None:
                        self._managed_tickets.pop(ctx[1], None)
                finally:
                    if not reacquired:
                        if ctx is not None:
                            self._managed_tickets.pop(ctx[1], None)
                        tid = threading.get_ident()
                        with self._unreacquired_lock:
                            self._unreacquired_counts[tid] = self._unreacquired_counts.get(tid, 0) + saved

    def wait_for(self, predicate: Callable[[], bool], timeout: float | None = None) -> bool:
        result = predicate()
        if result or timeout == 0 or (timeout is not None and math.isnan(timeout)):
            return result
        if timeout is not None:
            deadline = time.monotonic() + timeout
            while not result:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.wait(timeout=remaining)
                result = predicate()
            return result
        while not result:
            self.wait()
            result = predicate()
        return result

    def _check_owned(self) -> None:
        """Raise RuntimeError if the caller does not hold the underlying lock.

        The standard ``threading.Condition`` contract requires the caller
        to hold the associated lock when calling ``notify()`` or
        ``notify_all()``.  This method enforces that invariant.
        """
        lock = self._lock
        if isinstance(lock, CooperativeRLock):
            if not lock._is_owned():
                raise RuntimeError("cannot notify on un-acquired lock")
        elif isinstance(lock, CooperativeLock):  # type: ignore[unnecessary-isinstance]
            # CooperativeLock — check owner via TLS thread id
            ctx = get_context()
            if ctx is not None:
                _, thread_id = ctx
                if lock._owner_thread_id != thread_id:
                    raise RuntimeError("cannot notify on un-acquired lock")
            elif not lock.locked():
                raise RuntimeError("cannot notify on un-acquired lock")

    def notify(self, n: int = 1) -> None:
        self._check_owned()
        real_woken = self._advance_served(n)
        self._wake_engine_blocked()
        _note_spin_release(self._object_id)
        # Wake the real condition ONLY for the unmanaged waiters whose tickets
        # were just served (no scheduler context — they block in
        # _real_cond.wait()).  Waking by the total served count would also wake
        # unmanaged waiters whose tickets were NOT served, over-waking past n.
        if real_woken:
            with self._real_cond:
                self._real_cond.notify(real_woken)

    def notify_all(self) -> None:
        self.notify(self._next_ticket - self._served)

    def _wake_engine_blocked(self) -> None:
        """Unblock engine-blocked waiters whose tickets ``_advance_served`` just served."""
        if not self._report("cond_notify"):
            # Unmanaged notifier (no sync reporter): engine-blocked waiters
            # must still be unblocked, or they would sit until the deadlock
            # timeout.
            for tid, sched in list(self._engine_blocked.items()):
                clear = getattr(sched, "clear_engine_block", None)
                if clear is not None and self._wake_pending(tid):
                    clear(tid)


# ---------------------------------------------------------------------------
# Cooperative Queue / LifoQueue / PriorityQueue
# ---------------------------------------------------------------------------


class CooperativeQueue:
    """A Queue that yields scheduler turns instead of blocking on get()/put()."""

    _queue_factory = staticmethod(make_real_queue)
    _queue: Any

    def __new__(cls, *args: Any, **kwargs: Any) -> "CooperativeQueue":
        if (
            cls in (CooperativeQueue, CooperativeLifoQueue, CooperativePriorityQueue)
            and _rt.is_bypassing_cooperative_primitives()
        ):
            return cls._queue_factory(*args, **kwargs)  # type: ignore[return-value]
        return super().__new__(cls)

    @classmethod
    def __class_getitem__(cls, item: Any) -> type:
        """Support generic subscript syntax (e.g. Queue[T]) for compatibility with psycopg v3."""
        return cls

    def __init__(self, maxsize: int = 0) -> None:
        self._queue = self._queue_factory(maxsize)
        self._object_id = id(self)
        self._engine_blocked_joiners: dict[int, Any] = {}
        self._engine_blocked_getters: dict[int, Any] = {}
        self._engine_blocked_putters: dict[int, Any] = {}
        # Per-item deterministic happens-before sequence numbers keyed by item
        # identity so consumers join ONLY the producer of the item they popped
        # (never an unrelated later producer).
        self._next_item_seq = 0
        self._item_seqs_by_id: dict[int, deque[int | None]] = {}
        self._last_put_seq: dict[int, int | None] = {}
        self._last_get_seq: dict[int, int | None] = {}
        # Serialises non-blocking queue transfer with its DPOR happens-before
        # publish/consume report so free-threaded consumers never observe an
        # item before the producer's vector clock has been published.
        self._hb_lock = real_lock()

    def _pop_last_put_seq(self, thread_id: int) -> int | None:
        return self._last_put_seq.pop(thread_id, None)

    def _pop_last_get_seq(self, thread_id: int) -> int | None:
        return self._last_get_seq.pop(thread_id, None)

    def _is_empty_for_wait(self) -> bool:
        return self._queue.empty()

    def _is_full_for_wait(self) -> bool:
        return self._queue.full()

    def _pop_item_seq(self, seqs: deque[int | None]) -> int | None:
        return seqs.popleft()

    def _try_get_nowait(self, *, report_empty_probe: bool = False) -> Any:
        with self._hb_lock:
            try:
                item = self._queue.get(block=False)
            except queue.Empty:
                if report_empty_probe:
                    self._report_join("queue_state_read")
                raise
            seqs = self._item_seqs_by_id.get(id(item))
            item_seq = self._pop_item_seq(seqs) if seqs else None
            if seqs is not None and not seqs:
                self._item_seqs_by_id.pop(id(item), None)
            ctx = get_context()
            if ctx is not None:
                self._last_get_seq[ctx[1]] = item_seq
            reported = self._report_join("queue_get")
            if not reported:
                for tid, sched in list(self._engine_blocked_putters.items()):
                    clear = getattr(sched, "clear_engine_block", None)
                    if clear is not None:
                        clear(tid)
        if reported:
            _notify_sync_waiters()
        _note_spin_release(self._object_id)
        return item

    def _try_put_nowait(self, item: Any, *, report_full_probe: bool = False) -> None:
        with self._hb_lock:
            try:
                self._queue.put(item, block=False)
            except queue.Full:
                if report_full_probe:
                    self._report_join("queue_state_read")
                raise
            ctx = get_context()
            if ctx is not None and not _in_dpor_machinery() and get_sync_reporter() is not None:
                self._next_item_seq += 1
                item_seq: int | None = self._next_item_seq
                self._last_put_seq[ctx[1]] = item_seq
            else:
                item_seq = None
            self._item_seqs_by_id.setdefault(id(item), deque()).append(item_seq)
            reported = self._report_join("queue_put")
            if not reported:
                for tid, sched in list(self._engine_blocked_getters.items()):
                    clear = getattr(sched, "clear_engine_block", None)
                    if clear is not None:
                        clear(tid)
        if reported:
            _notify_sync_waiters()
        _note_spin_release(self._object_id)

    def is_set(self) -> bool:
        """Internal event-style probe used by DPOR queue-join reporting."""
        with self._queue.all_tasks_done:
            return self._queue.unfinished_tasks == 0

    def _report_join(self, event: str) -> bool:
        if _in_dpor_machinery() or is_sync_suppressed():
            return False
        reporter = get_sync_reporter()
        if reporter is None:
            return False
        previous = getattr(_scheduler_tls, "_in_dpor_machinery", False)
        _scheduler_tls._in_dpor_machinery = True
        try:
            reporter(event, self._object_id, self)
        finally:
            _scheduler_tls._in_dpor_machinery = previous
        return True

    def get(self, block: bool = True, timeout: float | None = None) -> Any:
        if timeout is not None and math.isnan(timeout):
            timeout = None
        is_probe = not block or (timeout is not None and timeout <= 0)
        try:
            return self._try_get_nowait(report_empty_probe=is_probe)
        except queue.Empty:
            if is_probe:
                raise

        ctx = get_context()
        if ctx is None:
            return self._queue.get(block=True, timeout=timeout)

        scheduler, thread_id = ctx
        before_sync_retry = getattr(scheduler, "before_sync_retry", None)
        after_sync_retry = getattr(scheduler, "after_sync_retry", None)
        if timeout is None and before_sync_retry is not None and get_sync_reporter() is not None:
            # Untimed DPOR path: engine-block until a producer puts an item so
            # real-clock DFS never burns max_branches spinning on an empty queue.
            assert after_sync_retry is not None
            self._engine_blocked_getters[thread_id] = scheduler
            try:
                while True:
                    if scheduler._error:
                        raise SchedulerAbort("scheduler aborted")
                    if scheduler._finished:
                        return self._queue.get(block=True, timeout=1.0)
                    if not before_sync_retry(thread_id):
                        if scheduler._error:
                            raise SchedulerAbort("scheduler aborted")
                        return self._queue.get(block=True, timeout=1.0)
                    try:
                        try:
                            return self._try_get_nowait()
                        except queue.Empty:
                            self._report_join("queue_get_wait")
                            release_nested = getattr(scheduler, "release_nested_turn", None)
                            if release_nested is not None:
                                release_nested(thread_id)
                    finally:
                        after_sync_retry(thread_id)
            finally:
                self._engine_blocked_getters.pop(thread_id, None)

        deadline, clock = _timed_wait_deadline(timeout, scheduler, thread_id, self)
        note_spin = _spin_hook_for_wait(scheduler, timeout, clock)
        try:
            while True:
                if scheduler._error:
                    raise SchedulerAbort("scheduler aborted")
                try:
                    item = self._try_get_nowait()
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                    return item
                except queue.Empty:
                    pass
                if scheduler._finished:
                    if _finish_virtual_timed_wait(scheduler, thread_id, deadline, clock):
                        raise queue.Empty
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                    return self._queue.get(block=True, timeout=1.0)
                if _timed_acquire_expired(deadline, clock):
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                    self._report_join("queue_state_read")
                    raise queue.Empty
                if note_spin is not None:
                    note_spin(thread_id, self._object_id, True)
                    try:
                        item = self._try_get_nowait()
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        return item
                    except queue.Empty:
                        pass
                scheduler.wait_for_turn(thread_id)
        finally:
            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
            if note_spin is not None:
                note_spin(thread_id, self._object_id, False)

    def put(self, item: Any, block: bool = True, timeout: float | None = None) -> None:
        if timeout is not None and math.isnan(timeout):
            timeout = None
        is_probe = not block or (timeout is not None and timeout <= 0)
        try:
            self._try_put_nowait(item, report_full_probe=is_probe)
            return
        except queue.Full:
            if is_probe:
                raise

        ctx = get_context()
        if ctx is None:
            self._queue.put(item, block=True, timeout=timeout)
            return

        scheduler, thread_id = ctx
        before_sync_retry = getattr(scheduler, "before_sync_retry", None)
        after_sync_retry = getattr(scheduler, "after_sync_retry", None)
        if timeout is None and before_sync_retry is not None and get_sync_reporter() is not None:
            # Untimed DPOR path: engine-block until a consumer frees a slot.
            assert after_sync_retry is not None
            self._engine_blocked_putters[thread_id] = scheduler
            try:
                while True:
                    if scheduler._error:
                        raise SchedulerAbort("scheduler aborted")
                    if scheduler._finished:
                        self._queue.put(item, block=True, timeout=1.0)
                        return
                    if not before_sync_retry(thread_id):
                        if scheduler._error:
                            raise SchedulerAbort("scheduler aborted")
                        self._queue.put(item, block=True, timeout=1.0)
                        return
                    try:
                        try:
                            self._try_put_nowait(item)
                            return
                        except queue.Full:
                            self._report_join("queue_put_wait")
                            release_nested = getattr(scheduler, "release_nested_turn", None)
                            if release_nested is not None:
                                release_nested(thread_id)
                    finally:
                        after_sync_retry(thread_id)
            finally:
                self._engine_blocked_putters.pop(thread_id, None)

        deadline, clock = _timed_wait_deadline(timeout, scheduler, thread_id, self)
        note_spin = _spin_hook_for_wait(scheduler, timeout, clock)
        try:
            while True:
                if scheduler._error:
                    raise SchedulerAbort("scheduler aborted")
                try:
                    self._try_put_nowait(item)
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                    return
                except queue.Full:
                    pass
                if scheduler._finished:
                    if _finish_virtual_timed_wait(scheduler, thread_id, deadline, clock):
                        raise queue.Full
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                    self._queue.put(item, block=True, timeout=1.0)
                    _note_spin_release(self._object_id)
                    return
                if _timed_acquire_expired(deadline, clock):
                    _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=True)
                    self._report_join("queue_state_read")
                    raise queue.Full
                if note_spin is not None:
                    note_spin(thread_id, self._object_id, True)
                    try:
                        self._try_put_nowait(item)
                        _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
                        return
                    except queue.Full:
                        pass
                scheduler.wait_for_turn(thread_id)
        finally:
            _timed_acquire_cleanup(scheduler, thread_id, clock, gave_up=False)
            if note_spin is not None:
                note_spin(thread_id, self._object_id, False)

    def qsize(self) -> int:
        self._report_join("queue_state_read")
        return self._queue.qsize()

    def empty(self) -> bool:
        self._report_join("queue_state_read")
        return self._queue.empty()

    def full(self) -> bool:
        self._report_join("queue_state_read")
        return self._queue.full()

    def get_nowait(self) -> Any:
        return self._try_get_nowait(report_empty_probe=True)

    def put_nowait(self, item: Any) -> None:
        self._try_put_nowait(item, report_full_probe=True)

    def task_done(self) -> None:
        self._queue.task_done()
        if self.is_set():
            if not self._report_join("event_set"):
                for thread_id, scheduler in list(self._engine_blocked_joiners.items()):
                    clear = getattr(scheduler, "clear_engine_block", None)
                    if clear is not None:
                        clear(thread_id)
        _note_spin_release(self._object_id)

    def join(self) -> None:
        ctx = get_context()
        if ctx is None:
            self._queue.join()
            return

        scheduler, thread_id = ctx
        before_sync_retry = getattr(scheduler, "before_sync_retry", None)
        after_sync_retry = getattr(scheduler, "after_sync_retry", None)
        if before_sync_retry is not None and get_sync_reporter() is not None:
            assert after_sync_retry is not None
            self._engine_blocked_joiners[thread_id] = scheduler
            try:
                while True:
                    if scheduler._error:
                        raise SchedulerAbort("scheduler aborted")
                    if scheduler._finished:
                        self._queue.join()
                        return
                    if not before_sync_retry(thread_id):
                        if scheduler._error:
                            raise SchedulerAbort("scheduler aborted")
                        self._queue.join()
                        return
                    try:
                        if self.is_set():
                            self._report_join("event_wake")
                            return
                        self._report_join("event_wait")
                        release_nested = getattr(scheduler, "release_nested_turn", None)
                        if release_nested is not None:
                            release_nested(thread_id)
                    finally:
                        after_sync_retry(thread_id)
            finally:
                self._engine_blocked_joiners.pop(thread_id, None)

        # Random/marker schedulers have no engine-blocking sync protocol; keep
        # their existing cooperative spin-yield behavior.
        note_spin = _spin_hook_for_wait(scheduler, None, None)
        try:
            while True:
                if scheduler._error:
                    raise SchedulerAbort("scheduler aborted")
                with self._queue.all_tasks_done:
                    if self._queue.unfinished_tasks == 0:
                        return
                if scheduler._finished:
                    # Scheduling is over, so let any already-running consumer
                    # finish through the queue's native condition protocol.
                    self._queue.join()
                    return
                if note_spin is not None:
                    note_spin(thread_id, self._object_id, True)
                    with self._queue.all_tasks_done:
                        if self._queue.unfinished_tasks == 0:
                            return
                scheduler.wait_for_turn(thread_id)
        finally:
            if note_spin is not None:
                note_spin(thread_id, self._object_id, False)


class CooperativeLifoQueue(CooperativeQueue):
    """LifoQueue variant of the cooperative queue."""

    _queue_factory = staticmethod(make_real_lifo_queue)

    def _pop_item_seq(self, seqs: deque[int | None]) -> int | None:
        return seqs.pop()


class CooperativePriorityQueue(CooperativeQueue):
    """PriorityQueue variant of the cooperative queue."""

    _queue_factory = staticmethod(make_real_priority_queue)


# ---------------------------------------------------------------------------
# Monkey-patching helpers
# ---------------------------------------------------------------------------

_patched = False
# Reference count protects against concurrent patch/unpatch from
# parallel test runners (e.g. pytest-xdist in-process parallelism).
_patch_count = 0
_patch_count_lock = real_lock()


def is_patched() -> bool:
    """Return True if cooperative lock patching is currently active."""
    return _patched


def patch_locks() -> None:
    """Replace threading and queue primitives with cooperative versions.

    Safe to call from multiple concurrent test runners: uses reference
    counting so the first call patches and subsequent calls increment
    the count.  ``unpatch_locks()`` only restores the originals when
    the count drops to zero.
    """
    # Pre-import modules that grab threading.Lock at module level so their
    # internal lock objects are created with the real C-level lock before we
    # monkey-patch threading.Lock with a cooperative version.
    import concurrent.futures.thread  # noqa: F401

    global _patched, _patch_count  # noqa: PLW0603
    with _patch_count_lock:
        _patch_count += 1
        if _patch_count > 1:
            return  # Already patched by another runner
        threading.Lock = CooperativeLock  # type: ignore[assignment]
        threading.RLock = CooperativeRLock  # type: ignore[assignment]
        threading.Semaphore = CooperativeSemaphore  # type: ignore[assignment]
        threading.BoundedSemaphore = CooperativeBoundedSemaphore  # type: ignore[assignment]
        threading.Event = CooperativeEvent  # type: ignore[assignment]
        threading.Condition = CooperativeCondition  # type: ignore[assignment]
        queue.Queue = CooperativeQueue  # type: ignore[assignment]
        queue.LifoQueue = CooperativeLifoQueue  # type: ignore[assignment]
        queue.PriorityQueue = CooperativePriorityQueue  # type: ignore[assignment]
        _patched = True


def unpatch_locks() -> None:
    """Restore the original threading and queue primitives.

    Only actually restores when all paired ``patch_locks()`` calls
    have been balanced by ``unpatch_locks()`` calls.
    """
    global _patched, _patch_count  # noqa: PLW0603
    with _patch_count_lock:
        if _patch_count <= 0:
            return  # Not patched — nothing to do
        _patch_count -= 1
        if _patch_count > 0:
            return  # Still in use by another runner
        threading.Lock = real_lock  # type: ignore[assignment]
        threading.RLock = real_rlock  # type: ignore[assignment]
        threading.Semaphore = real_semaphore  # type: ignore[assignment]
        threading.BoundedSemaphore = real_bounded_semaphore  # type: ignore[assignment]
        threading.Event = real_event  # type: ignore[assignment]
        threading.Condition = real_condition  # type: ignore[assignment]
        queue.Queue = real_queue  # type: ignore[assignment]
        queue.LifoQueue = real_lifo_queue  # type: ignore[assignment]
        queue.PriorityQueue = real_priority_queue  # type: ignore[assignment]
        _patched = False


# ---------------------------------------------------------------------------
# Sleep patching
# ---------------------------------------------------------------------------

_real_time_sleep = time.sleep
_saved_time_sleep = _real_time_sleep
_sleep_patch_count = 0
_sleep_patch_lock = real_lock()
_sleep_patch_owners: dict[int, int] = {}


def _cooperative_sleep(seconds: float) -> None:
    """Replacement for ``time.sleep`` during exploration.

    Without a virtual clock this is a no-op scheduling point: if a
    cooperative scheduler context is active, yields a turn so other threads
    can run.  The actual delay is skipped entirely — sleeping during
    interleaving exploration would make execution extremely slow.

    When the scheduler owns a :class:`~frontrun._virtual_clock.VirtualClock`,
    a positive sleep becomes a *timed block*: the thread registers a virtual
    deadline and blocks until the scheduler advances the clock to it.
    ``time.sleep(0)`` stays a pure yield, matching real Python semantics.
    """
    # Preserve time.sleep's input contract before any virtual/no-delay branch.
    # Calling the pristine function only for invalid values gives us CPython's
    # platform-specific exception types/messages without ever blocking here.
    if seconds < 0 or not math.isfinite(seconds):
        return _real_time_sleep(seconds)

    ctx = get_context()
    if ctx is None:
        # No scheduler turn (e.g. setup()/invariant under clock_scope): if a
        # virtual clock is active for this thread/context, age it by the sleep
        # so TTL-aging setup code isn't frozen.  The driver thread is the only
        # clock user at that moment, so advancing here stays deterministic.
        # An unrelated caller has no virtual clock: retain the behavior that
        # surrounded the outermost frontrun patch scope.
        clock = _active_virtual_clock()
        if clock is None:
            # A direct low-level patch_sleep() owner retains the historical
            # cooperative/no-delay contract. The process-wide shim can also be
            # observed by unrelated background threads; those must keep the
            # surrounding real/third-party sleep behavior.
            with _sleep_patch_lock:
                owned_here = _sleep_patch_owners.get(threading.get_ident(), 0) > 0
                sleep = _saved_time_sleep if _sleep_patch_count > 0 else _real_time_sleep
            if not owned_here:
                sleep(seconds)
        elif seconds > 0:
            clock.advance_to(clock.now() + seconds)
        return
    scheduler, thread_id = ctx
    clock = getattr(scheduler, "virtual_clock", None)
    sleep_until = getattr(scheduler, "sleep_until", None)
    if clock is not None and sleep_until is not None and seconds > 0:
        # Relative form: the scheduler computes now+seconds under its
        # serialising lock (see sleep_until), closing the concurrent-advance
        # window between a caller-side now() read and the registration.
        sleep_until(thread_id, duration=seconds)
        return
    scheduler.wait_for_turn(thread_id)


def patch_sleep() -> None:
    """Replace ``time.sleep`` with the cooperative scheduler hook.

    Reference-counted like :func:`patch_locks` so multiple concurrent
    callers are safe.
    """
    global _saved_time_sleep, _sleep_patch_count  # noqa: PLW0603
    with _sleep_patch_lock:
        _sleep_patch_count += 1
        owner = threading.get_ident()
        _sleep_patch_owners[owner] = _sleep_patch_owners.get(owner, 0) + 1
        if _sleep_patch_count > 1:
            return
        _saved_time_sleep = time.sleep
        time.sleep = _cooperative_sleep  # type: ignore[assignment]


def unpatch_sleep() -> None:
    """Restore the original ``time.sleep``.

    Only restores when all paired ``patch_sleep()`` calls have been
    balanced.
    """
    global _sleep_patch_count  # noqa: PLW0603
    with _sleep_patch_lock:
        if _sleep_patch_count <= 0:
            return
        _sleep_patch_count -= 1
        owner = threading.get_ident()
        owner_count = _sleep_patch_owners.get(owner, 0)
        if owner_count <= 1:
            _sleep_patch_owners.pop(owner, None)
        else:
            _sleep_patch_owners[owner] = owner_count - 1
        if _sleep_patch_count > 0:
            return
        time.sleep = _saved_time_sleep  # type: ignore[assignment]
