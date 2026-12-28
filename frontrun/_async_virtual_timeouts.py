"""Virtual-clock-aware patches for asyncio timeout / sleep APIs.

Under a virtual clock the async DPOR / random schedulers must turn wall-clock
waits into schedulable virtual deadlines, otherwise ``asyncio.sleep`` /
``asyncio.wait_for`` / ``asyncio.timeout`` would block on real time and the
autojump clock could never advance them.

This module owns the patched replacements:

- ``_cooperative_async_sleep`` — a positive ``asyncio.sleep`` becomes a timed
  block against the scheduler's virtual clock (``asyncio.sleep(0)`` stays a
  pure yield).
- ``_virtual_asyncio_wait_for`` / ``_virtual_timeout_context`` /
  ``_virtual_timeout_at_context`` — the timeout fires when the virtual clock
  reaches the deadline (registered via the scheduler's
  ``add_timeout_deadline``), not when wall time elapses.

The scheduler is reached through ``_scheduler_var`` and its methods via
``getattr`` so the same patches drive both the DPOR and replay schedulers.
"""

from __future__ import annotations

import asyncio
import asyncio.tasks
import asyncio.timeouts
import contextlib
import contextvars
import math
from collections.abc import Awaitable, Callable
from threading import get_ident
from typing import Any

from frontrun import _real_threading as _rt
from frontrun._async_autopause import _in_scheduler_pause, _scheduler_var, _task_id_var
from frontrun._async_cooperative import _real_asyncio_sleep
from frontrun.async_scheduler import _in_frontrun_timer

__all__ = [
    "_VirtualAsyncTimeoutContext",
    "_VirtualAsyncTimeoutToken",
    "_cooperative_async_sleep",
    "_patch_asyncio_sleep",
    "_patch_asyncio_timeouts",
    "_unpatch_asyncio_sleep",
    "_unpatch_asyncio_timeouts",
    "_virtual_asyncio_wait_for",
    "_virtual_timeout_at_context",
    "_virtual_timeout_context",
]

_real_asyncio_wait_for = asyncio.wait_for
_real_asyncio_timeout = asyncio.timeout
_real_asyncio_timeout_at = asyncio.timeout_at
# Whatever was installed when the outermost frontrun patch scope started.
# These may be third-party instrumentation; unmanaged callers delegate to them
# and the final unpatch restores them.  The ``_real_*`` objects above remain the
# pristine internal helpers used by scheduler machinery, where delegating to an
# outer wrapper could recurse back through frontrun.
_saved_asyncio_sleep = _real_asyncio_sleep
_saved_asyncio_tasks_sleep = asyncio.tasks.sleep
_saved_asyncio_wait_for = _real_asyncio_wait_for
_saved_asyncio_tasks_wait_for = asyncio.tasks.wait_for
_saved_asyncio_timeout = _real_asyncio_timeout
_saved_asyncio_timeouts_timeout = asyncio.timeouts.timeout
_saved_asyncio_timeout_at = _real_asyncio_timeout_at
_saved_asyncio_timeouts_timeout_at = asyncio.timeouts.timeout_at
_async_sleep_patch_count = 0
_async_timeout_patch_count = 0
_async_patch_lock = _rt.lock()


def _scheduler_for_current_thread() -> Any:
    """The active scheduler, or ``None`` when it belongs to another thread's loop.

    On the free-threaded build (3.14t) ``threading.Thread`` starts with a copy
    of the caller's context, so a thread spawned by explored code inherits
    ``_scheduler_var``.  ``asyncio.sleep`` / ``wait_for`` / ``timeout`` running
    in that thread's *own* event loop must not route through the exploration
    scheduler — its condition is bound to the exploration loop, and its engine
    calls would come from a second OS thread (a PyO3 ``&mut self`` data race).
    Mirrors the ``_event_loop_thread_id`` gate in
    ``AsyncDporScheduler._get_task_id``.
    """
    scheduler = _scheduler_var.get()
    if scheduler is None:
        return None
    loop_thread = getattr(scheduler, "_event_loop_thread_id", None)
    if loop_thread is not None and loop_thread != get_ident():
        return None
    return scheduler


class _VirtualAsyncTimeoutToken:
    """Deadline token whose ``fire()`` resolves its future and runs ``on_fire``.

    Registered with the scheduler's ``add_timeout_deadline``; the clock actor
    calls ``fire()`` when the virtual clock reaches the deadline.  ``on_fire``
    carries the primitive-specific side effect (for ``asyncio.timeout`` /
    ``timeout_at`` it cancels the guarded task) instead of shadowing the
    ``fire`` method with a per-instance closure.
    """

    def __init__(self, on_fire: Callable[[], None] | None = None) -> None:
        self.future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.expired = False
        self._on_fire = on_fire

    def __repr__(self) -> str:
        return "<virtual-async-timeout>"

    def fire(self) -> None:
        self.expired = True
        if not self.future.done():
            self.future.set_result(None)
        if self._on_fire is not None:
            self._on_fire()


class _VirtualLoopDeadline(float):
    """Loop-time value carrying its exact virtual deadline through arithmetic."""

    virtual_deadline: float
    clock: object

    def __new__(cls, value: float, virtual_deadline: float, clock: object) -> _VirtualLoopDeadline:
        instance = super().__new__(cls, value)
        instance.virtual_deadline = virtual_deadline
        instance.clock = clock
        return instance

    def __add__(self, other: object) -> Any:
        if isinstance(other, (int, float)):
            delta = float(other)
            return type(self)(float(self) + delta, self.virtual_deadline + delta, self.clock)
        return NotImplemented

    def __radd__(self, other: object) -> Any:
        return self.__add__(other)

    def __sub__(self, other: object) -> Any:
        if isinstance(other, _VirtualLoopDeadline):
            return float(self) - float(other)
        if isinstance(other, (int, float)):
            delta = float(other)
            return type(self)(float(self) - delta, self.virtual_deadline - delta, self.clock)
        return NotImplemented


async def _cooperative_async_sleep(delay: float, result: Any = None) -> Any:  # noqa: ANN401
    """No-delay replacement for ``asyncio.sleep`` during exploration.

    Yields to the event loop (``await asyncio.sleep(0)``) so it remains
    a scheduling point, but skips the actual delay.

    When the active async scheduler owns a virtual clock, a positive sleep
    becomes a *timed block*: the task registers a virtual deadline and
    suspends until the scheduler advances the clock to it.
    ``asyncio.sleep(0)`` stays a pure yield, matching stock semantics.
    """
    scheduler = _scheduler_for_current_thread()
    task_id = _task_id_var.get()
    if scheduler is None or task_id is None:
        # The patch is process-wide, but its scheduling semantics are not:
        # unrelated event loops/tasks retain whatever sleep behavior surrounded
        # the outermost frontrun scope.
        sleep = _saved_asyncio_sleep if _async_sleep_patch_count > 0 else _real_asyncio_sleep
        return await sleep(delay, result)
    if math.isnan(delay):
        raise ValueError("Invalid delay: NaN (not a number)")
    if delay and delay > 0:
        clock = scheduler.virtual_clock
        sleep_until = getattr(scheduler, "sleep_until", None)
        if clock is not None and sleep_until is not None:
            # Relative form: sleep_until computes now+delay under the
            # scheduler condition after its fairness yield — a caller-side
            # now() read would go stale during that loop pass.
            await sleep_until(task_id, duration=delay)
            return result
    await _real_asyncio_sleep(0)
    return result


def _patch_asyncio_sleep() -> None:
    """Replace ``asyncio.sleep`` with a reference-counted cooperative shim."""
    global _async_sleep_patch_count, _saved_asyncio_sleep, _saved_asyncio_tasks_sleep  # noqa: PLW0603
    with _async_patch_lock:
        _async_sleep_patch_count += 1
        if _async_sleep_patch_count > 1:
            return
        _saved_asyncio_sleep = asyncio.sleep
        _saved_asyncio_tasks_sleep = asyncio.tasks.sleep
        asyncio.sleep = _cooperative_async_sleep  # type: ignore[assignment]
        asyncio.tasks.sleep = _cooperative_async_sleep  # type: ignore[assignment]


def _unpatch_asyncio_sleep() -> None:
    """Restore the surrounding ``asyncio.sleep`` after the final owner exits."""
    global _async_sleep_patch_count  # noqa: PLW0603
    with _async_patch_lock:
        if _async_sleep_patch_count <= 0:
            return
        _async_sleep_patch_count -= 1
        if _async_sleep_patch_count > 0:
            return
        asyncio.sleep = _saved_asyncio_sleep  # type: ignore[assignment]
        asyncio.tasks.sleep = _saved_asyncio_tasks_sleep  # type: ignore[assignment]


def _virtual_timeout_impl(value: float | None, *, at: bool) -> Any:
    """Shared body of ``_virtual_timeout_context`` / ``_virtual_timeout_at_context``.

    *at* selects ``asyncio.timeout_at`` semantics (*value* is an absolute loop
    time) versus ``asyncio.timeout`` (*value* is a relative delay).
    """
    scheduler = _scheduler_for_current_thread()
    task_id = _task_id_var.get()
    clock = scheduler.virtual_clock if scheduler is not None else None
    internal = _in_frontrun_timer.get()
    if internal:
        real = _real_asyncio_timeout_at if at else _real_asyncio_timeout
    else:
        real = _saved_asyncio_timeout_at if at else _saved_asyncio_timeout
    if internal or scheduler is None or task_id is None or clock is None:
        return real(value)
    if value is None:
        return _VirtualAsyncTimeoutContext(scheduler, task_id, None, deadline=None)
    if math.isnan(value):
        raise ValueError("Invalid timeout: NaN (not a number)")
    if at and isinstance(value, _VirtualLoopDeadline) and value.clock is clock:
        # timeout_at(cm.when()): the value carries its exact virtual deadline.
        # Recover it rather than round-tripping through loop.time(), which
        # would smear real wall drift into the virtual deadline (the loop
        # clock stays real while explored code consumes virtual time).
        return _VirtualAsyncTimeoutContext(scheduler, task_id, value, deadline=value.virtual_deadline)
    loop_now = asyncio.get_running_loop().time()
    if at:
        when = value
        remaining = value - loop_now
    else:
        when = loop_now + value
        remaining = value
    deadline = clock.now() + max(0.0, remaining)
    return _VirtualAsyncTimeoutContext(scheduler, task_id, when, deadline=deadline)


def _virtual_timeout_context(delay: float | None) -> Any:
    return _virtual_timeout_impl(delay, at=False)


def _virtual_timeout_at_context(when: float | None) -> Any:
    return _virtual_timeout_impl(when, at=True)


class _VirtualAsyncTimeoutContext:
    def __init__(self, scheduler: Any, task_id: int, when: float | None, *, deadline: float | None) -> None:
        self._scheduler = scheduler
        self._task_id = task_id
        self._initial_when = when
        self._initial_deadline = deadline
        self._when = when
        self._virtual_deadline = deadline
        self._exact_when_virtual: float | None = None
        self._token: _VirtualAsyncTimeoutToken | None = None
        self._task: asyncio.Task[Any] | None = None
        self._cancelling = 0
        self._immediate_handle: asyncio.Handle | None = None
        self._entered = False
        self._exited = False

    async def __aenter__(self) -> _VirtualAsyncTimeoutContext:
        if self._entered:
            raise RuntimeError("Timeout has already been entered")
        self._entered = True
        self._task = asyncio.current_task()
        if self._task is not None:
            self._cancelling = self._task.cancelling()
        self._reschedule(self._initial_when, deadline=self._initial_deadline)
        return self

    def when(self) -> float | None:
        if not self._entered or self._virtual_deadline is None:
            return self._when
        clock = self._scheduler.virtual_clock
        if clock is None:
            return self._when
        if self._exact_when_virtual == clock.now():
            # asyncio.Timeout exposes the exact absolute value just passed to
            # reschedule(). Preserve that precision until virtual time moves;
            # subsequent reads need the current-time projection below.
            assert self._when is not None
            value = float(self._when)
            return _VirtualLoopDeadline(value, self._virtual_deadline, clock)
        # The event loop clock deliberately remains real while explored code
        # consumes virtual time.  Project the remaining virtual duration onto
        # the loop's current coordinate so all documented reschedule forms
        # retain their meaning: cm.when(), cm.when() + delta, and a fresh
        # loop.time() + delta.
        value = asyncio.get_running_loop().time() + (self._virtual_deadline - clock.now())
        return _VirtualLoopDeadline(value, self._virtual_deadline, clock)

    def expired(self) -> bool:
        return self._token.expired if self._token is not None else False

    def _to_virtual_deadline(self, when: float | None) -> float | None:
        if when is None:
            return None
        clock = self._scheduler.virtual_clock
        if clock is None:
            return None
        if isinstance(when, _VirtualLoopDeadline) and when.clock is clock:
            return when.virtual_deadline
        loop_now = asyncio.get_running_loop().time()
        return clock.now() + (when - loop_now)

    def reschedule(self, when: float | None) -> None:
        self._reschedule(when, translate=True)

    def _reschedule(self, when: float | None, *, deadline: float | None = None, translate: bool = False) -> None:
        if not self._entered:
            raise RuntimeError("Timeout has not been entered")
        if self._exited:
            raise RuntimeError("Timeout has already exited")
        if self.expired():
            raise RuntimeError("Timeout has already expired")
        if self._immediate_handle is not None:
            self._immediate_handle.cancel()
            self._immediate_handle = None
        if self._token is not None:
            self._scheduler.remove_timeout_deadline(self._task_id, self._token)
        self._token = None
        self._when = when
        if translate:
            deadline = self._to_virtual_deadline(when)
        self._virtual_deadline = deadline
        clock = self._scheduler.virtual_clock
        self._exact_when_virtual = clock.now() if translate and deadline is not None and clock is not None else None
        if deadline is None or self._task is None:
            return

        def _on_fire() -> None:
            if self._task is not None and not self._task.done():
                self._task.cancel()

        token = _VirtualAsyncTimeoutToken(on_fire=_on_fire)
        self._token = token
        # Register even immediate (<= now) deadlines so _in_virtual_timed_wait
        # remains True until the immediate callback fires or the context exits.
        self._scheduler.add_timeout_deadline(self._task_id, deadline, token)
        clock = self._scheduler.virtual_clock
        if clock is not None and deadline <= clock.now():

            def _fire_immediate() -> None:
                self._scheduler.remove_timeout_deadline(self._task_id, token)
                if not token.expired:
                    token.fire()

            self._immediate_handle = asyncio.get_running_loop().call_soon(_fire_immediate)
            return

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        try:
            token = self._token
            expired = bool(token is not None and token.expired)
            if self._immediate_handle is not None:
                self._immediate_handle.cancel()
                self._immediate_handle = None
            if token is not None:
                self._scheduler.remove_timeout_deadline(self._task_id, token)
            if expired:
                uncancel = getattr(self._task, "uncancel", None)
                remaining_cancels = uncancel() if uncancel is not None else self._cancelling
                if self._scheduler._error is None:
                    await self._scheduler.wait_until_scheduled_after_block(self._task_id, "asyncio.timeout")
                # issubclass, not `is`: real asyncio converts CancelledError
                # *subclasses* raised out of the expired block too.
                if (
                    exc_type is not None
                    and issubclass(exc_type, asyncio.CancelledError)
                    and (uncancel is None or remaining_cancels <= self._cancelling)
                ):
                    raise TimeoutError from exc
            return False
        finally:
            self._exited = True


async def _virtual_asyncio_wait_for(fut: Awaitable[Any], timeout: float | None) -> Any:
    scheduler = _scheduler_for_current_thread()
    task_id = _task_id_var.get()
    clock = scheduler.virtual_clock if scheduler is not None else None
    internal = _in_frontrun_timer.get()
    if timeout is None or internal or scheduler is None or task_id is None or clock is None:
        # A scheduler with a virtual clock always provides the timeout-deadline
        # methods, so ``clock is None`` is the only gate needed here.
        wait_for = _real_asyncio_wait_for if internal else _saved_asyncio_wait_for
        return await wait_for(fut, timeout)

    if math.isnan(timeout):
        if asyncio.iscoroutine(fut):
            fut.close()
        raise ValueError("Invalid timeout: NaN (not a number)")

    if asyncio.isfuture(fut) and fut.done():
        return await fut

    if timeout <= 0:
        inner = asyncio.ensure_future(fut)
        if inner.done():
            return await inner
        inner.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await inner
        raise TimeoutError

    inner_awaitable: Awaitable[Any] = fut
    wraps_logical_task = asyncio.iscoroutine(fut)
    saved_inner_ctx: contextvars.Context | None = None
    if wraps_logical_task:
        from frontrun._async_autopause import _AutoPauseCoroutine

        inner_awaitable = _AutoPauseCoroutine(fut, task_id, scheduler)
        saved_inner_ctx = contextvars.copy_context()

        async def _drive_inner() -> Any:
            return await inner_awaitable

        # Pass an explicit Context so Python 3.11 (which lacks Task.get_context)
        # can still elevate _in_scheduler_pause before cancelling inner cleanup.
        inner: asyncio.Future[Any] = asyncio.create_task(_drive_inner(), context=saved_inner_ctx)
    else:
        inner = asyncio.ensure_future(inner_awaitable)
    if inner.done():
        return await inner

    event_blocked = scheduler._event_blocked
    engine_execution = None if wraps_logical_task else getattr(scheduler, "execution", None)
    # A bare-future wait under an engineless scheduler (the random strategy's
    # AwaitScheduler) has no engine bookkeeping to hide the parked task from
    # the schedule, so register it as a timed park: the schedule skips it like
    # a sleeper and the clock advance is what wakes it.  Without this the
    # schedule head stalls on the parked task until the wall-clock watchdog
    # cancels a *different* task mid-suspension (false counterexample).
    parked = engine_execution is None and not wraps_logical_task

    cancelled_for_timeout = False

    def _cancel_inner() -> None:
        nonlocal cancelled_for_timeout
        if inner.done() or cancelled_for_timeout:
            return
        cancelled_for_timeout = True
        if inner is asyncio.current_task():
            _in_scheduler_pause.set(max(_in_scheduler_pause.get(), depth + 1))
        else:
            get_context = getattr(inner, "get_context", None)
            inner_ctx = get_context() if get_context is not None else saved_inner_ctx
            if inner_ctx is not None:
                inner_depth = inner_ctx.run(_in_scheduler_pause.get)
                inner_ctx.run(_in_scheduler_pause.set, max(inner_depth, depth + 1))
        inner.cancel()

    def _on_timeout_fire() -> None:
        # Cancel the guarded inner awaitable immediately when the virtual
        # deadline fires so it cannot run another step or mutate shared state
        # while the waiter is waiting to be rescheduled.
        _cancel_inner()
        if parked:
            scheduler.unpark_timed_wait(task_id)

    token = _VirtualAsyncTimeoutToken(on_fire=_on_timeout_fire)
    scheduler.add_timeout_deadline(task_id, clock.now() + timeout, token)
    if engine_execution is not None and event_blocked is not None:
        event_blocked.add(task_id)
    if engine_execution is not None:
        engine_execution.block_thread(task_id)
    if parked:
        scheduler.park_timed_wait(task_id)
    depth = _in_scheduler_pause.get()
    _in_scheduler_pause.set(depth + 1)
    unblocked = False
    try:
        if engine_execution is not None or parked:
            await scheduler.kick_stalled_schedule(task_id)
        done, _pending = await asyncio.wait({inner, token.future}, return_when=asyncio.FIRST_COMPLETED)
        if engine_execution is not None:
            engine_execution.unblock_thread(task_id)
            unblocked = True
        if engine_execution is not None and event_blocked is not None:
            event_blocked.discard(task_id)
        if engine_execution is not None and scheduler._error is None:
            await scheduler.wait_until_scheduled_after_block(task_id, "virtual wait_for")
        if inner in done and token.future not in done:
            return await inner
        if token.future in done:
            if engine_execution is None and scheduler._error is None:
                await scheduler.wait_until_scheduled_after_block(task_id, "virtual wait_for timeout")
            _cancel_inner()
            try:
                return await inner
            except asyncio.CancelledError as exc:
                raise TimeoutError from exc
        return await inner
    finally:
        try:
            scheduler.remove_timeout_deadline(task_id, token)
            if parked:
                scheduler.unpark_timed_wait(task_id)
            if engine_execution is not None and event_blocked is not None:
                event_blocked.discard(task_id)
            if engine_execution is not None and not unblocked:
                engine_execution.unblock_thread(task_id)
            if not inner.done():
                _cancel_inner()
                with contextlib.suppress(asyncio.CancelledError):
                    await inner
        finally:
            _in_scheduler_pause.set(depth)


def _patch_asyncio_timeouts() -> None:
    global _async_timeout_patch_count  # noqa: PLW0603
    global _saved_asyncio_timeout, _saved_asyncio_timeout_at, _saved_asyncio_wait_for  # noqa: PLW0603
    global _saved_asyncio_tasks_wait_for, _saved_asyncio_timeouts_timeout, _saved_asyncio_timeouts_timeout_at  # noqa: PLW0603
    with _async_patch_lock:
        _async_timeout_patch_count += 1
        if _async_timeout_patch_count > 1:
            return
        _saved_asyncio_wait_for = asyncio.wait_for
        _saved_asyncio_tasks_wait_for = asyncio.tasks.wait_for
        _saved_asyncio_timeout = asyncio.timeout
        _saved_asyncio_timeouts_timeout = asyncio.timeouts.timeout
        _saved_asyncio_timeout_at = asyncio.timeout_at
        _saved_asyncio_timeouts_timeout_at = asyncio.timeouts.timeout_at
        asyncio.wait_for = _virtual_asyncio_wait_for  # type: ignore[assignment]
        asyncio.tasks.wait_for = _virtual_asyncio_wait_for  # type: ignore[assignment]
        asyncio.timeout = _virtual_timeout_context  # type: ignore[assignment]
        asyncio.timeouts.timeout = _virtual_timeout_context  # type: ignore[assignment]
        asyncio.timeout_at = _virtual_timeout_at_context  # type: ignore[assignment]
        asyncio.timeouts.timeout_at = _virtual_timeout_at_context  # type: ignore[assignment]


def _unpatch_asyncio_timeouts() -> None:
    global _async_timeout_patch_count  # noqa: PLW0603
    with _async_patch_lock:
        if _async_timeout_patch_count <= 0:
            return
        _async_timeout_patch_count -= 1
        if _async_timeout_patch_count > 0:
            return
        asyncio.wait_for = _saved_asyncio_wait_for  # type: ignore[assignment]
        asyncio.tasks.wait_for = _saved_asyncio_tasks_wait_for  # type: ignore[assignment]
        asyncio.timeout = _saved_asyncio_timeout  # type: ignore[assignment]
        asyncio.timeouts.timeout = _saved_asyncio_timeouts_timeout  # type: ignore[assignment]
        asyncio.timeout_at = _saved_asyncio_timeout_at  # type: ignore[assignment]
        asyncio.timeouts.timeout_at = _saved_asyncio_timeouts_timeout_at  # type: ignore[assignment]
