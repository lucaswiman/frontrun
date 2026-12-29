"""Shared marker coordination primitives for sync and async trace-marker execution.

This module contains the low-level synchronization classes used by both
:mod:`frontrun.trace_markers` (threads) and :mod:`frontrun.async_trace_markers`
(async tasks running in threads).  Both modules re-export these names so the
historical public API (``from frontrun.trace_markers import MarkerRegistry,
ThreadCoordinator``) continues to work.
"""

from __future__ import annotations

import io
import linecache
import re
import threading
import time
import tokenize
from collections.abc import Callable
from typing import Any

from frontrun._real_threading import condition as real_condition
from frontrun._real_threading import lock as real_lock
from frontrun._threaded_runner import join_threads_with_deadline
from frontrun.common import Schedule

# Docs promise ``# frontrun: <name>``: the name is the whole whitespace-free
# token, not just its leading ``\w+`` run. Truncating (`read-balance` -> `read`)
# made hyphenated schedules stall and let a prefix-colliding sibling marker
# silently consume another step's turn.
MARKER_PATTERN = re.compile(r"#\s*frontrun:\s*(\S+)")


def _validate_schedule_marker_names(schedule: Schedule) -> None:
    """Reject schedule steps whose marker name no comment can ever produce."""
    for step in schedule.steps:
        name = step.marker_name
        if not name or any(ch.isspace() for ch in name):
            raise ValueError(
                f"Step({step.execution_name!r}, {name!r}): marker names are single whitespace-free tokens "
                "(the <name> in '# frontrun: <name>'), so this step could never match a marker"
            )


def finalize_marker_executor_run(
    *,
    threads: list[threading.Thread],
    timeout: float | None,
    task_errors: dict[str, BaseException],
    coordinator: ThreadCoordinator,
    timeout_message: Callable[[list[threading.Thread]], str],
    marker_registry: MarkerRegistry | None = None,
) -> None:
    """Join worker threads and validate post-conditions for a marker-based run.

    Shared between the sync :class:`~frontrun.trace_markers.TraceExecutor`
    and the async :class:`~frontrun.async_trace_markers.AsyncTraceExecutor`
    (which runs each async task inside its own worker thread).

    Raises:
        TimeoutError: If any worker is still alive after ``timeout``,
            using ``timeout_message`` to format the message; or if the
            schedule was partially consumed but not completed.
        BaseException: The first failure found in ``task_errors``.
    """
    if timeout is None:
        # Poll briefly while waiting without a caller timeout so a latched
        # coordinator error (e.g. execution-lock stall while a peer blocks in
        # user code) surfaces promptly instead of hanging forever.
        while True:
            alive = join_threads_with_deadline(threads, 0.05)
            if not alive:
                break
            if coordinator.error is not None:
                raise coordinator.error
    else:
        alive = join_threads_with_deadline(threads, timeout)
    if alive:
        msg = timeout_message(alive)
        coordinator.report_error(TimeoutError(msg))
        join_threads_with_deadline(alive, 0.05)
        raise TimeoutError(msg)

    if task_errors:
        raise next(iter(task_errors.values()))

    # Surface a coordinator-level error (e.g. a schedule stall detected inside
    # wait_for_turn).  The trace function swallows this exception so the worker
    # thread does not crash mid-trace, but the run is NOT valid: the threads ran
    # under an uncontrolled interleaving.  This must be raised — including the
    # step-0 stall case, which the heuristic below (current_step > 0) misses.
    if coordinator.error is not None:
        raise coordinator.error

    # If the schedule wasn't completed, remaining steps are an error. Keep the
    # historical zero-step allowance only when uninspectable dynamic source
    # (e.g. ``exec`` code unavailable to linecache) was scanned.
    all_inspectable = (
        marker_registry._had_inspectable_source and not marker_registry._had_uninspectable_source
        if marker_registry is not None
        else False
    )
    if (
        (coordinator.current_step > 0 or all_inspectable)
        and coordinator.current_step < len(coordinator.schedule.steps)
        and not coordinator.completed
    ):
        remaining = coordinator.schedule.steps[coordinator.current_step :]
        step_strs = [f"Step({s.execution_name!r}, {s.marker_name!r})" for s in remaining]
        raise TimeoutError(f"Schedule incomplete: {len(remaining)} step(s) were never reached: {', '.join(step_strs)}")


class MarkerRegistry:
    """Tracks marker locations in source code for efficient lookup.

    This class scans source files to find lines with frontrun markers and
    maintains a mapping from (filename, line_number) to marker names.
    """

    def __init__(self):
        self._markers: dict[tuple[str, int], str] = {}  # (filename, lineno) -> marker_name
        self._scanned_files: set[str] = set()
        self._had_inspectable_source = False
        self._had_uninspectable_source = False
        self._lock = real_lock()

    def scan_frame(self, frame: Any) -> None:  # type: ignore[name-defined]
        """Scan the source file for the given frame to find all markers.

        Args:
            frame: A Python frame object from the trace function
        """
        filename = frame.f_code.co_filename

        # Fast path: Skip if already scanned (no lock needed)
        if filename in self._scanned_files:
            return

        # Double-checked locking: acquire lock and re-check
        with self._lock:
            # Re-check inside the lock in case another thread finished scanning
            if filename in self._scanned_files:
                return

            # Read all lines from the file and tokenize so that marker-like
            # text is only recognized inside real comments.  A bare regex over
            # raw source would also match ``# frontrun: x`` embedded in a
            # string literal on an executable line, registering a phantom
            # marker that is never in the schedule and stalls the run.
            try:
                # Use linecache to read the file
                linecache.checkcache(filename)
                lines: list[str] = []
                line_num = 1
                while True:
                    line = linecache.getline(filename, line_num)
                    if not line:
                        break
                    lines.append(line)
                    line_num += 1

                if lines:
                    self._had_inspectable_source = True
                else:
                    self._had_uninspectable_source = True
                readline = io.StringIO("".join(lines)).readline
                try:
                    for tok in tokenize.generate_tokens(readline):
                        if tok.type != tokenize.COMMENT:
                            continue
                        match = MARKER_PATTERN.search(tok.string)
                        if match:
                            marker_name = match.group(1)
                            self._markers[(filename, tok.start[0])] = marker_name
                except tokenize.TokenError:
                    # Truncated/incomplete source: keep whatever markers were
                    # tokenized before the error.
                    pass
            except Exception:
                # If we can't read the file, just skip it
                pass

            # Mark as scanned AFTER we've populated all markers
            self._scanned_files.add(filename)

    def get_marker(self, filename: str, lineno: int) -> str | None:
        """Return the marker name for a source location, or None."""
        return self._markers.get((filename, lineno))


class _ConditionLock:
    """Owner-tracked execution mutex sharing a coordinator's condition lock.

    Using a single underlying mutex for both schedule coordination and
    between-marker execution serialization eliminates lock-ordering inversions
    between ``condition`` and ``_execution_lock`` (so stall timeouts and
    ``report_error`` can never deadlock), while still letting
    ``wait_for_turn`` atomically claim execution ownership when advancing
    ``current_step``.
    """

    def __init__(self, condition: Any, coordinator: ThreadCoordinator | None = None) -> None:
        self._condition = condition
        self._coordinator = coordinator
        self._owner: int | None = None

    def acquire(self) -> bool:
        tid = threading.get_ident()
        with self._condition:
            deadline = time.monotonic() + self._coordinator.deadlock_timeout if self._coordinator is not None else None
            while self._owner is not None and self._owner != tid:
                if self._coordinator is not None and self._coordinator.error is not None:
                    raise self._coordinator.error
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        assert self._coordinator is not None
                        if self._coordinator.error is None:
                            self._coordinator.error = TimeoutError(
                                f"Schedule stall: execution lock held for >{self._coordinator.deadlock_timeout}s at step "
                                f"{self._coordinator.current_step}/{len(self._coordinator.schedule.steps)}"
                            )
                        self._condition.notify_all()
                        raise self._coordinator.error
                    self._condition.wait(timeout=remaining)
                else:
                    self._condition.wait()
            if self._coordinator is not None and self._coordinator.error is not None:
                raise self._coordinator.error
            self._owner = tid
            return True

    def release(self) -> None:
        tid = threading.get_ident()
        with self._condition:
            if self._owner != tid:
                raise RuntimeError("cannot release un-acquired lock")
            self._owner = None
            self._condition.notify_all()

    def locked(self) -> bool:
        with self._condition:
            return self._owner is not None


class ThreadCoordinator:
    """Coordinates thread execution according to a schedule.

    This class manages the synchronization between threads, ensuring that
    each thread executes markers in the order specified by the schedule.
    """

    def __init__(self, schedule: Schedule, *, deadlock_timeout: float = 5.0):
        _validate_schedule_marker_names(schedule)
        self.schedule = schedule
        self.deadlock_timeout = deadlock_timeout
        self.current_step = 0
        self.lock = real_lock()
        self.condition = real_condition(self.lock)
        self.condition._frontrun_internal = True  # type: ignore[attr-defined]
        self.completed = False
        self.error: Exception | None = None
        # Execution serialization lock: ensures only one thread runs between
        # markers, replicating GIL-like serialization needed on free-threaded
        # Python where threads truly run in parallel. Shares ``self.condition``
        # to eliminate lock-order inversions with ``wait_for_turn`` / ``report_error``.
        self._execution_lock = _ConditionLock(self.condition, coordinator=self)

    def _acquire_execution_lock_locked(self, tid: int) -> bool:
        """Wait for ``_execution_lock`` while holding ``self.condition``.

        Releases ``self.condition`` while waiting so ``report_error`` and
        sibling threads are never blocked. Returns True if acquired, False if
        an error was latched (or timed out).
        """
        deadline = time.monotonic() + self.deadlock_timeout
        while self._execution_lock._owner is not None and self._execution_lock._owner != tid:
            if self.error is not None:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if self.error is None:
                    self.error = TimeoutError(
                        f"Schedule stall: execution lock held for >{self.deadlock_timeout}s at step "
                        f"{self.current_step}/{len(self.schedule.steps)}"
                    )
                self.condition.notify_all()
                return False
            self.condition.wait(timeout=remaining)
        if self.error is not None:
            return False
        self._execution_lock._owner = tid
        return True

    def wait_for_turn(self, execution_name: str, marker_name: str, *, _reacquire_execution_lock: bool = False):
        """Block until it's this execution unit's turn to execute this marker.

        When *_reacquire_execution_lock* is ``True`` (used by the trace
        executors), ``_execution_lock`` is claimed atomically under the
        condition monitor before notifying peers so other threads cannot race
        ahead before the caller resumes execution. Waiting for the execution
        lock releases the condition via ``condition.wait()``, preventing
        AB-BA deadlocks with ``report_error()`` and stall timeouts.
        The caller must have already released ``_execution_lock`` before
        calling this method.

        Args:
            execution_name: The name of the calling execution unit
            marker_name: The marker that was hit
        """
        tid = threading.get_ident()
        with self.condition:
            while True:
                # Check if we're done or had an error
                if self.error is not None:
                    return
                if self.completed:
                    if _reacquire_execution_lock:
                        self._acquire_execution_lock_locked(tid)
                    return

                # Check if we've exceeded the schedule
                if self.current_step >= len(self.schedule.steps):
                    self.completed = True
                    self.condition.notify_all()
                    if _reacquire_execution_lock:
                        self._acquire_execution_lock_locked(tid)
                    return

                # Get the current expected step
                expected_step = self.schedule.steps[self.current_step]

                # Is it our turn?
                if expected_step.execution_name == execution_name and expected_step.marker_name == marker_name:
                    if _reacquire_execution_lock:
                        if not self._acquire_execution_lock_locked(tid):
                            return
                        # Re-check in case another thread completed/errored while
                        # we waited for _execution_lock to become free.
                        if self.error is not None:
                            self._execution_lock._owner = None
                            self.condition.notify_all()
                            return
                        if self.completed or self.current_step >= len(self.schedule.steps):
                            self.completed = True
                            self.condition.notify_all()
                            return
                    # It's our turn! Advance and notify peers.
                    self.current_step += 1
                    self.condition.notify_all()
                    return

                # Not our turn — wait with a fallback timeout so that
                # incorrect schedules (referencing a marker that no thread
                # ever reaches) get diagnosed promptly instead of blocking
                # until the outer thread.join(timeout) fires.
                if not self.condition.wait(timeout=self.deadlock_timeout):
                    # Re-check terminal conditions before indexing: another
                    # thread may have completed the schedule (advancing
                    # current_step to len(steps)) or reported an error while we
                    # were blocked in wait() (9a).
                    if self.completed or self.error or self.current_step >= len(self.schedule.steps):
                        continue
                    expected = self.schedule.steps[self.current_step]
                    if self.error is None:
                        self.error = TimeoutError(
                            f"Schedule stall: waiting for Step({expected.execution_name!r}, "
                            f"{expected.marker_name!r}) at step {self.current_step}/"
                            f"{len(self.schedule.steps)}, but no thread has reached it"
                        )
                    self.condition.notify_all()
                    return

    def report_error(self, error: Exception):
        """Report an error and wake up all waiting threads (first-wins).

        Args:
            error: The exception that occurred
        """
        with self.condition:
            if self.error is None:
                self.error = error
            self.condition.notify_all()
