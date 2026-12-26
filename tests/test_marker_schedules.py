"""Tests for property-based marker schedule generation.

Tests marker_schedule_strategy (Hypothesis strategy for generating valid
marker-level schedules) and explore_marker_interleavings (exhaustive or
random exploration of all marker-level interleavings).
"""

import threading
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from frontrun.common import Schedule
from frontrun.trace_markers import (
    TraceExecutor,
    all_marker_schedules,
    explore_marker_interleavings,
    marker_schedule_strategy,
)

# ---------------------------------------------------------------------------
# Test subject: classic lost-update race
# ---------------------------------------------------------------------------


class BankAccount:
    def __init__(self, balance: int = 0):
        self.balance = balance

    def transfer(self, amount: int) -> None:
        current = self.balance  # frontrun: read_balance
        new_balance = current + amount
        self.balance = new_balance  # frontrun: write_balance


# ---------------------------------------------------------------------------
# marker_schedule_strategy — Hypothesis strategy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "threads",
    [
        {"t1": ["read", "write"], "t2": ["read", "write"]},
        {"t1": ["a", "b", "c"], "t2": ["x", "y"]},
        {"t1": ["a", "b"], "t2": ["x", "y", "z"]},
        {"t1": ["a"], "t2": ["b"], "t3": ["c"]},
    ],
)
@given(data=st.data())
@settings(max_examples=100)
def test_marker_schedule_strategy_preserves_all_markers_in_thread_order(threads, data):
    schedule = data.draw(marker_schedule_strategy(threads=threads))
    assert isinstance(schedule, Schedule)
    assert len(schedule.steps) == sum(map(len, threads.values()))
    assert {step.execution_name for step in schedule.steps} == set(threads)
    for name, markers in threads.items():
        assert [step.marker_name for step in schedule.steps if step.execution_name == name] == markers


# ---------------------------------------------------------------------------
# all_marker_schedules — exhaustive enumeration
# ---------------------------------------------------------------------------


class TestAllMarkerSchedules:
    """all_marker_schedules enumerates all valid interleavings."""

    def test_two_threads_two_markers_each(self):
        """C(4,2) = 6 valid interleavings for 2 threads with 2 markers each."""
        schedules = all_marker_schedules(
            threads={"t1": ["a", "b"], "t2": ["x", "y"]},
        )
        assert len(schedules) == 6
        # All should be distinct
        as_tuples = {tuple((s.execution_name, s.marker_name) for s in sched.steps) for sched in schedules}
        assert len(as_tuples) == 6

    def test_preserves_order(self):
        """Every enumerated schedule preserves per-thread marker order."""
        schedules = all_marker_schedules(
            threads={"t1": ["a", "b", "c"], "t2": ["x", "y"]},
        )
        for sched in schedules:
            t1 = [s.marker_name for s in sched.steps if s.execution_name == "t1"]
            t2 = [s.marker_name for s in sched.steps if s.execution_name == "t2"]
            assert t1 == ["a", "b", "c"]
            assert t2 == ["x", "y"]

    def test_single_thread(self):
        """Single thread = exactly one schedule."""
        schedules = all_marker_schedules(threads={"t1": ["a", "b", "c"]})
        assert len(schedules) == 1
        markers = [s.marker_name for s in schedules[0].steps]
        assert markers == ["a", "b", "c"]

    def test_three_threads(self):
        """Three threads with 1 marker each = 3! = 6 interleavings."""
        schedules = all_marker_schedules(
            threads={"t1": ["a"], "t2": ["b"], "t3": ["c"]},
        )
        assert len(schedules) == 6

    def test_three_threads_mixed_lengths(self):
        """Three threads: C(5,2)*C(3,1) = 10*3 = 30 for [2,2,1]."""
        schedules = all_marker_schedules(
            threads={"t1": ["a", "b"], "t2": ["x", "y"], "t3": ["z"]},
        )
        # Total = 5! / (2! * 2! * 1!) = 30
        assert len(schedules) == 30

    def test_returns_schedule_objects(self):
        """Returns list of Schedule instances."""
        schedules = all_marker_schedules(threads={"t1": ["a"], "t2": ["b"]})
        assert all(isinstance(s, Schedule) for s in schedules)


# ---------------------------------------------------------------------------
# explore_marker_interleavings — run schedules against real code
# ---------------------------------------------------------------------------


class TestExploreMarkerInterleavings:
    """explore_marker_interleavings runs marker-level schedules against real code."""

    def test_finds_lost_update_bug(self):
        """Exhaustive marker exploration finds the lost-update race."""
        result = explore_marker_interleavings(
            setup=lambda: BankAccount(balance=100),
            threads={
                "thread1": (lambda s: s.transfer(50), ["read_balance", "write_balance"]),
                "thread2": (lambda s: s.transfer(50), ["read_balance", "write_balance"]),
            },
            invariant=lambda s: s.balance == 200,
        )
        assert result.property_holds is False
        assert result.num_explored > 0
        # The counterexample should be a Schedule
        assert result.counterexample is not None

    def test_correct_code_passes(self):
        """Code that is correct under all interleavings passes.

        Appending to independent lists is safe regardless of interleaving.
        """

        class IndependentWork:
            def __init__(self):
                self.log_a: list[str] = []
                self.log_b: list[str] = []

            def work_a(self) -> None:
                self.log_a.append("start")  # frontrun: step1
                self.log_a.append("end")  # frontrun: step2

            def work_b(self) -> None:
                self.log_b.append("start")  # frontrun: step1
                self.log_b.append("end")  # frontrun: step2

        result = explore_marker_interleavings(
            setup=IndependentWork,
            threads={
                "t1": (lambda s: s.work_a(), ["step1", "step2"]),
                "t2": (lambda s: s.work_b(), ["step1", "step2"]),
            },
            invariant=lambda s: s.log_a == ["start", "end"] and s.log_b == ["start", "end"],
        )
        assert result.property_holds
        assert result.num_explored == 6  # C(4,2) = 6

    def test_exhaustive_explores_all(self):
        """Exhaustive mode explores all valid interleavings."""
        explored_schedules: list[Schedule] = []

        class State:
            def __init__(self):
                self.log: list[str] = []

            def worker(self, name: str) -> None:
                self.log.append(f"{name}_a")  # frontrun: step_a
                self.log.append(f"{name}_b")  # frontrun: step_b

        def capture_invariant(s: State) -> bool:
            explored_schedules.append(s.log[:])  # type: ignore[arg-type]
            return True

        result = explore_marker_interleavings(
            setup=State,
            threads={
                "t1": (lambda s: s.worker("t1"), ["step_a", "step_b"]),
                "t2": (lambda s: s.worker("t2"), ["step_a", "step_b"]),
            },
            invariant=capture_invariant,
        )
        assert result.property_holds
        assert result.num_explored == 6  # C(4,2) = 6

    def test_stops_on_first_failure(self):
        """By default, stops after finding the first failure."""
        call_count = 0

        class Counter:
            def __init__(self):
                self.value = 0

            def inc(self):
                nonlocal call_count
                call_count += 1
                temp = self.value  # frontrun: read
                self.value = temp + 1  # frontrun: write

        result = explore_marker_interleavings(
            setup=Counter,
            threads={
                "t1": (lambda s: s.inc(), ["read", "write"]),
                "t2": (lambda s: s.inc(), ["read", "write"]),
            },
            invariant=lambda s: s.value == 2,
        )
        assert result.property_holds is False
        assert "property_holds=False" in repr(result)
        # Should have stopped before exploring all 6
        assert result.num_explored < 6

    def test_counterexample_is_reproducible(self):
        """The counterexample schedule can be replayed to reproduce the bug."""
        result = explore_marker_interleavings(
            setup=lambda: BankAccount(balance=100),
            threads={
                "thread1": (lambda s: s.transfer(50), ["read_balance", "write_balance"]),
                "thread2": (lambda s: s.transfer(50), ["read_balance", "write_balance"]),
            },
            invariant=lambda s: s.balance == 200,
        )
        assert result.counterexample is not None

        # Replay the counterexample
        account = BankAccount(balance=100)
        executor = TraceExecutor(result.counterexample)
        executor.run({"thread1": lambda: account.transfer(50), "thread2": lambda: account.transfer(50)}, timeout=5.0)
        # The counterexample should reproduce the invariant violation
        assert account.balance != 200

    def test_thread_error_not_silently_swallowed(self):
        """Thread exceptions should be reported, not silently skipped.

        Regression: except (TimeoutError, Exception) swallowed ALL exceptions,
        including real user-code bugs like AttributeError or ValueError, causing
        explore_marker_interleavings to report property_holds=True even when
        threads crash on every schedule.
        """

        class BuggyState:
            def __init__(self):
                self.value: int | None = None

            def writer(self) -> None:
                self.value = 42  # frontrun: write

            def reader(self) -> None:
                # This will always raise AttributeError when value is None
                _ = self.value.bit_length()  # frontrun: read  # type: ignore[union-attr]

        # The reader crashes on some interleavings (when it runs before writer).
        # This should NOT be silently swallowed — it should be reported as
        # a failure (property_holds=False) or re-raised, not hidden.
        result = explore_marker_interleavings(
            setup=BuggyState,
            threads={
                "writer": (lambda s: s.writer(), ["write"]),
                "reader": (lambda s: s.reader(), ["read"]),
            },
            invariant=lambda s: s.value == 42,
        )
        # When reader runs before writer, it crashes with AttributeError.
        # The current buggy code swallows this and reports property_holds=True.
        # The fix should surface it as a failure.
        assert result.property_holds is False, "Thread crashes should be reported as failures, not silently swallowed"


class TestExploreMarkerInterleavingsAssertionError:
    """explore_marker_interleavings should treat AssertionError from invariant as failure."""

    def test_assertion_error_in_invariant_is_failure(self):
        class Counter:
            def __init__(self):
                self.value = 0

            def increment(self):
                current = self.value  # frontrun: read
                self.value = current + 1  # frontrun: write

        def invariant(state):
            assert state.value == 2, f"Expected 2, got {state.value}"
            return True

        result = explore_marker_interleavings(
            setup=Counter,
            threads={
                "t1": (lambda s: s.increment(), ["read", "write"]),
                "t2": (lambda s: s.increment(), ["read", "write"]),
            },
            invariant=invariant,
        )
        assert result.property_holds is False, (
            "explore_marker_interleavings should catch AssertionError from invariant "
            "and report property_holds=False, not let it propagate as a crash"
        )
        assert result.explanation is not None, "assertion message should be preserved in explanation"
        assert "Expected 2" in result.explanation

    def test_multi_failure_explanation_preserved(self):
        """stop_on_first=False should still set explanation from the first failure.

        The variable ``first_explanation`` is computed on the first invariant
        violation, but the final InterleavingResult at the end of the function
        (when stop_on_first=False) does not include it — explanation is always
        None when there are multiple failures.
        """

        class State:
            def __init__(self):
                self.value = 0

            def increment(self):
                temp = self.value  # frontrun: read
                self.value = temp + 1  # frontrun: write

        def invariant(s):
            assert s.value == 2, "Expected 2"
            return True

        result = explore_marker_interleavings(
            setup=State,
            threads={
                "t1": (lambda s: s.increment(), ["read", "write"]),
                "t2": (lambda s: s.increment(), ["read", "write"]),
            },
            invariant=invariant,
            stop_on_first=False,
        )
        assert result.property_holds is False
        assert result.explanation is not None, (
            "explanation should be set from the first failure even with stop_on_first=False"
        )

    def test_thread_exception_detail_in_explanation(self):
        class Boom:
            def go(self) -> None:
                _ = 1  # frontrun: step
                raise ValueError("kaboom")

        result = explore_marker_interleavings(
            setup=Boom,
            threads={"t1": (lambda s: s.go(), ["step"])},
            invariant=lambda s: True,
        )
        assert result.property_holds is False
        assert result.counterexample is not None
        assert result.explanation == "ValueError: kaboom"

    def test_exception_first_then_invariant_explanation_matches_counterexample(self):

        class State:
            def __init__(self) -> None:
                self.value = 0

            def crasher(self) -> None:
                _ = 1  # frontrun: c
                if self.value == 0:
                    raise ValueError("worker crashed")

            def increment(self) -> None:
                temp = self.value  # frontrun: read
                self.value = temp + 1  # frontrun: write

        def invariant(s: State) -> bool:
            assert s.value == 2, "Expected 2"
            return True

        result = explore_marker_interleavings(
            setup=State,
            threads={
                "t1": (lambda s: s.crasher(), ["c"]),
                "t2": (lambda s: s.increment(), ["read", "write"]),
            },
            invariant=invariant,
            stop_on_first=False,
        )
        assert result.property_holds is False
        assert result.explanation == "ValueError: worker crashed"
        assert result.failures is not None
        assert len(result.failures) == 3


class TestExploreMarkerInterleavingsFailClosed:
    """Deferred worker bodies must fail closed instead of certifying vacuously."""

    def test_generator_returning_worker_fails_closed(self):
        """A worker whose body is deferred inside a generator must not certify a pass.

        The generator body would violate the invariant if it ever ran; silently
        discarding it previously produced a vacuous property_holds=True.
        """

        class State:
            def __init__(self) -> None:
                self.value = 0

            def bump(self) -> None:
                self.value += 1  # frontrun: bump

        def gen_worker(s: State):
            def _body():
                s.value += 100
                yield

            return _body()

        result = explore_marker_interleavings(
            setup=State,
            threads={
                "gen": (gen_worker, []),
                "bump": (lambda s: s.bump(), ["bump"]),
            },
            invariant=lambda s: s.value == 1,
        )
        assert result.property_holds is False
        assert "deferred body was not executed" in (result.explanation or "")

    def test_async_worker_in_sync_explorer_fails_closed(self):
        """An async-def worker passed to the sync marker explorer must not certify a pass."""

        class State:
            def __init__(self) -> None:
                self.value = 0

            def bump(self) -> None:
                self.value += 1  # frontrun: bump

        async def async_worker(s: State) -> None:
            s.value += 100

        result = explore_marker_interleavings(
            setup=State,
            threads={
                "async": (async_worker, []),
                "bump": (lambda s: s.bump(), ["bump"]),
            },
            invariant=lambda s: s.value == 1,
        )
        assert result.property_holds is False
        assert "deferred body was not executed" in (result.explanation or "")


def _make_completed_coordinator(num_steps: int = 1) -> Any:
    from frontrun._marker_coordination import ThreadCoordinator
    from frontrun.common import Schedule, Step

    schedule = Schedule([Step(execution_name=f"t{i}", marker_name="m") for i in range(num_steps)])
    coord = ThreadCoordinator(schedule)
    coord.current_step = num_steps
    coord.completed = True
    return coord


def test_finalize_marker_executor_run_no_op_when_clean() -> None:
    from frontrun._marker_coordination import finalize_marker_executor_run

    coord = _make_completed_coordinator(num_steps=2)
    # Should not raise: no threads alive, no errors, schedule completed.
    finalize_marker_executor_run(
        threads=[],
        timeout=None,
        task_errors={},
        coordinator=coord,
        timeout_message=lambda alive: "unused",
    )


def test_finalize_marker_executor_run_raises_for_alive_threads() -> None:
    from frontrun._marker_coordination import finalize_marker_executor_run

    coord = _make_completed_coordinator()
    blocker = threading.Event()
    thread = threading.Thread(target=blocker.wait, name="stuck", daemon=True)
    thread.start()
    try:
        with pytest.raises(TimeoutError, match="custom-timeout-message: stuck"):
            finalize_marker_executor_run(
                threads=[thread],
                timeout=0.05,
                task_errors={},
                coordinator=coord,
                timeout_message=lambda alive: "custom-timeout-message: " + ", ".join(t.name for t in alive),
            )
    finally:
        blocker.set()
        thread.join(timeout=1.0)


def test_finalize_marker_executor_run_reraises_first_task_error() -> None:
    from frontrun._marker_coordination import finalize_marker_executor_run

    coord = _make_completed_coordinator()
    err1 = RuntimeError("first")
    err2 = RuntimeError("second")
    with pytest.raises(RuntimeError, match="first"):
        finalize_marker_executor_run(
            threads=[],
            timeout=None,
            task_errors={"a": err1, "b": err2},
            coordinator=coord,
            timeout_message=lambda alive: "unused",
        )


def test_finalize_marker_executor_run_detects_partial_schedule() -> None:
    from frontrun._marker_coordination import ThreadCoordinator, finalize_marker_executor_run
    from frontrun.common import Schedule, Step

    schedule = Schedule(
        [
            Step(execution_name="t1", marker_name="m1"),
            Step(execution_name="t2", marker_name="never_reached"),
        ]
    )
    coord = ThreadCoordinator(schedule)
    coord.current_step = 1  # one step consumed, second never reached
    coord.completed = False

    with pytest.raises(TimeoutError, match="Schedule incomplete.*never_reached"):
        finalize_marker_executor_run(
            threads=[],
            timeout=None,
            task_errors={},
            coordinator=coord,
            timeout_message=lambda alive: "unused",
        )


def test_trace_executor_task_errors_annotation_accepts_baseexceptions() -> None:
    from typing import get_type_hints

    from frontrun.trace_markers import TraceExecutor

    assert get_type_hints(TraceExecutor.task_errors.fget)["return"] == dict[str, BaseException]  # type: ignore[union-attr]
