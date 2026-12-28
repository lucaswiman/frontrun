"""Third-pass red regression tests for PyO3 DPOR engine boundary contracts (S1.13-S1.15)."""

from __future__ import annotations

import pytest
from frontrun._dpor import PyDporEngine


def test_discard_last_schedule_step_preserves_path_correspondence() -> None:
    """S1.13: discarding a no-op step must roll back path position and branch budget."""
    engine = PyDporEngine(num_threads=2, preemption_bound=None, max_branches=2)
    exec_ = engine.begin_execution()

    # Step 0: schedule T0 then discard it (no-op transition)
    chosen = engine.schedule(exec_)
    assert chosen == 0
    if hasattr(engine, "discard_last_schedule_step"):
        engine.discard_last_schedule_step(exec_, 0)
    else:
        exec_.discard_last_schedule_step(0)

    # Now run two real conflicting steps with max_branches=2.
    # If the discarded step was NOT rolled back from engine.path, the second real
    # step hits max_branches=2 (truncation!) and pending_races has out-of-range path_id.
    t0 = engine.schedule(exec_)
    assert t0 == 0
    engine.report_access(exec_, 0, 42, "write")
    exec_.finish_thread(0)

    t1 = engine.schedule(exec_)
    assert t1 == 1, (
        f"expected T1 to be scheduled within max_branches=2 after discard, got {t1} (truncated={exec_.truncated})"
    )
    engine.report_access(exec_, 1, 42, "write")
    exec_.finish_thread(1)

    assert not exec_.truncated
    assert exec_.schedule_trace == [0, 1]
    races = engine.pending_races()
    assert races == [(0, 1, 1, 42)], f"race path_ids out of sync with schedule_trace: {races}"


def test_explicit_path_id_out_of_bounds_raises() -> None:
    """S1.14: explicit path_id >= path depth must raise ValueError instead of silently corrupting races."""
    engine = PyDporEngine(num_threads=2, preemption_bound=None, max_branches=10)
    exec_ = engine.begin_execution()
    assert engine.schedule(exec_) == 0
    exec_.finish_thread(0)
    assert engine.schedule(exec_) == 1

    with pytest.raises((ValueError, IndexError)):
        engine.report_access_at(exec_, 0, 71, "write", 7)
    with pytest.raises((ValueError, IndexError)):
        engine.report_first_access_at(exec_, 0, 71, "write", 7)
    with pytest.raises((ValueError, IndexError)):
        engine.report_synced_io_access_at(exec_, 0, 71, "write", 7)
    with pytest.raises((ValueError, IndexError)):
        engine.report_io_access_at(exec_, 0, 71, "write", 7)
    with pytest.raises((ValueError, IndexError)):
        engine.report_sync(exec_, 0, "lock_acquire", 99, 7)


def test_second_begin_execution_does_not_inherit_abandoned_state() -> None:
    """S1.15: calling begin_execution() twice before next_execution() must not inherit stale path/races."""
    engine = PyDporEngine(num_threads=2, preemption_bound=None, max_branches=2)
    exec1 = engine.begin_execution()
    assert engine.schedule(exec1) == 0
    engine.report_access(exec1, 0, 10, "write")
    exec1.finish_thread(0)
    assert engine.schedule(exec1) == 1
    engine.report_access(exec1, 1, 10, "write")
    exec1.finish_thread(1)

    # Abandon exec1 without calling next_execution(). Either raise a clear error
    # OR reset engine state cleanly so exec2 starts fresh at path position 0.
    try:
        exec2 = engine.begin_execution()
    except (RuntimeError, ValueError):
        return

    assert engine.pending_races() == [], "abandoned execution's pending races leaked into new execution"
    assert engine.schedule(exec2) == 0, "abandoned execution's path position caused immediate truncation"
    assert not exec2.truncated
