"""Test that record_access uses AccessKind::merge semantics for sleep sets.

Bug: path.rs record_access() previously upgraded any two differing AccessKinds
on the same object at one scheduling step to Write, rather than using
AccessKind::merge() which combines Read + WeakRead into Read.

With three threads:
- Thread 0: accesses obj 42 + Write on obj 100
- Thread 1: WeakRead on obj 42
- Thread 2: Write on obj 100

The Write/Write race on obj 100 forces a reversal at step 0 where Thread 0
enters the sleep set while Thread 1 executes WeakRead(42):
- When Thread 0 performed Read + WeakRead on obj 42, AccessKind::merge
  produces Read, which is independent of Thread 1's WeakRead(42) — so
  Thread 0 stays asleep and ``[1, 0, 2]`` is NOT explored (matching a plain
  Read baseline).
- By contrast, when Thread 0 performs a Write on obj 42, WeakRead(42)
  conflicts and wakes Thread 0, exploring ``[1, 0, 2]``. This control check
  proves the test would fail if Read + WeakRead regressed to Write.
"""

from __future__ import annotations

from frontrun._dpor import PyDporEngine


def _explore_with_t0_kinds(t0_obj42_kinds: tuple[str, ...]) -> list[list[int]]:
    engine = PyDporEngine(num_threads=3, preemption_bound=None, max_branches=10000)
    schedules: list[list[int]] = []
    while True:
        execution = engine.begin_execution()
        order: list[int] = []
        while True:
            t = engine.schedule(execution)
            if t is None:
                break
            order.append(t)
            if t == 0:
                for kind in t0_obj42_kinds:
                    engine.report_access(execution, t, 42, kind)
                engine.report_access(execution, t, 100, "write")
            elif t == 1:
                engine.report_access(execution, t, 42, "weak_read")
            elif t == 2:
                engine.report_access(execution, t, 100, "write")
            execution.finish_thread(t)
        schedules.append(order)
        if not engine.next_execution():
            break
    return schedules


def test_record_access_merge_read_weakread() -> None:
    """Read + WeakRead must merge to Read (not Write) for sleep-set independence."""
    read_schedules = _explore_with_t0_kinds(("read",))
    merged_schedules = _explore_with_t0_kinds(("read", "weak_read"))
    write_schedules = _explore_with_t0_kinds(("write",))

    # Control: if record_access upgraded Read+WeakRead to Write, [1, 0, 2] would be explored.
    assert [1, 0, 2] in write_schedules
    assert len(write_schedules) > len(read_schedules)

    # Merged Read+WeakRead must prune identically to Read (keeping Thread 0 asleep).
    assert merged_schedules == read_schedules
    assert [1, 0, 2] not in merged_schedules
