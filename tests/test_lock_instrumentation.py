"""Scheduling and dispatch costs of native lock instrumentation."""

from __future__ import annotations

import threading
import tomllib
from pathlib import Path

import pytest

from frontrun import _real_threading as rt
from frontrun.bytecode import BytecodeShuffler, run_with_schedule

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_zero_required_runtime_dependencies_and_no_bytecode_rewriting() -> None:
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["dependencies"] == [], (
        f"frontrun should keep zero required runtime dependencies; got {pyproject['project']['dependencies']!r}"
    )
    assert not (_REPO_ROOT / "frontrun" / "_lock_calls.py").exists(), (
        "frontrun/_lock_calls.py bytecode rewriter should not exist"
    )


def explicit(s):
    for _ in range(5):
        s.lock.acquire()
        s.value += 1
        s.lock.release()


def control(s):
    for _ in range(5):
        s.lock.take()
        s.value += 1
        s.lock.drop()


class Counter:
    def __init__(self):
        self.lock = threading.Lock()
        self.lock.take = self.lock.acquire
        self.lock.drop = self.lock.release
        self.value = 0


@pytest.mark.usefixtures("zero_config_locks")
def test_native_lock_interception_does_not_consume_extra_random_schedule_entries():
    def execute(worker):
        schedule = []
        s = run_with_schedule([0] * 500, Counter, [worker], detect_io=False, _recorded_schedule=schedule)
        assert s.value == 5
        return len(schedule)

    assert execute(explicit) == execute(control)


class CounterState:
    def __init__(self):
        self.lock = rt.lock()
        self.value = 0


def increment(s):
    for _ in range(100):
        s.value += 1


@pytest.mark.usefixtures("zero_config_locks")
def test_random_does_not_walk_shadow_stack_in_simple_loop(monkeypatch):
    calls = 0
    original = BytecodeShuffler.get_shadow_stack

    def counted(self, frame_id):
        nonlocal calls
        calls += 1
        return original(self, frame_id)

    monkeypatch.setattr(BytecodeShuffler, "get_shadow_stack", counted)
    s = run_with_schedule([0] * 5000, CounterState, [increment], detect_io=False)
    assert s.value == 100
    # range(...) in the prologue still needs checking, as globals can alias locks.
    assert calls < 20


@pytest.mark.usefixtures("zero_config_locks")
def test_random_still_intercepts_native_aliases_in_loops():
    import frontrun

    def worker(s):
        take = s.lock.acquire
        for _ in range(3):
            take(timeout=0.01)
            s.lock.release()

    result = frontrun.explore(
        CounterState, [worker], lambda s: True, strategy="random", detect_io=False, max_attempts=1
    )
    assert result.property_holds is None
    assert "timed acquisition" in result.inconclusive_reason


@pytest.mark.usefixtures("zero_config_locks")
def test_random_preserves_unrelated_star_calls():
    def worker(s):
        s.lock.acquire()
        try:
            s.value = sum(*([1, 2, 3],))
        finally:
            s.lock.release()

    s = run_with_schedule([0] * 500, CounterState, [worker], detect_io=False)
    assert s.value == 6
    assert not s.lock.locked()


@pytest.mark.parametrize("strategy", ["random", "dpor"])
def test_startup_patching_skips_native_lock_work_through_replay(strategy, monkeypatch):
    import frontrun
    from frontrun import _opcode_observer, bytecode
    from frontrun._cooperative import patch_locks, unpatch_locks

    calls = set()

    def track(module, name):
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            calls.add(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    track(_opcode_observer, "_detect_raw_lock_op")
    track(bytecode, "random_shadow_limit")
    track(bytecode, "intercept_raw_lock_for_random")
    track(BytecodeShuffler, "get_shadow_stack")
    patch_locks()
    try:
        result = frontrun.explore(
            Counter, [explicit], lambda s: s.value != 5, strategy=strategy, detect_io=False, reproduce_on_failure=2
        )
    finally:
        unpatch_locks()
    assert result.property_holds is False
    assert result.reproduction_successes == 2
    assert not calls
