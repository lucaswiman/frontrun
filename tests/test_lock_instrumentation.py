"""Scheduling and dispatch costs of native lock instrumentation."""

from __future__ import annotations

import threading

import pytest

from frontrun import _real_threading as rt
from frontrun._lock_calls import adapt_lock_calls
from frontrun.bytecode import BytecodeShuffler, run_with_schedule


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
def test_adapter_does_not_consume_random_schedule_entries():
    def execute(worker):
        schedule = []
        s = run_with_schedule([0] * 500, Counter, [worker], detect_io=False, _recorded_schedule=schedule)
        assert s.value == 5
        return len(schedule)

    assert execute(explicit) == execute(control)


def test_cache_worker_code_without_reusing_closures():
    def make(n):
        def worker(s):
            s.lock.acquire()
            s.value += n
            s.lock.release()

        return worker

    first, second = adapt_lock_calls(make(2)), adapt_lock_calls(make(3))
    assert first.__code__ is second.__code__
    state = CounterState()
    first(state)
    second(state)
    assert state.value == 5


class CounterState:
    def __init__(self):
        self.lock = rt.lock()
        self.value = 0


def increment(s):
    for _ in range(100):
        s.value += 1


@pytest.mark.usefixtures("zero_config_locks")
@pytest.mark.parametrize("worker", [increment, explicit])
def test_random_does_not_walk_shadow_stack_in_simple_loop(worker, monkeypatch):
    calls = 0
    original = BytecodeShuffler.get_shadow_stack

    def counted(self, frame_id):
        nonlocal calls
        calls += 1
        return original(self, frame_id)

    monkeypatch.setattr(BytecodeShuffler, "get_shadow_stack", counted)
    s = run_with_schedule([0] * 5000, CounterState, [worker], detect_io=False)
    assert s.value == (100 if worker is increment else 5)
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
    from frontrun import _lock_calls, _opcode_observer, bytecode
    from frontrun._cooperative import patch_locks, unpatch_locks

    calls = set()

    def track(module, name):
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            calls.add(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    track(_lock_calls, "_adapt_code")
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


def test_equal_bytecode_from_different_files_keeps_its_source():
    import types

    def relocated(filename):
        return types.FunctionType(explicit.__code__.replace(co_filename=filename), globals())

    first = adapt_lock_calls(relocated("one.py"))
    second = adapt_lock_calls(relocated("two.py"))
    assert first.__code__.co_filename == "one.py"
    assert second.__code__.co_filename == "two.py"
