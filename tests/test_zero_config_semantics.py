"""Differential checks with the stdlib constructors saved before CLI patching."""

from __future__ import annotations

import gc
import time
import weakref

import pytest

import frontrun
from frontrun import _real_threading as rt
from frontrun.trace_markers import explore_marker_interleavings

pytestmark = pytest.mark.usefixtures("zero_config_locks")


class State:
    def __init__(self):
        self.lock = rt.lock()
        self.work = 0
        self.got = False

    @property
    def alias(self):
        return self.lock


def holder(s):
    with s.lock:
        s.work = 1


def flag():
    return False


def literal(s):
    if s.lock.acquire(blocking=False):
        s.got = True
        s.lock.release()


def computed(s):
    if s.lock.acquire(blocking=flag()):
        s.got = True
        s.lock.release()


def unpacked(s):
    if s.lock.acquire(**dict(blocking=False)):
        s.got = True
        s.lock.release()


def via_property(s):
    if s.alias.acquire(False):
        s.got = True
        s.alias.release()


def unbound(s):
    if type(s.lock).acquire(s.lock, flag()):
        s.got = True
        type(s.lock).release(s.lock)


@pytest.mark.parametrize("worker", [literal, computed, unpacked, via_property, unbound])
def test_trylock_explores_both_outcomes(worker):
    s = State()
    with s.lock:
        worker(s)
    assert not s.got
    worker(s)
    assert s.got

    outcomes = set()

    def invariant(s):
        outcomes.add(s.got)
        return s.got

    result = frontrun.explore(
        State,
        [holder, worker],
        invariant,
        detect_io=False,
        preemption_bound=None,
        stop_on_first=False,
        reproduce_on_failure=2,
        max_executions=30,
    )
    assert outcomes == {True, False}, result
    assert result.property_holds is False
    assert result.reproduction_successes == result.reproduction_attempts == 2


def test_raw_method_identity_and_argument_side_effects():
    def arguments(s):
        s.work += 1
        return {"blocking": False}

    def worker(s):
        s.owner = s.lock.acquire.__self__
        if s.lock.acquire(**arguments(s)):
            s.lock.release()

    def invariant(s):
        return s.owner is s.lock and s.work == 1

    frontrun.explore(State, [worker], invariant, detect_io=False, reproduce_on_failure=0).assert_holds()


@pytest.mark.parametrize("strategy", ["dpor", "random"])
def test_raw_lock_virtual_timeout_is_not_a_deadlock_or_native_wait(strategy):
    def worker(s):
        with s.lock:
            start = time.monotonic()
            s.got = s.lock.acquire(timeout=2.0)
            s.elapsed = time.monotonic() - start

    # Measure outside the clock scope and allow the worker to finish even on regression.
    start = time.monotonic()
    options = {"max_attempts": 1, "seed": 0} if strategy == "random" else {}
    result = frontrun.explore(
        State,
        [worker],
        lambda s: not s.got and s.elapsed == 2.0,
        clock="virtual",
        strategy=strategy,
        detect_io=False,
        reproduce_on_failure=0,
        **options,
    )
    result.assert_holds()
    assert time.monotonic() - start < 1.5


def test_raw_lock_real_timeout_spends_budget_once():
    def worker(s):
        with s.lock:
            start = time.monotonic()
            s.got = s.lock.acquire(True, 0.25)
            s.elapsed = time.monotonic() - start

    result = frontrun.explore(
        State,
        [worker],
        lambda s: not s.got and 0.24 <= s.elapsed < 0.45,
        detect_io=False,
        reproduce_on_failure=0,
    )
    result.assert_holds()


class Iterations(list):
    def __init__(self):
        super().__init__([1])
        self.count = 0

    def __iter__(self):
        self.count += 1
        return super().__iter__()


@pytest.mark.parametrize("strategy", ["dpor", "random"])
def test_unpacking_does_not_invoke_iter_in_observer(strategy):
    def worker(items):
        copy = [*items]
        assert copy == [1]

    options = {"max_attempts": 1, "seed": 0} if strategy == "random" else {}
    result = frontrun.explore(
        Iterations,
        [worker],
        lambda items: items.count == 1,
        strategy=strategy,
        detect_io=False,
        reproduce_on_failure=0,
        **options,
    )
    result.assert_holds()


class EqualEvent(rt.event):
    def __eq__(self, other):
        return isinstance(other, EqualEvent)

    def __hash__(self):
        return 1


class UnhashableEvent(rt.event):
    __hash__ = None


@pytest.mark.parametrize("kind", [EqualEvent, UnhashableEvent])
def test_bridge_uses_identity_even_for_equal_or_unhashable_events(kind):
    def setup():
        with rt._with_real_threading_primitives():
            return [kind(), kind()]

    def worker(events):
        events[0].set()
        events[1].clear()

    def invariant(events):
        return events[0].is_set() and not events[1].is_set()

    frontrun.explore(setup, [worker], invariant, detect_io=False, reproduce_on_failure=0).assert_holds()


class TransformQueue(rt.queue_):
    def put(self, item, block=True, timeout=None):
        super().put(item.upper(), block, timeout)

    def get(self, block=True, timeout=None):
        return super().get(block, timeout) + "!"


def test_nowait_dispatches_to_subclass_overrides():
    def setup():
        with rt._with_real_threading_primitives():
            return TransformQueue()

    def worker(q):
        q.put_nowait("a")
        q.value = q.get_nowait()

    frontrun.explore(setup, [worker], lambda q: q.value == "A!", detect_io=False, reproduce_on_failure=0).assert_holds()


def test_condition_enter_returns_acquire_result():
    def setup():
        with rt._with_real_threading_primitives():
            return rt.condition()

    def worker(cv):
        with cv as result:
            cv.value = result

    frontrun.explore(
        setup, [worker], lambda cv: cv.value is True, detect_io=False, reproduce_on_failure=0
    ).assert_holds()


def test_bridge_registry_does_not_retain_primitives_between_runs():
    refs = []

    def setup():
        s = State()
        s.event = rt.make_event()
        refs.extend([weakref.ref(s.lock), weakref.ref(s.event)])
        return s

    def worker(s):
        with s.lock:
            s.event.set()

    for _ in range(3):
        frontrun.explore(setup, [worker], lambda s: s.event.is_set(), detect_io=False).assert_holds()
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_unreached_marker_precludes_exhaustion():
    def noop(s):
        pass

    result = explore_marker_interleavings(list, {"A": (noop, ["missing"])}, lambda s: True, stop_on_first=False)
    assert result.property_holds is False
    assert "Schedule incomplete" in result.explanation
    assert result.exhausted is False


def timed_helper(s):
    with s.lock:
        s.got = s.lock.acquire(timeout=0.05)


@pytest.mark.parametrize("helper", [computed, via_property, unpacked, timed_helper])
@pytest.mark.parametrize("strategy", ["dpor", "random"])
def test_unresolved_helper_lock_call_cannot_certify_or_invent_a_deadlock(helper, strategy):
    """A helper outside the adapted worker may only have pre-opcode interception."""

    def delegate(s):
        helper(s)

    options = {"max_attempts": 1, "seed": 0} if strategy == "random" else {"preemption_bound": None}
    result = frontrun.explore(
        State, [delegate], lambda s: True, strategy=strategy, detect_io=False, reproduce_on_failure=0, **options
    )
    assert result.property_holds is None, result
    assert "lock" in result.inconclusive_reason
    assert result.exhausted is False
    assert result.counterexample is None
