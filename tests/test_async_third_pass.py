"""Red regression tests for async runtime third-pass audit findings.

Covers verified findings from the async runtime audit (Shard 4):
CRITICAL #1-#6, HIGH #7-#10, #12-#13, #15-#17, MEDIUM #18-#19, #22, #26, and LOW items.
"""

from __future__ import annotations

import asyncio
import asyncio.locks
import time
from types import SimpleNamespace
from typing import Any

import pytest

import frontrun
import frontrun.async_shuffler as async_shuffler
from frontrun._async_cooperative import _patch_asyncio_lock, _unpatch_asyncio_lock


async def _run_dpor(
    setup: Any,
    workers: list[Any],
    invariant: Any,
    **kwargs: Any,
) -> Any:
    kwargs.setdefault("clock", "virtual")
    kwargs.setdefault("timeout_per_run", 2.0)
    kwargs.setdefault("deadlock_timeout", 0.5)
    return await frontrun.explore(setup, workers, invariant, **kwargs)


# ---------------------------------------------------------------------------
# CRITICAL #1: Blocking Event.wait() misses dependency on set() and clear()
# ---------------------------------------------------------------------------


def test_event_wait_vs_set_clear_finds_deadlock() -> None:
    """Blocking Event.wait() must find the deadlock regardless of worker ordering."""

    async def waiter(e: asyncio.Event) -> None:
        await e.wait()

    async def pulse(e: asyncio.Event) -> None:
        e.set()
        e.clear()

    async def scenario() -> tuple[Any, Any]:
        r_waiter_first = await _run_dpor(
            lambda: asyncio.Event(),
            [waiter, pulse],
            lambda _e: True,
            preemption_bound=None,
        )
        r_pulse_first = await _run_dpor(
            lambda: asyncio.Event(),
            [pulse, waiter],
            lambda _e: True,
            preemption_bound=None,
        )
        return r_waiter_first, r_pulse_first

    r_waiter_first, r_pulse_first = asyncio.run(scenario())
    assert r_pulse_first.property_holds is False
    assert r_waiter_first.property_holds is False, (
        f"[waiter, pulse] missed deadlock: property_holds={r_waiter_first.property_holds!r}, "
        f"num_explored={r_waiter_first.num_explored}"
    )


# ---------------------------------------------------------------------------
# CRITICAL #2: Queue.join() misses deadlocking ordering with put_nowait()
# ---------------------------------------------------------------------------


def test_queue_join_vs_put_nowait_finds_deadlock() -> None:
    """Queue.join() must find the deadlock regardless of worker ordering."""

    async def join(q: asyncio.Queue[int]) -> None:
        await q.join()

    async def put(q: asyncio.Queue[int]) -> None:
        q.put_nowait(1)

    async def scenario() -> tuple[Any, Any]:
        r_join_first = await _run_dpor(
            lambda: asyncio.Queue(),
            [join, put],
            lambda _q: True,
            preemption_bound=None,
        )
        r_put_first = await _run_dpor(
            lambda: asyncio.Queue(),
            [put, join],
            lambda _q: True,
            preemption_bound=None,
        )
        return r_join_first, r_put_first

    r_join_first, r_put_first = asyncio.run(scenario())
    assert r_put_first.property_holds is False
    assert r_join_first.property_holds is False, (
        f"[join, put] missed deadlock: property_holds={r_join_first.property_holds!r}, "
        f"num_explored={r_join_first.num_explored}"
    )


# ---------------------------------------------------------------------------
# CRITICAL #3: Barrier.broken and Barrier.n_waiting invisible to DPOR
# ---------------------------------------------------------------------------


def test_barrier_broken_vs_abort_detects_race() -> None:
    """Observer reading Barrier.broken must race with Barrier.abort()."""

    def setup() -> SimpleNamespace:
        return SimpleNamespace(barrier=asyncio.Barrier(2), saw=False)

    async def observe(s: SimpleNamespace) -> None:
        s.saw = s.barrier.broken

    async def abort(s: SimpleNamespace) -> None:
        await s.barrier.abort()

    result = asyncio.run(
        _run_dpor(
            setup,
            [observe, abort],
            lambda s: not s.saw,
            preemption_bound=None,
        )
    )
    assert result.property_holds is False, (
        f"[observe, abort] missed Barrier.broken race: property_holds={result.property_holds!r}, "
        f"num_explored={result.num_explored}"
    )


def test_barrier_n_waiting_vs_participants_detects_race() -> None:
    """Observer reading Barrier.n_waiting must observe a waiting participant."""

    def setup() -> SimpleNamespace:
        return SimpleNamespace(barrier=asyncio.Barrier(2), saw=0)

    async def observe(s: SimpleNamespace) -> None:
        s.saw = s.barrier.n_waiting

    async def participant(s: SimpleNamespace) -> None:
        await s.barrier.wait()

    result = asyncio.run(
        _run_dpor(
            setup,
            [observe, participant, participant],
            lambda s: s.saw == 0,
            preemption_bound=None,
        )
    )
    assert result.property_holds is False, (
        f"[observe, p1, p2] missed Barrier.n_waiting race: property_holds={result.property_holds!r}, "
        f"num_explored={result.num_explored}"
    )


# ---------------------------------------------------------------------------
# CRITICAL #4: Self-cancellation immediately before return certified as pass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["dpor", "random"])
def test_self_cancel_before_return_not_certified_pass(strategy: str) -> None:
    """A worker that cancels its own task right before return must not pass."""

    async def worker(s: list[str]) -> None:
        s.append("partial")
        task = asyncio.current_task()
        assert task is not None
        task.cancel("stop")

    kwargs: dict[str, Any] = {"strategy": strategy, "clock": "virtual", "timeout_per_run": 2.0}
    if strategy == "random":
        kwargs["max_attempts"] = 5

    result = asyncio.run(frontrun.explore(list, [worker], lambda s: s == ["partial"], **kwargs))
    assert result.property_holds is not True, f"{strategy} certified self-cancelled worker as property_holds=True"


# ---------------------------------------------------------------------------
# CRITICAL #5: Normal worker completion silently repairs leaked locks
# ---------------------------------------------------------------------------


def test_leaked_lock_on_normal_completion_fails_invariant() -> None:
    """A worker returning normally without releasing a lock must leave it locked."""

    async def leak(lock: asyncio.Lock) -> None:
        await lock.acquire()

    result = asyncio.run(_run_dpor(lambda: asyncio.Lock(), [leak], lambda lock: not lock.locked()))
    assert result.property_holds is False, (
        f"leaked lock was silently repaired: property_holds={result.property_holds!r}"
    )


# ---------------------------------------------------------------------------
# CRITICAL #6: Explored-clock timeout cancellation can disappear completely
# ---------------------------------------------------------------------------


def test_explored_clock_timeout_cancels_sleep() -> None:
    """Explored-clock asyncio.timeout(1) must interrupt asyncio.sleep(10)."""

    async def worker(s: list[str]) -> None:
        try:
            async with asyncio.timeout(1):
                await asyncio.sleep(10)
                s.append("finished")
        except TimeoutError:
            s.append("timeout")

    result = asyncio.run(_run_dpor(list, [worker], lambda s: s == ["timeout"], clock="explored"))
    assert result.property_holds is True, (
        f"explored-clock timeout did not interrupt sleep: property_holds={result.property_holds!r}, "
        f"explanation={result.explanation!r}"
    )


# ---------------------------------------------------------------------------
# HIGH #7: Replay advances past a timeout before cancellation takes effect
# ---------------------------------------------------------------------------


def test_virtual_clock_timeout_reproduces_on_replay() -> None:
    """Virtual-clock timeout counterexample must reproduce reliably on replay."""

    async def worker(s: list[str]) -> None:
        try:
            async with asyncio.timeout(1):
                await asyncio.sleep(10)
                s.append("finished")
        except TimeoutError:
            s.append("timeout")

    result = asyncio.run(
        _run_dpor(
            list,
            [worker],
            lambda s: s == ["finished"],
            clock="virtual",
            reproduce_on_failure=3,
        )
    )
    assert result.property_holds is False
    assert result.reproduction_attempts == 3
    assert result.reproduction_successes == result.reproduction_attempts, (
        f"expected 3/3 reproductions, got {result.reproduction_successes}/{result.reproduction_attempts}"
    )


# ---------------------------------------------------------------------------
# HIGH #8: Cancelling a notified waiter loses the wakeup
# ---------------------------------------------------------------------------


def test_cancel_notified_queue_get_waiter_transfers_wakeup() -> None:
    """Cancelling the first notified Queue.get() waiter must wake the second."""

    def setup() -> SimpleNamespace:
        return SimpleNamespace(
            q=asyncio.Queue(),
            tasks={},
            first_parked=asyncio.Event(),
            second_parked=asyncio.Event(),
            results=[],
        )

    async def getter1(s: SimpleNamespace) -> None:
        s.tasks[0] = asyncio.current_task()
        s.first_parked.set()
        try:
            s.results.append(("g1", await s.q.get()))
        except asyncio.CancelledError:
            s.results.append(("g1", "cancelled"))

    async def getter2(s: SimpleNamespace) -> None:
        s.second_parked.set()
        s.results.append(("g2", await s.q.get()))

    async def notifier(s: SimpleNamespace) -> None:
        await s.first_parked.wait()
        await s.second_parked.wait()
        s.q.put_nowait("item")
        s.tasks[0].cancel()

    result = asyncio.run(
        _run_dpor(
            setup,
            [getter1, getter2, notifier],
            lambda s: ("g2", "item") in s.results,
            max_executions=20,
        )
    )
    assert result.property_holds is True, (
        f"Queue.get() lost wakeup after cancelling notified waiter: "
        f"property_holds={result.property_holds!r}, explanation={result.explanation!r}"
    )


def test_cancel_notified_queue_put_waiter_transfers_wakeup() -> None:
    """Cancelling the first notified Queue.put() waiter must wake the second."""

    def setup() -> SimpleNamespace:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=1)
        q.put_nowait("full")
        return SimpleNamespace(
            q=q,
            tasks={},
            first_parked=asyncio.Event(),
            second_parked=asyncio.Event(),
            results=[],
        )

    async def putter1(s: SimpleNamespace) -> None:
        s.tasks[0] = asyncio.current_task()
        s.first_parked.set()
        try:
            await s.q.put("p1")
            s.results.append(("p1", "done"))
        except asyncio.CancelledError:
            s.results.append(("p1", "cancelled"))

    async def putter2(s: SimpleNamespace) -> None:
        s.second_parked.set()
        await s.q.put("p2")
        s.results.append(("p2", "done"))

    async def notifier(s: SimpleNamespace) -> None:
        await s.first_parked.wait()
        await s.second_parked.wait()
        s.q.get_nowait()
        s.tasks[0].cancel()

    result = asyncio.run(
        _run_dpor(
            setup,
            [putter1, putter2, notifier],
            lambda s: ("p2", "done") in s.results,
            max_executions=20,
        )
    )
    assert result.property_holds is True, (
        f"Queue.put() lost wakeup after cancelling notified waiter: "
        f"property_holds={result.property_holds!r}, explanation={result.explanation!r}"
    )


def test_cancel_notified_condition_waiter_transfers_wakeup() -> None:
    """Cancelling the first notified Condition.wait() waiter must wake the second."""

    def setup() -> SimpleNamespace:
        return SimpleNamespace(
            cond=asyncio.Condition(),
            tasks={},
            first_parked=asyncio.Event(),
            second_parked=asyncio.Event(),
            results=[],
        )

    async def waiter1(s: SimpleNamespace) -> None:
        s.tasks[0] = asyncio.current_task()
        async with s.cond:
            s.first_parked.set()
            try:
                await s.cond.wait()
                s.results.append(("w1", "woken"))
            except asyncio.CancelledError:
                s.results.append(("w1", "cancelled"))

    async def waiter2(s: SimpleNamespace) -> None:
        async with s.cond:
            s.second_parked.set()
            await s.cond.wait()
            s.results.append(("w2", "woken"))

    async def notifier(s: SimpleNamespace) -> None:
        await s.first_parked.wait()
        await s.second_parked.wait()
        async with s.cond:
            s.cond.notify(1)
            s.tasks[0].cancel()

    result = asyncio.run(
        _run_dpor(
            setup,
            [waiter1, waiter2, notifier],
            lambda s: ("w2", "woken") in s.results,
            max_executions=20,
        )
    )
    assert result.property_holds is True, (
        f"Condition.wait() lost wakeup after cancelling notified waiter: "
        f"property_holds={result.property_holds!r}, explanation={result.explanation!r}"
    )


# ---------------------------------------------------------------------------
# HIGH #9: Virtual wait_for() cancels its inner coroutine twice
# ---------------------------------------------------------------------------


def test_virtual_wait_for_cancels_inner_coroutine_once() -> None:
    """Virtual asyncio.wait_for() must cancel its inner coroutine only once."""

    async def inner() -> int:
        try:
            await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            return 42
        return 0

    async def worker(s: list[int]) -> None:
        s.append(await asyncio.wait_for(inner(), 0.01))

    result = asyncio.run(_run_dpor(list, [worker], lambda s: s == [42], clock="virtual"))
    assert result.property_holds is True, (
        f"virtual wait_for cancelled inner coroutine more than once: "
        f"property_holds={result.property_holds!r}, explanation={result.explanation!r}"
    )


# ---------------------------------------------------------------------------
# HIGH #10: Real-clock timeout-protected lock waits produce false deadlocks
# ---------------------------------------------------------------------------


def test_real_clock_wait_for_lock_acquire_no_false_deadlock() -> None:
    """Real-clock wait_for(lock.acquire(), 0.02) while holding lock must time out cleanly."""

    async def worker(lock: asyncio.Lock) -> None:
        async with lock:
            try:
                await asyncio.wait_for(lock.acquire(), 0.02)
            except TimeoutError:
                pass

    result = asyncio.run(
        _run_dpor(
            lambda: asyncio.Lock(),
            [worker],
            lambda _lock: True,
            clock="real",
            deadlock_timeout=0.5,
            timeout_per_run=2.0,
        )
    )
    assert result.property_holds is True, (
        f"real-clock wait_for(lock.acquire()) reported false deadlock: "
        f"property_holds={result.property_holds!r}, explanation={result.explanation!r}"
    )


def test_real_clock_asyncio_timeout_lock_acquire_no_false_deadlock() -> None:
    """Real-clock asyncio.timeout(0.02) around lock.acquire() while holding lock must time out cleanly."""

    async def worker(lock: asyncio.Lock) -> None:
        async with lock:
            try:
                async with asyncio.timeout(0.02):
                    await lock.acquire()
            except TimeoutError:
                pass

    result = asyncio.run(
        _run_dpor(
            lambda: asyncio.Lock(),
            [worker],
            lambda _lock: True,
            clock="real",
            deadlock_timeout=0.5,
            timeout_per_run=2.0,
        )
    )
    assert result.property_holds is True, (
        f"real-clock asyncio.timeout(lock.acquire()) reported false deadlock: "
        f"property_holds={result.property_holds!r}, explanation={result.explanation!r}"
    )


# ---------------------------------------------------------------------------
# HIGH #12: Semaphore state split between two independent counters
# ---------------------------------------------------------------------------


def test_semaphore_released_in_setup_is_immediately_acquirable() -> None:
    """A Semaphore(0) released in setup() must be immediately acquirable."""

    def setup() -> asyncio.Semaphore:
        sem = asyncio.Semaphore(0)
        sem.release()
        return sem

    async def worker(sem: asyncio.Semaphore) -> None:
        await sem.acquire()

    result = asyncio.run(_run_dpor(setup, [worker], lambda _sem: True, clock="virtual"))
    assert result.property_holds is True, (
        f"setup-time sem.release() lost: property_holds={result.property_holds!r}, explanation={result.explanation!r}"
    )


# ---------------------------------------------------------------------------
# HIGH #13: Barrier synchronization produces false data-race reports
# ---------------------------------------------------------------------------


def test_barrier_synchronizes_write_and_read_no_false_race() -> None:
    """A two-party asyncio.Barrier must synchronize pre-barrier write with post-barrier read."""

    def setup() -> SimpleNamespace:
        return SimpleNamespace(barrier=asyncio.Barrier(2), x=0)

    async def writer(s: SimpleNamespace) -> None:
        s.x = 1
        await s.barrier.wait()

    async def reader(s: SimpleNamespace) -> None:
        await s.barrier.wait()
        assert s.x == 1

    result = asyncio.run(_run_dpor(setup, [writer, reader], lambda _s: True, error_on_any_race=True))
    assert result.property_holds is True, (
        f"barrier reported false data race: property_holds={result.property_holds!r}, "
        f"races_detected={result.races_detected!r}, explanation={result.explanation!r}"
    )


# ---------------------------------------------------------------------------
# HIGH #15: Scheduler-induced cancellation errors become user counterexamples
# ---------------------------------------------------------------------------


def test_scheduler_timeout_cancellation_error_is_inconclusive() -> None:
    """An exception raised while handling scheduler timeout cancellation must be inconclusive."""

    async def worker(_s: list[Any]) -> None:
        try:
            await asyncio.sleep(0.5)
        except asyncio.CancelledError as exc:
            raise RuntimeError("cancel cleanup") from exc

    result = asyncio.run(
        _run_dpor(
            list,
            [worker],
            lambda _s: True,
            clock="real",
            patch_sleep=False,
            timeout_per_run=0.05,
        )
    )
    assert result.property_holds is None, (
        f"scheduler-induced cancellation error became verdict {result.property_holds!r}: "
        f"explanation={result.explanation!r}"
    )


# ---------------------------------------------------------------------------
# HIGH #16: Queue synchronization changes scheduling granularity during replay
# ---------------------------------------------------------------------------


def test_queue_put_nowait_and_put_vs_qsize_reproduces() -> None:
    """DPOR replay must reproduce put_nowait(1); await put(2) vs qsize() == 1."""

    def setup() -> SimpleNamespace:
        return SimpleNamespace(q=asyncio.Queue(), size=-1)

    async def producer(s: SimpleNamespace) -> None:
        s.q.put_nowait(1)
        await s.q.put(2)

    async def observer(s: SimpleNamespace) -> None:
        s.size = s.q.qsize()

    result = asyncio.run(
        _run_dpor(
            setup,
            [producer, observer],
            lambda s: s.size != 1,
            clock="virtual",
            reproduce_on_failure=3,
        )
    )
    assert result.property_holds is False
    assert result.reproduction_attempts == 3
    assert result.reproduction_successes == 3, (
        f"expected 3/3 reproductions, got {result.reproduction_successes}/{result.reproduction_attempts}"
    )


# ---------------------------------------------------------------------------
# HIGH #17: Random virtual wait_for() advances time for already-done future
# ---------------------------------------------------------------------------


def test_random_virtual_wait_for_done_future_zero_elapsed() -> None:
    """Random virtual wait_for(done_future, 10) must not advance the clock."""

    def setup() -> SimpleNamespace:
        return SimpleNamespace(value=None, elapsed=None)

    async def worker(s: SimpleNamespace) -> None:
        f: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        f.set_result(42)
        start = time.monotonic()
        s.value = await asyncio.wait_for(f, 10)
        s.elapsed = time.monotonic() - start

    result = asyncio.run(
        async_shuffler.explore_async_random(
            setup,
            [worker],
            lambda s: s.value == 42 and s.elapsed == 0.0,
            max_attempts=1,
            clock="virtual",
            timeout_per_run=2.0,
            deadlock_timeout=0.5,
        )
    )
    assert result.property_holds is True, (
        f"random virtual wait_for(done_future, 10) advanced clock: "
        f"property_holds={result.property_holds!r}, explanation={result.explanation!r}"
    )


# ---------------------------------------------------------------------------
# MEDIUM #18: Genuine user TimeoutError failures cannot reproduce
# ---------------------------------------------------------------------------


def test_user_timeout_error_reproduces_on_replay() -> None:
    """A genuine user TimeoutError raised by a worker must reproduce on replay."""

    async def worker(_s: list[Any]) -> None:
        raise TimeoutError("worker timeout")

    result = asyncio.run(
        _run_dpor(
            list,
            [worker],
            lambda _s: True,
            clock="virtual",
            reproduce_on_failure=3,
        )
    )
    assert result.property_holds is False
    assert result.reproduction_successes > 0, (
        f"user TimeoutError failed to reproduce: {result.reproduction_successes}/{result.reproduction_attempts}"
    )


# ---------------------------------------------------------------------------
# MEDIUM #19: Reproduction stats describe a different schedule from counterexample
# ---------------------------------------------------------------------------


def test_reproduction_stats_match_reported_counterexample() -> None:
    """Reproduction stats must not come from a later failure than result.counterexample."""

    def setup() -> SimpleNamespace:
        return SimpleNamespace(flag=0)

    async def w1(s: SimpleNamespace) -> None:
        s.flag = 1

    async def w2(s: SimpleNamespace) -> None:
        s.flag = 2

    result = asyncio.run(
        _run_dpor(
            setup,
            [w1, w2],
            lambda s: s.flag == 2,
            clock="virtual",
            error_on_any_race=True,
            stop_on_first=False,
            reproduce_on_failure=3,
        )
    )
    assert result.property_holds is False
    assert result.counterexample == [0, 1]
    assert result.explanation is not None and "unsynchronized race" in result.explanation.lower()
    assert result.reproduction_attempts == 0, (
        f"reproduction stats ({result.reproduction_successes}/{result.reproduction_attempts}) "
        f"do not match reported race counterexample {result.counterexample!r}"
    )


# ---------------------------------------------------------------------------
# MEDIUM #22: async_shuffler.run_with_schedule lacks patch_sleep option
# ---------------------------------------------------------------------------


def test_async_shuffler_run_with_schedule_supports_patch_sleep() -> None:
    """run_with_schedule() must accept patch_sleep=True to match exploration semantics."""

    def setup() -> SimpleNamespace:
        return SimpleNamespace(elapsed=None)

    async def worker(s: SimpleNamespace) -> None:
        start = time.monotonic()
        await asyncio.sleep(0.05)
        s.elapsed = time.monotonic() - start

    state = asyncio.run(
        async_shuffler.run_with_schedule(
            [0],
            setup,
            [worker],
            timeout=2.0,
            deadlock_timeout=0.5,
            patch_sleep=True,  # type: ignore[call-arg]
        )
    )
    assert state.elapsed is not None and state.elapsed < 0.02, (
        f"run_with_schedule(patch_sleep=True) slept for {state.elapsed!r}s"
    )


# ---------------------------------------------------------------------------
# MEDIUM #26: Teardown overwrites previously installed custom asyncio.Lock
# ---------------------------------------------------------------------------


def test_patch_unpatch_asyncio_lock_preserves_custom_lock() -> None:
    """Unpatching asyncio.Lock must restore whatever class was installed before patching."""
    orig_lock = asyncio.Lock
    orig_locks_lock = asyncio.locks.Lock

    class CustomLock(asyncio.Lock):
        pass

    try:
        asyncio.Lock = CustomLock  # type: ignore[misc]
        asyncio.locks.Lock = CustomLock  # type: ignore[misc]
        _patch_asyncio_lock()
        _unpatch_asyncio_lock()
        assert asyncio.Lock is CustomLock, f"expected CustomLock, got {asyncio.Lock!r}"
        assert asyncio.locks.Lock is CustomLock, f"expected CustomLock, got {asyncio.locks.Lock!r}"
    finally:
        asyncio.Lock = orig_lock  # type: ignore[misc]
        asyncio.locks.Lock = orig_locks_lock  # type: ignore[misc]


# ---------------------------------------------------------------------------
# LOW: __aenter__ return values and virtual wait_for(fut=...) keyword arg
# ---------------------------------------------------------------------------


def test_lock_and_condition_aenter_return_none() -> None:
    """async with asyncio.Lock() and asyncio.Condition() must yield None."""

    def setup() -> SimpleNamespace:
        return SimpleNamespace(lock_val=object(), cond_val=object())

    async def worker(s: SimpleNamespace) -> None:
        async with asyncio.Lock() as lock_val:
            s.lock_val = lock_val
        async with asyncio.Condition() as cond_val:
            s.cond_val = cond_val

    result = asyncio.run(
        _run_dpor(
            setup,
            [worker],
            lambda s: s.lock_val is None and s.cond_val is None,
            clock="virtual",
        )
    )
    assert result.property_holds is True, (
        f"__aenter__ did not yield None: property_holds={result.property_holds!r}, explanation={result.explanation!r}"
    )


def test_virtual_wait_for_accepts_fut_keyword() -> None:
    """Virtual asyncio.wait_for(fut=..., timeout=...) must accept the fut keyword argument."""

    def setup() -> SimpleNamespace:
        return SimpleNamespace(value=None)

    async def worker(s: SimpleNamespace) -> None:
        f: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        f.set_result(7)
        s.value = await asyncio.wait_for(fut=f, timeout=1)

    result = asyncio.run(_run_dpor(setup, [worker], lambda s: s.value == 7, clock="virtual"))
    assert result.property_holds is True, (
        f"virtual wait_for(fut=..., timeout=...) failed: property_holds={result.property_holds!r}, "
        f"explanation={result.explanation!r}"
    )
