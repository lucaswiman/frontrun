"""Tests for zero-config pure-Python threading exploration (without initial lock patching or CLI).

Covers:
- Running ``frontrun.explore()`` and ``frontrun.explore_random()`` in plain
  ``python`` and plain ``pytest`` (no ``frontrun`` CLI, no ``--frontrun-patch-locks``),
  emitting a compatibility warning instead of skipping/crashing, and leaving
  ``threading`` / ``queue`` unpatched afterward.
- Pre-existing and ``from threading import Lock, RLock`` raw C locks intercepted
  at the opcode layer (mutual exclusion, lock-order reversal, AB-BA deadlock
  detection, explicit acquire/release, reentrant RLock, random strategy).
- Pre-existing and ``from threading import Event, Condition, Semaphore`` /
  ``from queue import Queue, LifoQueue`` pure-Python stdlib instances handled
  via scoped in-place class method patching, plus ``CooperativeLifoQueue.queue``
  compatibility (defect #16).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import frontrun
from frontrun import _real_threading as _rt
from frontrun._cooperative import CooperativeLifoQueue, CooperativeQueue, patch_locks, unpatch_locks

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_env() -> dict[str, str]:
    """Build a subprocess environment with frontrun CLI / preload variables stripped."""
    env = os.environ.copy()
    for key in ("FRONTRUN_ACTIVE", "FRONTRUN_PRELOAD_LIB", "LD_PRELOAD", "DYLD_INSERT_LIBRARIES"):
        env.pop(key, None)
    return env


class TestPlainPythonAndPytestZeroConfig:
    """Running explore() / explore_random() without the frontrun CLI or --frontrun-patch-locks."""

    def test_explore_runs_in_plain_python_and_warns(self) -> None:
        script = textwrap.dedent("""\
            import warnings
            import frontrun

            class Counter:
                def __init__(self):
                    self.value = 0
                def increment(self):
                    temp = self.value
                    self.value = temp + 1

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = frontrun.explore(
                    setup=Counter,
                    workers=Counter.increment,
                    count=2,
                    invariant=lambda c: c.value == 2,
                )

            assert result.property_holds is False, f"expected race, got {result}"
            assert result.reproduction_successes == result.reproduction_attempts == 10
            msgs = [str(w.message) for w in caught]
            assert any("--frontrun-patch-locks" in m for m in msgs), f"expected compatibility warning, got {msgs}"
            print("PLAIN_PYTHON_DPOR_OK")
        """)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(_REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        assert "PLAIN_PYTHON_DPOR_OK" in proc.stdout

    def test_explore_random_runs_in_plain_python_and_warns(self) -> None:
        script = textwrap.dedent("""\
            import warnings
            import frontrun

            class Counter:
                def __init__(self):
                    self.value = 0
                def increment(self):
                    temp = self.value
                    self.value = temp + 1

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = frontrun.explore(
                    setup=Counter,
                    workers=Counter.increment,
                    count=2,
                    invariant=lambda c: c.value == 2,
                    strategy="random",
                    seed=42,
                    max_attempts=50,
                )

            assert result.property_holds is False, f"expected race, got {result}"
            msgs = [str(w.message) for w in caught]
            assert any("--frontrun-patch-locks" in m for m in msgs), f"expected compatibility warning, got {msgs}"
            print("PLAIN_PYTHON_RANDOM_OK")
        """)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(_REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        assert "PLAIN_PYTHON_RANDOM_OK" in proc.stdout

    def test_plain_pytest_runs_without_skip_and_leaves_threading_unpatched(self, tmp_path: Path) -> None:
        test_file = tmp_path / "test_plain_quickstart.py"
        test_file.write_text(
            textwrap.dedent("""\
                import threading
                from threading import Lock
                import frontrun
                from frontrun._cooperative import CooperativeLock, is_patched

                def test_before_explore_threading_not_patched():
                    assert not is_patched()
                    assert threading.Lock is not CooperativeLock

                def test_explore_finds_race_without_cli():
                    class Counter:
                        def __init__(self):
                            self.value = 0
                        def increment(self):
                            temp = self.value
                            self.value = temp + 1

                    result = frontrun.explore(
                        setup=Counter,
                        workers=Counter.increment,
                        count=2,
                        invariant=lambda c: c.value == 2,
                    )
                    assert result.property_holds is False

                def test_explore_handles_from_threading_import_lock_without_cli():
                    class SafeCounter:
                        def __init__(self):
                            self.lock = Lock()
                            self.value = 0
                        def increment(self):
                            with self.lock:
                                temp = self.value
                                self.value = temp + 1

                    result = frontrun.explore(
                        setup=SafeCounter,
                        workers=SafeCounter.increment,
                        count=2,
                        invariant=lambda c: c.value == 2,
                        preemption_bound=None,
                    )
                    result.assert_holds()
                    assert result.exhausted is True
                    assert result.num_explored == 2

                def test_after_explore_threading_still_unpatched():
                    assert not is_patched()
                    assert threading.Lock is not CooperativeLock
            """),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-v", str(test_file)],
            cwd=str(_REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        assert "4 passed" in proc.stdout
        assert "skipped" not in proc.stdout

    def test_environment_warning_subclass_and_emitted_once_per_process(self) -> None:
        script = textwrap.dedent("""\
            import warnings
            import frontrun
            from frontrun.cli import FrontrunEnvironmentWarning

            assert frontrun.FrontrunEnvironmentWarning is FrontrunEnvironmentWarning
            assert issubclass(FrontrunEnvironmentWarning, UserWarning)

            class Counter:
                def __init__(self):
                    self.value = 0
                def increment(self):
                    temp = self.value
                    self.value = temp + 1

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                frontrun.explore(
                    setup=Counter,
                    workers=Counter.increment,
                    count=2,
                    invariant=lambda c: c.value == 2,
                    reproduce_on_failure=0,
                )
                frontrun.explore(
                    setup=Counter,
                    workers=Counter.increment,
                    count=2,
                    invariant=lambda c: c.value == 2,
                    reproduce_on_failure=0,
                )

            env_warnings = [w for w in caught if issubclass(w.category, FrontrunEnvironmentWarning)]
            assert len(env_warnings) == 1, f"expected warning once per process, got {len(env_warnings)}: {env_warnings}"
            assert env_warnings[0].category is FrontrunEnvironmentWarning
            print("ENV_WARNING_ONCE_OK")
        """)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(_REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        assert "ENV_WARNING_ONCE_OK" in proc.stdout

        # Dedicated subclass must be filterable under -W error.
        strict_script = textwrap.dedent("""\
            import warnings
            import frontrun

            warnings.filterwarnings("ignore", category=frontrun.FrontrunEnvironmentWarning)

            class Counter:
                def __init__(self):
                    self.value = 0
                def increment(self):
                    temp = self.value
                    self.value = temp + 1

            result = frontrun.explore(
                setup=Counter,
                workers=Counter.increment,
                count=2,
                invariant=lambda c: c.value == 2,
                reproduce_on_failure=0,
            )
            assert result.property_holds is False
            print("ENV_WARNING_FILTERABLE_OK")
        """)
        strict_proc = subprocess.run(
            [sys.executable, "-W", "error", "-c", strict_script],
            cwd=str(_REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert strict_proc.returncode == 0, f"stdout:\n{strict_proc.stdout}\nstderr:\n{strict_proc.stderr}"
        assert "ENV_WARNING_FILTERABLE_OK" in strict_proc.stdout

    def test_scoped_patch_locks_for_run_does_not_suppress_environment_warning(self) -> None:
        script = textwrap.dedent("""\
            import warnings
            import frontrun
            from frontrun._cooperative import patch_locks_for_run, unpatch_locks_for_run

            class Counter:
                def __init__(self):
                    self.value = 0
                def increment(self):
                    temp = self.value
                    self.value = temp + 1

            patch_locks_for_run()
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    frontrun.explore(
                        setup=Counter,
                        workers=Counter.increment,
                        count=2,
                        invariant=lambda c: c.value == 2,
                        reproduce_on_failure=0,
                    )
            finally:
                unpatch_locks_for_run()

            env_warnings = [w for w in caught if issubclass(w.category, frontrun.FrontrunEnvironmentWarning)]
            assert len(env_warnings) == 1, f"scoped patch_locks_for_run should not suppress warning: {caught}"
            print("SCOPED_PATCH_STILL_WARNS_OK")
        """)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(_REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        assert "SCOPED_PATCH_STILL_WARNS_OK" in proc.stdout


@pytest.mark.usefixtures("zero_config_locks")
class TestOpcodeInterceptionOfRawCLocks:
    """Opcode-level cooperative handling of unpatched C _thread.lock and _thread.RLock."""

    def test_raw_lock_mutual_exclusion_dpor(self) -> None:
        class State:
            def __init__(self) -> None:
                self.lock = _rt.lock()
                self.value = 0

        def inc(s: State) -> None:
            with s.lock:
                tmp = s.value
                s.value = tmp + 1

        result = frontrun.explore(
            setup=State,
            workers=[inc, inc],
            invariant=lambda s: s.value == 2,
            preemption_bound=None,
            detect_io=False,
        )
        result.assert_holds()
        assert result.exhausted is True
        assert result.num_explored >= 1

    def test_raw_lock_order_reversal_explored_and_replayed(self) -> None:
        orders: list[list[int]] = []

        class State:
            def __init__(self) -> None:
                self.lock = _rt.lock()
                self.order: list[int] = []
                self.x = 0

        def setup() -> State:
            s = State()
            orders.append(s.order)
            return s

        def first(s: State) -> None:
            with s.lock:
                s.order.append(0)
                s.x = 1

        def second(s: State) -> None:
            with s.lock:
                s.order.append(1)
                s.x = 2

        result = frontrun.explore(
            setup=setup,
            workers=[first, second],
            invariant=lambda s: s.x == 2,
            preemption_bound=None,
            stop_on_first=False,
            detect_io=False,
            reproduce_on_failure=5,
        )
        assert [1, 0] in orders, f"reversed critical-section order never ran: {orders}"
        assert result.property_holds is False
        assert result.reproduction_successes == result.reproduction_attempts == 5

    def test_raw_lock_ab_ba_deadlock_detected_without_timeout(self) -> None:
        class State:
            def __init__(self) -> None:
                self.a = _rt.lock()
                self.b = _rt.lock()

        def t0(s: State) -> None:
            with s.a:
                with s.b:
                    pass

        def t1(s: State) -> None:
            with s.b:
                with s.a:
                    pass

        result = frontrun.explore(
            setup=State,
            workers=[t0, t1],
            invariant=lambda s: True,
            detect_io=False,
            deadlock_timeout=3.0,
            timeout_per_run=4.0,
            reproduce_on_failure=0,
        )
        assert result.property_holds is False, f"expected deadlock finding, got {result}"
        assert result.explanation is not None and "deadlock" in result.explanation.lower()

    def test_raw_lock_explicit_acquire_and_release(self) -> None:
        class State:
            def __init__(self) -> None:
                self.lock = _rt.lock()
                self.value = 0

        def inc(s: State) -> None:
            s.lock.acquire()
            try:
                tmp = s.value
                s.value = tmp + 1
            finally:
                s.lock.release()

        result = frontrun.explore(
            setup=State,
            workers=[inc, inc],
            invariant=lambda s: s.value == 2,
            preemption_bound=None,
            detect_io=False,
        )
        result.assert_holds()
        assert result.exhausted is True
        assert result.num_explored >= 1

    def test_raw_rlock_reentrant_and_contended(self) -> None:
        class State:
            def __init__(self) -> None:
                self.lock = _rt.rlock()
                self.value = 0

        def inc(s: State) -> None:
            with s.lock:
                with s.lock:
                    tmp = s.value
                    s.value = tmp + 1

        result = frontrun.explore(
            setup=State,
            workers=[inc, inc],
            invariant=lambda s: s.value == 2,
            preemption_bound=None,
            detect_io=False,
        )
        result.assert_holds()
        assert result.exhausted is True
        assert result.num_explored >= 1

    def test_raw_lock_with_random_strategy(self) -> None:
        class State:
            def __init__(self) -> None:
                self.lock = _rt.lock()
                self.value = 0

        def inc(s: State) -> None:
            with s.lock:
                tmp = s.value
                s.value = tmp + 1

        result = frontrun.explore(
            setup=State,
            workers=[inc, inc],
            invariant=lambda s: s.value == 2,
            strategy="random",
            seed=7,
            max_attempts=30,
            detect_io=False,
            deadlock_timeout=2.0,
        )
        result.assert_holds()

    def test_raw_lock_exception_inside_with_releases_cleanly(self) -> None:
        class State:
            def __init__(self) -> None:
                self.lock = _rt.lock()
                self.value = 0

        def failing_inc(s: State) -> None:
            try:
                with s.lock:
                    s.value += 1
                    raise RuntimeError("boom")
            except RuntimeError:
                pass

        def normal_inc(s: State) -> None:
            with s.lock:
                s.value += 1

        result = frontrun.explore(
            setup=State,
            workers=[failing_inc, normal_inc],
            invariant=lambda s: s.value == 2 and not s.lock.locked(),
            preemption_bound=None,
            detect_io=False,
        )
        result.assert_holds()
        assert result.exhausted is True
        assert result.num_explored == 2

    def test_raw_lock_trylock_explored(self) -> None:
        seen_failed_trylock = False

        class State:
            def __init__(self) -> None:
                self.lock = _rt.lock()
                self.work = 0
                self.got_trylock = False

        def holder(s: State) -> None:
            with s.lock:
                s.work = 1

        def trier(s: State) -> None:
            nonlocal seen_failed_trylock
            if s.lock.acquire(blocking=False):
                s.got_trylock = True
                s.lock.release()
            else:
                seen_failed_trylock = True

        result = frontrun.explore(
            setup=State,
            workers=[holder, trier],
            invariant=lambda s: s.got_trylock,
            preemption_bound=None,
            detect_io=False,
        )
        assert seen_failed_trylock, "DPOR should explore trylock failing while raw lock is held"
        assert result.property_holds is False

    def test_raw_lock_trylock_via_call_function_ex(self) -> None:
        """CALL_FUNCTION_EX (``**kwargs`` and ``*args``) must preserve non-blocking trylock args."""
        for mode in ("kwargs", "star_args"):
            seen_failed_trylock = False

            class State:
                def __init__(self) -> None:
                    self.lock = _rt.lock()
                    self.work = 0
                    self.got_trylock = False
                    self.kw: dict[str, bool] = {"blocking": False}
                    self.args: list[bool] = [False]

            def holder(s: State) -> None:
                with s.lock:
                    s.work = 1

            def trier(s: State, _mode: str = mode) -> None:
                nonlocal seen_failed_trylock
                acquired = s.lock.acquire(**s.kw) if _mode == "kwargs" else s.lock.acquire(*s.args)
                if acquired:
                    s.got_trylock = True
                    s.lock.release()
                else:
                    seen_failed_trylock = True

            result = frontrun.explore(
                setup=State,
                workers=[holder, trier],
                invariant=lambda s: s.got_trylock,
                preemption_bound=None,
                detect_io=False,
            )
            assert seen_failed_trylock, f"DPOR missed failed trylock via CALL_FUNCTION_EX ({mode})"
            assert result.property_holds is False, f"DPOR missed race via CALL_FUNCTION_EX ({mode})"

    def test_preexisting_real_condition_explicit_acquire_release(self) -> None:
        class State:
            def __init__(self) -> None:
                with _rt._with_real_threading_primitives():
                    self.cond = _rt.condition()
                self.ready = False
                self.seen = False

        def waiter(s: State) -> None:
            s.cond.acquire()
            try:
                while not s.ready:
                    s.cond.wait()
                s.seen = s.ready
            finally:
                s.cond.release()

        def notifier(s: State) -> None:
            s.cond.acquire()
            try:
                s.ready = True
                s.cond.notify()
            finally:
                s.cond.release()

        result = frontrun.explore(
            setup=State,
            workers=[waiter, notifier],
            invariant=lambda s: s.seen is True,
            preemption_bound=None,
            detect_io=False,
            deadlock_timeout=3.0,
        )
        result.assert_holds()
        assert result.exhausted is True


class TestInPlaceStdlibPrimitivePatching:
    """Pre-existing real Event, Condition, Semaphore, and Queue instances work cooperatively."""

    def test_preexisting_real_event_wait_and_set(self) -> None:
        class State:
            def __init__(self) -> None:
                self.event = _rt.make_event()
                self.data = 0
                self.seen = 0

        def waiter(s: State) -> None:
            s.event.wait()
            s.seen = s.data

        def setter(s: State) -> None:
            s.data = 42
            s.event.set()

        result = frontrun.explore(
            setup=State,
            workers=[waiter, setter],
            invariant=lambda s: s.seen == 42,
            preemption_bound=None,
            detect_io=False,
            deadlock_timeout=3.0,
        )
        result.assert_holds()
        assert result.exhausted is True
        assert result.num_explored >= 1

    def test_preexisting_real_semaphore_and_bounded_semaphore(self) -> None:
        class State:
            def __init__(self) -> None:
                with _rt._with_real_threading_primitives():
                    self.sem = _rt.bounded_semaphore(1)
                self.value = 0

        def inc(s: State) -> None:
            with s.sem:
                tmp = s.value
                s.value = tmp + 1

        result = frontrun.explore(
            setup=State,
            workers=[inc, inc],
            invariant=lambda s: s.value == 2,
            preemption_bound=None,
            detect_io=False,
            deadlock_timeout=3.0,
        )
        result.assert_holds()
        assert result.exhausted is True
        assert result.num_explored >= 1

        # Over-release still raises ValueError on BoundedSemaphore
        with _rt._with_real_threading_primitives():
            bs = _rt.bounded_semaphore(1)
        with pytest.raises(ValueError):
            bs.release()

    def test_preexisting_real_condition_wait_and_notify(self) -> None:
        class State:
            def __init__(self) -> None:
                with _rt._with_real_threading_primitives():
                    self.cond = _rt.condition()
                self.ready = False
                self.seen = False

        def waiter(s: State) -> None:
            with s.cond:
                while not s.ready:
                    s.cond.wait()
                s.seen = s.ready

        def notifier(s: State) -> None:
            with s.cond:
                s.ready = True
                s.cond.notify()

        result = frontrun.explore(
            setup=State,
            workers=[waiter, notifier],
            invariant=lambda s: s.seen is True,
            preemption_bound=None,
            detect_io=False,
            deadlock_timeout=3.0,
        )
        result.assert_holds()
        assert result.exhausted is True
        assert result.num_explored >= 1

    def test_preexisting_real_queue_and_lifo_subclass(self) -> None:
        with _rt._with_real_threading_primitives():

            class CustomLifo(_rt.lifo_queue):  # type: ignore[misc]
                pass

        class State:
            def __init__(self) -> None:
                with _rt._with_real_threading_primitives():
                    self.q: CustomLifo = CustomLifo()
                self.got: list[int] = []

        def consumer(s: State) -> None:
            item = s.q.get()
            s.got.append(item)
            s.q.task_done()

        def producer(s: State) -> None:
            s.q.put(99)
            s.q.join()

        result = frontrun.explore(
            setup=State,
            workers=[consumer, producer],
            invariant=lambda s: s.got == [99],
            preemption_bound=None,
            detect_io=False,
            deadlock_timeout=3.0,
        )
        result.assert_holds()
        assert result.exhausted is True
        assert result.num_explored >= 1

    def test_cooperative_queue_exposes_underlying_queue_attribute(self) -> None:
        """Defect #16: kombu ConnectionPool inspects LifoQueue.queue directly."""
        q: CooperativeQueue = CooperativeQueue()
        q.put("a")
        assert list(q.queue) == ["a"]

        lq: CooperativeLifoQueue = CooperativeLifoQueue()
        lq.put("x")
        lq.put("y")
        assert list(lq.queue) == ["x", "y"]

    def test_stdlib_class_methods_restored_after_unpatch(self) -> None:
        """When patch count drops to 0, real stdlib class methods are restored."""
        import frontrun._cooperative as _coop

        # Remember current patch count (1 under frontrun pytest)
        orig_count = _coop._patch_count
        # Drain to 0 temporarily
        while _coop._patch_count > 0:
            unpatch_locks()
        try:
            orig_event_wait = _rt.event.wait
            orig_cond_wait = _rt.condition.wait
            orig_sem_acq = _rt.semaphore.acquire
            orig_bsem_init = _rt.bounded_semaphore.__init__
            orig_q_get = _rt.queue_.get

            patch_locks()
            assert _rt.event.wait is not orig_event_wait
            assert _rt.condition.wait is not orig_cond_wait
            assert _rt.semaphore.acquire is not orig_sem_acq
            assert _rt.bounded_semaphore.__init__ is not orig_bsem_init
            assert _rt.queue_.get is not orig_q_get

            # Even when threading.Semaphore is patched (Python 3.11 BoundedSemaphore.__init__
            # resolves Semaphore from threading globals), constructing a real BoundedSemaphore
            # must initialize _cond and _initial_value cleanly.
            with _rt._with_real_threading_primitives():
                bs = _rt.bounded_semaphore(1)
            assert hasattr(bs, "_cond")
            with pytest.raises(ValueError):
                bs.release()

            unpatch_locks()
            assert _rt.event.wait is orig_event_wait
            assert _rt.condition.wait is orig_cond_wait
            assert _rt.semaphore.acquire is orig_sem_acq
            assert _rt.bounded_semaphore.__init__ is orig_bsem_init
            assert _rt.queue_.get is orig_q_get
        finally:
            while _coop._patch_count < orig_count:
                patch_locks()

    def test_dpor_still_traces_after_explore_random_on_same_function(self) -> None:
        """Regression for Python 3.12 sys.monitoring local-event staleness across tools.

        Running DPOR (PROFILER_ID), then explore_random (OPTIMIZER_ID), then DPOR
        again on the exact same function must clear/re-install per-code local
        monitoring events so the second DPOR run never silently drops to 0 opcodes.
        """
        import sys

        class Counter:
            def __init__(self) -> None:
                self.value = 0

        def increment(s: Counter) -> None:
            tmp = s.value
            s.value = tmp + 1

        r1 = frontrun.explore(
            setup=Counter,
            workers=[increment, increment],
            invariant=lambda s: True,
            error_on_any_race=True,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert r1.property_holds is False

        r_rand = frontrun.explore_random(
            setup=Counter,
            threads=[increment, increment],
            invariant=lambda s: s.value == 2,
            max_attempts=50,
            seed=42,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert r_rand.property_holds is False

        if hasattr(sys, "monitoring"):
            mon = sys.monitoring
            assert mon.get_local_events(mon.PROFILER_ID, increment.__code__) == 0
            assert mon.get_local_events(mon.OPTIMIZER_ID, increment.__code__) == 0

        r2 = frontrun.explore(
            setup=Counter,
            workers=[increment, increment],
            invariant=lambda s: True,
            error_on_any_race=True,
            detect_io=False,
            reproduce_on_failure=0,
        )
        assert r2.property_holds is False
        assert r2.races_detected is True
