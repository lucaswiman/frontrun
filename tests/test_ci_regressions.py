"""Regression tests for CI failures across Python 3.11/3.12 and integration suites.

Covers:
1. Pre-3.13 container truthiness opcodes (POP_JUMP_IF_FALSE/TRUE, POP_JUMP_FORWARD/BACKWARD_IF_*,
   UNARY_NOT, JUMP_IF_*_OR_POP) when TO_BOOL is not emitted.
2. Python 3.11 async compatibility:
   - _virtual_asyncio_wait_for pause-depth preservation without Task.get_context()
   - _in_real_timed_wait() detection of Python 3.11 asyncio.wait_for's _release_waiter handles
   - frontrun_wait_for running inline without spawning a child Task (prevents 3.11 wait_for
     cancellation swallowing and Condition lock stranding)
3. Nested CooperativeLock / opcode scheduling inside before_io..after_io (redis-py pool lock
   deadlock during both exploration and _IOAnchoredReplayScheduler replay).
4. Abort-time cleanup safety:
   - acquire_row_locks raises SchedulerAbort instead of returning when self._error is set
   - uncontended CooperativeLock/RLock cleanup succeeds under scheduler._error while
     contended locks still raise SchedulerAbort
5. Primary-colset SELECT ... FOR UPDATE emits weak_read bridge so disjoint-row FOR UPDATE +
   UPDATE commutes (exact 2^N Mazurkiewicz traces) while still conflicting with non-primary
   colsets and table-level writes.
"""

from __future__ import annotations

import asyncio
import functools
import os
import sysconfig
import threading
from types import SimpleNamespace
from typing import Any

import pytest

import frontrun
from frontrun import _async_cooperative as async_coop
from frontrun import _async_virtual_timeouts as async_vt
from frontrun import _cooperative as coop
from frontrun import _opcode_observer as obs
from frontrun import _redis_client as redis_client
from frontrun import _sql_cursor as sql_cursor
from frontrun._async_autopause import _in_scheduler_pause, _scheduler_var, _task_id_var
from frontrun._deadlock import DeadlockError, SchedulerAbort
from frontrun._dpor_core import RowLockRegistry
from frontrun._dpor_runtime.scheduler import DporScheduler
from frontrun._io_detection import set_dpor_scheduler, set_dpor_thread_id, set_io_reporter
from frontrun._virtual_clock import VirtualClock
from frontrun.async_scheduler import frontrun_wait_for

# ---------------------------------------------------------------------------
# 1. Pre-3.13 container truthiness opcodes (Python 3.11 / 3.12)
# ---------------------------------------------------------------------------


class TestPre313ContainerBoolOpcodes:
    @pytest.mark.parametrize(
        "opname",
        [
            "POP_JUMP_IF_FALSE",
            "POP_JUMP_IF_TRUE",
            "POP_JUMP_FORWARD_IF_FALSE",
            "POP_JUMP_FORWARD_IF_TRUE",
            "POP_JUMP_BACKWARD_IF_FALSE",
            "POP_JUMP_BACKWARD_IF_TRUE",
            "UNARY_NOT",
            "JUMP_IF_FALSE_OR_POP",
            "JUMP_IF_TRUE_OR_POP",
        ],
    )
    def test_conditional_might_report_on_mutable_container(self, opname: str) -> None:
        assert opname in obs._CONDITIONAL_SHARED_OPCODES
        shadow = obs.ShadowStack()
        shadow.push({})
        assert obs._conditional_opcode_might_report(opname, 0, False, shadow) is True

        shadow_imm = obs.ShadowStack()
        shadow_imm.push(123)
        assert obs._conditional_opcode_might_report(opname, 0, False, shadow_imm) is False

    @pytest.mark.parametrize(
        ("opname", "expected_stack_len"),
        [
            ("POP_JUMP_IF_FALSE", 0),
            ("POP_JUMP_FORWARD_IF_FALSE", 0),
            ("UNARY_NOT", 1),
            ("JUMP_IF_FALSE_OR_POP", 1),
        ],
    )
    def test_process_opcode_reports_container_read(
        self, monkeypatch: pytest.MonkeyPatch, opname: str, expected_stack_len: int
    ) -> None:
        reported: list[tuple[int, int, str]] = []

        class _FakeEngine:
            def report_access(self, _exec: Any, tid: int, obj_key: int, kind: str) -> None:
                reported.append((tid, obj_key, kind))

        container: dict[str, int] = {}
        shadow = obs.ShadowStack()
        shadow.push(container)

        fake_frame = SimpleNamespace(f_code=object(), f_lasti=0, f_locals={}, f_globals={})
        fake_sched = SimpleNamespace(
            engine=_FakeEngine(),
            execution=object(),
            _engine_lock=coop.real_lock(),
            _stable_ids=obs.StableObjectIds(),
            trace_recorder=None,
            _track_dunder_dict_accesses=False,
            get_shadow_stack=lambda _fid: shadow,
        )

        # Single synthetic instruction at offset 0:
        # (op, instr_arg, instr_argval, is_shared, precomputed_effect, is_subscr_binop, is_inplace_binop)
        instr_tuple = (opname, 0, None, True, -1 if opname != "UNARY_NOT" else 0, False, False)
        monkeypatch.setattr(obs, "_get_fast_instructions", lambda _code: {0: instr_tuple})

        obs._process_opcode(fake_frame, fake_sched, 0)

        assert len(reported) == 1, f"{opname} must report a read on mutable container"
        assert reported[0][2] == "read"
        assert len(shadow.stack) == expected_stack_len


# ---------------------------------------------------------------------------
# 2. Python 3.11 async compatibility
# ---------------------------------------------------------------------------


class TestPython311AsyncCompat:
    def test_frontrun_wait_for_runs_inline_without_child_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """frontrun_wait_for must use asyncio.timeout inline (never asyncio.wait_for, which spawns a child Task on 3.11)."""

        def _forbid_wait_for(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("frontrun_wait_for must not delegate to asyncio.wait_for")

        monkeypatch.setattr(asyncio, "wait_for", _forbid_wait_for)

        async def scenario() -> None:
            outer_task = asyncio.current_task()
            seen_task: asyncio.Task[Any] | None = None

            async def probe() -> str:
                nonlocal seen_task
                seen_task = asyncio.current_task()
                return "ok"

            res = await frontrun_wait_for(probe(), timeout=1.0)
            assert res == "ok"
            assert seen_task is outer_task

        asyncio.run(scenario())

    def test_frontrun_wait_for_does_not_swallow_preexisting_cancel_on_expiry(self) -> None:
        """A pending cancel set before frontrun_wait_for must raise CancelledError, not TimeoutError."""

        async def _run() -> str:
            cond = asyncio.Condition()

            async def _inner() -> str:
                async with cond:
                    cur = asyncio.current_task()
                    assert cur is not None
                    cur.cancel()
                    try:
                        await frontrun_wait_for(cond.wait(), timeout=0.0)
                    except TimeoutError:
                        return "timeout"
                    except asyncio.CancelledError:
                        return "cancelled"
                    return "returned"

            return await asyncio.create_task(_inner())

        assert asyncio.run(_run()) == "cancelled"

    def test_in_real_timed_wait_detects_py311_wait_for_release_waiter(self) -> None:
        """_in_real_timed_wait must recognize Python 3.11 wait_for's _release_waiter handles."""

        async def scenario() -> None:
            loop = asyncio.get_running_loop()
            task = asyncio.current_task()
            assert task is not None

            def _release_waiter(waiter: asyncio.Future[None], *_args: Any) -> None:
                if not waiter.done():
                    waiter.set_result(None)

            waiter: asyncio.Future[None] = loop.create_future()
            handle = loop.call_later(5.0, _release_waiter, waiter)
            cb = functools.partial(_release_waiter, waiter)
            task.add_done_callback(cb)
            try:
                assert async_coop._in_real_timed_wait() is True
            finally:
                task.remove_done_callback(cb)
                handle.cancel()

        asyncio.run(scenario())

    def test_virtual_wait_for_elevates_pause_depth_without_task_get_context(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fallback saved_inner_ctx must elevate _in_scheduler_pause even when Task.get_context is absent."""
        # Hide Task.get_context via a proxy wrapper around asyncio.create_task? Even simpler:
        # patch getattr lookup by wrapping the created task? asyncio.wait requires a real Task,
        # so simulate Python 3.11 by removing get_context on a Task subclass via loop.set_task_factory.

        class _NoGetContextTask(asyncio.Task[Any]):
            @property
            def get_context(self) -> Any:  # type: ignore[override]
                raise AttributeError("Task.get_context does not exist on Python 3.11")

        async def scenario() -> None:
            loop = asyncio.get_running_loop()
            prev_factory = loop.get_task_factory()
            loop.set_task_factory(lambda lp, coro, **kw: _NoGetContextTask(coro, loop=lp, **kw))
            try:
                clock = VirtualClock()

                async def _noop_pause(*_a: Any, **_kw: Any) -> None:
                    return None

                sched = SimpleNamespace(
                    virtual_clock=clock,
                    _event_blocked=set(),
                    _error=None,
                    pause=_noop_pause,
                    add_timeout_deadline=lambda *_a, **_kw: None,
                    remove_timeout_deadline=lambda *_a, **_kw: None,
                )
                started = asyncio.Event()
                cleanup_depths: list[int] = []

                async def inner() -> None:
                    started.set()
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        cleanup_depths.append(_in_scheduler_pause.get())
                        await asyncio.sleep(0)
                        raise

                t1 = _scheduler_var.set(sched)
                t2 = _task_id_var.set(0)
                try:
                    base_depth = _in_scheduler_pause.get()
                    task = asyncio.create_task(async_vt._virtual_asyncio_wait_for(inner(), 1.0))
                    await started.wait()
                    await asyncio.sleep(0)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    assert cleanup_depths and cleanup_depths[0] > base_depth
                finally:
                    _task_id_var.reset(t2)
                    _scheduler_var.reset(t1)
            finally:
                loop.set_task_factory(prev_factory)

        asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 3. Nested CooperativeLock & opcode tracing inside before_io..after_io
# ---------------------------------------------------------------------------


def _make_site_packages_sim_redis() -> Any:
    """Build a SimRedis class compiled under _redis_client.__file__ (skipped by opcode tracer)."""
    ns: dict[str, Any] = {
        "_intercept_execute_command": redis_client._intercept_execute_command,
        "threading": threading,
    }
    src = """
class SimRedisWithPoolLock:
    def __init__(self, data, lock):
        self.data = data
        self.lock = lock
    def get(self, k):
        def _do(_s, *a, **kw):
            with _s.lock:
                val = _s.data.get(k)
            with _s.lock:
                return val
        return _intercept_execute_command(_do, self, "GET", k)
    def set(self, k, v):
        def _do(_s, *a, **kw):
            with _s.lock:
                _s.data[k] = v
            with _s.lock:
                return True
        return _intercept_execute_command(_do, self, "SET", k, v)
"""
    exec(compile(src, redis_client.__file__, "exec"), ns)
    return ns["SimRedisWithPoolLock"]


class TestNestedLockInsideBeforeIO:
    def test_redis_pool_lock_inside_before_io_explores_and_replays(self) -> None:
        """Acquiring a CooperativeLock inside before_io..after_io must not deadlock exploration or replay."""
        sim_cls = _make_site_packages_sim_redis()

        class State:
            def __init__(self) -> None:
                self.data = {"k": "0"}
                self.lock = threading.Lock()

        def worker(s: State) -> None:
            r = sim_cls(s.data, s.lock)
            v = int(r.get("k"))
            r.set("k", str(v + 1))

        res = frontrun.explore(
            setup=State,
            workers=[worker, worker],
            invariant=lambda s: s.data["k"] == "2",
            detect_io=True,
            max_executions=10,
            reproduce_on_failure=5,
            deadlock_timeout=2.0,
            timeout_per_run=2.0,
        )
        assert res.property_holds is False, f"expected race detection, got {res!r}"
        assert res.reproduction_attempts == 5
        assert res.reproduction_successes == 5

    def test_traced_python_code_inside_before_io_does_not_deadlock(self) -> None:
        """Traced user code running inside before_io..after_io must not yield away the active IO turn."""

        class TracedFakeRedis:
            def __init__(self) -> None:
                self.data = {"k": "0"}

            def get(self, k: str) -> str:
                return redis_client._intercept_execute_command(lambda _s, *_a, **_kw: _s.data[k], self, "GET", k)

            def set(self, k: str, v: str) -> bool:
                def _do(_s: Any, *_a: Any, **_kw: Any) -> bool:
                    _s.data[k] = v
                    return True

                return redis_client._intercept_execute_command(_do, self, "SET", k, v)

        def worker(s: TracedFakeRedis) -> None:
            v = int(s.get("k"))
            s.set("k", str(v + 1))

        res = frontrun.explore(
            setup=TracedFakeRedis,
            workers=[worker, worker],
            invariant=lambda s: s.data["k"] == "2",
            detect_io=True,
            max_executions=10,
            reproduce_on_failure=3,
            deadlock_timeout=2.0,
            timeout_per_run=2.0,
        )
        assert res.property_holds is False, f"expected race detection, got {res!r}"
        assert res.reproduction_successes == 3

    def test_contended_lock_inside_before_io_still_yields_to_holder(self) -> None:
        """If a lock acquired inside before_io is genuinely held by another thread, DPOR must yield to it."""
        sim_cls = _make_site_packages_sim_redis()

        class State:
            def __init__(self) -> None:
                self.data = {"k": "0"}
                self.lock = threading.Lock()
                self.holder_done = False
                self.io_done = False

        def holder_worker(s: State) -> None:
            with s.lock:
                s.holder_done = True

        def io_worker(s: State) -> None:
            r = sim_cls(s.data, s.lock)
            r.set("k", "1")
            s.io_done = True

        res = frontrun.explore(
            setup=State,
            workers=[holder_worker, io_worker],
            invariant=lambda s: s.holder_done and s.io_done and s.data["k"] == "1",
            detect_io=True,
            max_executions=10,
            deadlock_timeout=2.0,
            timeout_per_run=2.0,
        )
        assert res.property_holds is True, f"contended lock inside before_io must not deadlock: {res!r}"

    def test_gc_finalizer_acquiring_lock_during_after_io_does_not_self_deadlock(self) -> None:
        """A GC __del__ (e.g. redis.Redis.__del__) acquiring a CooperativeLock inside after_io must not self-deadlock."""
        from frontrun._dpor_core import make_dpor_engine

        engine = make_dpor_engine(num_threads=2, preemption_bound=2, max_branches=100, max_executions=10)
        execution = engine.begin_execution()
        sched = DporScheduler(engine, execution, 2, deadlock_timeout=1.0)
        pool_lock = coop.CooperativeLock()

        class _TriggeringList(list[Any]):
            def append(self, item: Any) -> None:
                super().append(item)
                # Simulate cyclic GC finalizing a dead redis.Redis -> ConnectionPool._lock
                with pool_lock:
                    pass

        sched._io_trace = _TriggeringList()

        done = threading.Event()
        err: list[BaseException] = []

        def worker() -> None:
            coop.set_context(sched, 0)
            try:
                sched.after_io(0, "redis:k")
            except BaseException as exc:  # noqa: BLE001
                err.append(exc)
            finally:
                coop.clear_context()
                done.set()

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        assert done.wait(timeout=1.0), "after_io self-deadlocked when GC finalizer acquired CooperativeLock"
        t.join(timeout=1.0)
        assert not err, f"unexpected error: {err}"


# ---------------------------------------------------------------------------
# 4. Abort-time cleanup safety (row locks + uncontended CooperativeLock/RLock)
# ---------------------------------------------------------------------------


class TestAbortCleanupSafety:
    def test_acquire_row_locks_raises_scheduler_abort_when_woken_by_error(self) -> None:
        """A waiter blocked in acquire_row_locks must raise SchedulerAbort when self._error is set."""

        class _FakeExec:
            def block_thread(self, _tid: int) -> None:
                pass

            def unblock_thread(self, _tid: int) -> None:
                pass

        class _Host:
            def __init__(self) -> None:
                self.deadlock_timeout = 2.0
                self._lock = coop.real_lock()
                self._condition = coop.real_condition(self._lock)
                self._engine_lock = coop.real_lock()
                self._finished = False
                self._error: Exception | None = None
                self._current_thread: int | None = 1
                self._threads_done: set[int] = set()
                self._lock_waiters: dict[int, set[int]] = {}
                self._deadlines = SimpleNamespace(is_sleeping=lambda _t: False)
                self.execution = _FakeExec()
                self.engine = SimpleNamespace(report_sync=lambda *_a, **_kw: None)
                self._row_lock_registry = RowLockRegistry()
                self._active_row_locks = self._row_lock_registry._active_row_locks
                self._row_lock_ids = self._row_lock_registry._row_lock_ids
                self._row_lock_blocked: dict[int, int] = {}
                self._active_sync_thread: int | None = None
                self._next_thread_after_sync: int | None = None
                self._row_lock_redirected = False

            acquire_row_locks = DporScheduler.acquire_row_locks
            _row_lock_int_id = DporScheduler._row_lock_int_id
            _engine_block_thread = DporScheduler._engine_block_thread
            _engine_unblock_thread = DporScheduler._engine_unblock_thread

            def _wait_for_row_lock_turn_unlocked(self, _tid: int) -> bool:
                return True

        host = _Host()
        host.acquire_row_locks(0, ["sql:users:id=2"])

        raised: list[BaseException] = []
        entered_wait = threading.Event()

        def waiter() -> None:
            entered_wait.set()
            try:
                host.acquire_row_locks(1, ["sql:users:id=2"])
            except BaseException as exc:
                raised.append(exc)

        t = threading.Thread(target=waiter)
        t.start()
        assert entered_wait.wait(timeout=2.0)
        # Wait until thread 1 is blocked on row lock 2.
        import time

        deadline = time.monotonic() + 2.0
        while 1 not in host._row_lock_blocked and time.monotonic() < deadline:
            time.sleep(0.005)
        assert 1 in host._row_lock_blocked

        with host._condition:
            host._error = DeadlockError("cycle", "0 -> 1 -> 0")
            host._condition.notify_all()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert len(raised) == 1 and isinstance(raised[0], SchedulerAbort), (
            f"waiter must raise SchedulerAbort on abort instead of returning; got {raised!r}"
        )

    def test_uncontended_cooperative_lock_and_rlock_succeed_during_abort_cleanup(self) -> None:
        """Uncontended locks (e.g. pool cleanup locks in __exit__) must succeed when scheduler._error is set."""

        class _AbortSched:
            _error = DeadlockError("cycle", "0 -> 1 -> 0")
            _finished = False

            def before_sync_retry(self, _tid: int) -> bool:
                return False

            def after_sync_retry(self, _tid: int) -> None:
                pass

        lk = coop.CooperativeLock()
        rlk = coop.CooperativeRLock()
        coop.set_context(_AbortSched(), 0)
        try:
            with lk:
                assert lk._lock.locked()
            assert not lk._lock.locked()

            with rlk:
                with rlk:
                    pass
        finally:
            coop.clear_context()


# ---------------------------------------------------------------------------
# 5. Primary-colset SELECT FOR UPDATE bridge kind & disjoint-row trace count
# ---------------------------------------------------------------------------


class TestSelectForUpdateBridgeWeakRead:
    def test_for_update_primary_colset_emits_weak_read_bridge(self) -> None:
        """Primary-colset SELECT ... FOR UPDATE emits weak_read bridge so disjoint UPDATEs commute."""
        events: list[tuple[str, str]] = []
        set_io_reporter(lambda res, kind: events.append((res, kind)))
        sql_cursor.clear_sql_metadata()
        set_dpor_scheduler(object())
        set_dpor_thread_id(0)
        try:
            sql_cursor._report_sql_access("SELECT value FROM maz_trace_test WHERE id = 'row1' FOR UPDATE")
            bridge_kinds = {k for r, k in events if r == "sql:maz_trace_test"}
            assert bridge_kinds == {"weak_read"}, f"expected weak_read bridge, got {events}"

            # Non-primary colset still emits strong write bridge (conflicts with weak_read).
            events.clear()
            sql_cursor._report_sql_access("SELECT value FROM maz_trace_test WHERE email = 'a@b.c'")
            assert ("sql:maz_trace_test", "write") in events
        finally:
            set_dpor_scheduler(None)
            set_dpor_thread_id(None)
            set_io_reporter(None)
            sql_cursor.clear_sql_metadata()

    @pytest.mark.parametrize("n", [2, 3])
    def test_disjoint_rows_select_for_update_plus_update_has_2_to_n_traces(self, n: int) -> None:
        """Two threads doing N per-row (SELECT FOR UPDATE; UPDATE; COMMIT) must explore <= 2^N * 3 traces."""
        driver_code = """
class _FakeCursor:
    def __init__(self, conn):
        self.connection = conn
        self.rowcount = 1
    def execute(self, _op, _params=None):
        return None
    def close(self):
        pass

class _FakeConn:
    def __init__(self):
        self.autocommit = False
    def cursor(self, cursor_factory=None):
        cls = cursor_factory or _FakeCursor
        return cls(self)
    def commit(self):
        pass
    def rollback(self):
        pass
    def close(self):
        pass
"""
        ns: dict[str, Any] = {}
        driver_path = os.path.join(sysconfig.get_path("purelib"), "fake_pg_driver.py")
        exec(compile(driver_code, driver_path, "exec"), ns)
        traced_cur_cls = sql_cursor._make_traced_cursor_class(ns["_FakeCursor"], "pyformat")
        traced_conn_cls = sql_cursor._get_traced_connection_class(ns["_FakeConn"], "pyformat")

        def make_worker(tid: int) -> Any:
            def worker(_state: Any) -> None:
                conn = traced_conn_cls()
                cur = traced_cur_cls(conn)
                for i in range(n):
                    rid = f"row{i + 1}"
                    cur.execute("SELECT value FROM maz_trace_test WHERE id = %s FOR UPDATE", (rid,))
                    cur.execute("UPDATE maz_trace_test SET value = %s WHERE id = %s", (tid, rid))
                    conn.commit()
                cur.close()
                conn.close()

            return worker

        res = frontrun.explore(
            setup=lambda: None,
            workers=[make_worker(0), make_worker(1)],
            invariant=lambda _: True,
            detect_io=True,
            max_executions=(2**n) * 20,
            preemption_bound=None,
            stop_on_first=False,
            warn_nondeterministic_sql=False,
        )
        assert res.property_holds is True
        assert res.num_explored <= (2**n) * 3, f"N={n}: expected <= {(2**n) * 3} traces, got {res.num_explored}"
