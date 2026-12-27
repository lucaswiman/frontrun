"""Red tests for PR #293 review findings in sync DPOR runtime, cooperative primitives, and opcode observer."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest

from frontrun._cooperative import (
    CooperativeCondition,
    CooperativeEvent,
    CooperativeLifoQueue,
    CooperativeLock,
    CooperativeQueue,
    CooperativeRLock,
    CooperativeSemaphore,
    _scheduler_tls,
    clear_context,
    get_sync_reporter,
    set_context,
    set_sync_reporter,
)
from frontrun._dpor_core.engine import PyDporEngine
from frontrun._dpor_runtime.runner import DporBytecodeRunner
from frontrun._dpor_runtime.scheduler import DporScheduler, _IOAnchoredReplayScheduler
from frontrun._opcode_observer import (
    _FAST_INSTR_CACHE,
    _INSTR_CACHE,
    ShadowStack,
    StableObjectIds,
    _process_opcode,
)
from frontrun._real_threading import event as real_event
from frontrun._real_threading import lock as real_lock


class _FakeCode:
    """Weak-referenceable synthetic code object for _process_opcode tests."""

    co_name = "synthetic_fn"
    co_filename = __file__
    co_exceptiontable = b""


class _ConditionOrderMonitor:
    """Wraps scheduler._condition to flag acquiring it while holding a primitive lock."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.watched_label: str = ""
        self.watched_locks: list[tuple[str, Any]] = []
        self.violations: list[tuple[str, str]] = []

    def watch(self, label: str, *named_locks: tuple[str, Any]) -> None:
        self.watched_label = label
        self.watched_locks = list(named_locks)

    def __enter__(self) -> Any:
        for lock_name, lock_obj in self.watched_locks:
            if lock_obj.locked():
                self.violations.append((self.watched_label, lock_name))
        return self._inner.__enter__()

    def __exit__(self, *args: Any) -> Any:
        return self._inner.__exit__(*args)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _RecordingEngineProxy:
    """Thin proxy over PyDporEngine that records report_sync calls."""

    def __init__(self, inner: PyDporEngine) -> None:
        self._inner = inner
        self.sync_calls: list[tuple[str, int]] = []

    def report_sync(
        self,
        execution: Any,
        thread_id: int,
        event: str,
        sync_id: int,
        path_id: int | None = None,
    ) -> Any:
        self.sync_calls.append((event, sync_id))
        return self._inner.report_sync(execution, thread_id, event, sync_id, path_id)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def test_sync_reporter_never_acquires_scheduler_condition_while_holding_primitive_lock() -> None:
    engine = PyDporEngine(1)
    execution = engine.begin_execution()
    assert execution is not None
    scheduler = DporScheduler(engine, execution, num_threads=1, detect_io=False)
    monitor = _ConditionOrderMonitor(scheduler._condition)
    scheduler._condition = monitor  # type: ignore[assignment]

    runner = DporBytecodeRunner(scheduler, detect_io=False)
    runner._setup_dpor_tls(0)
    try:
        lk = CooperativeLock()
        monitor.watch("lock_acquire", ("_hb_lock", lk._hb_lock))
        lk.acquire()
        monitor.watch("lock_release", ("_hb_lock", lk._hb_lock))
        lk.release()

        rlk = CooperativeRLock()
        monitor.watch("rlock_acquire", ("_hb_lock", rlk._hb_lock))
        rlk.acquire()
        monitor.watch("rlock_release", ("_hb_lock", rlk._hb_lock))
        rlk.release()

        sem = CooperativeSemaphore(1)
        monitor.watch("sem_acquire", ("_lock", sem._lock))
        sem.acquire()
        monitor.watch("sem_release", ("_lock", sem._lock))
        sem.release()

        q: CooperativeQueue[int] = CooperativeQueue()
        monitor.watch("queue_put", ("_hb_lock", q._hb_lock))
        q.put(1)
        monitor.watch("queue_get", ("_hb_lock", q._hb_lock))
        assert q.get() == 1

        assert monitor.violations == [], (
            f"scheduler._condition acquired while holding primitive internal lock: {monitor.violations}"
        )
    finally:
        runner._teardown_dpor_tls()
        set_sync_reporter(None)
        clear_context()


@pytest.mark.parametrize("opname", ["JUMP_IF_FALSE_OR_POP", "JUMP_IF_TRUE_OR_POP"])
def test_peek_bool_jump_fallthrough_pops_shadow_stack(opname: str) -> None:
    code = _FakeCode()
    _FAST_INSTR_CACHE[code] = {
        0: (opname, 4, 4, False, 0, False, False),
        2: ("NOP", 0, None, False, 0, False, False),
        4: ("NOP", 0, None, False, 0, False, False),
    }
    _INSTR_CACHE[code] = {
        0: SimpleNamespace(offset=0, opname=opname, arg=4, argval=4, argrepr="to 4", positions=None),  # type: ignore[dict-item]
        2: SimpleNamespace(offset=2, opname="NOP", arg=None, argval=None, argrepr="", positions=None),  # type: ignore[dict-item]
        4: SimpleNamespace(offset=4, opname="NOP", arg=None, argval=None, argrepr="", positions=None),  # type: ignore[dict-item]
    }
    try:
        # Case 1: fallthrough (offset 0 -> offset 2) must pop peeked container.
        engine = PyDporEngine(1)
        execution = engine.begin_execution()
        assert execution is not None
        recorded_reads: list[tuple[int, str]] = []

        class _EngineSpy:
            def __getattr__(self, name: str) -> Any:
                return getattr(engine, name)

            def report_access(self, exc: Any, tid: int, obj_key: int, kind: str) -> Any:
                recorded_reads.append((obj_key, kind))
                return engine.report_access(exc, tid, obj_key, kind)

            def report_first_access(self, exc: Any, tid: int, obj_key: int, kind: str) -> Any:
                recorded_reads.append((obj_key, kind))
                return engine.report_first_access(exc, tid, obj_key, kind)

        shadow = ShadowStack()
        sentinel_below = ("sentinel",)
        container = [1, 2, 3]
        shadow.push(sentinel_below)
        shadow.push(container)

        scheduler = SimpleNamespace(
            engine=_EngineSpy(),
            execution=execution,
            _engine_lock=real_lock(),
            trace_recorder=None,
            _stable_ids=StableObjectIds(),
            _track_dunder_dict_accesses=False,
            get_shadow_stack=lambda _fid: shadow,
        )
        frame = SimpleNamespace(f_code=code, f_lasti=0, f_locals={}, f_globals={})

        _process_opcode(frame, scheduler, 0)
        assert recorded_reads, f"{opname} must report container read on mutable container"

        frame.f_lasti = 2  # fallthrough offset
        _process_opcode(frame, scheduler, 0)
        assert shadow.stack == [sentinel_below], (
            f"{opname} fallthrough must pop peeked operand; got {shadow.stack!r}"
        )

        # Case 2: jump target (offset 0 -> offset 4) must keep peeked container.
        shadow_jump = ShadowStack()
        shadow_jump.push(sentinel_below)
        shadow_jump.push(container)
        scheduler_jump = SimpleNamespace(
            engine=_EngineSpy(),
            execution=execution,
            _engine_lock=real_lock(),
            trace_recorder=None,
            _stable_ids=StableObjectIds(),
            _track_dunder_dict_accesses=False,
            get_shadow_stack=lambda _fid: shadow_jump,
        )
        frame_jump = SimpleNamespace(f_code=code, f_lasti=0, f_locals={}, f_globals={})
        _process_opcode(frame_jump, scheduler_jump, 0)
        frame_jump.f_lasti = 4  # jump target offset
        _process_opcode(frame_jump, scheduler_jump, 0)
        assert shadow_jump.stack == [sentinel_below, container], (
            f"{opname} taken jump must retain peeked operand; got {shadow_jump.stack!r}"
        )
    finally:
        _FAST_INSTR_CACHE.pop(code, None)
        _INSTR_CACHE.pop(code, None)


@pytest.mark.parametrize("kind", ["semaphore", "event", "condition", "queue_get", "queue_put"])
def test_nested_cooperative_wait_inside_io_turn_yields_and_completes(kind: str) -> None:
    engine = PyDporEngine(2)
    execution = engine.begin_execution()
    assert execution is not None
    scheduler = DporScheduler(engine, execution, num_threads=2, deadlock_timeout=1.0, detect_io=False)
    runner = DporBytecodeRunner(scheduler, detect_io=False)

    sem = CooperativeSemaphore(0)
    ev = CooperativeEvent()
    cond = CooperativeCondition()
    cond_ready = False
    q_empty: CooperativeQueue[str] = CooperativeQueue()
    q_full: CooperativeQueue[str] = CooperativeQueue(maxsize=1)
    q_full.put("initial")

    t0_inside_io = real_event()
    t0_done = real_event()
    t1_done = real_event()
    errors: list[BaseException] = []

    def worker0() -> None:
        runner._setup_dpor_tls(0)
        try:
            assert scheduler.before_io(0, "outer")
            try:
                t0_inside_io.set()
                if kind == "semaphore":
                    sem.acquire()
                elif kind == "event":
                    ev.wait()
                elif kind == "condition":
                    with cond:
                        while not cond_ready:
                            cond.wait()
                elif kind == "queue_get":
                    q_empty.get()
                elif kind == "queue_put":
                    q_full.put("second")
            finally:
                scheduler.after_io(0, "outer")
        except BaseException as exc:
            errors.append(exc)
        finally:
            scheduler.mark_done(0)
            runner._teardown_dpor_tls()
            set_sync_reporter(None)
            clear_context()
            t0_done.set()

    def worker1() -> None:
        nonlocal cond_ready
        runner._setup_dpor_tls(1)
        try:
            # Under DPOR, thread 1 cannot run its body while thread 0 holds the
            # exclusive outer IO turn; wait_for_turn(1) blocks until thread 0
            # yields via release_nested_turn(0).
            if not scheduler.wait_for_turn(1):
                return
            if kind == "semaphore":
                sem.release()
            elif kind == "event":
                ev.set()
            elif kind == "condition":
                with cond:
                    cond_ready = True
                    cond.notify_all()
            elif kind == "queue_get":
                q_empty.put("item")
            elif kind == "queue_put":
                q_full.get()
        except BaseException as exc:
            errors.append(exc)
        finally:
            scheduler.mark_done(1)
            runner._teardown_dpor_tls()
            set_sync_reporter(None)
            clear_context()
            t1_done.set()

    t0 = threading.Thread(target=worker0, daemon=True)
    t1 = threading.Thread(target=worker1, daemon=True)
    t0.start()
    try:
        assert t0_inside_io.wait(timeout=1.0), "thread 0 did not enter outer before_io"
        t1.start()
        completed = t0_done.wait(timeout=0.5) and t1_done.wait(timeout=0.5)
        if not completed:
            with scheduler._condition:
                scheduler._error = TimeoutError(f"nested {kind} wait inside before_io failed to yield turn")
                scheduler._condition.notify_all()
        t0.join(timeout=1.0)
        t1.join(timeout=1.0)
        assert completed, f"Nested {kind} wait inside before_io did not yield and complete"
        assert not errors, f"Worker errors: {errors!r}"
        assert scheduler._error is None, f"Scheduler error: {scheduler._error!r}"
    finally:
        with scheduler._condition:
            if scheduler._error is None:
                scheduler._error = TimeoutError("test teardown")
            scheduler._condition.notify_all()
        t0.join(timeout=1.0)
        if t1.is_alive():
            t1.join(timeout=1.0)


@pytest.mark.parametrize("mode", ["dpor_nested_io", "replay_nested_io", "dpor_io_inside_sync"])
def test_nested_before_io_preserves_outer_io_turn(mode: str) -> None:
    if mode == "dpor_nested_io":
        engine = PyDporEngine(2)
        execution = engine.begin_execution()
        assert execution is not None
        scheduler = DporScheduler(engine, execution, num_threads=2, deadlock_timeout=0.3, detect_io=False)
        assert scheduler._current_thread == 0
        assert scheduler.before_io(0, "outer")
        assert scheduler.before_io(0, "inner"), f"Nested before_io failed: {scheduler._error!r}"
        scheduler.after_io(0, "inner")
        assert scheduler._active_io_thread == 0, "Inner after_io cleared outer _active_io_thread"
        scheduler.after_io(0, "outer")
        assert scheduler._active_io_thread is None
    elif mode == "replay_nested_io":
        replay = _IOAnchoredReplayScheduler(
            io_schedule=[(0, "outer")],
            num_threads=2,
            deadlock_timeout=0.3,
            detect_io=False,
        )
        assert replay.before_io(0, "outer")
        assert replay.before_io(0, "inner"), f"Nested replay before_io failed: {replay._error!r}"
        replay.after_io(0, "inner")
        assert replay._active_io_thread == 0, "Inner replay after_io cleared outer _active_io_thread"
        replay.after_io(0, "outer")
        assert replay._active_io_thread is None
    else:
        engine = PyDporEngine(2)
        execution = engine.begin_execution()
        assert execution is not None
        scheduler = DporScheduler(engine, execution, num_threads=2, deadlock_timeout=0.3, detect_io=False)
        assert scheduler.before_sync_retry(0)
        assert scheduler._active_sync_thread == 0
        assert scheduler.before_io(0, "inner_io"), f"before_io inside before_sync_retry failed: {scheduler._error!r}"
        assert scheduler._active_io_thread is None, (
            "Nested before_io inside before_sync_retry must not take over _active_io_thread"
        )
        scheduler.after_io(0, "inner_io")
        assert scheduler._active_sync_thread == 0, "Inner after_io cleared outer _active_sync_thread"
        assert scheduler._current_thread == 0, "Inner after_io relinquished outer sync turn"
        scheduler.after_sync_retry(0)
        assert scheduler._active_sync_thread is None


@pytest.mark.parametrize("method_name", ["before_io", "before_sync_retry", "_report_and_wait"])
def test_in_dpor_machinery_restores_previous_value(method_name: str) -> None:
    engine = PyDporEngine(1)
    execution = engine.begin_execution()
    assert execution is not None
    scheduler = DporScheduler(engine, execution, num_threads=1, detect_io=False)
    scheduler._finished = True

    prev = getattr(_scheduler_tls, "_in_dpor_machinery", False)
    _scheduler_tls._in_dpor_machinery = True
    try:
        if method_name == "before_io":
            assert scheduler.before_io(0, "res") is False
        elif method_name == "before_sync_retry":
            assert scheduler.before_sync_retry(0) is False
        else:
            assert scheduler._report_and_wait(None, 0) is False
        assert _scheduler_tls._in_dpor_machinery is True, (
            f"{method_name} clobbered pre-existing _in_dpor_machinery=True to False"
        )
    finally:
        _scheduler_tls._in_dpor_machinery = prev


def test_lifo_queue_duplicate_item_pops_latest_producer_hb_seq() -> None:
    dummy_scheduler = SimpleNamespace()
    set_context(dummy_scheduler, 0)
    set_sync_reporter(lambda *_args: None)
    try:
        q: CooperativeLifoQueue[object] = CooperativeLifoQueue()
        x = object()
        q._try_put_nowait(x)
        q._try_put_nowait(x)

        seqs = list(q._item_seqs_by_id[id(x)])
        assert len(seqs) == 2
        seq1, seq2 = seqs
        assert seq1 is not None and seq2 is not None and seq1 != seq2

        popped = q._try_get_nowait()
        assert popped is x
        assert q._last_get_seq[0] == seq2, (
            f"CooperativeLifoQueue popped FIFO seq {seq1} instead of LIFO seq {seq2}"
        )
    finally:
        set_sync_reporter(None)
        clear_context()


def test_sem_and_queue_sync_ids_no_16bit_collision() -> None:
    raw_engine = PyDporEngine(1)
    execution = raw_engine.begin_execution()
    assert execution is not None
    engine_proxy = _RecordingEngineProxy(raw_engine)

    class _SeededStableIds:
        def __init__(self) -> None:
            self._ids: dict[int, int] = {}
            self._fallback = StableObjectIds()

        def assign(self, obj: object, sid: int) -> None:
            self._ids[id(obj)] = sid

        def get(self, obj: object) -> int:
            return self._ids.get(id(obj), self._fallback.get(obj))

    seeded = _SeededStableIds()
    scheduler = DporScheduler(
        engine_proxy,  # type: ignore[arg-type]
        execution,
        num_threads=1,
        detect_io=False,
        stable_ids=seeded,  # type: ignore[arg-type]
    )
    runner = DporBytecodeRunner(scheduler, detect_io=False)
    runner._setup_dpor_tls(0)
    reporter = get_sync_reporter()
    assert reporter is not None
    try:
        collisions: list[str] = []

        # Semaphore: stable_lock_id differing by 1 << 16 with same permit_seq.
        class _FakeSem:
            def __init__(self, seq: int) -> None:
                self._seq = seq

            def _pop_last_release_permits(self, _tid: int) -> list[int]:
                return [self._seq]

        sem_a = _FakeSem(1)
        sem_b = _FakeSem(1)
        seeded.assign(sem_a, 1)
        seeded.assign(sem_b, 1 + (1 << 16))
        reporter("sem_release", id(sem_a), sem_a)
        reporter("sem_release", id(sem_b), sem_b)
        sem_lock_ids = [sid for ev, sid in engine_proxy.sync_calls if ev == "lock_release"]
        assert len(sem_lock_ids) == 2
        if sem_lock_ids[0] == sem_lock_ids[1]:
            collisions.append(f"sem stable_lock_id 1 vs 1+(1<<16): {sem_lock_ids}")

        # Semaphore: permit_seq differing by 1 << 16 with same stable_lock_id.
        engine_proxy.sync_calls.clear()
        sem_seq_a = _FakeSem(1)
        sem_seq_b = _FakeSem(1 + (1 << 16))
        seeded.assign(sem_seq_a, 5)
        seeded.assign(sem_seq_b, 5)
        reporter("sem_release", id(sem_seq_a), sem_seq_a)
        reporter("sem_release", id(sem_seq_b), sem_seq_b)
        sem_seq_ids = [sid for ev, sid in engine_proxy.sync_calls if ev == "lock_release"]
        assert len(sem_seq_ids) == 2
        if sem_seq_ids[0] == sem_seq_ids[1]:
            collisions.append(f"sem permit_seq 1 vs 1+(1<<16): {sem_seq_ids}")

        # Queue: stable_lock_id differing by 1 << 16 with same item_seq.
        class _FakeQueue:
            def __init__(self, seq: int) -> None:
                self._seq = seq

            def _pop_last_put_seq(self, _tid: int) -> int:
                return self._seq

        engine_proxy.sync_calls.clear()
        q_a = _FakeQueue(1)
        q_b = _FakeQueue(1)
        seeded.assign(q_a, 1)
        seeded.assign(q_b, 1 + (1 << 16))
        reporter("queue_put", id(q_a), q_a)
        reporter("queue_put", id(q_b), q_b)
        q_lock_ids = [sid for ev, sid in engine_proxy.sync_calls if ev == "lock_release"]
        assert len(q_lock_ids) == 2
        if q_lock_ids[0] == q_lock_ids[1]:
            collisions.append(f"queue stable_lock_id 1 vs 1+(1<<16): {q_lock_ids}")

        # Queue: item_seq differing by 1 << 16 with same stable_lock_id.
        engine_proxy.sync_calls.clear()
        q_seq_a = _FakeQueue(1)
        q_seq_b = _FakeQueue(1 + (1 << 16))
        seeded.assign(q_seq_a, 5)
        seeded.assign(q_seq_b, 5)
        reporter("queue_put", id(q_seq_a), q_seq_a)
        reporter("queue_put", id(q_seq_b), q_seq_b)
        q_seq_ids = [sid for ev, sid in engine_proxy.sync_calls if ev == "lock_release"]
        assert len(q_seq_ids) == 2
        if q_seq_ids[0] == q_seq_ids[1]:
            collisions.append(f"queue item_seq 1 vs 1+(1<<16): {q_seq_ids}")

        assert not collisions, f"16-bit sync ID collisions detected: {collisions}"
    finally:
        runner._teardown_dpor_tls()
        set_sync_reporter(None)
        clear_context()
