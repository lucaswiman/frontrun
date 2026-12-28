# ruff: noqa: F403, F405

from __future__ import annotations

from contextlib import contextmanager

from frontrun._cooperative import flush_pending_raw_lock_ops as _flush_pending_raw_lock_ops
from frontrun._cooperative import patch_sleep as _patch_sleep
from frontrun._dpor_core import event_wake_sync_id as _event_wake_sync_id
from frontrun._dpor_core.utils import stable_str_key as _stable_str_key
from frontrun._dpor_core.worker import WorkerTarget
from frontrun._opcode_observer import (
    OpcodeTraceHandle,
    install_thread_opcode_trace,
    set_access_sink,
    start_opcode_trace,
    stop_opcode_trace,
    uninstall_thread_opcode_trace,
    unwind_shadow_stack_for_exception,
)
from frontrun._threaded_runner import ThreadWorkerSet, instrumentation_scope, notify_scheduler_timeout
from frontrun._virtual_clock import warn_if_captured_time_reference

from ._shared import *
from ._shared import (
    _append_unique_lock_event,
    _dpor_tls,
    _make_object_key,
    _should_trace_file,
)
from .preload_bridge import _PreloadBridge
from .scheduler import DporScheduler


def _lock_event_schedule_index(scheduler: DporScheduler, thread_id: int, trace_length: int) -> int:
    """Return the reporting actor's schedule slot without rescanning the trace."""
    path_id = scheduler._last_scheduled_path_id_by_thread.get(thread_id)
    return path_id if path_id is not None else max(0, trace_length - 1)


class DporBytecodeRunner:
    """Runs threads under DPOR-controlled bytecode-level interleaving.

    Opcode tracing is delegated to the tracer-backend in
    :mod:`frontrun._opcode_observer`, which picks ``sys.monitoring`` on
    Python 3.12+ and ``sys.settrace`` on 3.11.
    """

    def __init__(
        self,
        scheduler: DporScheduler,
        detect_io: bool = True,
        preload_bridge: _PreloadBridge | None = None,
    ) -> None:
        self.scheduler = scheduler
        self.inspect_native_locks = inspect_native_locks()
        self.detect_io = detect_io
        self._preload_bridge = preload_bridge
        self.threads: list[threading.Thread] = []
        self.errors: dict[int, BaseException] = {}
        self.worker_originated_errors: dict[int, BaseException] = {}
        self.timed_out = False
        self._opcode_handle: OpcodeTraceHandle | None = None

    def patch_scope(self, *, patch_sleep: bool = True):
        # The time.* patch is owned by the driver's clock_scope, held once
        # across setup/run/invariant, rather than churned here per phase.
        return instrumentation_scope(
            [
                (install_wait_for_graph, uninstall_wait_for_graph, True),
                (patch_locks_for_run, unpatch_locks_for_run, True),
                (patch_io, unpatch_io, self.detect_io),
                (patch_sql, unpatch_sql, self.detect_io),
                (patch_redis, unpatch_redis, self.detect_io),
                (_patch_sleep, unpatch_sleep, patch_sleep),
            ]
        )

    def _start_opcode_trace(self) -> None:
        scheduler = self.scheduler
        _detect_io = scheduler._detect_io
        inspect_locks = self.inspect_native_locks

        def _get_tid() -> int | None:
            tid = getattr(_dpor_tls, "thread_id", None)
            if tid is not None and getattr(_dpor_tls, "scheduler", None) is scheduler:
                return tid  # type: ignore[no-any-return]
            return None

        def _on_opcode(code: Any, offset: int, frame: Any, tid: int) -> bool:
            if scheduler._clock_diagnostics:
                warn_if_captured_time_reference(frame)
            return process_opcode_with_coarsening(code, offset, frame, scheduler, tid, _detect_io, inspect_locks)

        def _on_exception_handled(code: Any, offset: int, frame: Any, _tid: int) -> None:
            unwind_shadow_stack_for_exception(code, offset, frame, scheduler)

        self._opcode_handle = start_opcode_trace(
            get_thread_id=_get_tid,
            on_opcode=_on_opcode,
            remove_shadow_stack=scheduler.remove_shadow_stack,
            on_exception_handled=_on_exception_handled,
            inspect_locks=inspect_locks,
            detect_io=_detect_io,
            is_active=lambda: not (scheduler._finished or scheduler._error),
            tool_name="frontrun._dpor",
        )

    def _stop_opcode_trace(self) -> None:
        handle = self._opcode_handle
        if handle is None:
            return
        stop_opcode_trace(handle)
        self._opcode_handle = None

    # --- Thread entry points ---

    def _setup_dpor_tls(self, thread_id: int) -> None:
        """Set up both shared cooperative TLS and DPOR-specific TLS."""
        scheduler = self.scheduler
        scheduler.register_worker_thread()
        engine = scheduler.engine
        execution = scheduler.execution
        engine_lock = scheduler._engine_lock
        # Shared context for cooperative primitives
        set_context(self.scheduler, thread_id)

        # Sync reporter so cooperative Lock/RLock report to the DPOR engine.
        # Must hold the engine_lock to serialise PyO3 &mut self borrows.
        # Also handles block/unblock for cooperative lock spinning:
        #   "lock_wait"    → execution.block_thread  (DPOR skips this thread)
        #   "lock_acquire" → execution.unblock_thread (DPOR can schedule again)
        #   "lock_release" → unblock all waiters for this lock
        # XOR masks matching Rust DporEngine constants for virtual lock objects.
        lock_object_xor = 0x4C4F_434B_4C4F_434B  # "LOCKLOCK"
        lock_release_xor = 0x524C_5345_524C_5345  # "RLSERLSE"
        # Disjoint high-bit domain tags for per-permit Semaphore and per-item
        # Queue sync IDs so they never collide with StableObjectIds or RowLocks.
        sem_permit_tag = 0x5345_4D50_0000_0000  # "SEMP" << 32
        sem_order_xor = 0x5345_4D4F_5244_4552  # "SEMORDER"
        queue_item_tag = 0x5155_4555_0000_0000  # "QUEU" << 32
        queue_get_wait_tag = 0x5147_4554_0000_0000
        queue_put_wait_tag = 0x5150_5554_0000_0000

        def _sem_permit_sync_id(stable_lock_id: int, permit_seq: int) -> int:
            return sem_permit_tag ^ (_stable_str_key(f"sem:{stable_lock_id}:{permit_seq}") & 0x00FF_FFFF_FFFF_FFFF)

        def _queue_item_sync_id(stable_lock_id: int, item_seq: int) -> int:
            return queue_item_tag ^ (_stable_str_key(f"queue:{stable_lock_id}:{item_seq}") & 0x00FF_FFFF_FFFF_FFFF)

        def _execution_schedule_len() -> int:
            sln = getattr(execution, "schedule_len", None)
            return sln if isinstance(sln, int) else len(execution.schedule_trace)

        def _register_lock_in_reverse_map(stable_id: int, lock_obj: object) -> None:
            """Register virtual lock objects in the reverse map for human-readable race info."""
            import frontrun._opcode_observer as _obs

            with _obs._REVERSE_MAP_LOCK:
                rmap = _obs._object_key_reverse_map
                if rmap is None:
                    return
                type_name = type(lock_obj).__name__
                acq_key = stable_id ^ lock_object_xor
                rel_key = stable_id ^ lock_release_xor
                if acq_key not in rmap:
                    rmap[acq_key] = f"{type_name}(id={stable_id}).acquire"
                if rel_key not in rmap:
                    rmap[rel_key] = f"{type_name}(id={stable_id}).release"

        def _record_lock_event_locked(
            schedule_index: int | None, event_type: str, lock_id: int, trace_len: int
        ) -> None:
            """Record a lock event (or deadlock boundary) while holding ``engine_lock``."""
            if scheduler._error is not None:
                if scheduler._deadlock_at is None:
                    scheduler._deadlock_at = trace_len
                return
            if schedule_index is None or scheduler._lock_event_collector is None:
                return
            from frontrun._report import LockEvent as _LockEvent

            lock_event = _LockEvent(
                schedule_index=schedule_index,
                thread_id=thread_id,
                event_type=event_type,
                lock_id=lock_id,
            )
            _append_unique_lock_event(scheduler._lock_event_collector, lock_event)

        def _report_sync_state(obj_key: int, kind: str, path_id: int | None) -> None:
            if path_id is not None and hasattr(engine, "report_first_access_at"):
                engine.report_first_access_at(execution, thread_id, obj_key, kind, path_id)
            else:
                engine.report_first_access(execution, thread_id, obj_key, kind)

        def _sync_reporter(event: str, obj_id: int, lock_obj: object) -> None:
            from frontrun._cooperative import _scheduler_tls

            # A timed-out run has no usable continuation. Let holders release
            # their physical locks and stop waiters retrying a failed probe.
            if isinstance(scheduler._error, TimeoutError):
                if event == "lock_attempt_fail":
                    raise SchedulerAbort("scheduler timed out")
                return

            # Use stable IDs so that lock identifiers are consistent across
            # DPOR executions (each execution creates fresh state via setup(),
            # so raw id() values change).  This is the same mechanism used for
            # shared-object access tracking.
            id_target = getattr(lock_obj, "_stable_id_target", lock_obj)
            stable_lock_id = scheduler._stable_ids.get(id_target)
            _register_lock_in_reverse_map(stable_lock_id, id_target)

            # Set reentrancy guard so that GC-triggered __del__ chains
            # (e.g., redis.Redis.__del__) that acquire cooperative locks
            # will fall back to real blocking instead of re-entering the
            # scheduler.  See defect #7.
            prev_machinery = getattr(_scheduler_tls, "_in_dpor_machinery", False)
            _scheduler_tls._in_dpor_machinery = True
            try:
                if event == "lock_wait":
                    with engine_lock:
                        scheduler._lock_waiters.setdefault(stable_lock_id, set()).add(thread_id)
                        execution.block_thread(thread_id)
                        _trace_len_wait = (
                            _execution_schedule_len() if scheduler._lock_event_collector is not None else 0
                        )
                        _wait_idx = (
                            _lock_event_schedule_index(scheduler, thread_id, _trace_len_wait)
                            if scheduler._lock_event_collector is not None
                            else None
                        )
                        _record_lock_event_locked(_wait_idx, "wait", stable_lock_id, _trace_len_wait)
                    return
                if event == "lock_probe":
                    state_key = _make_object_key(stable_lock_id, "__lock_state__")
                    with engine_lock:
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        _report_sync_state(state_key, "read", _saved_path_id)
                    return
                if event == "lock_acquire":
                    state_key = _make_object_key(stable_lock_id, "__lock_state__")
                    with engine_lock:
                        waiter_set = scheduler._lock_waiters.get(stable_lock_id)
                        if waiter_set is not None and thread_id in waiter_set:
                            waiter_set.discard(thread_id)
                            execution.unblock_thread(thread_id)
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        engine.report_sync(execution, thread_id, "lock_acquire", stable_lock_id, _saved_path_id)
                        _report_sync_state(state_key, "write", _saved_path_id)
                        _trace_len_acq = _execution_schedule_len() if scheduler._lock_event_collector is not None else 0
                        _acq_idx = (
                            _lock_event_schedule_index(scheduler, thread_id, _trace_len_acq)
                            if scheduler._lock_event_collector is not None
                            else None
                        )
                        _record_lock_event_locked(_acq_idx, "acquire", stable_lock_id, _trace_len_acq)
                        new_depth = getattr(_dpor_tls, "lock_depth", 0) + 1
                        _dpor_tls.lock_depth = new_depth
                        scheduler._lock_depth_by_thread[thread_id] = new_depth
                    return
                if event == "lock_release":
                    state_key = _make_object_key(stable_lock_id, "__lock_state__")
                    with engine_lock:
                        waiters = scheduler._lock_waiters.pop(stable_lock_id, set())
                        for waiter in waiters:
                            execution.unblock_thread(waiter)
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        # Record __lock_state__ write BEFORE lock_release advances the
                        # releaser's clock so subsequent acquirers see it as ordered,
                        # while un-acquired Lock.locked() observers still race with it.
                        _report_sync_state(state_key, "write", _saved_path_id)
                        engine.report_sync(execution, thread_id, "lock_release", stable_lock_id, _saved_path_id)
                        _trace_len_rel = _execution_schedule_len() if scheduler._lock_event_collector is not None else 0
                        _rel_idx = (
                            _lock_event_schedule_index(scheduler, thread_id, _trace_len_rel)
                            if scheduler._lock_event_collector is not None
                            else None
                        )
                        _record_lock_event_locked(_rel_idx, "release", stable_lock_id, _trace_len_rel)
                        new_depth = max(0, getattr(_dpor_tls, "lock_depth", 1) - 1)
                        _dpor_tls.lock_depth = new_depth
                        scheduler._lock_depth_by_thread[thread_id] = new_depth
                    return
                if event == "sem_acquire":
                    permit_seq = lock_obj._pop_last_acquire_permit(thread_id)  # type: ignore[attr-defined]
                    with engine_lock:
                        waiter_set = scheduler._lock_waiters.get(stable_lock_id)
                        if waiter_set is not None and thread_id in waiter_set:
                            waiter_set.discard(thread_id)
                            execution.unblock_thread(thread_id)
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        # Always record contention ordering on io_vv so DPOR explores
                        # alternative acquirer orders, while only joining dpor_vv when
                        # consuming a released permit (never for initial permits!).
                        if _saved_path_id is not None and hasattr(engine, "report_io_access_at"):
                            engine.report_io_access_at(
                                execution, thread_id, stable_lock_id ^ sem_order_xor, "write", _saved_path_id
                            )
                        else:
                            engine.report_io_access(execution, thread_id, stable_lock_id ^ sem_order_xor, "write")
                        if permit_seq is not None:
                            permit_sync_id = _sem_permit_sync_id(stable_lock_id, permit_seq)
                            engine.report_sync(execution, thread_id, "lock_acquire", permit_sync_id, _saved_path_id)
                        new_depth = getattr(_dpor_tls, "lock_depth", 0) + 1
                        _dpor_tls.lock_depth = new_depth
                        scheduler._lock_depth_by_thread[thread_id] = new_depth
                    return
                if event == "sem_release":
                    permit_seqs = lock_obj._pop_last_release_permits(thread_id)  # type: ignore[attr-defined]
                    with engine_lock:
                        waiters = scheduler._lock_waiters.pop(stable_lock_id, set())
                        for waiter in waiters:
                            execution.unblock_thread(waiter)
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        for pseq in permit_seqs:
                            permit_sync_id = _sem_permit_sync_id(stable_lock_id, pseq)
                            engine.report_sync(execution, thread_id, "lock_release", permit_sync_id, _saved_path_id)
                        new_depth = max(0, getattr(_dpor_tls, "lock_depth", 1) - 1)
                        _dpor_tls.lock_depth = new_depth
                        scheduler._lock_depth_by_thread[thread_id] = new_depth
                    return
                # Cooperative Event machinery (see CooperativeEvent): waiters
                # engine-block until set().  Wake happens-before edges use
                # per-waiter sync ids (like the virtual clock's wake edges) so
                # each of N waiters gets its own release/acquire pair, and the
                # lock_depth bookkeeping above is deliberately not touched.
                if event == "event_wait":
                    with engine_lock:
                        check_fn = getattr(lock_obj, "_is_set_for_waiter", None)
                        if check_fn(thread_id) if check_fn is not None else lock_obj.is_set():  # type: ignore[attr-defined]
                            # set() already ran (serialized by engine_lock):
                            # blocking now would be a lost wakeup.
                            return
                        scheduler._lock_waiters.setdefault(stable_lock_id, set()).add(thread_id)
                        execution.block_thread(thread_id)
                    return
                if event == "event_publish":
                    # Publish happens-before edges for all peer threads BEFORE
                    # flipping the OS event flag, so fast-path and timed waiters
                    # (including on free-threaded builds) always join our clock.
                    with engine_lock:
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        for peer in range(scheduler.num_threads):
                            if peer != thread_id:
                                engine.report_sync(
                                    execution,
                                    thread_id,
                                    "lock_release",
                                    _event_wake_sync_id(stable_lock_id, peer),
                                    _saved_path_id,
                                )
                    return
                if event == "event_set":
                    with engine_lock:
                        waiters = scheduler._lock_waiters.pop(stable_lock_id, set())
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        for waiter in sorted(waiters):
                            execution.unblock_thread(waiter)
                            engine.report_sync(
                                execution,
                                thread_id,
                                "lock_release",
                                _event_wake_sync_id(stable_lock_id, waiter),
                                _saved_path_id,
                            )
                    with scheduler._condition:
                        scheduler._condition.notify_all()
                    return
                if event in ("event_read", "event_write"):
                    state_key = _make_object_key(stable_lock_id, "__event_state__")
                    with engine_lock:
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        # Use report_first_access_at (non-attribute race, pinned to the
                        # thread's current step) so synthetic event state conflicts drive
                        # DPOR exploration without tripping error_on_any_race=True.
                        _report_sync_state(state_key, "read" if event == "event_read" else "write", _saved_path_id)
                    return
                if event == "event_wake":
                    with engine_lock:
                        waiter_set = scheduler._lock_waiters.get(stable_lock_id)
                        if waiter_set is not None:
                            waiter_set.discard(thread_id)
                        execution.unblock_thread(thread_id)
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        engine.report_sync(
                            execution,
                            thread_id,
                            "lock_acquire",
                            _event_wake_sync_id(stable_lock_id, thread_id),
                            _saved_path_id,
                        )
                    return
                if event in ("queue_state_read", "queue_state_write"):
                    q_key = _make_object_key(stable_lock_id, "__queue_state__")
                    with engine_lock:
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        _report_sync_state(q_key, "read" if event == "queue_state_read" else "write", _saved_path_id)
                    return
                if event == "queue_get_wait":
                    wait_key = queue_get_wait_tag | (stable_lock_id & 0xFFFF_FFFF)
                    with engine_lock:
                        if not lock_obj._is_empty_for_wait():  # type: ignore[attr-defined]
                            return
                        scheduler._lock_waiters.setdefault(wait_key, set()).add(thread_id)
                        execution.block_thread(thread_id)
                    return
                if event == "queue_put_wait":
                    wait_key = queue_put_wait_tag | (stable_lock_id & 0xFFFF_FFFF)
                    with engine_lock:
                        if not lock_obj._is_full_for_wait():  # type: ignore[attr-defined]
                            return
                        scheduler._lock_waiters.setdefault(wait_key, set()).add(thread_id)
                        execution.block_thread(thread_id)
                    return
                if event == "queue_put":
                    q_key = _make_object_key(stable_lock_id, "__queue_state__")
                    item_seq = lock_obj._pop_last_put_seq(thread_id)  # type: ignore[attr-defined]
                    get_wait_key = queue_get_wait_tag | (stable_lock_id & 0xFFFF_FFFF)
                    with engine_lock:
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        _report_sync_state(q_key, "write", _saved_path_id)
                        if item_seq is not None:
                            item_sync_id = _queue_item_sync_id(stable_lock_id, item_seq)
                            engine.report_sync(execution, thread_id, "lock_release", item_sync_id, _saved_path_id)
                        waiters = scheduler._lock_waiters.pop(get_wait_key, set())
                        for waiter in waiters:
                            execution.unblock_thread(waiter)
                    return
                if event == "queue_get":
                    q_key = _make_object_key(stable_lock_id, "__queue_state__")
                    item_seq = lock_obj._pop_last_get_seq(thread_id)  # type: ignore[attr-defined]
                    put_wait_key = queue_put_wait_tag | (stable_lock_id & 0xFFFF_FFFF)
                    with engine_lock:
                        _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                        _report_sync_state(q_key, "write", _saved_path_id)
                        if item_seq is not None:
                            item_sync_id = _queue_item_sync_id(stable_lock_id, item_seq)
                            engine.report_sync(execution, thread_id, "lock_acquire", item_sync_id, _saved_path_id)
                        waiters = scheduler._lock_waiters.pop(put_wait_key, set())
                        for waiter in waiters:
                            execution.unblock_thread(waiter)
                    return
                # Cooperative Condition (real clock): a waiter engine-blocks
                # until a notify() serves its ticket.  No wake edges are
                # reported here -- the waiter re-acquires the condition's
                # lock after the notifier releases it, and that acquire
                # carries the happens-before edge.
                if event == "cond_wait":
                    with engine_lock:
                        if lock_obj._wake_pending(thread_id):  # type: ignore[attr-defined]
                            # notify() already served us (serialized by
                            # engine_lock): blocking now would be a lost wakeup.
                            return
                        scheduler._lock_waiters.setdefault(stable_lock_id, set()).add(thread_id)
                        execution.block_thread(thread_id)
                    return
                if event == "cond_notify":
                    with engine_lock:
                        waiter_set = scheduler._lock_waiters.get(stable_lock_id)
                        if waiter_set:
                            for waiter in sorted(waiter_set):
                                if lock_obj._wake_pending(waiter):  # type: ignore[attr-defined]
                                    waiter_set.discard(waiter)
                                    execution.unblock_thread(waiter)
                    with scheduler._condition:
                        scheduler._condition.notify_all()
                    return
                with engine_lock:
                    _saved_path_id = getattr(_dpor_tls, "_last_path_id", None)
                    engine.report_sync(execution, thread_id, event, stable_lock_id, _saved_path_id)
            finally:
                _scheduler_tls._in_dpor_machinery = prev_machinery

        set_sync_reporter(_sync_reporter)
        # Access sink: exploration records the access trace for possible
        # access-anchored replay; replay schedulers gate racing accesses on
        # the recorded order (defect #20).
        set_access_sink(self.scheduler.on_traced_access)
        # DPOR-specific TLS for _process_opcode (shadow stacks, etc.)
        _dpor_tls.scheduler = self.scheduler
        _dpor_tls.thread_id = thread_id
        _dpor_tls.engine = engine
        _dpor_tls.execution = execution
        _dpor_tls._last_path_id = None  # pinned before scheduling the next actor

        # IO detection: defer I/O reports while this thread is inside locks.
        # If another thread later reaches a real I/O boundary, it will flush
        # these deferred accesses before reporting its own I/O so the race
        # window is preserved without adding spurious paths for threads that
        # only block on the same lock.
        _dpor_tls.lock_depth = 0
        pending_io: list[tuple[int, str, bool]] = []
        _dpor_tls.pending_io = pending_io
        with self.scheduler._condition:
            self.scheduler._lock_depth_by_thread[thread_id] = 0
            self.scheduler._pending_io_by_thread[thread_id] = pending_io

        # Register OS TID → DPOR thread ID mapping for LD_PRELOAD events.
        if self._preload_bridge is not None:
            self._preload_bridge.register_thread(threading.get_native_id(), thread_id)

        from frontrun._io_detection import set_dpor_scheduler, set_dpor_thread_id

        set_dpor_scheduler(self.scheduler)
        set_dpor_thread_id(thread_id)

        if self.detect_io:
            _recorder = scheduler.trace_recorder
            _registered_groups: set[int] = set()

            def _io_reporter(resource_id: str, kind: str) -> None:
                object_key = _stable_str_key(resource_id)
                with scheduler._condition:
                    pending: list[tuple[int, str, bool]] = _dpor_tls.pending_io
                    pending.append((object_key, kind, True))  # synced=True: Python-level I/O respects locks
                # Register resource group for SQL resources so the DPOR engine
                # can skip inline wakeup insertion and rely on deferred notdep
                # processing. This prevents backtrack explosion from intermediate
                # operations on unrelated tables (Defect #15).
                if resource_id.startswith("sql:"):
                    parts = resource_id.split(":")
                    table_group = f"sql:{parts[1]}" if len(parts) >= 2 else resource_id
                    group_key = _stable_str_key(table_group)
                    if object_key not in _registered_groups:
                        with engine_lock:
                            engine.register_resource_group(object_key, group_key)
                        _registered_groups.add(object_key)
                # Record I/O event in the trace for human-readable output
                if _recorder is not None:
                    _frame = sys._getframe(1)
                    # Walk up to find user code (skip frontrun internals)
                    while _frame is not None and not _should_trace_file(_frame.f_code.co_filename):
                        _frame = _frame.f_back
                    if _frame is not None:
                        chain = build_call_chain(_frame, filter_fn=_should_trace_file)
                        _recorder.record(
                            thread_id=thread_id,
                            frame=_frame,
                            opcode="IO",
                            access_type=kind,
                            attr_name=resource_id,
                            call_chain=chain,
                        )

            set_io_reporter(_io_reporter)

    def _teardown_dpor_tls(self) -> None:
        """Clean up both shared and DPOR-specific TLS."""
        if self.inspect_native_locks:
            _flush_pending_raw_lock_ops()
        _tid = getattr(_dpor_tls, "thread_id", None)
        _native_tid = threading.get_native_id()

        # Drain any final native LD_PRELOAD I/O events BEFORE unregistering this
        # thread's native TID (e.g. a trailing os.write() with no subsequent
        # scheduling point or os.close()), then flush all orphaned pending_io.
        if _tid is not None:
            from frontrun._cooperative import _scheduler_tls

            previous_guard = getattr(_scheduler_tls, "_in_dpor_machinery", False)
            _scheduler_tls._in_dpor_machinery = True
            try:
                with self.scheduler._condition:
                    self.scheduler._drain_preload_bridge_unlocked(_tid, native_tid=_native_tid)
                    self.scheduler._flush_pending_io_for_unlocked(_tid, allow_inside_lock=True)
                    self.scheduler._lock_depth_by_thread.pop(_tid, None)
                    self.scheduler._pending_io_by_thread.pop(_tid, None)
            finally:
                _scheduler_tls._in_dpor_machinery = previous_guard

        if self._preload_bridge is not None:
            self._preload_bridge.unregister_thread(_native_tid)

        if self.detect_io:
            set_io_reporter(None)
        from frontrun._io_detection import set_dpor_scheduler, set_dpor_thread_id

        set_dpor_scheduler(None)
        set_dpor_thread_id(None)
        clear_context()
        set_sync_reporter(None)
        set_access_sink(None)
        _dpor_tls.scheduler = None
        _dpor_tls.thread_id = None
        _dpor_tls.engine = None
        _dpor_tls.execution = None
        _dpor_tls.lock_depth = 0
        _dpor_tls.pending_io = []

    @contextmanager
    def _thread_runtime(self, thread_id: int):
        handle = self._opcode_handle
        trace_installed = False
        try:
            self._setup_dpor_tls(thread_id)
            if handle is not None:
                install_thread_opcode_trace(handle)
                trace_installed = True
            yield
        finally:
            if trace_installed and handle is not None:
                uninstall_thread_opcode_trace(handle)
            self._teardown_dpor_tls()
            self.scheduler.mark_done(thread_id)
            self.scheduler.unregister_worker_thread()

    def _run_thread(
        self,
        thread_id: int,
        func: Callable[..., None],
        args: tuple[Any, ...],
    ) -> None:
        try:
            with self._thread_runtime(thread_id):
                func(*args)
        except SchedulerAbort:
            pass  # scheduler already has the error; just exit cleanly
        except BaseException as e:
            if getattr(self.scheduler, "_error", None) is not e:
                self.worker_originated_errors[thread_id] = e
            self.errors[thread_id] = e
            if isinstance(e, Exception):
                self.scheduler.report_error(e)
            else:
                # SystemExit/KeyboardInterrupt raised in a worker thread do not
                # reach the caller automatically. Wake peer workers with an
                # ordinary scheduler error; _raise_recorded_errors re-raises
                # the original BaseException on the driver thread.
                self.scheduler.report_error(RuntimeError(f"worker {thread_id} terminated with {type(e).__name__}"))

    def run(
        self,
        funcs: list[Callable[..., None]],
        args: list[tuple[Any, ...]] | None = None,
        timeout: float = 10.0,
    ) -> None:
        if args is None:
            args = [() for _ in funcs]
        self.timed_out = False

        self._start_opcode_trace()
        run_thread = self._run_thread

        def on_timeout(alive: list[threading.Thread]) -> None:
            self.timed_out = True
            notify_scheduler_timeout(self.scheduler, alive)

        targets = [
            WorkerTarget(worker_id=i, func=run_thread, args=(i, func, tuple(thread_args)))
            for i, (func, thread_args) in enumerate(zip(funcs, args, strict=True))
        ]
        ThreadWorkerSet(name_prefix="dpor", thread_store=self.threads).run(
            targets,
            timeout=timeout,
            on_timeout=on_timeout,
            teardown=self._stop_opcode_trace,
        )

        self._raise_recorded_errors()

    def _raise_recorded_errors(self) -> None:
        """Raise the first genuine worker error, if any.

        A ``TimeoutError`` recorded by one thread must not mask a real failure
        (e.g. an ``AssertionError``) recorded by another thread.  We therefore
        prefer the first non-timeout error and only treat the run as
        timeout-only when *every* recorded error is a ``TimeoutError`` (finding
        4)."""
        if not self.errors:
            return
        for error in self.errors.values():
            if not isinstance(error, TimeoutError):
                raise error
        worker_originated = getattr(self, "worker_originated_errors", None)
        if worker_originated:
            raise next(iter(worker_originated.values()))
