"""Engine-driven cross-process coordinator (Phase 2: real DPOR).

Instead of brute-force enumeration (Phase 1), this drives the Rust DPOR engine
so equivalent interleavings are pruned (partial-order reduction) and row-lock
deadlocks are detected via the wait-for graph. The trick: reuse the in-process
:class:`DporScheduler` verbatim, running one local *relay* thread per remote
worker. Each relay translates its worker's socket frames into the exact
``report_and_wait`` / ``acquire_row_locks`` / pending-io sequence a real worker
thread would produce, so the scheduler and engine cannot tell the "threads" are
proxies for separate processes.

Per execution: ``dpor_exploration_iter`` opens a fresh ``PyExecution``; a fresh
``DporScheduler`` drives it; ``setup`` resets the DB; workers are spawned and
relayed; then the invariant/deadlock are checked and the engine advances to the
next execution until the search tree is exhausted.
"""

from __future__ import annotations

import ast
import os
import socket
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from frontrun._certificate import FrontrunInternalError
from frontrun._deadlock import DeadlockError, SchedulerAbort, install_wait_for_graph, uninstall_wait_for_graph
from frontrun._dpor_core import (
    IterationCustomizer,
    LivenessProbe,
    TerminableWorkerSet,
    WorkerSet,
    dpor_exploration_iter,
    make_deadline,
    make_dpor_engine,
)
from frontrun._dpor_runtime._shared import _dpor_tls, _make_object_key
from frontrun._dpor_runtime.scheduler import DporScheduler
from frontrun._opcode_observer import StableObjectIds
from frontrun._sql_db_scope import _normalize_table_identity

from . import protocol as proto
from .coordinator import (
    CrossProcessResult,
    _connection_failure,
    _first_failed_worker_id,
    _launch_error,
    accept_hello_live,
    bind_coordination_listener,
    cleanup_socket_path,
    incomplete_result,
    validate_worker_id,
    worker_targets,
)
from .launch import WorkerSerializationError


class _RelayDporScheduler(DporScheduler):
    """DporScheduler variant for socket relays: no cross-thread pending-io flush.

    In-process, a thread's buffered ``pending_io`` describes accesses that
    already physically happened (deferred I/O), so another thread reaching a
    real I/O boundary must make them visible to the engine — that is what
    ``_flush_other_pending_io_for_current_io_unlocked`` does. An xproc relay's
    buffer instead holds ACCESS frames the worker sends BEFORE executing the
    statement (pre-declarations). Cross-flushing those from another relay's
    turn attributes the not-yet-executed access at that relay's step whenever
    the ACCESS frame wins the OS race against the other worker's grant; the
    engine trace desyncs, the write-write reversal is never seeded into the
    wakeup tree, and the search ends early with a false ok=True. Relay buffers
    are flushed only at their own worker's grant (the own-pending flush inside
    ``before_sync_retry`` / ``report_and_wait`` / ``before_io``), so the
    cross-thread flush must be a no-op here.
    """

    def __init__(self, *args: Any, initial_tree_depth: int = 0, **kwargs: Any) -> None:
        self._initial_tree_depth = initial_tree_depth
        self._early_replay_exit = False
        super().__init__(*args, **kwargs)

    def _flush_other_pending_io_for_current_io_unlocked(self, thread_id: int) -> None:
        return

    def mark_done(self, thread_id: int) -> None:
        if self._initial_tree_depth > 0:
            with self._engine_lock:
                trace = self.execution.schedule_trace
                # DporScheduler pre-schedules step k into schedule_trace BEFORE
                # thread_id executes its operation at step k (which then
                # pre-schedules step k+1). Exiting while len(trace) <=
                # _initial_tree_depth with trace[-1] == thread_id therefore
                # means thread_id terminated without executing that planned
                # replay-prefix step.
                if trace and len(trace) <= self._initial_tree_depth and trace[-1] == thread_id:
                    self._early_replay_exit = True
        super().mark_done(thread_id)


class _RelayNoProgressError(TimeoutError):
    """Relay watchdog expiry after a connected execution stopped progressing."""


def _setup_relay_tls(scheduler: DporScheduler, worker_id: int) -> list[tuple[int, str, bool]]:
    """Install the minimal per-thread state ``DporScheduler`` reads for this relay.

    Mirrors the subset of ``DporBytecodeRunner._setup_dpor_tls`` the scheduler
    needs — a pending-io buffer shared with ``scheduler._pending_io_by_thread``
    and lock-depth bookkeeping — without any of the worker-side SQL/opcode
    patching (that lives in the worker process).
    """
    pending_io: list[tuple[int, str, bool]] = []
    _dpor_tls.scheduler = scheduler
    _dpor_tls.thread_id = worker_id
    _dpor_tls.engine = scheduler.engine
    _dpor_tls.execution = scheduler.execution
    _dpor_tls._last_path_id = None
    _dpor_tls.lock_depth = 0
    _dpor_tls.pending_io = pending_io
    scheduler._lock_depth_by_thread[worker_id] = 0
    scheduler._pending_io_by_thread[worker_id] = pending_io
    return pending_io


def _flush_relay_pending_io(
    scheduler: DporScheduler,
    worker_id: int,
    pending_io: list[tuple[int, str, bool]],
) -> None:
    """Report this relay's buffered accesses to the engine, then clear the buffer.

    Relay-teardown flush only: a worker's trailing access (e.g. one reported
    after its last statement, with no subsequent scheduling point to flush it)
    would otherwise be dropped and the DPOR search would never see it. Every
    in-run flush happens inside the scheduler's own-pending flush at the
    worker's grant (``before_sync_retry`` / ``before_io``), which both
    attributes the access at the worker's own scheduling step and — on the
    ACQUIRE_LOCKS path — records it before ``acquire_row_locks`` reports
    ``lock_acquire``, i.e. OUTSIDE the critical section it precedes (otherwise
    two workers' unlocked writes would look lock-synchronized and DPOR would
    prune the real race).

    Unlike ``DporScheduler._flush_pending_io_for_unlocked`` (whose ``_unlocked``
    contract requires the caller to already hold ``self._condition``), this runs
    from the relay thread without the condition lock — safe because it only
    touches this worker's own buffer and serialises the engine calls on
    ``_engine_lock``.
    """
    if not pending_io:
        return
    for obj_key, io_kind, synced in pending_io:
        with scheduler._engine_lock:
            if synced:
                scheduler.engine.report_synced_io_access(scheduler.execution, worker_id, obj_key, io_kind)
            else:
                scheduler.engine.report_io_access(scheduler.execution, worker_id, obj_key, io_kind)
    pending_io.clear()


def _teardown_relay_tls(scheduler: DporScheduler, worker_id: int) -> None:
    _dpor_tls.scheduler = None
    _dpor_tls.thread_id = None
    _dpor_tls.pending_io = []
    scheduler._lock_depth_by_thread.pop(worker_id, None)
    scheduler._pending_io_by_thread.pop(worker_id, None)


_VALID_ACCESS_KINDS = frozenset({"read", "write", "weak_write", "weak_read"})


def _parse_sql_rid(rid: str) -> tuple[str, str | None, str | None, tuple[str, ...] | None] | None:
    """Parse ``sql:<table>[:history:<t>][:db=<s>][:<pred_key>]``.

    Returns ``(table, temporal, db_scope, colset)`` where ``colset`` is the
    sorted tuple of column names for a row-level predicate, or ``None`` for
    table-level / non-predicate resource IDs.
    """
    if not rid.startswith("sql:"):
        return None
    parts = rid.split(":", 2)
    if len(parts) < 2 or not parts[1]:
        return None
    table = parts[1]
    rest = parts[2] if len(parts) > 2 else ""
    temporal: str | None = None
    db_scope: str | None = None

    if rest.startswith("history:"):
        after_hist = rest[len("history:") :]
        if after_hist.startswith("(("):
            rest = after_hist
        else:
            idx_db = after_hist.find(":db=")
            idx_pred = after_hist.find(":((")
            splits = [i for i in (idx_db, idx_pred) if i >= 0]
            if splits:
                cut = min(splits)
                temporal = after_hist[:cut]
                rest = after_hist[cut + 1 :]
            else:
                temporal = after_hist
                rest = ""

    if rest.startswith("db="):
        after_db = rest[len("db=") :]
        idx_pred = after_db.find(":((")
        if idx_pred >= 0:
            db_scope = after_db[:idx_pred]
            rest = after_db[idx_pred + 1 :]
        else:
            db_scope = after_db
            rest = ""

    colset: tuple[str, ...] | None = None
    if rest.startswith("(("):
        col_names: list[str] | None = None
        try:
            parsed = ast.literal_eval(rest)
        except (ValueError, SyntaxError):
            parsed = None
        if (
            isinstance(parsed, tuple)
            and parsed
            and all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in parsed)
        ):
            col_names = [item[0] for item in parsed]
        else:
            try:
                expr = ast.parse(rest, mode="eval").body
            except SyntaxError:
                expr = None
            if isinstance(expr, ast.Tuple) and expr.elts:
                extracted: list[str] = []
                for elt in expr.elts:
                    if (
                        isinstance(elt, ast.Tuple)
                        and len(elt.elts) == 2
                        and isinstance(elt.elts[0], ast.Constant)
                        and isinstance(elt.elts[0].value, str)
                    ):
                        extracted.append(elt.elts[0].value)
                    else:
                        extracted = []
                        break
                if extracted:
                    col_names = extracted
        if col_names is not None:
            colset = tuple(sorted(col_names))
    return table, temporal, db_scope, colset


def _sql_table_rid(table: str, temporal: str | None, db_scope: str | None) -> str:
    resource = f"sql:{table}"
    if temporal:
        resource = f"{resource}:history:{temporal}"
    if db_scope is not None:
        resource = f"{resource}:db={db_scope}"
    return resource


def _is_valid_access_frame(msg: dict[str, Any]) -> bool:
    rid = msg.get("rid")
    access_kind = msg.get("kind")
    return isinstance(rid, str) and isinstance(access_kind, str) and access_kind in _VALID_ACCESS_KINDS


def _is_valid_acquire_frame(msg: dict[str, Any]) -> bool:
    res = msg.get("res")
    return isinstance(res, list) and all(isinstance(r, str) for r in res)


def _is_valid_release_frame(msg: dict[str, Any]) -> bool:
    res = msg.get("res")
    return res is None or (isinstance(res, list) and all(isinstance(r, str) for r in res))


def _relay_loop(
    scheduler: DporScheduler,
    worker_id: int,
    sock: socket.socket,
    accesses: list[tuple[int, str, str]],
    accesses_lock: threading.Lock,
    worker_errors: dict[int, str],
    unclean: set[int],
    progress: list[float] | None = None,
    recv_timeout: float | None = None,
    completed: set[int] | None = None,
    primary_colsets: dict[tuple[str | None, str], tuple[str, ...]] | None = None,
) -> None:
    """Translate one worker's socket frames into scheduler calls.

    Records the worker id in *unclean* unless the worker reached a clean
    terminal (DONE/ERROR). An abort mid-handshake or a recv timeout leaves the
    worker still running and its socket at an unknown frame boundary; in reuse
    mode the coordinator uses *unclean* to avoid reusing a poisoned connection.

    *progress* is a shared single-element heartbeat: the relay bumps it
    whenever a frame arrives or a grant is issued, and ``_drive_relays`` treats
    relays as hung only when NO relay has made progress for the whole join
    budget (deadlock_timeout bounds silence between steps, not iteration wall
    time). *recv_timeout* (normally ``deadlock_timeout``) bounds each recv:
    when it fires the worker is alive but silent — a statement slower than
    deadlock_timeout or blocking outside frontrun's model — which is reported
    through the scheduler's error slot so ``_evaluate`` diagnoses
    ``failure_kind="timeout"`` with the raise-deadlock_timeout advice, not a
    misleading worker disconnect.
    """
    if recv_timeout is not None and recv_timeout > 0:
        try:
            sock.settimeout(recv_timeout)
        except OSError:
            pass

    def _bump_progress() -> None:
        if progress is not None:
            progress[0] = time.monotonic()

    pending_io = _setup_relay_tls(scheduler, worker_id)
    pending_accesses: list[tuple[int, str, str]] = []
    registered_groups: set[int] = set()
    table_colsets: dict[tuple[str | None, str], tuple[str, ...]] = (
        primary_colsets if primary_colsets is not None else {}
    )
    clean = False
    # True while this worker owns the scheduler turn granted by
    # before_sync_retry: the worker is executing its real driver call, and the
    # arrival of its next frame (or its disconnect) marks that call complete.
    holding_sync_turn = False
    # Resource id held across a BEFORE_IO .. AFTER_IO pair so teardown can
    # release the turn via after_io() if the worker disconnects mid-I/O.
    holding_io_rid: str | None = None

    def publish_pending_accesses() -> None:
        if not pending_accesses:
            return
        with accesses_lock:
            accesses.extend(pending_accesses)
        pending_accesses.clear()

    def _fail_protocol(message: str) -> None:
        with accesses_lock:
            worker_errors[worker_id] = message
        report_error = getattr(scheduler, "report_error", None)
        if callable(report_error):
            report_error(RuntimeError(message))

    try:
        while True:
            try:
                msg = proto.recv_msg(sock)
            except TimeoutError:
                # Socket still open but silent past deadlock_timeout: the
                # worker is alive but its statement overran (or blocked at the
                # DB level, outside frontrun's model). Latch a TimeoutError on
                # the scheduler BEFORE releasing the held turn (the finally
                # does that) so no other relay gets granted and _evaluate's
                # failure_kind="timeout" diagnosis wins over any disconnect /
                # relay-join error.
                report_error = getattr(scheduler, "report_error", None)
                if callable(report_error):
                    report_error(
                        TimeoutError(f"worker {worker_id} sent no frame for {recv_timeout}s while still connected")
                    )
                break
            except OSError:
                msg = None
            if msg is not None:
                _bump_progress()
                msg_kind = msg.get("t")
                if msg_kind == proto.ACCESS:
                    if not _is_valid_access_frame(msg):
                        _fail_protocol(f"malformed frame {msg!r}")
                        break
                    # ACCESS frames declare the next operation. Keep the previous
                    # sync turn until the following non-ACCESS boundary so every
                    # access from one SQL/Redis operation is recorded contiguously.
                    # The pending buffer is flushed when that boundary is granted.
                    rid = msg["rid"]
                    access_kind = msg["kind"]
                    parsed_sql = _parse_sql_rid(rid)
                    if parsed_sql is not None:
                        table, _temporal, db_scope, colset = parsed_sql
                        norm_table = _normalize_table_identity(table)
                        if colset is not None:
                            with scheduler._engine_lock:
                                primary = table_colsets.setdefault((db_scope, norm_table), colset)
                            table_rid = _sql_table_rid(norm_table, None, db_scope)
                            table_key = _make_object_key(hash(table_rid), table_rid)
                            if colset != primary:
                                # Non-primary predicate column set: promote to a
                                # conservative table-level write so cross-column
                                # references to the same physical row conflict.
                                pending_io.append((table_key, "write", True))
                            else:
                                # Primary column set: emit a weak bridge
                                # matching _sql_cursor so mismatched non-primary
                                # writes and table-level reads/writes conflict
                                # while preserving disjoint-row independence.
                                bridge_kind = "weak_write" if access_kind in ("write", "weak_write") else "weak_read"
                                pending_io.append((table_key, bridge_kind, True))
                            if table_key not in registered_groups:
                                table_group = f"sql:{norm_table}"
                                group_key = hash(table_group) & 0xFFFFFFFFFFFFFFFF
                                with scheduler._engine_lock:
                                    scheduler.engine.register_resource_group(table_key, group_key)
                                registered_groups.add(table_key)
                    obj_key = _make_object_key(hash(rid), rid)
                    pending_io.append((obj_key, access_kind, True))  # synced=True: Python-level SQL/Redis
                    pending_accesses.append((worker_id, rid, access_kind))
                    # Register the resource's table group with the engine once
                    # per obj_key (Defect #15). Gate the parse/hash on the
                    # membership check so a recurring access doesn't re-split
                    # and re-hash.
                    if rid.startswith("sql:") and obj_key not in registered_groups:
                        if parsed_sql is not None:
                            table_group = f"sql:{_normalize_table_identity(parsed_sql[0])}"
                        else:
                            parts = rid.split(":")
                            table_group = f"sql:{_normalize_table_identity(parts[1])}" if len(parts) >= 2 else rid
                        group_key = hash(table_group) & 0xFFFFFFFFFFFFFFFF
                        with scheduler._engine_lock:
                            scheduler.engine.register_resource_group(obj_key, group_key)
                        registered_groups.add(obj_key)
                    continue
                if msg_kind == proto.ACQUIRE_LOCKS and not _is_valid_acquire_frame(msg):
                    _fail_protocol(f"malformed frame {msg!r}")
                    _reply(sock, False)
                    break
                if msg_kind == proto.RELEASE_LOCKS and not _is_valid_release_frame(msg):
                    _fail_protocol(f"malformed frame {msg!r}")
                    break
                if msg_kind in (proto.BEFORE_IO, proto.AFTER_IO) and not isinstance(msg.get("rid"), str):
                    _fail_protocol(f"malformed frame {msg!r}")
                    if msg_kind == proto.BEFORE_IO:
                        _reply(sock, False)
                    break
            if holding_sync_turn:
                # The worker owns the sync turn granted by before_sync_retry.
                # Row-lock acquire/release frames inside a bracketed SQL turn
                # (REPORT_AND_WAIT -> ACQUIRE_LOCKS/RELEASE_LOCKS -> AFTER_SYNC)
                # are part of that same atomic operation and must NOT drop the
                # turn prematurely.
                next_kind = msg.get("t") if msg is not None else None
                if next_kind == proto.ACQUIRE_LOCKS:
                    assert msg is not None
                    try:
                        scheduler.acquire_row_locks(worker_id, list(msg["res"]))
                    except SchedulerAbort:
                        scheduler.after_sync_retry(worker_id)
                        holding_sync_turn = False
                        _reply(sock, False)
                        break
                    with scheduler._condition:
                        aborted = bool(scheduler._finished or scheduler._error is not None)
                    if aborted:
                        scheduler.after_sync_retry(worker_id)
                        holding_sync_turn = False
                        _reply(sock, False)
                        break
                    _bump_progress()
                    _reply(sock, True)
                    continue
                if next_kind == proto.RELEASE_LOCKS:
                    assert msg is not None
                    _flush_relay_pending_io(scheduler, worker_id, pending_io)
                    publish_pending_accesses()
                    scheduler.release_row_locks(worker_id, msg.get("res"))
                    continue
                # The statement the last grant covered has finished executing
                # (the worker sent AFTER_SYNC, its next blocking boundary, or a
                # terminal/disconnect); release the held turn so the precomputed
                # next worker can run. ACCESS declarations followed by a new
                # blocking boundary belong to that *next* transition and must
                # remain pending until its own grant.
                if next_kind not in (proto.REPORT_AND_WAIT, proto.ACQUIRE_LOCKS, proto.BEFORE_IO):
                    _flush_relay_pending_io(scheduler, worker_id, pending_io)
                    publish_pending_accesses()
                scheduler.after_sync_retry(worker_id)
                holding_sync_turn = False
            if msg is None:
                with accesses_lock:
                    worker_errors[worker_id] = "worker disconnected"
                report_error = getattr(scheduler, "report_error", None)
                if callable(report_error):
                    report_error(RuntimeError(f"worker {worker_id} disconnected"))
                break
            kind = msg.get("t")
            if kind == proto.REPORT_AND_WAIT:
                # Take the turn (flushing this worker's buffered pre-declared
                # accesses at its own step, inside before_sync_retry) and HOLD
                # it: the worker executes its real statement after the grant,
                # and the turn is released only when its next frame arrives.
                granted = scheduler.before_sync_retry(worker_id)
                _bump_progress()
                if granted:
                    publish_pending_accesses()
                else:
                    pending_io.clear()
                    pending_accesses.clear()
                _reply(sock, granted)
                if not granted:
                    break
                holding_sync_turn = True
            elif kind == proto.AFTER_SYNC:
                # The holding-turn block above already released the turn.
                # SQL uses this explicit completion frame so another user
                # thread cannot masquerade as the prior driver's completion.
                pass
            elif kind == proto.ACQUIRE_LOCKS:
                # Unbracketed direct-proxy ACQUIRE_LOCKS: take and hold the
                # scheduling turn through the modeled row-lock acquire so
                # buffered accesses flush with the thread's PRE-lock
                # happens-before before lock_acquire is recorded.
                if not scheduler.before_sync_retry(worker_id):
                    pending_io.clear()
                    pending_accesses.clear()
                    _reply(sock, False)
                    break
                holding_sync_turn = True
                try:
                    scheduler.acquire_row_locks(worker_id, list(msg["res"]))
                except SchedulerAbort:
                    pending_io.clear()
                    pending_accesses.clear()
                    scheduler.after_sync_retry(worker_id)
                    holding_sync_turn = False
                    _reply(sock, False)
                    break
                # acquire_row_locks() can also return early without raising
                # SchedulerAbort when a peer aborted/finished the scheduler
                # while this relay was waiting on a contended row lock. Never
                # send GRANT into an aborted run.
                with scheduler._condition:
                    aborted = bool(scheduler._finished or scheduler._error is not None)
                if aborted:
                    pending_io.clear()
                    pending_accesses.clear()
                    scheduler.after_sync_retry(worker_id)
                    holding_sync_turn = False
                    _reply(sock, False)
                    break
                publish_pending_accesses()
                # Keep the turn: the worker performs the real (locked) driver
                # call after this grant; released when its next frame arrives.
                _bump_progress()
                _reply(sock, True)
            elif kind == proto.RELEASE_LOCKS:
                scheduler.release_row_locks(worker_id, msg.get("res"))
            elif kind == proto.BEFORE_IO:
                rid = msg["rid"]
                scheduler.before_io(worker_id, rid)
                # The turn was granted iff before_io made this worker the active
                # IO thread; read it under the condition lock rather than racing
                # on _finished/_error, which other relays mutate.
                with scheduler._condition:
                    granted = scheduler._active_io_thread == worker_id
                _bump_progress()
                if granted:
                    holding_io_rid = rid
                    publish_pending_accesses()
                else:
                    pending_io.clear()
                    pending_accesses.clear()
                _reply(sock, granted)
                if not granted:
                    break
            elif kind == proto.AFTER_IO:
                rid = msg["rid"]
                scheduler.after_io(worker_id, rid)
                holding_io_rid = None
            elif kind == proto.DONE:
                clean = True
                # Pass-certificate evidence: the worker body ran to completion
                # (only a clean DONE counts; ERROR is a clean terminal but not
                # a completed body).
                if completed is not None:
                    with accesses_lock:
                        completed.add(worker_id)
                break
            elif kind == proto.ERROR:
                message = str(msg.get("msg", "worker error"))
                with accesses_lock:
                    worker_errors[worker_id] = message
                scheduler.report_error(RuntimeError(message))
                clean = not bool(msg.get("fatal", False))
                break
            else:
                message = f"unsupported or malformed frame {msg!r}"
                with accesses_lock:
                    worker_errors[worker_id] = message
                report_error = getattr(scheduler, "report_error", None)
                if callable(report_error):
                    report_error(RuntimeError(message))
                break
    except SchedulerAbort:
        # Expected cooperative unwind: the scheduler already owns the root
        # deadlock/timeout/peer error and will surface that diagnosis.
        pass
    except BaseException as exc:
        message = f"relay failed: {type(exc).__name__}: {exc}"
        with accesses_lock:
            worker_errors[worker_id] = message
        try:
            scheduler.report_error(RuntimeError(message))
        except Exception:
            # The relay failure is already recorded in ``worker_errors``; a
            # secondary failure while notifying the scheduler must not mask it.
            # Narrowed from ``BaseException`` so KeyboardInterrupt/SystemExit
            # still propagate.
            pass
    finally:
        # Flush trailing buffered accesses only if the worker reached a clean
        # DONE or already owns a granted turn; denied/aborted requests never
        # executed and must not publish unexecuted accesses.
        if clean or holding_sync_turn or holding_io_rid is not None:
            _flush_relay_pending_io(scheduler, worker_id, pending_io)
            publish_pending_accesses()
        else:
            pending_io.clear()
            pending_accesses.clear()
        if holding_io_rid is not None:
            scheduler.after_io(worker_id, holding_io_rid)
            holding_io_rid = None
        if holding_sync_turn:
            scheduler.after_sync_retry(worker_id)
            holding_sync_turn = False
        if not clean:
            with accesses_lock:
                unclean.add(worker_id)
        _teardown_relay_tls(scheduler, worker_id)
        scheduler.mark_done(worker_id)


def _reply(sock: socket.socket, granted: bool) -> None:
    try:
        proto.send_msg(sock, {"t": proto.GRANT if granted else proto.ABORT})
    except OSError:
        pass


class _TotalTimeoutExpiredError(Exception):
    """total_timeout expired while an execution was in flight.

    Deliberately NOT a TimeoutError subclass: the exploration loop's
    ``except (TimeoutError, OSError)`` maps those to a ``worker_error``
    connection-failure result, whereas a total_timeout expiry is a clean
    truncation of the search (``exhausted=False``), not a workload failure.
    """


def _accept_hello_before_total_deadline(
    listener: socket.socket,
    worker_set: WorkerSet,
    handles: Any,
    connect_budget: float,
    total_deadline: float | None,
    total_timeout: float | None,
) -> tuple[socket.socket, int]:
    """Accept one worker without letting startup overrun ``total_timeout``."""
    budget = connect_budget
    if total_deadline is not None:
        remaining = total_deadline - time.monotonic()
        if remaining <= 0:
            raise _TotalTimeoutExpiredError(f"total_timeout={total_timeout}s expired during worker startup")
        budget = min(budget, remaining)
    try:
        return accept_hello_live(listener, worker_set, handles, budget)
    except TimeoutError:
        if total_deadline is not None and time.monotonic() >= total_deadline:
            raise _TotalTimeoutExpiredError(f"total_timeout={total_timeout}s expired during worker startup") from None
        raise


def _serialization_failure(exc: Exception, iterations: int) -> CrossProcessResult:
    """A worker/state couldn't be serialised for a subprocess: report cleanly.

    ``_dumps_worker`` raises :class:`WorkerSerializationError` (payload even
    dill cannot serialise, or dill missing); it surfaces from
    ``worker_set.launch(...)`` / ``iter_start_message(...)`` inside the
    exploration loop. Return the same structured ``worker_error`` result the
    connection-failure path uses instead of letting a bare exception escape,
    while still surfacing the clear message.
    """
    return CrossProcessResult(
        ok=False,
        iterations=iterations,
        exhausted=False,
        failure=f"worker serialization failed: {type(exc).__name__}: {exc}",
        failure_kind="worker_error",
    )


class DporCrossProcessCoordinator:
    """Engine-driven cross-process DPOR coordinator.

    With ``reuse_workers=True``, a deadlock or aborted worker poisons the
    persistent protocol stream. Process-backed worker sets are forcibly
    retired and freshly launched before exploration continues. In-process
    thread test backends cannot be killed safely and therefore stop instead.
    """

    def __init__(
        self,
        *,
        num_workers: int,
        socket_path: str | None = None,
        deadlock_timeout: float = 5.0,
        preemption_bound: int | None = 2,
        max_executions: int | None = None,
        max_branches: int = 100_000,
        total_timeout: float | None = None,
        stop_on_first: bool = True,
        search: str | None = None,
        reuse_workers: bool = False,
    ) -> None:
        self.num_workers = num_workers
        self.deadlock_timeout = deadlock_timeout
        # Overall budget for a worker to connect and send HELLO; also the
        # no-progress backstop in _drive_relays. Generous vs deadlock_timeout
        # because process spawn is slow.
        self._connect_budget = deadlock_timeout * 2 + 10.0
        self.preemption_bound = preemption_bound
        self.max_executions = max_executions
        self.max_branches = max_branches
        self.total_timeout = total_timeout
        self.stop_on_first = stop_on_first
        self.search = search
        self.reuse_workers = reuse_workers
        self._own_dir: str | None = None
        self._socket_bound = False
        if socket_path is None:
            self._own_dir = tempfile.mkdtemp(prefix="frontrun-xproc-")
            socket_path = os.path.join(self._own_dir, "s")
        self._relay_no_progress_budget = self._connect_budget
        self._active_primary_colsets: dict[tuple[str | None, str], tuple[str, ...]] | None = None
        self.socket_path = socket_path

    def explore(
        self,
        *,
        worker_set: WorkerSet,
        setup: Callable[[], Any],
        invariant: Callable[[], bool],
    ) -> CrossProcessResult:
        try:
            engine = make_dpor_engine(
                num_threads=self.num_workers,
                preemption_bound=self.preemption_bound,
                max_branches=self.max_branches,
                max_executions=self.max_executions,
                search=self.search,
            )
        except BaseException:
            # Engine construction (e.g. an invalid search=) raises before the
            # listener/try-finally below is armed; without this the mkdtemp'd
            # socket directory from __init__ leaks on every failed call.
            self._cleanup_socket()
            raise
        engine_lock = threading.Lock()
        stable_ids = StableObjectIds()
        primary_colsets: dict[tuple[str | None, str], tuple[str, ...]] = {}
        self._active_primary_colsets = primary_colsets
        deadline = make_deadline(self.total_timeout)

        try:
            listener = bind_coordination_listener(
                self.socket_path, self.num_workers, self._connect_budget, self._cleanup_socket
            )
            self._socket_bound = True
        except BaseException:
            self._cleanup_socket()
            raise
        install_wait_for_graph()

        persistent_handles: Any = None
        persistent_socks: dict[int, socket.socket] = {}
        persistent_poisoned = False
        num_explored = 0
        in_flight_truncated = False
        # A preemption-bounded search (the default, preemption_bound=2) only
        # traverses the bounded tree — schedules needing more preemptions are
        # never scheduled — so exhausted=True (documented as "the search space
        # was fully covered") is reserved for a genuinely unbounded search,
        # mirroring how max_executions / total_timeout truncation demotes it.
        exhausted = self.preemption_bound is None
        first_failure: CrossProcessResult | None = None
        # Every failing execution as (execution_number, schedule), mirroring
        # thread-mode InterleavingResult.failures — with stop_on_first=False
        # later failing schedules must not be discarded.
        failures: list[tuple[int, list[int]]] = []
        # Pass-certificate evidence: workers observed to send a clean DONE in
        # at least one counted iteration; and, when the search was truncated,
        # the machine-readable cause (feeds the inconclusive reason for
        # zero-iteration ok results).
        workers_ran = [False] * self.num_workers
        truncation: str | None = None
        try:
            for step in dpor_exploration_iter(
                engine=engine,
                engine_lock=engine_lock,
                stable_ids=stable_ids,
                total_deadline=deadline,
            ):
                # Initial persistent launch, and fresh launch after a poisoned
                # process set was forcibly retired at the previous boundary.
                if self.reuse_workers and persistent_handles is None:
                    try:
                        persistent_handles = worker_set.launch(
                            worker_targets(self.socket_path, list(range(self.num_workers)))
                        )
                        # A partially connected set cannot be shut down through
                        # the protocol: children that never completed HELLO have
                        # no coordinator socket. Treat it as poisoned until every
                        # expected connection has been accepted.
                        persistent_poisoned = True
                    except WorkerSerializationError as exc:
                        return replace(_serialization_failure(exc, num_explored), failures=failures)
                    try:
                        for _ in range(self.num_workers):
                            sock, wid = _accept_hello_before_total_deadline(
                                listener,
                                worker_set,
                                persistent_handles,
                                self._connect_budget,
                                deadline,
                                self.total_timeout,
                            )
                            validate_worker_id(wid, self.num_workers, persistent_socks, sock)
                            persistent_socks[wid] = sock
                        persistent_poisoned = False
                    except _TotalTimeoutExpiredError as exc:
                        exhausted = False
                        truncation = str(exc)
                        break
                    except (TimeoutError, OSError) as exc:
                        return replace(
                            _connection_failure(_launch_error(worker_set, persistent_handles, exc), num_explored),
                            failures=failures,
                        )

                execution = step.execution
                with engine_lock:
                    initial_tree_depth = int(engine.tree_depth)
                scheduler = _RelayDporScheduler(
                    engine,
                    execution,
                    self.num_workers,
                    engine_lock=engine_lock,
                    deadlock_timeout=self.deadlock_timeout,
                    detect_io=True,
                    stable_ids=stable_ids,
                    initial_tree_depth=initial_tree_depth,
                )
                accesses: list[tuple[int, str, str]] = []
                worker_errors: dict[int, str] = {}
                unclean: set[int] = set()
                completed: set[int] = set()
                setup()  # reset external state before each interleaving
                try:
                    if self.reuse_workers:
                        # Until the reused run returns cleanly, any exception
                        # means its protocol/process state is unsafe to retain.
                        persistent_poisoned = True
                        self._run_reused(
                            persistent_socks,
                            worker_set,
                            scheduler,
                            accesses,
                            worker_errors,
                            unclean,
                            deadline,
                            completed,
                        )
                        persistent_poisoned = bool(unclean)
                    else:
                        self._run_spawned(
                            listener,
                            worker_set,
                            scheduler,
                            accesses,
                            worker_errors,
                            unclean,
                            deadline,
                            completed,
                        )
                except _TotalTimeoutExpiredError as exc:
                    # The in-flight execution was truncated by the user's time
                    # budget: nothing about it was verified, so it neither
                    # counts as explored nor as a failure — and the overall
                    # verdict is inconclusive (unless an earlier failure exists).
                    in_flight_truncated = True
                    exhausted = False
                    truncation = str(exc)
                    break
                except _RelayNoProgressError:
                    # The watchdog latched its TimeoutError on the scheduler;
                    # use the common evaluation path below to classify it.
                    pass
                except (TimeoutError, OSError) as exc:
                    enriched = (
                        _launch_error(worker_set, persistent_handles, exc)
                        if self.reuse_workers and persistent_handles is not None
                        else exc
                    )
                    return replace(_connection_failure(enriched, num_explored + 1), failures=failures)
                except WorkerSerializationError as exc:
                    # A dill serialisation failure in worker_set.launch(...) /
                    # iter_start_message(...) — surface it as a structured
                    # worker_error rather than a bare exception. Anything
                    # broader (a generic TypeError from launch machinery) is a
                    # bug and must propagate rather than be mislabeled.
                    return replace(_serialization_failure(exc, num_explored), failures=failures)
                result = self._evaluate(
                    execution,
                    scheduler,
                    engine_lock,
                    invariant,
                    worker_errors,
                    accesses,
                    num_explored + 1,
                    engine=engine,
                    initial_tree_depth=initial_tree_depth,
                )
                if result is not None:
                    if result.ok is None:
                        if first_failure is not None:
                            return replace(first_failure, iterations=num_explored, exhausted=False, failures=failures)
                        return replace(result, iterations=num_explored, failures=failures)
                    num_explored += 1
                    if result.failing_schedule is not None:
                        failures.append((num_explored, list(result.failing_schedule)))
                    if self.stop_on_first:
                        return replace(result, failures=failures)
                    if first_failure is None:
                        first_failure = result
                    # An aborted execution (deadlock or worker error) unwinds
                    # before its remaining accesses seed the wakeup tree.
                    if result.failure_kind in ("deadlock", "worker_error"):
                        exhausted = False
                else:
                    num_explored += 1
                    for wid in completed:
                        workers_ran[wid] = True

                # A worker aborted mid-iteration leaves its persistent stream
                # at an unknown frame boundary. Processes are safely killable:
                # retire the whole set now and launch fresh workers if the
                # engine has another execution. Python threads are not, so an
                # internal thread-backed reuse test stops rather than leaking a
                # poisoned actor into the next schedule.
                if self.reuse_workers and unclean:
                    if isinstance(worker_set, TerminableWorkerSet):
                        for sock in persistent_socks.values():
                            try:
                                sock.close()
                            except OSError:
                                pass
                        persistent_socks.clear()
                        handles_to_terminate = persistent_handles
                        persistent_handles = None
                        persistent_poisoned = False
                        worker_set.terminate(handles_to_terminate, self.deadlock_timeout)
                    else:
                        in_flight_truncated = True
                        exhausted = False
                        truncation = (
                            "reused worker became unclean after an incomplete execution and cannot be terminated safely"
                        )
                        break
            else:
                # The iterator ended on its own. That is only genuine exhaustion
                # if no bound truncated the search: next_execution() returns False
                # identically for an empty wakeup tree and a hit max_executions cap
                # (engine.rs), and the iterator also stops on total_timeout. Report
                # exhausted honestly so a bounded run doesn't over-claim coverage.
                if self.max_executions is not None and num_explored >= self.max_executions:
                    exhausted = False
                    truncation = f"max_executions={self.max_executions} reached before the search space was covered"
                elif deadline is not None and time.monotonic() > deadline:
                    exhausted = False
                    truncation = f"total_timeout={self.total_timeout}s expired before the search space was covered"
            if first_failure is not None:
                return replace(first_failure, iterations=num_explored, exhausted=exhausted, failures=failures)
            if self.reuse_workers and persistent_handles is not None and not persistent_poisoned:
                handles_to_reap = persistent_handles
                persistent_handles = None
                for sock in persistent_socks.values():
                    try:
                        proto.send_msg(sock, {"t": proto.SHUTDOWN})
                    except OSError:
                        pass
                    try:
                        sock.close()
                    except OSError:
                        pass
                persistent_socks.clear()
                alive = worker_set.join(handles_to_reap, self.deadlock_timeout)
                if isinstance(worker_set, LivenessProbe):
                    if alive:
                        detail = worker_set.diagnose(handles_to_reap) or "still alive after join timeout"
                        return CrossProcessResult(
                            ok=False,
                            iterations=num_explored,
                            exhausted=False,
                            failure=f"reused worker did not exit cleanly after SHUTDOWN ({detail})",
                            failure_kind="worker_error",
                            failures=failures,
                        )
                    if worker_set.any_exited(handles_to_reap):
                        detail = worker_set.diagnose(handles_to_reap) or "nonzero exit"
                        return CrossProcessResult(
                            ok=False,
                            iterations=num_explored,
                            exhausted=False,
                            failure=f"reused worker exited abnormally after SHUTDOWN ({detail})",
                            failure_kind="worker_error",
                            failures=failures,
                        )
            if num_explored > 0 and not all(workers_ran):
                raise FrontrunInternalError(
                    f"DporCrossProcessCoordinator claimed {num_explored} completed iteration(s) without observing "
                    f"DONE from every worker (workers_executed={workers_ran!r})"
                )
            return CrossProcessResult(
                ok=None if (num_explored == 0 or in_flight_truncated) else True,
                iterations=num_explored,
                exhausted=exhausted,
                workers_executed=workers_ran,
                truncation=truncation,
            )
        finally:
            try:
                if self.reuse_workers and persistent_handles is not None:
                    handles_to_reap = persistent_handles
                    persistent_handles = None
                    if persistent_poisoned and isinstance(worker_set, TerminableWorkerSet):
                        for sock in persistent_socks.values():
                            try:
                                sock.close()
                            except OSError:
                                pass
                        persistent_socks.clear()
                        worker_set.terminate(handles_to_reap, self.deadlock_timeout)
                    else:
                        for sock in persistent_socks.values():
                            try:
                                proto.send_msg(sock, {"t": proto.SHUTDOWN})
                            except OSError:
                                pass
                            try:
                                sock.close()
                            except OSError:
                                pass
                        persistent_socks.clear()
                        worker_set.join(handles_to_reap, self.deadlock_timeout)
            finally:
                try:
                    uninstall_wait_for_graph()
                finally:
                    try:
                        listener.close()
                    finally:
                        self._cleanup_socket()

    def _drive_relays(
        self,
        scheduler: DporScheduler,
        socks_by_id: dict[int, socket.socket],
        accesses: list[tuple[int, str, str]],
        worker_errors: dict[int, str],
        unclean: set[int],
        total_deadline: float | None = None,
        completed: set[int] | None = None,
        primary_colsets: dict[tuple[str | None, str], tuple[str, ...]] | None = None,
    ) -> None:
        accesses_lock = threading.Lock()
        # Relays update this heartbeat on every received frame or issued grant.
        progress = [time.monotonic()]
        relays = [
            threading.Thread(
                target=_relay_loop,
                args=(
                    scheduler,
                    wid,
                    sock,
                    accesses,
                    accesses_lock,
                    worker_errors,
                    unclean,
                    progress,
                    self.deadlock_timeout,
                    completed,
                    primary_colsets,
                ),
                name=f"xproc-relay-{wid}",
                daemon=True,
            )
            for wid, sock in socks_by_id.items()
        ]
        for t in relays:
            t.start()
        # Socket and scheduler timeouts handle normal stalls. This backstop
        # prevents a stuck relay from surviving into the next iteration.
        no_progress_budget = self._relay_no_progress_budget
        pending = list(relays)
        timeout_error: Exception | None = None
        while pending:
            join_timeout = 0.05
            if total_deadline is not None:
                remaining = total_deadline - time.monotonic()
                if remaining <= 0:
                    timeout_error = _TotalTimeoutExpiredError(
                        f"total_timeout={self.total_timeout}s expired while an execution was in flight"
                    )
                    break
                join_timeout = min(join_timeout, remaining)
            pending[0].join(timeout=join_timeout)
            pending = [t for t in pending if t.is_alive()]
            if not pending:
                break
            now = time.monotonic()
            if total_deadline is not None and now > total_deadline:
                # total_timeout must bound the search even mid-execution: a
                # worker that keeps sending frames resets both the per-recv
                # timeout and this heartbeat, so neither liveness guard would
                # ever end the run (the engine's max_branches step cap would,
                # eventually — a step count, not the user's time budget).
                timeout_error = _TotalTimeoutExpiredError(
                    f"total_timeout={self.total_timeout}s expired while an execution was in flight"
                )
                break
            if now - progress[0] > no_progress_budget:
                names = ", ".join(t.name for t in pending)
                timeout_error = _RelayNoProgressError(
                    f"cross-process relay thread(s) {names} made no progress within "
                    f"{no_progress_budget}s and did not terminate; aborting to avoid a "
                    f"concurrent-engine data race"
                )
                break
        if timeout_error is None:
            return

        report_error = getattr(scheduler, "report_error", None)
        if callable(report_error):
            report_error(timeout_error)
        for sock in socks_by_id.values():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        cleanup_deadline = time.monotonic() + max(1.0, min(self.deadlock_timeout, 5.0))
        for t in relays:
            t.join(max(0.0, cleanup_deadline - time.monotonic()))
        raise timeout_error

    def _run_spawned(
        self,
        listener: socket.socket,
        worker_set: WorkerSet,
        scheduler: DporScheduler,
        accesses: list[tuple[int, str, str]],
        worker_errors: dict[int, str],
        unclean: set[int],
        total_deadline: float | None = None,
        completed: set[int] | None = None,
    ) -> None:
        handles = worker_set.launch(worker_targets(self.socket_path, list(range(self.num_workers))))
        socks_by_id: dict[int, socket.socket] = {}
        reaped = False
        try:
            try:
                for _ in range(self.num_workers):
                    sock, wid = _accept_hello_before_total_deadline(
                        listener,
                        worker_set,
                        handles,
                        self._connect_budget,
                        total_deadline,
                        self.total_timeout,
                    )
                    validate_worker_id(wid, self.num_workers, socks_by_id, sock)
                    socks_by_id[wid] = sock
            except _TotalTimeoutExpiredError:
                # Startup is part of the total search budget.  Close accepted
                # sockets first so connected peers unwind immediately, then
                # retire partial workers and report clean truncation.
                for s in socks_by_id.values():
                    try:
                        s.close()
                    except OSError:
                        pass
                socks_by_id.clear()
                if isinstance(worker_set, TerminableWorkerSet):
                    worker_set.terminate(handles, min(self.deadlock_timeout, 1.0))
                else:
                    worker_set.join(handles, self.deadlock_timeout)
                reaped = True
                raise
            except (TimeoutError, OSError) as exc:
                # Close already-accepted sockets before joining so connected
                # peers see EOF and unwind immediately; mark reaped so finally
                # does not double-join.
                for s in socks_by_id.values():
                    try:
                        s.close()
                    except OSError:
                        pass
                socks_by_id.clear()
                worker_set.join(handles, self.deadlock_timeout)
                reaped = True
                raise _launch_error(worker_set, handles, exc) from exc
            try:
                self._drive_relays(
                    scheduler,
                    socks_by_id,
                    accesses,
                    worker_errors,
                    unclean,
                    total_deadline,
                    completed,
                    self._active_primary_colsets,
                )
            except _TotalTimeoutExpiredError:
                # total_timeout is a wall-clock search bound, not permission to
                # add deadlock_timeout once per child during teardown.  Process
                # workers are killable: retire all of them together and reap
                # against one short shared cleanup budget before returning.
                if isinstance(worker_set, TerminableWorkerSet):
                    worker_set.terminate(handles, min(self.deadlock_timeout, 1.0))
                    reaped = True
                raise
            # Close sockets before joining so clean peers exit promptly, and
            # verify post-DONE exit status before _evaluate can certify a pass.
            for s in socks_by_id.values():
                try:
                    s.close()
                except OSError:
                    pass
            socks_by_id.clear()
            reaped = True
            alive = worker_set.join(handles, self.deadlock_timeout)
            if not worker_errors and scheduler._error is None and isinstance(worker_set, LivenessProbe):
                if alive:
                    detail = worker_set.diagnose(handles) or "still alive after join timeout and forcibly terminated"
                    worker_errors.setdefault(
                        _first_failed_worker_id(detail),
                        f"worker process did not exit cleanly after DONE ({detail})",
                    )
                elif worker_set.any_exited(handles):
                    detail = worker_set.diagnose(handles) or "nonzero exit"
                    worker_errors.setdefault(
                        _first_failed_worker_id(detail),
                        f"worker process exited abnormally after DONE ({detail})",
                    )
        finally:
            for s in socks_by_id.values():
                try:
                    s.close()
                except OSError:
                    pass
            if not reaped:
                worker_set.join(handles, self.deadlock_timeout)

    def _run_reused(
        self,
        socks_by_id: dict[int, socket.socket],
        worker_set: WorkerSet,
        scheduler: DporScheduler,
        accesses: list[tuple[int, str, str]],
        worker_errors: dict[int, str],
        unclean: set[int],
        total_deadline: float | None = None,
        completed: set[int] | None = None,
    ) -> None:
        customizer = worker_set if isinstance(worker_set, IterationCustomizer) else None
        # Build all ITER_START payloads before sending to any worker so a
        # serialization failure on a later worker cannot leave earlier workers
        # executing an iteration that never starts.
        messages: list[tuple[int, socket.socket, dict[str, Any]]] = []
        for wid, sock in socks_by_id.items():
            msg = customizer.iter_start_message(wid) if customizer is not None else {"t": proto.ITER_START}
            messages.append((wid, sock, msg))
        started: list[tuple[int, socket.socket]] = []
        for wid, sock, msg in messages:
            try:
                proto.send_msg(sock, msg)
                started.append((wid, sock))
            except OSError:
                # Abort any workers that already received ITER_START so they do
                # not stay stranded waiting for a GRANT.
                for started_wid, started_sock in started:
                    unclean.add(started_wid)
                    try:
                        proto.send_msg(started_sock, {"t": proto.ABORT})
                    except OSError:
                        pass
                    try:
                        started_sock.close()
                    except OSError:
                        pass
                # A persistent worker that failed during bootstrap may have
                # queued an ERROR frame before closing its read end.
                try:
                    sock.settimeout(0.1)
                    queued = proto.recv_msg(sock)
                except OSError:
                    queued = None
                if queued is not None and queued.get("t") == proto.ERROR:
                    worker_errors[wid] = str(queued.get("msg", "worker error"))
                    unclean.add(wid)
                    return
                raise
        self._drive_relays(
            scheduler,
            socks_by_id,
            accesses,
            worker_errors,
            unclean,
            total_deadline,
            completed,
            self._active_primary_colsets,
        )

    def _evaluate(
        self,
        execution: Any,
        scheduler: DporScheduler,
        engine_lock: threading.Lock,
        invariant: Callable[[], bool],
        worker_errors: dict[int, str],
        accesses: list[tuple[int, str, str]],
        num_explored: int,
        *,
        engine: Any = None,
        initial_tree_depth: int | None = None,
    ) -> CrossProcessResult | None:
        """Return a failing or incomplete result, or None if this execution held.

        The caller decides whether to stop (``stop_on_first``) or keep
        exploring; incomplete prefixes never become counterexamples.
        """
        with engine_lock:
            schedule_trace = list(execution.schedule_trace)
            engine_aborted = bool(getattr(execution, "aborted", False))
            end_path_position = int(engine.path_position) if engine is not None else None
        err = scheduler._error

        def _fail(failure: str, kind: str) -> CrossProcessResult:
            return CrossProcessResult(
                ok=False,
                iterations=num_explored,
                exhausted=False,
                failing_schedule=schedule_trace,
                failure=failure,
                failure_kind=kind,
                accesses=accesses,
            )

        # Branch-cap truncation next: the engine refused to schedule past
        # max_branches (execution.aborted), so the still-waiting workers were
        # denied/timed out as a *consequence* — the induced TimeoutError and
        # any induced worker unwind must not masquerade as a genuine stall
        # ("raise deadlock_timeout" is the wrong knob) or reach invariant()
        # with half-executed state. The schedule-length guard keeps a
        # hypothetical other aborted=True source from being mislabeled.
        if engine_aborted and len(schedule_trace) >= self.max_branches:
            return incomplete_result(
                num_explored,
                f"execution truncated at max_branches={self.max_branches} scheduling points; the "
                "incomplete prefix is not a verified counterexample. Raise "
                "max_branches if the workload legitimately needs more steps per execution, or "
                "check for a nonterminating worker.",
            )
        if scheduler._row_lock_redirected:
            cycle = f". Observed wait-for cycle: {err.cycle_description}" if isinstance(err, DeadlockError) else ""
            return incomplete_result(
                num_explored,
                "cross-process row-lock contention redirected physical execution after the DPOR engine had already "
                "committed the waiter step; this run cannot provide an exact replay schedule, so frontrun is failing "
                f"closed instead of certifying the result{cycle}",
            )
        # A row-lock cycle aborts the holder, whose worker then
        # often raises too, so checking worker_errors first would mask the
        # deadlock behind that induced crash (mirrors the in-process priority).
        if isinstance(err, DeadlockError):
            return _fail(getattr(err, "cycle_description", None) or str(err), "deadlock")
        # A scheduler fallback TimeoutError means the run free-ran unscheduled
        # (unmodeled DB-level blocking, or a statement slower than
        # deadlock_timeout). Its final state describes no DPOR schedule, so the
        # invariant is skipped and the execution is inconclusive.
        if isinstance(err, TimeoutError):
            return incomplete_result(
                num_explored,
                f"scheduler timed out (deadlock_timeout={self.deadlock_timeout}s expired): {err}. "
                "A worker blocked outside frontrun's model (e.g. database-level locking) or a "
                "statement ran longer than deadlock_timeout; raise deadlock_timeout if the "
                "workload is just slow.",
            )
        if worker_errors:
            wid = min(worker_errors)
            return _fail(f"worker {wid} failed: {worker_errors[wid]}", "worker_error")
        if getattr(scheduler, "_early_replay_exit", False):
            return incomplete_result(
                num_explored,
                f"worker exited before reaching the engine's planned prefix depth "
                f"{initial_tree_depth} (nondeterministic workload?)",
            )
        if (
            not engine_aborted
            and initial_tree_depth is not None
            and end_path_position is not None
            and end_path_position < initial_tree_depth
        ):
            return incomplete_result(
                num_explored,
                f"execution ended after {end_path_position} scheduling step(s) before reaching "
                f"the engine's planned prefix depth {initial_tree_depth} (nondeterministic workload?)",
            )
        if not invariant():
            detail = getattr(invariant, "last_failure_message", None)
            return _fail(f"invariant violated: {detail}" if detail else "invariant violated", "invariant")
        return None

    def _cleanup_socket(self) -> None:
        unlink_socket = self._socket_bound
        self._socket_bound = False
        cleanup_socket_path(self.socket_path, self._own_dir, unlink_socket=unlink_socket)
