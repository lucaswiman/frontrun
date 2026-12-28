"""Exhaustive coordinator for cross-process exploration.

The coordinator owns the exploration: it accepts worker connections over an
``AF_UNIX`` socket, and drives one interleaving per iteration by granting a
single worker at a time at each external-access scheduling point. Because
separate workers share no memory, the only ordering that matters is the order
of external accesses — so the coordinator enumerates interleavings at that
(coarse) granularity.

This coordinator enumerates the interleaving space *exhaustively* by
depth-first search with spawn-per-iteration replay: each iteration re-runs
``setup`` then all workers, replaying a chosen decision prefix and then
diverging to an unexplored branch. Row-lock (``SELECT FOR UPDATE``)
arbitration reuses the shared :class:`RowLockRegistry`. The DPOR variant lives
in :mod:`dpor_coordinator` and shares the worker protocol and launch layer.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import tempfile
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import Any

from frontrun._certificate import FrontrunInternalError
from frontrun._dpor_core import LivenessProbe, RowLockRegistry, WorkerSet, WorkerTarget

from . import protocol as proto


def worker_targets(socket_path: str, worker_ids: list[int]) -> list[WorkerTarget]:
    """Build backend-neutral targets carrying the coordinator socket path."""
    return [WorkerTarget(worker_id=wid, args=(socket_path,)) for wid in worker_ids]


class _WorkerLaunchError(OSError):
    """A worker failed to connect; its message already carries child diagnostics."""


def _launch_error(worker_set: WorkerSet, handles: Any, exc: Exception) -> Exception:
    """Enrich a connect failure with the WorkerSet's diagnosis of dead children.

    Turns a bare ``TimeoutError`` (worker never sent HELLO) into a message naming
    the real cause — e.g. a child that exited with ``ModuleNotFoundError`` for a
    bad ``module:callable`` target — when the WorkerSet can recover it.  Shared
    by both coordinators: the launchers capture each child's stderr precisely so
    ``diagnose()`` can surface it, and which strategy the user picked must not
    decide whether they see it.
    """
    detail = worker_set.diagnose(handles) if isinstance(worker_set, LivenessProbe) else None
    if not detail:
        return exc
    return _WorkerLaunchError(f"{type(exc).__name__}: {exc}; {detail}")


def _connection_failure(exc: Exception, iterations: int) -> CrossProcessResult:
    """A worker never connected (or its socket broke): report a clean result."""
    detail = str(exc) if isinstance(exc, _WorkerLaunchError) else f"{type(exc).__name__}: {exc}"
    return CrossProcessResult(
        ok=False,
        iterations=iterations,
        exhausted=False,
        failure=f"worker connection failed: {detail}",
        failure_kind="worker_error",
    )


_WORKER_DIAG_RE = re.compile(r"\bworker (\d+):")


def _first_failed_worker_id(detail: str | None) -> int:
    if detail:
        m = _WORKER_DIAG_RE.search(detail)
        if m:
            return int(m.group(1))
    return 0


def cleanup_socket_path(socket_path: str, own_dir: str | None, *, unlink_socket: bool = True) -> None:
    """Remove a coordination socket file and its owned temporary directory."""
    if unlink_socket:
        try:
            os.unlink(socket_path)
        except OSError:
            pass
    if own_dir is not None:
        shutil.rmtree(own_dir, ignore_errors=True)


def bind_coordination_listener(
    socket_path: str,
    num_workers: int,
    timeout: float,
    on_error: Callable[[], None],
) -> socket.socket:
    """Create, bind, and listen the AF_UNIX coordination socket.

    Shared by the exhaustive and DPOR coordinators.  Binding happens before
    the coordinators enter their cleanup try/finally, so a bind failure —
    realistically ``socket_path`` exceeding the AF_UNIX ~108-byte limit under
    a deep ``$TMPDIR`` — must run *on_error* (the coordinator's socket/tempdir
    cleanup) here rather than leak the mkdtemp'd working directory on every
    call, and must say which path failed and what to do about it.
    """
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    bound = False
    try:
        listener.bind(socket_path)
        bound = True
        listener.listen(num_workers)
        listener.settimeout(timeout)
    except OSError as exc:
        listener.close()
        if bound:
            on_error()
        raise OSError(
            f"cannot bind cross-process coordination socket {socket_path!r}: {exc} "
            "(AF_UNIX socket paths are limited to ~108 bytes on Linux; set a shorter "
            "$TMPDIR or pass an explicit short socket_path=)"
        ) from exc
    return listener


_VALID_ACCESS_KINDS = frozenset({"read", "write", "weak_write", "weak_read"})


def accept_hello(listener: socket.socket, timeout: float) -> tuple[socket.socket, int]:
    """Accept one worker connection and read its HELLO frame, returning (sock, worker_id).

    Shared by the exhaustive and DPOR coordinators so accept order is decoupled
    from worker ids.
    """
    deadline = time.monotonic() + timeout
    sock, _addr = listener.accept()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        sock.close()
        raise TimeoutError("worker connected after the HELLO deadline")
    # A worker can connect and then die (crash/OOM/os._exit) or send garbage
    # before its HELLO.  Treat that as a *connection* failure (OSError, which
    # accept_hello_live and the coordinators already catch and route through
    # the liveness diagnostics), not an internal RuntimeError that escapes
    # explore().  Always close the accepted socket on the error path so the fd
    # is not leaked.
    try:
        sock.settimeout(remaining)
        hello = proto.recv_msg(sock)
    except BaseException:
        sock.close()
        raise
    if hello is None or hello.get("t") != proto.HELLO or "w" not in hello:
        sock.close()
        raise OSError(f"expected HELLO frame, got {hello!r}")
    raw_w = hello["w"]
    if not isinstance(raw_w, int) or isinstance(raw_w, bool):
        # A non-integer (or bool/float) id must be a connection failure
        # (OSError, which the coordinators catch and structure), not a silently
        # truncated int or bare ValueError escaping explore() with the socket leaked.
        sock.close()
        raise OSError(f"HELLO frame carries a non-integer worker id: {hello!r}")
    worker_id = raw_w
    # ``remaining`` is only the shared accept + HELLO handshake budget.  Once
    # the handshake succeeds, later protocol frames get the caller's full
    # per-frame silence budget; otherwise a slow connect permanently shortens
    # every statement's effective deadlock timeout on the exhaustive path.
    try:
        sock.settimeout(timeout)
    except BaseException:
        sock.close()
        raise
    return sock, worker_id


def validate_worker_id(worker_id: int, num_workers: int, taken: Collection[int], sock: socket.socket) -> None:
    """Validate a HELLO-announced worker id against the expected dense range.

    A duplicate id would silently overwrite the previous worker's connection
    (that worker is then never driven — a false ``ok=True`` over half the
    workload); an out-of-range id would flow into scheduling bookkeeping (and,
    on the DPOR path, into the Rust engine) under a nonsense thread id.  Both
    close the accepted socket and raise OSError so the coordinators' existing
    connection-failure handling reports the real cause.
    """
    if worker_id in taken:
        sock.close()
        raise OSError(f"duplicate worker id {worker_id} announced by a second HELLO")
    if not 0 <= worker_id < num_workers:
        sock.close()
        raise OSError(f"worker id {worker_id} out of range for num_workers={num_workers}")


def accept_hello_live(
    listener: socket.socket,
    worker_set: Any,
    handles: Any,
    connect_budget: float,
) -> tuple[socket.socket, int]:
    """Accept one HELLO, failing fast if a launched child dies before connecting.

    A worker that crashes at startup (bad ``module:callable`` target, import
    error) never connects, so a plain ``accept`` would block the full connect
    budget before timing out. Poll ``worker_set.diagnose(handles)`` between short
    accept attempts and raise as soon as a child has exited, so the coordinator
    surfaces the real cause in ~a poll interval instead of tens of seconds.
    """
    deadline = time.monotonic() + connect_budget
    prev = listener.gettimeout()
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("workers did not connect within the deadlock timeout")
            listener.settimeout(min(0.5, remaining))
            try:
                sock, worker_id = accept_hello(listener, remaining)
                # ``remaining`` shrinks after each accept retry.  It is only
                # the startup budget for this attempt, not the silence budget
                # inherited by later protocol frames.  Restore the caller's
                # full budget after a successful HELLO.
                try:
                    sock.settimeout(connect_budget)
                except BaseException:
                    sock.close()
                    raise
                return sock, worker_id
            except TimeoutError:
                # accept() or the remaining shared HELLO budget timed out.
                # Non-timeout OSErrors (malformed/oversized/non-HELLO frames)
                # propagate immediately so they fail with their descriptive
                # error instead of spinning for the full connect budget.
                # any_exited / all_exited are non-destructive; the stderr-reading
                # diagnose() is left for the failure path so it is not consumed
                # here.
                if isinstance(worker_set, LivenessProbe):
                    if worker_set.any_exited(handles):
                        raise TimeoutError("worker exited before connecting") from None
                    # A child can also exit *cleanly* (code 0) before ever sending
                    # HELLO — e.g. a target that calls sys.exit(0) at import. That
                    # is invisible to any_exited (nonzero-only), so without this
                    # the accept loop would block the whole connect budget.
                    if worker_set.all_exited(handles):
                        raise TimeoutError("all workers exited before connecting") from None
                if time.monotonic() >= deadline:
                    raise TimeoutError("workers did not connect within the deadlock timeout") from None
    finally:
        listener.settimeout(prev)


@dataclass
class CrossProcessResult:
    """Outcome of a cross-process exploration."""

    # True: completed executions found no failure. False: concrete failure.
    # None: inconclusive because an execution was incomplete (possibly after
    # earlier executions completed), or because no execution began. Keeping
    # incomplete evidence distinct prevents callers from treating a truncated
    # run as either a pass or a counterexample.
    ok: bool | None
    iterations: int
    # True only when the search space was genuinely fully covered: any
    # truncating bound (max_iterations / max_executions / total_timeout, or a
    # non-None preemption_bound on the DPOR strategy) demotes this to False.
    exhausted: bool
    failing_schedule: list[int] | None = None
    failure: str | None = None
    # One of: "invariant", "worker_error", "deadlock", None. Incomplete
    # executions (timeouts, nondeterminism, and scheduling bounds) use
    # ok=None plus truncation; they are not verified counterexamples.
    failure_kind: str | None = None
    accesses: list[tuple[int, str, str]] | None = None
    # Mapping-input labels keyed by the dense numeric ids used in schedules and
    # access traces. Empty for sequence/single-worker inputs and direct
    # coordinator use.
    worker_labels: dict[int, str] = field(default_factory=dict)
    # Every failing execution as (execution_number, schedule) pairs, mirroring
    # thread-mode InterleavingResult.failures. Both strategies populate it for
    # any failure that carries a failing_schedule; the DPOR coordinator with
    # stop_on_first=False accumulates ALL failing executions instead of only
    # the first.
    failures: list[tuple[int, list[int]]] = field(default_factory=list)
    # Pass-certificate evidence: workers_executed[i] is True iff worker i sent
    # a clean DONE frame in at least one counted iteration. Populated on
    # ok=True results by both coordinators and consumed by certify_pass in
    # cross_process._to_interleaving_result.
    workers_executed: list[bool] = field(default_factory=list)
    # Why the search stopped before its natural end (e.g. total_timeout expiry
    # or an in-flight execution bound), when known. Feeds the reason on
    # inconclusive results.
    truncation: str | None = None


def incomplete_result(iterations: int, reason: str) -> CrossProcessResult:
    """Return an incomplete exploration without fabricating a counterexample."""
    return CrossProcessResult(ok=None, iterations=iterations, exhausted=False, truncation=reason)


class _Conn:
    """Coordinator-side view of one connected worker."""

    def __init__(self, worker_id: int, sock: socket.socket) -> None:
        self.worker_id = worker_id
        self.sock = sock
        self.pending: dict[str, Any] | None = None  # blocking request awaiting a grant
        self.done = False
        # True only for a clean DONE frame (worker body ran to completion), as
        # opposed to `done`, which any terminal (error/timeout) also sets.
        self.completed = False
        self.error: str | None = None
        # recv timed out with the socket still open: the worker is alive but
        # silent past deadlock_timeout (distinct from a disconnect/EOF).
        self.timed_out = False
        # Pre-declared ACCESS frames awaiting the worker's next grant so the
        # recorded trace reflects grant order rather than receipt order.
        self.pending_accesses: list[tuple[int, str, str]] = []


@dataclass
class _Outcome:
    schedule: list[int]
    branch_points: list[list[int]]
    accesses: list[tuple[int, str, str]]
    # Why _drive stopped short of finishing every worker, if it did:
    #   None             — all workers finished cleanly
    #   "deadlock"       — a genuine cross-worker deadlock (no runnable worker)
    #   "nondeterministic" — the recorded prefix choice is no longer grantable
    #                        during replay (a nondeterministic workload)
    #   "step_limit"     — the run exceeded max_steps_per_run scheduling points
    #                      without finishing (nonterminating worker)
    stop: str | None
    errors: dict[int, str]
    # Workers whose recv timed out while still connected (alive but silent past
    # deadlock_timeout), mapped to a human-facing diagnosis.
    timeouts: dict[int, str]
    # Workers that sent a clean DONE this run (pass-certificate evidence).
    completed: set[int]


class CrossProcessCoordinator:
    def __init__(
        self,
        *,
        num_workers: int,
        socket_path: str | None = None,
        deadlock_timeout: float = 10.0,
        max_steps_per_run: int = 100_000,
    ) -> None:
        self.num_workers = num_workers
        self.deadlock_timeout = deadlock_timeout
        # Per-run bound on scheduling points. A nonterminating worker
        # (``while True`` around scheduled statements) keeps frames arriving,
        # so the per-recv deadlock_timeout never fires and max_iterations only
        # bounds *completed* iterations — without this cap explore() would hang
        # forever. Generous by default (matching the DPOR path's max_branches
        # spirit); raise it if a workload genuinely has more scheduling points.
        self.max_steps_per_run = max_steps_per_run
        self._own_dir: str | None = None
        self._socket_bound = False
        if socket_path is None:
            self._own_dir = tempfile.mkdtemp(prefix="frontrun-xproc-")
            socket_path = os.path.join(self._own_dir, "s")
        self.socket_path = socket_path

    def explore(
        self,
        *,
        worker_set: WorkerSet,
        setup: Callable[[], Any],
        invariant: Callable[[], bool],
        max_iterations: int = 4096,
    ) -> CrossProcessResult:
        try:
            listener = bind_coordination_listener(
                self.socket_path, self.num_workers, self.deadlock_timeout, self._cleanup_socket
            )
            self._socket_bound = True
        except BaseException:
            self._cleanup_socket()
            raise
        try:
            return self._explore(listener, worker_set, setup, invariant, max_iterations)
        finally:
            listener.close()
            self._cleanup_socket()

    # -- exploration loop ---------------------------------------------------

    def _explore(
        self,
        listener: socket.socket,
        worker_set: WorkerSet,
        setup: Callable[[], Any],
        invariant: Callable[[], bool],
        max_iterations: int,
    ) -> CrossProcessResult:
        stack: list[list[int]] = [[]]
        seen: set[tuple[int, ...]] = set()
        iterations = 0
        exhausted = True
        truncation: str | None = None
        # Pass-certificate evidence: workers observed to send a clean DONE in
        # at least one counted iteration.
        workers_ran = [False] * self.num_workers
        while stack:
            if iterations >= max_iterations:
                exhausted = False
                truncation = f"max_iterations={max_iterations} reached before the search space was covered"
                break
            prefix = stack.pop()
            key = tuple(prefix)
            if key in seen:
                continue
            seen.add(key)

            setup()
            try:
                outcome = self._run_once(listener, worker_set, prefix)
            except (TimeoutError, OSError) as exc:
                return _connection_failure(exc, iterations + 1)
            iterations += 1
            for wid in outcome.completed:
                workers_ran[wid] = True

            if outcome.errors:
                wid, msg = next(iter(sorted(outcome.errors.items())))
                return CrossProcessResult(
                    ok=False,
                    iterations=iterations,
                    exhausted=False,
                    failing_schedule=outcome.schedule,
                    failure=f"worker {wid} failed: {msg}",
                    failure_kind="worker_error",
                    accesses=outcome.accesses,
                    failures=[(iterations, list(outcome.schedule))],
                )
            if outcome.timeouts:
                _wid, msg = next(iter(sorted(outcome.timeouts.items())))
                return incomplete_result(iterations, msg)
            if outcome.stop == "step_limit":
                return incomplete_result(
                    iterations,
                    (
                        f"run exceeded max_steps_per_run={self.max_steps_per_run} scheduling points without "
                        "completing; a worker may be nonterminating (e.g. an unbounded loop around scheduled "
                        "statements). Raise max_steps_per_run if the workload genuinely runs this long."
                    ),
                )
            if outcome.stop == "deadlock":
                return CrossProcessResult(
                    ok=False,
                    iterations=iterations,
                    exhausted=False,
                    failing_schedule=outcome.schedule,
                    failure="cross-worker deadlock (no runnable worker)",
                    failure_kind="deadlock",
                    accesses=outcome.accesses,
                    failures=[(iterations, list(outcome.schedule))],
                )
            if outcome.stop == "nondeterministic":
                return incomplete_result(
                    iterations, "recorded schedule no longer reproducible (nondeterministic workload?)"
                )
            if not invariant():
                detail = getattr(invariant, "last_failure_message", None)
                return CrossProcessResult(
                    ok=False,
                    iterations=iterations,
                    exhausted=False,
                    failing_schedule=outcome.schedule,
                    failure=f"invariant violated: {detail}" if detail else "invariant violated",
                    failure_kind="invariant",
                    accesses=outcome.accesses,
                    failures=[(iterations, list(outcome.schedule))],
                )

            # Avoid allocating quadratic prefix copies once max_iterations is hit.
            if iterations >= max_iterations:
                has_more = bool(stack) or any(
                    alt != outcome.schedule[i]
                    for i in range(len(prefix), len(outcome.schedule))
                    for alt in outcome.branch_points[i]
                )
                if has_more:
                    exhausted = False
                    truncation = f"max_iterations={max_iterations} reached before the search space was covered"
                break

            # Push a fresh prefix for every unexplored alternative at each
            # decision point at or beyond this run's divergence depth. Each
            # pushed prefix diverges from the greedy continuation at its last
            # element, so every interleaving is reached exactly once.
            for i in range(len(prefix), len(outcome.schedule)):
                chosen = outcome.schedule[i]
                stack.extend([*outcome.schedule[:i], alt] for alt in outcome.branch_points[i] if alt != chosen)

        if iterations > 0 and not all(workers_ran):
            raise FrontrunInternalError(
                f"CrossProcessCoordinator claimed {iterations} completed iteration(s) without observing DONE from "
                f"every worker (workers_executed={workers_ran!r})"
            )
        return CrossProcessResult(
            ok=True if iterations > 0 else None,
            iterations=iterations,
            exhausted=exhausted,
            workers_executed=workers_ran,
            truncation=truncation,
        )

    # -- one interleaving ---------------------------------------------------

    def _run_once(self, listener: socket.socket, worker_set: WorkerSet, prefix: list[int]) -> _Outcome:
        handles = worker_set.launch(worker_targets(self.socket_path, list(range(self.num_workers))))
        registry = RowLockRegistry()
        conns: dict[int, _Conn] = {}
        accesses: list[tuple[int, str, str]] = []
        reaped = False
        try:
            try:
                for _ in range(self.num_workers):
                    sock, wid = accept_hello_live(listener, worker_set, handles, self.deadlock_timeout)
                    validate_worker_id(wid, self.num_workers, conns, sock)
                    conn = _Conn(wid, sock)
                    conns[wid] = conn
                    self._advance(conn, accesses, registry)
            except (TimeoutError, OSError) as exc:
                # Close already-accepted sockets before joining so connected
                # peers see EOF and unwind immediately instead of waiting for
                # deadlock_timeout; mark reaped so finally does not double-join.
                for c in conns.values():
                    try:
                        c.sock.close()
                    except OSError:
                        pass
                conns.clear()
                worker_set.join(handles, self.deadlock_timeout)
                reaped = True
                raise _launch_error(worker_set, handles, exc) from exc
            schedule, branch_points, stop = self._drive(conns, prefix, accesses, registry)
            errors = {wid: c.error for wid, c in conns.items() if c.error is not None}
            timeouts: dict[int, str] = {}
            for wid, c in sorted(conns.items()):
                if not c.timed_out:
                    continue
                # A recv timeout means the socket stayed open but silent — the
                # worker is (almost certainly) alive. Confirm with the
                # WorkerSet's liveness probe when it has one: a child that
                # crashed without closing the socket is a worker_error, not a
                # too-small deadlock_timeout.
                if isinstance(worker_set, LivenessProbe) and worker_set.any_exited(handles):
                    # any_exited/diagnose are fleet-wide: the process that died
                    # need not be *wid* (which merely went silent), so the
                    # message must not claim wid exited — diagnose names the
                    # worker(s) that actually did.
                    detail = worker_set.diagnose(handles)
                    errors.setdefault(
                        wid,
                        f"sent no frame within deadlock_timeout={self.deadlock_timeout}s during a run in "
                        f"which a worker process exited ({detail or 'nonzero exit'})",
                    )
                    continue
                timeouts[wid] = (
                    f"worker {wid} sent no frame within deadlock_timeout={self.deadlock_timeout}s but is still "
                    "running: it blocked outside frontrun's model (e.g. database-level locking) or a statement "
                    "ran longer than deadlock_timeout; raise deadlock_timeout if the workload is just slow"
                )
            completed = {wid for wid, c in conns.items() if c.completed}
            # Close sockets before joining so clean peers exit promptly, and
            # inspect the join outcome + exit codes before certifying DONE.
            for c in conns.values():
                try:
                    c.sock.close()
                except OSError:
                    pass
            conns.clear()
            reaped = True
            alive = worker_set.join(handles, self.deadlock_timeout)
            if not errors and not timeouts and isinstance(worker_set, LivenessProbe):
                if alive:
                    detail = worker_set.diagnose(handles) or "still alive after join timeout and forcibly terminated"
                    errors.setdefault(
                        _first_failed_worker_id(detail),
                        f"worker process did not exit cleanly after DONE ({detail})",
                    )
                elif worker_set.any_exited(handles):
                    detail = worker_set.diagnose(handles) or "nonzero exit"
                    errors.setdefault(
                        _first_failed_worker_id(detail),
                        f"worker process exited abnormally after DONE ({detail})",
                    )
            return _Outcome(schedule, branch_points, accesses, stop, errors, timeouts, completed)
        finally:
            for c in conns.values():
                try:
                    c.sock.close()
                except OSError:
                    pass
            if not reaped:
                worker_set.join(handles, self.deadlock_timeout)

    def _drive(
        self,
        conns: dict[int, _Conn],
        prefix: list[int],
        accesses: list[tuple[int, str, str]],
        registry: RowLockRegistry,
    ) -> tuple[list[int], list[list[int]], str | None]:
        schedule: list[int] = []
        branch_points: list[list[int]] = []
        step = 0
        while True:
            if any(c.timed_out for c in conns.values()):
                return schedule, branch_points, "timeout"
            grantable = self._grantable(conns, registry)
            if not grantable:
                if all(c.done for c in conns.values()):
                    if step < len(prefix):
                        return schedule, branch_points, "nondeterministic"
                    return schedule, branch_points, None
                return schedule, branch_points, "deadlock"  # some worker stuck: deadlock
            if step >= self.max_steps_per_run:
                return schedule, branch_points, "step_limit"
            branch_points.append(grantable)
            if step < len(prefix):
                choice = prefix[step]
                if choice not in grantable:
                    # Nondeterministic replay: the recorded prefix choice is no
                    # longer grantable, so the schedule cannot be reproduced.
                    # This is a divergent (nondeterministic) workload, NOT a
                    # cross-worker deadlock — surface it as its own stop reason
                    # rather than silently exploring a different tree.
                    return schedule, branch_points, "nondeterministic"
            else:
                choice = grantable[0]
            schedule.append(choice)
            self._grant(conns[choice], accesses, registry)
            step += 1

    def _grantable(self, conns: dict[int, _Conn], registry: RowLockRegistry) -> list[int]:
        out: list[int] = []
        for wid in sorted(conns):
            conn = conns[wid]
            if conn.done or conn.pending is None:
                continue
            kind = conn.pending["t"]
            if kind == proto.REPORT_AND_WAIT:
                out.append(wid)
            elif kind == proto.ACQUIRE_LOCKS:
                resources = conn.pending["res"]
                if all(registry.active_lock_owner(r) in (None, wid) for r in resources):
                    out.append(wid)
        return out

    def _grant(self, conn: _Conn, accesses: list[tuple[int, str, str]], registry: RowLockRegistry) -> None:
        assert conn.pending is not None
        if conn.pending_accesses:
            accesses.extend(conn.pending_accesses)
            conn.pending_accesses.clear()
        if conn.pending["t"] == proto.ACQUIRE_LOCKS:
            for res in conn.pending["res"]:
                registry.record_acquire(conn.worker_id, res, None)
        conn.pending = None
        proto.send_msg(conn.sock, {"t": proto.GRANT})
        self._advance(conn, accesses, registry)

    def _advance(
        self,
        conn: _Conn,
        accesses: list[tuple[int, str, str]],
        registry: RowLockRegistry,
    ) -> None:
        """Read frames from *conn* until it blocks on a request or finishes."""
        while True:
            try:
                msg = proto.recv_msg(conn.sock)
            except TimeoutError:
                # The socket is still open but silent past deadlock_timeout:
                # the worker is alive but slow/blocked, NOT disconnected.
                # Record that distinctly so _run_once returns an inconclusive
                # result (ok=None, with raise-deadlock_timeout advice) instead
                # of a misleading "worker disconnected" worker_error.
                # Do NOT release modeled locks: the timed-out worker is still
                # physically running and may still hold them.
                conn.done = True
                conn.pending = None
                conn.timed_out = True
                return
            except OSError:
                msg = None
            if msg is None:
                conn.done = True
                conn.pending = None
                if conn.error is None:
                    conn.error = "worker disconnected"
                registry.pop_all(conn.worker_id, None)
                return
            kind = msg.get("t")
            if kind == proto.ACCESS:
                rid = msg.get("rid")
                access_kind = msg.get("kind")
                if (
                    not isinstance(rid, str)
                    or not isinstance(access_kind, str)
                    or access_kind not in _VALID_ACCESS_KINDS
                ):
                    self._fail_malformed(conn, msg, registry)
                    return
                conn.pending_accesses.append((conn.worker_id, rid, access_kind))
            elif kind == proto.RELEASE_LOCKS:
                res = msg.get("res")
                if res is not None and not (isinstance(res, list) and all(isinstance(r, str) for r in res)):
                    self._fail_malformed(conn, msg, registry)
                    return
                registry.pop(conn.worker_id, None, res)
            elif kind == proto.ACQUIRE_LOCKS:
                res = msg.get("res")
                if not (isinstance(res, list) and all(isinstance(r, str) for r in res)):
                    self._fail_malformed(conn, msg, registry)
                    return
                conn.pending = msg
                return
            elif kind == proto.REPORT_AND_WAIT:
                conn.pending = msg
                return
            elif kind == proto.AFTER_SYNC:
                # The exhaustive scheduler grants one worker at a time and
                # reads that worker until its next blocking request.  The
                # explicit completion frame is therefore only a boundary
                # marker here; unlike DPOR, there is no held engine turn to
                # release.
                continue
            elif kind == proto.DONE:
                conn.done = True
                conn.completed = True
                conn.pending = None
                registry.pop_all(conn.worker_id, None)
                return
            elif kind == proto.ERROR:
                conn.done = True
                conn.pending = None
                conn.error = msg.get("msg", "worker error")
                registry.pop_all(conn.worker_id, None)
                return
            elif kind is None:
                # A frame with no "t" at all — a buggy or desynchronised
                # worker. Structure it like any other worker failure instead
                # of dying on a KeyError that escapes explore().
                self._fail_malformed(conn, msg, registry)
                return
            else:
                # An unexpected frame — e.g. BEFORE_IO/AFTER_IO from a Redis
                # worker, which the exhaustive coordinator does not support.
                # Surface it as a worker error instead of silently swallowing
                # the frame and leaving the worker blocked awaiting a grant.
                conn.done = True
                conn.pending = None
                conn.error = f"unsupported frame {kind!r} (use strategy='dpor' for Redis workers)"
                registry.pop_all(conn.worker_id, None)
                return

    @staticmethod
    def _fail_malformed(conn: _Conn, msg: dict[str, Any], registry: RowLockRegistry) -> None:
        """Mark *conn* failed on a structurally invalid frame (missing/typed-wrong keys)."""
        conn.done = True
        conn.pending = None
        conn.error = f"malformed frame {msg!r}"
        registry.pop_all(conn.worker_id, None)

    def _cleanup_socket(self) -> None:
        unlink_socket = self._socket_bound
        self._socket_bound = False
        cleanup_socket_path(self.socket_path, self._own_dir, unlink_socket=unlink_socket)
