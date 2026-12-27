"""Red tests for PR #293 review findings in Preload/IO and SQL cross-layer bridging."""

from __future__ import annotations

import os
import socket
import threading
from types import SimpleNamespace
from typing import Any

from frontrun._cooperative import _scheduler_tls
from frontrun._dpor_core.engine import PyDporEngine
from frontrun._dpor_runtime.preload_bridge import _PreloadBridge
from frontrun._dpor_runtime.scheduler import DporScheduler
from frontrun._io_detection import pop_task_dpor_context, push_task_dpor_context, set_io_reporter, tx_store
from frontrun._preload_io import IOEventDispatcher, PreloadIOEvent
from frontrun._sql_cursor import (
    _register_connection_db_scope,
    _report_sql_access,
    _unregister_connection_db_scope,
)
from frontrun._sql_endpoint_suppression import (
    _suppress_endpoint_io,
    clear_permanent_suppressions,
    suppress_sql_write,
)


def _access_kinds_conflict(a: str, b: str) -> bool:
    """Mirror crates/dpor/src/access.rs::AccessKind::conflicts."""
    if a == "write" or b == "write":
        return True
    return (a == "read" and b == "weak_write") or (a == "weak_write" and b == "read")


def _pairs_conflict(
    left: list[tuple[str, str]],
    right: list[tuple[str, str]],
) -> bool:
    return any(
        res_l == res_r and _access_kinds_conflict(kind_l, kind_r)
        for res_l, kind_l in left
        for res_r, kind_r in right
    )


def _reset_tx_store() -> None:
    store = tx_store()
    store._in_transaction = False
    store._is_autobegin = False
    store._tx_buffer = []
    store._tx_savepoints = {}
    store._tx_savepoint_stack = []
    store._pending_row_locks = []
    store._held_row_locks = set()
    if hasattr(store, "_tx_connection"):
        delattr(store, "_tx_connection")


class _DummyConn:
    """Weak-referenceable dummy DBAPI connection."""


def _collect_dbapi_accesses(conn: Any, sql: str) -> list[tuple[str, str]]:
    collected: list[tuple[str, str]] = []
    _reset_tx_store()
    set_io_reporter(lambda res_id, kind: collected.append((res_id, kind)))
    reported = _report_sql_access(sql, db_obj=conn)
    assert reported is True
    return collected


def _collect_raw_wire_sql_write(sql: str) -> list[tuple[str, str]]:
    bridge = _PreloadBridge()
    fake_tid = 912345
    bridge.register_thread(fake_tid, 0)
    try:
        bridge.listener(
            PreloadIOEvent(
                kind="sql_write",
                resource_id=sql,
                fd=99,
                pid=os.getpid(),
                tid=fake_tid,
            )
        )
        drained = bridge.drain(0)
    finally:
        bridge.clear()
    return [(res_id, kind) for _, kind, res_id, _, _ in drained]


def test_real_sql_cursor_scoped_access_conflicts_with_raw_pg_wire_sql_write() -> None:
    clear_permanent_suppressions()
    _reset_tx_store()
    conn_db1 = _DummyConn()
    conn_db2 = _DummyConn()
    _register_connection_db_scope(conn_db1, "pg:127.0.0.1:5432/app")
    _register_connection_db_scope(conn_db2, "pg:127.0.0.1:5432/other")
    dummy_scheduler = SimpleNamespace()
    tokens, _ = push_task_dpor_context(scheduler=dummy_scheduler, thread_id=0)
    try:
        raw_wire_pairs = _collect_raw_wire_sql_write("UPDATE accounts SET balance = 2")
        assert raw_wire_pairs

        statements = [
            "UPDATE accounts SET balance = 1 WHERE id = 1",
            "SELECT balance FROM accounts WHERE id = 1",
            "PRAGMA test",
        ]
        for sql in statements:
            db1_pairs = _collect_dbapi_accesses(conn_db1, sql)
            db2_pairs = _collect_dbapi_accesses(conn_db2, sql)
            assert _pairs_conflict(db1_pairs, raw_wire_pairs), (
                f"Scoped DBAPI access for {sql!r} ({db1_pairs}) must conflict "
                f"with unscoped raw PG wire sql_write ({raw_wire_pairs})"
            )
            assert not _pairs_conflict(db1_pairs, db2_pairs), (
                f"DBAPI accesses on different db_scopes for {sql!r} must not conflict: "
                f"db1={db1_pairs}, db2={db2_pairs}"
            )
    finally:
        set_io_reporter(None)
        pop_task_dpor_context(tokens)
        _reset_tx_store()
        _unregister_connection_db_scope(conn_db1)
        _unregister_connection_db_scope(conn_db2)
        clear_permanent_suppressions()


def test_suppressed_sql_write_consumed_once_and_cleared_on_unregister() -> None:
    clear_permanent_suppressions()
    bridge = _PreloadBridge()
    fake_tid = 987654
    bridge.register_thread(fake_tid, 0)
    try:
        sql1 = "UPDATE accounts SET balance = 1"
        suppress_sql_write(sql1, tid=fake_tid)

        bridge.listener(
            PreloadIOEvent(kind="sql_write", resource_id=sql1, fd=10, pid=os.getpid(), tid=fake_tid)
        )
        first = bridge.drain(0)
        assert first == [], f"First sql_write should be suppressed, got {first}"

        failures: list[str] = []

        bridge.listener(
            PreloadIOEvent(kind="sql_write", resource_id=sql1, fd=10, pid=os.getpid(), tid=fake_tid)
        )
        second = bridge.drain(0)
        if not second:
            failures.append("Second identical sql_write was suppressed (must be consumed once)")

        sql2 = "UPDATE accounts SET balance = 2"
        suppress_sql_write(sql2, tid=fake_tid)
        bridge.unregister_thread(fake_tid)
        bridge.register_thread(fake_tid, 0)

        bridge.listener(
            PreloadIOEvent(kind="sql_write", resource_id=sql2, fd=10, pid=os.getpid(), tid=fake_tid)
        )
        after_unregister = bridge.drain(0)
        if not after_unregister:
            failures.append("Suppressed sql_write survived _PreloadBridge.unregister_thread")

        assert not failures, "; ".join(failures)
    finally:
        bridge.clear()
        clear_permanent_suppressions()


def test_prior_unsuppressed_socket_event_not_dropped_when_drained_inside_suppression() -> None:
    assert os.environ.get("FRONTRUN_ACTIVE") == "1", "Must be run under frontrun CLI with LD_PRELOAD active"
    clear_permanent_suppressions()

    dispatcher = IOEventDispatcher(record_events=False)
    bridge = _PreloadBridge(dispatcher=dispatcher)
    dispatcher.add_listener(bridge.listener)
    dispatcher.start()

    engine = PyDporEngine(1)
    execution = engine.begin_execution()
    assert execution is not None
    scheduler = DporScheduler(
        engine,
        execution,
        num_threads=1,
        preload_bridge=bridge,
        detect_io=True,
    )
    pending_before: list[tuple[int, str, bool]] = []
    scheduler._pending_io_by_thread[0] = pending_before

    native_tid = threading.get_native_id()
    bridge.register_thread(native_tid, 0)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    accepted: socket.socket | None = None
    try:
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
        server.listen(1)
        client.connect(("127.0.0.1", port))
        accepted, _ = server.accept()
        expected_resource = f"socket:127.0.0.1:{port}"

        # Clear any connect-time events before the test send.
        dispatcher.poll()
        bridge.drain(0)

        # Unsuppressed send performed BEFORE entering _suppress_endpoint_io().
        client.sendall(b"before")
        # Ensure the event is delivered to bridge._pending without draining it.
        dispatcher.poll()

        prev_machinery = getattr(_scheduler_tls, "_in_dpor_machinery", False)
        with _suppress_endpoint_io():
            with scheduler._condition:
                _scheduler_tls._in_dpor_machinery = True
                try:
                    scheduler._drain_preload_bridge_unlocked(0)
                finally:
                    _scheduler_tls._in_dpor_machinery = prev_machinery

            # Capture any event drained for the earlier unsuppressed send.
            recorder_events_before = list(pending_before)
            pending_before.clear()

            # Suppressed send performed INSIDE _suppress_endpoint_io().
            client.sendall(b"inside")
            dispatcher.poll()
            with scheduler._condition:
                _scheduler_tls._in_dpor_machinery = True
                try:
                    scheduler._drain_preload_bridge_unlocked(0)
                finally:
                    _scheduler_tls._in_dpor_machinery = prev_machinery
            recorder_events_inside = list(pending_before)

        assert recorder_events_before, (
            f"Unsuppressed {expected_resource} send before _suppress_endpoint_io() was dropped on drain"
        )
        assert not recorder_events_inside, (
            f"Socket send inside _suppress_endpoint_io() should be dropped, got {recorder_events_inside}"
        )
    finally:
        bridge.unregister_thread(native_tid)
        bridge.clear()
        dispatcher.stop()
        if accepted is not None:
            accepted.close()
        client.close()
        server.close()
        clear_permanent_suppressions()
