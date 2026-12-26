"""Tests for _PreloadBridge event-kind mapping (LD_PRELOAD -> DPOR access kind)."""

from __future__ import annotations

import threading

from frontrun._preload_io import PreloadIOEvent
from frontrun._sql_endpoint_suppression import (
    _set_active_sql_io_context,
    clear_permanent_suppressions,
    get_active_sql_io_context,
    suppress_sql_write,
)
from frontrun.dpor import _PreloadBridge


class TestPreloadBridgeKindMapping:
    """The bridge must map libc op kinds to the correct DPOR access kind."""

    def test_sql_write_maps_to_write(self) -> None:
        """A sql_write event is a SQL *send* and must bucket as 'write'.

        Previously the bridge used ``"write" if kind == "write" else "read"``,
        which dropped sql_write into the read bucket — so two threads' SQL
        sends never conflicted through this path.  The resource for a sql_write
        event is raw SQL text (not a ``socket:`` endpoint), so the socket
        suppression filters do not apply.
        """
        bridge = _PreloadBridge()
        bridge.register_thread(os_tid=1000, dpor_id=0)

        ev = PreloadIOEvent(
            kind="sql_write",
            resource_id="UPDATE accounts SET balance = balance - 1 WHERE id = 1",
            fd=5,
            pid=1,
            tid=1000,
        )
        bridge.listener(ev)

        events = bridge.drain(0)
        # Table-level write + database-level read intent lock (to conflict with opaque DDL/DB writes)
        mapped = {(ev[2], ev[1]) for ev in events}
        assert ("sql:accounts", "write") in mapped, f"sql_write must map table access to DPOR 'write', got {events}"
        assert ("sql:__database__", "read") in mapped, f"sql_write must emit DB read intent lock, got {events}"

    def test_unregister_thread_discards_sql_trace_context(self) -> None:
        """A reused native TID must not inherit a dead worker's SQL details."""
        tid = threading.get_native_id()
        bridge = _PreloadBridge()
        bridge.register_thread(os_tid=tid, dpor_id=0)
        _set_active_sql_io_context("SELECT 1", None, "format")
        assert get_active_sql_io_context(tid)[0] == "SQL: SELECT 1"

        bridge.unregister_thread(tid)

        assert get_active_sql_io_context(tid) == (None, None)

    def test_clear_discards_all_sql_trace_contexts(self) -> None:
        """Execution cleanup must not retain SQL details for reused native TIDs."""
        tid = threading.get_native_id()
        bridge = _PreloadBridge()
        bridge.register_thread(os_tid=tid, dpor_id=0)
        _set_active_sql_io_context("SELECT 1", None, "format")
        assert get_active_sql_io_context(tid)[0] == "SQL: SELECT 1"

        bridge.clear()

        assert get_active_sql_io_context(tid) == (None, None)

    def test_suppressed_sql_write_is_dropped(self) -> None:
        """Raw SQL wire events are redundant once SQL parsing reported rows."""
        clear_permanent_suppressions()
        bridge = _PreloadBridge()
        tid = threading.get_native_id()
        bridge.register_thread(os_tid=tid, dpor_id=0)
        suppress_sql_write("SELECT value FROM accounts WHERE id = 1")

        ev = PreloadIOEvent(
            kind="sql_write",
            resource_id="SELECT value FROM accounts WHERE id = 1",
            fd=5,
            pid=1,
            tid=tid,
        )
        bridge.listener(ev)

        assert bridge.drain(0) == []

    def test_unsuppressed_sql_write_still_buffers_as_fallback(self) -> None:
        clear_permanent_suppressions()
        bridge = _PreloadBridge()
        tid = threading.get_native_id()
        bridge.register_thread(os_tid=tid, dpor_id=0)

        ev = PreloadIOEvent(kind="sql_write", resource_id="CALL unknown_proc()", fd=5, pid=1, tid=tid)
        bridge.listener(ev)

        events = bridge.drain(0)
        assert len(events) == 1
        assert events[0][1] == "write"

    def test_plain_write_still_maps_to_write(self) -> None:
        bridge = _PreloadBridge()
        bridge.register_thread(os_tid=1000, dpor_id=0)
        ev = PreloadIOEvent(kind="write", resource_id="file:/tmp/x", fd=5, pid=1, tid=1000)
        bridge.listener(ev)
        events = bridge.drain(0)
        assert len(events) == 1
        assert events[0][1] == "write"

    def test_read_still_maps_to_read(self) -> None:
        bridge = _PreloadBridge()
        bridge.register_thread(os_tid=1000, dpor_id=0)
        ev = PreloadIOEvent(kind="read", resource_id="file:/tmp/x", fd=5, pid=1, tid=1000)
        bridge.listener(ev)
        events = bridge.drain(0)
        assert len(events) == 1
        assert events[0][1] == "read"

    def test_connect_maps_to_read(self) -> None:
        """connect stays a 'read' (a connection is a read-like access point)."""
        bridge = _PreloadBridge()
        bridge.register_thread(os_tid=1000, dpor_id=0)
        ev = PreloadIOEvent(kind="connect", resource_id="socket:127.0.0.1:5432", fd=5, pid=1, tid=1000)
        bridge.listener(ev)
        events = bridge.drain(0)
        assert len(events) == 1
        assert events[0][1] == "read"

    def test_sql_write_parses_to_shared_table_key(self) -> None:
        """Different raw SQL statements modifying the same table must share a DPOR object key.

        Hashing literal SQL strings under-merges: UPDATE accounts ... - 1 vs - 2
        would get disjoint keys and DPOR would silently miss the race.
        """
        clear_permanent_suppressions()
        bridge = _PreloadBridge()
        bridge.register_thread(os_tid=1000, dpor_id=0)
        bridge.register_thread(os_tid=1001, dpor_id=1)

        bridge.listener(
            PreloadIOEvent(
                kind="sql_write",
                resource_id="UPDATE accounts SET balance = balance - 10 WHERE id = 1",
                fd=5,
                pid=1,
                tid=1000,
            )
        )
        bridge.listener(
            PreloadIOEvent(
                kind="sql_write",
                resource_id="UPDATE accounts SET balance = balance - 20 WHERE id = 1",
                fd=6,
                pid=1,
                tid=1001,
            )
        )
        ev0 = bridge.drain(0)
        ev1 = bridge.drain(1)
        assert ev0 and ev1
        keys0 = {e[0] for e in ev0 if e[1] == "write"}
        keys1 = {e[0] for e in ev1 if e[1] == "write"}
        assert keys0 & keys1, f"Conflicting SQL writes on same table must share a write key: {ev0} vs {ev1}"

    def test_sql_write_unparseable_falls_back_to_shared_database_key(self) -> None:
        """Two distinct unparseable SQL statements must share the conservative database write key."""
        clear_permanent_suppressions()
        bridge = _PreloadBridge()
        bridge.register_thread(os_tid=1000, dpor_id=0)
        bridge.register_thread(os_tid=1001, dpor_id=1)

        bridge.listener(PreloadIOEvent(kind="sql_write", resource_id="CALL proc_a()", fd=5, pid=1, tid=1000))
        bridge.listener(PreloadIOEvent(kind="sql_write", resource_id="CALL proc_b()", fd=6, pid=1, tid=1001))

        ev0 = bridge.drain(0)
        ev1 = bridge.drain(1)
        assert len(ev0) == 1 and len(ev1) == 1
        assert ev0[0][0] == ev1[0][0]
        assert ev0[0][2] == "sql:__database__"
        assert ev0[0][1] == "write"

    def test_file_io_does_not_inherit_stale_sql_trace_context(self) -> None:
        """Non-SQL file I/O events must not be mislabeled with stale SQL trace context."""
        clear_permanent_suppressions()
        tid = threading.get_native_id()
        bridge = _PreloadBridge()
        bridge.register_thread(os_tid=tid, dpor_id=0)
        _set_active_sql_io_context("SELECT 1", None, "format")

        bridge.listener(PreloadIOEvent(kind="write", resource_id="file:/tmp/data.txt", fd=5, pid=1, tid=tid))
        events = bridge.drain(0)
        assert len(events) == 1
        assert events[0][3] is None, f"file I/O inherited stale SQL detail: {events[0][3]!r}"
