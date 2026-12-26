"""Second-pass regression tests for LD_PRELOAD bridge, endpoint suppression, and I/O detection."""

from __future__ import annotations

import errno
import socket
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from frontrun import _io_detection, _redis_client
from frontrun import _sql_endpoint_suppression as suppression
from frontrun._dpor_runtime.preload_bridge import _sql_write_to_dpor_accesses
from frontrun._sql_parsing import SqlAccessResult, TxOp


class TestSqlWriteToDporAccessesSoundness:
    """Finding #6: _sql_write_to_dpor_accesses must match _sql_cursor identity and fail closed."""

    def test_opaque_with_non_empty_tables_emits_database_write(self) -> None:
        fake = SqlAccessResult(set(), {"users"}, None, None, None, opaque=True)
        with patch("frontrun._sql_parsing.parse_sql_access", return_value=fake):
            pairs = _sql_write_to_dpor_accesses("UPDATE users SET x = side_effect_fn()")
        assert ("sql:__database__", "write") in pairs

    def test_table_write_emits_database_read_intent_lock(self) -> None:
        pairs = _sql_write_to_dpor_accesses("UPDATE accounts SET balance = balance - 10")
        assert ("sql:__database__", "read") in pairs

    def test_compound_begin_with_opaque_does_not_return_empty(self) -> None:
        fake = SqlAccessResult(set(), set(), None, TxOp.BEGIN, None, opaque=True)
        with patch("frontrun._sql_parsing.parse_sql_access", return_value=fake):
            pairs = _sql_write_to_dpor_accesses("BEGIN; CALL side_effect()")
        assert ("sql:__database__", "write") in pairs

    def test_normalizes_table_identity_and_attaches_db_scope(self) -> None:
        pairs = _sql_write_to_dpor_accesses(
            'UPDATE "public"."Accounts" SET balance = 1',
            db_scope="abc123",
        )
        assert ("sql:accounts:db=abc123", "write") in pairs
        assert ("sql:__database__:db=abc123", "read") in pairs


class TestRedisEndpointSuppressionCanonicalizationAndCleanup:
    """Finding #17: Redis endpoint canonicalization must match Rust/format_socket_peer_resource_id."""

    def test_ipv6_loopback_matches_canonical_rust_resource_id(self) -> None:
        _redis_client.clear_permanent_redis_suppressions()
        try:
            fake_client = SimpleNamespace(
                connection_pool=SimpleNamespace(
                    connection_kwargs={"host": "::1", "port": 6379},
                )
            )
            _redis_client.suppress_redis_endpoint(fake_client)
            expected = _io_detection.format_socket_peer_resource_id(("::1", 6379))
            assert expected is not None
            assert _redis_client.is_redis_endpoint_suppressed(expected)
        finally:
            _redis_client.clear_permanent_redis_suppressions()

    def test_unix_socket_with_special_chars_matches_canonical_resource_id(self) -> None:
        _redis_client.clear_permanent_redis_suppressions()
        try:
            raw_path = "/tmp/redis\twith\\slash.sock"
            fake_client = SimpleNamespace(
                connection_pool=SimpleNamespace(
                    connection_kwargs={"path": raw_path},
                )
            )
            _redis_client.suppress_redis_endpoint(fake_client)
            expected = _io_detection.format_socket_peer_resource_id(raw_path)
            assert expected is not None
            assert _redis_client.is_redis_endpoint_suppressed(expected)
        finally:
            _redis_client.clear_permanent_redis_suppressions()

    def test_clear_permanent_suppressions_clears_redis_suppressions(self) -> None:
        fake_client = SimpleNamespace(
            connection_pool=SimpleNamespace(
                connection_kwargs={"host": "127.0.0.1", "port": 6399},
            )
        )
        _redis_client.suppress_redis_endpoint(fake_client)
        assert _redis_client.is_redis_endpoint_suppressed("socket:127.0.0.1:6399")
        suppression.clear_permanent_suppressions()
        assert not _redis_client.is_redis_endpoint_suppressed("socket:127.0.0.1:6399")


class TestConnEndpointCacheSoundness:
    """Finding #18: _conn_endpoint_cache must not permanently cache None."""

    def test_transient_getpeername_failure_not_permanently_cached(self) -> None:
        class FlakyConn:
            def __init__(self) -> None:
                self.calls = 0

            def fileno(self) -> int:
                return 42

        conn = FlakyConn()
        with patch.object(
            suppression,
            "_peer_from_fd",
            side_effect=[None, ("127.0.0.1", 5432)],
        ):
            first = suppression._resolve_conn_endpoint(conn)
            second = suppression._resolve_conn_endpoint(conn)
        assert first is None
        assert second == "socket:127.0.0.1:5432"


class TestIoDetectionSecondPass:
    """Findings #12, #13, #16, #17 (MEDIUM) in _io_detection.py."""

    def test_pop_task_dpor_context_empty_list_does_not_wipe_contextvars(self) -> None:
        marker = object()
        tokens, _ = _io_detection.push_task_dpor_context(io_reporter=marker)
        try:
            _io_detection.pop_task_dpor_context([])
            assert _io_detection.get_io_reporter() is marker
        finally:
            _io_detection.pop_task_dpor_context(tokens)

    def test_patch_io_rolls_back_refcount_on_error(self) -> None:
        orig_count = _io_detection._io_patch_count
        with (
            patch.object(_io_detection, "_io_patch_count", 0),
            patch.object(_io_detection, "_io_patched", False),
            patch("socket.socket", side_effect=AttributeError("boom")),
        ):
            # Trigger failure inside patch_io by making a patch target fail.
            with patch.object(_io_detection, "_orig_open", None):
                pass

        # Direct test: simulate AttributeError while setting socket method.
        class _BrokenSock:
            pass

        with (
            patch.object(_io_detection, "_io_patch_count", 0),
            patch.object(_io_detection, "_io_patched", False),
            patch("frontrun._io_detection.socket.socket", _BrokenSock),
        ):
            with pytest.raises(AttributeError):
                _io_detection.patch_io()
            assert _io_detection._io_patch_count == 0
            assert _io_detection._io_patched is False
        assert _io_detection._io_patch_count == orig_count

    def test_dev_null_is_ignored_matching_rust_preload(self) -> None:
        assert _io_detection._file_resource_id("/dev/null") is None
        assert _io_detection._file_resource_id("/dev/urandom") is None

    def test_nonblocking_connect_ex_einprogress_reports_event(self) -> None:
        events: list[tuple[str, str]] = []
        _io_detection.patch_io()
        prev = _io_detection.get_io_reporter()
        _io_detection.set_io_reporter(lambda res, kind: events.append((res, kind)))
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                with patch.object(_io_detection, "_orig_sock_connect_ex", return_value=errno.EINPROGRESS):
                    rc = s.connect_ex(("127.0.0.1", 59999))
                assert rc == errno.EINPROGRESS
                assert ("socket:127.0.0.1:59999", "write") in events
            finally:
                s.close()
        finally:
            _io_detection.set_io_reporter(prev)
            _io_detection.unpatch_io()


class TestActiveSqlIoContextLifecycle:
    """Finding #14 (MEDIUM): _ACTIVE_SQL_IO_CONTEXTS must be cleared when cursor.execute finishes."""

    def test_active_sql_io_context_cleared_after_sqlite_execute(self) -> None:
        import sqlite3

        from frontrun._sql_cursor import patch_sql, unpatch_sql

        patch_sql()
        tid = threading.get_native_id()
        suppression._clear_active_sql_io_context(tid)
        try:
            conn = sqlite3.connect(":memory:")
            try:
                cur = conn.cursor()
                cur.execute("CREATE TABLE t (id INTEGER)")
                cur.execute("INSERT INTO t VALUES (1)")
                detail, chain = suppression.get_active_sql_io_context(tid)
                assert detail is None and chain is None
            finally:
                conn.close()
        finally:
            suppression._clear_active_sql_io_context(tid)
            unpatch_sql()
