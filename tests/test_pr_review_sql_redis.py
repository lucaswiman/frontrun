"""Deterministic regression tests (red-phase TDD) for PR #293 SQL and Redis findings."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import types
from typing import Any

import pytest
from sqlglot import exp

from frontrun import _sql_cursor, _sql_cursor_async
from frontrun._io_detection import pop_task_dpor_context, push_task_dpor_context
from frontrun._redis_client_async import _dispatch_async
from frontrun._redis_parsing import parse_redis_access
from frontrun._sql_cursor import (
    _intercept_execute,
    _report_sql_access,
    patch_sql,
    set_lock_timeout,
    unpatch_sql,
)
from frontrun._sql_cursor_async import (
    _report_and_execute_sql_async,
    patch_sql_async,
    unpatch_sql_async,
)
from frontrun._sql_parsing import LockIntent, parse_sql_access
from frontrun._sql_predicates import extract_row_level_access
from frontrun._sql_sqlite_write_lock import is_sqlite_write_lock


class _DummySqlScheduler:
    def __init__(self) -> None:
        self.released_calls: list[tuple[int, list[str] | None]] = []

    def report_and_wait(self, _frame: Any, _task_id: int) -> bool:
        return True

    def acquire_row_locks(self, _task_id: int, resources: list[str]) -> list[str]:
        return list(resources)

    def release_row_locks(self, task_id: int, resources: list[str] | None = None) -> None:
        self.released_calls.append((task_id, list(resources) if resources is not None else None))


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM accounts WHERE id = 1 FOR UPDATE NOWAIT",
        "SELECT * FROM accounts WHERE id = 1 FOR SHARE NOWAIT",
    ],
)
def test_select_for_update_and_share_nowait_emit_write_not_weak_read(sql: str) -> None:
    """Non-blocking FOR UPDATE/SHARE NOWAIT must emit row kind 'write' and queue no row lock."""
    events: list[tuple[str, str]] = []
    tokens, store = push_task_dpor_context(
        scheduler=_DummySqlScheduler(),
        thread_id=0,
        io_reporter=lambda res_id, kind: events.append((res_id, kind)),
        tx_store=True,
    )
    try:
        store._in_transaction = True
        store._is_autobegin = False
        store._tx_buffer = []
        _report_sql_access(
            sql,
            None,
            db_obj=None,
            is_executemany=False,
            paramstyle="format",
            defer_tx_lock_release=True,
        )
        all_events = events + list(getattr(store, "_tx_buffer", []))
        row_events = [(res, kind) for res, kind in all_events if res == "sql:accounts:(('id', '1'),)"]
        assert row_events, f"expected row event for accounts id=1, got {all_events}"
        assert all(kind == "write" for _res, kind in row_events), f"expected 'write', got {row_events}"
        assert getattr(store, "_pending_row_locks", []) == []
    finally:
        pop_task_dpor_context(tokens)


def test_backtick_inside_string_literal_preserves_pg_double_quoted_ident() -> None:
    """A backtick inside a single-quoted string literal must not switch parsing to MySQL dialect."""
    sql = """UPDATE accounts SET "id" = 2 WHERE id = 1 AND note = 'a`b'"""
    access = parse_sql_access(sql)
    assert access.ast is not None
    assignments = access.ast.args.get("expressions") or []
    assert assignments
    lhs = assignments[0].this
    assert isinstance(lhs, exp.Column), f'expected "id" to parse as Column, got {type(lhs).__name__}: {lhs!r}'
    assert lhs.name.lower() == "id"
    # Because UPDATE mutates its own WHERE predicate column "id", row-level narrowing must return None.
    rows = extract_row_level_access(sql, ast=access.ast)
    assert rows is None, f"expected table-level fallback (None) when WHERE column 'id' is mutated, got {rows!r}"


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("SERVER", "KEYSPACE"),
        ("cpu", "all"),
    ],
)
def test_redis_info_bare_and_multi_section_emit_keyspace_write(args: tuple[str, ...]) -> None:
    """Bare INFO and multi-section INFO containing keyspace-dependent sections must emit keyspace='write'."""
    result = parse_redis_access("INFO", args)
    assert result.keyspace == "write", f"INFO {args!r} returned keyspace={result.keyspace!r}"


def test_select_for_share_skip_locked_parsed_nonblocking_and_emits_write() -> None:
    """FOR SHARE SKIP LOCKED must not be parsed as blocking LockIntent.SHARE and must emit row 'write'."""
    sql = "SELECT * FROM jobs WHERE id = 1 FOR SHARE SKIP LOCKED"
    access = parse_sql_access(sql)
    assert access.lock_intent is not None
    assert access.lock_intent is not LockIntent.SHARE, f"expected non-blocking lock intent, got {access.lock_intent!r}"

    events: list[tuple[str, str]] = []
    tokens, store = push_task_dpor_context(
        scheduler=_DummySqlScheduler(),
        thread_id=0,
        io_reporter=lambda res_id, kind: events.append((res_id, kind)),
        tx_store=True,
    )
    try:
        store._in_transaction = True
        store._is_autobegin = False
        store._tx_buffer = []
        _report_sql_access(
            sql,
            None,
            db_obj=None,
            is_executemany=False,
            paramstyle="format",
            defer_tx_lock_release=True,
        )
        all_events = events + list(getattr(store, "_tx_buffer", []))
        row_events = [(res, kind) for res, kind in all_events if res == "sql:jobs:(('id', '1'),)"]
        assert row_events, f"expected row event for jobs id=1, got {all_events}"
        assert all(kind == "write" for _res, kind in row_events), f"expected 'write', got {row_events}"
        assert getattr(store, "_pending_row_locks", []) == []
    finally:
        pop_task_dpor_context(tokens)


def test_async_redis_dispatch_does_not_mask_error_with_cancelled_error() -> None:
    """_dispatch_async's finally block must not mask an unwinding RuntimeError with CancelledError."""

    async def scenario() -> None:
        async def failing_original(_self: Any) -> Any:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            await _dispatch_async(failing_original, None, True)
        # Clear the self-cancel we queued inside failing_original so asyncio.run()
        # exits cleanly after verifying RuntimeError propagated unmasked.
        task = asyncio.current_task()
        assert task is not None
        task.uncancel()

    asyncio.run(scenario())


def test_async_sqlite_cancel_on_closed_conn_still_finalizes_tx() -> None:
    """CancelledError on a closed aiosqlite connection must propagate and still clear _in_transaction."""

    async def scenario() -> None:
        native = sqlite3.connect(":memory:")
        assert not native.in_transaction

        class _ClosedAioSqliteConn:
            def __init__(self, conn: sqlite3.Connection) -> None:
                self._connection = conn

            async def _execute(self, _fn: Any, *_args: Any, **_kwargs: Any) -> Any:
                raise ValueError("no active connection")

        db_obj = _ClosedAioSqliteConn(native)
        tokens, store = push_task_dpor_context(
            scheduler=_DummySqlScheduler(),
            thread_id=0,
            io_reporter=lambda _res, _kind: None,
            tx_store=True,
        )
        try:
            store._in_transaction = True
            store._is_autobegin = False
            store._tx_buffer = []
            store._tx_connection = db_obj

            async def cancelled_orig() -> Any:
                raise asyncio.CancelledError

            with pytest.raises(asyncio.CancelledError):
                await _report_and_execute_sql_async(
                    "SELECT 1",
                    None,
                    db_obj=db_obj,
                    is_executemany=False,
                    paramstyle="qmark",
                    call_orig=cancelled_orig,
                )
            assert getattr(store, "_in_transaction", False) is False
        finally:
            pop_task_dpor_context(tokens)
            native.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("driver_case", ["psycopg2_sync", "psycopg_sync", "psycopg_async", "asyncpg_async"])
def test_connect_closes_conn_when_set_lock_timeout_fails(
    driver_case: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patched connect() must close the newly opened connection if SET lock_timeout raises."""

    class _FakeSyncCursor:
        def __init__(self, conn: _FakeSyncConn) -> None:
            self.connection = conn

        def execute(self, _sql: str, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("boom")

        def executemany(self, _sql: str, *_args: Any, **_kwargs: Any) -> None:
            return None

        def close(self) -> None:
            return None

    class _FakeSyncConn:
        def __init__(self) -> None:
            self.autocommit = False
            self.closed = False

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    class _FakeAsyncCursor:
        def __init__(self, conn: _FakeAsyncConn) -> None:
            self.connection = conn

        async def __aenter__(self) -> _FakeAsyncCursor:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def execute(self, _sql: str, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("boom")

        async def executemany(self, _sql: str, *_args: Any, **_kwargs: Any) -> None:
            return None

    class _FakeAsyncConn:
        def __init__(self) -> None:
            self.autocommit = False
            self.closed = False

        async def set_autocommit(self, value: bool) -> None:
            self.autocommit = value

        def cursor(self) -> _FakeAsyncCursor:
            return _FakeAsyncCursor(self)

        async def execute(self, _sql: str, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("boom")

        async def commit(self) -> None:
            return None

        async def rollback(self) -> None:
            return None

        async def close(self) -> None:
            self.closed = True

    if driver_case in ("psycopg2_sync", "psycopg_sync"):
        conn = _FakeSyncConn()
        mod_name = "psycopg2" if driver_case == "psycopg2_sync" else "psycopg"
        fake_mod = types.ModuleType(mod_name)
        fake_mod.connect = lambda *_a, **_kw: conn  # type: ignore[attr-defined]
        if driver_case == "psycopg2_sync":
            fake_ext = types.ModuleType("psycopg2.extensions")
            fake_ext.cursor = _FakeSyncCursor  # type: ignore[attr-defined]
            fake_ext.connection = _FakeSyncConn  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "psycopg2", fake_mod)
            monkeypatch.setitem(sys.modules, "psycopg2.extensions", fake_ext)
        else:
            fake_mod.Cursor = _FakeSyncCursor  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "psycopg", fake_mod)

        was_patched = _sql_cursor._sql_patched
        if was_patched:
            unpatch_sql()
        set_lock_timeout(100)
        try:
            patch_sql()
            with pytest.raises(RuntimeError, match="boom"):
                fake_mod.connect()
            assert conn.closed is True, f"{driver_case} leaked connection when SET lock_timeout failed"
        finally:
            set_lock_timeout(None)
            unpatch_sql()
            if was_patched:
                patch_sql()
    else:
        conn = _FakeAsyncConn()
        if driver_case == "psycopg_async":
            fake_psycopg = types.ModuleType("psycopg")

            class _FakePsycopgAsyncConn(_FakeAsyncConn):
                @classmethod
                async def connect(cls, *_a: Any, **_kw: Any) -> _FakeAsyncConn:
                    return conn

            fake_psycopg.AsyncConnection = _FakePsycopgAsyncConn  # type: ignore[attr-defined]
            fake_psycopg.AsyncCursor = _FakeAsyncCursor  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
            target_connect = lambda: _FakePsycopgAsyncConn.connect()  # noqa: E731
        else:
            fake_asyncpg = types.ModuleType("asyncpg")
            fake_asyncpg.Connection = _FakeAsyncConn  # type: ignore[attr-defined]

            async def _fake_asyncpg_connect(*_a: Any, **_kw: Any) -> _FakeAsyncConn:
                return conn

            fake_asyncpg.connect = _fake_asyncpg_connect  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "asyncpg", fake_asyncpg)
            target_connect = lambda: fake_asyncpg.connect()  # noqa: E731

        was_patched = _sql_cursor_async._sql_async_patched
        if was_patched:
            unpatch_sql_async()
        set_lock_timeout(100)
        try:
            patch_sql_async()
            with pytest.raises(RuntimeError, match="boom"):
                asyncio.run(target_connect())
            assert conn.closed is True, f"{driver_case} leaked connection when SET lock_timeout failed"
        finally:
            set_lock_timeout(None)
            unpatch_sql_async()
            if was_patched:
                patch_sql_async()


def test_sqlite_executescript_keeps_sqlite_write_lock_during_execution() -> None:
    """executescript() must not release the SQLite write lock before original_method runs."""
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    scheduler = _DummySqlScheduler()
    tokens, store = push_task_dpor_context(
        scheduler=scheduler,
        thread_id=0,
        io_reporter=lambda _res, _kind: None,
        tx_store=True,
    )
    released_early: list[bool] = []
    try:
        write_lock = "sqlite:write-lock:test"
        store._in_transaction = True
        store._is_autobegin = False
        store._tx_buffer = []
        store._tx_connection = conn
        store._held_row_locks = {write_lock}
        store._sqlite_write_locks = {write_lock: conn}

        def fake_orig(_self: Any, _sql: str) -> Any:
            early = any(
                resources is None or any(is_sqlite_write_lock(r) for r in resources)
                for _tid, resources in scheduler.released_calls
            )
            released_early.append(early)
            return None

        _intercept_execute(
            fake_orig,
            cur,
            "INSERT INTO t VALUES (2)",
            None,
            is_executescript=True,
            paramstyle="qmark",
        )
        assert released_early == [False], (
            f"SQLite write lock was released before executescript() ran: {scheduler.released_calls}"
        )
    finally:
        pop_task_dpor_context(tokens)
        conn.close()


def test_compound_commit_begin_dml_buffers_trailing_dml() -> None:
    """In 'COMMIT; BEGIN; UPDATE ...', BEGIN must reopen _in_transaction so the trailing UPDATE is buffered."""
    events: list[tuple[str, str]] = []
    tokens, store = push_task_dpor_context(
        scheduler=_DummySqlScheduler(),
        thread_id=0,
        io_reporter=lambda res_id, kind: events.append((res_id, kind)),
        tx_store=True,
    )
    try:
        store._in_transaction = True
        store._is_autobegin = False
        store._tx_buffer = []
        deferred: list[Any] = []

        _report_sql_access(
            "COMMIT; BEGIN; UPDATE accounts SET balance = 1",
            None,
            db_obj=None,
            defer_tx_lock_release=True,
            deferred_tx_end=deferred,
        )

        assert store._in_transaction is True, "expected BEGIN after COMMIT to leave _in_transaction=True"
        buffered_resources = [res for res, _kind in store._tx_buffer]
        assert any(res == "sql:accounts" for res in buffered_resources), (
            f"expected trailing UPDATE accounts to be buffered in _tx_buffer, got buffer={store._tx_buffer!r}, "
            f"immediate={events!r}"
        )
    finally:
        pop_task_dpor_context(tokens)
