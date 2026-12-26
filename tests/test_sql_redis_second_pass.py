"""Second-pass regression tests for SQL, Redis, DB-scope, and Django contrib soundness."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import sys
import tempfile
import types
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from frontrun import _sql_cursor, _sql_cursor_async
from frontrun._io_detection import set_dpor_scheduler, set_dpor_thread_id, set_io_reporter, tx_store
from frontrun._redis_parsing import parse_redis_access
from frontrun._sql_db_scope import _get_connection_db_scope, _normalize_db_identity
from frontrun._sql_endpoint_suppression import clear_permanent_suppressions, is_sql_write_suppressed
from frontrun._sql_insert_tracker import clear_insert_tracker, get_records, get_uncaptured_tables
from frontrun._sql_params import _python_to_sql_literal, resolve_parameters
from frontrun._sql_parsing import SavepointOp, TxOp, parse_sql_access
from frontrun._sql_predicates import extract_row_level_access
from frontrun._sql_sqlite_write_lock import _sqlite_statement_needs_write_lock
from frontrun._sql_transactions import _handle_tx_op, reset_connection_state
from frontrun.contrib.django._shared import wrap_async_task


class _FakeScheduler:
    """Minimal DPOR scheduler double recording row-lock acquire/release calls."""

    def __init__(self) -> None:
        self.acquired: list[list[str]] = []
        self.released: list[list[str] | None] = []
        self.before_io_calls: list[int] = []

    def acquire_row_locks(self, task_id: int, resources: list[str]) -> list[str]:
        self.acquired.append(list(resources))
        return list(resources)

    def release_row_locks(self, task_id: int, resources: list[str] | None) -> None:
        self.released.append(None if resources is None else list(resources))

    def before_io(self, task_id: int) -> bool:
        self.before_io_calls.append(task_id)
        return True

    def report_and_wait(self, _frame: Any, _task_id: int) -> bool:
        return True

    def on_io_complete(self, task_id: int) -> None:
        pass


def _make_pg_cursor(rowcount: int = 0) -> Any:
    """Build a minimal PostgreSQL-shaped cursor recognized by ``_detect_driver``."""
    conn_cls = type(
        "Connection",
        (),
        {"__module__": "psycopg2.extensions", "autocommit": False},
    )
    conn = conn_cls()

    class _Cursor:
        def __init__(self) -> None:
            self.connection = conn
            self.rowcount = rowcount
            self.lastrowid = None

    return _Cursor()


def _set_dpor_context(ctx: tuple[Any, int] | None) -> None:
    if ctx is None:
        set_dpor_scheduler(None)
        set_dpor_thread_id(None)
    else:
        set_dpor_scheduler(ctx[0])
        set_dpor_thread_id(ctx[1])


def _reset_tls_and_reporters() -> None:
    reset_connection_state()
    set_io_reporter(None)
    _set_dpor_context(None)
    clear_insert_tracker()
    clear_permanent_suppressions()


@pytest.fixture(autouse=True)
def _clean_state() -> Any:
    _reset_tls_and_reporters()
    yield
    _reset_tls_and_reporters()


# ---------------------------------------------------------------------------
# 1. sqlglot.errors.TokenError fail-closed handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM t WHERE s = 'unterminated",
        "SELECT * FROM t WHERE x = 'abc\\",
        "SELECT /* unterminated comment FROM t",
    ],
)
def test_token_error_fails_closed_in_parse_and_predicates(sql: str) -> None:
    """TokenError must not escape; parse_sql_access returns opaque=True and row extraction returns None."""
    access = parse_sql_access(sql)
    assert access.opaque is True
    assert extract_row_level_access(sql) is None


def test_mysql_backslash_quote_does_not_raise_token_error() -> None:
    """MySQL backslash-escaped quotes parse without raising TokenError."""
    sql = r"SELECT * FROM t WHERE s = 'it\'s %s' AND id = %s"
    access = parse_sql_access(sql)
    assert "t" in access.read_tables or access.opaque is True


# ---------------------------------------------------------------------------
# 2. Advisory locks: literal vs non-literal must share a conflicting resource
# ---------------------------------------------------------------------------


def test_advisory_lock_literal_and_dynamic_share_resource() -> None:
    """pg_advisory_lock(42) and pg_advisory_lock(hashtext('foo')) must conflict."""
    lit = parse_sql_access("SELECT pg_advisory_lock(42)")
    dyn = parse_sql_access("SELECT pg_advisory_lock(hashtext('foo'))")
    expr = parse_sql_access("SELECT pg_advisory_lock(1 + 41)")

    assert lit.write_tables & dyn.write_tables, f"under-merge: {lit.write_tables} vs {dyn.write_tables}"
    assert lit.write_tables & expr.write_tables, f"under-merge: {lit.write_tables} vs {expr.write_tables}"


@pytest.mark.parametrize(
    "func_name",
    ["pg_try_advisory_lock", "pg_try_advisory_xact_lock"],
)
def test_try_advisory_lock_conflicts_with_literal_and_dynamic(func_name: str) -> None:
    """pg_try_advisory[_xact]_lock must share a resource across literal and dynamic args."""
    lit = parse_sql_access(f"SELECT {func_name}(42)")
    dyn = parse_sql_access(f"SELECT {func_name}(hashtext('foo'))")
    assert lit.write_tables & dyn.write_tables, f"{func_name} under-merge: {lit.write_tables} vs {dyn.write_tables}"


# ---------------------------------------------------------------------------
# 3. Subquery table alias shadowing outer alias in UPDATE / DELETE
# ---------------------------------------------------------------------------


def test_update_write_tables_ignores_shadowing_subquery_alias() -> None:
    """A subquery alias ``c AS b`` must not drop outer target table ``b`` from write_tables."""
    access = parse_sql_access(
        "UPDATE a JOIN b ON a.id = b.id SET b.x = 1 WHERE EXISTS (SELECT 1 FROM c AS b WHERE c.id = 1)"
    )
    assert "b" in access.write_tables


def test_delete_write_tables_ignores_shadowing_subquery_alias() -> None:
    """A subquery alias ``c AS b`` must not drop outer target table ``b`` from write/delete_tables."""
    access = parse_sql_access(
        "DELETE b FROM a JOIN b ON a.id = b.id WHERE EXISTS (SELECT 1 FROM c AS b WHERE c.id = 1)"
    )
    assert "b" in access.write_tables
    assert access.delete_tables is not None and "b" in access.delete_tables


# ---------------------------------------------------------------------------
# 4. UPDATE tuple assignment mutating WHERE column
# ---------------------------------------------------------------------------


def test_update_tuple_assignment_triggers_mutated_cols_guard() -> None:
    """UPDATE t SET (id, x) = (2, 3) WHERE id = 1 mutates ``id`` and must return None."""
    assert extract_row_level_access("UPDATE t SET (id, x) = (2, 3) WHERE id = 1") is None


# ---------------------------------------------------------------------------
# 5. DB-scope under-merge: psycopg3 info.port, asyncpg unix socket, unpatched sqlite3
# ---------------------------------------------------------------------------


def test_db_scope_psycopg3_info_port_matches_mapping() -> None:
    """psycopg3-shaped info(dbname, port=5433) must preserve port='5433'."""
    conn = SimpleNamespace(info=SimpleNamespace(dbname="app", port=5433))
    got = _normalize_db_identity("connection", conn)
    expected = _normalize_db_identity("mapping", "postgresql", {"dbname": "app", "port": 5433})
    assert got is not None and "5433" in got
    assert got == expected


def test_db_scope_asyncpg_unix_socket_extracts_port() -> None:
    """asyncpg Unix socket path .s.PGSQL.5433 must match TCP port 5433."""
    unix_conn = SimpleNamespace(
        _params=SimpleNamespace(database="app"),
        _addr="/var/run/postgresql/.s.PGSQL.5433",
    )
    tcp_conn = SimpleNamespace(
        _params=SimpleNamespace(database="app"),
        _addr=("localhost", 5433),
    )
    unix_id = _normalize_db_identity("connection", unix_conn)
    tcp_id = _normalize_db_identity("connection", tcp_conn)
    assert unix_id is not None and "5433" in unix_id
    assert unix_id == tcp_id


def test_db_scope_unpatched_sqlite3_connection_resolves_path_scope() -> None:
    """An unpatched sqlite3.Connection must resolve to the same sqlite-path scope as sqlite3.connect(path)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "app.db")
        conn = sqlite3.connect(db_path)
        try:
            got = _get_connection_db_scope(conn)
            expected_id = _normalize_db_identity("sqlite", db_path)
            assert expected_id is not None
            assert got is not None
            from frontrun._sql_db_scope import _stable_db_scope

            assert got == _stable_db_scope(expected_id)
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# 6. ROLLBACK TO <savepoint> must NOT release sqlite:write-lock:*
# ---------------------------------------------------------------------------


def test_rollback_to_savepoint_does_not_release_sqlite_write_lock() -> None:
    """ROLLBACK TO <sp> must keep SQLite database write locks held for the outer transaction."""
    sched = _FakeScheduler()
    _set_dpor_context((sched, 0))
    events: list[tuple[str, str]] = []
    set_io_reporter(lambda res, kind: events.append((res, kind)))

    store = tx_store()
    sqlite_lock = "sqlite:write-lock:abc123"
    row_lock = "sql:t:db=abc123:id=1"
    store._in_transaction = True
    store._held_row_locks = {row_lock}
    store._sqlite_write_locks = {}

    _handle_tx_op(lambda r, k: events.append((r, k)), SavepointOp("savepoint", "sp1"))
    # Simulate acquiring a SQLite write lock inside the savepoint.
    store._held_row_locks.add(sqlite_lock)
    store._sqlite_write_locks[sqlite_lock] = object()

    _handle_tx_op(lambda r, k: events.append((r, k)), SavepointOp("rollback_to", "sp1"))

    assert sqlite_lock in store._held_row_locks
    assert all(rel is None or sqlite_lock not in rel for rel in sched.released), (
        f"sqlite write lock was released on ROLLBACK TO: {sched.released}"
    )


# ---------------------------------------------------------------------------
# 7. LOCK TABLE / LOCK TABLES pre-checks with quoted identifiers & missing mode
# ---------------------------------------------------------------------------


def test_lock_table_quoted_in_keyword_not_split() -> None:
    access = parse_sql_access('LOCK TABLE "a in b" IN ACCESS EXCLUSIVE MODE')
    assert '"a' not in access.write_tables
    assert access.write_tables == {"a in b"} or access.opaque is True


def test_lock_table_quoted_comma_not_split() -> None:
    access = parse_sql_access('LOCK TABLE "a,b" IN ACCESS EXCLUSIVE MODE')
    assert '"a' not in access.write_tables and 'b"' not in access.write_tables
    assert access.write_tables == {"a,b"} or access.opaque is True


def test_lock_tables_backtick_comma_not_split() -> None:
    access = parse_sql_access("LOCK TABLES `a,b` WRITE")
    assert "`a" not in access.read_tables and "b`" not in access.write_tables
    assert access.write_tables == {"a,b"} or access.opaque is True


def test_lock_tables_missing_mode_is_opaque() -> None:
    access = parse_sql_access("LOCK TABLES t1")
    assert access.opaque is True
    assert access.read_tables == set()


# ---------------------------------------------------------------------------
# 8. Compound SQL with non-trailing COMMIT / ROLLBACK
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE t SET x = 1; COMMIT; UPDATE t SET x = 2",
        "COMMIT; BEGIN",
    ],
)
def test_compound_sql_non_trailing_tx_end_defers_lock_release(sql: str) -> None:
    """When defer_tx_lock_release=True, non-trailing COMMIT/ROLLBACK must not release locks early."""
    sched = _FakeScheduler()
    _set_dpor_context((sched, 0))
    set_io_reporter(lambda _res, _kind: None)

    store = tx_store()
    store._in_transaction = True
    store._held_row_locks = {"sql:t:id=1"}

    deferred_tx_end: list[Any] = []
    _sql_cursor._report_sql_access(
        sql,
        db_obj=None,
        defer_tx_lock_release=True,
        deferred_tx_end=deferred_tx_end,
    )

    assert sched.released == [], f"released locks before physical execution: {sched.released}"
    assert "sql:t:id=1" in store._held_row_locks


# ---------------------------------------------------------------------------
# 9. 0-row UPDATE lock release: compound SQL & asyncpg string literal 'RETURNING'
# ---------------------------------------------------------------------------


def test_compound_zero_row_update_does_not_release_row_lock() -> None:
    """Compound SQL with rowcount==0 must not release the UPDATE's row lock."""
    sched = _FakeScheduler()
    _set_dpor_context((sched, 0))
    set_io_reporter(lambda _res, _kind: None)
    tx_store()._in_transaction = True

    cur = _make_pg_cursor(rowcount=0)
    sql = "UPDATE t SET x = 1 WHERE id = 1; SELECT 1 WHERE false"

    _sql_cursor._intercept_execute_scoped(
        lambda _self, _op, *_args, **_kw: None,
        cur,
        sql,
    )

    assert sched.acquired, "expected UPDATE to acquire a DPOR row lock"
    assert sched.released == [], f"compound 0-row UPDATE released locks: {sched.released}"


@pytest.mark.parametrize(
    ("method_name", "result_value"),
    [
        ("fetch", []),
        ("fetchrow", None),
    ],
)
def test_asyncpg_returning_inside_string_literal_does_not_release_lock(
    method_name: str,
    result_value: Any,
) -> None:
    """asyncpg fetch/fetchrow on UPDATE with 'RETURNING' only inside a string literal must not release lock."""
    sched = _FakeScheduler()
    _set_dpor_context((sched, 0))
    set_io_reporter(lambda _res, _kind: None)
    tx_store()._in_transaction = True

    conn_cls = type("Connection", (), {"__module__": "asyncpg.connection"})
    conn = conn_cls()
    sql = "UPDATE t SET msg = 'RETURNING home' WHERE id = 1"

    async def _orig(_self: Any, _op: str, *_args: Any, **_kw: Any) -> Any:
        return result_value

    asyncio.run(
        _sql_cursor_async._intercept_asyncpg_execute(
            _orig,
            conn,
            sql,
            method_name=method_name,
        )
    )

    assert sched.acquired, "expected UPDATE to acquire a DPOR row lock"
    assert sched.released == [], f"asyncpg {method_name} falsely treated string literal as RETURNING: {sched.released}"


# ---------------------------------------------------------------------------
# 10. contrib/django/_shared.py wrap_async_task connection isolation & suppression
# ---------------------------------------------------------------------------


def test_wrap_async_task_does_not_share_thread_local_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two concurrent async tasks must not clobber each other's thread-local Django connection."""
    import contextvars

    # Simulate asgiref.sync.ThreadSensitiveContext: each entered context owns an
    # isolated single-thread executor / connection slot, while calls outside any
    # context share a single global slot (the old clobbering bug).
    ctx_conn_var: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("ctx_conn", default=None)
    shared_slot: dict[str, Any] = {}
    context_entries = 0
    clobbered = False

    class _FakeDjangoConn:
        vendor = "postgresql"

        def __init__(self) -> None:
            self.is_open = False
            self.executed: list[str] = []

        def close(self) -> None:
            self.is_open = False

        def ensure_connection(self) -> None:
            self.is_open = True

        def cursor(self) -> Any:
            conn = self

            class _Cur:
                def __enter__(self) -> _Cur:
                    return self

                def __exit__(self, *_exc: Any) -> None:
                    pass

                def execute(self, sql: str) -> None:
                    conn.executed.append(sql)

            return _Cur()

    class _FakeConnections:
        def __getitem__(self, _alias: str) -> _FakeDjangoConn:
            slot = ctx_conn_var.get()
            if slot is None:
                slot = shared_slot
            if "conn" not in slot:
                slot["conn"] = _FakeDjangoConn()
            return slot["conn"]

    class _FakeThreadSensitiveContext:
        def __init__(self) -> None:
            self._token: contextvars.Token[dict[str, Any] | None] | None = None

        async def __aenter__(self) -> _FakeThreadSensitiveContext:
            nonlocal context_entries
            context_entries += 1
            self._token = ctx_conn_var.set({})
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            assert self._token is not None
            ctx_conn_var.reset(self._token)

    def _fake_sync_to_async(fn: Any, *, thread_sensitive: bool = True) -> Any:
        async def _call(*args: Any, **kwargs: Any) -> Any:
            if thread_sensitive:
                return fn(*args, **kwargs)
            tok = ctx_conn_var.set({})
            try:
                return fn(*args, **kwargs)
            finally:
                ctx_conn_var.reset(tok)

        return _call

    fake_asgiref = types.ModuleType("asgiref")
    fake_asgiref_sync = types.ModuleType("asgiref.sync")
    fake_asgiref_sync.sync_to_async = _fake_sync_to_async  # type: ignore[attr-defined]
    fake_asgiref_sync.ThreadSensitiveContext = _FakeThreadSensitiveContext  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "asgiref", fake_asgiref)
    monkeypatch.setitem(sys.modules, "asgiref.sync", fake_asgiref_sync)

    connections = _FakeConnections()
    gate = asyncio.Event()
    entered = 0
    seen_conns: list[_FakeDjangoConn] = []

    async def worker(_state: Any) -> None:
        nonlocal entered, clobbered
        my_conn = await _fake_sync_to_async(lambda: connections["default"])()
        seen_conns.append(my_conn)
        entered += 1
        if entered == 2:
            gate.set()
        await gate.wait()
        if not my_conn.is_open:
            clobbered = True

    wrapped = wrap_async_task(worker, connections=connections, db_alias="default", lock_timeout=500)

    async def _run() -> None:
        await asyncio.gather(wrapped(None), wrapped(None))

    asyncio.run(_run())

    assert not clobbered, "concurrent wrap_async_task workers clobbered each other's connection"
    assert context_entries == 2
    assert len(seen_conns) == 2 and seen_conns[0] is not seen_conns[1]
    assert all("SET lock_timeout = '500ms'" in c.executed for c in seen_conns)


def test_wrap_async_task_suppresses_set_lock_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """SET lock_timeout issued by _open_fresh_connection must be suppressed from LD_PRELOAD noise."""
    executed_sql: list[str] = []
    was_suppressed: list[bool] = []

    class _FakeDjangoConn:
        vendor = "postgresql"

        def close(self) -> None:
            pass

        def ensure_connection(self) -> None:
            pass

        def cursor(self) -> Any:
            class _Cur:
                def __enter__(self) -> _Cur:
                    return self

                def __exit__(self, *_exc: Any) -> None:
                    pass

                def execute(self, sql: str) -> None:
                    executed_sql.append(sql)
                    was_suppressed.append(is_sql_write_suppressed(sql))

            return _Cur()

    conn = _FakeDjangoConn()
    connections = {"default": conn}

    def _fake_sync_to_async(fn: Any, *, thread_sensitive: bool = True) -> Any:
        async def _call(*args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

        return _call

    fake_asgiref = types.ModuleType("asgiref")
    fake_asgiref_sync = types.ModuleType("asgiref.sync")
    fake_asgiref_sync.sync_to_async = _fake_sync_to_async  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "asgiref", fake_asgiref)
    monkeypatch.setitem(sys.modules, "asgiref.sync", fake_asgiref_sync)

    async def worker(_state: Any) -> None:
        pass

    wrapped = wrap_async_task(worker, connections=connections, db_alias="default", lock_timeout=250)
    asyncio.run(wrapped(None))

    assert executed_sql == ["SET lock_timeout = '250ms'"]
    assert was_suppressed == [True], f"SET lock_timeout was not suppressed: {was_suppressed}"


# ---------------------------------------------------------------------------
# 11. _split_literal_segments / resolve_parameters: MySQL \' and T-SQL [...]
# ---------------------------------------------------------------------------


def test_resolve_parameters_skips_mysql_backslash_escaped_quote() -> None:
    sql = "SELECT * FROM t WHERE s = 'it\\'s %s' AND id = %s"
    resolved = resolve_parameters(sql, (42,), "format")
    assert resolved == "SELECT * FROM t WHERE s = 'it\\'s %s' AND id = 42"


def test_resolve_parameters_skips_tsql_bracket_identifier() -> None:
    sql = "SELECT [a %s b] FROM t WHERE id = %s"
    resolved = resolve_parameters(sql, (42,), "format")
    assert resolved == "SELECT [a %s b] FROM t WHERE id = 42"


# ---------------------------------------------------------------------------
# 12. _python_to_sql_literal: Decimal & float NaN/Inf
# ---------------------------------------------------------------------------


def test_python_to_sql_literal_decimal_matches_int() -> None:
    lit = _python_to_sql_literal(Decimal("1.00"))
    assert not lit.startswith("'"), f"Decimal should not be quoted as string: {lit!r}"
    assert lit in ("1", "1.00")


@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
def test_python_to_sql_literal_rejects_bare_nonfinite_float(bad_float: float) -> None:
    """NaN/Inf must not emit bare identifier-like tokens (nan/inf/-inf)."""
    try:
        lit = _python_to_sql_literal(bad_float)
    except ValueError:
        return
    assert lit.lower() not in ("nan", "inf", "-inf"), f"emitted bare non-finite float token: {lit!r}"


# ---------------------------------------------------------------------------
# 13. INSERT detection with leading comments, CTEs, and hyphenated quoted names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sql", "expected_table"),
    [
        ("/* comment */ INSERT INTO t VALUES (1)", "t"),
        ("-- comment\nINSERT INTO t VALUES (1)", "t"),
        ("WITH c AS (SELECT 1) INSERT INTO t VALUES (1)", "t"),
        ('INSERT INTO "my-table" VALUES (1)', "my-table"),
    ],
)
def test_insert_tracking_handles_comments_cte_and_hyphenated_table(sql: str, expected_table: str) -> None:
    """INSERT tracking must capture insert ID / uncaptured table despite comments, CTEs, or hyphens."""
    set_io_reporter(lambda _res, _kind: None)

    class _InsertCursor:
        rowcount = 1
        lastrowid = 99

    _sql_cursor._intercept_execute_scoped(
        lambda _self, _op, *_args, **_kw: None,
        _InsertCursor(),
        sql,
    )

    records = get_records()
    uncaptured = get_uncaptured_tables()
    recorded_tables = {r.table for r in records} | uncaptured
    assert expected_table.lower() in recorded_tables, (
        f"INSERT table {expected_table!r} missed for {sql!r}: records={records}, uncaptured={uncaptured}"
    )


# ---------------------------------------------------------------------------
# 14. _sqlite_statement_needs_write_lock for multi-statement scripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; INSERT INTO t VALUES (1)",
        "BEGIN; INSERT INTO t VALUES (1)",
    ],
)
def test_sqlite_statement_needs_write_lock_multi_statement(sql: str) -> None:
    assert _sqlite_statement_needs_write_lock(sql) is True


# ---------------------------------------------------------------------------
# 15. END -- comment and ABORT -- comment recognized as COMMIT / ROLLBACK
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sql", "expected_op"),
    [
        ("END -- comment", TxOp.COMMIT),
        ("ABORT -- comment", TxOp.ROLLBACK),
    ],
)
def test_end_and_abort_with_trailing_comment_are_tx_ops(sql: str, expected_op: TxOp) -> None:
    access = parse_sql_access(sql)
    assert access.tx_op is expected_op


# ---------------------------------------------------------------------------
# 16. Redundant BEGIN inside active transaction must NOT discard _tx_buffer
# ---------------------------------------------------------------------------


def test_redundant_begin_preserves_tx_buffer() -> None:
    events: list[tuple[str, str]] = []
    reporter = lambda res, kind: events.append((res, kind))  # noqa: E731
    store = tx_store()

    _handle_tx_op(reporter, TxOp.BEGIN)
    store._tx_buffer.append(("sql:t:id=1", "write"))
    # Redundant BEGIN inside an already-active transaction.
    _handle_tx_op(reporter, TxOp.BEGIN)

    assert ("sql:t:id=1", "write") in store._tx_buffer


# ---------------------------------------------------------------------------
# 17. psycopg2 connect wrapper restores conn.autocommit even if SET lock_timeout raises
# ---------------------------------------------------------------------------


def test_psycopg2_connect_restores_autocommit_on_lock_timeout_error(monkeypatch: pytest.MonkeyPatch) -> None:
    was_patched = _sql_cursor._sql_patched
    old_timeout = _sql_cursor.get_lock_timeout()
    if was_patched:
        _sql_cursor.unpatch_sql()

    created_conns: list[Any] = []

    class _FakeCursor:
        def __init__(self, conn: Any) -> None:
            self.conn = conn

        def execute(self, _sql: str) -> None:
            raise RuntimeError("boom during SET lock_timeout")

        def close(self) -> None:
            pass

    class _FakeConnection:
        def __init__(self) -> None:
            self.autocommit = False

        def cursor(self, *_args: Any, **_kwargs: Any) -> _FakeCursor:
            return _FakeCursor(self)

        def commit(self) -> None:
            pass

        def rollback(self) -> None:
            pass

    def _fake_connect(*_args: Any, **_kwargs: Any) -> _FakeConnection:
        conn = _FakeConnection()
        created_conns.append(conn)
        return conn

    fake_pg = types.ModuleType("psycopg2")
    fake_pg.connect = _fake_connect  # type: ignore[attr-defined]
    fake_pg_ext = types.ModuleType("psycopg2.extensions")
    fake_pg_ext.cursor = _FakeCursor  # type: ignore[attr-defined]
    fake_pg_ext.connection = _FakeConnection  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)
    monkeypatch.setitem(sys.modules, "psycopg2.extensions", fake_pg_ext)

    try:
        _sql_cursor.set_lock_timeout(500)
        _sql_cursor.patch_sql()
        with pytest.raises(RuntimeError, match="boom during SET lock_timeout"):
            fake_pg.connect()
        assert len(created_conns) == 1
        assert created_conns[0].autocommit is False
    finally:
        _sql_cursor.unpatch_sql()
        _sql_cursor.set_lock_timeout(old_timeout)
        if was_patched:
            _sql_cursor.patch_sql()


# ---------------------------------------------------------------------------
# 18. Redis MIGRATE with AUTH password literally named "KEYS"
# ---------------------------------------------------------------------------


def test_redis_migrate_skips_auth_password_named_keys() -> None:
    result = parse_redis_access("MIGRATE", ("127.0.0.1", "6379", "", "0", "1000", "AUTH", "KEYS", "KEYS", "real_k"))
    assert result.read_keys == ["real_k"]
    assert result.write_keys == ["real_k"]


# ---------------------------------------------------------------------------
# 19. reset_connection_state() must clear _sqlite_write_locks on tx_store()
# ---------------------------------------------------------------------------


def test_reset_connection_state_clears_sqlite_write_locks() -> None:
    store = tx_store()
    store._sqlite_write_locks = {"sqlite:write-lock:abc123": object()}
    reset_connection_state()
    assert not getattr(store, "_sqlite_write_locks", None)


# ---------------------------------------------------------------------------
# 20. INSERT ... ON CONFLICT ... DO UPDATE mutating conflict key
# ---------------------------------------------------------------------------


def test_insert_on_conflict_do_update_mutating_key_returns_none() -> None:
    sql = "INSERT INTO t (id, x) VALUES (1, 10) ON CONFLICT (id) DO UPDATE SET id = 2"
    assert extract_row_level_access(sql) is None
