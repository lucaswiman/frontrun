"""Regression tests for SQL, Redis, schema, and ORM contrib soundness and hygiene."""

from __future__ import annotations

import asyncio
import sqlite3
from typing import Any

import pytest

from frontrun import _io_detection
from frontrun._redis_client import (
    _get_redis_db_scope,
    _record_client_select,
    _replay_needs_scheduling_point,
    _report_redis_access,
)
from frontrun._redis_client_async import _dispatch_async
from frontrun._redis_parsing import parse_redis_access
from frontrun._schema import _PG_FK_QUERY, ForeignKey, Schema, introspect_fks, register_schema
from frontrun._sql_anomaly import classify_sql_anomaly
from frontrun._sql_cursor import (
    _report_sql_access,
    clear_sql_metadata,
    patch_sql,
    unpatch_sql,
)
from frontrun._sql_cursor_async import _intercept_asyncpg_execute, _intercept_execute_async
from frontrun._sql_db_scope import _normalize_db_identity
from frontrun._sql_insert_tracker import clear_insert_tracker, record_insert
from frontrun._sql_params import resolve_parameters
from frontrun._sql_parsing import LockIntent, SavepointOp, TxOp, parse_sql_access
from frontrun._sql_predicates import EqualityPredicate, extract_row_level_access
from frontrun._sql_transactions import _handle_tx_op, reset_connection_state
from frontrun._trace_format import TraceEvent

# ---------------------------------------------------------------------------
# 1. SQL predicate extraction soundness
# ---------------------------------------------------------------------------


def test_update_mutating_where_column_falls_back_to_table_level() -> None:
    """UPDATE mutating a column referenced in WHERE must not narrow to the old row key."""
    rows = extract_row_level_access("UPDATE jobs SET status = 'done' WHERE status = 'pending'")
    assert rows is None, f"Expected table-level fallback (None), got {rows}"


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM a JOIN b ON a.id = b.id WHERE a.id = 1",
        "WITH c AS (SELECT 1 AS x) SELECT * FROM a WHERE id = 1",
        "SELECT * FROM a WHERE id = 1 UNION SELECT * FROM a WHERE id = 2",
        "SELECT * FROM a WHERE id = 1 AND extra IN (SELECT x FROM b)",
        "SELECT * FROM a, b WHERE a.id = 1",
    ],
)
def test_complex_ast_refuses_row_level_narrowing(sql: str) -> None:
    """Queries with joins, CTEs, subqueries, set-ops, or multiple tables must return None."""
    rows = extract_row_level_access(sql)
    assert rows is None, f"Expected None for {sql!r}, got {rows}"


def test_multirow_insert_with_nonliteral_or_mismatched_row_falls_back_to_table_level() -> None:
    """Multi-row INSERT must fall back to None if any row lacks literals or has a different colset."""
    rows_missing = extract_row_level_access("INSERT INTO items (id, val) VALUES (1, 'a'), (nextval('s'), now())")
    assert rows_missing is None, f"Dropped second row silently: {rows_missing}"

    rows_mismatched = extract_row_level_access("INSERT INTO items (id, val) VALUES (1, 'a'), (nextval('s'), 'b')")
    assert rows_mismatched is None, f"Mismatched colset across multi-row INSERT: {rows_mismatched}"


def test_predicate_normalizes_column_case_and_numeric_literals() -> None:
    """Column names fold to lowercase and equivalent numeric literals canonicalize identically."""
    r1 = extract_row_level_access("SELECT * FROM items WHERE ID = 1")
    r2 = extract_row_level_access("SELECT * FROM items WHERE id = 1.00")
    r3 = extract_row_level_access("SELECT * FROM items WHERE id = 01")
    assert r1 is not None and r2 is not None and r3 is not None
    assert r1 == r2 == r3 == [[EqualityPredicate("id", "1")]]


# ---------------------------------------------------------------------------
# 2. SQL parsing soundness (compound SQL, MySQL DELETE aliases, LOCK TABLE,
#    leading comments, SET AUTOCOMMIT booleans, multi-lock SELECTs)
# ---------------------------------------------------------------------------


def test_compound_sql_with_opaque_substatement_emits_database_write() -> None:
    """Compound SQL mixing a parsed SELECT with an opaque CALL must emit sql:__database__ write."""
    reported: list[tuple[str, str]] = []
    _io_detection.set_io_reporter(lambda res, kind: reported.append((res, kind)))
    try:
        reset_connection_state()
        _report_sql_access("SELECT * FROM accounts; CALL secret_proc()")
    finally:
        reset_connection_state()
        _io_detection.set_io_reporter(None)
    assert ("sql:__database__", "write") in reported, f"Missing opaque db write: {reported}"


def test_compound_update_then_commit_and_rollback_respect_statement_order() -> None:
    """Compound SQL must execute DML and TX control in statement order (e.g. UPDATE; ROLLBACK discards UPDATE)."""
    reported: list[tuple[str, str]] = []
    _io_detection.set_io_reporter(lambda res, kind: reported.append((res, kind)))
    try:
        reset_connection_state()
        _report_sql_access("BEGIN")
        assert getattr(_io_detection.tx_store(), "_in_transaction", False) is True
        _report_sql_access("UPDATE accounts SET balance = 5 WHERE id = 1; ROLLBACK")
        assert getattr(_io_detection.tx_store(), "_in_transaction", False) is False
        assert getattr(_io_detection.tx_store(), "_tx_buffer", []) == []
    finally:
        reset_connection_state()
        _io_detection.set_io_reporter(None)
    assert not any(res.startswith("sql:accounts") and kind == "write" for res, kind in reported), (
        f"UPDATE before ROLLBACK leaked past rollback: {reported}"
    )


def test_mysql_multitable_delete_resolves_aliases() -> None:
    """MySQL multi-table DELETE with aliases must resolve alias names to physical tables."""
    res = parse_sql_access("DELETE a, b FROM accounts AS a JOIN ledger AS b ON a.id = b.account_id")
    assert "accounts" in res.write_tables
    assert "ledger" in res.write_tables
    assert "a" not in res.write_tables
    assert "b" not in res.write_tables


def test_lock_table_strips_only_star_and_nowait() -> None:
    """PostgreSQL LOCK TABLE modifiers ONLY, *, and NOWAIT must not pollute table names."""
    r1 = parse_sql_access("LOCK TABLE ONLY accounts * IN SHARE MODE NOWAIT")
    assert r1.write_tables == {"accounts"}
    assert r1.lock_intent is LockIntent.SHARE

    r2 = parse_sql_access("LOCK TABLE accounts NOWAIT")
    assert r2.write_tables == {"accounts"}
    assert r2.lock_intent is LockIntent.UPDATE


def test_leading_comments_do_not_bypass_tx_prechecks_and_set_autocommit_booleans() -> None:
    """Leading SQL comments before START TRANSACTION / SAVEPOINT and SET AUTOCOMMIT=OFF/ON."""
    assert parse_sql_access("/* lead */ START TRANSACTION").tx_op is TxOp.BEGIN
    assert parse_sql_access("-- comment\nSAVEPOINT sp1").tx_op == SavepointOp("savepoint", "sp1")
    assert parse_sql_access("SET AUTOCOMMIT = OFF").tx_op is TxOp.BEGIN
    assert parse_sql_access("SET AUTOCOMMIT = FALSE").tx_op is TxOp.BEGIN
    assert parse_sql_access("SET AUTOCOMMIT = ON").tx_op is TxOp.COMMIT
    assert parse_sql_access("SET AUTOCOMMIT = TRUE").tx_op is TxOp.COMMIT


def test_select_union_collects_all_lock_intents() -> None:
    """A UNION where a later branch has FOR UPDATE must still report LockIntent.UPDATE."""
    res = parse_sql_access("SELECT id FROM a WHERE id = 1 UNION SELECT id FROM b WHERE id = 2 FOR UPDATE")
    assert res.lock_intent is LockIntent.UPDATE


def test_parse_sql_access_result_sets_are_isolated_and_cached() -> None:
    """parse_sql_access should cache parsing via bounded LRU while returning isolated sets."""
    from frontrun._sql_parsing import _parse_sql_access_cached

    _parse_sql_access_cached.cache_clear()
    sql = "SELECT * FROM cache_check_tbl WHERE id = 1"
    r1 = parse_sql_access(sql)
    r1.read_tables.add("mutated_table")
    r2 = parse_sql_access(sql)
    assert isinstance(r2.read_tables, set)
    assert r2.read_tables == {"cache_check_tbl"}
    assert _parse_sql_access_cached.cache_info().hits >= 1


# ---------------------------------------------------------------------------
# 3. SQL parameter resolution lexer soundness
# ---------------------------------------------------------------------------


def test_resolve_parameters_skips_comments_quoted_identifiers_dollar_quotes_and_escaped_percent() -> None:
    """Placeholders inside comments, identifiers, dollar-quotes, and %% must not be substituted."""
    # Line comment and block comment with ?
    q1 = resolve_parameters("SELECT * FROM t -- what?\n/* also ? */ WHERE id = ?", (42,), "qmark")
    assert "WHERE id = 42" in q1
    assert "-- what?" in q1
    assert "/* also ? */" in q1

    # Dollar-quoted string in Postgres
    q2 = resolve_parameters("SELECT $$a ? b$$ FROM t WHERE id = ?", (7,), "qmark")
    assert "$$a ? b$$" in q2
    assert "WHERE id = 7" in q2

    # Double-quoted identifier containing ?
    q3 = resolve_parameters('SELECT "col?" FROM t WHERE id = ?', (9,), "qmark")
    assert '"col?"' in q3
    assert "WHERE id = 9" in q3

    # Escaped %%s vs %%%s in psycopg2 format style
    q4 = resolve_parameters("SELECT '%%s', x FROM t WHERE a LIKE %%s AND id = %s", (5,), "format")
    assert "WHERE a LIKE %%s AND id = 5" in q4

    q5 = resolve_parameters("SELECT x FROM t WHERE y = %%%s", (5,), "format")
    assert "WHERE y = %%5" in q5


# ---------------------------------------------------------------------------
# 4. DB scope canonicalization & schema soundness
# ---------------------------------------------------------------------------


def test_db_scope_canonicalizes_ports_keys_bytes_and_dsns() -> None:
    """Equivalent Postgres/MySQL connections expressed differently must hash to the same identity."""
    id_int_port = _normalize_db_identity("mapping", "postgresql", {"port": 5432, "dbname": "app"})
    id_str_port = _normalize_db_identity("mapping", "psycopg2", {"port": "5432", "database": "app"})
    id_default_port = _normalize_db_identity("mapping", "psycopg", {"db": b"app"})
    assert id_int_port == id_str_port == id_default_port

    class _DsnConn:
        dsn = "postgresql://user:pass@localhost/app"

    class _LibpqConn:
        dsn = "host=127.0.0.1 port=5432 dbname=app user=user"

    id_uri = _normalize_db_identity("connection", _DsnConn())
    id_kv = _normalize_db_identity("connection", _LibpqConn())
    assert id_uri == id_kv == id_int_port

    class _UnparseableDsnConn:
        dsn = "totally_opaque_custom_dsn_without_kv"

    assert _normalize_db_identity("connection", _UnparseableDsnConn()) is None


def test_schema_case_insensitive_sqlite_quoting_null_ref_column_and_pg_composite_fk() -> None:
    """Schema normalizes case, quotes SQLite table names, handles NULL ref_column, and avoids PG FK Cartesian join."""
    schema = Schema()
    schema.add_foreign_key(ForeignKey("Orders", "User_ID", "Users", "ID"))
    fks = schema.get_fks("orders")
    assert len(fks) == 1
    assert fks[0].ref_table == "users"
    assert fks[0].column == "user_id"
    assert fks[0].ref_column == "id"

    # SQLite table name with hyphen / keyword requires quoting in PRAGMA foreign_key_list
    conn = sqlite3.connect(":memory:")
    conn.execute('CREATE TABLE "parent-tbl" (id INTEGER PRIMARY KEY)')
    conn.execute('CREATE TABLE "child-tbl" (id INTEGER PRIMARY KEY, pid INTEGER REFERENCES "parent-tbl")')
    introspected = introspect_fks(conn, register=False)
    child_fks = introspected.get_fks("child-tbl")
    assert len(child_fks) == 1
    assert child_fks[0].ref_table == "parent-tbl"
    conn.close()

    # PG composite FK query must use pg_constraint + ordinality rather than information_schema Cartesian join
    assert "pg_constraint" in _PG_FK_QUERY

    # Parent DELETE/UPDATE must report conflict on child table referencing parent
    prev = Schema()
    register_schema(schema)
    reported: list[tuple[str, str]] = []
    _io_detection.set_io_reporter(lambda res, kind: reported.append((res, kind)))
    try:
        reset_connection_state()
        _report_sql_access("DELETE FROM users WHERE id = 1")
    finally:
        reset_connection_state()
        _io_detection.set_io_reporter(None)
        register_schema(prev)
    assert any(res.startswith("sql:orders") for res, _ in reported), (
        f"Parent DELETE did not emit conflict on referencing child table 'orders': {reported}"
    )


def test_fk_with_none_ref_column_falls_back_to_table_level_read() -> None:
    """When SQLite PRAGMA foreign_key_list returns ref_column=None, FK reporting must fall back to table-level."""
    schema = Schema()
    schema.add_foreign_key(ForeignKey("child", "pid", "parent", None))  # type: ignore[arg-type]
    register_schema(schema)
    reported: list[tuple[str, str]] = []
    _io_detection.set_io_reporter(lambda res, kind: reported.append((res, kind)))
    try:
        reset_connection_state()
        _report_sql_access("INSERT INTO child (id, pid) VALUES (1, 10)")
    finally:
        reset_connection_state()
        _io_detection.set_io_reporter(None)
        register_schema(Schema())
    assert ("sql:parent", "read") in reported, f"Expected table-level read on parent: {reported}"


# ---------------------------------------------------------------------------
# 5. Row locks, SKIP LOCKED, alias resolution, savepoints, opaque tx guard
# ---------------------------------------------------------------------------


def test_skip_locked_does_not_queue_blocking_dpor_row_lock() -> None:
    """SELECT ... FOR UPDATE SKIP LOCKED must not queue a blocking DPOR row lock."""
    reported: list[tuple[str, str]] = []
    _io_detection.set_io_reporter(lambda res, kind: reported.append((res, kind)))
    try:
        reset_connection_state()
        _report_sql_access("BEGIN")
        _report_sql_access("SELECT id FROM queue WHERE id = 1 FOR UPDATE SKIP LOCKED")
        pending = getattr(_io_detection.tx_store(), "_pending_row_locks", [])
        assert not pending, f"SKIP LOCKED queued blocking DPOR row lock: {pending}"
    finally:
        reset_connection_state()
        _io_detection.set_io_reporter(None)


def test_resolve_alias_does_not_collapse_composite_predicates_or_wrong_column() -> None:
    """Captured INSERT ID must not collapse composite predicates into a single alias resource."""
    clear_insert_tracker()
    record_insert("items", 1)
    reported: list[tuple[str, str]] = []
    _io_detection.set_io_reporter(lambda res, kind: reported.append((res, kind)))
    try:
        reset_connection_state()
        _report_sql_access("SELECT * FROM items WHERE id = 1 AND tenant_id = 10")
        _report_sql_access("SELECT * FROM items WHERE id = 1 AND tenant_id = 20")
    finally:
        reset_connection_state()
        _io_detection.set_io_reporter(None)
        clear_insert_tracker()
    res_names = [res for res, _ in reported if "tenant_id" in res]
    assert len(res_names) >= 2, f"Composite predicate rows collapsed onto bare alias: {reported}"


def test_savepoint_case_insensitive_stack_and_releases_post_savepoint_row_locks() -> None:
    """ROLLBACK TO SAVEPOINT must match case-insensitively and release post-savepoint row locks."""
    released: list[list[str] | None] = []

    class _FakeScheduler:
        def release_row_locks(self, _tid: int, resources: list[str] | None = None) -> None:
            released.append(resources)

    _io_detection.set_dpor_scheduler(_FakeScheduler())
    _io_detection.set_dpor_thread_id(0)
    try:
        reset_connection_state()
        store = _io_detection.tx_store()
        _handle_tx_op(None, TxOp.BEGIN)
        store._held_row_locks = {"sql:accounts:(('id', '1'),)"}
        _handle_tx_op(None, SavepointOp("savepoint", "SP1"))
        store._held_row_locks.add("sql:accounts:(('id', '2'),)")
        _handle_tx_op(None, SavepointOp("rollback_to", "sp1"))
        assert "sql:accounts:(('id', '1'),)" in store._held_row_locks
        assert "sql:accounts:(('id', '2'),)" not in store._held_row_locks
        assert any(r is not None and "sql:accounts:(('id', '2'),)" in r for r in released), (
            f"Post-savepoint row lock was not released via scheduler: {released}"
        )
    finally:
        reset_connection_state()
        _io_detection.set_dpor_scheduler(None)
        _io_detection.set_dpor_thread_id(None)


def test_overlapping_multiconnection_guard_catches_opaque_sql() -> None:
    """An opaque SQL statement on a second connection during an active tx must still raise."""
    conn1 = object()
    conn2 = object()
    _io_detection.set_io_reporter(lambda _res, _kind: None)
    try:
        reset_connection_state()
        _report_sql_access("BEGIN", db_obj=conn1)
        _io_detection.tx_store()._tx_connection = conn1
        with pytest.raises(RuntimeError, match="overlapping SQL transactions"):
            _report_sql_access("CALL mutate_something()", db_obj=conn2)
    finally:
        reset_connection_state()
        _io_detection.set_io_reporter(None)


# ---------------------------------------------------------------------------
# 6. Insert tracker task-aware thread ID, asyncpg 0-row UPDATE, aiosqlite execute,
#    CancelledError row-lock cleanup, SQL anomaly classification
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_insert_tracker_resolves_async_task_id() -> None:
    """record_insert inside an async DPOR task must use the task ID, not 'setup'."""
    clear_insert_tracker()
    _io_detection.set_dpor_thread_id_task(3)
    try:
        alias = record_insert("orders", 101)
    finally:
        _io_detection.clear_dpor_thread_id_task()
        clear_insert_tracker()
    assert ":t3_ins0" in alias, f"Expected t3_ins0, got {alias}"


@pytest.mark.asyncio
async def test_asyncpg_fetch_without_returning_does_not_release_row_lock() -> None:
    """asyncpg fetch() on UPDATE without RETURNING returns [] even when rows matched — keep row lock."""
    released: list[list[str] | None] = []

    class _FakeSched:
        def report_and_wait(self, _frame: Any, _tid: int) -> bool:
            return True

        def acquire_row_locks(self, _tid: int, resources: list[str]) -> list[str]:
            return list(resources)

        def release_row_locks(self, _tid: int, resources: list[str] | None = None) -> None:
            released.append(resources)

    class _FakeAsyncpgConn:
        async def fetch(self, _sql: str, *_args: Any) -> list[Any]:
            return []

    conn = _FakeAsyncpgConn()
    _io_detection.set_io_reporter_task(lambda _res, _kind: None)
    _io_detection.set_dpor_scheduler_task(_FakeSched())
    _io_detection.set_dpor_thread_id_task(0)
    store = _io_detection.set_tx_store_task()
    store._in_transaction = True
    store._is_autobegin = True
    try:
        await _intercept_asyncpg_execute(
            _FakeAsyncpgConn.fetch,
            conn,
            "UPDATE accounts SET balance = 0 WHERE id = 1",
            method_name="fetch",
        )
        assert not released, f"Row lock wrongly released on UPDATE without RETURNING: {released}"
    finally:
        reset_connection_state()
        _io_detection.clear_io_reporter_task()
        _io_detection.clear_dpor_scheduler_task()
        _io_detection.clear_dpor_thread_id_task()
        _io_detection.clear_tx_store_task()


@pytest.mark.asyncio
async def test_aiosqlite_connection_execute_captures_lastrowid_from_returned_cursor() -> None:
    """aiosqlite.Connection.execute returns a Cursor with lastrowid; capture from result, not conn."""
    clear_insert_tracker()

    class _FakeCursor:
        lastrowid = 77

    class _FakeConn:
        async def execute(self, _sql: str, _params: Any = None) -> _FakeCursor:
            return _FakeCursor()

    _io_detection.set_io_reporter_task(lambda _res, _kind: None)
    try:
        reset_connection_state()
        await _intercept_execute_async(
            _FakeConn.execute, _FakeConn(), "INSERT INTO items (name) VALUES ('x')", paramstyle="qmark"
        )
        from frontrun._sql_insert_tracker import resolve_alias

        assert resolve_alias("items", 77) is not None, "lastrowid from returned Cursor was not captured"
    finally:
        reset_connection_state()
        _io_detection.clear_io_reporter_task()
        clear_insert_tracker()


@pytest.mark.asyncio
async def test_async_sql_cancellation_releases_acquired_row_locks() -> None:
    """Cancelling an awaited async SQL execution must release modeled row locks."""
    released: list[list[str] | None] = []

    class _FakeSched:
        def report_and_wait(self, _frame: Any, _tid: int) -> bool:
            return True

        def acquire_row_locks(self, _tid: int, resources: list[str]) -> list[str]:
            return list(resources)

        def release_row_locks(self, _tid: int, resources: list[str] | None = None) -> None:
            released.append(resources)

    class _FakeConn:
        async def execute(self, _sql: str, *_args: Any) -> Any:
            raise asyncio.CancelledError

    _io_detection.set_io_reporter_task(lambda _res, _kind: None)
    _io_detection.set_dpor_scheduler_task(_FakeSched())
    _io_detection.set_dpor_thread_id_task(0)
    store = _io_detection.set_tx_store_task()
    store._in_transaction = True
    store._is_autobegin = True
    try:
        with pytest.raises(asyncio.CancelledError):
            await _intercept_asyncpg_execute(
                _FakeConn.execute,
                _FakeConn(),
                "UPDATE accounts SET balance = 0 WHERE id = 1",
                method_name="execute",
            )
        assert released, "CancelledError leaked acquired DPOR row locks"
    finally:
        reset_connection_state()
        _io_detection.clear_io_reporter_task()
        _io_detection.clear_dpor_scheduler_task()
        _io_detection.clear_dpor_thread_id_task()
        _io_detection.clear_tx_store_task()


def _sql_ev(step: int, tid: int, attr: str, access: str) -> TraceEvent:
    return TraceEvent(
        step_index=step,
        thread_id=tid,
        filename="test.py",
        lineno=1,
        function_name="worker",
        opcode="IO",
        obj_type_name="IO",
        attr_name=attr,
        access_type=access,
    )


def test_sql_anomaly_normalizes_weak_accesses_detects_delete_phantom_and_skips_seq_lost_update() -> None:
    """weak_read/weak_write participate in classification, DELETE phantom is classified, and :seq isn't lost_update."""
    # 1. weak_read / weak_write should still classify as lost_update
    weak_events = [
        _sql_ev(0, 0, "sql:accounts:(('id', '1'),)", "weak_read"),
        _sql_ev(1, 1, "sql:accounts:(('id', '1'),)", "weak_read"),
        _sql_ev(2, 0, "sql:accounts:(('id', '1'),)", "weak_write"),
        _sql_ev(3, 1, "sql:accounts:(('id', '1'),)", "weak_write"),
    ]
    weak_anomaly = classify_sql_anomaly(weak_events)
    assert weak_anomaly is not None and weak_anomaly.kind == "lost_update", f"Got {weak_anomaly}"

    # 2. DELETE between two SELECTs emits both read+write on table AND write on :seq -> phantom_read!
    del_events = [
        _sql_ev(0, 0, "sql:tasks", "read"),
        _sql_ev(1, 0, "sql:tasks:seq", "read"),
        _sql_ev(2, 1, "sql:tasks:(('id', '5'),)", "read"),
        _sql_ev(3, 1, "sql:tasks:(('id', '5'),)", "write"),
        _sql_ev(4, 1, "sql:tasks:seq", "write"),
        _sql_ev(5, 0, "sql:tasks", "read"),
        _sql_ev(6, 0, "sql:tasks:seq", "read"),
    ]
    del_anomaly = classify_sql_anomaly(del_events)
    assert del_anomaly is not None and del_anomaly.kind == "phantom_read", f"Got {del_anomaly}"

    # 3. Two threads each doing SELECT + INSERT only overlap on :seq -> must NOT be misclassified as lost_update
    seq_only_events = [
        _sql_ev(0, 0, "sql:items:seq", "read"),
        _sql_ev(1, 1, "sql:items:seq", "read"),
        _sql_ev(2, 0, "sql:items:seq", "write"),
        _sql_ev(3, 1, "sql:items:seq", "write"),
    ]
    seq_anomaly = classify_sql_anomaly(seq_only_events)
    assert seq_anomaly is None or seq_anomaly.kind != "lost_update", f"Misclassified :seq as lost_update: {seq_anomaly}"


# ---------------------------------------------------------------------------
# 7. SQL patching: executescript, custom cursor factory, reference counting
# ---------------------------------------------------------------------------


def test_sqlite_executescript_and_custom_cursor_factory_are_traced() -> None:
    """sqlite3.Connection.executescript() and conn.cursor(CustomCursor) must be traced."""
    reported: list[tuple[str, str]] = []
    patch_sql()
    _io_detection.set_io_reporter(lambda res, kind: reported.append((res, kind)))
    try:
        clear_sql_metadata()
        reset_connection_state()
        conn = sqlite3.connect(":memory:")
        conn.executescript("CREATE TABLE script_tbl (id INT); INSERT INTO script_tbl (id) VALUES (1);")
        assert any("script_tbl" in res for res, _ in reported), f"executescript was not traced: {reported}"

        reported.clear()

        class _CustomCursor(sqlite3.Cursor):
            pass

        cur = conn.cursor(_CustomCursor)
        cur.execute("SELECT * FROM script_tbl WHERE id = 1")
        assert any("script_tbl" in res for res, _ in reported), (
            f"Custom sqlite3 cursor factory was untraced: {reported}"
        )
        conn.close()
    finally:
        reset_connection_state()
        _io_detection.set_io_reporter(None)
        unpatch_sql()


def test_unpatch_sql_clears_traced_connection_classes_and_rolls_back_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """unpatch_sql must clear _TRACED_CONNECTION_CLASSES and patch_sql must roll back on partial failure."""
    import frontrun._sql_cursor as sc

    class _DummyConn:
        def cursor(self) -> Any:
            return None

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

        def close(self) -> None:
            return None

    patch_sql()
    try:
        sc._get_traced_connection_class(_DummyConn, "pyformat")
        assert sc._TRACED_CONNECTION_CLASSES
    finally:
        unpatch_sql()
    assert not sc._TRACED_CONNECTION_CLASSES, "_TRACED_CONNECTION_CLASSES leaked across unpatch_sql()"

    # Partial failure inside patch_sql must roll back sqlite3.connect rather than leaving half-applied patches
    orig_connect = sqlite3.connect

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("boom during patching")

    monkeypatch.setattr(sc.importlib, "import_module", _boom)
    with pytest.raises(RuntimeError, match="boom during patching"):
        patch_sql()
    assert sqlite3.connect is orig_connect
    assert sc._sql_patched is False


# ---------------------------------------------------------------------------
# 8. Redis soundness (SORT BY/GET, single_connection_client SELECT + Pipeline,
#    async _dispatch_async WatchError finally, replay alignment, MIGRATE coarse)
# ---------------------------------------------------------------------------


def test_redis_sort_with_by_or_get_reports_keyspace_write() -> None:
    """SORT / SORT_RO with BY <pattern> (!= nosort) or GET <pattern> (!= #) accesses external keys -> keyspace write."""
    r_by = parse_redis_access("SORT", ("mylist", "BY", "weight_*"))
    assert r_by.keyspace == "write", f"SORT BY weight_* under-merged: {r_by}"

    r_get = parse_redis_access("SORT_RO", ("mylist", "GET", "object_*"))
    assert r_get.keyspace == "write", f"SORT_RO GET object_* under-merged: {r_get}"

    # Safe variants: BY nosort and GET # do NOT read external keys
    r_safe = parse_redis_access("SORT", ("mylist", "BY", "nosort", "GET", "#"))
    assert r_safe.keyspace == "read", f"Safe SORT over-flagged: {r_safe}"


def test_redis_single_connection_select_propagates_to_pipeline() -> None:
    """SELECT on a single_connection_client must be visible to pipelines sharing that connection."""

    class _FakePool:
        connection_kwargs = {"host": "127.0.0.1", "port": 6379, "db": 0}

    class _FakeConnection:
        pass

    shared_conn = _FakeConnection()
    pool = _FakePool()

    class _FakeClient:
        connection_pool = pool
        connection = shared_conn

    class _FakePipeline:
        connection_pool = pool
        connection = shared_conn

    client = _FakeClient()
    pipe = _FakePipeline()
    _record_client_select(client, 3)
    assert _get_redis_db_scope(client) == _get_redis_db_scope(pipe)
    assert (_get_redis_db_scope(pipe) or "").endswith("/3")


@pytest.mark.asyncio
async def test_async_redis_dispatch_calls_on_task_yielded_on_exception() -> None:
    """If an async Redis command raises (e.g. WatchError), _dispatch_async must still call on_task_yielded."""
    yielded: list[int] = []

    class _FakeSched:
        async def pause(self, _tid: int) -> None:
            return None

        def on_task_yielded(self, tid: int) -> None:
            yielded.append(tid)

    async def _boom(_self: Any, *_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("WatchError")

    from frontrun._async_autopause import _task_id_var

    tok = _task_id_var.set(4)
    _io_detection.set_dpor_scheduler_task(_FakeSched())
    _io_detection.set_dpor_thread_id_task(4)
    try:
        with pytest.raises(RuntimeError, match="WatchError"):
            await _dispatch_async(_boom, object(), True)
        assert yielded == [4], f"on_task_yielded skipped on exception: {yielded}"
    finally:
        _task_id_var.reset(tok)
        _io_detection.clear_dpor_scheduler_task()
        _io_detection.clear_dpor_thread_id_task()


def test_redis_replay_needs_scheduling_point_matches_reported_for_tx_and_pubsub() -> None:
    """_replay_needs_scheduling_point must return True for MULTI/EXEC/PUBSUB just like _report_redis_access."""
    for cmd, args in [
        ("MULTI", ()),
        ("EXEC", ()),
        ("DISCARD", ()),
        ("UNWATCH", ()),
        ("PUBSUB", ("CHANNELS",)),
        ("UNSUBSCRIBE", ()),
    ]:
        access = parse_redis_access(cmd, args)
        _io_detection.set_io_reporter(lambda _r, _k: None)
        try:
            reported = _report_redis_access(cmd, args)
        finally:
            _io_detection.set_io_reporter(None)
        replay = _replay_needs_scheduling_point(access, cmd, args)
        assert replay == reported, f"{cmd}: reported={reported}, replay={replay}"


def test_redis_migrate_coarse_fallback_does_not_drop_keyspace_write() -> None:
    """Malformed MIGRATE (empty key without KEYS clause) must report conservative database keyspace write."""
    reported: list[tuple[str, str]] = []
    _io_detection.set_io_reporter(lambda res, kind: reported.append((res, kind)))
    try:
        _report_redis_access("MIGRATE", ("127.0.0.1", "6380", "", "0", "1000"))
    finally:
        _io_detection.set_io_reporter(None)
    assert ("redis:keyspace", "write") in reported, (
        f"Coarse MIGRATE failed to report database keyspace write: {reported}"
    )


# ---------------------------------------------------------------------------
# 9. Contrib helpers: SQLAlchemy & Django lock_timeout dialect/vendor guards
#    and Django async connection management
# ---------------------------------------------------------------------------


def test_sqlalchemy_sync_wrapper_skips_lock_timeout_on_non_postgres_and_does_not_leave_open_tx() -> None:
    """SQLAlchemy contrib must only emit SET lock_timeout on PostgreSQL and must not trigger autobegin."""
    from frontrun.contrib.sqlalchemy._shared import make_current_connection_var, wrap_sync_thread

    executed: list[str] = []
    commits: list[bool] = []

    class _FakeDialect:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeConn:
        def __init__(self, dialect_name: str) -> None:
            self.dialect = _FakeDialect(dialect_name)
            self._in_tx = False

        def exec_driver_sql(self, sql: str) -> None:
            executed.append(sql)
            self._in_tx = True

        def execute(self, sql: str) -> None:
            executed.append(sql)

        def in_transaction(self) -> bool:
            return self._in_tx

        def commit(self) -> None:
            commits.append(True)
            self._in_tx = False

        def rollback(self) -> None:
            self._in_tx = False

        def __enter__(self) -> _FakeConn:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeEngine:
        def __init__(self, dialect_name: str) -> None:
            self.dialect_name = dialect_name
            self.last_conn: _FakeConn | None = None

        def connect(self) -> _FakeConn:
            self.last_conn = _FakeConn(self.dialect_name)
            return self.last_conn

    var = make_current_connection_var("test_sa_conn")

    # SQLite engine: must NOT execute SET lock_timeout
    sqlite_engine = _FakeEngine("sqlite")
    wrapped_sqlite = wrap_sync_thread(sqlite_engine, var, 1000, lambda _s: None)
    wrapped_sqlite(object())
    assert not executed, f"SET lock_timeout wrongly executed on sqlite: {executed}"

    # PostgreSQL engine: executes SET lock_timeout and commits so user worker starts with clean tx state
    pg_engine = _FakeEngine("postgresql")
    saw_in_tx: list[bool] = []

    def _pg_worker(_s: Any) -> None:
        saw_in_tx.append(var.get().in_transaction())

    wrapped_pg = wrap_sync_thread(pg_engine, var, 1000, _pg_worker)
    wrapped_pg(object())
    assert executed == ["SET lock_timeout = '1000ms'"]
    assert saw_in_tx == [False], "SET lock_timeout left an open SQLAlchemy autobegin transaction before user code ran"


def test_django_fresh_connection_skips_lock_timeout_on_non_postgres() -> None:
    """Django _fresh_connection must only run SET lock_timeout on PostgreSQL vendor."""
    from frontrun.contrib.django._shared import _fresh_connection

    executed: list[str] = []

    class _FakeCursor:
        def execute(self, sql: str) -> None:
            executed.append(sql)

        def __enter__(self) -> _FakeCursor:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeDjangoConn:
        vendor = "sqlite"

        def close(self) -> None:
            return None

        def ensure_connection(self) -> None:
            return None

        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

    with _fresh_connection({"default": _FakeDjangoConn()}, "default", 500):
        pass
    assert not executed, f"SET lock_timeout wrongly ran on Django sqlite backend: {executed}"
