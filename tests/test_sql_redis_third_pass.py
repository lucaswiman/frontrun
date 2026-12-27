"""Third-pass red regression tests for SQL, Redis, DB-scope, and anomaly soundness."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import threading
import types
import uuid
from types import SimpleNamespace
from typing import Any

import aiosqlite
import pytest
import sqlglot

import frontrun
from frontrun import _redis_client, _sql_cursor, _sql_cursor_async
from frontrun._io_detection import set_dpor_scheduler, set_dpor_thread_id, set_io_reporter, tx_store
from frontrun._redis_parsing import parse_redis_access
from frontrun._schema import get_schema, introspect_fks, register_schema
from frontrun._sql_anomaly import classify_sql_anomaly
from frontrun._sql_db_scope import _get_connection_db_scope
from frontrun._sql_endpoint_suppression import clear_permanent_suppressions
from frontrun._sql_insert_tracker import clear_insert_tracker, get_records, get_uncaptured_tables
from frontrun._sql_parsing import LockIntent, SavepointOp, parse_sql_access
from frontrun._sql_transactions import _handle_tx_op, reset_connection_state
from frontrun._trace_format import TraceEvent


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

    def before_io(self, task_id: int, *_args: Any) -> bool:
        self.before_io_calls.append(task_id)
        return True

    def report_and_wait(self, _frame: Any, _task_id: int) -> bool:
        return True

    def on_io_complete(self, task_id: int) -> None:
        pass


class _FakeRedisPool:
    def __init__(self, host: str = "127.0.0.1", port: int = 6379, db: int = 0) -> None:
        self.connection_kwargs: dict[str, Any] = {"host": host, "port": port, "db": db}


class _FakeRedisClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 6379, db: int = 0) -> None:
        self.connection_pool = _FakeRedisPool(host=host, port=port, db=db)
        self.connection: Any = None


def _make_pg_cursor(rowcount: int = 1) -> Any:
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


def _reset_state() -> None:
    reset_connection_state()
    set_io_reporter(None)
    _set_dpor_context(None)
    clear_insert_tracker()
    clear_permanent_suppressions()


@pytest.fixture(autouse=True)
def _clean_state() -> Any:
    prev_schema = get_schema()
    _reset_state()
    yield
    # aiosqlite 0.22 resolves close() after queuing its worker stop.  Join
    # already-closing non-daemon workers before the global leak check runs.
    for thread in threading.enumerate():
        if "_connection_worker_thread" in thread.name:
            thread.join(timeout=1.0)
    _reset_state()
    register_schema(prev_schema)
    _sql_cursor.unpatch_sql()
    _sql_cursor_async.unpatch_sql_async()
    _redis_client.unpatch_redis()


def _shared_sqlite_uri() -> str:
    return f"file:third_pass_{uuid.uuid4().hex}?mode=memory&cache=shared"


def _connect_shared(uri: str, *, isolation_level: str | None = None) -> sqlite3.Connection:
    return sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=isolation_level, check_same_thread=False)


# ---------------------------------------------------------------------------
# CRITICAL #1: Table-level / range / aggregate reads vs row-level UPDATE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reader_sql",
    [
        "SELECT SUM(v) FROM t",
        "SELECT v FROM t WHERE id > 0",
    ],
)
def test_sqlite_aggregate_and_range_read_detect_row_update_race(reader_sql: str) -> None:
    uri = _shared_sqlite_uri()
    anchor = _connect_shared(uri)
    try:

        class _State:
            def __init__(self) -> None:
                anchor.execute("DROP TABLE IF EXISTS t")
                anchor.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
                anchor.execute("INSERT INTO t VALUES (1, 0)")
                anchor.commit()
                self.seen: int | None = None

        def reader(state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                state.seen = conn.execute(reader_sql).fetchone()[0]
            finally:
                conn.close()

        def writer(_state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                conn.execute("UPDATE t SET v = 1 WHERE id = 1")
            finally:
                conn.close()

        result = frontrun.explore(
            _State,
            [reader, writer],
            lambda s: s.seen == 0,
            preemption_bound=None,
            detect_io=True,
            max_executions=20,
            reproduce_on_failure=0,
        )
        assert result.property_holds is False
    finally:
        anchor.close()


# ---------------------------------------------------------------------------
# CRITICAL #2: SQL literal coercion ('01' vs integer 1)
# ---------------------------------------------------------------------------


def test_sqlite_literal_coercion_detects_row_update_race() -> None:
    uri = _shared_sqlite_uri()
    anchor = _connect_shared(uri)
    try:

        class _State:
            def __init__(self) -> None:
                anchor.execute("DROP TABLE IF EXISTS t")
                anchor.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
                anchor.execute("INSERT INTO t VALUES (1, 0)")
                anchor.commit()
                self.seen: int | None = None

        def reader(state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                state.seen = conn.execute("SELECT v FROM t WHERE id = '01'").fetchone()[0]
            finally:
                conn.close()

        def writer(_state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                conn.execute("UPDATE t SET v = 1 WHERE id = 1")
            finally:
                conn.close()

        result = frontrun.explore(
            _State,
            [reader, writer],
            lambda s: s.seen == 0,
            preemption_bound=None,
            detect_io=True,
            max_executions=20,
            reproduce_on_failure=0,
        )
        assert result.property_holds is False
    finally:
        anchor.close()


# ---------------------------------------------------------------------------
# CRITICAL #3: ROLLBACK and ROLLBACK TO must not erase observed reads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_savepoint", [False, True])
def test_sqlite_rollback_does_not_erase_observed_reads(use_savepoint: bool) -> None:
    uri = _shared_sqlite_uri()
    anchor = _connect_shared(uri)
    try:

        class _State:
            def __init__(self) -> None:
                anchor.execute("DROP TABLE IF EXISTS t")
                anchor.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
                anchor.execute("INSERT INTO t VALUES (1, 0)")
                anchor.commit()
                self.seen: int | None = None

        def reader(state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                conn.execute("BEGIN")
                if use_savepoint:
                    conn.execute("SAVEPOINT sp")
                    val = conn.execute("SELECT v FROM t WHERE id = 1").fetchone()[0]
                    conn.execute("ROLLBACK TO sp")
                    conn.execute("COMMIT")
                else:
                    val = conn.execute("SELECT v FROM t WHERE id = 1").fetchone()[0]
                    conn.execute("ROLLBACK")
                state.seen = val
            finally:
                conn.close()

        def writer(_state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                conn.execute("UPDATE t SET v = 1 WHERE id = 1")
            finally:
                conn.close()

        result = frontrun.explore(
            _State,
            [reader, writer],
            lambda s: s.seen == 0,
            preemption_bound=None,
            detect_io=True,
            max_executions=20,
            reproduce_on_failure=0,
        )
        assert result.property_holds is False
    finally:
        anchor.close()


# ---------------------------------------------------------------------------
# CRITICAL #4: Compound SQL via executescript() with tx boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script",
    [
        "BEGIN; COMMIT; UPDATE t SET v=1 WHERE id=1;",
        "BEGIN; ROLLBACK; UPDATE t SET v=1 WHERE id=1;",
        "BEGIN; UPDATE t SET v=1 WHERE id=1; END;",
    ],
)
def test_sqlite_executescript_compound_tx_boundaries_detect_write_race(script: str) -> None:
    uri = _shared_sqlite_uri()
    anchor = _connect_shared(uri)
    try:

        class _State:
            def __init__(self) -> None:
                anchor.execute("DROP TABLE IF EXISTS t")
                anchor.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
                anchor.execute("INSERT INTO t VALUES (1, 0)")
                anchor.commit()
                self.seen: int | None = None

        def reader(state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                state.seen = conn.execute("SELECT v FROM t WHERE id = 1").fetchone()[0]
            finally:
                conn.close()

        def writer(_state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                conn.executescript(script)
            finally:
                conn.close()

        result = frontrun.explore(
            _State,
            [reader, writer],
            lambda s: s.seen == 0,
            preemption_bound=None,
            detect_io=True,
            max_executions=20,
            reproduce_on_failure=0,
        )
        assert result.property_holds is False
    finally:
        anchor.close()


# ---------------------------------------------------------------------------
# CRITICAL #5: SQLite implicit commit before executescript()
# ---------------------------------------------------------------------------


def test_sqlite_executescript_implicit_commit_flushes_pending_writes() -> None:
    uri = _shared_sqlite_uri()
    anchor = _connect_shared(uri)
    try:

        class _State:
            def __init__(self) -> None:
                anchor.execute("DROP TABLE IF EXISTS t")
                anchor.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
                anchor.execute("INSERT INTO t VALUES (1, 0)")
                anchor.commit()
                self.seen: int | None = None

        def reader(state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                state.seen = conn.execute("SELECT v FROM t WHERE id = 1").fetchone()[0]
            finally:
                conn.close()

        def writer(_state: _State) -> None:
            conn = _connect_shared(uri, isolation_level="")
            try:
                conn.execute("BEGIN")
                conn.execute("UPDATE t SET v = 1 WHERE id = 1")
                conn.executescript("SELECT 1;")
            finally:
                conn.close()

        result = frontrun.explore(
            _State,
            [reader, writer],
            lambda s: s.seen == 0,
            preemption_bound=None,
            detect_io=True,
            max_executions=20,
            reproduce_on_failure=0,
        )
        assert result.property_holds is False
    finally:
        anchor.close()


# ---------------------------------------------------------------------------
# CRITICAL #6: UPDATE OR ROLLBACK resets _in_transaction after IntegrityError
# ---------------------------------------------------------------------------


def test_sqlite_update_or_rollback_integrity_error_resets_transaction_state() -> None:
    uri = _shared_sqlite_uri()
    anchor = _connect_shared(uri)
    try:

        class _State:
            def __init__(self) -> None:
                anchor.execute("DROP TABLE IF EXISTS t")
                anchor.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER UNIQUE)")
                anchor.execute("INSERT INTO t VALUES (1, 0), (2, 2)")
                anchor.commit()
                self.seen: int | None = None

        def reader(state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                state.seen = conn.execute("SELECT v FROM t WHERE id = 1").fetchone()[0]
            finally:
                conn.close()

        def writer(_state: _State) -> None:
            conn = _connect_shared(uri, isolation_level=None)
            try:
                conn.execute("BEGIN")
                try:
                    conn.execute("UPDATE OR ROLLBACK t SET v = 2 WHERE id = 1")
                except sqlite3.IntegrityError:
                    assert not conn.in_transaction
                conn.execute("UPDATE t SET v = 1 WHERE id = 1")
            finally:
                conn.close()

        result = frontrun.explore(
            _State,
            [reader, writer],
            lambda s: s.seen == 0,
            preemption_bound=None,
            detect_io=True,
            max_executions=20,
            reproduce_on_failure=0,
        )
        assert result.property_holds is False
    finally:
        anchor.close()


# ---------------------------------------------------------------------------
# CRITICAL #7: UPDATE OR REPLACE deletes conflicting row
# ---------------------------------------------------------------------------


def test_sqlite_update_or_replace_detects_deleted_conflicting_row() -> None:
    uri = _shared_sqlite_uri()
    anchor = _connect_shared(uri)
    try:

        class _State:
            def __init__(self) -> None:
                anchor.execute("DROP TABLE IF EXISTS t")
                anchor.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER UNIQUE)")
                anchor.execute("INSERT INTO t VALUES (1, 0), (2, 1)")
                anchor.commit()
                self.seen: int | None = None

        def reader(state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                state.seen = conn.execute("SELECT COUNT(*) FROM t WHERE id = 2").fetchone()[0]
            finally:
                conn.close()

        def writer(_state: _State) -> None:
            conn = _connect_shared(uri)
            try:
                conn.execute("UPDATE OR REPLACE t SET v = 1 WHERE id = 1")
            finally:
                conn.close()

        result = frontrun.explore(
            _State,
            [reader, writer],
            lambda s: s.seen == 1,
            preemption_bound=None,
            detect_io=True,
            max_executions=20,
            reproduce_on_failure=0,
        )
        assert result.property_holds is False
    finally:
        anchor.close()


# ---------------------------------------------------------------------------
# CRITICAL #8: Transitive FK cascade (p -> c -> g) and child membership writes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reader_sql",
    [
        "SELECT COUNT(*) FROM g WHERE cid = 2",
        "SELECT COUNT(*) FROM c",
    ],
)
def test_sqlite_transitive_fk_cascade_and_child_membership_write(reader_sql: str) -> None:
    uri = _shared_sqlite_uri()
    anchor = _connect_shared(uri)
    opened_conns: list[sqlite3.Connection] = []
    try:
        anchor.execute("PRAGMA foreign_keys = ON")
        anchor.execute("CREATE TABLE p (id INTEGER PRIMARY KEY)")
        anchor.execute("CREATE TABLE c (id INTEGER PRIMARY KEY, pid INTEGER REFERENCES p(id) ON DELETE CASCADE)")
        anchor.execute("CREATE TABLE g (id INTEGER PRIMARY KEY, cid INTEGER REFERENCES c(id) ON DELETE CASCADE)")
        anchor.commit()
        register_schema(introspect_fks(anchor))

        class _State:
            def __init__(self) -> None:
                anchor.execute("PRAGMA foreign_keys = ON")
                anchor.execute("DELETE FROM g")
                anchor.execute("DELETE FROM c")
                anchor.execute("DELETE FROM p")
                anchor.execute("INSERT INTO p VALUES (1)")
                anchor.execute("INSERT INTO c VALUES (2, 1)")
                anchor.execute("INSERT INTO g VALUES (3, 2)")
                anchor.commit()
                self.reader_conn = _connect_shared(uri)
                self.writer_conn = _connect_shared(uri)
                self.reader_conn.execute("PRAGMA foreign_keys = ON")
                self.writer_conn.execute("PRAGMA foreign_keys = ON")
                opened_conns.extend((self.reader_conn, self.writer_conn))
                self.seen: int | None = None

        def reader(state: _State) -> None:
            try:
                state.seen = state.reader_conn.execute(reader_sql).fetchone()[0]
            finally:
                state.reader_conn.close()

        def writer(state: _State) -> None:
            try:
                state.writer_conn.execute("DELETE FROM p WHERE id = 1")
            finally:
                state.writer_conn.close()

        result = frontrun.explore(
            _State,
            [reader, writer],
            lambda s: s.seen == 1,
            preemption_bound=None,
            detect_io=True,
            max_executions=20,
            reproduce_on_failure=0,
        )
        assert result.property_holds is False
    finally:
        for conn in opened_conns:
            conn.close()
        anchor.close()


# ---------------------------------------------------------------------------
# CRITICAL #9: _schema.py::introspect_fks must include table named sqlitejobs
# ---------------------------------------------------------------------------


def test_introspect_fks_includes_sqlitejobs_table() -> None:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("CREATE TABLE p (id INTEGER PRIMARY KEY)")
        conn.execute("CREATE TABLE sqlitejobs (id INTEGER PRIMARY KEY, pid INTEGER REFERENCES p(id) ON DELETE CASCADE)")
        schema = introspect_fks(conn)
        assert any(fk.table == "sqlitejobs" and fk.ref_table == "p" for fk in schema.get_referencing_fks("p"))
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# CRITICAL #10: sqlite3.dbapi2.connect must be patched alongside sqlite3.connect
# ---------------------------------------------------------------------------


def test_patch_sql_patches_sqlite3_dbapi2_connect() -> None:
    _sql_cursor.patch_sql()
    conn = sqlite3.dbapi2.connect(":memory:")
    try:
        assert type(conn) is not sqlite3.Connection
        assert getattr(type(conn), "__name__", "").startswith("Traced")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# CRITICAL #11: aiosqlite pre-existing vs new shared-memory DB scope
# ---------------------------------------------------------------------------


def test_aiosqlite_preexisting_and_new_shared_memory_connections_share_scope() -> None:
    async def _run() -> tuple[str | None, str | None]:
        uri = _shared_sqlite_uri()
        pre = await aiosqlite.connect(uri, uri=True)
        try:
            _sql_cursor_async.patch_sql_async()
            new = await aiosqlite.connect(uri, uri=True)
            try:
                sched = _FakeScheduler()
                _set_dpor_context((sched, 0))
                set_io_reporter(lambda _r, _k: None)
                await pre.execute("SELECT 1")
                return _get_connection_db_scope(pre), _get_connection_db_scope(new)
            finally:
                await new.close()
        finally:
            await pre.close()

    pre_scope, new_scope = asyncio.run(_run())
    assert pre_scope is not None
    assert pre_scope == new_scope


# ---------------------------------------------------------------------------
# HIGH #13: 'no such table: blocked' must NOT trigger the 50x lock-retry loop
# ---------------------------------------------------------------------------


def test_execute_with_retry_does_not_retry_no_such_table_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(_sql_cursor.time, "sleep", lambda dt: sleeps.append(dt))

    attempts = 0

    def _boom() -> None:
        nonlocal attempts
        attempts += 1
        raise sqlite3.OperationalError("no such table: blocked")

    with pytest.raises(sqlite3.OperationalError, match="no such table: blocked"):
        _sql_cursor._execute_with_retry(_boom)

    assert attempts == 1
    assert sleeps == []


# ---------------------------------------------------------------------------
# HIGH #15: SELECT ... FOR UPDATE NOWAIT and FOR SHARE / FOR KEY SHARE
# ---------------------------------------------------------------------------


def test_for_update_nowait_does_not_queue_blocking_row_lock() -> None:
    sched = _FakeScheduler()
    _set_dpor_context((sched, 0))
    set_io_reporter(lambda _r, _k: None)
    tx_store()._in_transaction = True

    cur = _make_pg_cursor()
    _sql_cursor._intercept_execute_scoped(
        lambda _s, _op, *_a, **_kw: None,
        cur,
        "SELECT v FROM t WHERE id = 1 FOR UPDATE NOWAIT",
    )
    assert sched.acquired == []


@pytest.mark.parametrize("clause", ["FOR SHARE", "FOR KEY SHARE"])
def test_for_share_and_for_key_share_recognized_and_queue_row_lock(clause: str) -> None:
    sql = f"SELECT v FROM t WHERE id = 1 {clause}"
    access = parse_sql_access(sql)
    assert access.lock_intent is LockIntent.SHARE

    sched = _FakeScheduler()
    _set_dpor_context((sched, 0))
    set_io_reporter(lambda _r, _k: None)
    tx_store()._in_transaction = True

    cur = _make_pg_cursor()
    _sql_cursor._intercept_execute_scoped(lambda _s, _op, *_a, **_kw: None, cur, sql)
    assert sched.acquired != [], f"{clause} did not queue any scheduler row lock"


# ---------------------------------------------------------------------------
# HIGH #16: Synthetic sql:t:seq not added to exclusive row locks for INSERT
# ---------------------------------------------------------------------------


def test_explicit_id_insert_does_not_acquire_seq_as_exclusive_row_lock() -> None:
    sched = _FakeScheduler()
    _set_dpor_context((sched, 0))
    set_io_reporter(lambda _r, _k: None)
    tx_store()._in_transaction = True

    cur = _make_pg_cursor()
    _sql_cursor._intercept_execute_scoped(
        lambda _s, _op, *_a, **_kw: None,
        cur,
        "INSERT INTO t (id, v) VALUES (1, 10)",
    )
    acquired_flat = [r for batch in sched.acquired for r in batch]
    assert not any(r.endswith(":seq") for r in acquired_flat), f"unexpected :seq lock: {acquired_flat}"


# ---------------------------------------------------------------------------
# HIGH #18, #19 & LOW #32: asyncpg fetchmany, uncaptured INSERT, $1 binding
# ---------------------------------------------------------------------------


def _install_fake_asyncpg(monkeypatch: pytest.MonkeyPatch) -> tuple[type, type]:
    class _FakeConnection:
        __module__ = "asyncpg.connection"

        async def execute(self, query: Any, *args: Any, **kwargs: Any) -> Any:
            return "INSERT 0 1"

        async def fetch(self, query: Any, *args: Any, **kwargs: Any) -> Any:
            return []

        async def fetchrow(self, query: Any, *args: Any, **kwargs: Any) -> Any:
            return None

        async def fetchval(self, query: Any, *args: Any, **kwargs: Any) -> Any:
            return None

        async def fetchmany(self, query: Any, args: Any, **kwargs: Any) -> Any:
            return []

        async def executemany(self, command: Any, args: Any, **kwargs: Any) -> Any:
            return None

        async def commit(self) -> None:
            pass

        async def rollback(self) -> None:
            pass

        async def close(self) -> None:
            pass

    class _FakePreparedStatement:
        pass

    mod = types.ModuleType("asyncpg")
    mod.Connection = _FakeConnection  # type: ignore[attr-defined]
    ps_mod = types.ModuleType("asyncpg.prepared_stmt")
    ps_mod.PreparedStatement = _FakePreparedStatement  # type: ignore[attr-defined]
    mod.prepared_stmt = ps_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "asyncpg", mod)
    monkeypatch.setitem(sys.modules, "asyncpg.prepared_stmt", ps_mod)
    return _FakeConnection, _FakePreparedStatement


def test_asyncpg_connection_fetchmany_is_patched(monkeypatch: pytest.MonkeyPatch) -> None:
    conn_cls, _ = _install_fake_asyncpg(monkeypatch)
    _sql_cursor_async._patch_asyncpg()

    events: list[tuple[str, str]] = []
    set_io_reporter(lambda res, kind: events.append((res, kind)))
    conn = conn_cls()

    asyncio.run(conn.fetchmany("UPDATE t SET v = 1 WHERE id = $1 RETURNING id", [(1,)]))
    assert any(res.startswith("sql:t") and kind == "write" for res, kind in events)


def test_asyncpg_insert_records_uncaptured_insert(monkeypatch: pytest.MonkeyPatch) -> None:
    conn_cls, _ = _install_fake_asyncpg(monkeypatch)
    _sql_cursor_async._patch_asyncpg()

    set_io_reporter(lambda _r, _k: None)
    conn = conn_cls()

    asyncio.run(conn.execute("INSERT INTO t (v) VALUES (1)"))
    assert "t" in get_uncaptured_tables()


def test_asyncpg_resolves_dollar_bound_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    conn_cls, _ = _install_fake_asyncpg(monkeypatch)
    _sql_cursor_async._patch_asyncpg()

    def _capture(val: int) -> list[str]:
        events: list[tuple[str, str]] = []
        set_io_reporter(lambda res, kind: events.append((res, kind)))
        conn = conn_cls()
        asyncio.run(conn.execute("UPDATE t SET v = 5 WHERE id = $1", val))
        return [res for res, kind in events if kind == "write" and res.startswith("sql:t")]

    writes_1 = _capture(1)
    writes_2 = _capture(2)
    assert writes_1 != writes_2


# ---------------------------------------------------------------------------
# HIGH #20: Redis WATCH dependencies disappear at EXEC
# ---------------------------------------------------------------------------


def test_redis_watch_dependency_reported_at_exec() -> None:
    client = _FakeRedisClient()
    events: list[tuple[str, str]] = []
    set_io_reporter(lambda res, kind: events.append((res, kind)))

    _redis_client._intercept_execute_command(lambda _s, *_a, **_kw: True, client, "WATCH", "guard")
    events.clear()

    pipe = SimpleNamespace(
        connection_pool=client.connection_pool,
        connection=None,
        command_stack=[(("SET", "other", "1"), {})],
    )
    _redis_client._report_pipeline_commands(pipe)
    assert any("guard" in res for res, _kind in events), f"WATCH key missing at EXEC: {events}"


# ---------------------------------------------------------------------------
# HIGH #21: Raw MULTI / SELECT 3 / DISCARD / GET x keeps selected DB at 0
# ---------------------------------------------------------------------------


def test_redis_raw_multi_select_discard_keeps_db_zero() -> None:
    client = _FakeRedisClient(db=0)
    events: list[tuple[str, str]] = []
    set_io_reporter(lambda res, kind: events.append((res, kind)))

    responses = iter([b"OK", b"QUEUED", b"OK", None])

    def _exec(_self: Any, *_args: Any, **_kwargs: Any) -> Any:
        return next(responses)

    _redis_client._intercept_execute_command(_exec, client, "MULTI")
    _redis_client._intercept_execute_command(_exec, client, "SELECT", 3)
    _redis_client._intercept_execute_command(_exec, client, "DISCARD")
    events.clear()
    _redis_client._intercept_execute_command(_exec, client, "GET", "x")

    assert any("/0:" in res or res.endswith("/0") for res, _k in events), f"expected db 0, got: {events}"
    assert not any("/3" in res for res, _k in events), f"DISCARD leaked db 3: {events}"


# ---------------------------------------------------------------------------
# HIGH #22: INFO keyspace, CLUSTER GETKEYSINSLOT, CLUSTER COUNTKEYSINSLOT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cmd_name", "cmd_args"),
    [
        ("INFO", ("keyspace",)),
        ("CLUSTER", ("GETKEYSINSLOT", 0, 10)),
        ("CLUSTER", ("COUNTKEYSINSLOT", 0)),
    ],
)
def test_redis_data_dependent_enumeration_commands_emit_access(cmd_name: str, cmd_args: tuple[Any, ...]) -> None:
    client = _FakeRedisClient()
    events: list[tuple[str, str]] = []
    set_io_reporter(lambda res, kind: events.append((res, kind)))

    reported = _redis_client._report_redis_access(cmd_name, cmd_args, client=client)
    assert reported is True
    assert len(events) > 0


# ---------------------------------------------------------------------------
# HIGH #23: execute_command("GET foo") preserves lowercase key "foo"
# ---------------------------------------------------------------------------


def test_redis_execute_command_string_preserves_key_case() -> None:
    client = _FakeRedisClient()
    events: list[tuple[str, str]] = []
    set_io_reporter(lambda res, kind: events.append((res, kind)))

    _redis_client._parse_and_report_execute_command(("GET foo",), client)
    assert any(res == "redis:foo" or res.startswith("redis:foo:") for res, _k in events), f"key case lost: {events}"
    assert not any(res == "redis:FOO" or res.startswith("redis:FOO:") for res, _k in events), (
        f"uppercased key reported: {events}"
    )


# ---------------------------------------------------------------------------
# HIGH #24: MIGRATE keeps empty-string key "" in KEYS list
# ---------------------------------------------------------------------------


def test_redis_migrate_keeps_empty_string_key() -> None:
    access = parse_redis_access("MIGRATE", ("127.0.0.1", "6380", "", "0", "500", "KEYS", "", "k"))
    assert "" in access.read_keys
    assert "k" in access.read_keys


# ---------------------------------------------------------------------------
# MEDIUM #26: Quoted savepoint name containing spaces
# ---------------------------------------------------------------------------


def test_quoted_savepoint_with_space_round_trips() -> None:
    sp = parse_sql_access('SAVEPOINT "sp a"')
    rb = parse_sql_access('ROLLBACK TO "sp a"')
    assert isinstance(sp.tx_op, SavepointOp)
    assert isinstance(rb.tx_op, SavepointOp)
    assert sp.tx_op.name == rb.tx_op.name == "sp a"

    store = tx_store()
    store._in_transaction = True
    store._tx_buffer = [("sql:t:1", "read")]
    _handle_tx_op(lambda _r, _k: None, sp.tx_op)
    store._tx_buffer.append(("sql:t:2", "write"))
    _handle_tx_op(lambda _r, _k: None, rb.tx_op)
    assert store._tx_buffer == [("sql:t:1", "read")]


# ---------------------------------------------------------------------------
# MEDIUM #27: aiosqlite execute_insert returning tuple (2,) captures id 2
# ---------------------------------------------------------------------------


def test_aiosqlite_execute_insert_tuple_captures_concrete_id() -> None:
    async def _run() -> list[Any]:
        conn = await aiosqlite.connect(":memory:")
        try:
            await conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
            await conn.commit()
            _sql_cursor_async.patch_sql_async()
            set_io_reporter(lambda _r, _k: None)
            async with conn.execute_insert("INSERT INTO t (v) VALUES (?)", (42,)) as row:
                assert row == (1,)
            return list(get_records())
        finally:
            await conn.close()

    records = asyncio.run(_run())
    assert records
    assert records[0].concrete_id == 1


# ---------------------------------------------------------------------------
# MEDIUM #28: Async wrappers accept keyword arguments
# ---------------------------------------------------------------------------


def test_aiosqlite_executescript_accepts_sql_script_kwarg() -> None:
    async def _run() -> None:
        _sql_cursor_async.patch_sql_async()
        conn = await aiosqlite.connect(":memory:")
        try:
            async with conn.executescript(sql_script="SELECT 1;"):
                pass
        finally:
            await conn.close()

    asyncio.run(_run())


def test_psycopg_async_cursor_executemany_accepts_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeAsyncCursor:
        async def execute(self, query: Any, params: Any = None, **kwargs: Any) -> None:
            pass

        async def executemany(self, query: Any, params_seq: Any, **kwargs: Any) -> None:
            pass

    mod = types.ModuleType("psycopg")
    mod.AsyncCursor = _FakeAsyncCursor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psycopg", mod)

    _sql_cursor_async._patch_psycopg_async()
    cur = _FakeAsyncCursor()
    asyncio.run(cur.executemany(query="INSERT INTO t (v) VALUES (%s)", params_seq=[(1,), (2,)]))


# ---------------------------------------------------------------------------
# MEDIUM #29 & #30: classify_sql_anomaly event filtering, db scopes, dirty_read
# ---------------------------------------------------------------------------


def _io_ev(step: int, tid: int, attr: str, kind: str, *, obj_type_name: str | None = "IO") -> TraceEvent:
    return TraceEvent(
        step_index=step,
        thread_id=tid,
        filename="<C extension>",
        lineno=0,
        function_name="",
        opcode="IO",
        access_type=kind,
        attr_name=attr,
        obj_type_name=obj_type_name,
    )


def test_classify_sql_anomaly_accepts_opcode_io_with_none_obj_type_name() -> None:
    events = [
        _io_ev(0, 0, "sql:accounts", "read", obj_type_name=None),
        _io_ev(1, 1, "sql:accounts", "read", obj_type_name=None),
        _io_ev(2, 0, "sql:accounts", "write", obj_type_name=None),
        _io_ev(3, 1, "sql:accounts", "write", obj_type_name=None),
    ]
    result = classify_sql_anomaly(events)
    assert result is not None
    assert result.kind == "lost_update"


def test_classify_sql_anomaly_separates_distinct_db_scopes() -> None:
    nrr_events = [
        _io_ev(0, 0, "sql:t:db=a", "read"),
        _io_ev(1, 1, "sql:t:db=b", "read"),
        _io_ev(2, 1, "sql:t:db=b", "write"),
        _io_ev(3, 0, "sql:t:db=a", "read"),
    ]
    assert classify_sql_anomaly(nrr_events) is None

    phantom_events = [
        _io_ev(0, 0, "sql:t:db=a:seq", "read"),
        _io_ev(1, 1, "sql:t:db=b:seq", "write"),
        _io_ev(2, 0, "sql:t:db=a:seq", "read"),
    ]
    assert classify_sql_anomaly(phantom_events) is None


def test_classify_sql_anomaly_does_not_label_completed_write_read_as_dirty_read() -> None:
    events = [
        _io_ev(0, 0, "sql:t", "write"),
        _io_ev(1, 1, "sql:t", "read"),
    ]
    result = classify_sql_anomaly(events)
    assert result is None or result.kind != "dirty_read"


# ---------------------------------------------------------------------------
# LOW #31: sqlite3.Connection.execute (no params) hits AST cache
# ---------------------------------------------------------------------------


def test_sqlite_connection_execute_without_params_hits_ast_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    _sql_cursor.patch_sql()
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
        sql = "SELECT * FROM t WHERE id = 1"
        set_io_reporter(lambda _r, _k: None)
        # Warm parse cache
        conn.execute(sql)

        parse_calls = 0
        orig_parse_one = sqlglot.parse_one

        def _counting_parse_one(*args: Any, **kwargs: Any) -> Any:
            nonlocal parse_calls
            parse_calls += 1
            return orig_parse_one(*args, **kwargs)

        monkeypatch.setattr(sqlglot, "parse_one", _counting_parse_one)
        conn.execute(sql)
        assert parse_calls == 0
    finally:
        conn.close()
