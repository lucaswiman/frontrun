"""Async DBAPI cursor monkey-patching for SQL-level conflict detection.

Async counterpart to ``_sql_cursor.py``.  Intercepts ``cursor.execute()``
and ``cursor.executemany()`` on async database drivers to extract
table-level read/write sets from SQL statements.

Supported drivers:

* **aiosqlite** — async wrapper around sqlite3
* **psycopg.AsyncCursor** — psycopg3 async mode
* **aiomysql** — async MySQL driver
* **asyncpg** — PostgreSQL async driver (connection-level methods, prepared
  statements, and cursor factories — SQLAlchemy's asyncpg dialect executes
  everything through ``Connection.prepare()`` → ``PreparedStatement.fetch()``)

The SQL parsing, resource reporting, and transaction grouping logic is
shared with the sync module via ``_report_sql_access``.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import re
import sqlite3
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

from frontrun import _real_threading as _rt
from frontrun._io_detection import external_operation_scope, get_io_reporter, tx_store
from frontrun._io_detection import get_dpor_context as _get_dpor_context
from frontrun._patching import patch_method, restore_patches, wrap_method_metadata
from frontrun._sql_cursor import (
    _capture_insert_id,
    _connection_for_db_object,
    _detect_autobegin,
    _is_postgresql_db_object,
    _record_uncaptured_insert,
    _release_dpor_row_locks,
    _report_sql_access,
    _suppress_endpoint_io,
    _unregister_connection_db_scope,
    get_lock_timeout,
    suppress_sql_write,
)
from frontrun._sql_db_scope import _get_connection_db_scope, _normalize_db_identity, _register_connection_db_scope
from frontrun._sql_params import _split_literal_segments
from frontrun._sql_parsing import TxOp, _extract_single_insert_table, _extract_single_update_table
from frontrun._sql_sqlite_write_lock import (
    is_sqlite_write_lock,
    queue_sqlite_write_lock,
    settle_sqlite_write_lock,
    sqlite_connection,
    sqlite_write_lock_for,
)
from frontrun._sql_transactions import (
    _apply_tx_op_after_success,
    _finalize_tx_end,
    _prepare_tx_end,
    handle_connection_commit,
    reset_connection_state,
)

_RE_RETURNING = re.compile(r"\bRETURNING\b", re.I)


def _has_returning_clause(operation: str) -> bool:
    """Return True if *operation* contains a ``RETURNING`` keyword outside literals/comments."""
    return any(
        not is_lit and _RE_RETURNING.search(seg) is not None for seg, is_lit in _split_literal_segments(operation)
    )


# ---------------------------------------------------------------------------
# Shared async DPOR scheduling + endpoint suppression
# ---------------------------------------------------------------------------


async def _acquire_pending_row_locks_async() -> list[str]:
    """Drain and asynchronously acquire the current task's modeled row locks."""
    store = tx_store()
    lock_resources = getattr(store, "_pending_row_locks", None)
    if not lock_resources:
        return []
    store._pending_row_locks = []
    lock_resources = list(dict.fromkeys(lock_resources))
    ctx = _get_dpor_context()
    if ctx is None:
        return []
    scheduler, task_id = ctx
    acquire_async = getattr(scheduler, "acquire_row_locks_async", None)
    if acquire_async is None:
        acquired = scheduler.acquire_row_locks(task_id, lock_resources)
    else:
        acquired = await acquire_async(task_id, lock_resources)
    if acquired is None:
        acquired = lock_resources
    held = getattr(store, "_held_row_locks", None)
    if held is None:
        held = set()
        store._held_row_locks = held
    held.update(acquired)
    return list(acquired)


async def _dpor_schedule_and_suppress_async(
    reported: bool,
    execute: Callable[[], Awaitable[Any]],
    acquired_row_locks: list[str] | None = None,
    *,
    release_locks_on_error: bool = True,
) -> Any:
    """DPOR scheduling point + endpoint I/O suppression for async SQL execution.

    Shared core used by all async SQL interception paths:
    acquires pending row locks, forces a DPOR scheduling point if *reported*,
    suppresses endpoint-level I/O during the actual driver call, and releases
    row locks on exception.

    Divergence from the sync path (``_sql_cursor._dpor_schedule_and_suppress_sync``):
    the sync path grants the exclusive scheduler turn *before* execute() and
    acquires row locks inside that turn, so a thread cannot become the modeled
    row-lock holder while still waiting to be scheduled.  This async path keeps
    the older ordering — ``_acquire_pending_row_locks()`` runs *before*
    ``report_and_wait`` and no turn is held across the driver call — and that is
    sound here because async tasks are cooperatively single-threaded: only one
    task runs at a time and there is no preemption window between becoming the
    modeled holder and being scheduled, so the sync path's serialization guard
    is unnecessary.

    Args:
        reported: Whether ``_report_sql_access`` recorded table accesses.
        execute: A zero-argument async callable that performs the actual
            driver method call.
    """
    acquired = await _acquire_pending_row_locks_async()
    if acquired_row_locks is not None:
        acquired_row_locks.extend(acquired)
    if reported:
        _dpor_ctx = _get_dpor_context()
        if _dpor_ctx is not None:
            _dpor_ctx[0].report_and_wait(None, _dpor_ctx[1])
    try:
        if reported:
            with _suppress_endpoint_io(suppress_native_tid=False):
                return await execute()
        return await execute()
    except BaseException:
        # SQLite write locks are settled by the caller: the failed statement
        # may leave its transaction, and so SQLite's lock, in place.
        if release_locks_on_error:
            _release_dpor_row_locks([res for res in acquired if not is_sqlite_write_lock(res)])
        raise


async def _execute_and_finalize_tx_end(
    execute: Callable[[], Awaitable[Any]], tx_ops: Any, connection: Any = None
) -> Any:
    """Finalize modeled transaction state only after physical async I/O succeeds."""
    result = await execute()
    if tx_ops:
        conn_obj = _connection_for_db_object(connection)
        if isinstance(tx_ops, list):
            for op in tx_ops:
                _apply_tx_op_after_success(op, conn_obj)
        else:
            _apply_tx_op_after_success(tx_ops, conn_obj)
    return result


async def _report_and_execute_sql_async(
    query: Any,
    params: Any,
    *,
    db_obj: Any,
    is_executemany: bool,
    paramstyle: str,
    call_orig: Callable[[], Awaitable[Any]],
    statement_row_locks: list[str] | None = None,
    release_locks_on_error: bool | None = None,
    ends_transaction: bool = False,
) -> tuple[Any, bool]:
    """Run the common report/defer/schedule/execute/finalize SQL pipeline."""
    deferred_tx_end: list[Any] = []
    reported = _report_sql_access(
        query,
        params,
        db_obj=db_obj,
        is_executemany=is_executemany,
        paramstyle=paramstyle,
        defer_tx_lock_release=True,
        deferred_tx_end=deferred_tx_end,
    )
    acquired: list[str] = [] if statement_row_locks is None else statement_row_locks
    native = sqlite_connection(db_obj)
    sqlite_write_lock = sqlite_write_lock_for(db_obj, query)
    if sqlite_write_lock is not None:
        queue_sqlite_write_lock(sqlite_write_lock)

    async def execute() -> Any:
        ended = False
        try:
            result = await _execute_and_finalize_tx_end(call_orig, deferred_tx_end, db_obj)
            if ends_transaction and native is not None and native.in_transaction:
                ended = await db_obj._execute(getattr, native, "autocommit", None) is False
            return result
        except asyncio.CancelledError:
            if native is not None:
                # The cancelled await left its operation in aiosqlite's FIFO.
                # Drain it before inspecting the physical transaction state.
                try:
                    await db_obj._execute(lambda: None)
                except BaseException:
                    pass
                if not getattr(native, "in_transaction", True):
                    store = tx_store()
                    conn_obj = _connection_for_db_object(db_obj)
                    owner = getattr(store, "_tx_connection", None)
                    if getattr(store, "_in_transaction", False) and (owner is None or owner is conn_obj):
                        _prepare_tx_end(get_io_reporter(), TxOp.ROLLBACK)
                        _finalize_tx_end(TxOp.ROLLBACK)
            raise
        except BaseException:
            if native is not None and not getattr(native, "in_transaction", True):
                store = tx_store()
                conn_obj = _connection_for_db_object(db_obj)
                owner = getattr(store, "_tx_connection", None)
                if getattr(store, "_in_transaction", False) and (owner is None or owner is conn_obj):
                    _prepare_tx_end(get_io_reporter(), TxOp.ROLLBACK)
                    _finalize_tx_end(TxOp.ROLLBACK)
            raise
        finally:
            settle_sqlite_write_lock(native, acquired, transaction_ended=ended)

    result = await _dpor_schedule_and_suppress_async(
        reported,
        execute,
        acquired,
        release_locks_on_error=not deferred_tx_end if release_locks_on_error is None else release_locks_on_error,
    )
    return result, reported


async def _intercept_connection_method_async(
    original_method: Any,
    self: Any,
    operation: str,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Model async connection commit/rollback and clean up close state."""
    with external_operation_scope():
        if operation == "CLOSE":
            native = sqlite_connection(self)
            result = await original_method(self, *args, **kwargs)
            settle_sqlite_write_lock(native, transaction_ended=True)
            if getattr(tx_store(), "_tx_connection", None) is self:
                reset_connection_state()
            _unregister_connection_db_scope(self)
            return result

        async def _execute() -> Any:
            suppress_sql_write(operation)
            return await original_method(self, *args, **kwargs)

        result, _reported = await _report_and_execute_sql_async(
            operation,
            None,
            db_obj=self,
            is_executemany=False,
            paramstyle="format",
            call_orig=_execute,
            release_locks_on_error=False,
            ends_transaction=True,
        )
        return result


def _intercept_connection_close_sync(original_method: Any, self: Any, *args: Any, **kwargs: Any) -> Any:
    """Clean up modeled state around a synchronous async-driver close method."""
    with external_operation_scope():
        result = original_method(self, *args, **kwargs)
        if getattr(tx_store(), "_tx_connection", None) is self:
            reset_connection_state()
        _unregister_connection_db_scope(self)
        return result


# ---------------------------------------------------------------------------
# Async interception
# ---------------------------------------------------------------------------


async def _intercept_execute_async(
    original_method: Any,
    self: Any,
    operation: Any,
    parameters: Any = None,
    *,
    is_executemany: bool = False,
    is_executescript: bool = False,
    is_execute_insert: bool = False,
    paramstyle: str = "format",
) -> Any:
    """Async version of ``_intercept_execute``.

    Parses *operation*, reports table accesses via the shared
    ``_report_sql_access`` helper, then ``await``s the original async method.
    """
    insert_table = _extract_single_insert_table(operation) if isinstance(operation, str) else None
    update_table = _extract_single_update_table(operation) if isinstance(operation, str) else None
    # aiosqlite.Cursor._conn is its owning async Connection.
    db_obj = self if sqlite_connection(self) is not None else getattr(self, "_conn", self)
    if sqlite_connection(db_obj) is not None and _get_dpor_context() is not None:
        if _get_connection_db_scope(db_obj) is None:
            # Connections opened before patching (including imported connect
            # aliases) lack connect-time metadata. Read the main filename on
            # the driver's thread, bypassing application row factories.
            native = db_obj._conn

            def main_filename() -> str:
                cursor = sqlite3.Connection.cursor(native)
                try:
                    cursor.row_factory = None
                    cursor.execute("PRAGMA database_list")
                    return next(path for _, name, path in cursor if name == "main")
                finally:
                    cursor.close()

            path = await db_obj._execute(main_filename)
            identity = _normalize_db_identity("sqlite", path) if path else None
            if identity is None:
                # Named shared-memory URIs report an empty path from PRAGMA
                # database_list; recover the original connect() arguments from
                # aiosqlite's connector closure so pre-existing and newly
                # opened connections share the same DB scope.
                connector = getattr(db_obj, "_connector", None)
                if callable(connector):
                    try:
                        nonlocals = inspect.getclosurevars(connector).nonlocals
                    except (TypeError, ValueError):
                        nonlocals = {}
                    raw_db = nonlocals.get("database")
                    raw_kwargs = nonlocals.get("kwargs")
                    if raw_db is not None:
                        kw = raw_kwargs if isinstance(raw_kwargs, dict) else {}
                        identity = _normalize_db_identity("sqlite", raw_db, **kw)
            _register_connection_db_scope(db_obj, identity or "sqlite-memory:unknown")

    if is_executescript and sqlite_connection(db_obj) is not None:
        store = tx_store()
        owner = getattr(store, "_tx_connection", None)
        if getattr(store, "_in_transaction", False) and (owner is None or owner is db_obj):
            handle_connection_commit(release_locks=True, finalize=True)

    _detect_autobegin(db_obj)

    async def _execute() -> Any:
        if parameters is not None:
            return await original_method(self, operation, parameters)
        return await original_method(self, operation)

    statement_row_locks: list[str] = []
    result, reported = await _report_and_execute_sql_async(
        operation,
        parameters,
        db_obj=db_obj,
        is_executemany=is_executemany,
        paramstyle=paramstyle,
        call_orig=_execute,
        statement_row_locks=statement_row_locks,
    )
    if update_table is not None and reported and statement_row_locks and _is_postgresql_db_object(self):
        if getattr(self, "rowcount", -1) == 0:
            _release_dpor_row_locks(statement_row_locks)
    if insert_table is not None and reported:
        if is_executemany:
            _record_uncaptured_insert(self, insert_table)
        else:
            # aiosqlite.Connection.execute() returns a Cursor carrying lastrowid;
            # aiosqlite.Connection.execute_insert() returns a 1-column row tuple
            # (e.g. (2,)) with the assigned rowid.
            if (
                is_execute_insert
                and result is not None
                and not hasattr(result, "lastrowid")
                and isinstance(result, (tuple, list, sqlite3.Row))
                and len(result) == 1
            ):
                insert_source: Any = SimpleNamespace(lastrowid=result[0])
            else:
                insert_source = result if hasattr(result, "lastrowid") else self
            _capture_insert_id(insert_source, insert_table)
    return result


async def _intercept_asyncpg_execute(
    original_method: Any,
    self: Any,
    operation: Any,
    *args: Any,
    method_name: str = "execute",
    db_obj: Any = None,
    is_executemany: bool = False,
    **kwargs: Any,
) -> Any:
    """Intercept asyncpg connection methods (execute, fetch, fetchmany, fetchrow, fetchval)."""
    report_target = self if db_obj is None else db_obj
    insert_table = _extract_single_insert_table(operation) if isinstance(operation, str) else None
    update_table = _extract_single_update_table(operation) if isinstance(operation, str) else None
    has_returning = bool(isinstance(operation, str) and _has_returning_clause(operation))
    params = None if (is_executemany or not args) else args
    statement_row_locks: list[str] = []
    result, reported = await _report_and_execute_sql_async(
        operation,
        params,
        db_obj=report_target,
        is_executemany=is_executemany,
        paramstyle="dollar",
        call_orig=lambda: original_method(self, operation, *args, **kwargs),
        statement_row_locks=statement_row_locks,
    )
    # fetch()/fetchrow() on an UPDATE *without* RETURNING always return []/None
    # even when rows matched and acquired locks; only release on 0-row RETURNING.
    zero_rows = (
        (method_name == "execute" and result == "UPDATE 0")
        or (has_returning and method_name == "fetch" and result == [])
        or (has_returning and method_name == "fetchrow" and result is None)
    )
    if update_table is not None and reported and statement_row_locks and zero_rows:
        _release_dpor_row_locks(statement_row_locks)
    if insert_table is not None and reported:
        _record_uncaptured_insert(report_target, insert_table)
    return result


# ---------------------------------------------------------------------------
# Global patching state
# ---------------------------------------------------------------------------

_sql_async_patched = False
_sql_async_patch_lock = _rt.lock()
_ASYNC_PATCHES: list[tuple[Any, str, Any]] = []
_ASYNC_ORIGINAL_METHODS: dict[tuple[type, str], Any] = {}


def _patch_async_methods(
    target_cls: Any,
    method_names: tuple[str, ...],
    make_wrapper: Callable[[Any, str], Any],
) -> None:
    """Patch several async methods on one target class."""
    for method_name in method_names:
        patch_method(
            target_cls,
            method_name,
            originals=_ASYNC_ORIGINAL_METHODS,
            patches=_ASYNC_PATCHES,
            make_wrapper=lambda orig, _method_name=method_name: make_wrapper(orig, _method_name),
        )


def _patch_async_connection_methods(connection_cls: Any, *, close_is_async: bool = True) -> None:
    """Patch awaitable transaction methods shared by async DBAPI drivers."""

    def _make_patched(orig: Any, method_name: str) -> Any:
        async def _patched(self: Any, *args: Any, **kwargs: Any) -> Any:
            return await _intercept_connection_method_async(orig, self, method_name.upper(), *args, **kwargs)

        return wrap_method_metadata(_patched, orig, name=method_name)

    _patch_async_methods(connection_cls, ("commit", "rollback"), _make_patched)
    if close_is_async:
        _patch_async_methods(connection_cls, ("close",), _make_patched)
    else:

        def _make_close_patched(orig: Any, method_name: str) -> Any:
            def _patched(self: Any, *args: Any, **kwargs: Any) -> Any:
                return _intercept_connection_close_sync(orig, self, *args, **kwargs)

            return wrap_method_metadata(_patched, orig, name=method_name)

        _patch_async_methods(connection_cls, ("close",), _make_close_patched)


# ---------------------------------------------------------------------------
# aiosqlite patching
# ---------------------------------------------------------------------------


def _patch_aiosqlite() -> None:
    """Patch aiosqlite.Cursor and aiosqlite.Connection execute/executemany."""
    try:
        import aiosqlite  # type: ignore[import-untyped]
    except ImportError:
        return

    def scoped_connect(original: Any) -> Any:
        def connect(database: Any, *args: Any, **kwargs: Any) -> Any:
            conn = original(database, *args, **kwargs)
            identity = _normalize_db_identity("sqlite", database, **kwargs)
            _register_connection_db_scope(conn, identity or f"sqlite-memory:{id(conn)}")
            return conn

        return wrap_method_metadata(connect, original, name="connect")

    patch_method(
        aiosqlite, "connect", originals=_ASYNC_ORIGINAL_METHODS, patches=_ASYNC_PATCHES, make_wrapper=scoped_connect
    )

    from aiosqlite.context import contextmanager as cursor_context  # type: ignore[import-untyped]

    for target_cls in (aiosqlite.Cursor, aiosqlite.Connection):

        def _make_patched(orig: Any, method_name: str) -> Any:
            if method_name == "executescript":
                # Match aiosqlite's executescript(self, sql_script) parameter name.
                async def _patched_script(self: Any, sql_script: Any) -> Any:
                    return await _intercept_execute_async(
                        orig,
                        self,
                        sql_script,
                        None,
                        is_executemany=False,
                        is_executescript=True,
                        paramstyle="qmark",
                    )

                wrapper = cursor_context(_patched_script) if target_cls is aiosqlite.Connection else _patched_script
                return wrap_method_metadata(wrapper, orig, name=method_name)

            # ``parameters`` matches the unpatched aiosqlite signature
            # (execute(self, sql, parameters=None)) and is NOT positional-only,
            # so callers may pass it by keyword (F7).
            async def _patched(self: Any, sql: Any, parameters: Any = None) -> Any:
                return await _intercept_execute_async(
                    orig,
                    self,
                    sql,
                    parameters,
                    is_executemany=method_name == "executemany",
                    is_execute_insert=method_name == "execute_insert",
                    paramstyle="qmark",
                )

            # Connection helpers return an awaitable async context manager.
            wrapper = cursor_context(_patched) if target_cls is aiosqlite.Connection else _patched
            return wrap_method_metadata(wrapper, orig, name=method_name)

        methods: tuple[str, ...] = ("execute", "executemany", "executescript")
        if target_cls is aiosqlite.Connection:
            methods += ("execute_insert", "execute_fetchall")
        _patch_async_methods(target_cls, methods, _make_patched)
    _patch_async_connection_methods(aiosqlite.Connection)


# ---------------------------------------------------------------------------
# psycopg AsyncCursor patching
# ---------------------------------------------------------------------------


def _patch_psycopg_async() -> None:
    """Patch psycopg.AsyncCursor.execute and executemany."""
    try:
        import psycopg  # type: ignore[import-untyped]
    except ImportError:
        return

    connection_cls = getattr(psycopg, "AsyncConnection", None)
    if connection_cls is not None:
        _patch_async_connection_methods(connection_cls)

    cursor_cls = getattr(psycopg, "AsyncCursor", None)
    if cursor_cls is None:
        return

    def _make_patched(orig: Any, method_name: str) -> Any:
        async def _run(self: Any, query: Any, params: Any, kwargs: dict[str, Any]) -> Any:
            _detect_autobegin(self)
            insert_table = _extract_single_insert_table(query) if isinstance(query, str) else None
            update_table = _extract_single_update_table(query) if isinstance(query, str) else None
            statement_row_locks: list[str] = []
            result, reported = await _report_and_execute_sql_async(
                query,
                params,
                db_obj=self,
                is_executemany=method_name == "executemany",
                paramstyle="format",
                call_orig=lambda: orig(self, query, params, **kwargs),
                statement_row_locks=statement_row_locks,
            )
            if update_table is not None and reported and statement_row_locks and getattr(self, "rowcount", -1) == 0:
                _release_dpor_row_locks(statement_row_locks)
            if insert_table is not None and reported:
                if method_name == "executemany":
                    _record_uncaptured_insert(self, insert_table)
                else:
                    _capture_insert_id(self, insert_table)
            return result

        if method_name == "executemany":
            # Match psycopg3 AsyncCursor.executemany(self, query, params_seq, ...)
            async def _patched_em(self: Any, query: Any, params_seq: Any, **kwargs: Any) -> Any:
                return await _run(self, query, params_seq, kwargs)

            return wrap_method_metadata(_patched_em, orig, name=method_name)

        # ``params`` matches the unpatched psycopg AsyncCursor.execute signature and is
        # NOT positional-only, so ``execute(query, params=[...])`` resolves it
        # here (rather than swallowing it into **kwargs and losing row-level
        # resolution) — F7.
        async def _patched(self: Any, query: Any, params: Any = None, **kwargs: Any) -> Any:
            return await _run(self, query, params, kwargs)

        return wrap_method_metadata(_patched, orig, name=method_name)

    _patch_async_methods(cursor_cls, ("execute", "executemany"), _make_patched)

    if connection_cls is not None and hasattr(connection_cls, "connect"):
        orig_cls_connect = connection_cls.__dict__.get("connect")
        if orig_cls_connect is not None:
            orig_bound = connection_cls.connect
            orig_cur_exec = _ASYNC_ORIGINAL_METHODS.get((cursor_cls, "execute"))

            async def _cls_connect(_cls: Any, *a: Any, _fn: Any = orig_bound, **kw: Any) -> Any:
                conn = await _fn(*a, **kw)
                lock_timeout_ms = get_lock_timeout()
                if lock_timeout_ms is not None:
                    was_autocommit = conn.autocommit
                    try:
                        try:
                            await conn.set_autocommit(True)
                            lt_sql = f"SET lock_timeout = '{int(lock_timeout_ms)}ms'"
                            suppress_sql_write(lt_sql)
                            async with conn.cursor() as cur:
                                if orig_cur_exec is not None:
                                    await orig_cur_exec(cur, lt_sql)
                                else:
                                    await cur.execute(lt_sql)
                        finally:
                            await conn.set_autocommit(was_autocommit)
                    except BaseException:
                        try:
                            await conn.close()
                        except BaseException:
                            pass
                        raise
                return conn

            connection_cls.connect = classmethod(_cls_connect)
            _ASYNC_PATCHES.append((connection_cls, "connect", orig_cls_connect))


# ---------------------------------------------------------------------------
# aiomysql patching
# ---------------------------------------------------------------------------


def _patch_aiomysql() -> None:
    """Patch aiomysql.Cursor.execute and executemany."""
    try:
        mod = importlib.import_module("aiomysql.cursors")
    except ImportError:
        return

    cursor_cls = getattr(mod, "Cursor", None)
    if cursor_cls is None:
        return

    def _make_patched(orig: Any, method_name: str) -> Any:
        async def _patched(self: Any, query: Any, args: Any = None, *extra: Any, **kwargs: Any) -> Any:
            _detect_autobegin(self)
            insert_table = _extract_single_insert_table(query) if isinstance(query, str) else None
            result, reported = await _report_and_execute_sql_async(
                query,
                args,
                db_obj=self,
                is_executemany=method_name == "executemany",
                paramstyle="pyformat",
                call_orig=lambda: orig(self, query, args, *extra, **kwargs),
            )
            if insert_table is not None and reported:
                if method_name == "executemany":
                    _record_uncaptured_insert(self, insert_table)
                else:
                    _capture_insert_id(self, insert_table)
            return result

        return wrap_method_metadata(_patched, orig, name=method_name)

    _patch_async_methods(cursor_cls, ("execute", "executemany"), _make_patched)
    try:
        connection_mod = importlib.import_module("aiomysql.connection")
    except ImportError:
        return
    connection_cls = getattr(connection_mod, "Connection", None)
    if connection_cls is not None:
        # aiomysql follows the asyncio transport convention: commit() and
        # rollback() are coroutines, but close() is an immediate sync method.
        _patch_async_connection_methods(connection_cls, close_is_async=False)


# ---------------------------------------------------------------------------
# asyncpg patching
# ---------------------------------------------------------------------------


def _patch_asyncpg() -> None:
    """Patch asyncpg.Connection query methods (execute, fetch, fetchrow, fetchval, executemany)."""
    try:
        import asyncpg  # type: ignore[import-untyped]
    except ImportError:
        return

    conn_cls = asyncpg.Connection
    orig_conn_execute = conn_cls.execute
    _patch_async_connection_methods(conn_cls)

    if hasattr(asyncpg, "connect"):

        def _make_patched_connect(orig: Any) -> Any:
            async def _patched_connect(*args: Any, **kwargs: Any) -> Any:
                conn = await orig(*args, **kwargs)
                lock_timeout_ms = get_lock_timeout()
                if lock_timeout_ms is not None:
                    lt_sql = f"SET lock_timeout = '{int(lock_timeout_ms)}ms'"
                    suppress_sql_write(lt_sql)
                    try:
                        await orig_conn_execute(conn, lt_sql)
                    except BaseException:
                        try:
                            await conn.close()
                        except BaseException:
                            pass
                        raise
                return conn

            return wrap_method_metadata(_patched_connect, orig, name="connect")

        patch_method(
            asyncpg,
            "connect",
            originals=_ASYNC_ORIGINAL_METHODS,
            patches=_ASYNC_PATCHES,
            make_wrapper=_make_patched_connect,
        )

    if hasattr(asyncpg, "create_pool"):

        def _make_patched_create_pool(orig: Any) -> Any:
            def _patched_create_pool(*args: Any, **kwargs: Any) -> Any:
                lock_timeout_ms = get_lock_timeout()
                if lock_timeout_ms is not None:
                    orig_init = kwargs.get("init")

                    async def _wrapped_init(conn: Any) -> None:
                        lt_sql = f"SET lock_timeout = '{int(lock_timeout_ms)}ms'"
                        suppress_sql_write(lt_sql)
                        await orig_conn_execute(conn, lt_sql)
                        if orig_init is not None:
                            await orig_init(conn)

                    kwargs["init"] = _wrapped_init
                return orig(*args, **kwargs)

            return wrap_method_metadata(_patched_create_pool, orig, name="create_pool")

        patch_method(
            asyncpg,
            "create_pool",
            originals=_ASYNC_ORIGINAL_METHODS,
            patches=_ASYNC_PATCHES,
            make_wrapper=_make_patched_create_pool,
        )

    # asyncpg methods all take (query, *args) — no separate params arg.
    # execute returns command tag, fetch/fetchrow/fetchval return results.
    def _make_patched(orig: Any, method_name: str) -> Any:
        async def _patched(self: Any, query: Any, *args: Any, **kwargs: Any) -> Any:
            return await _intercept_asyncpg_execute(
                orig,
                self,
                query,
                *args,
                method_name=method_name,
                is_executemany=method_name in ("executemany", "fetchmany"),
                **kwargs,
            )

        return wrap_method_metadata(_patched, orig, name=method_name)

    conn_methods = tuple(
        name for name in ("execute", "fetch", "fetchmany", "fetchrow", "fetchval") if hasattr(conn_cls, name)
    )
    _patch_async_methods(conn_cls, conn_methods, _make_patched)

    # executemany on asyncpg takes (command, args) where args is a list of tuples
    orig_em = getattr(conn_cls, "executemany", None)
    if orig_em is not None:

        async def _patched_executemany(self: Any, command: Any, args: Any, **kwargs: Any) -> Any:
            insert_table = _extract_single_insert_table(command) if isinstance(command, str) else None
            result, reported = await _report_and_execute_sql_async(
                command,
                None,
                db_obj=self,
                is_executemany=True,
                paramstyle="dollar",
                call_orig=lambda: orig_em(self, command, args, **kwargs),
            )
            if insert_table is not None and reported:
                _record_uncaptured_insert(self, insert_table)
            return result

        patch_method(
            conn_cls,
            "executemany",
            originals=_ASYNC_ORIGINAL_METHODS,
            patches=_ASYNC_PATCHES,
            make_wrapper=lambda original: wrap_method_metadata(_patched_executemany, original, name="executemany"),
        )

    _patch_asyncpg_prepared_statements(conn_cls)


#: Sentinel yielded by the cursor-iteration shim when the underlying iterator
#: is exhausted on its very first step (cannot use ``None`` — a legal row value).
_ASYNCPG_CURSOR_EXHAUSTED = object()


class _FrontrunAsyncpgCursorFactory:
    """Wrap an :class:`asyncpg.cursor.CursorFactory` to report at execution time.

    ``Connection.cursor()`` and ``PreparedStatement.cursor()`` are synchronous
    and perform no I/O; the query executes when the factory is awaited (server
    -side cursor) or iterated.  Reporting must happen per *execution*, so the
    proxy routes the first await/iteration step through
    ``_intercept_asyncpg_execute`` and delegates everything else unchanged.
    """

    __slots__ = ("_db_obj", "_factory", "_operation")

    def __init__(self, factory: Any, db_obj: Any, operation: Any) -> None:
        self._factory = factory
        self._db_obj = db_obj
        self._operation = operation

    def __getattr__(self, name: str) -> Any:
        return getattr(self._factory, name)

    def __await__(self) -> Any:
        factory = self._factory

        async def _await_factory(_self: Any, _operation: Any) -> Any:
            return await factory

        return _intercept_asyncpg_execute(
            _await_factory, self._db_obj, self._operation, method_name="cursor"
        ).__await__()

    def __aiter__(self) -> Any:
        return self._iterate()

    async def _iterate(self) -> Any:
        iterator = self._factory.__aiter__()

        async def _first_step(_self: Any, _operation: Any) -> Any:
            try:
                return await iterator.__anext__()
            except StopAsyncIteration:
                return _ASYNCPG_CURSOR_EXHAUSTED

        # The first __anext__ performs the bind/execute round trip; later
        # steps only page more rows of the same statement execution.
        first = await _intercept_asyncpg_execute(_first_step, self._db_obj, self._operation, method_name="cursor")
        if first is _ASYNCPG_CURSOR_EXHAUSTED:
            return
        yield first
        async for row in iterator:
            yield row


def _patch_asyncpg_prepared_statements(conn_cls: Any) -> None:
    """Patch asyncpg ``PreparedStatement`` execution methods and cursor factories.

    SQLAlchemy's asyncpg dialect never calls the ``Connection`` query methods
    patched above: it prepares once (``Connection.prepare()``) and executes
    every statement — including cached statements reused across
    ``cursor.execute()`` calls — through ``PreparedStatement.fetch(...)``.
    Left unpatched, those statements never reach ``_report_sql_access`` and
    DPOR certifies racy SQLAlchemy+asyncpg code as clean.

    Patching the ``PreparedStatement`` class (rather than ``prepare()``)
    covers statement-cache reuse for free and reports per *execution* (each
    fetch call), not per statement creation.  The underlying ``Connection``
    is passed as ``db_obj`` so transaction ownership and db-scope resolution
    match ``Connection``-level reports.
    """
    try:
        from asyncpg import prepared_stmt as _asyncpg_prepared_stmt  # type: ignore[import-untyped]
    except ImportError:
        return

    ps_cls = getattr(_asyncpg_prepared_stmt, "PreparedStatement", None)
    if ps_cls is None:
        return

    def _make_patched(orig: Any, method_name: str) -> Any:
        def _call_original(_self: Any, _operation: Any, *args: Any, **kwargs: Any) -> Any:
            # The prepared statement already carries its query; drop the
            # operation argument _intercept_asyncpg_execute threads through.
            return orig(_self, *args, **kwargs)

        async def _patched(self: Any, *args: Any, **kwargs: Any) -> Any:
            return await _intercept_asyncpg_execute(
                _call_original,
                self,
                getattr(self, "_query", None),
                *args,
                method_name=method_name,
                db_obj=getattr(self, "_connection", None) or self,
                is_executemany=method_name == "executemany",
                **kwargs,
            )

        return wrap_method_metadata(_patched, orig, name=method_name)

    method_names = tuple(
        name for name in ("fetch", "fetchmany", "fetchrow", "fetchval", "executemany") if hasattr(ps_cls, name)
    )
    _patch_async_methods(ps_cls, method_names, _make_patched)

    # Cursor factories: synchronous methods returning an awaitable/iterable
    # CursorFactory.  Wrap the factory so reporting happens when the query
    # actually executes (SQLAlchemy's server-side-cursor / stream_results
    # path awaits ``PreparedStatement.cursor(...)``).
    def _make_patched_ps_cursor(orig: Any) -> Any:
        def _patched(self: Any, *args: Any, **kwargs: Any) -> Any:
            factory = orig(self, *args, **kwargs)
            db_obj = getattr(self, "_connection", None) or self
            return _FrontrunAsyncpgCursorFactory(factory, db_obj, getattr(self, "_query", None))

        return wrap_method_metadata(_patched, orig, name="cursor")

    def _make_patched_conn_cursor(orig: Any) -> Any:
        def _patched(self: Any, query: Any, *args: Any, **kwargs: Any) -> Any:
            factory = orig(self, query, *args, **kwargs)
            return _FrontrunAsyncpgCursorFactory(factory, self, query)

        return wrap_method_metadata(_patched, orig, name="cursor")

    if hasattr(ps_cls, "cursor"):
        patch_method(
            ps_cls,
            "cursor",
            originals=_ASYNC_ORIGINAL_METHODS,
            patches=_ASYNC_PATCHES,
            make_wrapper=_make_patched_ps_cursor,
        )
    if hasattr(conn_cls, "cursor"):
        patch_method(
            conn_cls,
            "cursor",
            originals=_ASYNC_ORIGINAL_METHODS,
            patches=_ASYNC_PATCHES,
            make_wrapper=_make_patched_conn_cursor,
        )


# ---------------------------------------------------------------------------
# SQLAlchemy async adapter quieting
# ---------------------------------------------------------------------------


def _patch_sqlalchemy_async_adapters() -> None:
    """Keep SQLAlchemy's per-connection statement mutex non-cooperative.

    SQLAlchemy's async adapters serialize statements on one connection with
    an ``asyncio.Lock`` created at connect time.  Connections created during
    exploration would get the *cooperative* lock wrapper, so every statement
    injects a scheduling point plus a shared write conflict — even though the
    mutex is connection-private and never arbitrates between explored tasks.
    Those spurious branches are noisy enough to time out race-free
    explorations.  Swap in a real lock at construction — the async analogue
    of the sync path suppressing psycopg2's internal locks.
    """

    def _patch_adapter_init(adapter_cls: Any) -> None:
        if "__init__" not in vars(adapter_cls):
            return

        def _make_wrapper(orig: Any) -> Any:
            def _patched(self: Any, *args: Any, **kwargs: Any) -> None:
                from frontrun._async_cooperative import _real_asyncio_lock

                orig(self, *args, **kwargs)
                if getattr(self, "_execute_mutex", None) is not None:
                    self._execute_mutex = _real_asyncio_lock()

            return wrap_method_metadata(_patched, orig, name="__init__")

        patch_method(
            adapter_cls,
            "__init__",
            originals=_ASYNC_ORIGINAL_METHODS,
            patches=_ASYNC_PATCHES,
            make_wrapper=_make_wrapper,
        )

    try:
        from sqlalchemy.connectors.asyncio import (  # type: ignore[import-untyped]
            AsyncAdapt_dbapi_connection,
        )
    except ImportError:
        pass
    else:
        _patch_adapter_init(AsyncAdapt_dbapi_connection)

    try:
        from sqlalchemy.dialects.postgresql.asyncpg import (  # type: ignore[import-untyped]
            AsyncAdapt_asyncpg_connection,
        )
    except ImportError:
        pass
    else:
        # Not a subclass of the generic connector in SQLAlchemy 2.0 — patch
        # its own __init__ as well.
        _patch_adapter_init(AsyncAdapt_asyncpg_connection)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def patch_sql_async() -> None:
    """Monkey-patch async DBAPI cursor.execute() for known drivers (idempotent, thread-safe)."""
    global _sql_async_patched  # noqa: PLW0603
    with _sql_async_patch_lock:
        if _sql_async_patched:
            return
        try:
            _patch_aiosqlite()
            _patch_psycopg_async()
            _patch_aiomysql()
            _patch_asyncpg()
            _patch_sqlalchemy_async_adapters()
        except BaseException:
            restore_patches(_ASYNC_PATCHES)
            _ASYNC_PATCHES.clear()
            _ASYNC_ORIGINAL_METHODS.clear()
            raise
        _sql_async_patched = True


def unpatch_sql_async() -> None:
    """Restore original async DBAPI cursor methods (idempotent, thread-safe)."""
    global _sql_async_patched  # noqa: PLW0603
    with _sql_async_patch_lock:
        if not _sql_async_patched:
            return
        restore_patches(_ASYNC_PATCHES)
        _ASYNC_PATCHES.clear()
        _ASYNC_ORIGINAL_METHODS.clear()
        _sql_async_patched = False
