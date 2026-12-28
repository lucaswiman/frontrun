"""Integration tests: async DPOR with asyncpg against real Postgres.

Tests that ``explore(strategy="dpor")`` can detect SQL-level race conditions
using asyncpg as the database driver, with await_point() as the
scheduling granularity.

Requires a running Postgres with a ``frontrun_test`` database::

    createdb frontrun_test
"""

from __future__ import annotations

import asyncio
import os

import pytest

try:
    import asyncpg  # type: ignore[import-untyped]
except ImportError:
    pytest.skip("asyncpg not installed", allow_module_level=True)

import frontrun
from frontrun.async_dpor import await_point

pytestmark = pytest.mark.integration

_DB_NAME = os.environ.get("FRONTRUN_TEST_DB", "frontrun_test")
_DSN = os.environ.get("DATABASE_URL", f"postgresql:///{_DB_NAME}")


@pytest.fixture(scope="module")
def _pg_available():
    """Ensure Postgres is available and create test table."""

    async def setup():
        try:
            conn = await asyncpg.connect(_DSN)
        except Exception:
            pytest.skip(f"Postgres not available at {_DSN}")
        try:
            await conn.execute("DROP TABLE IF EXISTS async_dpor_test")
            await conn.execute("""
                CREATE TABLE async_dpor_test (
                    id INTEGER PRIMARY KEY,
                    value INTEGER NOT NULL DEFAULT 0
                )
            """)
            await conn.execute("INSERT INTO async_dpor_test (id, value) VALUES (1, 0)")
        finally:
            await conn.close()

    asyncio.run(setup())
    yield

    async def teardown():
        try:
            conn = await asyncpg.connect(_DSN)
            await conn.execute("DROP TABLE IF EXISTS async_dpor_test")
            await conn.close()
        except Exception:
            pass

    asyncio.run(teardown())


class TestAsyncDporAsyncpg:
    """Async DPOR integration tests with asyncpg."""

    def test_finds_lost_update(self, _pg_available) -> None:
        """Async DPOR should detect a lost-update race via asyncpg."""
        from concurrent.futures import ThreadPoolExecutor

        def _run_sync(coro):  # type: ignore[no-untyped-def]
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result()

        def _reset_state() -> object:
            async def _do_reset() -> None:
                conn = await asyncpg.connect(_DSN)
                try:
                    await conn.execute("UPDATE async_dpor_test SET value = 0 WHERE id = 1")
                finally:
                    await conn.close()

            _run_sync(_do_reset())
            return object()

        def _read_value() -> int:
            async def _do_read() -> int:
                conn = await asyncpg.connect(_DSN)
                try:
                    row = await conn.fetchrow("SELECT value FROM async_dpor_test WHERE id = 1")
                    assert row is not None
                    return int(row["value"])
                finally:
                    await conn.close()

            return _run_sync(_do_read())

        async def run_test():
            async def increment(_state: object) -> None:
                conn = await asyncpg.connect(_DSN)
                try:
                    row = await conn.fetchrow("SELECT value FROM async_dpor_test WHERE id = 1")
                    assert row is not None
                    current = row["value"]
                    await await_point()
                    await conn.execute("UPDATE async_dpor_test SET value = $1 WHERE id = 1", current + 1)
                finally:
                    await conn.close()

            result = await frontrun.explore(
                setup=_reset_state,
                workers=[increment, increment],
                invariant=lambda _s: _read_value() == 2,
                detect_io=True,
                deadlock_timeout=10.0,
                timeout_per_run=15.0,
            )
            return result

        result = asyncio.run(run_test())
        assert result.property_holds is False, (
            f"Expected asyncpg lost update to be detected, got property_holds={result.property_holds} "
            f"after {result.num_explored} interleaving(s)"
        )
        assert result.counterexample is not None

    def test_exploration_completes_without_deadlock(self, _pg_available) -> None:
        """Read-only async DPOR with asyncpg should complete without deadlocking."""

        async def run_test():
            async def read_only(_state: object) -> None:
                conn = await asyncpg.connect(_DSN)
                try:
                    await conn.fetchrow("SELECT value FROM async_dpor_test WHERE id = 1")
                    await await_point()
                finally:
                    await conn.close()

            result = await frontrun.explore(
                setup=object,
                workers=[read_only, read_only],
                invariant=lambda s: True,
                detect_io=True,
                deadlock_timeout=10.0,
            )
            return result

        result = asyncio.run(run_test())
        assert result.property_holds
        assert result.num_explored >= 1

    def test_sql_queries_tracked(self, _pg_available, monkeypatch: pytest.MonkeyPatch) -> None:
        """SQL queries through asyncpg should be intercepted and reported to _report_sql_access."""
        import frontrun._sql_cursor_async as sca

        seen: list[str] = []
        orig = sca._report_sql_access

        def spy(operation, parameters=None, **kwargs):  # type: ignore[no-untyped-def]
            if isinstance(operation, str):
                seen.append(operation)
            return orig(operation, parameters, **kwargs)

        monkeypatch.setattr(sca, "_report_sql_access", spy)

        async def run_test():
            conn = await asyncpg.connect(_DSN)
            await conn.execute("UPDATE async_dpor_test SET value = 0 WHERE id = 1")
            await conn.close()

            async def task_with_query(_state: object) -> None:
                conn = await asyncpg.connect(_DSN)
                try:
                    await conn.fetchrow("SELECT value FROM async_dpor_test WHERE id = 1")
                    await await_point()
                    await conn.execute("UPDATE async_dpor_test SET value = 42 WHERE id = 1")
                finally:
                    await conn.close()

            result = await frontrun.explore(
                setup=object,
                workers=[task_with_query],
                invariant=lambda s: True,
                detect_io=True,
                deadlock_timeout=10.0,
            )
            return result

        result = asyncio.run(run_test())
        assert result.num_explored >= 1
        assert any("SELECT value FROM async_dpor_test" in op for op in seen), (
            f"SELECT never reached _report_sql_access; statements seen: {seen}"
        )
        assert any("UPDATE async_dpor_test" in op for op in seen), (
            f"UPDATE never reached _report_sql_access; statements seen: {seen}"
        )
