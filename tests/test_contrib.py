"""Dispatch and resource-lifecycle contracts for framework wrappers."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest


class _FakeCursor:
    def __init__(self, execute_raises: bool) -> None:
        self._execute_raises = execute_raises

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def execute(self, sql: str) -> None:
        if self._execute_raises:
            raise RuntimeError(f"backend rejected: {sql}")


class _FakeConnection:
    """Minimal stand-in for a Django connection, tracking close() calls."""

    def __init__(self, *, ensure_raises: bool = False, execute_raises: bool = False) -> None:
        self.close_calls = 0
        self.ensure_calls = 0
        self._ensure_raises = ensure_raises
        self._execute_raises = execute_raises

    def close(self) -> None:
        self.close_calls += 1

    def ensure_connection(self) -> None:
        self.ensure_calls += 1
        if self._ensure_raises:
            raise RuntimeError("could not connect")

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._execute_raises)


class TestDjangoFreshConnectionCleanup:
    """Setup failures must not leak the fresh connection."""

    @pytest.mark.parametrize("failure", ["ensure", "execute"])
    def test_connection_closed_when_setup_raises(self, failure: str) -> None:
        from frontrun.contrib.django._shared import _fresh_connection

        conn = _FakeConnection(ensure_raises=failure == "ensure", execute_raises=failure == "execute")
        connections = {"default": conn}

        with pytest.raises(RuntimeError):  # noqa: PT012
            with _fresh_connection(connections, "default", lock_timeout=5000):
                pass

        assert conn.close_calls == 2


class TestSqlalchemyAsyncLockTimeoutForwarding:
    """async_sqlalchemy_dpor should forward lock_timeout to _explore_async_dpor."""

    def test_lock_timeout_forwarded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        from frontrun.contrib.sqlalchemy._async import async_sqlalchemy_dpor

        explore = AsyncMock()
        monkeypatch.setattr("frontrun.async_dpor._explore_async_dpor", explore)
        result = asyncio.run(
            async_sqlalchemy_dpor(MagicMock(), object, [AsyncMock()], lambda state: True, lock_timeout=500)
        )
        assert result is explore.return_value
        assert explore.await_args.kwargs["lock_timeout"] == 500


class TestSqlalchemySyncExitExceptionInfo:
    """SQLAlchemy sync wrapper should pass exception info to __exit__."""

    @pytest.mark.parametrize("failure", [None, "enter", "setup", "wrapping", "body", "exit"])
    def test_connection_lifetime(self, failure: str | None) -> None:
        from contextvars import ContextVar
        from unittest.mock import MagicMock, PropertyMock

        from frontrun._cooperative import is_sync_suppressed
        from frontrun.contrib.sqlalchemy._shared import wrap_sync_thread

        conn, context, engine = MagicMock(), MagicMock(), MagicMock()
        current: ContextVar[object] = ContextVar("test_connection", default=None)
        error = RuntimeError(failure)
        engine.connect.return_value = context

        def stage(name: str) -> None:
            assert is_sync_suppressed() == (name != "body")
            if name == "body":
                assert current.get() is conn
            if name == "exit":
                assert current.get() is (None if failure in {"setup", "wrapping"} else conn)
            if failure == name:
                raise error

        context.__enter__.side_effect = lambda: (stage("enter"), conn)[1]
        context.__exit__.side_effect = lambda *exc: (stage("exit"), True)[1]
        conn.exec_driver_sql.side_effect = lambda sql: stage("setup")
        if failure == "wrapping":
            type(conn).execute = PropertyMock(side_effect=error)
        wrapped = wrap_sync_thread(engine, current, 5000, lambda state: stage("body"))
        if failure is None:
            wrapped(None)
        else:
            with pytest.raises(RuntimeError) as caught:
                wrapped(None)
            assert caught.value is error

        assert not is_sync_suppressed()
        assert current.get() is None
        if failure == "enter":
            context.__exit__.assert_not_called()
        else:
            context.__exit__.assert_called_once()
            assert context.__exit__.call_args.args[1] is (error if failure in {"setup", "wrapping", "body"} else None)


@pytest.mark.parametrize("async_engine", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_sqlalchemy_setup_suppression(async_engine: bool, fails: bool) -> None:
    from unittest.mock import MagicMock

    from frontrun._cooperative import is_sync_suppressed
    from frontrun.contrib.sqlalchemy._shared import wrap_async_setup, wrap_sync_setup

    def operation(*args: object, **kwargs: object) -> str:
        assert is_sync_suppressed()
        if fails:
            raise RuntimeError("disposal failed")
        return "state"

    engine = MagicMock()
    engine.dispose.side_effect = engine.sync_engine.dispose.side_effect = operation
    wrapper = (wrap_async_setup if async_engine else wrap_sync_setup)(engine, operation)
    if fails:
        with pytest.raises(RuntimeError, match="disposal failed"):
            wrapper()
    else:
        assert wrapper() == "state"
    assert not is_sync_suppressed()


def test_dispatch_threads_or_tasks_selects_correct_impl() -> None:
    from frontrun.contrib._shared import dispatch_threads_or_tasks

    sync_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    async_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def sync_impl(*args: Any, **kwargs: Any) -> str:
        sync_calls.append((args, kwargs))
        return "sync"

    async def async_impl(*args: Any, **kwargs: Any) -> str:
        async_calls.append((args, kwargs))
        return "async"

    assert dispatch_threads_or_tasks(sync_impl, async_impl, setup=object, threads=[lambda _: None]) == "sync"
    assert sync_calls and not async_calls

    result = asyncio.run(
        dispatch_threads_or_tasks(
            sync_impl,
            async_impl,
            setup=object,
            tasks=[lambda _: _noop()],
        )
    )
    assert result == "async"
    assert len(async_calls) == 1


def test_dispatch_threads_or_tasks_requires_exactly_one_mode() -> None:
    from frontrun.contrib._shared import dispatch_threads_or_tasks

    def sync_impl(*args: Any, **kwargs: Any) -> None:
        return None

    async def async_impl(*args: Any, **kwargs: Any) -> None:
        return None

    with pytest.raises(TypeError, match="requires exactly one"):
        dispatch_threads_or_tasks(sync_impl, async_impl, setup=object)

    with pytest.raises(TypeError, match="requires exactly one"):
        dispatch_threads_or_tasks(
            sync_impl,
            async_impl,
            setup=object,
            threads=[lambda _: None],
            tasks=[lambda _: _noop()],
        )


def test_dispatch_workers_auto_detects_sync_and_async_with_count() -> None:
    from frontrun.contrib._shared import dispatch_threads_or_tasks

    sync_calls: list[dict[str, Any]] = []
    async_calls: list[dict[str, Any]] = []

    def sync_impl(*args: Any, **kwargs: Any) -> str:
        sync_calls.append(kwargs)
        return "sync"

    async def async_impl(*args: Any, **kwargs: Any) -> str:
        async_calls.append(kwargs)
        return "async"

    def sync_worker(_s: Any) -> None:
        return None

    async def async_worker(_s: Any) -> None:
        return None

    assert dispatch_threads_or_tasks(sync_impl, async_impl, setup=object, workers=[sync_worker, sync_worker]) == "sync"
    assert sync_calls[-1]["threads"] == [sync_worker, sync_worker]
    assert "workers" not in sync_calls[-1]
    assert "count" not in sync_calls[-1]

    assert dispatch_threads_or_tasks(sync_impl, async_impl, setup=object, workers=sync_worker, count=3) == "sync"
    assert sync_calls[-1]["threads"] == [sync_worker, sync_worker, sync_worker]

    res = asyncio.run(dispatch_threads_or_tasks(sync_impl, async_impl, setup=object, workers=async_worker, count=2))
    assert res == "async"
    assert async_calls[-1]["tasks"] == [async_worker, async_worker]
    assert "workers" not in async_calls[-1]

    res2 = asyncio.run(
        dispatch_threads_or_tasks(sync_impl, async_impl, setup=object, workers=[async_worker, async_worker])
    )
    assert res2 == "async"
    assert async_calls[-1]["tasks"] == [async_worker, async_worker]


def test_dispatch_workers_validation_errors() -> None:
    from frontrun.contrib._shared import dispatch_threads_or_tasks

    def sync_impl(*args: Any, **kwargs: Any) -> None:
        return None

    async def async_impl(*args: Any, **kwargs: Any) -> None:
        return None

    def worker(_s: Any) -> None:
        return None

    with pytest.raises(ValueError, match="count"):
        dispatch_threads_or_tasks(sync_impl, async_impl, setup=object, workers=worker)

    with pytest.raises(ValueError, match="count"):
        dispatch_threads_or_tasks(sync_impl, async_impl, setup=object, threads=[worker], count=2)

    with pytest.raises(TypeError, match="requires exactly one"):
        dispatch_threads_or_tasks(sync_impl, async_impl, setup=object, workers=[worker], threads=[worker])


def test_django_and_sqlalchemy_dpor_accept_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock, MagicMock

    import frontrun.contrib.django as django_mod
    import frontrun.contrib.sqlalchemy as sa_mod

    sync_dj = MagicMock(return_value="dj_sync")
    async_dj = AsyncMock(return_value="dj_async")
    monkeypatch.setattr(django_mod, "_sync_django_dpor", sync_dj)
    monkeypatch.setattr(django_mod, "async_django_dpor", async_dj)

    sync_sa = MagicMock(return_value="sa_sync")
    async_sa = AsyncMock(return_value="sa_async")
    monkeypatch.setattr(sa_mod, "_sync_sqlalchemy_dpor", sync_sa)
    monkeypatch.setattr(sa_mod, "async_sqlalchemy_dpor", async_sa)

    def sync_w(_s: Any) -> None:
        return None

    async def async_w(_s: Any) -> None:
        return None

    assert django_mod.django_dpor(setup=object, workers=sync_w, count=2, invariant=lambda _: True) == "dj_sync"
    assert sync_dj.call_args.kwargs["threads"] == [sync_w, sync_w]

    assert (
        asyncio.run(django_mod.django_dpor(setup=object, workers=async_w, count=2, invariant=lambda _: True))
        == "dj_async"
    )
    assert async_dj.await_args.kwargs["tasks"] == [async_w, async_w]

    eng = MagicMock()
    assert (
        sa_mod.sqlalchemy_dpor(engine=eng, setup=object, workers=sync_w, count=2, invariant=lambda _: True) == "sa_sync"
    )
    assert sync_sa.call_args.kwargs["threads"] == [sync_w, sync_w]

    assert (
        asyncio.run(
            sa_mod.sqlalchemy_dpor(engine=eng, setup=object, workers=async_w, count=2, invariant=lambda _: True)
        )
        == "sa_async"
    )
    assert async_sa.await_args.kwargs["tasks"] == [async_w, async_w]


async def _noop() -> None:
    return None
