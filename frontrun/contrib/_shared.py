"""Shared helpers for contrib adapter dispatch."""

from __future__ import annotations

from typing import Any

from frontrun.common import _is_async_callable, any_async
from frontrun.explore import _require_awaitable_worker, _resolve_workers


def dispatch_threads_or_tasks(
    sync_impl: Any,
    async_impl: Any,
    /,
    *args: Any,
    api_name: str = "dispatcher",
    **kwargs: Any,
) -> Any:
    """Dispatch to the sync or async contrib implementation.

    Accepts exactly one of ``workers=`` (matching :func:`frontrun.explore`, with
    optional ``count=`` and automatic sync/async detection), ``threads=``
    (sync), or ``tasks=`` (async). The async branch returns the awaitable from
    ``async_impl`` unchanged.
    """
    has_workers = "workers" in kwargs
    has_threads = "threads" in kwargs
    has_tasks = "tasks" in kwargs
    present = int(has_workers) + int(has_threads) + int(has_tasks)
    if present != 1:
        raise TypeError(f"{api_name}() requires exactly one of 'workers', 'threads', or 'tasks'")

    if has_workers:
        workers = kwargs.pop("workers")
        count = kwargs.pop("count", None)
        worker_list = _resolve_workers(workers, count, api_name=api_name)
        if any_async(worker_list):
            workers_async = [w if _is_async_callable(w) else _require_awaitable_worker(w) for w in worker_list]
            return async_impl(*args, tasks=workers_async, **kwargs)
        return sync_impl(*args, threads=worker_list, **kwargs)

    if "count" in kwargs:
        raise ValueError(f"{api_name}(): 'count' can only be used with 'workers', not 'threads' or 'tasks'")
    if has_tasks:
        return async_impl(*args, **kwargs)
    return sync_impl(*args, **kwargs)
