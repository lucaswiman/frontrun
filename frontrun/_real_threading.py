"""Saved references to real threading/queue primitives.

This module captures the original factories at import time, before
``_cooperative.patch_locks()`` monkey-patches the ``threading`` and
``queue`` modules.  Any module that needs a *real* (non-cooperative)
lock — including ``_deadlock.py`` and ``_cooperative.py`` — should
import from here.

This file is a leaf module with no ``frontrun`` imports, so it can
never participate in circular-import chains.
"""

import contextlib
import queue
import threading
from collections.abc import Generator
from typing import Any, cast

# Names are lowercase to match the existing internal API (``real_lock``,
# ``real_rlock``, …) and to avoid N813 lint violations when re-exported
# from ``_cooperative.py``.
lock = threading.Lock
rlock = threading.RLock
semaphore = threading.Semaphore
bounded_semaphore = threading.BoundedSemaphore
event = threading.Event
condition = threading.Condition
queue_ = queue.Queue
lifo_queue = queue.LifoQueue
priority_queue = queue.PriorityQueue

_bypass_tls = threading.local()


def is_bypassing_cooperative_primitives() -> bool:
    """Return True if the current thread is constructing internal real primitives."""
    return bool(getattr(_bypass_tls, "depth", 0))


@contextlib.contextmanager
def _with_real_threading_primitives() -> Generator[None]:
    """Thread-locally bypass cooperative threading wrappers while building real primitives.

    Unlike mutating ``threading.Lock``/``Event`` process-wide, a thread-local
    flag never leaks real locks to concurrent threads (critical on free-threaded
    builds like 3.14t/3.15t) and needs no global factory lock.
    """
    prev = getattr(_bypass_tls, "depth", 0)
    _bypass_tls.depth = prev + 1
    try:
        yield
    finally:
        _bypass_tls.depth = prev


def make_event() -> threading.Event:
    with _with_real_threading_primitives():
        return event()


def make_queue(maxsize: int = 0) -> queue.Queue[Any]:
    with _with_real_threading_primitives():
        return cast(queue.Queue[Any], queue_(maxsize))


def make_lifo_queue(maxsize: int = 0) -> queue.LifoQueue[Any]:
    with _with_real_threading_primitives():
        return cast(queue.LifoQueue[Any], lifo_queue(maxsize))


def make_priority_queue(maxsize: int = 0) -> queue.PriorityQueue[Any]:
    with _with_real_threading_primitives():
        return cast(queue.PriorityQueue[Any], priority_queue(maxsize))
