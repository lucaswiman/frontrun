"""Shared file-filtering logic for bytecode tracing.

Both ``bytecode.py`` (random exploration) and ``_dpor_runtime`` (systematic DPOR)
need to distinguish user code from library/stdlib code.  This module
provides a single implementation so the filtering rules stay in sync.

The default behaviour skips stdlib, site-packages, and frontrun internals.
Users can widen the filter to include specific installed packages by
passing ``trace_packages`` patterns to the exploration APIs.  Patterns
use :func:`fnmatch.fnmatch` syntax (e.g. ``"django_*"``) and are matched
against the **module name** derived from the file path.
"""

from __future__ import annotations

import fnmatch
import os
import re
import sys
import threading
from collections.abc import Generator, Sequence
from contextlib import contextmanager

from frontrun._real_threading import lock as real_lock


def _is_skip_sys_path(entry: str) -> bool:
    if not entry:
        return False
    norm = entry.replace("\\", "/")
    return (
        "lib/python" in norm
        or "lib64/python" in norm
        or "site-packages" in norm
        or "/Lib" in norm
        or norm.endswith("/Lib")
    )


def _normalize_dir_prefix(entry: str) -> str:
    return entry if entry.endswith(os.sep) else entry + os.sep


# Directories to never trace into (stdlib, site-packages), pre-sorted longest-first
# with trailing os.sep so prefix checks cannot match sibling directories
# (e.g. ".../site-packages_extra").
_SKIP_DIRS: tuple[str, ...] = tuple(
    sorted({_normalize_dir_prefix(p) for p in sys.path if _is_skip_sys_path(p)}, key=len, reverse=True)
)

_THREADING_FILE = threading.__file__

# Skip the entire frontrun package directory
_FRONTRUN_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep

# Regex matching CPython ABI tag suffixes on C extension filenames,
# e.g. ".cpython-314-x86_64-linux-gnu" before the final ".so"/".pyd".
_CPYTHON_ABI_RE = re.compile(r"\.cpython-\d+[^.]*")


def _dir_prefix_matches(filename: str, skip_dir: str) -> bool:
    """Return True if *filename* is *skip_dir* or a path inside *skip_dir*."""
    if not filename.startswith(skip_dir):
        return False
    return skip_dir.endswith(os.sep) or len(filename) == len(skip_dir) or filename[len(skip_dir)] == os.sep


def _filename_to_module(filename: str) -> str | None:
    """Convert a filename to a dotted module name, or None if not determinable.

    Strips the site-packages prefix and ``.py`` suffix, then converts
    path separators to dots.  Returns ``None`` for non-``.py`` files or
    files outside site-packages.
    """
    # Always select the longest matching skip_dir (even if _SKIP_DIRS is
    # monkeypatched in unsorted order) so a site-packages child beats its
    # parent stdlib directory deterministically.
    best_dir: str | None = None
    for skip_dir in _SKIP_DIRS:
        if _dir_prefix_matches(filename, skip_dir) and (best_dir is None or len(skip_dir) > len(best_dir)):
            best_dir = skip_dir
    if best_dir is None:
        return None
    rel = filename[len(best_dir) :]
    if rel.startswith(os.sep):
        rel = rel[1:]
    if rel.endswith(os.sep + "__init__.py"):
        rel = rel[: -(len(os.sep) + len("__init__.py"))]
    elif rel.endswith(".py"):
        rel = rel[:-3]
    else:
        # C extension: strip ABI tag + final extension
        # e.g. "_sqlite3.cpython-314-x86_64-linux-gnu.so" -> "_sqlite3"
        rel = _CPYTHON_ABI_RE.sub("", rel)
        dot = rel.rfind(".")
        if dot != -1:
            rel = rel[:dot]
    return rel.replace(os.sep, ".")


_GLOB_META_CHARS = frozenset("*?[")


def _expand_trace_pattern(pattern: str) -> list[str]:
    """Translate a ``trace_packages`` entry into regex pattern(s).

    Plain dotted module/package names with no glob metacharacters (``*``,
    ``?``, ``[``) match both the module itself (e.g. ``mylib`` for
    ``mylib/__init__.py``) and all submodules (``mylib.*``), without matching
    unrelated sibling prefixes like ``mylib_other``.  Patterns containing glob
    metacharacters keep exact :func:`fnmatch.fnmatch` semantics.
    """
    if not any(ch in _GLOB_META_CHARS for ch in pattern):
        return [fnmatch.translate(pattern), fnmatch.translate(f"{pattern}.*")]
    return [fnmatch.translate(pattern)]


class TraceFilter:
    """Configurable filter deciding which files should be traced.

    The default filter (``trace_packages=None``) traces only user code:
    files outside stdlib, site-packages, and frontrun internals.

    When ``trace_packages`` is provided, files in site-packages whose
    module names match any of the given entries are **also** traced.
    Plain package or module names without glob metacharacters (e.g.
    ``"mylib"``, ``"django.contrib.sites"``) automatically match both the
    package itself (``__init__.py``) and all submodules (``mylib.*``).
    Patterns containing :func:`fnmatch.fnmatch` metacharacters (``*``, ``?``,
    ``[``) use exact fnmatch syntax (e.g. ``"django_*"``, ``"mylib.*"``).

    Example::

        # Trace user code + mylib (including submodules) + any django_* package
        filt = TraceFilter(trace_packages=["mylib", "django_*"])
        filt.should_trace_file("/path/to/site-packages/mylib/views.py")
        # -> True
    """

    def __init__(self, trace_packages: Sequence[str] | None = None) -> None:
        if trace_packages is not None and len(trace_packages) > 0:
            # Compile patterns to a single regex for fast lookup
            regexes = [regex for p in trace_packages for regex in _expand_trace_pattern(p)]
            combined = "|".join(regexes)
            self._pattern: re.Pattern[str] | None = re.compile(combined)
        else:
            self._pattern = None
        self._cache: dict[str, bool] = {}

    def should_trace_file(self, filename: str) -> bool:
        """Check whether *filename* should be traced."""
        cached = self._cache.get(filename)
        if cached is not None:
            return cached
        result = self._should_trace_file_uncached(filename)
        self._cache[filename] = result
        return result

    def _should_trace_file_uncached(self, filename: str) -> bool:
        if filename == _THREADING_FILE:
            return False
        if filename.startswith("<frozen"):
            return False
        if filename.startswith(_FRONTRUN_DIR):
            return False

        # Check against skip dirs (stdlib / site-packages)
        in_skip_dir = any(_dir_prefix_matches(filename, skip_dir) for skip_dir in _SKIP_DIRS)

        if not in_skip_dir:
            return True  # user code — always trace

        # File is in a skip dir.  Allow it only if it matches a trace_packages pattern.
        if self._pattern is not None:
            module_name = _filename_to_module(filename)
            if module_name is not None and self._pattern.match(module_name):
                return True

        return False


_DEFAULT_FILTER = TraceFilter()

# ---- active filter (process-wide) ----
#
# The filter is a plain module-level global, NOT a threading.local.
# Worker threads spawned by frontrun.explore call
# should_trace_file() from their sys.settrace/sys.monitoring callbacks
# and must see the filter installed by the main thread.  The main thread
# always sets and clears the filter outside the worker-thread window, so
# there is no concurrent mutation.

_active_filter_lock = real_lock()
_active_filter: TraceFilter | None = None
_active_filter_stack: list[tuple[object, TraceFilter]] = []


def set_active_trace_filter(filt: TraceFilter | None) -> None:
    """Set the active trace filter for the entire process.

    Pass ``None`` to reset to the default filter.
    """
    global _active_filter  # noqa: PLW0603
    with _active_filter_lock:
        _active_filter = filt


def get_active_trace_filter() -> TraceFilter:
    """Return the currently active trace filter."""
    if _active_filter_stack:
        return _active_filter_stack[-1][1]
    return _active_filter or _DEFAULT_FILTER


@contextmanager
def trace_filter_scope(trace_packages: Sequence[str] | None) -> Generator[None, None, None]:
    """Temporarily override the process-wide filter without leaking on overlapping exit."""
    if trace_packages is None:
        yield
        return
    token = object()
    filt = TraceFilter(trace_packages)
    with _active_filter_lock:
        _active_filter_stack.append((token, filt))
    try:
        yield
    finally:
        with _active_filter_lock:
            for idx in range(len(_active_filter_stack) - 1, -1, -1):
                if _active_filter_stack[idx][0] is token:
                    _active_filter_stack.pop(idx)
                    break


def should_trace_file(filename: str) -> bool:
    """Check whether a file is user code that should be traced.

    Delegates to the currently active :class:`TraceFilter`.
    """
    return get_active_trace_filter().should_trace_file(filename)


def is_dynamic_code(filename: str) -> bool:
    """Check whether a filename indicates dynamically generated code.

    Returns True for filenames like ``<string>``, ``<generated>``, ``<stdin>``
    that are produced by ``exec()``, ``compile()``, or interactive mode.
    Does NOT match ``<frozen ...>`` (already excluded by ``should_trace_file``).
    """
    return filename.startswith("<")


def _is_cmdline_mode() -> bool:
    """Return True if the program came from ``python -c`` or stdin.

    ``python -c`` leaves ``__main__`` without ``__file__``; a program piped
    via stdin (``python -`` / ``python < script.py``) sets ``__file__`` to
    the pseudo-filename ``"<stdin>"``.
    """
    main = sys.modules.get("__main__")
    if main is None:
        return False
    return not hasattr(main, "__file__") or getattr(main, "__file__", None) == "<stdin>"


def is_cmdline_user_code(filename: str, f_globals: dict[str, object]) -> bool:
    """Check whether *filename* is user code from ``python -c`` or stdin.

    When Python is started with ``-c`` (or the program is piped via stdin /
    typed at the REPL), user-defined functions have ``co_filename ==
    "<string>"`` (``"<stdin>"`` for stdin) and their ``f_globals`` (or
    ``__globals__``) is ``__main__.__dict__``.  This function returns
    ``True`` for exactly that combination, allowing the trace callbacks
    to treat such code as user code rather than library-exec'd code.

    Returns ``False`` for other filenames, for ``<string>``/``<stdin>``
    code whose globals don't belong to ``__main__``, or when the process
    was started as a normal script (``__main__`` has a ``__file__``).
    """
    if filename not in ("<string>", "<stdin>"):
        return False
    if not _is_cmdline_mode():
        return False
    main = sys.modules.get("__main__")
    if main is None:
        return False
    return f_globals is main.__dict__
