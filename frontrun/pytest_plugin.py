"""Pytest plugin for frontrun concurrency testing.

Register via the ``pytest11`` entry point.  Two key behaviors:

1. **Cooperative lock patching** — replaces ``threading.Lock``,
   ``queue.Queue``, etc. with cooperative versions that yield scheduler
   turns instead of blocking in C. This happens before pytest imports
   initial conftest files. In this mode workers skip native lock inspection.

   Patching is **on by default only when running under the ``frontrun``
   CLI** (i.e. ``FRONTRUN_ACTIVE=1``).  When running plain ``pytest``
   without the CLI wrapper, patching is **off** unless explicitly
   requested with ``--frontrun-patch-locks``.

2. **Compatibility warning** — ``frontrun.explore`` and
   ``frontrun.explore_random`` work directly under plain ``pytest`` via
   scoped stdlib method patching and opcode-level interception of raw C
   locks, emitting a once-per-process :class:`~frontrun.FrontrunEnvironmentWarning`
   (a ``UserWarning`` subclass) recommending ``pytest --frontrun-patch-locks``
   or ``frontrun pytest`` for early patching and C-level I/O.
   Patching remains **off** by default under plain ``pytest`` so unrelated
   tests are never affected.

Usage::

    # Zero-config for pure-Python threading tests
    pytest -vv tests/

    # Patch before importing conftest files and tests (no LD_PRELOAD)
    pytest --frontrun-patch-locks

    # Also enable C-level I/O interception (LD_PRELOAD)
    frontrun pytest -vv tests/
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("frontrun", "Frontrun concurrency testing")
    group.addoption(
        "--frontrun-patch-locks",
        action="store_true",
        default=False,
        help="Enable cooperative lock patching (auto-enabled under `frontrun` CLI).",
    )
    group.addoption(
        "--no-frontrun-patch-locks",
        action="store_true",
        default=False,
        help="Disable cooperative lock patching even when running under `frontrun` CLI.",
    )
    group.addoption(
        "--frontrun-report",
        default=None,
        metavar="PATH",
        help="Generate interactive HTML report of DPOR exploration at PATH.",
    )


def _should_patch(enable: bool, disable: bool) -> bool:
    from frontrun.cli import is_active

    return not disable and (enable or is_active())


_PATCHED_ATTR = "_frontrun_patched"


def pytest_load_initial_conftests(early_config: pytest.Config) -> None:
    # Pytest's own implementation runs trylast. getoption() still has
    # defaults here, but the early parse includes addopts and plugin flags.
    options = early_config.known_args_namespace
    if _should_patch(options.frontrun_patch_locks, options.no_frontrun_patch_locks):
        _patch(early_config)
        # A failing conftest can abort startup before pytest_unconfigure.
        early_config.add_cleanup(lambda: _unpatch(early_config))


def pytest_configure(config: pytest.Config) -> None:
    # Set up report path if requested
    report_path = config.getoption("--frontrun-report", default=None)
    if report_path:
        import frontrun._report

        frontrun._report._global_report_path = report_path

    # A plugin registered after the initial conftests misses the early hook.
    if not getattr(config, _PATCHED_ATTR, False) and _should_patch(
        bool(config.getoption("--frontrun-patch-locks", default=False)),
        bool(config.getoption("--no-frontrun-patch-locks", default=False)),
    ):
        _patch(config)


def _patch(config: pytest.Config) -> None:
    # Warm SQL parsers BEFORE patching locks.  sqlglot.dialects uses a
    # module-level _import_lock = threading.RLock() for lazy dialect loading.
    # If patch_locks() runs first, that lock becomes a CooperativeRLock which
    # can deadlock during counterexample reproduction (no scheduler context).
    from frontrun._sql_cursor import _warm_sql_parsers

    _warm_sql_parsers()

    # Warm multiprocessing's resource_tracker BEFORE patching locks, for the
    # same reason as sqlglot above: its module-level ``threading.Lock()`` is
    # created on first import, and ``frontrun.explore(execution="process")``
    # would otherwise trigger that import while locks are patched — turning it
    # into a CooperativeLock that fails when acquired at interpreter shutdown
    # (no scheduler context, meta_path gone).
    import multiprocessing.resource_tracker  # noqa: F401

    from frontrun._cooperative import patch_locks

    patch_locks()
    # Record that we patched, so pytest_unconfigure can unpatch even if
    # the environment changes during the test session (e.g. a test clears
    # FRONTRUN_ACTIVE).
    setattr(config, _PATCHED_ATTR, True)


def pytest_unconfigure(config: pytest.Config) -> None:
    # Clear report path only if _report was already loaded
    if "frontrun._report" in sys.modules:
        import frontrun._report

        frontrun._report._global_report_path = None

    _unpatch(config)


def _unpatch(config: pytest.Config) -> None:
    if not getattr(config, _PATCHED_ATTR, False):
        return

    from frontrun._cooperative import unpatch_locks

    unpatch_locks()
    setattr(config, _PATCHED_ATTR, False)
