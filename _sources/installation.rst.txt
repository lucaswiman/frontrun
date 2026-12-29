Installation
=============

Frontrun requires Python 3.11 or later. Supported free-threaded builds are
Python 3.14t and 3.15t.

.. code-block:: bash

   pip install frontrun

Optional extras
---------------

The ergonomic ``frontrun.explore(execution="process")`` entry point serialises
worker callables and ``setup()`` state with `dill
<https://pypi.org/project/dill/>`_ (and installs ``sqlglot`` for SQL
interception in workers), shipped as the ``process`` extra:

.. code-block:: bash

   pip install "frontrun[process]"

The lower-level ``frontrun.explore_processes()`` entry point uses importable
module targets and JSON-serialisable arguments, so it does not require dill,
but worker bootstrap still installs SQL interception and therefore requires
the ``sql`` extra (``pip install "frontrun[sql]"``, which installs ``sqlglot``)
even for Redis-only targets.

Other optional extras include ``sql`` (``sqlglot`` for semantic SQL conflict
parsing) and ``sql-async`` (``aiosqlite`` for async SQLite support).

CLI Setup
----------

The ``frontrun`` CLI command is installed automatically with the package.
It wraps any command with I/O interception:

.. code-block:: bash

   frontrun pytest -vv tests/            # run pytest with I/O interception
   frontrun python examples/orm_race.py  # run a script with I/O interception

Building the I/O Library from source
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Binary wheels already bundle the native I/O interception library. No Rust
toolchain or separate build step is needed after a normal ``pip install``.
Source distributions build the library during package installation and require
a Rust toolchain (``cargo``) on ``PATH``, with no separate command. (Even if
``maturin`` bootstraps a temporary toolchain via ``puccinialin`` to build
``_dpor``, ``cargo`` must be on ``PATH`` to compile ``crates/io``.)

When installing from a source checkout, build the native ``LD_PRELOAD`` library
for C-level I/O interception (required for opaque database drivers, Redis
clients, etc.):

.. code-block:: bash

   make build-io    # requires Rust toolchain

This compiles ``libfrontrun_io.so`` (Linux) or ``libfrontrun_io.dylib``
(macOS) and copies it into the ``frontrun`` package directory where the
CLI can find it.

.. _pytest-plugin:

Pytest Plugin
-------------

Install ``pytest`` separately with ``pip install pytest`` (and
``pytest-asyncio`` with ``pytest --asyncio-mode=auto`` for ``async def``
tests). Installing frontrun registers a pytest plugin via the ``pytest11`` entry point.
When enabled, the plugin patches ``threading.Lock``, ``threading.RLock``,
``queue.Queue``, and related primitives with cooperative versions before pytest
imports the initial ``conftest.py`` files and test modules.

.. code-block:: bash

   pytest                                      # patch during exploration
   pytest --frontrun-patch-locks               # patch at startup
   frontrun pytest                             # startup patching and C-level I/O
   frontrun pytest --no-frontrun-patch-locks   # scoped patching and C-level I/O

Choosing when to patch locks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With startup patching, DPOR and random exploration skip native lock inspection
during exploration and replay. Use the high-level ``threading`` and ``queue`` APIs.
A lock created or a constructor saved before the plugin runs, for example by
pytest itself or another plugin, falls outside this mode's coverage. Direct
use of ``_thread`` is unsupported.

If your workers use such early ``threading.Lock`` or ``threading.RLock`` instances,
run with plain ``pytest`` or pass ``--no-frontrun-patch-locks``. Frontrun then
patches only during exploration and intercepts native lock calls in traced
Python code. Plain runs emit a once-per-process
:class:`~frontrun.FrontrunEnvironmentWarning` (a ``UserWarning`` subclass,
filterable with ``ignore::frontrun.FrontrunEnvironmentWarning``).

Pre-opcode interception covers common operations on pre-existing native locks
(``with lock:``, ``acquire()``, non-blocking ``acquire(False)`` /
``acquire(blocking=False)``, ``release()``, and ``locked()``). If a
pre-existing native lock is called with a positive ``timeout=`` or with
dynamically computed arguments or a descriptor receiver that cannot be resolved
safely pre-opcode, frontrun fails closed as inconclusive. Run with
``pytest --frontrun-patch-locks`` or ``frontrun pytest``, or create the lock
inside ``setup()`` with ``threading.Lock()`` / ``threading.RLock()`` so it is
cooperative from the start.

AI Coding Agent Skill
---------------------

Frontrun ships an Agent Skill at ``skills/frontrun/SKILL.md``. Install it with
the GitHub CLI (v2.90+):

.. code-block:: bash

   gh skill install lucaswiman/frontrun frontrun
   # Or target a specific agent:
   gh skill install lucaswiman/frontrun frontrun --agent claude-code
   gh skill install lucaswiman/frontrun frontrun --agent codex
   gh skill install lucaswiman/frontrun frontrun --agent antigravity

Without ``gh skill``, copy ``skills/frontrun/SKILL.md`` to
``.claude/skills/frontrun/SKILL.md`` (Claude Code) or
``.agents/skills/frontrun/SKILL.md`` (OpenAI Codex / Antigravity).
