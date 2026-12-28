Installation
=============

Frontrun requires Python 3.11 or later.

.. code-block:: bash

   pip install frontrun

Optional extras
---------------

The ergonomic ``frontrun.explore(execution="process")`` entry point serialises
worker callables and ``setup()`` state with `dill
<https://pypi.org/project/dill/>`_, shipped as the ``process`` extra:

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

Pytest Plugin
--------------

Installing frontrun registers a pytest plugin via the ``pytest11`` entry point.
The plugin patches ``threading.Lock``, ``threading.RLock``, ``queue.Queue``,
and related primitives with cooperative versions **before test collection**.

Patching is **on by default when running under the ``frontrun`` CLI**.
When running plain ``pytest`` without the CLI, patching is off unless
explicitly requested:

.. code-block:: bash

   frontrun pytest                    # cooperative lock patching is active (auto)
   pytest --frontrun-patch-locks      # explicitly enable without CLI
   pytest --no-frontrun-patch-locks   # explicitly disable even under CLI

Tests that use ``frontrun.explore()`` or ``frontrun.explore_random()`` will be
automatically skipped when run without the frontrun CLI, preventing
confusing failures when the environment isn't properly set up.
