Installation
=============

Frontrun requires Python 3.11 or later. Supported free-threaded builds
are Python 3.14t and 3.15t.

.. code-block:: bash

   pip install frontrun

Optional extras
---------------

* ``pip install "frontrun[sql]"`` adds sqlglot for table and row detection.
* ``pip install "frontrun[sql,sql-async]"`` also installs aiosqlite for
  asynchronous SQLite access.
* ``pip install "frontrun[process]"`` installs both sqlglot and dill for
  :doc:`cross_process`. Both process APIs require sqlglot in each worker.
  Only ``frontrun.explore(execution="process")`` needs dill.
  ``frontrun.explore_processes()`` uses importable targets and JSON arguments.

Install client libraries such as ``redis`` or ``psycopg2`` separately.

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
a Rust toolchain, but no separate command.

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

Install pytest separately with ``pip install pytest``. Frontrun registers its
plugin via the ``pytest11`` entry point. To run ``async def`` tests,
install ``pytest-asyncio`` and use ``pytest --asyncio-mode=auto``.

The plugin patches ``threading.Lock``, ``threading.RLock``, ``queue.Queue``,
and related primitives with cooperative versions **before test collection**.

Patching is **on by default when running under the ``frontrun`` CLI**.
When running plain ``pytest`` without the CLI, patching is off unless
explicitly requested:

.. code-block:: bash

   frontrun pytest                    # cooperative lock patching is active (auto)
   pytest --frontrun-patch-locks      # explicitly enable without CLI
   frontrun pytest --no-frontrun-patch-locks  # disable automatic patching

Plain ``pytest`` skips synchronous thread exploration with DPOR or the
random strategy by default. ``--frontrun-patch-locks`` enables cooperative
locks without the CLI's native I/O interception. Async and cross-process
exploration can run under plain ``pytest``.
