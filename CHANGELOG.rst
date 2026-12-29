Changelog
=========

All releases: https://github.com/lucaswiman/frontrun/releases

0.9.0 (2026-12-28)
------------------

* **Zero-config pure-Python threading.** Synchronous DPOR and random thread
  exploration now run directly under plain ``pytest`` and ``python`` instead of
  auto-skipping when launched without the ``frontrun`` CLI. Scoped lock
  patching and pre-opcode interception cover common operations on pre-existing
  ``threading.Lock`` and ``threading.RLock`` objects in traced Python code
  (failing closed as inconclusive on unsupported timed or dynamically
  unresolved native calls) and emit a once-per-process
  ``FrontrunEnvironmentWarning``. Running with ``pytest --frontrun-patch-locks``
  or ``frontrun pytest`` patches primitives before initial ``conftest.py``
  imports and skips native-lock inspection overhead.

* **Behavior change: uniform ``InterleavingResult.exhausted`` boolean.**
  ``InterleavingResult.exhausted`` is now a ``bool`` across thread DPOR, async
  DPOR, random exploration, marker schedule exploration, and cross-process
  execution (replacing ``None`` on thread and async runs). It is ``True`` only
  when an exhaustive strategy (such as DPOR with ``preemption_bound=None``)
  completed without hitting bounds, early stops, timeouts, or schedule
  divergence, and ``False`` otherwise.

* **Typing, PEP 561, and ORM helper ergonomics.** Added ``frontrun/py.typed``
  and ``@overload`` signatures for ``frontrun.explore()`` and the
  ``frontrun.contrib`` ORM helpers. ``django_dpor()`` and
  ``sqlalchemy_dpor()`` now accept ``workers=`` + ``count=`` with automatic
  sync/async detection alongside ``threads=`` and ``tasks=``.

* **First-class Agent Skill packaging.** Added the portable coding-agent skill
  at ``skills/frontrun/SKILL.md`` (installable via
  ``gh skill install lucaswiman/frontrun frontrun`` or natively for Claude
  Code, OpenAI Codex, and Antigravity), keeping a root ``SKILL.md`` symlink for
  compatibility.

* **Three-pass soundness, determinism, and performance hardening.** Extensive
  fixes across the Rust DPOR engine (sleep-set propagation, deferred
  lock-release wakeups, GC finalizer re-entry guards, bounds checks),
  ``LD_PRELOAD`` I/O interception and wire extraction, sync/async cooperative
  primitives and virtual timeouts, SQL/Redis access identity and conservative
  fallbacks, cross-process fail-closed handling, HTML report XSS/leak fixes,
  ``build_backend.py`` artifact resolution, and TLA+ specifications.

* **Production/Stable classifier and documentation refresh.** Upgraded the PyPI
  development status classifier to ``5 - Production/Stable``, refreshed the
  QuickStart and case studies (featuring ``kafka-python`` and
  ``python-socketio``), renamed ``search.rst`` to ``search_strategies.rst`` to
  avoid Sphinx overwriting the guide, fixed API reference rendering, added
  docs SEO/sitemap and manual version-deploy improvements, and tightened
  examples to distinguish inconclusive runs from counterexamples.

0.8.0 (2026-11-25)
------------------

* **Python 3.15 support.** Standard Python 3.15 and free-threaded 3.15t join
  the test, CI, and wheel matrices. Generator-expression races are no longer
  missed, shared-access tracking follows 3.15's updated constant, iterator,
  and await bytecode, and cross-process worker serialization preserves nested
  code and exception metadata so replay stays deterministic.

* **Breaking: drop Python 3.10 and 3.13t.** Python 3.10 has reached end of
  life; frontrun now requires Python 3.11 or later, and the opcode observer no
  longer models 3.10-only bytecode. The PyO3 upgrade needed for 3.15 also
  removes free-threaded 3.13t; supported free-threaded builds are 3.14t and
  3.15t. Ordinary (GIL) Python 3.13 remains supported.

* **DPOR lock-order false pass fixed.** Sync events (lock acquires, releases,
  trylock attempts, event wakes) were attributed to the step *after* the one
  they physically ran in, so DPOR counted the reversed acquisition order of two
  critical sections on the same lock as explored while replaying the original
  order. ``with lock: x = 1`` racing ``with lock: x = 2`` could be certified
  as ``x == 2``. Lock events now land on their own step, the reversed order is
  physically executed, and the Mazurkiewicz trace-count oracle now asserts that
  explored executions are distinct, not just correctly counted. Missed
  repeated and nested lock orders, bounded race reversals, and notified
  condition waiters are fixed alongside.

* **SQLite database write lock.** SQLite's database-level write lock is
  modelled as a scheduler row lock: writers acquire it before row locks and
  release it at transaction boundaries, including commits in Python's PEP 249
  mode.

* **Virtual-clock exactness.** Explored clocks now cover the timeout-first and
  release-first outcomes when a timed lock waiter races a runnable holder or
  an event wait races a satisfying wake, preserve DPOR wakeup-tree guidance,
  omit physically empty clock-actor steps from replay schedules, and keep
  cooperative lock release/probe ordering deterministic on free-threaded
  Python. Async patch ownership, foreign-loop isolation, and free-threaded
  engine serialization are also hardened. Timed-out trylock loops exit.

* **Cross-process honesty and liveness.** Startup searches with no completed
  execution now return an inconclusive ``CrossProcessResult.ok = None``;
  total-timeout truncation is explicit, and lock redirects with inexact replay
  schedules are inconclusive. HELLO/frame budgets, relay watchdog
  classification, row-lock release ordering, and DPOR bound validation are
  corrected without relaxing exploration-count assertions.

* **SQL and Redis lifecycle fixes.** SQL trace contexts and database identities
  are evicted safely, async connection commit/rollback/close methods retain
  their driver contracts, and SQLAlchemy async pools terminate without
  ``MissingGreenlet`` or detached-pool growth. PostgreSQL lock-timeout setup
  now works with both psycopg2 and psycopg 3. Redis ``MIGRATE`` now handles
  Unix-socket destinations, credentials, and ``COPY`` access modes precisely.

* **Replay, marker, and packaging cleanup.** Replay anchors no longer depend on
  address-bearing dict-key representations, high-level zero-step marker runs
  fail closed, the native I/O interception library is built when installing
  from sdist, and deferred documentation/packaging drift from the 0.7.0 audit
  is resolved.

0.7.0 (2026-07-14)
------------------

* **Breaking: tri-state verdicts.** ``InterleavingResult.property_holds`` is now
  ``bool | None`` — ``True`` is a pass *certificate*, ``False`` always implies a
  counterexample, and ``None`` means *inconclusive* (cause in the new
  ``inconclusive_reason`` field). ``assert_holds()`` raises on both non-pass
  verdicts, with ``frontrun.InconclusiveExploration`` for ``None``; opt in with
  ``assert_holds(allow_inconclusive=True)``. Runs that used to report a vacuous
  pass or a counterexample-less ``False`` (timeouts, ``max_ops`` exhaustion) now
  return ``None``; code checking ``property_holds is False`` for truncation must
  switch to ``is None``.

* **Cross-process exploration.** ``frontrun.explore(execution="process")`` runs
  each worker in its own Python process contending on shared SQL/Redis state,
  reusing the thread-mode ``setup`` / ``workers`` / ``invariant`` shape (workers
  serialised with dill; install the ``process`` extra). Supports ``count=`` and
  ``reuse_workers=True``, reports truncation honestly via
  ``CrossProcessResult.exhausted``, and exports structured results
  (``frontrun.CrossProcessResult`` with a ``failures`` list). See
  :doc:`cross_process`.

* **Virtual clock.** ``frontrun.explore(clock="virtual"|"explored")`` explores
  timeout, retry, and TTL races with zero wall time across sync and async DPOR
  and random strategies — covering cooperative timed waits, async ``wait_for`` /
  ``timeout``, and ``datetime`` values — with ``clock="explored"`` making timer
  firings schedulable. A virtual-vs-real-clock differential oracle guards it. See
  :doc:`virtual_clock`.

* **A large assortment of bugfixes too numerous to name.** Broad proof-integrity
  hardening (fail closed on timeouts, ``max_ops`` truncation, deferred worker
  bodies, and unaudited SQL/Redis access identity, which now defaults to
  conservative global writes), replay of deadlock- and timeout-shaped
  counterexamples, DPOR correctness fixes (write-then-read-back races, async
  lock/queue/condition wakeups), and stricter validation — ``explore()`` now
  rejects options the chosen strategy would ignore and diagnoses mixed
  sync/async worker lists instead of failing opaquely.

0.6.0 (2026-06-30)
------------------

**Removals.** The deprecation shims announced in 0.5 have been deleted.
There is now exactly one public entry point for interleaving exploration —
``frontrun.explore()`` — plus the renamed bytecode helpers
``frontrun.explore_random`` / ``frontrun.explore_async_random``.

Removed (previously deprecated in 0.5):

* ``frontrun.explore_dpor`` and ``frontrun.dpor.explore_dpor`` — use
  ``frontrun.explore(...)`` (strategy ``"dpor"`` is the default).
* ``frontrun.explore_async_dpor`` and
  ``frontrun.async_dpor.explore_async_dpor`` — use ``frontrun.explore(...)``
  with async ``workers=`` (the dispatcher detects coroutine functions
  automatically).
* ``frontrun.explore_interleavings`` (sync, from package or
  ``frontrun.bytecode``) — use ``frontrun.explore_random(...)`` or
  ``frontrun.explore(..., strategy="random")``.
* ``frontrun.explore_async_interleavings`` (and
  ``frontrun.async_shuffler.explore_interleavings``) — use
  ``frontrun.explore_async_random(...)`` or ``frontrun.explore(...,
  strategy="random")`` with async workers.
* ``TraceExecutor.run(name, fn)`` positional form — use the dict form
  ``executor.run({"name": fn, ...}, timeout=...)``. The dict form starts
  every thread and waits for completion in one call, so the matching
  ``executor.wait(timeout=...)`` is no longer needed.
* ``detect_redis=True`` on the async DPOR public surface — superseded by
  ``detect_io=True``, which now activates Redis key-level patching in
  both sync and async DPOR.

Also removed: the ``frontrun.common.DEPRECATION_MESSAGES`` registry and
the ``frontrun.common.deprecate()`` helper that backed the 0.5 shims.

Migration guide
~~~~~~~~~~~~~~~

Every replacement is a one-line edit. ``threads=`` becomes ``workers=``
when moving to ``frontrun.explore``; the helper aliases keep their
original ``threads=`` / ``tasks=`` parameter names.

Sync DPOR::

    # Before
    from frontrun.dpor import explore_dpor
    result = explore_dpor(setup=Counter, threads=[Counter.increment, Counter.increment], invariant=inv)

    # After
    import frontrun
    result = frontrun.explore(setup=Counter, workers=[Counter.increment, Counter.increment], invariant=inv)
    # ...or, with the count shorthand:
    result = frontrun.explore(setup=Counter, workers=Counter.increment, count=2, invariant=inv)

Async DPOR (with Redis I/O detection)::

    # Before
    from frontrun.async_dpor import explore_async_dpor
    result = await explore_async_dpor(setup=make_state, tasks=[worker, worker], invariant=inv, detect_redis=True)

    # After
    import frontrun
    result = await frontrun.explore(setup=make_state, workers=[worker, worker], invariant=inv, detect_io=True)

Sync random/bytecode exploration::

    # Before
    from frontrun.bytecode import explore_interleavings
    result = explore_interleavings(setup=Counter, threads=[Counter.increment, Counter.increment], invariant=inv)

    # After (option A — preferred, single import)
    import frontrun
    result = frontrun.explore_random(setup=Counter, threads=[Counter.increment, Counter.increment], invariant=inv)
    # (option B — uniform entry point)
    result = frontrun.explore(setup=Counter, workers=[Counter.increment, Counter.increment], invariant=inv, strategy="random")

Async random/shuffler exploration::

    # Before
    from frontrun.async_shuffler import explore_interleavings
    result = await explore_interleavings(setup=make_state, tasks=[worker, worker], invariant=inv)

    # After
    import frontrun
    result = await frontrun.explore_async_random(setup=make_state, tasks=[worker, worker], invariant=inv)

``TraceExecutor`` (sync trace-marker schedule)::

    # Before
    executor = TraceExecutor(schedule)
    executor.run("thread1", worker1)
    executor.run("thread2", worker2)
    executor.wait(timeout=5.0)

    # After
    executor = TraceExecutor(schedule)
    executor.run({"thread1": worker1, "thread2": worker2}, timeout=5.0)

Agent upgrade prompt
~~~~~~~~~~~~~~~~~~~~

Copy-paste the block below to a coding agent (Claude Code, Cursor,
Copilot, etc.) and point it at your repo to perform the migration
mechanically. It assumes Python and is written so the agent does not
need any other context.

.. code-block:: text

    You are migrating a Python project that uses `frontrun` from 0.5 to 0.6.
    In 0.6 the deprecated APIs from 0.5 were removed. Update every call site
    so the project keeps working on 0.6. Make the smallest possible change at
    each site.

    Apply these textual rewrites in order (each rewrite covers imports + the
    call sites that follow). Pay attention to keyword names — `threads=` only
    becomes `workers=` when migrating to `frontrun.explore`; the
    `explore_random` / `explore_async_random` aliases keep `threads=` / `tasks=`.

    1. Sync DPOR:
         - Replace `from frontrun.dpor import explore_dpor` (and `from frontrun
           import explore_dpor`) with `import frontrun`.
         - Rewrite `explore_dpor(setup=..., threads=[a, b], invariant=..., **kw)`
           to `frontrun.explore(setup=..., workers=[a, b], invariant=..., **kw)`.
           Strategy defaults to "dpor"; do NOT add `strategy="dpor"` unless the
           call site also passes some other strategy in a sibling branch.
         - If the threads list is `[fn, fn, ..., fn]` of length N, prefer
           `workers=fn, count=N` for clarity.

    2. Async DPOR:
         - Replace `from frontrun.async_dpor import explore_async_dpor` with
           `import frontrun`.
         - Rewrite `await explore_async_dpor(setup=..., tasks=[a, b],
           invariant=..., detect_sql=True, detect_redis=True, **kw)` to
           `await frontrun.explore(setup=..., workers=[a, b], invariant=...,
           detect_io=True, **kw)`. The new `detect_io=True` covers both SQL
           and Redis patching in async DPOR.
         - If the original call only set `detect_sql=True` (no Redis), keep
           `detect_sql=True` and do NOT add `detect_io=True`.
         - If the original call only set `detect_redis=True`, replace it with
           `detect_io=True`.

    3. Sync random / bytecode:
         - Replace `from frontrun.bytecode import explore_interleavings` (and
           `from frontrun import explore_interleavings` when used with
           `threads=`) with `import frontrun`.
         - Rename `explore_interleavings(...)` calls to
           `frontrun.explore_random(...)`. Keep the `threads=` keyword as-is.

    4. Async random / shuffler:
         - Replace `from frontrun.async_shuffler import explore_interleavings`
           and `from frontrun import explore_async_interleavings` with
           `import frontrun`.
         - Rename `explore_interleavings(...)` / `explore_async_interleavings(...)`
           calls to `frontrun.explore_async_random(...)`. Keep `tasks=` as-is.

    5. `frontrun import explore_interleavings` ambiguous dispatcher:
         - Inspect the call. If the kwarg is `threads=`, use rule 3 (sync).
           If the kwarg is `tasks=`, use rule 4 (async).

    6. `TraceExecutor` legacy form:
         - Replace consecutive `executor.run("name1", fn1)` /
           `executor.run("name2", fn2)` / ... / `executor.wait(timeout=T)`
           with a single `executor.run({"name1": fn1, "name2": fn2, ...},
           timeout=T)`.
         - If a single `executor.run("name", fn)` is followed later by
           `executor.wait()`, collapse to `executor.run({"name": fn})` (no
           timeout) or `executor.run({"name": fn}, timeout=T)` if a timeout
           was passed.
         - The new `run()` no longer accepts a positional `name` + `fn`;
           there is no separate `wait()` step.

    7. Documentation/comments referring to the removed names should be
       updated to mention the canonical replacement (e.g. `frontrun.explore`).
       Do NOT leave parenthetical "(formerly explore_dpor)" notes — write
       the docs as if the new API has always been the only one.

    Finally, run the project's test suite and fix anything that imports
    the removed names indirectly (e.g. modules that re-exported them).
    Confirm `python -c "import frontrun; frontrun.explore; frontrun.explore_random;
    frontrun.explore_async_random"` succeeds before considering the migration done.

0.5.0 (2026-06-29)
-----------------

**Public API refresh.** Several of the library's public entry points have
been unified or renamed for ergonomics. The old names keep working in
this release but emit ``DeprecationWarning``; they are scheduled for
removal in **0.6** (deprecation lands in 0.5, removal in the next minor).

New API:

* ``frontrun.explore(setup, workers, invariant, ..., strategy="dpor"|"random")``
  — single entry point that dispatches to sync or async, DPOR or
  bytecode exploration, based on the workers and ``strategy`` kwarg.
  Replaces the four-function matrix (``explore_dpor`` /
  ``explore_async_dpor`` / ``explore_interleavings`` /
  ``explore_async_interleavings``).
* **Worker-count shorthand** — pass a single callable plus
  ``count=N`` instead of repeating it: ``workers=Counter.increment,
  count=2``.
* ``frontrun.explore_random`` / ``frontrun.explore_async_random`` —
  canonical names for random bytecode exploration. Replace
  ``explore_interleavings`` / ``explore_async_interleavings``.
* ``InterleavingResult.assert_holds(msg_prefix="")`` — convenience
  method that raises ``AssertionError`` with the full race
  explanation if the invariant failed. Prefer this over
  ``assert result.property_holds, result.explanation``.
* ``TraceExecutor.run({"name": fn, ...}, timeout=...)`` — sync API
  now accepts the dict form that async has always supported; starts
  all threads and waits for them in one call. Replaces the
  ``run(name, fn)`` + ``wait(timeout=...)`` pair.
* **Invariants may now raise** ``AssertionError`` — all four
  exploration entry points catch it and fold the assertion message
  into ``result.explanation``, so invariants can be written as natural
  ``assert`` statements with pytest-style messages.
* **Async ``detect_io=True`` now covers Redis** — the old async-only
  ``detect_redis=True`` kwarg is deprecated; ``detect_io=True`` in
  async DPOR now enables Redis key-level patching the same way sync
  DPOR already did.

Deprecated (planned removal in 0.6):

* ``explore_dpor`` and ``explore_async_dpor`` — use
  ``explore(..., strategy="dpor")`` (the default).
* ``explore_interleavings`` and ``explore_async_interleavings`` — use
  ``explore_random`` / ``explore_async_random`` or
  ``explore(..., strategy="random")``.
* ``TraceExecutor.run(name, fn)`` individual-call form — use the dict
  form.
* ``detect_redis=True`` in async DPOR — use ``detect_io=True``.

Internal cleanup:

* Fixed three pre-existing ``reportDeprecated`` pyright errors so
  ``make check`` passes cleanly: drop the deprecated
  ``show_caches=False`` argument to ``dis.get_instructions`` in
  ``_opcode_observer`` and ``_trace_format``; swap ``Iterator`` for
  ``Generator`` on a ``@contextmanager``-decorated function in
  ``_real_threading``.

0.4.1 (2026-04-01)
------------------

* Misc bug fixes

0.4.0 (2026-03-28)
------------------

* **Search strategies for DPOR** — ``explore_dpor()`` accepts a new ``search``
  parameter (``SearchStrategy`` enum) to control the order in which wakeup tree
  branches are explored.  All strategies visit the same set of Mazurkiewicz
  trace equivalence classes; only the exploration order differs.  Non-DFS
  strategies can find bugs 30–35% faster with ``stop_on_first=True``.

  - **DFS** — classic min-thread-ID depth-first search (default, optimal for
    exhaustive runs)
  - **Bit-reversal** — van der Corput low-discrepancy sequence for maximal
    early spread across conflict points
  - **Round-robin** — cycles through available threads in rotating order
  - **Stride** — coprime-stride permutation for orderly exploration
  - **Conflict-first** — reverse DFS (max thread ID first), preferring threads
    added by race reversals
* **Marker-level exhaustive exploration** — new ``explore_marker_interleavings()``, ``all_marker_schedules()``, and ``marker_schedule_strategy()`` provide completeness guarantees at trace-marker granularity.
* Fixed multiple DPOR correctness bugs: ``BoundedSemaphore.release()`` missing ``_report()``, ``Condition.notify(1)`` waking all waiters instead of one, false deadlock detection in async DPOR, lock over-exploration, and ``record_access()`` unconditionally upgrading ``AccessKind`` to ``Write``.
* Fixed SQL parsing of quoted schema-qualified table names and Redis blocking-pop classification and reproduction issues.

0.3.0 (2026-03-23)
-------------------

* **Interactive HTML report** — ``--frontrun-report=path.html`` pytest flag
  generates a self-contained HTML file visualising the full DPOR exploration:
  SVG timelines, clickable switch points, side-by-side race views with source
  context and values, keyboard/swipe navigation.

* **``track_dunder_dict_accesses`` parameter** — ``explore_dpor()`` no longer
  reports ``obj.__dict__`` accesses by default.  The duplicate conflict points
  doubled wakeup tree insertions for every attribute race with negligible
  benefit (only catches the rare ``self.x`` vs ``self.__dict__['x']`` cross-path).
  Pass ``track_dunder_dict_accesses=True`` to restore the old behaviour.

* **Improved Free-threading support** — There were some bugs on freethreaded python
  (3.14t) which lead to an explosion of spurious conflict points, where the scheduler
  was depending on GIL-synchronization to avoid writing an incorrect conflict index.

* **Missed traces** — Fixed bug where all traces had to start with the first thread as the first operation.
  All distinct Mazurkiewicz traces should now be explored.


0.2.0 (2026-03-20)
-------------------

**Redis and SQL conflict detection**

DPOR now understands Redis and SQL.  Instead of treating all traffic to the same
``host:port`` as a single conflict point, frontrun intercepts execute methods
on the db drivers in common sql and redis clients. This means that DPOR can
analyze whether two SQL queries can conflict (e.g. read or update the same row)
and not explore all interleavings of independent SQL queries.

This means that Frontrun can detect complex race conditions involving interactions
between threading primitives, sql databases and redis while keeping the exploration
space manageably small.

**Async DPOR**

DPOR now automatically treats await points in coroutines as possible conficts,
using tracing/io interception/sql+redis parsing to identify which interleavings
of awaits might could lead to resource conflicts and race conditions.

**Many bugfixes**

A large number of bugfixes from having Claude run frontrun against dozens of open
source libraries. DPOR should now be more accurate about identifying conflict
points and succeed in identifying more complex races.

**Optimal DPOR**

Switched DPOR backend to use wakeup trees and source sets, meaning that each equivalence class of trace should be explored exactly once.

0.1.0 (2026-02-27)
-------------------

**DPOR (Dynamic Partial Order Reduction)**

Systematic interleaving exploration via a Rust engine (``frontrun._dpor``,
built with PyO3/maturin).  Unlike the bytecode explorer which samples random
schedules, DPOR guarantees that every meaningfully distinct interleaving is
tried exactly once.  Shared-memory conflicts are detected automatically at the
bytecode level using a shadow stack; vector clocks prune redundant orderings.

**Automatic I/O detection**

Both the bytecode explorer and DPOR now detect socket and file I/O
automatically (``detect_io=True`` by default).  When two threads touch the same
network endpoint or file path the scheduler treats the operations as
conflicting and explores their reorderings.

**C-level I/O interception**

A new ``frontrun`` CLI wraps any command with an ``LD_PRELOAD`` library
(``libfrontrun_io.so``, built from ``crates/io/``) that intercepts libc I/O
functions (``connect``, ``send``, ``recv``, ``read``, ``write``, etc.).  This
covers opaque C extensions such as database drivers, Redis clients, and HTTP
libraries.

**Interpretable error messages**

When a race condition is found, ``result.explanation`` now contains a
human-readable trace showing interleaved source lines, the conflict pattern
(lost update, write–write, etc.), and reproduction statistics.

**LD_PRELOAD events wired into DPOR**

When run under the ``frontrun`` CLI with ``detect_io=True`` (the default),
``explore_dpor()`` now consumes C-level I/O events from the ``LD_PRELOAD``
library via ``IOEventDispatcher`` → ``_PreloadBridge``.  This means DPOR
detects races involving opaque C extensions (e.g. psycopg2/libpq calling
libc ``send()``/``recv()`` directly) that previously went unnoticed.

**Improved DPOR race detection**

- Global variable and module-level attribute accesses are now tracked as
  shared-memory conflicts.
- C-level container mutations (``list.append``, ``dict.__setitem__``, etc.)
  detected via ``sys.setprofile``.
- Closure variable (``LOAD_DEREF`` / ``STORE_DEREF``) accesses tracked.
- Builtin function calls that mutate containers (e.g. ``sorted()``,
  ``list()``) treated as reads on their arguments.
- Container iteration (``GET_ITER`` / ``FOR_ITER``) tracked as reads.
- Known limitation: C-level iteration interleaving (e.g.
  ``list(od.keys())`` vs ``OrderedDict.move_to_end()``, or ``itertools``
  combinators racing with mutations) is undetectable at the opcode level.
  See ``PEP-703-REPORT.md``.

**Other changes**

- Cooperative threading primitives (``Lock``, ``RLock``, ``Semaphore``,
  ``Event``, ``Condition``, ``Queue``, etc.) extracted to a shared module so
  both the bytecode explorer and DPOR use the same wrappers.
- Deadlock detection via wait-for graph cycle detection.
- ``--frontrun-patch-locks`` pytest plugin for early cooperative patching;
  tests that need the frontrun environment are auto-skipped when it is absent.
- Free-threaded Python (3.13t, 3.14t) support, including a fix for a PyO3
  "Already borrowed" panic and intermittent hangs in cooperative lock
  patching on 3.14t.
- Multi-version test matrix: Python 3.10, 3.14, 3.14t.
- ``DporResult`` merged into ``InterleavingResult``; all three ``explore_*``
  functions return the same type.
- Improved ``_dpor`` import error with build instructions.

0.0.2 (2026-02-17)
-------------------

Rename library from interlace to frontrun.

0.0.1 (2026-02-17)
-------------------

Initial release (as "interlace").  Includes trace markers, bytecode
exploration, and async variants.
