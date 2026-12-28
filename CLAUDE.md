# CLAUDE.md

> `AGENTS.md` and `GEMINI.md` are symlinks to this file — edits here apply to all three.

Deterministic concurrency testing library. Four exploration approaches:

- **Trace markers** — `# frontrun: name` comments + line-level `sys.settrace` (`frontrun/trace_markers.py`, async: `async_trace_markers.py`)
- **Marker schedule exploration** — exhaustive interleaving at the marker level (also in `trace_markers.py`)
- **Random bytecode exploration** — opcode-level fuzzing with Hypothesis (`frontrun/bytecode.py`, async: `async_shuffler.py`)
- **Systematic DPOR** — Rust engine, vector clocks, wakeup tree (sync: `frontrun/_dpor_runtime/` subpackage; async: `frontrun/async_dpor.py`, still a single ~1.8 kLOC module). Pure helpers shared by both live in `frontrun/_dpor_core/` (`clock_actor.py`, `clock_port.py`, `concurrency.py`, `engine.py`, `failures.py`, `invariants.py`, `row_locks.py`, `scheduling.py`, `utils.py`, `worker.py`) — in-progress unification layer.

Unified entry point is `frontrun.explore(strategy=...)`, which dispatches through the `Strategy` / `AsyncStrategy` Protocol registries in `frontrun/_strategy.py`. C-level I/O interception is handled by the `LD_PRELOAD` library in `crates/io/`.

## Design goals & scope

frontrun is a **white-box** concurrency tester: it runs *your* code and controls its scheduling from the inside. The deliverable is a **constructive proof** — a deterministic, replayable, DPOR-minimized schedule that says "run these operations in this exact order and the invariant fails." That's the whole value: it distinguishes a real logic bug from a flaky timeout, and hands you the canonical minimal interleaving that causes it. Anything that weakens *determinism*, *replayability*, or *exactness of the counterexample* is working against the core.

The anchoring use case is the **Python free-threading (no-GIL) transition**: once threads run truly concurrently, races the GIL used to hide become real, and frontrun exists to enumerate thread interleavings and prove a specific one is buggy. Cross-process / SQL / Redis exploration is a deliberate extension of the same white-box model to contention on shared *rows* rather than shared *memory* — workers are still instrumented from the inside (they import frontrun's patching), which is what preserves semantic access identity and step-completion.

**Explicitly out of scope:** scheduling *unmodified / non-Python* workers via wire-level interception (the removed `LD_PRELOAD` PoC, or a DSN-level protocol-aware proxy). That is a black-box, Jepsen-shaped problem — observing histories for consistency violations rather than proving a specific interleaving — and belongs in a *separate* tool. Such a tool could reuse frontrun's Rust DPOR engine (the reusable seam: vector clocks, sleep sets, wakeup tree, row-lock reasoning are product-agnostic), but the interception layer and the product shape are different. Don't grow frontrun toward it.

### Soundness principles

The full statement lives in `docs/design-principles.rst` (rendered in the Sphinx docs) — read it before touching result construction, access identity, or exhaustiveness claims. The short form:

- **Fail closed.** `property_holds=True` is a certificate requiring positive evidence (≥1 interleaving executed, worker bodies actually ran, no coverage-degrading events) — never a default or an error-path fallthrough. Results are tri-state: pass / fail (implies a counterexample) / inconclusive (`property_holds=None`, with a reason — e.g. user-set budget exhausted before any execution). `assert_holds()` raises on both non-pass verdicts with distinct exception types; accepting inconclusive requires explicit opt-in at the call site. Internally contradictory evidence (claimed executions but no worker ever ran) is a frontrun internal error, not a verdict.
- **Over-merging allowed, under-merging forbidden.** Semantic access identity (SQL rows/tables, Redis key scopes, lock objects) is coarse by default: unknown or unparseable operations are conservative global writes. Narrowing to a specific row/key requires positive evidence (command-table entry, successful parse). Under-merging silently prunes real races → false pass.
- **Honest exhaustiveness.** `exhausted=True` means full coverage under the stated model. Any truncating bound, skipped branch, or divergence between the engine's planned schedule and the physical execution demotes it to False ("no failure found within bounds").
- **Oracles over review.** Soundness is defended by differential oracles (DPOR vs exhaustive enumeration / Mazurkiewicz trace counts; virtual-vs-real clock) and mutation tests attacking the certification gate. A soundness fix isn't done until a test fails on the old behavior.

## Project layout

- `frontrun/` — Python package (pure Python + compiled `_dpor` extension)
  - `_dpor_core/` — pure helpers shared by sync + async DPOR (`clock_actor.py`, `clock_port.py`, `concurrency.py`, `engine.py`, `failures.py`, `invariants.py`, `row_locks.py`, `scheduling.py`, `utils.py`, `worker.py` — the `WorkerSet` port)
  - `_dpor_runtime/` — sync DPOR internals (`_shared.py`, `explore.py`, `scheduler.py`, `runner.py`, `replay.py`, `preload_bridge.py`)
    - `xproc/` — cross-process exploration (`frontrun.explore(execution="process")`): schedules separate Python OS processes (spawned via `multiprocessing`/`subprocess`) contending on shared SQL/Redis state. Each worker runs frontrun's SQL/Redis patching and coordinates over a socket. `protocol.py` (wire framing), `proxy.py` (worker-side `SchedulerProxy`), `coordinator.py` (exhaustive), `dpor_coordinator.py` (engine-driven via per-worker relay threads that reuse `DporScheduler`), `launch.py`/`worker_main.py`/`worker.py` (spawn, bootstrap, and worker helpers). Public API in `frontrun/cross_process.py`.
  - `_strategy.py` — `Strategy` / `AsyncStrategy` Protocols + adapter registries used by `frontrun.explore()`
  - `contrib/django/`, `contrib/sqlalchemy/` — framework-specific helpers (`_sync.py`, `_async.py`, `_shared.py`)
  - Large modules worth knowing about before editing:
    - `_opcode_observer.py` — sole owner of `sys.settrace` / `sys.monitoring`. Exposes `start_opcode_trace`, `stop_opcode_trace`, `install_thread_opcode_trace`, `install_thread_line_trace`. **No other module should touch `sys.settrace` / `sys.monitoring` / `f_trace_opcodes` directly** — go through this API.
    - `_cooperative.py` — lock/queue/event patching (sync only)
    - SQL access tracking is split: `_sql_cursor.py` (driver patching surface), `_sql_patch_registry.py`, `_sql_parsing.py`, `_sql_params.py`, `_sql_predicates.py`, `_sql_db_scope.py`, `_sql_insert_tracker.py`, `_sql_transactions.py` (TX state machinery), `_sql_row_locks.py` (DPOR row-lock glue), `_sql_sqlite_write_lock.py` (SQLite database write lock as a row lock), `_sql_endpoint_suppression.py` (LD_PRELOAD bridge), `_sql_cursor_async.py` (delegates into `_sql_cursor`)
    - `_redis_client.py` / `_redis_client_async.py` (plus `_redis_command_data.py`, `_redis_parsing.py`, `_redis_patch_registry.py`) — Redis access tracking; async delegates the parse-and-report path into sync
    - `async_dpor.py` — monolithic async DPOR (no subpackage yet, unlike sync; uses `_dpor_core/` for shared pure helpers)
- `crates/dpor/` — Rust PyO3 DPOR extension (built by maturin → `frontrun/_dpor.so`)
- `crates/io/` — standalone Rust LD_PRELOAD I/O interception crate (built by cargo → `frontrun/libfrontrun_io.so`)
- `tests/` — organized by feature: `test_dpor.py`, `test_bytecode.py`, `test_async_*.py`, `test_sql_*.py`, plus numbered `test_defect*.py` regressions
- `specs/` — TLA+ specifications for DPOR correctness
- `examples/`, `docs/`, `benchmarks/` — as named
- `Cargo.toml` — workspace root for `crates/dpor` (`crates/io` is a standalone crate; see issue #246)
- `pyproject.toml` — maturin build backend (builds DPOR extension as `frontrun._dpor`)

## Environment setup

Use the Makefile to build virtualenvs. Prefer working in the **3.14** virtualenv:

- `make build-dpor-3.14` — build the 3.14 venv with Rust DPOR extension (preferred)
- `make build-dpor-3.11` / `make build-dpor-3.14t` / `make build-dpor-3.15` / `make build-dpor-3.15t` — other versions
- `make build-io` — build the LD_PRELOAD I/O interception library (libfrontrun_io.so)
- Virtualenvs live at `.venv-<version>/`, including `.venv-3.15/` and `.venv-3.15t/`
- Run tools via e.g. `.venv-3.14/bin/pytest`, `.venv-3.14/bin/python`
- Use `frontrun` CLI to run commands with I/O interception: `frontrun pytest -v tests/`

> **Anthropic cloud sandbox caveat (remote sessions only):** In Anthropic's *managed cloud* sandbox (Claude Code on the web / remote sessions — recognizable by the `/root/.ccr` egress proxy), Python 3.14 is currently unavailable: no system 3.14 interpreter is installed and the proxy blocks uv's interpreter download from GitHub releases, so `make build-dpor-3.14` and `make rebuild` fail with a 403. **Only in that environment**, fall back to 3.13 as the testing default (`make build-dpor-3.13 build-io`, `make test-3.13`, `make build-integration-3.13`) and leave 3.14/3.14t verification to CI. Local sandboxes (e.g. the Docker dev container on macOS) have all versions — the usual 3.14 preference applies there.

## Running tests

Always use `make test-<version>` to run the full test suite. This builds the DPOR extension and I/O library, then runs pytest through the `frontrun` CLI wrapper (which enables startup lock patching and sets up `LD_PRELOAD` for C-level I/O interception). Plain `.venv-3.14/bin/pytest` works for pure-Python threading tests (emitting a once-per-process `FrontrunEnvironmentWarning`), while `pytest --frontrun-patch-locks` adds startup lock patching, and `frontrun pytest` is required for C-level `LD_PRELOAD` I/O tests.

- `make test-3.14` / `make test-3.11` / `make test-3.14t` / `make test-3.15` / `make test-3.15t` — single version
- `make test` — all Python versions (3.11, 3.12, 3.13, 3.14, 3.14t, 3.15, 3.15t)
- Override pytest args: `make test-3.14 PYTEST_ARGS="-v --timeout=120 -k test_name"`
- Fast inner loop: scope with `-k` (e.g. `PYTEST_ARGS="-k test_dpor"`); the full suite is slow.

### Integration tests (Redis, HTTP, ORM)

Integration tests require additional packages and services:

- `make build-integration-3.14` / `make build-integration-3.11` — install redis, sqlalchemy, django, psycopg2-binary, psycopg[binary], asyncpg, greenlet, flask, flask-caching
- `make test-integration-3.14` — run integration tests only
- Redis and Postgres are available but not running by default. Start them with:
  - `redis-server --daemonize yes`
  - `sudo pg_ctlcluster 16 main start`

## Commands

- `make check` — lint + type-check
- `make lint` / `make type-check` — run separately
- `make clean` — remove artifacts
- Auto-fix: `ruff check --fix frontrun tests && ruff format frontrun tests`

## Conventions

- Python >=3.11, line length 120
- ruff (E, F, W, I, N, UP, A, C4, ISC, PIE, Q, LOG, PERF, B, PLE, SLOT, INT, TID, EXE, ICN, YTT, FA, T10), pyright strict
- Tests: pytest + hypothesis
- Rust extensions: maturin (PyO3) for DPOR (`crates/dpor/`), cargo for LD_PRELOAD library (`crates/io/`)

## Gotchas

- Python 3.12+ (including free-threaded 3.14t and 3.15t) routes opcode tracing through `sys.monitoring` rather than `sys.settrace` (CPython #118415); Python 3.11 falls back to `sys.settrace`. The choice is encapsulated in `_opcode_observer.py::start_opcode_trace`; callers don't pick. If you need a new tracer hook, extend the API there rather than reaching for `sys.*` directly.
- `_cooperative.py` is sync-only by design: asyncio is already cooperative, so async paths use stock primitives. Don't try to add an async mirror.
- The async DPOR pipeline still lives in a single `async_dpor.py` instead of mirroring `_dpor_runtime/`. The shared `_dpor_core/` package is the staging area for pulling more out of both — currently holds engine construction, serializability-baseline computation, clock port/actor, worker sets, row locks, and race-failure formatting. The remaining scheduler unification is not yet done.
- When adding a new exploration approach, register it as a `Strategy` / `AsyncStrategy` adapter in `frontrun/_strategy.py` so `frontrun.explore(strategy=...)` picks it up — don't add another branch in `explore.py`.
- The package exposes `explore_random`, `explore_async_random`, `TraceExecutor`, `explore_processes`, `Subprocess`, `CrossProcessResult`, `ClockMode`, and `VIRTUAL_EPOCH` lazily via `frontrun.__getattr__` (PEP 562) to avoid importing heavy/optional submodules at startup. Add new lazy attributes by extending `_LAZY_IMPORTS` in `frontrun/__init__.py`.
- Benchmarks live under `benchmarks/` only — there is no top-level bench script.

## Development workflow

* Start out a session with `make rebuild` — cleans and rebuilds everything, only outputs on failure or success. This is important since sometimes development is done on MacOS and sometimes in a docker container so incompatible binaries may be present.
* Always use red/green TDD: create a failing test case (or failing manual test procedure), then verify that it fails for the right reason. Commit the failing test. Then fix the failing test and commit that.
* Make sure that `make check` passes at the very end before declaring a task done. If possible, use a cheap subagent with a fresh context.
