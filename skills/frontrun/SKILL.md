---
name: frontrun
description: Find, reproduce, and prove Python concurrency bugs (data races, deadlocks, TOCTOU, SQL/Redis anomalies, and timeout/TTL races) deterministically using frontrun.explore().
---

# Skill: Finding Concurrency Bugs with Frontrun

You are an expert at using the **frontrun** library to find, reproduce, and
document race conditions in Python code.  When asked to investigate thread
safety or find concurrency bugs, follow the workflow below.

---

## What is frontrun?

Frontrun provides **deterministic concurrency testing** for Python.  Instead
of relying on timing (which is unreliable), it controls the interleaving of
threads, asyncio tasks, or worker processes from the inside, and hands back a
deterministic, replayable counterexample schedule when an invariant breaks.

The front door is `frontrun.explore()`: hand it a way to build shared state,
some workers, and an invariant.  By default it runs **DPOR** (Dynamic Partial
Order Reduction) with `preemption_bound=2`, systematically exploring
meaningfully different interleavings up to that bound without re-running
redundant orderings.  For a completeness proof over the entire modeled space,
pass `preemption_bound=None` and check `result.exhausted is True` (reported
consistently as a `bool` across thread, async, marker, and process modes).

| Selector | Values | Use when |
|----------|--------|----------|
| `strategy=` | `"dpor"` (default), `"random"` | `"random"` samples schedules Hypothesis-style; use it when DPOR can't see the conflict (state mutated inside a C extension with no Python-visible accesses) |
| `execution=` | `"thread"` (default), `"process"` | `"process"` runs each worker in its own spawned Python process contending on external SQL/Redis state |
| `clock=` | `"real"` (default), `"virtual"`, `"explored"` | `"virtual"` makes sleeps/timeouts/TTLs zero-wall-time and deterministic; `"explored"` additionally makes *when the timer fires* a schedulable choice |

Sync workers run as threads; async workers (coroutine functions) are detected
automatically and run as asyncio tasks — `await` the result in that case.

Two lower-level helpers remain for special cases (covered at the end):
**trace markers** (`# frontrun: name` comments) to pin a *known* interleaving
as a regression test, and `frontrun.explore_random` / marker schedule
exploration as direct entry points to the non-DPOR engines.

---

## Workflow: Finding a Bug with `explore()`

### Step 1 — Identify a Target

Look for code that:
- Modifies shared mutable state (`self.x += 1`, `dict[k] = v`, `list.append`)
- Has a **check-then-act** pattern (`if k not in d: d[k] = ...`)
- Has **no lock** protecting the shared state, or a gap between releasing one
  lock and acquiring another

**Common vulnerable patterns:**

```python
# Lost update — the classic
self.counter += 1          # read / add / write: not atomic

# TOCTOU — check and act are separate
if key not in mapping:     # CHECK
    mapping[key] = value   # ACT  ← another thread can insert between these

# Double-read of a lock-swapped attribute
if topic not in self._partitions:         # READ 1 (unlocked)
    return None
return set(self._partitions[topic].keys())  # READ 2 (may see a swapped dict)
```

### Step 2 — Check Whether frontrun Can Trace the Code

Frontrun's tracer **skips** files in `site-packages` and `lib/python` by
default.  To explore an installed third-party package, either opt it in with
`trace_packages` (plain dotted package names match both `__init__.py` and all
submodules; fnmatch wildcards like `"django_*"` also work):

```python
result = frontrun.explore(..., trace_packages=["cachetools"])
```

or import it from a local source checkout instead of the installed package:

```python
import sys
sys.path.insert(0, "/path/to/cloned/repo/src")   # must come before any import
from mylib import TheClassUnderTest
```

### Step 3 — Write a State Class

Always invoke the **real library code** directly — never hand-reimplement its
logic in a synthetic mock.  Encapsulate setup, worker actions, and any extra
tracking in a single class:

```python
class MyState:
    def __init__(self):
        self.obj = TheClassUnderTest()      # the real object under test
        # add tracking fields if needed
        self.errors = []

    def worker1(self):
        self.obj.some_method()

    def worker2(self):
        self.obj.some_method()
```

For bugs only visible through side effects (e.g. a ghost message that is sent
but never received), add tracking fields in `__init__` and record outcomes in
the workers.

### Step 4 — Define a Clear Invariant

The invariant must be a **callable that takes the state object** and returns
`True` when everything is correct, `False` when a bug occurred.  Raising
`AssertionError` inside the invariant also counts as a failure and its
message is included in the explanation.

| Bug type | Invariant example |
|----------|-------------------|
| Lost update on counter | `lambda s: s.obj.counter == 2` |
| Duplicate IDs | `lambda s: s.id1 != s.id2` |
| Cache size mismatch | `lambda s: s.cache.currsize == len(s.cache)` |
| Uncaught transient crash | `lambda s: s.error is None` |
| Ghost message | `lambda s: s.successes == len(s.received)` |
| TOCTOU key insert | `lambda s: len(d.get(k, [])) == 2` |

### Step 5 — Run `explore()`

```python
import frontrun

class Counter:
    def __init__(self):
        self.value = 0

    def increment(self):
        temp = self.value
        self.value = temp + 1

result = frontrun.explore(
    setup=Counter,                       # fresh state per execution
    workers=Counter.increment,           # or a list: [w1, w2, ...]
    count=2,                             # replicate a single worker N times
    invariant=lambda c: c.value == 2,
)
print(f"Property holds: {result.property_holds}")
print(f"Explored {result.num_explored} interleavings")
if result.property_holds is False:
    print(result.explanation)            # interleaved source-line trace
elif result.property_holds is None:
    print(f"Inconclusive: {result.explanation}")
```

In a test, prefer `result.assert_holds()` over manual asserts — it raises
`AssertionError` with the full race explanation on failure and
`InconclusiveExploration` when the verdict is inconclusive (`property_holds=None`):

```python
def test_increment_is_atomic():
    result = frontrun.explore(
        setup=Counter,
        workers=Counter.increment,
        count=2,
        invariant=lambda c: c.value == 2,
    )
    result.assert_holds()
```

**How to run:**

```bash
# Pure-Python threading tests work directly (emits a compatibility warning)
pytest test_counter.py
python find_bug.py

# Patch threading and queue before initial conftest.py imports
pytest --frontrun-patch-locks test_counter.py

# Add C-level LD_PRELOAD I/O interception (SQL/Redis/C drivers)
frontrun pytest test_counter.py
frontrun python find_bug.py
```

Async workers use the same call shape; `explore()` returns a coroutine:

```python
class AsyncCounter:
    def __init__(self):
        self.value = 0

    async def increment(self):
        temp = self.value
        await asyncio.sleep(0)
        self.value = temp + 1

result = asyncio.run(frontrun.explore(
    setup=AsyncCounter,
    workers=AsyncCounter.increment,
    count=2,
    invariant=lambda c: c.value == 2,
))
```

### Step 6 — Read the Failure and Triage Honestly

When a race is found, `result.explanation` names the conflicting accesses and
shows the interleaved source-line trace; DPOR *knows why* the interleaving
matters because it detected the specific conflicting accesses.  For ordinary
invariant failures (and deadlocks where replay is supported), the
counterexample is replayed automatically (`reproduce_on_failure`, default 10)
to confirm it reproduces deterministically before being reported.
(`error_on_any_race=True` and `serializable_invariant` violations return early
without entering the replay loop, with `reproduction_attempts=0`.)

Before calling a finding a real bug, run through this triage checklist:

1. **Does the test call the real public API?** If the test calls private helpers
   (e.g. `_update_headers()`) or hand-reimplements the library's SQL/ORM steps
   instead of invoking the real class/method, rewrite it to call the real code.
2. **Is the object actually documented/expected to be shared concurrently?**
   If a class is documented as per-request, single-threaded, or mutable client
   state (e.g. a per-connection session or a single-scheduler beat daemon), a
   race under concurrent sharing is caller misuse, not a library bug.
3. **Is it already prevented by a DB constraint, lock, or retry?** Check unique
   indexes, `CHECK` constraints, `SELECT ... FOR UPDATE`, or idempotent writes —
   don't classify an `IntegrityError` 500 or harmless duplicate no-op as critical
   data corruption.
4. **Is it a concurrency race at all?** If the bug reproduces deterministically
   with 1 worker (e.g. mutating a caller dict in-place or losing `contextvars`),
   it is a sequential bug, not a race condition.
5. **Is it still present on latest upstream HEAD?** Verify against the latest
   commit/release before filing an issue or claim.

### Step 7 — Escalate When the Default Doesn't Fit

**Timeout / retry / TTL races** — real sleeps make these unreachable.
`clock="virtual"` gives each execution a scheduler-owned virtual clock:
`time.time()` / `time.monotonic()` read virtual time, sleeps cost zero wall
time, and timed lock acquires time out deterministically.  Use
`clock="explored"` when the *timing* of a timer firing is itself the race:

```python
class Timeout:
    def __init__(self):
        self.elapsed = 0.0

    def worker(self):
        start = time.monotonic()     # reads virtual time
        time.sleep(60)               # zero wall time under clock="virtual"
        self.elapsed = time.monotonic() - start

result = frontrun.explore(
    setup=Timeout,
    workers=Timeout.worker,
    count=1,
    invariant=lambda s: s.elapsed >= 60,   # the timeout path was really taken
    clock="virtual",
)
```

**Cross-process contention on SQL/Redis** — `execution="process"` spawns each
worker as its own Python process, coordinating over a socket.  `setup()` must
return a picklable *handle* to external state (a DB path/URL, not a live
connection); workers are serialised with dill, so closures work.  Requires
the `process` extra (`pip install frontrun[process]`) and
`strategy="dpor"` with sync workers.

**Django, SQLAlchemy, and Redis recipes** — for real database tests, use the
`frontrun.contrib` helpers so each worker gets an isolated connection and
PostgreSQL row-lock waits fail fast instead of hanging (`lock_timeout` is in
milliseconds; set `warn_nondeterministic_sql=False` when testing `INSERT`s
without `RETURNING` whose auto-increment IDs don't affect the invariant). Run
database/C-driver tests under `frontrun pytest ...` for `LD_PRELOAD` I/O
interception:

```python
# Django ORM (accepts workers= + optional count=, or threads= / tasks=; auto-detects async)
from frontrun.contrib.django import django_dpor

result = django_dpor(
    setup=State,
    workers=[worker_a, worker_b],
    invariant=lambda s: Account.objects.get(pk=s.pk).balance == 200,
    lock_timeout=500,                  # SET lock_timeout = '500ms' on each connection
    warn_nondeterministic_sql=False,   # if workers run INSERTs without RETURNING
)
result.assert_holds()

# SQLAlchemy (use get_connection() in sync workers, get_async_connection() in async workers)
from frontrun.contrib.sqlalchemy import get_connection, sqlalchemy_dpor

def transfer(state):
    conn = get_connection()
    ...

result = sqlalchemy_dpor(
    engine=engine,
    setup=State,
    workers=transfer,
    count=2,
    invariant=lambda s: read_balance() == 200,
    lock_timeout=500,
    warn_nondeterministic_sql=False,
)
result.assert_holds()

# Redis key-level detection (detect_io=True is the default on explore() for sync & async)
result = frontrun.explore(
    setup=reset_redis_key,
    workers=increment_redis_counter,
    count=2,
    invariant=lambda s: read_redis_counter() == 2,
    detect_io=True,
)
result.assert_holds()
```

**DPOR can't see the state** — shared state mutated entirely inside a C
extension (no Python-visible attribute/subscript access, no I/O) is invisible
to DPOR's conflict detection.  `strategy="random"` samples random opcode-level
schedules and can stumble into the bad interleaving anyway:

```python
result = frontrun.explore(
    setup=Counter,
    workers=Counter.increment,
    count=2,
    invariant=lambda c: c.value == 2,
    strategy="random",
    max_attempts=500,   # schedules to sample
    seed=42,            # reproducible starting point
)
```

Options are strategy-specific and `explore()` **raises `ValueError`** if you
pass one the selected strategy does not support (e.g. `seed=` with DPOR, or
`preemption_bound=` with `strategy="random"`) — fix the call rather than
working around the error:

| Options | Apply to |
|---------|----------|
| `max_executions`, `preemption_bound`, `max_branches`, `stop_on_first`, `error_on_any_race` | DPOR (`execution="thread"` and `"process"`; `error_on_any_race=True` rejected by random) |
| `lock_timeout` | thread/async DPOR only (rejected by `execution="process"`) |
| `search` | sync DPOR and `execution="process"` only (rejected by async DPOR) |
| `track_dunder_dict_accesses` | sync DPOR (`execution="thread"`) only |
| `reproduce_on_failure`, `warn_nondeterministic_sql` | sync DPOR, async DPOR, and sync random (rejected by async random and `execution="process"`) |
| `reuse_workers` | `execution="process"` only |
| `max_attempts`, `max_ops`, `seed` | random only |
| `debug` | sync random only |
| `detect_sql` | async workers only |
| `deadlock_timeout`, `total_timeout` | all modes (`thread`, async, and `process`) |
| `clock`, `clock_diagnostics`, `timeout_per_run`, `detect_io`, `patch_sleep`, `trace_packages`, `serializable_invariant` | `execution="thread"` (both strategies; rejected by `execution="process"`; on async random, `detect_io` only gates SQL patching) |

### Step 8 — Pin a Regression Test

The simplest regression test is the `explore()` call itself with
`result.assert_holds()` — after the fix, pass `preemption_bound=None` if you
want unbounded DPOR over the modeled accesses rather than a preemption-bounded
check.

To pin one *specific* interleaving (e.g. to document the exact bug window),
use **trace markers**: `# frontrun: name` comments that gate the line that
follows them, plus an explicit schedule:

```python
from frontrun.common import Schedule, Step
from frontrun.trace_markers import TraceExecutor

class Counter:
    def __init__(self):
        self.value = 0

    def increment(self):
        temp = self.value  # frontrun: read_value
        self.value = temp + 1  # frontrun: write_value

counter = Counter()
schedule = Schedule([
    Step("thread1", "read_value"),   # T1 reads 0
    Step("thread2", "read_value"),   # T2 reads 0 (both see the same value!)
    Step("thread1", "write_value"),  # T1 writes 1
    Step("thread2", "write_value"),  # T2 writes 1 (overwrites T1's update!)
])
TraceExecutor(schedule).run(
    {"thread1": counter.increment, "thread2": counter.increment},
    timeout=5.0,
)
assert counter.value == 1  # one increment lost — deterministically
```

To verify a fix eliminates **all** marker-level interleavings, not just the
one counterexample, use `explore_marker_interleavings()` from
`frontrun.trace_markers` — it exhaustively runs every valid ordering of the
markers.

---

## Common Pitfalls

### Pitfall 1 — Choosing when to patch locks

Use `threading` and `queue` primitives. Direct use of `_thread` is unsupported.
`pytest --frontrun-patch-locks` patches constructors before initial `conftest.py`
imports and skips native lock inspection. `frontrun pytest` also intercepts
C-level I/O. Locks captured by earlier plugins are outside this mode's coverage.

For pre-existing `threading.Lock` or `threading.RLock` instances, use plain
`pytest`, `python`, or `frontrun pytest --no-frontrun-patch-locks`. These modes
intercept native lock calls in traced Python code. Plain runs emit a
once-per-process `FrontrunEnvironmentWarning` (filterable via
`ignore::frontrun.FrontrunEnvironmentWarning`).

If a pre-existing native lock makes a timed or unresolved call (e.g.
`acquire(timeout=...)` or dynamically computed arguments) and exploration
returns inconclusive, run with `pytest --frontrun-patch-locks` or
`frontrun pytest ...`, or create the lock inside `setup()` with
`threading.Lock()` / `threading.RLock()` so it is cooperative from the start.

### Pitfall 2 — Tracing installed packages

```python
# WRONG — frontrun skips site-packages by default
from cachetools import Cache

# RIGHT — opt the package in (plain package names automatically include submodules)
frontrun.explore(..., trace_packages=["cachetools"])

# ALSO RIGHT — import from a local source checkout
sys.path.insert(0, "/path/to/cachetools/src")
from cachetools import Cache
```

### Pitfall 3 — Letting worker exceptions crash the run

If the code under test can raise (e.g. `ActorDeadError`, `KeyError`), catch
it in the worker so it becomes an observable outcome instead of aborting the
exploration:

```python
def worker1(self):
    try:
        self.ref.tell("ping")
        self.successes += 1
    except ActorDeadError:
        self.errors += 1
```

### Pitfall 4 — Non-daemon threads blocking program exit

If your state class starts background threads (actor frameworks, thread
pools), always use daemon threads so the process can exit cleanly:

```python
t = threading.Thread(target=worker, daemon=True)
```

### Pitfall 5 — Invariant not observable from final state

Some TOCTOU bugs are invisible in the final state alone.  Introduce
**tracking fields** that record the outcome of each action (a `successes`
counter incremented only on success, a `received` list filled by the
consumer), then write the invariant over the tracking fields:

```python
invariant = lambda s: s.successes == len(s.received)
```

### Pitfall 6 — Confusing "true race / no impact" with a bug

Whether a detected race *matters* requires reading the call sites.  Ask:

* **Is the racy value used for correctness decisions** (admission control,
  protocol IDs, state transitions) or only for diagnostics (logging,
  monitoring counters)?
* **Can the value be changed at runtime?**  A race on a flag fixed at
  construction time may be unexploitable.
* **Is there an explicit comment** acknowledging the intentional omission of
  a lock ("fast path, no lock needed")?

File true-race/no-impact findings as informational notes rather than bugs.
(`error_on_any_race=True` makes DPOR treat every unsynchronized race as a
failure — useful for auditing, noisy for triage; note that these failures do
not run the `reproduce_on_failure` replay loop.)

### Pitfall 7 — Blocking C-level primitives

Frontrun replaces `threading.Lock`, `threading.Event`, `queue.Queue` etc.
with cooperative versions that yield turns instead of blocking.  Code that
blocks in **unpatched** C-level primitives (e.g. `multiprocessing`
primitives, some C extensions) can deadlock the scheduler.  Workaround: add
explicit `time.sleep(0)` checkpoints in the code under test so the scheduler
can interleave around the C-level block.

---

## Quick Reference: Choosing Invariants

| Scenario | Recommended Invariant |
|----------|----------------------|
| Counter incremented N times | `obj.counter == N` |
| Two inserts into a set/list | `len(collection) == 2` |
| Cache size consistent | `cache.currsize == len(cache)` |
| Two unique IDs allocated | `id1 != id2` |
| Both receivers registered | `len(signal_receivers) == 2` |
| Uncaught exception on concurrent read | `error is None` |
| Message delivered to actor | `tell_successes == len(received)` |
| Overflow counter correct | `pool._overflow == initial + N` |
| Item found after insert | `key in mapping` |

---

## Template: Complete Test File

Run with `pytest test_mylib_races.py` (or `frontrun pytest test_mylib_races.py`
for startup lock patching and C-level I/O).

```python
"""
Real-code exploration: <Library> <ClassName>.<method>() <bug type>.

<One-paragraph description of the bug and why it matters.>

Repository: <GitHub URL>
"""

import frontrun

from mylib import TheClass  # opt in below via trace_packages if installed


class State:
    def __init__(self):
        self.obj = TheClass()

    def worker1(self):
        self.obj.some_method()

    def worker2(self):
        self.obj.some_method()


def _invariant(s):
    return s.obj.counter == 2  # condition that should always hold


def test_method_is_atomic():
    """DPOR checks interleavings within the configured bounds (pass
    preemption_bound=None for unbounded exploration over modeled accesses),
    or hands back a deterministic counterexample in the AssertionError message."""
    result = frontrun.explore(
        setup=State,
        workers=[State.worker1, State.worker2],
        invariant=_invariant,
        trace_packages=["mylib"],
    )
    result.assert_holds()


def test_method_is_atomic_random_fallback():
    """Random sampling — reaches interleavings DPOR cannot see when the
    conflict lives inside a C extension."""
    result = frontrun.explore(
        setup=State,
        workers=[State.worker1, State.worker2],
        invariant=_invariant,
        strategy="random",
        max_attempts=500,
        seed=42,
        trace_packages=["mylib"],
    )
    result.assert_holds()
```
