Redis Conflict Detection -- Technical Details
=============================================

Frontrun's Redis conflict detection intercepts ``execute_command()`` calls on
redis-py clients, classifies each command as a read or write on specific keys,
and reports per-key resource IDs to the DPOR engine.  This replaces the coarse
endpoint-level detection where all Redis traffic to the same ``(host, port)``
collapses to a single conflict point.


How a Redis Command Becomes a DPOR Conflict
--------------------------------------------

Consider two threads operating on the same Redis server.  Thread A executes:

.. code-block:: python

   val = int(r.get("counter")) # reads key "counter"
   r.set("counter", val + 1)   # writes key "counter"

Thread B executes:

.. code-block:: python

   r.set("user:42:name", "Alice")   # writes key "user:42:name"

Without key-level detection, both threads produce ``send()``/``recv()`` on the
same socket (``localhost:6379``).  DPOR sees a conflict on a single resource ID
and explores O(n!) interleavings --- none of which can actually race, because
the two threads touch completely different keys.

With Redis detection enabled, the data flows through three stages:

**Stage 1 -- Command classification** (``_redis_parsing.py``).
``parse_redis_access(command, args)`` returns ``(read_keys, write_keys,
is_transaction_control, keyspace)`` --- the last field flags keyspace-wide
commands like ``FLUSHDB``.  The parser covers all major Redis command groups:

- String commands: ``GET`` (read), ``SET`` (write), ``INCR``/``INCRBY`` (read+write),
  ``GETSET``/``GETDEL`` (read+write), ``MGET`` (read, multiple keys), ``MSET``
  (write, multiple keys), etc.
- Hash commands: ``HGET``/``HMGET``/``HGETALL`` (read), ``HSET``/``HMSET``/``HDEL`` (write).
- List commands: ``LRANGE``/``LINDEX`` (read), ``LPUSH``/``RPUSH``/``LPOP``/``RPOP`` (write),
  ``LMOVE``/``RPOPLPUSH`` (read+write on source, write on destination).
- Set commands: ``SMEMBERS``/``SISMEMBER`` (read), ``SADD``/``SREM`` (write),
  ``SMOVE`` (read+write on source, write on destination).
- Sorted set commands: ``ZRANGE``/``ZSCORE`` (read), ``ZADD``/``ZREM`` (write),
  ``ZPOPMIN``/``ZPOPMAX`` (write), ``ZMPOP``/``BZMPOP`` (write).
- Key commands: ``EXISTS``/``TTL``/``TYPE`` (read), ``DEL``/``EXPIRE``/``PERSIST`` (write),
  ``RENAME``/``RENAMENX`` (read+write on source, write on destination).
- HyperLogLog: ``PFCOUNT`` (read), ``PFADD`` (write), ``PFMERGE`` (read on sources, write on destination).
- Stream commands: ``XRANGE``/``XREAD`` (read), ``XADD``/``XDEL``/``XTRIM`` (write),
  ``XREADGROUP`` (read+write --- advances the consumer group last-delivered ID).
- Pub/Sub: ``PUBLISH`` (write to channel), ``SUBSCRIBE``/``PSUBSCRIBE`` (read from channel).
- Geo commands: ``GEOPOS``/``GEODIST`` (read), ``GEOADD`` (write),
  ``GEORADIUS``/``GEORADIUSBYMEMBER`` (read, or read+write if ``STORE``/``STOREDIST`` is used).
- Script commands (``EVAL``, ``EVALSHA``, ``FCALL``) report writes on declared
  keys. Read-only variants report reads.
- ``MULTI``, ``EXEC``, ``DISCARD`` and ``UNWATCH`` carry no keys.
  ``WATCH`` reports reads on the watched keys.
- Stateless commands such as ``PING`` and ``INFO`` require no key access.

The reporting layer treats unknown commands, failed key extraction, and
scripts with no declared keys as database-wide and server-wide writes.
This can add interleavings even when the arguments appear to name
different keys.

**Stage 2 -- Monkey-patching** (``_redis_client.py`` for sync,
``_redis_client_async.py`` for async).
``patch_redis()`` / ``patch_redis_async()`` wraps the low-level
``execute_command()`` method that every high-level redis-py method
(``r.get()``, ``r.set()``, ``r.hset()``, etc.) funnels through.  The wrapper:

1. Classifies the command with ``parse_redis_access()``.
2. Reports its accesses to the scheduler. A key's resource ID looks like
   ``redis:<key>:db=redis:<host>:<port>/<db>``.
3. Runs the command with duplicate socket reports suppressed when the
   accesses were reported.

The ``:db=`` suffix scopes each key to its server *and* database number, so
ordinary single-key operations on different logical databases can be
independent even if they use the same key name. Server-wide writes such
as ``FLUSHALL`` conflict across databases.

**Stage 3 -- DPOR engine** (same Rust engine as for bytecode and SQL).
The engine receives ``(thread_id, resource_id, access_kind)`` tuples and tracks
them with vector clocks exactly as it does for Python-level attribute accesses.
Two accesses conflict when they touch the same ``resource_id`` with at least one
``Write``.  At each conflict point the engine inserts a backtrack entry so the
alternative ordering is explored in a future execution.


Scheduling points and TOCTOU races
------------------------------------

Redis interception adds DPOR scheduling points around key accesses.

.. code-block:: python

   # Thread A (with DPOR scheduling points shown)
   exists_result = r.exists("resource")   # ← scheduling point before/after EXISTS
   if not exists_result:
       r.set("resource", "initialized")   # ← scheduling point before/after SET

   # Thread B (same code)
   exists_result = r.exists("resource")
   if not exists_result:
       r.set("resource", "initialized")

Without explicit scheduling points, the cooperative scheduler might not switch
threads between the ``EXISTS`` and the ``SET``.  With them, DPOR explores the
interleaving where B's ``EXISTS`` runs after A's ``EXISTS`` but before A's
``SET`` --- exposing the double-initialization race.

asyncio.Lock interactions during connection-pool waits are handled specially:
scheduling is suppressed while waiting for a pool connection, preventing false
DPOR backtrack points from connection management code.


Pipeline support
-----------------

When ``pipe.execute()`` runs, Frontrun reports the keys of each queued
command. The synchronous scheduler places scheduling points around the
batch. It cannot insert another worker between individual commands
within that batch.

.. code-block:: python

   pipe = r.pipeline()
   pipe.get("balance")        # reported as a read on "redis:balance:db=..."
   pipe.set("balance", 200)   # reported as a write on "redis:balance:db=..."
   pipe.execute()


Transaction support (MULTI/EXEC)
----------------------------------

A redis-py transactional pipeline queues commands locally, then sends
them with ``MULTI`` and ``EXEC`` at ``execute()``. Frontrun reports the
queued accesses together. A preceding ``WATCH`` runs immediately and
reports its own reads.


Activation
-----------

**Sync** ``frontrun.explore``:
Redis patching is active whenever ``detect_io=True`` (the default).  No extra
parameter is needed.

.. code-block:: python

   import frontrun

   result = frontrun.explore(
       setup=State,
       workers=[thread_a, thread_b],
       invariant=check_invariant,
       detect_io=True,    # default; activates Redis key-level patching
   )

**Async** ``frontrun.explore`` with async workers:
``detect_io=True`` activates patching for ``redis.asyncio`` and
``coredis`` clients.

.. code-block:: python

   import frontrun

   result = await frontrun.explore(
       setup=State,
       workers=[task_a, task_b],
       invariant=check_invariant,
       detect_io=True,
   )

When ``detect_io=True`` is set (sync or async), the coarse endpoint-level
socket I/O reports for Redis connections are automatically suppressed.

Without suppression, every ``send()`` (classified as a write on
``socket:<host>:<port>``) and every ``recv()`` (a read on the same resource)
would conflict with every other send/recv to the same server.  Ten Redis
commands in each of two threads would generate roughly 200 spurious conflict
pairs, causing DPOR to explore a combinatorial explosion of interleavings that
cannot actually differ in outcome.  Suppressing the socket-level reports and
replacing them with per-key resource IDs reduces the number of redundant
orderings DPOR explores.


Command coverage verification
-------------------------------

``tests/test_redis_parsing.py`` checks key extraction against the Redis
command table. ``tests/test_redis_scope_completeness.py`` checks the
fallback for unknown commands and failed key extraction, as well as
cross-database and server-wide access reporting.


Known limitations
------------------

- **Lua scripts** (``EVAL``, ``EVALSHA``, ``FCALL``): classified conservatively
  as writes on declared key arguments.  The actual keys accessed inside
  the script are not inspected.
- **Pub/Sub channels**: treated as independent resources from regular keys.
  A ``PUBLISH`` to ``"events"`` and a ``GET`` on ``"events"`` do not conflict
  (they use different Redis namespaces).
- **Async DPOR excess paths**: when both opcode-level tracing and Redis
  key-level detection are active, shared Python state (e.g. a shared counter
  object) may still produce additional backtrack points beyond those from Redis
  keys alone.
- **coredis async client**: supported but less tested than ``redis.asyncio``.
  Subscription setup through coredis' private Pub/Sub transport is not
  intercepted; use redis-py when exploring publish-vs-subscribe ordering.
- **Unix-socket server identity**: frontrun authenticates with configured
  credentials and uses ``CONFIG GET port`` (falling back to ``INFO SERVER``)
  to match a Unix-socket client with TCP clients for the same Redis server. If
  the server denies both queries, exploration fails closed instead of treating
  the Unix path as an independent server and potentially missing conflicts.
  This raw-socket probe is synchronous, cached by real socket path, and can
  block an async event loop for up to one second the first time a path is seen.
  Account for that one-time latency in async exploration budgets.
- **Pipelined ``SELECT`` failures**: because Redis can execute an initial
  ``SELECT`` before a later pipeline command fails, frontrun conservatively
  keeps both the previous and selected databases as possible pool state. This
  can add paths after a failed pipeline, but cannot hide a dependency.

See also
--------

The same Redis key-level detection drives **cross-process** exploration when the
contending workers are separate Python processes rather than threads; see
:doc:`cross_process`.
