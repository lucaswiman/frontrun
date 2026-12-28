"""Redis command classification for key-level conflict detection.

Classifies Redis commands into read/write operations and extracts the
key(s) each command accesses.  This enables DPOR to detect key-level
conflicts between threads/tasks operating on the same Redis keys.

Key extraction rules are derived from the official Redis ``commands.json``
key specifications (``begin_search`` / ``find_keys`` / access flags).  A
generic interpreter replaces per-command special-case logic.  Only a
handful of overrides remain for DPOR-specific semantics (transaction
control, pub/sub channel prefixing, Lua script atomicity).
"""

from __future__ import annotations

from typing import NamedTuple

from frontrun._redis_command_data import (
    _COMMAND_KEY_SPECS,
    _EVAL_CMDS,
    _KEYSPACE_ENUMERATION_CMDS,
    _KEYSPACE_WRITE_CMDS,
    _NO_KEY_CMDS,
    _SUBCOMMAND_PARENTS,
    _TX_CONTROL_CMDS,
    _KeySpec,
)

# Pub/sub commands operate on channels, not keyspace keys.  Channels are stored
# in read_keys/write_keys with a "channel:" sentinel prefix, so keyspace
# classification must key off the command name (not the prefix) — otherwise a
# real data key literally named "channel:..." is mistaken for a channel.
_PUBSUB_CMDS = frozenset(
    {
        "PUBLISH",
        "SPUBLISH",
        "SUBSCRIBE",
        "PSUBSCRIBE",
        "SSUBSCRIBE",
        "UNSUBSCRIBE",
        "PUNSUBSCRIBE",
        "SUNSUBSCRIBE",
    }
)


# ---------------------------------------------------------------------------
# Public result type
# ---------------------------------------------------------------------------


class RedisAccessResult(NamedTuple):
    """Result of classifying a Redis command."""

    read_keys: list[str]
    write_keys: list[str]
    is_transaction_control: bool  # MULTI, EXEC, DISCARD, WATCH, UNWATCH
    # Database-wide keyspace intent-lock kind (``"read"``, ``"write"`` or
    # ``None``).  Whole-keyspace mutations and enumerations write it; per-key
    # commands read it.  This lets DPOR detect enumeration/key-mutation and
    # FLUSH*-vs-key races while ordinary key traffic remains read-read.  See
    # ``_keyspace_kind`` and the report path in ``_redis_client.py``.
    keyspace: str | None = None


def _decode_arg(arg: object) -> object:
    """Normalize Redis byte arguments without losing arbitrary byte values."""
    if isinstance(arg, memoryview):
        arg = arg.tobytes()
    if isinstance(arg, (bytes, bytearray)):
        return bytes(arg).decode("utf-8", "surrogateescape")
    return arg


# ---------------------------------------------------------------------------
# Generic key-spec interpreter
# ---------------------------------------------------------------------------


def _arg_str(arg: object) -> str:
    """Decode and stringify a single Redis argument lazily."""
    return str(_decode_arg(arg))


def _extract_keys_from_spec(
    cmd_args: tuple[object, ...],
    begin: tuple[str | int, ...],
    find: tuple[str | int, ...],
) -> list[str]:
    """Extract keys from *cmd_args* using a single key-spec entry.

    The ``begin`` tuple locates the starting position; ``find`` enumerates
    keys from that position.  Both formats are documented above.

    Note: ``cmd_args`` does **not** include the command name.  The indices
    in the key-spec table are 1-based (position 1 = first argument after
    the command name), so we subtract 1 when indexing into *cmd_args*.
    """
    n_args = len(cmd_args)

    # --- Resolve begin position (0-based into cmd_args) ---
    if begin[0] == "idx":
        start = int(begin[1]) - 1  # 1-based → 0-based
        if start < 0 or start >= n_args:
            return []
    elif begin[0] == "kw":
        keyword = str(begin[1]).upper()
        startfrom = int(begin[2])
        # startfrom can be negative (search from end); convert to 0-based cmd_args index.
        if startfrom >= 0:
            search_start = max(startfrom - 1, 0)
        else:
            search_start = max(n_args + startfrom, 0)
        found = -1
        for j in range(search_start, n_args):
            if _arg_str(cmd_args[j]).upper() == keyword:
                found = j
                break
        if found < 0:
            return []
        start = found + 1  # keys begin after the keyword
        if start >= n_args:
            return []
    else:
        return []

    # --- Enumerate keys from *start* ---
    if find[0] == "rng":
        lastkey = int(find[1])
        keystep = max(int(find[2]), 1)
        limit = int(find[3])

        if lastkey == 0:
            # Single key at start.
            return [_arg_str(cmd_args[start])]
        elif lastkey > 0:
            # Fixed number of additional keys.
            end = min(start + lastkey, n_args - 1)
            return [_arg_str(cmd_args[i]) for i in range(start, end + 1, keystep)]
        else:
            # lastkey < 0: keys extend to the end (adjusted by lastkey).
            # lastkey=-1 → up to and including the last arg
            # lastkey=-2 → up to and including the second-to-last arg
            end = n_args + lastkey + 1  # exclusive upper bound
            if end <= start:
                return []
            count = end - start
            # Apply limit divisor (e.g. XREAD: limit=2 means first half are keys).
            if limit >= 2:
                count = count // limit
            if count <= 0:
                return []
            return [_arg_str(cmd_args[start + i * keystep]) for i in range(count) if start + i * keystep < n_args]

    elif find[0] == "kn":
        keynumidx = int(find[1])
        firstkey_offset = int(find[2])
        keystep = max(int(find[3]), 1)

        numkeys_pos = start + keynumidx
        if numkeys_pos >= n_args:
            return []
        try:
            numkeys = int(_arg_str(cmd_args[numkeys_pos]))
        except (ValueError, TypeError):
            return []

        first_pos = start + firstkey_offset
        keys: list[str] = []
        for i in range(numkeys):
            pos = first_pos + i * keystep
            if pos >= n_args:
                break
            keys.append(_arg_str(cmd_args[pos]))
        return keys

    return []


def _lookup_key_specs(cmd_name_upper: str, cmd_args: tuple[object, ...]) -> list[_KeySpec] | None:
    """Look up key specs, trying subcommand dispatch first."""
    if cmd_args:
        sub = cmd_name_upper + " " + _arg_str(cmd_args[0]).upper()
        specs = _COMMAND_KEY_SPECS.get(sub)
        if specs is not None:
            return specs
    return _COMMAND_KEY_SPECS.get(cmd_name_upper)


# ---------------------------------------------------------------------------
# SORT special handling (STORE keyword has "unknown" key_spec in Redis)
# ---------------------------------------------------------------------------


def _parse_sort(cmd_args: tuple[object, ...]) -> RedisAccessResult:
    """Handle SORT / SORT_RO including STORE dest and dynamic BY/GET key dereferences.

    ``BY <pattern>`` (other than ``nosort``) and ``GET <pattern>`` (other than
    ``#``) read arbitrary external keys determined by the elements stored in the
    sorted key at runtime.  Those dynamic key reads cannot be statically named,
    so we mark ``keyspace="write"`` (conservative database-wide conflict).
    """
    if not cmd_args:
        return RedisAccessResult(read_keys=[], write_keys=[], is_transaction_control=False)

    first_key = _arg_str(cmd_args[0])
    write_keys: list[str] = []
    reads_external_keys = False

    i = 1
    while i < len(cmd_args):
        token = _arg_str(cmd_args[i]).upper()
        if token == "BY" and i + 1 < len(cmd_args):
            pattern = _arg_str(cmd_args[i + 1])
            if pattern.lower() != "nosort":
                reads_external_keys = True
            i += 2
        elif token == "GET" and i + 1 < len(cmd_args):
            pattern = _arg_str(cmd_args[i + 1])
            if pattern != "#":
                reads_external_keys = True
            i += 2
        elif token == "LIMIT":
            i += 3
        elif token == "STORE" and i + 1 < len(cmd_args):
            write_keys.append(_arg_str(cmd_args[i + 1]))
            i += 2
        else:
            i += 1
    return RedisAccessResult(
        read_keys=[first_key],
        write_keys=write_keys,
        is_transaction_control=False,
        keyspace="write" if reads_external_keys else None,
    )


# Subcommands of allowlisted parent commands (INFO, CLUSTER) whose output
# depends on the live keyspace contents / cardinality.
_DATA_DEPENDENT_INFO_SECTIONS = frozenset({"KEYSPACE", "ALL", "EVERYTHING", "DEFAULT"})
_DATA_DEPENDENT_CLUSTER_SUBS = frozenset({"GETKEYSINSLOT", "COUNTKEYSINSLOT"})


def _parse_migrate(cmd_args: tuple[object, ...]) -> RedisAccessResult:
    """Parse MIGRATE, skipping AUTH/AUTH2 credential arguments before locating KEYS."""
    keys: list[str] = []
    if len(cmd_args) >= 3:
        first = _arg_str(cmd_args[2])
        if first != "":
            keys.append(first)
    i = 5
    n = len(cmd_args)
    while i < n:
        token = _arg_str(cmd_args[i]).upper()
        if token == "AUTH":
            i += 2
        elif token == "AUTH2":
            i += 3
        elif token == "KEYS":
            keys.extend(_arg_str(k) for k in cmd_args[i + 1 :])
            break
        else:
            i += 1
    return RedisAccessResult(read_keys=list(keys), write_keys=list(keys), is_transaction_control=False)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _keyspace_kind(upper: str, result: RedisAccessResult) -> str | None:
    """Decide the database-wide keyspace intent-lock kind for a command.

    ``"write"`` for whole-keyspace mutations (FLUSHDB/FLUSHALL) and for
    whole-keyspace enumerations (KEYS/SCAN/RANDOMKEY/DBSIZE), ``"read"`` for
    any command that touches specific keys, and ``None`` otherwise
    (transaction control, Lua scripts, pub/sub, and plain server/connection
    commands).

    Key-touching commands take a *read* on the keyspace so ordinary key-key
    traffic stays read-read (no new conflicts).  Everything whose behaviour
    depends on the whole set of keys takes the write side, so it conflicts
    with every concurrent key access — for FLUSH* because it destroys them,
    for an enumeration because a concurrent create or delete changes what it
    returns.
    """
    if result.is_transaction_control and upper not in _EVAL_CMDS and not (result.read_keys or result.write_keys):
        # MULTI/EXEC/DISCARD/UNWATCH carry no keys and execute no keyspace
        # mutation.  WATCH is different: it names the keys it guards, so — like
        # every other key-touching command — it must take a keyspace *read*, or
        # a whole-keyspace mutation (FLUSHDB/FLUSHALL/SWAPDB) that invalidates
        # the watch would share no resource with it and DPOR would prune the
        # racing order (an under-merge / false pass).  Atomic scripts/functions
        # are handled the same way: their declared KEYS need a command-level
        # dependency (including against FLUSH*), even though the command itself
        # remains one indivisible I/O envelope.
        return None
    if result.keyspace == "write":
        return "write"
    if upper in _KEYSPACE_WRITE_CMDS or upper in _KEYSPACE_ENUMERATION_CMDS:
        return "write"
    # Pub/sub channels are not keyspace operations.  Identify them by command
    # name rather than by the ``channel:`` sentinel prefix on their keys, so a
    # real data key literally named ``channel:...`` still takes a keyspace read.
    if upper in _PUBSUB_CMDS:
        return None
    if result.read_keys or result.write_keys:
        return "read"
    return None


def parse_redis_access(cmd_name: str, cmd_args: tuple[object, ...]) -> RedisAccessResult:
    """Classify a Redis command and extract the key(s) it accesses.

    Args:
        cmd_name: The Redis command name (e.g. "GET", "SET", "HSET").
        cmd_args: The command arguments (after the command name).

    Returns:
        A ``RedisAccessResult`` with the read/write key sets and the
        database-wide keyspace intent-lock kind (see ``_keyspace_kind``).
    """
    # Split compound command strings (e.g. "GET foo", "XGROUP CREATE") before
    # uppercasing so embedded keys keep their exact case.
    if " " in cmd_name:
        cmd_word, rest = cmd_name.split(" ", 1)
        upper = cmd_word.upper()
        cmd_args = (rest, *cmd_args)
    else:
        upper = cmd_name.upper()
    result = _parse_redis_access_keys(upper, cmd_args)
    if result.keyspace is None:
        if upper == "INFO" and (
            not cmd_args or any(_arg_str(a).upper() in _DATA_DEPENDENT_INFO_SECTIONS for a in cmd_args)
        ):
            return result._replace(keyspace="write")
        if upper == "CLUSTER" and cmd_args and _arg_str(cmd_args[0]).upper() in _DATA_DEPENDENT_CLUSTER_SUBS:
            return result._replace(keyspace="write")
    # Use the *normalized* command for keyspace classification (compound names
    # like "XGROUP CREATE" are split above, and our keyspace sets only contain
    # single-word commands, so the first word is what matters).
    keyspace = _keyspace_kind(upper, result)
    if keyspace is None:
        return result
    return result._replace(keyspace=keyspace)


def _parse_redis_access_keys(upper: str, cmd_args: tuple[object, ...]) -> RedisAccessResult:
    """Extract read/write key sets for an *uppercased* command (without keyspace tagging)."""
    # Normalize compound command names from redis-py 4.2+ (e.g.
    # "XGROUP CREATE") by splitting the subcommand back into cmd_args.
    if " " in upper:
        parts = upper.split(" ", 1)
        upper = parts[0]
        cmd_args = (parts[1],) + cmd_args

    # --- Transaction control (no keys) ---
    if upper in _TX_CONTROL_CMDS:
        return RedisAccessResult(read_keys=[], write_keys=[], is_transaction_control=True)

    # WATCH — reads keys for conflict detection, flagged as transaction control.
    if upper == "WATCH":
        keys = [_arg_str(a) for a in cmd_args]
        return RedisAccessResult(read_keys=keys, write_keys=[], is_transaction_control=True)

    # EVAL/EVALSHA/FCALL execute as one atomic Redis command, but opposite
    # orders of two scripts touching the same declared KEYS can still produce
    # different results.  Keep the transaction-control marker (the command is
    # indivisible) while reporting declared keys as one command-level access so
    # DPOR explores those orderings.  Read-only variants are known reads;
    # general scripts/functions may write, so classify them conservatively.
    # Note: declared KEYS are trusted by contract (see test_redis_scope_completeness.py);
    # undeclared dynamic key accesses inside Lua/functions are outside static parsing.
    if upper in _EVAL_CMDS:
        keys: list[str] = []
        if len(cmd_args) >= 2:
            try:
                numkeys = max(0, int(_arg_str(cmd_args[1])))
            except (TypeError, ValueError):
                numkeys = 0
            keys = [_arg_str(key) for key in cmd_args[2 : 2 + numkeys]]
        if upper.endswith("_RO"):
            return RedisAccessResult(read_keys=keys, write_keys=[], is_transaction_control=True)
        return RedisAccessResult(read_keys=[], write_keys=keys, is_transaction_control=True)

    # Pub/Sub — channels, not keys.  Prefix with "channel:" to distinguish.
    # Includes sharded pub/sub (SPUBLISH, SSUBSCRIBE, SUNSUBSCRIBE).
    if upper in ("PUBLISH", "SPUBLISH") and cmd_args:
        return RedisAccessResult(
            read_keys=[], write_keys=[f"channel:{_arg_str(cmd_args[0])}"], is_transaction_control=False
        )
    if upper in ("SUBSCRIBE", "PSUBSCRIBE", "SSUBSCRIBE"):
        return RedisAccessResult(
            read_keys=[f"channel:{_arg_str(a)}" for a in cmd_args], write_keys=[], is_transaction_control=False
        )
    if upper in ("UNSUBSCRIBE", "PUNSUBSCRIBE", "SUNSUBSCRIBE"):
        return RedisAccessResult(read_keys=[], write_keys=[], is_transaction_control=False)

    # SORT/SORT_RO — STORE keyword has "unknown" key_spec; use dedicated parser.
    if upper in ("SORT", "SORT_RO"):
        return _parse_sort(cmd_args)

    # MIGRATE — skip AUTH/AUTH2 values before matching the KEYS keyword so a
    # password literally named "KEYS" is never extracted as a Redis key.
    if upper == "MIGRATE":
        return _parse_migrate(cmd_args)

    # Server/connection commands — no key-level conflicts.
    if upper in _NO_KEY_CMDS:
        return RedisAccessResult(read_keys=[], write_keys=[], is_transaction_control=False)

    # --- Generic key-spec extraction ---
    specs = _lookup_key_specs(upper, cmd_args)

    if specs is None:
        # If this is a parent that has subcommand variants (e.g. OBJECT, XGROUP)
        # but the specific subcommand wasn't found, return no keys.
        if upper in _SUBCOMMAND_PARENTS:
            return RedisAccessResult(read_keys=[], write_keys=[], is_transaction_control=False)
        # Truly unknown command with args → conservative fallback: treat first arg as write key.
        if cmd_args:
            return RedisAccessResult(read_keys=[], write_keys=[_arg_str(cmd_args[0])], is_transaction_control=False)
        return RedisAccessResult(read_keys=[], write_keys=[], is_transaction_control=False)

    read_keys: list[str] = []
    write_keys: list[str] = []
    for begin, find, is_read, is_write in specs:
        keys = _extract_keys_from_spec(cmd_args, begin, find)
        if is_read:
            read_keys.extend(keys)
        if is_write:
            write_keys.extend(keys)

    return RedisAccessResult(read_keys=read_keys, write_keys=write_keys, is_transaction_control=False)
