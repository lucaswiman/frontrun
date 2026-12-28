"""Redis client monkey-patching for key-level conflict detection.

Intercepts Redis command execution on major Python Redis clients to
extract key-level read/write sets.  Reports each key as a separate
resource to the I/O reporter, suppressing the coarser endpoint-level
socket I/O reports.

Follows the same monkey-patching pattern as ``_sql_cursor.py``.

Supported sync clients:

* **redis-py** (``redis.Redis``, ``redis.StrictRedis``)

The interception hooks into the low-level ``execute_command`` method
that all high-level Redis methods funnel through, so every Redis
operation is captured regardless of whether the user calls ``r.get()``,
``r.set()``, ``r.hset()``, etc.
"""

from __future__ import annotations

import contextlib
import importlib
import ipaddress
import os
import socket
import weakref
from collections.abc import Callable, Generator, Iterator
from typing import Any

from frontrun import _real_threading as _rt
from frontrun._deadlock import SchedulerAbort
from frontrun._io_detection import EndpointIOSuppression, external_operation_scope, get_io_reporter
from frontrun._io_detection import get_dpor_context as _get_dpor_context
from frontrun._patching import patch_method, restore_patches, wrap_method_metadata
from frontrun._redis_command_data import (
    _COMMAND_KEY_SPECS,
    _EVAL_CMDS,
    _KEYSPACE_ENUMERATION_CMDS,
    _KEYSPACE_WRITE_CMDS,
    _STATELESS_NO_ACCESS_CMDS,
    _TX_CONTROL_CMDS,
)
from frontrun._redis_parsing import _PUBSUB_CMDS, RedisAccessResult, parse_redis_access
from frontrun._redis_patch_registry import SYNC_REDIS_TARGETS

_endpoint_io_suppression = EndpointIOSuppression()
_suppress_tids = _endpoint_io_suppression.tids
_suppress_lock = _endpoint_io_suppression.lock
_suppressed_redis_endpoints: set[str] = set()
_redis_state_lock = _rt.lock()


def suppress_redis_endpoint(client: Any) -> None:
    """Register the Redis client's server endpoint for delayed LD_PRELOAD suppression."""
    from frontrun._io_detection import format_socket_peer_resource_id

    pool = getattr(client, "connection_pool", None)
    if pool is None:
        return
    kwargs = getattr(pool, "connection_kwargs", {})
    path = kwargs.get("path")
    if path is not None:
        raw_path = _redis_arg_text(path)
        candidates = {
            cid
            for p in (raw_path, os.path.realpath(raw_path))
            if (cid := format_socket_peer_resource_id(p)) is not None
        }
        if candidates:
            with _suppress_lock:
                _suppressed_redis_endpoints.update(candidates)
        return
    raw_host = _redis_arg_text(kwargs.get("host", "localhost"))
    port = _redis_arg_text(kwargs.get("port", 6379))
    hosts = [raw_host]
    if raw_host.lower() == "localhost":
        hosts = ["127.0.0.1", "::1"]
    candidates = set()
    for h in hosts:
        cid = format_socket_peer_resource_id((h, port))
        if cid is not None:
            candidates.add(cid)
    if candidates:
        with _suppress_lock:
            _suppressed_redis_endpoints.update(candidates)


def is_redis_endpoint_suppressed(resource_id: str) -> bool:
    """Return True if *resource_id* belongs to a registered Redis endpoint."""
    with _suppress_lock:
        return resource_id in _suppressed_redis_endpoints


def clear_permanent_redis_suppressions() -> None:
    """Clear registered Redis endpoints (call between exploration sessions)."""
    with _suppress_lock:
        _suppressed_redis_endpoints.clear()


# When True, Redis interception forces scheduling points even without
# the IO reporter.  Used during counterexample reproduction to enforce
# the DPOR schedule at Redis command boundaries.  See defect #9.
_redis_replay_mode = False


@contextlib.contextmanager
def _suppress_endpoint_io(*, suppress_native_tid: bool = True) -> Generator[None, None, None]:
    """Suppress duplicate socket I/O in this call's thread/task context."""
    with _endpoint_io_suppression.scope(suppress_native_tid=suppress_native_tid):
        yield


def is_redis_tid_suppressed(tid: int) -> bool:
    """Check if a thread ID is currently suppressed (for LD_PRELOAD bridge)."""
    return _endpoint_io_suppression.is_tid_suppressed(tid)


# ---------------------------------------------------------------------------
# Resource ID construction
# ---------------------------------------------------------------------------


def _safe_utf8_key(key: str) -> str:
    """Return a UTF-8-encodable key representation for binary keys (e.g. ``b'\\xff'``)."""
    try:
        key.encode("utf-8")
        return key
    except UnicodeEncodeError:
        raw = key.encode("utf-8", "surrogateescape")
        return f"\x00bytes:{raw.hex()}"


def _redis_resource_id(key: str, *, db_scope: str | None = None) -> str:
    """Build a resource ID for a Redis key."""
    resource = f"redis:{_safe_utf8_key(key)}"
    if db_scope is not None:
        resource = f"{resource}:db={db_scope}"
    return resource


def _redis_keyspace_resource_id(db_scope: str | None = None) -> str:
    """Build the resource ID for the database-wide keyspace intent-lock.

    FLUSHDB/FLUSHALL take a write here and per-key commands take a read, so
    DPOR detects FLUSH*-vs-key races.  Scoped per database (matching key
    resources) so a flush only conflicts with traffic in the same db.
    """
    return _redis_resource_id("keyspace", db_scope=db_scope)


def _redis_server_keyspace_resource_id(server_scope: str) -> str:
    """Build the server-wide intent resource used to model ``FLUSHALL``."""
    return f"redis:server-keyspace:server={server_scope}"


def _redis_server_pubsub_resource_id(server_scope: str) -> str:
    """Build a server-wide intent resource for overlapping Pub/Sub operations."""
    return f"redis:pubsub:server={server_scope}"


def _redis_arg_text(value: object) -> str:
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "surrogateescape")
    return str(value)


# Cached name → canonical-address resolution.  Identity must be stable for
# a whole session (record and replay resolve to the same string) and must
# never cost a network lookup per access, so each name is resolved at most
# once per process.
_canonical_host_cache: dict[str, str] = {}


def _canonical_host(host: str) -> str:
    """Resolve *host* to a stable canonical server-address string.

    Textual aliases of one server (``localhost`` vs ``127.0.0.1``) must map
    to a single identity — otherwise two clients reaching the same Redis
    instance get disjoint resources and DPOR misses their dependency.
    Resolution picks the lexicographically first resolved address for
    determinism and folds every loopback address to ``127.0.0.1``.  On
    resolution failure the raw string is kept (the previous behavior).
    """
    with _redis_state_lock:
        cached = _canonical_host_cache.get(host)
    if cached is not None:
        return cached
    canonical = host
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        addresses = sorted({str(info[4][0]) for info in infos})
        if addresses:
            canonical = addresses[0]
    except (OSError, UnicodeError):  # unresolvable or non-DNS name → keep raw
        pass
    try:
        if ipaddress.ip_address(canonical).is_loopback:
            canonical = "127.0.0.1"
    except ValueError:
        pass
    with _redis_state_lock:
        _canonical_host_cache[host] = canonical
    return canonical


def _resp_command(*parts: object) -> bytes:
    encoded = [(_redis_arg_text(part)).encode("utf-8", "surrogateescape") for part in parts]
    return (
        b"*"
        + str(len(encoded)).encode()
        + b"\r\n"
        + b"".join(b"$" + str(len(part)).encode() + b"\r\n" + part + b"\r\n" for part in encoded)
    )


def _read_resp(stream: Any) -> Any:
    prefix = stream.read(1)
    line = stream.readline().rstrip(b"\r\n")
    if prefix == b"+":
        return line
    if prefix == b"-":
        raise RuntimeError(line.decode("utf-8", "replace"))
    if prefix == b":":
        return int(line)
    if prefix == b"$":
        length = int(line)
        if length < 0:
            return None
        value = stream.read(length)
        stream.read(2)
        return value
    if prefix == b"*":
        length = int(line)
        return [_read_resp(stream) for _ in range(max(0, length))]
    raise RuntimeError("invalid Redis response while resolving unix-socket identity")


def _query_unix_socket_tcp_port(path: str, connection_kwargs: dict[str, Any]) -> str | None:
    """Ask the Redis server behind *path* for its TCP port."""
    if not hasattr(socket, "AF_UNIX"):
        return None
    try:
        with _suppress_endpoint_io(), contextlib.closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as sock:
            sock.settimeout(1.0)
            sock.connect(path)
            with sock.makefile("rb") as stream:
                password = connection_kwargs.get("password")
                username = connection_kwargs.get("username")
                if password is not None:
                    auth = ("AUTH", username, password) if username is not None else ("AUTH", password)
                    sock.sendall(_resp_command(*auth))
                    _read_resp(stream)

                # CONFIG is the most direct source.  INFO SERVER covers
                # CONFIG-renamed/disabled deployments and exposes tcp_port.
                try:
                    sock.sendall(_resp_command("CONFIG", "GET", "port"))
                    response = _read_resp(stream)
                    if isinstance(response, list) and len(response) >= 2:
                        port = _redis_arg_text(response[1])
                        if port.isdigit():
                            return port
                except RuntimeError:
                    pass

                try:
                    sock.sendall(_resp_command("INFO", "SERVER"))
                    response = _read_resp(stream)
                    if isinstance(response, bytes):
                        for line in response.splitlines():
                            if line.startswith(b"tcp_port:"):
                                port = line.partition(b":")[2].decode("ascii", "replace")
                                if port.isdigit():
                                    return port
                except RuntimeError:
                    pass
    except (OSError, RuntimeError, ValueError):
        return None
    return None


# Unix-socket pools carry no host/port.  Resolve each socket path once to the
# TCP identity of the server behind it (CONFIG GET port over the socket
# itself) so a unix-socket client and a TCP client reaching the same server
# share resources.  On any failure keep a distinct per-path identity rather
# than the old localhost:6379 default, which claimed an endpoint the socket
# never touches.  Cached per real path: deterministic within a session, no
# per-access I/O.
_unix_path_server_parts: dict[str, tuple[str, str]] = {}


def _unix_socket_server_parts(path: str, connection_kwargs: dict[str, Any]) -> tuple[str, str]:
    real_path = os.path.realpath(path)
    with _redis_state_lock:
        cached = _unix_path_server_parts.get(real_path)
    if cached is None:
        tcp_port = _query_unix_socket_tcp_port(real_path, connection_kwargs)
        if tcp_port is None:
            raise RuntimeError(
                "frontrun could not determine the Redis unix-socket server identity; "
                "allow AUTH plus CONFIG GET port or INFO SERVER so unix and TCP aliases cannot be modeled as independent"
            )
        cached = ("localhost", tcp_port) if tcp_port != "0" else (f"unix:{real_path}", "0")
        with _redis_state_lock:
            _unix_path_server_parts[real_path] = cached
    return cached


# Live SELECT tracking: ``connection_kwargs["db"]`` goes stale once a client
# issues SELECT, so later commands would be attributed to the wrong database
# (a missed dependency).  A single-connection client switches exactly; on a
# pooled client only one pooled connection switched, so the configured and
# selected databases are all kept as candidates (sound over-approximation).
# State lives on the client object itself when possible; the id-keyed
# registries (weakref-evicted, mirroring
# ``_sql_db_scope._register_connection_db_scope``) are a fallback for
# non-settable clients.  A client that is neither settable nor weakref-able
# stays untracked: id() values are reusable, and a bare id-keyed entry would
# hand a dead client's database to whatever object next occupies the address.
_EXACT_DB_ATTR = "_frontrun_selected_db"
_POSSIBLE_DBS_ATTR = "_frontrun_possible_dbs"
_WATCHED_KEYS_ATTR = "_frontrun_watched_keys"
_IN_MULTI_ATTR = "_frontrun_in_multi"
_QUEUED_SELECTS_ATTR = "_frontrun_queued_selects"
_client_exact_dbs: dict[int, str] = {}
_client_possible_dbs: dict[int, set[str]] = {}
_client_watched_keys: dict[int, set[str]] = {}
_client_in_multi: dict[int, bool] = {}
_client_queued_selects: dict[int, list[object]] = {}


def _set_client_scope_state(client: Any, attr: str, registry: dict[int, Any], value: Any) -> bool:
    """Attach SELECT state to *client*; return False if it cannot be tracked safely."""
    try:
        setattr(client, attr, value)
        return True
    except (AttributeError, TypeError):
        pass
    key = id(client)
    try:
        weakref.finalize(client, _evict_registry_key, registry, key)
    except TypeError:
        return False
    with _redis_state_lock:
        registry[key] = value
    return True


def _evict_registry_key(registry: dict[int, Any], key: int) -> None:
    with _redis_state_lock:
        registry.pop(key, None)


def _get_client_scope_state(client: Any, attr: str, registry: dict[int, Any]) -> Any:
    value = getattr(client, attr, None)
    if value is not None:
        return value
    with _redis_state_lock:
        return registry.get(id(client))


def _record_client_select(client: Any, db: object) -> None:
    """Record a live SELECT so later accesses land in the right database scope."""
    db_text = _redis_arg_text(db)
    conn = getattr(client, "connection", None)
    if conn is not None:  # single_connection_client: store on the shared connection so pipelines see it
        _set_client_scope_state(conn, _EXACT_DB_ATTR, _client_exact_dbs, db_text)
        _set_client_scope_state(client, _EXACT_DB_ATTR, _client_exact_dbs, db_text)
        return
    _record_client_select_candidate(client, db_text)


def _record_client_select_candidate(client: Any, db: object) -> None:
    """Conservatively add a possible DB to the shared connection pool."""
    owner = getattr(client, "connection_pool", None) or client
    db_text = _redis_arg_text(db)
    with _redis_state_lock:
        possible = _get_client_scope_state_unlocked(owner, _POSSIBLE_DBS_ATTR, _client_possible_dbs)
        if possible is None:
            possible = set()
            if not _set_client_scope_state_unlocked(owner, _POSSIBLE_DBS_ATTR, _client_possible_dbs, possible):
                return
        possible.add(db_text)


def _get_client_scope_state_unlocked(client: Any, attr: str, registry: dict[int, Any]) -> Any:
    value = getattr(client, attr, None)
    if value is not None:
        return value
    return registry.get(id(client))


def _set_client_scope_state_unlocked(client: Any, attr: str, registry: dict[int, Any], value: Any) -> bool:
    try:
        setattr(client, attr, value)
        return True
    except (AttributeError, TypeError):
        pass
    key = id(client)
    try:
        weakref.finalize(client, _evict_registry_key, registry, key)
    except TypeError:
        return False
    registry[key] = value
    return True


def _get_redis_scope_parts(client: Any) -> tuple[str, str, str] | None:
    """Extract ``(host, port, database)`` strings from a Redis client."""
    pool = getattr(client, "connection_pool", None)
    if pool is None:
        return None
    kwargs = getattr(pool, "connection_kwargs", {})
    conn = getattr(client, "connection", None)
    exact_db = _get_client_scope_state(conn, _EXACT_DB_ATTR, _client_exact_dbs) if conn is not None else None
    if not isinstance(exact_db, str):
        exact_db = _get_client_scope_state(client, _EXACT_DB_ATTR, _client_exact_dbs)
    db = exact_db if isinstance(exact_db, str) else _redis_arg_text(kwargs.get("db", 0))
    path = kwargs.get("path")
    if path is not None:
        host, port = _unix_socket_server_parts(_redis_arg_text(path), kwargs)
        return host, port, db
    host = _redis_arg_text(kwargs.get("host", "localhost"))
    port = _redis_arg_text(kwargs.get("port", 6379))
    return host, port, db


def _format_redis_db_scope(host: object, port: object, db: object) -> str:
    return f"redis:{_canonical_host(_redis_arg_text(host))}:{_redis_arg_text(port)}/{_redis_arg_text(db)}"


def _format_redis_server_scope(host: object, port: object) -> str:
    return f"redis:{_canonical_host(_redis_arg_text(host))}:{_redis_arg_text(port)}"


def _get_redis_db_scope(client: Any) -> str | None:
    """Extract a stable database scope from a Redis client object."""
    parts = _get_redis_scope_parts(client)
    return _format_redis_db_scope(*parts) if parts is not None else None


def _find_redis_option(cmd_args: tuple[object, ...], option: str) -> object | None:
    """Return a COPY option value after its required source/destination keys."""
    for index, arg in enumerate(cmd_args[2:-1], start=2):
        value = _redis_arg_text(arg)
        if value.upper() == option:
            return cmd_args[index + 1]
    return None


def _parse_migrate_options(cmd_args: tuple[object, ...]) -> tuple[bool, dict[str, Any]]:
    """Parse MIGRATE options without treating credentials or keys as flags."""
    copy = False
    connection_kwargs: dict[str, Any] = {}
    tail = cmd_args[5:]
    index = 0
    while index < len(tail):
        option = _redis_arg_text(tail[index]).upper()
        if option == "KEYS":
            break
        if option == "COPY":
            copy = True
            index += 1
        elif option == "AUTH" and index + 1 < len(tail):
            connection_kwargs["password"] = tail[index + 1]
            index += 2
        elif option == "AUTH2" and index + 2 < len(tail):
            connection_kwargs["username"] = tail[index + 1]
            connection_kwargs["password"] = tail[index + 2]
            index += 3
        else:
            index += 1
    return copy, connection_kwargs


def _migrate_destination_scope(cmd_args: tuple[object, ...], *, connection_kwargs: dict[str, Any] | None = None) -> str:
    """Resolve MIGRATE's TCP or port-0 Unix-socket destination scope."""
    host, port, _key, db = cmd_args[:4]
    if _redis_arg_text(port) != "0":
        return _format_redis_db_scope(host, port, db)

    if connection_kwargs is None:
        _copy, connection_kwargs = _parse_migrate_options(cmd_args)
    resolved_host, resolved_port = _unix_socket_server_parts(_redis_arg_text(host), connection_kwargs)
    return _format_redis_db_scope(resolved_host, resolved_port, db)


# ---------------------------------------------------------------------------
# Pipeline command parsing
# ---------------------------------------------------------------------------


def _iter_pipeline_commands(pipeline: Any) -> Iterator[tuple[str, tuple[Any, ...]]]:
    """Yield ``(command_name, command_args)`` from a Redis pipeline."""
    command_stack = getattr(pipeline, "command_stack", [])
    for cmd in command_stack:
        # redis-py Pipeline stores commands as PipelineCommand or tuples.
        if hasattr(cmd, "args"):
            cmd_args_full = cmd.args
        elif isinstance(cmd, (list, tuple)):
            cmd_args_full = cmd[0] if cmd and isinstance(cmd[0], (list, tuple)) else cmd
        else:
            continue
        if cmd_args_full:
            cmd_name = _redis_arg_text(cmd_args_full[0])
            cmd_cmd_args = tuple(cmd_args_full[1:])
            yield cmd_name, cmd_cmd_args


def _watch_owners(client: Any) -> list[Any]:
    owners: list[Any] = []
    conn = getattr(client, "connection", None)
    if conn is not None:
        owners.append(conn)
    pool = getattr(client, "connection_pool", None)
    if pool is not None:
        owners.append(pool)
    if not owners:
        owners.append(client)
    return owners


def _record_watched_keys(client: Any, keys: list[str]) -> None:
    if not keys:
        return
    owner = getattr(client, "connection", None) or getattr(client, "connection_pool", None) or client
    with _redis_state_lock:
        watched = _get_client_scope_state_unlocked(owner, _WATCHED_KEYS_ATTR, _client_watched_keys)
        if watched is None:
            watched = set()
            if not _set_client_scope_state_unlocked(owner, _WATCHED_KEYS_ATTR, _client_watched_keys, watched):
                return
        watched.update(keys)


def _get_watched_keys(client: Any) -> list[str]:
    if client is None:
        return []
    keys: set[str] = set()
    with _redis_state_lock:
        for owner in _watch_owners(client):
            watched = _get_client_scope_state_unlocked(owner, _WATCHED_KEYS_ATTR, _client_watched_keys)
            if watched:
                keys.update(watched)
    return sorted(keys)


def _clear_watched_keys(client: Any) -> None:
    if client is None:
        return
    with _redis_state_lock:
        for owner in _watch_owners(client):
            watched = _get_client_scope_state_unlocked(owner, _WATCHED_KEYS_ATTR, _client_watched_keys)
            if watched is not None:
                watched.clear()


def _multi_owner(client: Any) -> Any:
    return getattr(client, "connection", None) or client


def _get_in_multi(client: Any) -> bool:
    owner = _multi_owner(client)
    return bool(_get_client_scope_state(owner, _IN_MULTI_ATTR, _client_in_multi))


def _set_in_multi(client: Any, value: bool) -> None:
    owner = _multi_owner(client)
    _set_client_scope_state(owner, _IN_MULTI_ATTR, _client_in_multi, value)


def _append_queued_select(client: Any, db: object) -> None:
    owner = _multi_owner(client)
    with _redis_state_lock:
        queued = _get_client_scope_state_unlocked(owner, _QUEUED_SELECTS_ATTR, _client_queued_selects)
        if queued is None:
            queued = []
            if not _set_client_scope_state_unlocked(owner, _QUEUED_SELECTS_ATTR, _client_queued_selects, queued):
                return
        queued.append(db)


def _drain_queued_selects(client: Any) -> list[object]:
    owner = _multi_owner(client)
    with _redis_state_lock:
        queued = _get_client_scope_state_unlocked(owner, _QUEUED_SELECTS_ATTR, _client_queued_selects)
        if not queued:
            return []
        drained = list(queued)
        queued.clear()
        return drained


def _update_client_state_after_command(client: Any, cmd_name: str, cmd_args: tuple[Any, ...], result: Any) -> None:
    """Update live SELECT, MULTI/DISCARD/EXEC, and WATCH state after command execution."""
    upper_first = cmd_name.upper().split(" ", 1)[0]
    if upper_first == "MULTI":
        _set_in_multi(client, True)
        _drain_queued_selects(client)
    elif upper_first == "DISCARD":
        _set_in_multi(client, False)
        _drain_queued_selects(client)
        _clear_watched_keys(client)
    elif upper_first == "EXEC":
        queued_selects = _drain_queued_selects(client)
        _set_in_multi(client, False)
        _clear_watched_keys(client)
        if queued_selects and isinstance(result, (list, tuple)):
            for db_arg in queued_selects:
                _record_client_select_candidate(client, db_arg)
    elif upper_first == "WATCH" and cmd_args:
        _record_watched_keys(client, [_redis_arg_text(a) for a in _normalize_cmd_args_encoding(client, cmd_args)])
    elif upper_first == "UNWATCH":
        _clear_watched_keys(client)
    elif upper_first == "SELECT" and cmd_args:
        # SELECT inside MULTI returns QUEUED and only takes effect on EXEC.
        if result in (b"QUEUED", "QUEUED") or _get_in_multi(client):
            _append_queued_select(client, cmd_args[0])
        else:
            _record_client_select(client, cmd_args[0])
    elif upper_first == "RESET":
        _set_in_multi(client, False)
        _drain_queued_selects(client)
        _clear_watched_keys(client)
        _record_client_select_candidate(client, 0)


def _normalize_cmd_args_encoding(client: Any, cmd_args: tuple[object, ...]) -> tuple[object, ...]:
    """Encode ``str`` arguments using the client's configured wire encoding when non-UTF-8."""
    if client is None:
        return cmd_args
    pool = getattr(client, "connection_pool", None)
    if pool is None:
        return cmd_args
    kwargs = getattr(pool, "connection_kwargs", {})
    encoding = kwargs.get("encoding")
    if not isinstance(encoding, str) or encoding.lower().replace("_", "-") in ("utf-8", "utf8"):
        return cmd_args
    out: list[object] = []
    for arg in cmd_args:
        if isinstance(arg, str):
            try:
                out.append(arg.encode(encoding))
                continue
            except (LookupError, UnicodeEncodeError):
                pass
        out.append(arg)
    return tuple(out)


def _report_pipeline_commands(pipeline: Any) -> bool:
    """Parse a redis Pipeline's command_stack and report all queued accesses.

    Returns ``True`` if any command was reported to the I/O layer.
    """
    reported = False
    watched = _get_watched_keys(pipeline)
    if watched:
        reporter = get_io_reporter()
        if reporter is not None:
            scope_parts = _get_redis_scope_parts(pipeline)
            db_scope = _format_redis_db_scope(*scope_parts) if scope_parts is not None else None
            extra_scopes: list[str] = []
            if scope_parts is not None:
                possible_owner = getattr(pipeline, "connection_pool", None) or pipeline
                with _redis_state_lock:
                    raw_possible = _get_client_scope_state_unlocked(
                        possible_owner, _POSSIBLE_DBS_ATTR, _client_possible_dbs
                    )
                    possible_dbs = set(raw_possible) if raw_possible else None
                if possible_dbs:
                    candidate = {_format_redis_db_scope(scope_parts[0], scope_parts[1], d) for d in possible_dbs}
                    candidate.discard(db_scope)
                    extra_scopes = sorted(candidate)
            for key in watched:
                reporter(_redis_resource_id(key, db_scope=db_scope), "read")
                for extra_scope in extra_scopes:
                    reporter(_redis_resource_id(key, db_scope=extra_scope), "read")
            reporter(_redis_keyspace_resource_id(db_scope=db_scope), "read")
            for extra_scope in extra_scopes:
                reporter(_redis_keyspace_resource_id(db_scope=extra_scope), "read")
            reported = True
    for cmd_name, cmd_args in _iter_pipeline_commands(pipeline):
        upper_first = cmd_name.upper().split(" ", 1)[0]
        if upper_first == "SELECT" and cmd_args:
            # Pipeline execution can partially succeed before raising, and
            # redis-py may return per-command errors.  Retaining both the old
            # and candidate DB on the shared pool is the sound fail-closed
            # model when the exact outcome is unavailable here.
            _record_client_select_candidate(pipeline, cmd_args[0])
        elif upper_first == "RESET":
            # RESET returns the connection to the default database.
            _record_client_select_candidate(pipeline, 0)
        if _report_redis_access(cmd_name, cmd_args, client=pipeline):
            reported = True
    return reported


# ---------------------------------------------------------------------------
# Coarse-by-default fallback classification
# ---------------------------------------------------------------------------

# Commands with explicit modeling that is not driven by the key-spec table:
# transaction control, atomic scripts (declared KEYS), pub/sub channels,
# database-wide keyspace intents, SORT's dedicated parser, live-SELECT scope
# tracking, and the curated stateless allowlist.  Membership here (or in
# ``_COMMAND_KEY_SPECS``) is the *positive evidence* required for narrow
# scoping; anything else defaults to the coarse conservative access.
_RECOGNIZED_NO_SPEC_CMDS: frozenset[str] = (
    _TX_CONTROL_CMDS
    | _EVAL_CMDS
    | _PUBSUB_CMDS
    | _KEYSPACE_WRITE_CMDS
    | _KEYSPACE_ENUMERATION_CMDS
    | _STATELESS_NO_ACCESS_CMDS
    | frozenset({"WATCH", "SELECT", "PUBSUB", "SORT", "SORT_RO"})
)


def _needs_coarse_fallback(cmd_name: str, cmd_args: tuple[object, ...], access: RedisAccessResult) -> bool:
    """Whether a command must fall back to the coarse conservative access.

    Soundness invariant: over-merging is allowed, under-merging is forbidden.
    Narrow scoping (specific keys, or legitimately zero accesses) requires
    positive evidence — the command must be explicitly modeled or on the
    curated stateless allowlist.  Everything else (a command missing from the
    table, an unmodeled subcommand, a modeled command whose key extraction
    failed, a script declaring zero KEYS) is treated as a database-wide plus
    server-wide keyspace WRITE so a missed dependency can never falsely
    certify a buggy interleaving as a pass.
    """
    upper = cmd_name.upper()
    # Normalize compound command names from redis-py 4.2+ ("OBJECT ENCODING"),
    # mirroring _redis_parsing._parse_redis_access_keys.
    if " " in upper:
        first, rest = upper.split(" ", 1)
        cmd_args = (rest, *cmd_args)
        upper = first

    if upper in _STATELESS_NO_ACCESS_CMDS or upper in ("SELECT", "INFO"):
        # Stateless by curation; SELECT's state effect is fully captured by
        # live db-scope tracking (_record_client_select), and INFO's section
        # sensitivity (bare INFO / KEYSPACE / ALL -> keyspace="write"; CPU /
        # SERVER -> no access) is explicitly modeled in parse_redis_access().
        return False

    recognized = upper in _RECOGNIZED_NO_SPEC_CMDS or upper in _COMMAND_KEY_SPECS
    if not recognized and cmd_args:
        # Subcommand dispatch ("OBJECT ENCODING", "MEMORY USAGE", ...).  An
        # unmodeled subcommand of a modeled parent stays unrecognized.
        recognized = f"{upper} {_redis_arg_text(cmd_args[0]).upper()}" in _COMMAND_KEY_SPECS
    if not recognized:
        return True

    if access.read_keys or access.write_keys or access.keyspace is not None:
        return False  # positive evidence: extraction succeeded

    # Recognized command that produced zero accesses.  Legitimate only for
    # pub/sub (covered by the server-wide pub/sub intent resource) and plain
    # transaction control; EVAL-family commands declaring zero KEYS may still
    # touch anything and must go coarse, as must key-spec commands whose
    # extraction failed (e.g. XREAD without STREAMS).
    if upper in _PUBSUB_CMDS or upper == "PUBSUB":
        return False
    if access.is_transaction_control and upper not in _EVAL_CMDS:
        return False
    return True


# ---------------------------------------------------------------------------
# Core interception
# ---------------------------------------------------------------------------


def _report_redis_access(
    cmd_name: str,
    cmd_args: tuple[object, ...],
    *,
    client: Any = None,
) -> bool:
    """Parse a Redis command and report key accesses to the per-thread reporter.

    Returns ``True`` if any Redis-level reporting was performed (which means
    endpoint-level I/O should be suppressed for the subsequent Redis call).
    """
    upper = cmd_name.upper().split(" ", 1)[0]

    reporter = get_io_reporter()
    if reporter is None:
        return False

    norm_args = _normalize_cmd_args_encoding(client, cmd_args)
    access = parse_redis_access(cmd_name, norm_args)
    # Unknown/unparseable commands must not default to zero accesses or a
    # silently-narrow scope: anything without positive modeling evidence gets
    # a coarse conservative database-wide + server-wide keyspace write below.
    coarse = _needs_coarse_fallback(cmd_name, norm_args, access)

    # Raw EXEC checks any previously WATCHed keys for concurrent modifications.
    if upper == "EXEC" and client is not None:
        watched = _get_watched_keys(client)
        if watched:
            access = access._replace(read_keys=list(dict.fromkeys((*access.read_keys, *watched))), keyspace="read")

    # Transaction control — no key-level reporting needed.
    if not coarse and access.is_transaction_control and not access.read_keys and not access.write_keys:
        return True  # Still suppress endpoint I/O for protocol overhead.

    if (
        not coarse
        and not access.read_keys
        and not access.write_keys
        and access.keyspace is None
        and upper not in _PUBSUB_CMDS
        and upper != "PUBSUB"
    ):
        return False

    scope_parts = _get_redis_scope_parts(client) if client is not None else None
    db_scope = _format_redis_db_scope(*scope_parts) if scope_parts is not None else None

    key_accesses: list[tuple[str, str, str | None]] = []
    keyspace_accesses: set[tuple[str | None, str]] = set()

    migrate_dest_scope: str | None = None
    if upper == "COPY" and len(cmd_args) >= 2:
        destination_scope = db_scope
        destination_db = _find_redis_option(cmd_args, "DB")
        if scope_parts is not None and destination_db is not None:
            destination_scope = _format_redis_db_scope(scope_parts[0], scope_parts[1], destination_db)
        key_accesses.append((access.read_keys[0], "read", db_scope))
        key_accesses.append((access.write_keys[0], "write", destination_scope))
    elif upper == "MOVE" and len(cmd_args) >= 2:
        destination_scope = db_scope
        if scope_parts is not None:
            destination_scope = _format_redis_db_scope(scope_parts[0], scope_parts[1], cmd_args[1])
        key = access.write_keys[0]
        key_accesses.extend(((key, "read", db_scope), (key, "write", db_scope), (key, "write", destination_scope)))
    elif upper == "MIGRATE" and len(cmd_args) >= 4:
        key_accesses.extend((key, "read", db_scope) for key in access.read_keys)
        migrate_keys = list(dict.fromkeys((*access.read_keys, *access.write_keys)))
        copy, connection_kwargs = _parse_migrate_options(cmd_args)
        if not copy:
            key_accesses.extend((key, "write", db_scope) for key in migrate_keys)
        migrate_dest_scope = _migrate_destination_scope(cmd_args, connection_kwargs=connection_kwargs)
        key_accesses.extend((key, "write", migrate_dest_scope) for key in migrate_keys)
        if coarse:
            keyspace_accesses.add((db_scope, "write"))
            keyspace_accesses.add((migrate_dest_scope, "write"))
    elif upper in _PUBSUB_CMDS:
        channel_scope = _format_redis_server_scope(scope_parts[0], scope_parts[1]) if scope_parts is not None else None
        key_accesses.extend((key, "read", channel_scope) for key in access.read_keys)
        key_accesses.extend((key, "write", channel_scope) for key in access.write_keys)
        if channel_scope is not None:
            # Pattern subscriptions overlap dynamically named channels, and
            # zero-argument unsubscribe affects an unknown set. Keep exact
            # channel resources, plus this conservative server-wide intent.
            pubsub_kind = "write" if upper in {"PUBLISH", "SPUBLISH"} else "read"
            reporter(_redis_server_pubsub_resource_id(channel_scope), pubsub_kind)
    elif upper == "PUBSUB":
        if scope_parts is not None:
            reporter(
                _redis_server_pubsub_resource_id(_format_redis_server_scope(scope_parts[0], scope_parts[1])),
                "write",
            )
    elif upper == "SWAPDB":
        if len(cmd_args) >= 2 and scope_parts is not None:
            keyspace_accesses.add((_format_redis_db_scope(scope_parts[0], scope_parts[1], cmd_args[0]), "write"))
            keyspace_accesses.add((_format_redis_db_scope(scope_parts[0], scope_parts[1], cmd_args[1]), "write"))
        else:
            keyspace_accesses.add((db_scope, "write"))
    else:
        key_accesses.extend((key, "read", db_scope) for key in access.read_keys)
        key_accesses.extend((key, "write", db_scope) for key in access.write_keys)
        if access.keyspace is not None:
            keyspace_accesses.add((db_scope, access.keyspace))
        if coarse:
            # Conservative fallback: a database-wide keyspace WRITE conflicts
            # with every key access in the database (per-key commands take a
            # keyspace read), and the server-wide write below covers other
            # databases on the same server.  Any heuristic key access parsed
            # above is kept as an over-approximation.
            keyspace_accesses.add((db_scope, "write"))

    for key, kind, scope in key_accesses:
        reporter(_redis_resource_id(key, db_scope=scope), kind)
        if access.keyspace is not None:
            keyspace_accesses.add((scope, "read"))

    for scope, kind in sorted(keyspace_accesses, key=lambda item: (item[0] or "", item[1])):
        reporter(_redis_keyspace_resource_id(db_scope=scope), kind)

    # A pooled client that issued SELECT may run any command on either the
    # configured or a selected database (only one pooled connection actually
    # switched).  Mirror the primary-scope accesses into every candidate
    # scope so no ordering is missed (sound over-approximation).
    if client is not None and scope_parts is not None:
        possible_owner = getattr(client, "connection_pool", None) or client
        with _redis_state_lock:
            raw_possible = _get_client_scope_state_unlocked(possible_owner, _POSSIBLE_DBS_ATTR, _client_possible_dbs)
            possible_dbs = set(raw_possible) if raw_possible else None
        if possible_dbs:
            candidate_scopes = {
                _format_redis_db_scope(scope_parts[0], scope_parts[1], candidate_db) for candidate_db in possible_dbs
            }
            candidate_scopes.discard(db_scope)
            for extra_scope in sorted(candidate_scopes):
                for key, kind, scope in key_accesses:
                    if scope == db_scope:
                        reporter(_redis_resource_id(key, db_scope=extra_scope), kind)
                for scope, kind in sorted(keyspace_accesses, key=lambda item: (item[0] or "", item[1])):
                    if scope == db_scope:
                        reporter(_redis_keyspace_resource_id(db_scope=extra_scope), kind)

    # FLUSHALL mutates every database on a server.  A server-wide intent
    # resource keeps ordinary traffic read-read while making FLUSHALL conflict
    # with accesses from clients selected into any database on that server.
    server_scopes: set[str] = set()
    for scope, _kind in keyspace_accesses:
        if scope is not None:
            server_scopes.add(scope.rsplit("/", 1)[0])
    if migrate_dest_scope is not None:
        server_scopes.add(migrate_dest_scope.rsplit("/", 1)[0])
    elif upper == "MIGRATE" and len(cmd_args) >= 2 and _redis_arg_text(cmd_args[1]) != "0":
        server_scopes.add(_format_redis_server_scope(cmd_args[0], cmd_args[1]))
    # Coarse commands could be FLUSHALL-shaped (blast radius unknown), so they
    # also take the server-wide write.
    server_kind = "write" if upper == "FLUSHALL" or coarse else "read"
    for server_scope in sorted(server_scopes):
        reporter(_redis_server_keyspace_resource_id(server_scope), server_kind)

    return True


def _replay_needs_scheduling_point(
    access: RedisAccessResult, cmd_name: str | None = None, cmd_args: tuple[object, ...] = ()
) -> bool:
    """Whether a Redis command needs a replay scheduling point.

    Mirrors the exact condition under which ``_report_redis_access`` returns
    ``True`` so exploration and replay create identical scheduling points.
    """
    if access.read_keys or access.write_keys or access.keyspace is not None or access.is_transaction_control:
        return True
    if cmd_name is None:
        return False
    upper = cmd_name.upper().split(" ", 1)[0]
    if upper in _PUBSUB_CMDS or upper == "PUBSUB":
        return True
    return _needs_coarse_fallback(cmd_name, cmd_args, access)


def _parse_and_report_execute_command(
    args: tuple[Any, ...],
    client: Any,
) -> tuple[str, tuple[Any, ...], bool] | None:
    """Parse ``execute_command`` *args* and report key accesses.

    Returns ``(cmd_name, cmd_args, reported)`` for the command, or ``None``
    if *args* is empty (in which case the caller should pass through to the
    original method without any reporting).  Shared by the sync and async
    ``execute_command`` interceptors.
    """
    if not args:
        return None
    first = args[0]
    request_name = getattr(first, "name", None) if len(args) == 1 else None
    serialized_arguments = getattr(first, "serialized_arguments", None) if request_name is not None else None
    if isinstance(request_name, (str, bytes, bytearray, memoryview)) and isinstance(
        serialized_arguments, (tuple, list)
    ):
        # coredis >=6 passes one CommandRequest to execute_command.  Its repr
        # contains a run-specific address, so treating it as the command name
        # makes every physical command look independent and breaks replay.
        cmd_name = _redis_arg_text(request_name)
        cmd_args = tuple(serialized_arguments)
    else:
        cmd_name = _redis_arg_text(first)
        cmd_args = args[1:]
    reported = _report_redis_access(cmd_name, cmd_args, client=client)
    return cmd_name, cmd_args, reported


def _run_sync_dpor_envelope(
    execute_fn: Callable[[], Any],
    resource_id: str,
    reported: bool,
    needs_scheduling_point: bool,
) -> Any:
    """Run *execute_fn* inside the sync DPOR scheduling envelope.

    Bookends the call with ``before_io`` / ``after_io`` when
    *needs_scheduling_point* is True, and suppresses endpoint-level I/O
    when *reported* is True.  Shared by ``_intercept_execute_command``
    and ``_intercept_pipeline_execute``.
    """
    dpor_ctx = None
    if needs_scheduling_point:
        dpor_ctx = _get_dpor_context()
        if dpor_ctx is not None and dpor_ctx[0].before_io(dpor_ctx[1], resource_id) is False:
            # An explicit False means the scheduler denied the boundary;
            # running the command anyway would mutate real Redis outside any
            # schedule.
            raise SchedulerAbort("scheduler aborted before Redis execution")

    try:
        if reported:
            with _suppress_endpoint_io():
                return execute_fn()
        else:
            return execute_fn()
    finally:
        if dpor_ctx is not None:
            dpor_ctx[0].after_io(dpor_ctx[1], resource_id)


def _intercept_execute_command(
    original_method: Any,
    self: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    if not args:
        return original_method(self, *args, **kwargs)
    with external_operation_scope():
        return _intercept_execute_command_scoped(original_method, self, *args, **kwargs)


def _intercept_execute_command_scoped(
    original_method: Any,
    self: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Intercept redis.Redis.execute_command to report key-level accesses."""
    parsed = _parse_and_report_execute_command(args, self)
    if parsed is None:
        return original_method(self, *args, **kwargs)

    cmd_name, cmd_args, reported = parsed
    if reported:
        suppress_redis_endpoint(self)

    # In replay mode (defect #9 fix), force a scheduling point even
    # without IO reporting so the replay scheduler can enforce the
    # interleaving at Redis command boundaries.  Only do this for
    # data commands (those that have keys), not connection-setup
    # commands (AUTH, SELECT, CLIENT SETNAME, etc.) which didn't
    # create scheduling points during exploration.
    needs_scheduling_point = reported
    if not needs_scheduling_point and _redis_replay_mode:
        access = parse_redis_access(cmd_name, cmd_args)
        needs_scheduling_point = _replay_needs_scheduling_point(access, cmd_name, cmd_args)

    # Build a structured resource ID for IO-anchored replay.  Fields are
    # joined with the unit separator (\x1f) so the replay scheduler can
    # split them unambiguously (keys and db scopes may contain colons).
    # The key field may embed run-specific random values (UUIDs, ULIDs
    # from e.g. redis-om primary keys); _IOAnchoredReplayScheduler
    # canonicalises it via bijective rebinding so replays whose setup()
    # generates fresh keys still match the recorded anchors.
    resource_id = ""
    if needs_scheduling_point:
        db_scope = _get_redis_db_scope(self) or ""
        first_key = _redis_arg_text(cmd_args[0]) if cmd_args else ""
        resource_id = "\x1f".join(("redis", cmd_name, first_key, db_scope))

    result = _run_sync_dpor_envelope(
        lambda: original_method(self, *args, **kwargs),
        resource_id,
        reported,
        needs_scheduling_point,
    )
    _update_client_state_after_command(self, cmd_name, cmd_args, result)
    return result


def _intercept_pipeline_execute(
    original_method: Any,
    self: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    with external_operation_scope():
        return _intercept_pipeline_execute_scoped(original_method, self, *args, **kwargs)


def _intercept_pipeline_execute_scoped(
    original_method: Any,
    self: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Intercept redis.Pipeline.execute to report all queued commands."""
    reported = _report_pipeline_commands(self)
    if reported:
        suppress_redis_endpoint(self)

    # In replay mode (defect #9 fix), force a scheduling point even
    # without IO reporting so the replay scheduler can enforce the
    # interleaving at Redis command boundaries.  Without this, pipeline
    # commands (used by get_many/set_many in e.g. Flask-Caching @memoize)
    # silently skip their scheduling points during replay, causing the
    # schedule to misalign.  See defect #10.
    needs_scheduling_point = reported
    if not needs_scheduling_point and _redis_replay_mode:
        needs_scheduling_point = any(
            _replay_needs_scheduling_point(parse_redis_access(cmd_name, cmd_args), cmd_name, cmd_args)
            for cmd_name, cmd_args in _iter_pipeline_commands(self)
        )

    try:
        return _run_sync_dpor_envelope(
            lambda: original_method(self, *args, **kwargs),
            "redis:PIPELINE",
            reported,
            needs_scheduling_point,
        )
    finally:
        _clear_watched_keys(self)


# ---------------------------------------------------------------------------
# Global patching state
# ---------------------------------------------------------------------------

_redis_patched = False
_redis_patch_lock = _rt.lock()
_PATCHES: list[tuple[Any, str, Any]] = []
_ORIGINAL_METHODS: dict[tuple[type, str], Any] = {}


def _patch_redis_py() -> None:
    """Patch redis-py command, immediate transaction, and pipeline execution."""
    for target in SYNC_REDIS_TARGETS:
        try:
            module = importlib.import_module(target.module_name)
            target_cls = getattr(module, target.class_name)
        except (ImportError, AttributeError):
            continue

        def _make_patched(orig: Any, *, _target: Any = target_cls, _method_name: str = target.method_name) -> Any:
            if _method_name == "execute":

                def _patched(self: Any, *args: Any, **kwargs: Any) -> Any:
                    return _intercept_pipeline_execute(orig, self, *args, **kwargs)
            else:

                def _patched(self: Any, *args: Any, **kwargs: Any) -> Any:
                    return _intercept_execute_command(orig, self, *args, **kwargs)

            return wrap_method_metadata(_patched, orig, name=_method_name)

        patch_method(
            target_cls,
            target.method_name,
            originals=_ORIGINAL_METHODS,
            patches=_PATCHES,
            make_wrapper=_make_patched,
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def patch_redis() -> None:
    """Monkey-patch Redis clients for key-level conflict detection (idempotent, thread-safe)."""
    global _redis_patched  # noqa: PLW0603
    with _redis_patch_lock:
        if _redis_patched:
            return
        try:
            _patch_redis_py()
        except BaseException:
            restore_patches(_PATCHES)
            _PATCHES.clear()
            _ORIGINAL_METHODS.clear()
            raise
        _redis_patched = True


def unpatch_redis() -> None:
    """Restore original Redis client methods (idempotent, thread-safe)."""
    global _redis_patched  # noqa: PLW0603
    with _redis_patch_lock:
        if not _redis_patched:
            return
        restore_patches(_PATCHES)
        _PATCHES.clear()
        _ORIGINAL_METHODS.clear()
        _redis_patched = False


def set_redis_replay_mode(enabled: bool) -> None:
    """Enable/disable Redis replay mode for counterexample reproduction.

    When enabled, Redis command interception creates scheduling points
    even without the IO reporter, so the replay scheduler can enforce
    the DPOR schedule at Redis command boundaries.  See defect #9.
    """
    global _redis_replay_mode  # noqa: PLW0603
    _redis_replay_mode = enabled
