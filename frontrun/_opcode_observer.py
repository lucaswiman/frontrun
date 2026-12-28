"""Opcode-level shadow stack and shared-memory access detection.

Mirrors CPython's evaluation stack at bytecode granularity to identify
which Python objects are being read or written by each opcode.  Reports
detected accesses to the Rust DPOR engine for systematic interleaving
exploration.

This module is used by both ``_dpor_runtime`` (sync threads) and
``async_dpor.py`` (async tasks).  It is deliberately decoupled from the
scheduler implementations — the only requirement is that the caller
provides an object satisfying the narrow interface used by
``_process_opcode`` (engine, execution, lock, shadow stacks, stable IDs).
"""

from __future__ import annotations

import _io as _io_module
import builtins as _builtins_mod
import collections as _collections_mod
import dis
import functools as _functools_mod
import operator as _operator_mod
import sys
import threading
import types
import weakref
from collections import deque
from collections.abc import Callable
from itertools import chain, dropwhile, islice
from typing import Any, Literal, cast

from frontrun._cooperative import (
    _RAW_LOCK_TYPES,
    _scheduler_tls,
    flush_pending_raw_lock_ops,
    intercept_raw_lock_acquire,
    queue_raw_lock_release,
    real_lock,
    report_raw_lock_locked,
)
from frontrun._cooperative import CooperativeLock as _CooperativeLock
from frontrun._lock_calls import LockCallPlan, abort_lock_call, is_raw_lock_method
from frontrun._tracing import is_cmdline_user_code as _is_cmdline_user_code
from frontrun._tracing import is_dynamic_code as _is_dynamic_code
from frontrun._tracing import should_trace_file as _should_trace_file

_PY_VERSION = sys.version_info[:2]

# sys.monitoring (PEP 669) is available since 3.12 and is required for
# free-threaded builds (3.14t/3.15t) where sys.settrace + f_trace_opcodes
# has a known crash bug (CPython #118415).
_USE_SYS_MONITORING = _PY_VERSION >= (3, 12)

__all__ = [
    "OpcodeTraceHandle",
    "ShadowStack",
    "StableObjectIds",
    "_CALL_OPCODES",
    "_SHARED_ACCESS_OPCODES",
    "_USE_SYS_MONITORING",
    "_call_might_report_access",
    "_get_instructions",
    "_is_shared_opcode",
    "_make_object_key",
    "_process_opcode",
    "clear_instr_cache",
    "get_object_key_reverse_map",
    "install_thread_line_trace",
    "install_thread_opcode_trace",
    "intercept_raw_lock_for_random",
    "make_monitoring_callbacks",
    "make_settrace_callback",
    "process_opcode_with_coarsening",
    "random_shadow_limit",
    "set_object_key_reverse_map",
    "setup_opcode_monitoring",
    "start_opcode_trace",
    "stop_opcode_trace",
    "teardown_opcode_monitoring",
    "uninstall_thread_line_trace",
    "uninstall_thread_opcode_trace",
    "unwind_shadow_stack_for_exception",
]


# ---------------------------------------------------------------------------
# Shadow Stack for shared-access detection
# ---------------------------------------------------------------------------


# Per-thread state owned by the opcode observer (avoids importing _dpor_runtime).
_observer_tls = threading.local()


class ShadowStack:
    """Mirrors CPython's evaluation stack to track object identity.

    When LOAD_ATTR/STORE_ATTR execute, we peek at our shadow stack
    to identify which object is being accessed.
    """

    __slots__ = ("kw_names", "last_opcode", "pending_fallthrough_pop_offset", "stack")

    def __init__(self) -> None:
        self.stack: list[Any] = []
        self.kw_names: tuple[str, ...] = ()
        self.last_opcode: str | None = None
        self.pending_fallthrough_pop_offset: int | None = None

    def push(self, val: Any) -> None:
        self.stack.append(val)

    def pop(self) -> Any:
        return self.stack.pop() if self.stack else None

    def peek(self, n: int = 0) -> Any:
        idx = -(n + 1)
        return self.stack[idx] if abs(idx) <= len(self.stack) else None

    def clear(self) -> None:
        self.stack.clear()
        self.kw_names = ()
        self.last_opcode = None
        self.pending_fallthrough_pop_offset = None


# ---------------------------------------------------------------------------
# Instruction cache
# ---------------------------------------------------------------------------

# Pre-analyzed instruction & exception-table caches keyed weakly by code object.
#
# Keying by the code object itself inside a WeakKeyDictionary avoids both the
# stale-id bug and unbounded retention of dynamically compiled code objects,
# while keeping worker functions cached across DPOR executions.
_INSTR_CACHE: weakref.WeakKeyDictionary[Any, dict[int, dis.Instruction]] = weakref.WeakKeyDictionary()
# Fast per-offset tuple:
#   (opname, arg, argval, is_direct_shared, stack_effect, is_subscr_binop, is_inplace_binop)
_FastInstr = tuple[str, int, Any, bool, int | None, bool, bool]
_FAST_INSTR_CACHE: weakref.WeakKeyDictionary[Any, dict[int, _FastInstr]] = weakref.WeakKeyDictionary()
# A single weak, identity-checked entry avoids hashing the code object on
# every instruction (often twice, once to schedule and once to observe).
_last_fast: tuple[weakref.ReferenceType[Any], dict[int, _FastInstr]] | None = None
# Exception handler table per code object: target_offset -> (stack_depth, push_lasti)
_EXC_HANDLER_CACHE: weakref.WeakKeyDictionary[Any, dict[int, tuple[int, bool]]] = weakref.WeakKeyDictionary()
# Must use real_lock() — not threading.Lock() — to avoid cooperative re-entry
# when the pytest plugin patches threading.Lock globally.
_INSTR_CACHE_LOCK = real_lock()


def _parse_exception_table(code: Any) -> dict[int, tuple[int, bool]]:
    """Decode CPython 3.11+ ``co_exceptiontable`` into ``{target_offset: (depth, lasti)}``."""
    table: bytes = getattr(code, "co_exceptiontable", b"")
    if not table:
        return {}
    handlers: dict[int, tuple[int, bool]] = {}
    i = 0
    n = len(table)

    def read_varint() -> int:
        nonlocal i
        b = table[i]
        i += 1
        val = b & 0x3F
        while b & 0x40:
            val <<= 6
            b = table[i]
            i += 1
            val |= b & 0x3F
        return val

    try:
        while i < n:
            _start = read_varint() * 2
            _length = read_varint() * 2
            target = read_varint() * 2
            dl = read_varint()
            handlers[target] = (dl >> 1, bool(dl & 1))
    except IndexError:
        return handlers
    return handlers


def _populate_code_caches(
    code: Any,
) -> tuple[dict[int, dis.Instruction], dict[int, _FastInstr], dict[int, tuple[int, bool]]]:
    mapping: dict[int, dis.Instruction] = {}
    fast: dict[int, _FastInstr] = {}
    plan = code.co_consts[-1] if code.co_consts and type(code.co_consts[-1]) is LockCallPlan else None
    for instr in dis.get_instructions(code):
        opname = instr.opname
        if plan is not None:
            if instr.offset in plan.hidden:
                continue
            if instr.offset in plan.methods:
                opname = "LOAD_BOUND_METHOD"
        arg = instr.arg or 0
        argrepr = instr.argrepr or ""
        is_subscr = opname == "BINARY_OP" and ("[" in argrepr or "NB_SUBSCR" in argrepr.upper())
        is_inplace = opname == "BINARY_OP" and argrepr.endswith("=")
        is_direct = opname in _DIRECT_SHARED_OPCODES or is_subscr
        try:
            effect: int | None = dis.stack_effect(instr.opcode, instr.arg)
        except (ValueError, TypeError):
            effect = None
        mapping[instr.offset] = instr
        fast[instr.offset] = (opname, arg, instr.argval, is_direct, effect, is_subscr, is_inplace)
    handlers = _parse_exception_table(code)
    _INSTR_CACHE[code] = mapping
    _FAST_INSTR_CACHE[code] = fast
    _EXC_HANDLER_CACHE[code] = handlers
    return mapping, fast, handlers


def _get_instructions(code: Any) -> dict[int, dis.Instruction]:
    """Get a mapping from byte offset to Instruction for a code object."""
    cached = _INSTR_CACHE.get(code)
    if cached is not None:
        return cached
    with _INSTR_CACHE_LOCK:
        cached = _INSTR_CACHE.get(code)
        if cached is not None:
            return cached
        mapping, _, _ = _populate_code_caches(code)
        return mapping


def _get_fast_instructions(code: Any) -> dict[int, _FastInstr]:
    """Get pre-analyzed per-offset tuples for *code*."""
    global _last_fast
    last = _last_fast
    if last is not None and last[0]() is code:
        return last[1]
    cached = _FAST_INSTR_CACHE.get(code)
    if cached is None:
        with _INSTR_CACHE_LOCK:
            cached = _FAST_INSTR_CACHE.get(code)
            if cached is None:
                _, cached, _ = _populate_code_caches(code)
    _last_fast = (weakref.ref(code), cached)
    return cached


def _get_exc_handlers(code: Any) -> dict[int, tuple[int, bool]]:
    """Get ``{target_offset: (depth, lasti)}`` for *code*'s exception table."""
    cached = _EXC_HANDLER_CACHE.get(code)
    if cached is not None:
        return cached
    with _INSTR_CACHE_LOCK:
        cached = _EXC_HANDLER_CACHE.get(code)
        if cached is not None:
            return cached
        _, _, handlers = _populate_code_caches(code)
        return handlers


def unwind_shadow_stack_for_exception(code: Any, offset: int, frame: Any, scheduler: Any) -> None:
    """Unwind *frame*'s shadow stack to the exception handler's expected depth.

    When an exception is raised mid-expression and caught by an ``except`` or
    ``finally`` handler inside the same frame, CPython truncates the evaluation
    stack to ``entry.depth`` and pushes ``(lasti?, exception)``.  Mirroring
    that unwind keeps iterator markers and surrounding operands aligned.
    """
    entry = _get_exc_handlers(code).get(offset)
    if entry is None:
        return
    depth, push_lasti = entry
    shadow = scheduler.get_shadow_stack(id(frame))
    shadow.pending_fallthrough_pop_offset = None
    shadow.kw_names = ()
    if len(shadow.stack) > depth:
        del shadow.stack[depth:]
    else:
        while len(shadow.stack) < depth:
            shadow.stack.append(None)
    if push_lasti:
        shadow.stack.append(None)
    shadow.stack.append(None)  # the caught exception object


def clear_instr_cache() -> None:
    """Clear the instruction caches."""
    global _last_fast
    with _INSTR_CACHE_LOCK:
        _last_fast = None
        _INSTR_CACHE.clear()
        _FAST_INSTR_CACHE.clear()
        _EXC_HANDLER_CACHE.clear()


# ---------------------------------------------------------------------------
# Type classification for opcode processing
# ---------------------------------------------------------------------------

# C-level method access classification.
#
# Python bytecode tracing can't see inside C method calls — list.append(),
# set.add(), dict.update(), etc. all execute opaquely.  We detect these in the
# CALL handler by checking if the callable is a builtin_function_or_method
# (i.e. bound to a C-implemented object) and classifying the call as a read or
# write based on the method name.
#
# Design: immutable types are excluded entirely (calling str.upper() can't
# cause a data race).  For mutable types, known read-only methods report READ;
# everything else defaults to WRITE.
_BUILTIN_METHOD_TYPE = type(len)  # builtin_function_or_method
_WRAPPER_DESCRIPTOR_TYPE = type(object.__setattr__)  # wrapper_descriptor
_METHOD_DESCRIPTOR_TYPE = type(list.append)  # method_descriptor (unbound builtin C methods)
_METHOD_WRAPPER_TYPE = type("".__str__)  # method-wrapper


# Pure immutable value types.  types.ModuleType is intentionally excluded:
# module attributes are mutable (e.g. setattr(mod, "x", 1) vs mod.x = 2).
# For bound C functions whose __self__ is a module (e.g. math.sqrt, builtins.int),
# Strategy 2 uses _C_METHOD_SKIP_SELF_TYPES so calling module-level C functions
# does not report spurious writes on the module itself.


class _ShadowKwargs:
    """A snapshot of exact dicts merged into an empty **kwargs temporary."""

    __slots__ = ("pairs",)

    def __init__(self) -> None:
        self.pairs: tuple[tuple[Any, Any], ...] | None = ()

    def merge(self, source: Any) -> None:
        # Never run user mapping, hashing or equality hooks in the observer.
        # Unknown input poisons the whole snapshot, including earlier merges.
        if self.pairs is None or type(source) is not dict:
            self.pairs = None
        else:
            self.pairs += tuple(source.items())


_IMMUTABLE_TYPES = (str, bytes, int, float, bool, complex, tuple, frozenset, range, type(None), _ShadowKwargs)
_C_METHOD_SKIP_SELF_TYPES = _IMMUTABLE_TYPES + (types.ModuleType,)

# File-backed I/O types whose conflicts are tracked by the I/O detection layer
# (LD_PRELOAD + _traced_open) keyed by file path.  DPOR skips Python-level
# tracking on these because: (1) each thread typically creates its own handle,
# (2) id() reuse can cause stable_id collisions between short-lived instances,
# and (3) the real conflicts are captured at the file-path level.
#
# NOTE: StringIO and BytesIO are intentionally EXCLUDED — they are in-memory
# buffers with no file path, so LD_PRELOAD never sees them.  When shared
# between threads they need normal Python-level conflict tracking.
_IO_WRAPPER_TYPES: tuple[type, ...] = (
    _io_module.TextIOWrapper,
    _io_module.BufferedWriter,
    _io_module.BufferedReader,
    _io_module.BufferedRandom,
    _io_module.BufferedRWPair,
    _io_module.FileIO,
)

# Types whose real I/O conflicts are tracked by a higher-level reporter
# (Redis key-level, SQL table-level).  Python-level attribute/method
# tracking on these objects creates false races due to id() reuse on
# short-lived per-thread instances (same issue as _IO_WRAPPER_TYPES).
# Also suppress cooperative lock wrapper — its synchronization semantics
# are fully captured by report_sync(); Python-level attribute writes
# (_owner_thread_id) are redundant and create false wakeups.
_io_client_types: list[type] = [
    # socket objects: per-connection, tracked by I/O detection layer
    __import__("socket").socket,
    # Cooperative and raw C locks: tracked by report_sync / raw lock interception,
    # not Python attribute/C-method writes.
    _CooperativeLock,
    *_RAW_LOCK_TYPES,
]
try:
    import redis as _redis_module  # type: ignore[import-untyped]
    import redis.asyncio as _aioredis_module  # type: ignore[import-untyped]
    import redis.connection as _redis_conn_module  # type: ignore[import-untyped]

    _io_client_types.extend(
        [
            _redis_module.Redis,
            _redis_module.StrictRedis,
            _aioredis_module.Redis,
            _redis_conn_module.ConnectionPool,
            _redis_conn_module.Connection,
        ]
    )
except ImportError:
    pass
_db_cursor_types: list[type] = [__import__("sqlite3").Cursor]
try:
    import psycopg2.extensions as _psycopg2_ext  # type: ignore[import-untyped]

    _io_client_types.extend([_psycopg2_ext.connection, _psycopg2_ext.cursor])
    _db_cursor_types.append(_psycopg2_ext.cursor)
except ImportError:
    pass
try:
    import sqlalchemy.engine as _sa_engine  # type: ignore[import-untyped]

    _io_client_types.append(_sa_engine.Connection)
except ImportError:
    pass
_IO_CLIENT_TYPES: tuple[type, ...] = tuple(_io_client_types)
del _io_client_types

_SUPPRESSED_IO_TYPES: tuple[type, ...] = _IO_WRAPPER_TYPES + _IO_CLIENT_TYPES
_MUTABLE_CONTAINERS: tuple[type, ...] = (list, dict, set, bytearray, deque)
_SPECIAL_NAMES: dict[int, str] = {0: "__enter__", 1: "__exit__", 2: "__aenter__", 3: "__aexit__"}
_VIEW_METHODS: frozenset[str] = frozenset({"items", "keys", "values", "__iter__", "__reversed__"})
_TUPLEGETTER_TYPE: type | None = getattr(_collections_mod, "_tuplegetter", None)

# Conservative fail-closed sentinels:
# - _UNKNOWN_OBJECT_SENTINEL merges attribute/subscript accesses when the
#   shadow stack could not track the receiver (e.g. ``get_box().count += 1``).
# - _CLOSURE_CELL_SENTINEL merges closure cell accesses by variable name so
#   distinct closures sharing a ``nonlocal`` cell still conflict.
_UNKNOWN_OBJECT_SENTINEL = object()
_CLOSURE_CELL_SENTINEL = object()

# DB cursor types: tracked at Python object level even though they are also
# I/O client types.  Two threads sharing a single cursor is a real race
# (the cursor's internal result buffer is clobbered), but the SQL-level
# reporter only tracks table/row granularity and misses it.  Per-thread
# cursors are different objects, so tracking them doesn't false-conflict.
_DB_CURSOR_TYPES: tuple[type, ...] = tuple(_db_cursor_types)
del _db_cursor_types

# C-level methods that are read-only (don't mutate the object).
_C_METHOD_READ_ONLY = frozenset(
    {
        # Lookup / iteration (common to multiple container types)
        "__contains__",
        "__getitem__",
        "__getattribute__",
        "__len__",
        "__iter__",
        "__reversed__",
        # list / tuple
        "count",
        "index",
        # dict
        "get",
        "keys",
        "values",
        "items",
        # set
        "issubset",
        "issuperset",
        "isdisjoint",
        "union",
        "intersection",
        "difference",
        "symmetric_difference",
        # copy
        "copy",
        "__copy__",
    }
)

# C-level methods on immutable types that iterate their FIRST ARGUMENT.
# The method's __self__ is immutable (e.g. str for str.join), so the standard
# C-method handler skips them.  We detect these by name and report a READ on
# the first argument instead.
_IMMUTABLE_SELF_ARG_READERS = frozenset({"join"})

# Type constructors that iterate their first argument (read it).
# These are `type` objects (list, dict, bytes, etc.) called as constructors.
# The CALL handler needs to report a READ on the first argument when one of
# these types is called.
_CONTAINER_CONSTRUCTORS: frozenset[type] = frozenset(
    {list, dict, set, frozenset, tuple, bytes, bytearray, enumerate, zip, map, filter, reversed}
)


# ---------------------------------------------------------------------------
# Passthrough builtins: functions that operate on their ARGUMENTS rather than
# __self__.  Keyed by id(function) for O(1) lookup.
# Format: {id(fn): (access_kind, obj_arg_index, name_arg_index_or_None)}
# ---------------------------------------------------------------------------

_PASSTHROUGH_BUILTINS: dict[int, tuple[str, int, int | None]] = {}


def _register_passthrough(fn: Any, kind: str, obj_idx: int, name_idx: int | None) -> None:
    _PASSTHROUGH_BUILTINS[id(fn)] = (kind, obj_idx, name_idx)


# Attribute writers/readers: setattr(obj, name, val), getattr(obj, name), delattr(obj, name), hasattr(obj, name)
_register_passthrough(_builtins_mod.setattr, "write", 0, 1)
_register_passthrough(_builtins_mod.getattr, "read", 0, 1)
_register_passthrough(_builtins_mod.delattr, "write", 0, 1)
_register_passthrough(_builtins_mod.hasattr, "read", 0, 1)
_ATTR_PASSTHROUGH_IDS: frozenset[int] = frozenset(
    {
        id(_builtins_mod.setattr),
        id(_builtins_mod.getattr),
        id(_builtins_mod.delattr),
        id(_builtins_mod.hasattr),
    }
)
# operator module item access: operator.setitem(d, k, v), etc.
_register_passthrough(_operator_mod.setitem, "write", 0, 1)
_register_passthrough(_operator_mod.getitem, "read", 0, 1)
_register_passthrough(_operator_mod.delitem, "write", 0, 1)
# len() reads the container (needed to detect check-then-act races)
_register_passthrough(_builtins_mod.len, "read", 0, None)
# Container-iterating builtins: these read their first argument by iterating it.
# Without explicit registration, DPOR doesn't see the read because __self__ is a
# module (builtins / _functools) which is immutable.
_register_passthrough(_builtins_mod.sorted, "read", 0, None)
_register_passthrough(_builtins_mod.min, "read", 0, None)
_register_passthrough(_builtins_mod.max, "read", 0, None)
_register_passthrough(_builtins_mod.sum, "read", 0, None)
_register_passthrough(_builtins_mod.any, "read", 0, None)
_register_passthrough(_builtins_mod.all, "read", 0, None)
_register_passthrough(_builtins_mod.next, "read", 0, None)
_register_passthrough(_functools_mod.reduce, "read", 1, None)


# ---------------------------------------------------------------------------
# Utilities for object key management and access reporting
# ---------------------------------------------------------------------------


_SAFE_NONDATA_DESCRIPTORS = (
    types.FunctionType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    types.ClassMethodDescriptorType,
    staticmethod,
    classmethod,
)


def _safe_getattr(obj: Any, attr: str) -> Any:
    """Get an attribute without triggering property descriptors or ``__getattr__``.

    Uses the instance ``__dict__`` and class MRO dictionaries directly so
    neither data descriptors (properties, ORM descriptors), custom non-data
    descriptors (``cached_property``), nor ``__getattribute__`` / ``__getattr__``
    can run user code inside ``DporScheduler._report_and_wait``'s locked section.
    """
    # 1. Try instance __dict__ first — bypasses all descriptors and __getattribute__
    try:
        inst_dict = object.__getattribute__(obj, "__dict__")
        if attr in inst_dict:
            return inst_dict[attr]
    except (AttributeError, TypeError):
        pass

    # 2. If *obj* is itself a class, walk its MRO before checking its metaclass.
    if isinstance(obj, type):
        for cls in obj.__mro__:
            cls_dict = cls.__dict__
            if attr in cls_dict:
                candidate: Any = cls_dict[attr]
                if hasattr(candidate, "__set__") or hasattr(candidate, "__delete__"):
                    return None
                if isinstance(candidate, _SAFE_NONDATA_DESCRIPTORS):
                    try:
                        return candidate.__get__(None, obj)
                    except Exception:
                        return None
                if hasattr(candidate, "__get__"):
                    return None
                return candidate

    # 3. Walk type(obj).__mro__ directly, binding only known side-effect-free
    #    descriptors (slots, namedtuple getters, pure functions/methods).
    obj_type: type[Any] = type(obj)
    for cls in obj_type.__mro__:
        cls_dict = cls.__dict__
        if attr in cls_dict:
            candidate = cls_dict[attr]
            if hasattr(candidate, "__set__") or hasattr(candidate, "__delete__"):
                if isinstance(candidate, types.MemberDescriptorType) or (
                    _TUPLEGETTER_TYPE is not None and isinstance(candidate, _TUPLEGETTER_TYPE)
                ):
                    try:
                        return candidate.__get__(obj, obj_type)
                    except AttributeError:
                        return None
                return None
            if isinstance(candidate, _SAFE_NONDATA_DESCRIPTORS):
                try:
                    return candidate.__get__(obj, obj_type)
                except Exception:
                    return None
            if hasattr(candidate, "__get__"):
                return None
            return candidate

    # Do NOT fall back to getattr(obj, attr): custom __getattr__ / __getattribute__
    # could execute arbitrary user code (locks, DB queries, scheduler re-entry)
    # while DporScheduler._condition is held.
    return None


def _make_object_key(obj_id: int, name: Any) -> int:
    """Create a non-negative u64 object key for the Rust engine."""
    return hash((obj_id, name)) & 0xFFFFFFFFFFFFFFFF


# Module-level reverse map: object_key -> human-readable description.
# Set to a dict when report collection is active, None otherwise.
_object_key_reverse_map: dict[int, str] | None = None
_REVERSE_MAP_LOCK = real_lock()


def get_object_key_reverse_map() -> dict[int, str] | None:
    """Return the current reverse map (or None if not collecting)."""
    with _REVERSE_MAP_LOCK:
        return _object_key_reverse_map


def set_object_key_reverse_map(rmap: dict[int, str] | None) -> None:
    """Set or clear the reverse map for object key descriptions."""
    global _object_key_reverse_map
    with _REVERSE_MAP_LOCK:
        _object_key_reverse_map = rmap


class StableObjectIds:
    """Assign stable per-instance IDs to Python objects, consistent across executions.

    Replaces ``id(obj)`` in object key generation.  Since ``frontrun.explore``
    creates fresh ``state = setup()`` each execution, ``id(obj)`` changes
    between executions for the same logical object, so a raw counter assigned
    in *first-touch order* is unsound: DPOR's whole purpose is to change the
    schedule after a backtrack, which permutes touch order, so the same
    logical object would get a different ID than last execution.  The Rust
    ``Path`` carries object-ID-keyed state (sleep sets, trace caches) across
    executions; permuted IDs make its independence check compare the wrong
    objects and silently prune genuinely distinct interleavings.

    The fix is :meth:`pre_register`: immediately after ``setup()`` (and before
    any worker runs), the per-execution object graph reachable from the fresh
    ``state`` is walked in a **deterministic, schedule-independent order** and
    each object is assigned its counter ID then.  Because ``setup()``
    deterministically rebuilds the same logical graph every execution, this
    produces the **same ID for the same logical object** regardless of the
    runtime schedule.  Objects created *during* worker execution (not
    reachable from ``state`` at setup time) fall back to first-touch order; if
    their touch order diverges that is the inherent residual limitation, but
    the common case (state objects, locks, attributes) is now stable.

    Collisions are conservative-safe: if two distinct objects ever shared an
    ID, that only adds spurious dependencies (over-exploration), never missed
    interleavings.  The dangerous direction — same object, different IDs — is
    what pre-registration eliminates.

    The mapping is maintained per ``frontrun.explore`` call and reset at the start
    of each execution via :meth:`reset_for_execution`.
    """

    # Bound the pre-registration walk so a pathological state graph can't
    # stall exploration.  These are generous; typical state graphs are tiny.
    _MAX_PREREGISTER_OBJECTS = 100_000

    __slots__ = ("_lock", "_map", "_next_id", "_preregistered")

    def __init__(self) -> None:
        self._lock = real_lock()
        self._map: dict[int, int] = {}
        self._next_id = 0
        # Stable IDs assigned by pre_register (setup-reachable objects).
        # These IDs are deterministic across executions *and* across the
        # exploration/replay boundary, so access anchors may embed them to
        # distinguish instances of the same class (defect #22).
        self._preregistered: set[int] = set()

    def _get_unlocked(self, obj: object) -> int:
        py_id = id(obj)
        stable_id = self._map.get(py_id)
        if stable_id is None:
            stable_id = self._next_id
            self._map[py_id] = stable_id
            self._next_id += 1
        return stable_id

    def get(self, obj: object) -> int:
        """Return the stable ID for *obj*, assigning one on first access."""
        with self._lock:
            return self._get_unlocked(obj)

    def pre_register(self, root: object) -> None:
        """Assign stable IDs to *root*'s object graph in deterministic order."""
        seen: set[int] = set()
        queue: deque[object] = deque([root])
        count = 0
        with self._lock:
            while queue and count < self._MAX_PREREGISTER_OBJECTS:
                obj = queue.popleft()
                oid = id(obj)
                if oid in seen:
                    continue
                seen.add(oid)
                if obj is None or isinstance(obj, (str, bytes, int, float, bool, complex)):
                    continue
                self._preregistered.add(self._get_unlocked(obj))
                count += 1
                self._enqueue_children(obj, queue)

    @staticmethod
    def _enqueue_children(obj: object, queue: deque[object]) -> None:
        """Append *obj*'s children to *queue* in a deterministic order."""
        try:
            obj_dict = object.__getattribute__(obj, "__dict__")
        except AttributeError:
            obj_dict = None
        if isinstance(obj_dict, dict):
            try:
                keys: list[Any] = sorted(obj_dict)
            except TypeError:

                def _mixed_key_sort_key(k: Any) -> tuple[str, str]:
                    return (type(k).__qualname__, repr(k))

                keys = sorted(obj_dict, key=_mixed_key_sort_key)
            queue.extend(obj_dict[key] for key in keys)
        obj_type = type(obj)
        slot_descriptors: dict[str, types.MemberDescriptorType] = {}
        for cls in obj_type.__mro__:
            for name, val in cls.__dict__.items():
                if name not in slot_descriptors and isinstance(val, types.MemberDescriptorType):
                    slot_descriptors[name] = val
        if slot_descriptors:
            for name in sorted(slot_descriptors):
                try:
                    queue.append(slot_descriptors[name].__get__(obj, obj_type))
                except AttributeError:
                    pass
        # Traverse builtin storage without invoking subclass iteration hooks.
        if issubclass(obj_type, list):
            queue.extend(list.__iter__(cast(list[Any], obj)))
        elif issubclass(obj_type, tuple):
            queue.extend(tuple.__iter__(cast(tuple[Any, ...], obj)))
        elif issubclass(obj_type, deque):
            queue.extend(deque.__iter__(cast(deque[Any], obj)))
        elif issubclass(obj_type, dict):
            queue.extend(dict.values(cast(dict[Any, Any], obj)))

    def is_preregistered(self, obj: object) -> bool:
        """Whether *obj* got its stable ID from :meth:`pre_register`."""
        with self._lock:
            stable_id = self._map.get(id(obj))
            return stable_id is not None and stable_id in self._preregistered

    def get_if_preregistered(self, obj: object) -> int | None:
        """Return *obj*'s stable ID if it was pre-registered, else ``None``."""
        with self._lock:
            stable_id = self._map.get(id(obj))
            if stable_id is not None and stable_id in self._preregistered:
                return stable_id
            return None

    def reset_for_execution(self) -> None:
        """Clear the mapping at the start of each execution."""
        with self._lock:
            self._map.clear()
            self._next_id = 0
            self._preregistered.clear()


def _register_object_key(key: int, obj: Any, name: Any) -> None:
    """Register a human-readable description for an object key in the reverse map."""
    with _REVERSE_MAP_LOCK:
        rmap = _object_key_reverse_map
        if rmap is not None and key not in rmap:
            type_name = type(obj).__name__
            name_str = str(name) if name is not None else ""
            rmap[key] = f"{type_name}.{name_str}" if name_str else type_name


# ---------------------------------------------------------------------------
# Per-thread access sink (access-anchored replay support)
# ---------------------------------------------------------------------------
#
# When set, every shared-memory access reported by ``_report_access`` is also
# forwarded to the sink as ``(thread_id, obj, name, kind_str, key)``.  The
# DPOR exploration scheduler uses this to record an access trace of the
# failing execution; the replay scheduler uses it to gate accesses to racing
# objects on the recorded order (access-anchored replay), which is robust to
# the positional schedule drift caused by run-varying opcode counts (e.g. a
# real subprocess between a racing write and read).

_access_sink_tls = threading.local()

AccessSink = Callable[[int, Any, Any, str, int], None]


def set_access_sink(sink: AccessSink | None) -> None:
    """Install (or clear) the per-thread access sink."""
    _access_sink_tls.sink = sink


def _get_access_sink() -> AccessSink | None:
    return getattr(_access_sink_tls, "sink", None)


# Builtin container types whose accesses are too generic to serve as replay
# anchors (labels like ``dict.__cmethods__`` match unrelated objects).
_ANCHOR_GENERIC_TYPES = frozenset(
    {"dict", "list", "set", "frozenset", "tuple", "deque", "defaultdict", "OrderedDict", "Counter"}
)


def anchor_label(obj: Any, name: Any, stable_ids: StableObjectIds | None = None) -> str | None:
    """A run-stable label for an access, or ``None`` if too generic to anchor.

    For objects pre-registered in *stable_ids* (the ``setup()`` graph, walked
    in deterministic order by both exploration and replay), the label embeds
    the stable ID — ``TypeName.attr#3`` — so two instances of the same class
    never collide (defect #22).

    Objects created mid-run fall back to plain ``TypeName.attr``: their
    first-touch stable IDs depend on the runtime schedule and therefore
    differ between the exploration run and each replay run, so the type-level
    label is the strongest identity that is still comparable across runs.
    """
    if obj is _UNKNOWN_OBJECT_SENTINEL or obj is _CLOSURE_CELL_SENTINEL:
        return None
    type_name = type(obj).__name__
    if type_name in _ANCHOR_GENERIC_TYPES:
        return None
    name_str = str(name) if name is not None else ""
    if not name_str.isidentifier() or name_str.startswith("__"):
        return None
    if stable_ids is not None:
        prereg_id = stable_ids.get_if_preregistered(obj)
        if prereg_id is not None:
            return f"{type_name}.{name_str}#{prereg_id}"
    return f"{type_name}.{name_str}"


# Access-reporting kinds.
#
# - ``read``/``write``: ordinary accesses routed to ``engine.report_access``.
# - ``first_read``: historical name for a read routed to
#   ``engine.report_first_access``.  That API now preserves the earliest and
#   latest positions, both of which are required for sound middle interleavings.
# - ``weak_read``: does not conflict with weak writes or other weak reads.
#   Used for LOAD_ATTR on mutable values so loading a container to subscript
#   it doesn't create a spurious conflict with ``STORE_SUBSCR``'s weak write
#   on disjoint keys, while still conflicting with C-method writes.
# - ``weak_write``: does not conflict with other weak writes.  Used for
#   container-level subscript tracking so that two ``STORE_SUBSCR`` on
#   disjoint keys don't create a spurious conflict, while still conflicting
#   with C-method reads (iteration, ``len()``, ...).
_AccessKind = Literal["read", "first_read", "write", "weak_read", "weak_write"]

# Each kind maps to ``(engine-method-name, kind-string-forwarded-to-engine)``.
_REPORT_DISPATCH: dict[str, tuple[str, str]] = {
    "read": ("report_access", "read"),
    "first_read": ("report_first_access", "read"),
    "write": ("report_access", "write"),
    "weak_read": ("report_access", "weak_read"),
    "weak_write": ("report_access", "weak_write"),
}


def _report_access(
    engine: Any,
    execution: Any,
    thread_id: int,
    obj: Any,
    name: Any,
    lock: threading.Lock,
    stable_ids: StableObjectIds,
    kind: _AccessKind,
) -> None:
    """Report a single shared-memory access to the DPOR engine.

    Consolidates what used to be five near-identical helpers
    (``_report_read``, ``_report_first_read``, ``_report_write``,
    ``_report_weak_read``, ``_report_weak_write``).  ``kind`` selects both
    the engine method (``report_access`` vs ``report_first_access``) and
    the kind string forwarded to it; see ``_REPORT_DISPATCH`` above.
    """
    if obj is None:
        return
    method_name, kind_str = _REPORT_DISPATCH[kind]
    key = _make_object_key(stable_ids.get(obj), name)
    _register_object_key(key, obj, name)
    # Forward to the per-thread access sink (outside the engine lock — the
    # replay sink may block to enforce access-anchored ordering).
    sink = _get_access_sink()
    if sink is not None:
        sink(thread_id, obj, name, kind_str, key)
    with lock:
        getattr(engine, method_name)(execution, thread_id, key, kind_str)


def _report_attr_access(
    engine: Any,
    execution: Any,
    thread_id: int,
    obj: Any,
    attr: Any,
    lock: threading.Lock,
    stable_ids: StableObjectIds,
    kind: Literal["read", "write"],
    *,
    track_dunder_dict: bool = False,
) -> None:
    """Report a named attribute access plus weak ``__attrs__`` and unknown-receiver bridges.

    - The weak summary on ``(obj, "__attrs__")`` keeps disjoint named attributes
      independent while conflicting with computed ``setattr``/``getattr``/``delattr``.
    - The weak bridge on ``(_UNKNOWN_OBJECT_SENTINEL, attr)`` keeps disjoint
      known objects independent (``weak_read``/``weak_write`` never conflict with
      each other) while guaranteeing a conflict whenever another thread accesses
      ``.attr`` through an unknown receiver (e.g. ``identity(s).x += 1``), which
      reports strong ``read``/``write`` on ``(_UNKNOWN_OBJECT_SENTINEL, attr)``.
    """
    if obj is None:
        return
    sid = stable_ids.get(obj)
    key = _make_object_key(sid, attr)
    attrs_key = _make_object_key(sid, "__attrs__")
    _register_object_key(key, obj, attr)
    sink = _get_access_sink()
    if sink is not None:
        sink(thread_id, obj, attr, kind, key)
    weak_kind = "weak_read" if kind == "read" else "weak_write"
    unknown_attr_key: int | None = None
    if obj is not _UNKNOWN_OBJECT_SENTINEL:
        unknown_attr_key = _make_object_key(stable_ids.get(_UNKNOWN_OBJECT_SENTINEL), attr)
    dunder_dict_key: int | None = None
    if track_dunder_dict and obj is not _UNKNOWN_OBJECT_SENTINEL:
        try:
            _obj_dict = object.__getattribute__(obj, "__dict__")
            dunder_dict_key = _make_object_key(stable_ids.get(_obj_dict), attr)
        except AttributeError:
            pass
    with lock:
        engine.report_access(execution, thread_id, key, kind)
        engine.report_access(execution, thread_id, attrs_key, weak_kind)
        if unknown_attr_key is not None:
            engine.report_access(execution, thread_id, unknown_attr_key, weak_kind)
        if dunder_dict_key is not None:
            engine.report_access(execution, thread_id, dunder_dict_key, kind)


_SAFE_KEY_EXACT_TYPES: frozenset[type] = frozenset({str, bytes, int, float, bool, complex, type(None)})


def _is_safe_key(key: Any, _depth: int = 0) -> bool:
    """Return True iff hashing/comparing *key* is pure C and cannot invoke user Python code."""
    t = type(key)
    if t in _SAFE_KEY_EXACT_TYPES:
        return True
    if t is tuple and _depth < 4 and len(key) <= 16:
        return all(_is_safe_key(item, _depth + 1) for item in key)
    return False


def _normalize_subscr_key(container: Any, key: Any) -> Any:
    """Normalize negative sequence indices so ``lst[-1]`` and ``lst[len-1]`` merge."""
    if type(key) is int and key < 0 and type(container) in (list, bytearray):
        n = len(container)
        idx = n + key
        if 0 <= idx < n:
            return idx
    return key


def _subscript_key_name(key: Any, container: Any = None) -> Any:
    """Normalize a subscript key for object key computation without invoking user callbacks.

    Only exact builtin scalar/tuple keys are hashed so user ``__hash__``/``__eq__``/``__repr__``
    can never run inside the scheduler lock (which could deadlock or add extra invocations).
    Custom keys fail closed to ``"__subscr__"`` (conservative over-merge).
    """
    if container is not None:
        key = _normalize_subscr_key(container, key)
    if type(key) is str:
        return key
    if _is_safe_key(key):
        return ("__key__", key)
    if type(key) is slice:
        if _is_safe_key(key.start) and _is_safe_key(key.stop) and _is_safe_key(key.step):
            return ("__slice__", key.start, key.stop, key.step)
        return "__slice__"
    return "__subscr__"


def _safe_subscr_get(container: Any, key: Any) -> Any:
    """Safely look up ``container[key]`` for exact builtin ``dict``/``list``/``tuple`` without user callbacks."""
    ctype = type(container)
    if ctype is dict and _is_safe_key(key):
        try:
            return container.get(key)
        except TypeError:
            return None
    if (ctype is list or ctype is tuple) and type(key) is int:
        try:
            return container[key]
        except IndexError:
            return None
    return None


def _defining_class_for_attr(obj: Any, attr: str) -> type | None:
    """If instance *obj* resolves *attr* from a mutable class in its MRO, return that class."""
    if isinstance(obj, type):
        return None
    try:
        obj_dict = object.__getattribute__(obj, "__dict__")
        if isinstance(obj_dict, dict) and attr in obj_dict:
            return None
    except AttributeError:
        pass
    for cls in type(obj).__mro__:
        if cls is object:
            break
        if attr in cls.__dict__:
            # Builtin C types cannot be mutated via STORE_ATTR; skip them.
            if cls.__module__ == "builtins":
                return None
            return cls
    return None


def _expand_slice_reads(
    engine: Any,
    execution: Any,
    thread_id: int,
    container: Any,
    key: Any,
    lock: threading.Lock,
    stable_ids: StableObjectIds,
) -> None:
    """Report per-element reads for slice accesses.

    When ``buf[0:4]`` is read, report individual normalized index keys so that
    DPOR sees conflicts between slice reads and individual element writes.
    """
    if not isinstance(key, slice):
        return
    try:
        length = len(container)
    except (TypeError, AttributeError):
        return
    try:
        for idx in range(*key.indices(length)):
            _report_access(engine, execution, thread_id, container, _subscript_key_name(idx), lock, stable_ids, "read")
    except (TypeError, ValueError):
        pass


# ---------------------------------------------------------------------------
# Scheduling coarsening: only yield at shared-access opcodes
# ---------------------------------------------------------------------------
#
# Most opcodes (LOAD_FAST, STORE_FAST, BINARY_OP +, COPY, SWAP, etc.) only
# manipulate thread-local state (the evaluation stack and f_locals).  They
# never call _report_access, so the DPOR engine doesn't need to
# consider them as scheduling points.  By skipping the scheduler yield for
# these opcodes, we dramatically reduce the DPOR search tree.
#
# Opcodes in _SHARED_ACCESS_OPCODES *may* report shared memory accesses and
# must go through the full scheduler yield path.  Everything else just updates
# the shadow stack without yielding.

# Opcodes that ALWAYS require a scheduling point (unconditionally shared).
_DIRECT_SHARED_OPCODES = frozenset(
    {
        # Attribute access on (potentially shared) objects
        "LOAD_ATTR",
        "STORE_ATTR",
        "DELETE_ATTR",
        "LOAD_METHOD",  # 3.11 only (folded into LOAD_ATTR in 3.12)
        "LOAD_BOUND_METHOD",  # logical lookup in a private worker clone
        "LOAD_SPECIAL",  # 3.14+ context manager __enter__/__exit__
        "LOAD_SUPER_ATTR",  # 3.12+ super().attr
        # Global / name access
        "LOAD_GLOBAL",
        "STORE_GLOBAL",
        "DELETE_GLOBAL",
        "LOAD_NAME",
        "STORE_NAME",
        "DELETE_NAME",
        "LOAD_FROM_DICT_OR_GLOBALS",
        "LOAD_FROM_DICT_OR_DEREF",
        # Closure / cell variable access
        "LOAD_DEREF",
        "STORE_DEREF",
        "DELETE_DEREF",
        # Subscript / slice access
        "BINARY_SUBSCR",
        "STORE_SUBSCR",
        "DELETE_SUBSCR",
        "BINARY_SLICE",
        "STORE_SLICE",
    }
)

_POP_BOOL_JUMP_OPCODES = frozenset(
    {
        "POP_JUMP_IF_FALSE",
        "POP_JUMP_IF_TRUE",
        "POP_JUMP_FORWARD_IF_FALSE",
        "POP_JUMP_FORWARD_IF_TRUE",
        "POP_JUMP_BACKWARD_IF_FALSE",
        "POP_JUMP_BACKWARD_IF_TRUE",
    }
)
_PEEK_BOOL_JUMP_OPCODES = frozenset({"JUMP_IF_FALSE_OR_POP", "JUMP_IF_TRUE_OR_POP"})
_BOOL_TEST_OPCODES = frozenset({"TO_BOOL", "UNARY_NOT"}) | _POP_BOOL_JUMP_OPCODES | _PEEK_BOOL_JUMP_OPCODES

# Opcodes that MAY access shared state depending on shadow-stack operands.
_CONDITIONAL_SHARED_OPCODES = (
    frozenset(
        {
            "GET_ITER",
            "FOR_ITER",
            "CONTAINS_OP",
            "UNPACK_SEQUENCE",
            "UNPACK_EX",
            "COMPARE_OP",
            "DICT_UPDATE",
            "DICT_MERGE",
            "LIST_EXTEND",
            "SET_UPDATE",
            "BINARY_OP",
        }
    )
    | _BOOL_TEST_OPCODES
)

_CALL_OPCODES = frozenset({"CALL", "CALL_KW", "CALL_FUNCTION_EX"})

_SHARED_ACCESS_OPCODES = _DIRECT_SHARED_OPCODES | _CONDITIONAL_SHARED_OPCODES | _CALL_OPCODES


def _call_stack_layout(opname: str, arg: int, stack_len: int) -> tuple[int, int, int]:
    """Return ``(callable_start_from_end, arg_end_offset_from_end, eff_argc)`` for a CALL opcode."""
    if opname == "CALL":
        return arg + 1, 0, arg
    if opname == "CALL_KW":
        return arg + 2, 1, arg
    if _PY_VERSION >= (3, 14):
        return 3, 2, 0
    if arg & 1:
        return 3, 2, 0
    return 2, 1, 0


def _iter_call_callable_candidates(shadow: ShadowStack, opname: str, arg: int) -> tuple[Any, ...]:
    """Return the 1 or 2 shadow-stack slots that can hold the callable (never arguments)."""
    stack = shadow.stack
    slen = len(stack)
    start_depth, _, _ = _call_stack_layout(opname, arg, slen)
    out: list[Any] = []
    for depth in (start_depth + 1, start_depth):
        if 0 < depth <= slen:
            item = stack[-depth]
            if item is not None:
                out.append(item)
    return tuple(out)


def _call_might_report_access(shadow: ShadowStack, argc: int, opname: str = "CALL") -> bool:
    """Quick pre-check: does this CALL likely involve a C-method that reports access?

    Inspects only the callable slots (never argument slots) to avoid false
    matches on arguments like ``setattr(s, 'fn', list)``.
    """
    for item in _iter_call_callable_candidates(shadow, opname, argc):
        item_type = type(item)

        if id(item) in _PASSTHROUGH_BUILTINS:
            return True

        if item_type is _BUILTIN_METHOD_TYPE or item_type is _METHOD_WRAPPER_TYPE:
            self_obj = getattr(item, "__self__", None)
            if self_obj is not None:
                if not isinstance(self_obj, _C_METHOD_SKIP_SELF_TYPES):
                    return True
                method_name = getattr(item, "__name__", None)
                if method_name in _IMMUTABLE_SELF_ARG_READERS:
                    return True

        if item_type is type and item in _CONTAINER_CONSTRUCTORS:
            return True

        if item_type is _WRAPPER_DESCRIPTOR_TYPE or item_type is _METHOD_DESCRIPTOR_TYPE:
            objclass = getattr(item, "__objclass__", None)
            if objclass is not None and not issubclass(objclass, _IMMUTABLE_TYPES):
                return True

    return False


def _conditional_opcode_might_report(opname: str, arg: int, is_inplace: bool, shadow: ShadowStack) -> bool:
    """Return True if a conditional-shared opcode will report a shared-memory access."""
    if opname == "GET_ITER":
        return _get_iter_might_report_access(shadow)
    if opname == "FOR_ITER":
        return _for_iter_might_report_access(shadow)
    if opname in ("CONTAINS_OP", "UNPACK_SEQUENCE", "UNPACK_EX"):
        top = shadow.peek(0)
        return top is not None and not isinstance(top, _IMMUTABLE_TYPES)
    if opname in _BOOL_TEST_OPCODES:
        return isinstance(shadow.peek(0), _MUTABLE_CONTAINERS)
    if opname == "COMPARE_OP":
        return isinstance(shadow.peek(0), _MUTABLE_CONTAINERS) or isinstance(shadow.peek(1), _MUTABLE_CONTAINERS)
    if opname in ("DICT_UPDATE", "DICT_MERGE", "LIST_EXTEND", "SET_UPDATE"):
        src = shadow.peek(0)
        dst = shadow.peek(arg)
        return (src is not None and not isinstance(src, _IMMUTABLE_TYPES)) or (
            dst is not None and not isinstance(dst, _IMMUTABLE_TYPES)
        )
    if opname == "BINARY_OP":
        right = shadow.peek(0)
        left = shadow.peek(1)
        if is_inplace:
            return (left is not None and not isinstance(left, _IMMUTABLE_TYPES)) or isinstance(
                right, _MUTABLE_CONTAINERS
            )
        return isinstance(left, _MUTABLE_CONTAINERS) or isinstance(right, _MUTABLE_CONTAINERS)
    return False


def _is_iter_source_marker(item: Any) -> bool:
    return isinstance(item, list) and len(item) == 3 and item[0] == "__iter_source__"


def _get_iter_might_report_access(shadow: ShadowStack) -> bool:
    iterable = shadow.peek()
    return iterable is not None and not isinstance(iterable, _IMMUTABLE_TYPES)


def _for_iter_might_report_access(shadow: ShadowStack) -> bool:
    return _is_iter_source_marker(shadow.peek(1 if _PY_VERSION >= (3, 15) else 0))


def _untraced_genexpr_source_name(code: Any) -> str | None:
    """Identify a 3.15 generator source initialized before tracing begins."""
    if _PY_VERSION < (3, 15) or code.co_name != "<genexpr>":
        return None
    instructions = (instr for instr in _get_instructions(code).values() if instr.opname != "EXTENDED_ARG")
    prologue = tuple(islice(dropwhile(lambda instr: instr.opname in ("MAKE_CELL", "COPY_FREE_VARS"), instructions), 4))
    if (
        len(prologue) == 4
        and prologue[0].opname == "RESUME"
        and prologue[0].arg == 4
        and prologue[1].opname == "LOAD_FAST"
        and isinstance(prologue[1].argval, str)
        and prologue[2].opname == "GET_ITER"
        and prologue[3].opname == "RETURN_GENERATOR"
    ):
        return prologue[1].argval
    for instr in chain(prologue, instructions):
        if instr.opname == "RETURN_GENERATOR":
            break
        if instr.opname == "GET_ITER":
            raise RuntimeError("Cannot identify the source of an untraced generator-expression iterator")
    return None


def _is_shared_opcode(code: Any, instruction_offset: int) -> bool:
    """Check whether an opcode at the given offset is unconditionally shared."""
    fast = _get_fast_instructions(code).get(instruction_offset)
    if fast is None:
        return False
    return fast[3]


def _next_instruction_offset(code: Any, offset: int) -> int | None:
    """Return the smallest instruction offset strictly greater than *offset*."""
    next_offset: int | None = None
    for candidate in _get_fast_instructions(code):
        if candidate > offset and (next_offset is None or candidate < next_offset):
            next_offset = candidate
    return next_offset


def _process_opcode(
    frame: Any,
    scheduler: Any,
    thread_id: int,
) -> None:
    """Process a single opcode, updating the shadow stack and reporting accesses."""
    code = frame.f_code
    fast = _get_fast_instructions(code).get(frame.f_lasti)
    if fast is None:
        return
    op, instr_arg, instr_argval, _, precomputed_effect, is_subscr_binop, is_inplace_binop = fast

    shadow = scheduler.get_shadow_stack(id(frame))
    pending_pop_offset = shadow.pending_fallthrough_pop_offset
    if pending_pop_offset is not None:
        shadow.pending_fallthrough_pop_offset = None
        if frame.f_lasti == pending_pop_offset:
            shadow.pop()
    previous_opcode = shadow.last_opcode
    shadow.last_opcode = op
    engine = scheduler.engine
    execution = scheduler.execution
    elock = scheduler._engine_lock
    recorder = scheduler.trace_recorder
    sids = scheduler._stable_ids
    _observer_tls._last_step_receiver = None
    _track_dunder = getattr(scheduler, "_track_dunder_dict_accesses", False)

    if op == "RESUME" and instr_arg == 0 and not shadow.stack:
        source_name = _untraced_genexpr_source_name(code)
        if source_name is not None:
            iterable = frame.f_locals[source_name]
            if iterable is not None and not isinstance(iterable, _IMMUTABLE_TYPES):
                shadow.push(["__iter_source__", iterable, 0])
            else:
                shadow.push(None)
            shadow.push(None)
        return

    # === LOAD instructions: push values onto the shadow stack ===

    if op in ("LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_BORROW"):
        val = frame.f_locals.get(instr_argval)
        shadow.push(val)

    elif op in ("LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"):
        argval = instr_argval
        if isinstance(argval, tuple) and len(argval) == 2:
            shadow.push(frame.f_locals.get(argval[0]))
            shadow.push(frame.f_locals.get(argval[1]))
        else:
            shadow.push(None)
            shadow.push(None)

    elif op == "LOAD_GLOBAL":
        val = frame.f_globals.get(instr_argval)
        if val is None:
            _fb = getattr(frame, "f_builtins", None)
            if isinstance(_fb, dict):
                val = _fb.get(instr_argval)
        if instr_arg & 1:
            if _PY_VERSION >= (3, 13):
                shadow.push(val)
                shadow.push(None)
            else:
                shadow.push(None)
                shadow.push(val)
        else:
            shadow.push(val)
        _report_access(engine, execution, thread_id, frame.f_globals, instr_argval, elock, sids, "first_read")

    elif op == "LOAD_NAME":
        val = frame.f_locals.get(instr_argval)
        if val is None:
            val = frame.f_globals.get(instr_argval)
        if val is None:
            _fb = getattr(frame, "f_builtins", None)
            if isinstance(_fb, dict):
                val = _fb.get(instr_argval)
        shadow.push(val)
        _report_access(engine, execution, thread_id, frame.f_locals, instr_argval, elock, sids, "first_read")
        if frame.f_locals is not frame.f_globals:
            _report_access(engine, execution, thread_id, frame.f_globals, instr_argval, elock, sids, "first_read")

    elif op == "LOAD_FROM_DICT_OR_GLOBALS":
        mapping = shadow.pop()
        val = mapping.get(instr_argval) if isinstance(mapping, dict) else None
        if val is None:
            val = frame.f_globals.get(instr_argval)
        if val is None:
            _fb = getattr(frame, "f_builtins", None)
            if isinstance(_fb, dict):
                val = _fb.get(instr_argval)
        shadow.push(val)
        if mapping is not None and not isinstance(mapping, _IMMUTABLE_TYPES):
            _report_access(engine, execution, thread_id, mapping, instr_argval, elock, sids, "first_read")
        _report_access(engine, execution, thread_id, frame.f_globals, instr_argval, elock, sids, "first_read")

    elif op == "LOAD_FROM_DICT_OR_DEREF":
        mapping = shadow.pop()
        val = mapping.get(instr_argval) if isinstance(mapping, dict) else None
        if val is None:
            val = frame.f_locals.get(instr_argval)
        shadow.push(val)
        if mapping is not None and not isinstance(mapping, _IMMUTABLE_TYPES):
            _report_access(engine, execution, thread_id, mapping, instr_argval, elock, sids, "first_read")
        if instr_argval in code.co_freevars or instr_argval in code.co_cellvars:
            _report_access(
                engine, execution, thread_id, _CLOSURE_CELL_SENTINEL, instr_argval, elock, sids, "first_read"
            )

    elif op == "LOAD_DEREF":
        val = frame.f_locals.get(instr_argval)
        shadow.push(val)
        varname = instr_argval
        if varname in code.co_freevars or varname in code.co_cellvars:
            _report_access(engine, execution, thread_id, _CLOSURE_CELL_SENTINEL, varname, elock, sids, "first_read")

    elif op in ("LOAD_CONST", "LOAD_CONST_IMMORTAL", "LOAD_CONST_MORTAL", "LOAD_COMMON_CONSTANT"):
        shadow.push(instr_argval)

    elif op == "LOAD_SMALL_INT":
        shadow.push(instr_arg)

    # === Stack manipulation ===

    elif op == "COPY":
        n = instr_arg
        if n > 0 and len(shadow.stack) >= n:
            shadow.push(shadow.stack[-n])
        else:
            shadow.push(None)

    elif op == "SWAP":
        n = instr_arg
        if n > 0 and len(shadow.stack) >= n:
            shadow.stack[-1], shadow.stack[-n] = shadow.stack[-n], shadow.stack[-1]

    # === Attribute access ===

    elif op in ("LOAD_ATTR", "LOAD_BOUND_METHOD"):
        obj = shadow.pop()
        attr = instr_argval
        _observer_tls._last_step_receiver = obj
        if obj is None:
            _report_attr_access(engine, execution, thread_id, _UNKNOWN_OBJECT_SENTINEL, attr, elock, sids, "read")
        elif not isinstance(obj, _SUPPRESSED_IO_TYPES):
            _report_attr_access(
                engine, execution, thread_id, obj, attr, elock, sids, "read", track_dunder_dict=_track_dunder
            )
            _owner_cls = _defining_class_for_attr(obj, attr)
            if _owner_cls is not None:
                _report_attr_access(engine, execution, thread_id, _owner_cls, attr, elock, sids, "read")
        if recorder is not None and obj is not None:
            recorder.record(thread_id, frame, opcode="LOAD_ATTR", access_type="read", attr_name=attr, obj=obj)
        if obj is not None:
            try:
                val = _safe_getattr(obj, attr)
            except Exception:
                val = None
            # The adapter handles native methods itself. Preserve ordinary
            # C callables so e.g. memoryview.release still reports accesses.
            shadow.push(None if op == "LOAD_BOUND_METHOD" and is_raw_lock_method(val) else val)
            if val is not None and type(val) is not _BUILTIN_METHOD_TYPE and isinstance(val, (list, dict, set)):
                _report_access(engine, execution, thread_id, val, "__cmethods__", elock, sids, "weak_read")
        else:
            shadow.push(None if op == "LOAD_BOUND_METHOD" else _unknown_method(attr))
        if op == "LOAD_BOUND_METHOD" or (_PY_VERSION >= (3, 12) and instr_arg & 1):
            if _PY_VERSION >= (3, 13):
                shadow.push(None)
            elif shadow.stack:
                shadow.stack.insert(-1, None)
            else:
                shadow.push(None)

    elif op == "STORE_ATTR":
        obj = shadow.pop()  # TOS = object
        _val = shadow.pop()  # TOS1 = value
        _observer_tls._last_step_receiver = obj
        if obj is None:
            _report_attr_access(
                engine, execution, thread_id, _UNKNOWN_OBJECT_SENTINEL, instr_argval, elock, sids, "write"
            )
        elif not isinstance(obj, _SUPPRESSED_IO_TYPES):
            _report_attr_access(
                engine, execution, thread_id, obj, instr_argval, elock, sids, "write", track_dunder_dict=_track_dunder
            )
        if recorder is not None and obj is not None:
            recorder.record(thread_id, frame, opcode=op, access_type="write", attr_name=instr_argval, obj=obj)

    elif op == "LOAD_METHOD":
        obj = shadow.pop()
        attr = instr_argval
        _report_attr_access(
            engine,
            execution,
            thread_id,
            obj if obj is not None else _UNKNOWN_OBJECT_SENTINEL,
            attr,
            elock,
            sids,
            "read",
        )
        if recorder is not None and obj is not None:
            recorder.record(thread_id, frame, opcode=op, access_type="read", attr_name=attr, obj=obj)
        if obj is not None:
            try:
                _method_val = _safe_getattr(obj, attr)
            except Exception:
                _method_val = None
            shadow.push(_method_val)
        else:
            shadow.push(_unknown_method(attr))
        shadow.push(None)

    elif op == "LOAD_SUPER_ATTR":
        obj = shadow.pop()  # self
        _cls = shadow.pop()
        _super_fn = shadow.pop()
        attr = instr_argval
        _report_attr_access(
            engine,
            execution,
            thread_id,
            obj if obj is not None else _UNKNOWN_OBJECT_SENTINEL,
            attr,
            elock,
            sids,
            "read",
        )
        if recorder is not None and obj is not None:
            recorder.record(thread_id, frame, opcode=op, access_type="read", attr_name=attr, obj=obj)
        shadow.push(None)
        if _PY_VERSION >= (3, 12) and instr_arg & 1:
            shadow.push(None)

    elif op == "DELETE_ATTR":
        obj = shadow.pop()
        _report_attr_access(
            engine,
            execution,
            thread_id,
            obj if obj is not None else _UNKNOWN_OBJECT_SENTINEL,
            instr_argval,
            elock,
            sids,
            "write",
            track_dunder_dict=_track_dunder,
        )
        if recorder is not None and obj is not None:
            recorder.record(thread_id, frame, opcode=op, access_type="write", attr_name=instr_argval, obj=obj)

    elif op == "LOAD_SPECIAL":
        attr = _SPECIAL_NAMES.get(instr_arg, f"__special_{instr_arg}__")
        obj = shadow.pop()
        if obj is not None and not isinstance(obj, _SUPPRESSED_IO_TYPES):
            _report_attr_access(engine, execution, thread_id, obj, attr, elock, sids, "read")
        if obj is not None:
            try:
                val = _safe_getattr(obj, attr)
            except Exception:
                val = None
            shadow.push(val)
        else:
            shadow.push(None)
        shadow.push(None)

    elif op == "BEFORE_WITH":
        cm = shadow.pop()
        if cm is not None:
            try:
                exit_fn = _safe_getattr(cm, "__exit__")
            except Exception:
                exit_fn = None
            shadow.push(exit_fn)
        else:
            shadow.push(None)
        shadow.push(None)

    # === Subscript access ===

    elif op == "BINARY_SUBSCR":
        key = shadow.pop()
        container = shadow.pop()
        _kname = _subscript_key_name(key, container)
        _target = container if container is not None else _UNKNOWN_OBJECT_SENTINEL
        _report_access(engine, execution, thread_id, _target, _kname, elock, sids, "read")
        if container is not None and not isinstance(container, _IMMUTABLE_TYPES):
            _report_access(engine, execution, thread_id, container, "__cmethods__", elock, sids, "read")
            _expand_slice_reads(engine, execution, thread_id, container, key, elock, sids)
        if recorder is not None and container is not None:
            recorder.record(thread_id, frame, opcode=op, access_type="read", attr_name=str(_kname), obj=container)
        shadow.push(_safe_subscr_get(container, key))

    elif op == "STORE_SUBSCR":
        key = shadow.pop()
        container = shadow.pop()
        _val = shadow.pop()
        _kname = _subscript_key_name(key, container)
        _target = container if container is not None else _UNKNOWN_OBJECT_SENTINEL
        _report_access(engine, execution, thread_id, _target, _kname, elock, sids, "write")
        if container is not None and not isinstance(container, _IMMUTABLE_TYPES):
            # When key is None (shadow stack lost a computed key like d[str("a")] = 1
            # or lst[int(0)] = 1) or a slice, upgrade container-level "__cmethods__"
            # to a strong write so it conflicts with other STORE_SUBSCR writes.
            _cm_kind: _AccessKind = (
                "write" if (key is None or type(key) is slice or not _is_safe_key(key)) else "weak_write"
            )
            _report_access(engine, execution, thread_id, container, "__cmethods__", elock, sids, _cm_kind)
        if recorder is not None and container is not None:
            recorder.record(thread_id, frame, opcode=op, access_type="write", attr_name=str(_kname), obj=container)

    elif op == "BINARY_SLICE":
        _stop = shadow.pop()
        _start = shadow.pop()
        container = shadow.pop()
        _target = container if container is not None else _UNKNOWN_OBJECT_SENTINEL
        _report_access(engine, execution, thread_id, _target, "__slice__", elock, sids, "read")
        if container is not None and not isinstance(container, _IMMUTABLE_TYPES):
            _report_access(engine, execution, thread_id, container, "__cmethods__", elock, sids, "read")
            _expand_slice_reads(engine, execution, thread_id, container, slice(_start, _stop), elock, sids)
        if recorder is not None and container is not None:
            recorder.record(thread_id, frame, opcode=op, access_type="read", attr_name="__slice__", obj=container)
        shadow.push(None)

    elif op == "STORE_SLICE":
        _stop = shadow.pop()
        _start = shadow.pop()
        container = shadow.pop()
        _val = shadow.pop()
        _target = container if container is not None else _UNKNOWN_OBJECT_SENTINEL
        _report_access(engine, execution, thread_id, _target, "__slice__", elock, sids, "write")
        if container is not None and not isinstance(container, _IMMUTABLE_TYPES):
            _report_access(engine, execution, thread_id, container, "__cmethods__", elock, sids, "write")
        if recorder is not None and container is not None:
            recorder.record(thread_id, frame, opcode=op, access_type="write", attr_name="__slice__", obj=container)

    elif op == "DELETE_SUBSCR":
        key = shadow.pop()
        container = shadow.pop()
        _kname = _subscript_key_name(key, container)
        _target = container if container is not None else _UNKNOWN_OBJECT_SENTINEL
        _report_access(engine, execution, thread_id, _target, _kname, elock, sids, "write")
        if container is not None and not isinstance(container, _IMMUTABLE_TYPES):
            _report_access(engine, execution, thread_id, container, "__cmethods__", elock, sids, "write")
        if recorder is not None and container is not None:
            recorder.record(thread_id, frame, opcode=op, access_type="write", attr_name=str(_kname), obj=container)

    # === Container membership / truthiness / unpacking / comparison / merge ===

    elif op == "CONTAINS_OP":
        container = shadow.pop()
        _key = shadow.pop()
        if container is not None and not isinstance(container, _IMMUTABLE_TYPES):
            _report_access(engine, execution, thread_id, container, "__cmethods__", elock, sids, "read")
            if recorder is not None:
                recorder.record(
                    thread_id, frame, opcode=op, access_type="read", attr_name="__contains__", obj=container
                )
        shadow.push(None)

    elif op in ("TO_BOOL", "UNARY_NOT"):
        val = shadow.pop()
        if isinstance(val, _MUTABLE_CONTAINERS):
            _report_access(engine, execution, thread_id, val, "__cmethods__", elock, sids, "read")
            if recorder is not None:
                recorder.record(thread_id, frame, opcode=op, access_type="read", attr_name="__bool__", obj=val)
        shadow.push(None)

    elif op in _POP_BOOL_JUMP_OPCODES:
        val = shadow.pop()
        if isinstance(val, _MUTABLE_CONTAINERS):
            _report_access(engine, execution, thread_id, val, "__cmethods__", elock, sids, "read")
            if recorder is not None:
                recorder.record(thread_id, frame, opcode=op, access_type="read", attr_name="__bool__", obj=val)

    elif op in _PEEK_BOOL_JUMP_OPCODES:
        val = shadow.peek(0)
        if isinstance(val, _MUTABLE_CONTAINERS):
            _report_access(engine, execution, thread_id, val, "__cmethods__", elock, sids, "read")
            if recorder is not None:
                recorder.record(thread_id, frame, opcode=op, access_type="read", attr_name="__bool__", obj=val)
        shadow.pending_fallthrough_pop_offset = _next_instruction_offset(code, frame.f_lasti)

    elif op == "UNPACK_SEQUENCE":
        iterable = shadow.pop()
        if iterable is not None and not isinstance(iterable, _IMMUTABLE_TYPES):
            _report_access(engine, execution, thread_id, iterable, "__cmethods__", elock, sids, "read")
            if recorder is not None:
                recorder.record(thread_id, frame, opcode=op, access_type="read", attr_name="__unpack__", obj=iterable)
        count = instr_arg
        if isinstance(iterable, (list, tuple)) and type(iterable) in (list, tuple) and len(iterable) == count:
            for item in reversed(iterable):
                shadow.push(item)
        else:
            for _ in range(count):
                shadow.push(None)

    elif op == "UNPACK_EX":
        iterable = shadow.pop()
        if iterable is not None and not isinstance(iterable, _IMMUTABLE_TYPES):
            _report_access(engine, execution, thread_id, iterable, "__cmethods__", elock, sids, "read")
            if recorder is not None:
                recorder.record(thread_id, frame, opcode=op, access_type="read", attr_name="__unpack__", obj=iterable)
        total = (instr_arg & 0xFF) + 1 + (instr_arg >> 8)
        for _ in range(total):
            shadow.push(None)

    elif op == "COMPARE_OP":
        right = shadow.pop()
        left = shadow.pop()
        if isinstance(left, _MUTABLE_CONTAINERS):
            _report_access(engine, execution, thread_id, left, "__cmethods__", elock, sids, "read")
        if isinstance(right, _MUTABLE_CONTAINERS):
            _report_access(engine, execution, thread_id, right, "__cmethods__", elock, sids, "read")
        shadow.push(None)

    elif op in ("DICT_UPDATE", "DICT_MERGE", "LIST_EXTEND", "SET_UPDATE"):
        src = shadow.pop()
        dst = shadow.peek(instr_arg - 1) if instr_arg > 0 else None
        if src is not None and not isinstance(src, _IMMUTABLE_TYPES):
            _report_access(engine, execution, thread_id, src, "__cmethods__", elock, sids, "read")
        if dst is not None and not isinstance(dst, _IMMUTABLE_TYPES):
            _report_access(engine, execution, thread_id, dst, "__cmethods__", elock, sids, "write")
        if isinstance(dst, _ShadowKwargs):
            dst.merge(src if op == "DICT_MERGE" else None)

    # === Arithmetic and binary operations ===

    elif op == "BINARY_OP":
        if is_subscr_binop:
            key = shadow.pop()
            container = shadow.pop()
            _kname = _subscript_key_name(key, container)
            _target = container if container is not None else _UNKNOWN_OBJECT_SENTINEL
            _report_access(engine, execution, thread_id, _target, _kname, elock, sids, "read")
            if container is not None and not isinstance(container, _IMMUTABLE_TYPES):
                _report_access(engine, execution, thread_id, container, "__cmethods__", elock, sids, "read")
                _expand_slice_reads(engine, execution, thread_id, container, key, elock, sids)
            if recorder is not None and container is not None:
                recorder.record(thread_id, frame, opcode=op, access_type="read", attr_name=str(_kname), obj=container)
            shadow.push(_safe_subscr_get(container, key))
        else:
            right = shadow.pop()
            left = shadow.pop()
            if is_inplace_binop:
                if left is not None and not isinstance(left, _IMMUTABLE_TYPES):
                    _report_access(engine, execution, thread_id, left, "__cmethods__", elock, sids, "write")
                    if recorder is not None:
                        recorder.record(
                            thread_id, frame, opcode=op, access_type="write", attr_name="__inplace__", obj=left
                        )
                if isinstance(right, _MUTABLE_CONTAINERS):
                    _report_access(engine, execution, thread_id, right, "__cmethods__", elock, sids, "read")
                shadow.push(left if left is not None and not isinstance(left, _IMMUTABLE_TYPES) else None)
            else:
                if isinstance(left, _MUTABLE_CONTAINERS):
                    _report_access(engine, execution, thread_id, left, "__cmethods__", elock, sids, "read")
                if isinstance(right, _MUTABLE_CONTAINERS):
                    _report_access(engine, execution, thread_id, right, "__cmethods__", elock, sids, "read")
                shadow.push(None)

    # === Store / delete instructions ===

    elif op == "STORE_GLOBAL":
        shadow.pop()
        _report_access(engine, execution, thread_id, frame.f_globals, instr_argval, elock, sids, "write")

    elif op == "DELETE_GLOBAL":
        _report_access(engine, execution, thread_id, frame.f_globals, instr_argval, elock, sids, "write")

    elif op == "STORE_NAME":
        shadow.pop()
        _report_access(engine, execution, thread_id, frame.f_locals, instr_argval, elock, sids, "write")

    elif op == "DELETE_NAME":
        _report_access(engine, execution, thread_id, frame.f_locals, instr_argval, elock, sids, "write")

    elif op == "STORE_DEREF":
        shadow.pop()
        varname = instr_argval
        if varname in code.co_freevars or varname in code.co_cellvars:
            _report_access(engine, execution, thread_id, _CLOSURE_CELL_SENTINEL, varname, elock, sids, "write")

    elif op == "DELETE_DEREF":
        varname = instr_argval
        if varname in code.co_freevars or varname in code.co_cellvars:
            _report_access(engine, execution, thread_id, _CLOSURE_CELL_SENTINEL, varname, elock, sids, "write")

    elif op == "STORE_FAST":
        shadow.pop()

    elif op == "STORE_FAST_STORE_FAST":
        shadow.pop()
        shadow.pop()

    elif op == "STORE_FAST_LOAD_FAST":
        argval = instr_argval
        shadow.pop()
        if isinstance(argval, tuple) and len(argval) == 2:
            shadow.push(frame.f_locals.get(argval[1]))
        else:
            shadow.push(None)

    elif op == "STORE_FAST_MAYBE_NULL":
        shadow.pop()

    elif op == "LOAD_FAST_AND_CLEAR":
        val = frame.f_locals.get(instr_argval)
        shadow.push(val)

    # === Return/pop ===

    elif op in ("RETURN_VALUE", "RETURN_CONST"):
        shadow.pop()

    elif op == "POP_TOP":
        shadow.pop()

    # === Build instructions ===

    elif op == "BUILD_TUPLE":
        argc = instr_arg or 0
        tuple_items: list[Any] = [shadow.pop() for _ in range(argc)]
        tuple_items.reverse()
        shadow.push(tuple(tuple_items))

    elif op == "BUILD_MAP" and instr_arg == 0:
        shadow.push(_ShadowKwargs())
    elif op in ("BUILD_LIST", "BUILD_MAP", "BUILD_CONST_KEY_MAP", "LIST_TO_TUPLE"):
        # Record the stack effect only. Reconstructing these containers can
        # execute user-defined iteration, comparison or hashing a second time.
        for _ in range(1 - (precomputed_effect or 0)):
            shadow.pop()
        shadow.push(None)

    elif op == "BUILD_SLICE":
        argc = instr_arg or 2
        items: list[Any] = [shadow.pop() for _ in range(argc)]
        items.reverse()
        try:
            if argc == 2:
                shadow.push(slice(items[0], items[1]))
            else:
                shadow.push(slice(items[0], items[1], items[2]))
        except (TypeError, ValueError):
            shadow.push(None)

    # === Iterator operations ===

    elif op == "GET_ITER":
        iterable = shadow.peek()
        if iterable is not None and not isinstance(iterable, _IMMUTABLE_TYPES):
            shadow.pop()
            shadow.push(["__iter_source__", iterable, 0])
            _report_access(engine, execution, thread_id, iterable, "__cmethods__", elock, sids, "first_read")
        else:
            shadow.pop()
            shadow.push(None)
        if _PY_VERSION >= (3, 15):
            shadow.push(None)

    elif op == "FOR_ITER":
        top = shadow.peek(1 if _PY_VERSION >= (3, 15) else 0)
        if isinstance(top, list) and len(top) == 3 and top[0] == "__iter_source__":
            _iter_container = top[1]
            _iter_counter = top[2]
            if _iter_container is not None and not isinstance(_iter_container, _IMMUTABLE_TYPES):
                _report_access(
                    engine,
                    execution,
                    thread_id,
                    _iter_container,
                    _subscript_key_name(_iter_counter),
                    elock,
                    sids,
                    "first_read",
                )
                _report_access(engine, execution, thread_id, _iter_container, "__cmethods__", elock, sids, "read")
            top[2] = _iter_counter + 1
        shadow.push(None)

    elif op == "END_FOR":
        shadow.pop()

    elif op == "POP_ITER":
        if previous_opcode == "FOR_ITER":
            shadow.pop()
        shadow.pop()
        if _PY_VERSION >= (3, 15):
            shadow.pop()

    elif op == "END_SEND":
        result = shadow.pop()
        shadow.pop()
        if _PY_VERSION >= (3, 15):
            shadow.pop()
        shadow.push(result)

    # === Function/method calls ===

    elif op == "KW_NAMES":
        shadow.kw_names = code.co_consts[instr_arg]
    elif op == "PRECALL":
        pass

    elif op in _CALL_OPCODES:
        shadow.kw_names = ()
        _, arg_top_offset, eff_argc = _call_stack_layout(op, instr_arg, len(shadow.stack))
        _constructor_source: Any = None
        _slen = len(shadow.stack)

        # For CALL_FUNCTION_EX, positional args are unpacked from the iterable
        # at shadow.stack[-arg_top_offset] (true across Python 3.11-3.15+).
        _ex_args: tuple[Any, ...] | list[Any] | None = None
        _ex_unknown = False
        if op == "CALL_FUNCTION_EX":
            _star = shadow.stack[-arg_top_offset] if 0 < arg_top_offset <= _slen else None
            if type(_star) is tuple or type(_star) is list:
                _ex_args = _star
            else:
                _ex_unknown = True

        def _get_call_pos_arg(arg_idx: int) -> tuple[bool, Any]:
            if _ex_args is not None:
                if arg_idx < len(_ex_args):
                    return True, _ex_args[arg_idx]
                return False, None
            if eff_argc >= arg_idx + 1:
                depth = eff_argc - arg_idx + arg_top_offset
                if arg_top_offset < depth <= _slen:
                    return True, shadow.stack[-depth]
            return False, None

        for item in _iter_call_callable_candidates(shadow, op, instr_arg):
            item_type = type(item)

            if op == "CALL_FUNCTION_EX" and _bound_star_method(code, item):
                break

            # --- Strategy 1: Passthrough builtins ---
            _pt = _PASSTHROUGH_BUILTINS.get(id(item))
            if _pt is not None:
                _pt_kind_str, _pt_obj_idx, _pt_name_idx = _pt
                _pt_rw: Literal["read", "write"] = "read" if _pt_kind_str == "read" else "write"
                _is_attr_pt = id(item) in _ATTR_PASSTHROUGH_IDS
                if _ex_unknown:
                    _report_access(
                        engine,
                        execution,
                        thread_id,
                        _UNKNOWN_OBJECT_SENTINEL,
                        "__attrs__" if _is_attr_pt else "__cmethods__",
                        elock,
                        sids,
                        _pt_rw,
                    )
                    break
                _has_obj, _pt_target = _get_call_pos_arg(_pt_obj_idx)
                if _has_obj:
                    _raw: Any = None
                    if _pt_name_idx is not None:
                        _, _raw = _get_call_pos_arg(_pt_name_idx)
                    if _pt_target is None:
                        if _is_attr_pt and isinstance(_raw, str):
                            _report_attr_access(
                                engine, execution, thread_id, _UNKNOWN_OBJECT_SENTINEL, _raw, elock, sids, _pt_rw
                            )
                        else:
                            _fallback_key = (
                                _raw if isinstance(_raw, str) else ("__attrs__" if _is_attr_pt else "__cmethods__")
                            )
                            _report_access(
                                engine,
                                execution,
                                thread_id,
                                _UNKNOWN_OBJECT_SENTINEL,
                                _fallback_key,
                                elock,
                                sids,
                                _pt_rw,
                            )
                    elif not isinstance(_pt_target, _IMMUTABLE_TYPES):
                        if _is_attr_pt:
                            if isinstance(_raw, str):
                                _report_attr_access(
                                    engine,
                                    execution,
                                    thread_id,
                                    _pt_target,
                                    _raw,
                                    elock,
                                    sids,
                                    _pt_rw,
                                    track_dunder_dict=_track_dunder,
                                )
                            else:
                                # Computed attribute name: report strong read/write on
                                # (target, "__attrs__") so it conflicts with every named
                                # LOAD_ATTR / STORE_ATTR / DELETE_ATTR on target.
                                _report_access(
                                    engine, execution, thread_id, _pt_target, "__attrs__", elock, sids, _pt_rw
                                )
                                if _track_dunder:
                                    try:
                                        _pt_dict = object.__getattribute__(_pt_target, "__dict__")
                                        _report_access(
                                            engine, execution, thread_id, _pt_dict, "__cmethods__", elock, sids, _pt_rw
                                        )
                                    except AttributeError:
                                        pass
                        else:
                            _pt_attr: Any = (
                                _subscript_key_name(_raw, _pt_target) if _raw is not None else "__cmethods__"
                            )
                            _report_access(engine, execution, thread_id, _pt_target, _pt_attr, elock, sids, _pt_rw)
                            _pt_cm_kind: _AccessKind = (
                                "read"
                                if _pt_rw == "read"
                                else (
                                    "write"
                                    if (_raw is None or type(_raw) is slice or not _is_safe_key(_raw))
                                    else "weak_write"
                                )
                            )
                            _report_access(
                                engine, execution, thread_id, _pt_target, "__cmethods__", elock, sids, _pt_cm_kind
                            )
                break

            # --- Strategy 2: Bound C methods ---
            if item_type is _BUILTIN_METHOD_TYPE or item_type is _METHOD_WRAPPER_TYPE:
                self_obj = getattr(item, "__self__", None)
                if self_obj is not None and not isinstance(self_obj, _C_METHOD_SKIP_SELF_TYPES):
                    if isinstance(self_obj, _SUPPRESSED_IO_TYPES):
                        if not isinstance(self_obj, _DB_CURSOR_TYPES):
                            break
                    method_name = getattr(item, "__name__", None)
                    if method_name in _C_METHOD_READ_ONLY:
                        _report_access(engine, execution, thread_id, self_obj, "__cmethods__", elock, sids, "read")
                        if method_name in _VIEW_METHODS:
                            _constructor_source = self_obj
                    else:
                        _report_access(engine, execution, thread_id, self_obj, "__cmethods__", elock, sids, "write")
                    # Also track reads of any mutable container arguments passed to
                    # C methods (e.g. ``dict.update(src)``, ``list.extend(src)``).
                    if _ex_unknown:
                        _report_access(
                            engine, execution, thread_id, _UNKNOWN_OBJECT_SENTINEL, "__cmethods__", elock, sids, "read"
                        )
                    else:
                        _cm_argc = len(_ex_args) if _ex_args is not None else eff_argc
                        for _ai in range(_cm_argc):
                            _has_ma, _ma = _get_call_pos_arg(_ai)
                            if (
                                _has_ma
                                and _ma is not None
                                and _ma is not self_obj
                                and not isinstance(_ma, _IMMUTABLE_TYPES)
                                and not isinstance(_ma, _SUPPRESSED_IO_TYPES)
                            ):
                                _report_access(engine, execution, thread_id, _ma, "__cmethods__", elock, sids, "read")
                    break
                if self_obj is not None:
                    method_name = getattr(item, "__name__", None)
                    if method_name in _IMMUTABLE_SELF_ARG_READERS:
                        if _ex_unknown:
                            _report_access(
                                engine,
                                execution,
                                thread_id,
                                _UNKNOWN_OBJECT_SENTINEL,
                                "__cmethods__",
                                elock,
                                sids,
                                "read",
                            )
                            break
                        _has_arg, _arg_target = _get_call_pos_arg(0)
                        if _has_arg and _arg_target is not None and not isinstance(_arg_target, _IMMUTABLE_TYPES):
                            _report_access(
                                engine, execution, thread_id, _arg_target, "__cmethods__", elock, sids, "read"
                            )
                        break

            # --- Strategy 2b: Type constructors that iterate arguments ---
            if item_type is type and item in _CONTAINER_CONSTRUCTORS:
                if _ex_unknown:
                    _report_access(
                        engine, execution, thread_id, _UNKNOWN_OBJECT_SENTINEL, "__cmethods__", elock, sids, "read"
                    )
                    break
                _arg_count = len(_ex_args) if _ex_args is not None else eff_argc
                for _ci in range(_arg_count):
                    _has_c_arg, _c_arg = _get_call_pos_arg(_ci)
                    if _has_c_arg and _c_arg is not None and not isinstance(_c_arg, _IMMUTABLE_TYPES):
                        _report_access(engine, execution, thread_id, _c_arg, "__cmethods__", elock, sids, "read")
                        if _constructor_source is None:
                            _constructor_source = _c_arg
                break

            # --- Strategy 3: Wrapper & method descriptors (unbound C type methods) ---
            if item_type is _WRAPPER_DESCRIPTOR_TYPE or item_type is _METHOD_DESCRIPTOR_TYPE:
                objclass = getattr(item, "__objclass__", None)
                if objclass is not None and not issubclass(objclass, _IMMUTABLE_TYPES):
                    method_name = getattr(item, "__name__", None)
                    _wd_kind: _AccessKind = "read" if method_name in _C_METHOD_READ_ONLY else "write"
                    if _ex_unknown:
                        _report_access(
                            engine,
                            execution,
                            thread_id,
                            _UNKNOWN_OBJECT_SENTINEL,
                            "__cmethods__",
                            elock,
                            sids,
                            _wd_kind,
                        )
                        break
                    _has_wd, _wd_target = _get_call_pos_arg(0)
                    if _has_wd and _wd_target is not None and not isinstance(_wd_target, _IMMUTABLE_TYPES):
                        _report_access(engine, execution, thread_id, _wd_target, "__cmethods__", elock, sids, _wd_kind)
                        _wd_argc = len(_ex_args) if _ex_args is not None else eff_argc
                        for _ai in range(1, _wd_argc):
                            _has_ma, _ma = _get_call_pos_arg(_ai)
                            if (
                                _has_ma
                                and _ma is not None
                                and _ma is not _wd_target
                                and not isinstance(_ma, _IMMUTABLE_TYPES)
                                and not isinstance(_ma, _SUPPRESSED_IO_TYPES)
                            ):
                                _report_access(engine, execution, thread_id, _ma, "__cmethods__", elock, sids, "read")
                break

        if precomputed_effect is not None:
            effect = precomputed_effect
            if _PY_VERSION[:2] == (3, 11) and op == "CALL" and instr_arg > 0:
                effect -= instr_arg
            for _ in range(max(0, -effect)):
                shadow.pop()
            for _ in range(max(0, effect)):
                shadow.push(None)
        else:
            shadow.clear()

        if shadow.stack:
            shadow.stack[-1] = None
        else:
            shadow.push(None)

        if _constructor_source is not None and shadow.stack:
            shadow.stack[-1] = _constructor_source

    else:
        if precomputed_effect is not None:
            for _ in range(max(0, -precomputed_effect)):
                shadow.pop()
            for _ in range(max(0, precomputed_effect)):
                shadow.push(None)
        else:
            shadow.clear()


# ---------------------------------------------------------------------------
# Shared sys.monitoring helpers (used by _dpor_runtime and async_dpor.py)
# ---------------------------------------------------------------------------


ToolKind = Literal["profiler", "optimizer"]


def _resolve_tool_id(tool_kind: ToolKind) -> int:
    """Return the sys.monitoring tool ID matching *tool_kind*.

    ``"profiler"`` (default for DPOR) or ``"optimizer"`` (used by
    BytecodeShuffler so that random fuzzing and DPOR can coexist when
    nested, although in practice they aren't).
    """
    mon = sys.monitoring
    if tool_kind == "profiler":
        return mon.PROFILER_ID  # type: ignore[attr-defined,no-any-return]
    if tool_kind == "optimizer":
        return mon.OPTIMIZER_ID  # type: ignore[attr-defined,no-any-return]
    raise ValueError(f"Unknown tool_kind: {tool_kind!r}")


# ---------------------------------------------------------------------------
# sys.monitoring tool-ID ownership registry (finding 3)
# ---------------------------------------------------------------------------
#
# sys.monitoring tool IDs are a global, process-wide resource.  When
# ``use_tool_id`` raises ValueError the slot is already held.  We must only
# force-steal a slot we KNOW belongs to a previous frontrun run that has since
# finished or died — never an external profiler/optimizer or a concurrent
# frontrun run in another (still-alive) thread.  This registry maps each
# claimed tool_id to the ident of the frontrun thread that claimed it, so the
# recovery path can tell "stale frontrun run" apart from "live holder".  The
# tool name is part of the claim: a thread id alone is insufficient because an
# external tool can reclaim the interpreter slot while a leaked registry entry
# from that same long-lived thread remains.

_TOOL_OWNERS: dict[int, tuple[int, str]] = {}
_TOOL_OWNERS_LOCK = real_lock()


def _owner_thread_alive(owner_ident: int) -> bool:
    """Whether the thread that claimed a tool_id is still running."""
    return any(t.ident == owner_ident and t.is_alive() for t in threading.enumerate())


def setup_opcode_monitoring(
    *,
    tool_name: str,
    handle_py_start: Any,
    handle_py_return: Any,
    handle_instruction: Any,
    handle_py_unwind: Any = None,
    handle_py_resume: Any = None,
    handle_exception_handled: Any = None,
    tool_kind: ToolKind = "profiler",
    monitor_returns: bool = True,
    local_instruction_events: bool = False,
) -> int:
    """Set up sys.monitoring for opcode tracing. Returns the tool ID."""
    mon = sys.monitoring
    tool_id: int = _resolve_tool_id(tool_kind)

    with _TOOL_OWNERS_LOCK:
        try:
            mon.use_tool_id(tool_id, tool_name)  # type: ignore[attr-defined]
        except ValueError:
            prior = _TOOL_OWNERS.get(tool_id)
            if prior is None:
                held_by = mon.get_tool(tool_id)  # type: ignore[attr-defined]
                raise RuntimeError(
                    f"sys.monitoring tool id {tool_id} ({tool_kind}) is already in use "
                    f"by {held_by!r} and is not owned by frontrun; refusing to steal it. "
                    "Stop the other monitoring tool before running frontrun."
                ) from None
            prior_ident, prior_name = prior
            held_by = mon.get_tool(tool_id)  # type: ignore[attr-defined]
            if held_by != prior_name:
                del _TOOL_OWNERS[tool_id]
                raise RuntimeError(
                    f"sys.monitoring tool id {tool_id} ({tool_kind}) is already in use "
                    f"by {held_by!r} and is not owned by frontrun; refusing to steal it. "
                    "Stop the other monitoring tool before running frontrun."
                ) from None
            if prior_ident != threading.get_ident() and _owner_thread_alive(prior_ident):
                raise RuntimeError(
                    f"sys.monitoring tool id {tool_id} ({tool_kind}) is in use by a "
                    f"concurrent frontrun run (thread {prior_ident}); "
                    "frontrun runs that share a tool-id slot cannot overlap."
                ) from None
            _force_free_tool_id(tool_id)
            mon.use_tool_id(tool_id, tool_name)  # type: ignore[attr-defined]

        _TOOL_OWNERS[tool_id] = (threading.get_ident(), tool_name)

    events = mon.events.PY_START  # type: ignore[attr-defined]
    if local_instruction_events:
        events |= mon.events.PY_RESUME  # type: ignore[attr-defined]
    else:
        events |= mon.events.INSTRUCTION  # type: ignore[attr-defined]
    if monitor_returns:
        if not local_instruction_events:
            events |= mon.events.PY_RETURN  # type: ignore[attr-defined]
        events |= mon.events.PY_UNWIND  # type: ignore[attr-defined]
    if handle_exception_handled is not None:
        events |= mon.events.EXCEPTION_HANDLED  # type: ignore[attr-defined]
    mon.set_events(tool_id, events)  # type: ignore[attr-defined]
    mon.register_callback(tool_id, mon.events.PY_START, handle_py_start)  # type: ignore[attr-defined]
    if handle_py_resume is not None:
        mon.register_callback(tool_id, mon.events.PY_RESUME, handle_py_resume)  # type: ignore[attr-defined]
    if monitor_returns:
        mon.register_callback(tool_id, mon.events.PY_RETURN, handle_py_return)  # type: ignore[attr-defined]
        mon.register_callback(  # type: ignore[attr-defined]
            tool_id, mon.events.PY_UNWIND, handle_py_unwind if handle_py_unwind is not None else handle_py_return
        )
    if handle_exception_handled is not None:
        mon.register_callback(  # type: ignore[attr-defined]
            tool_id, mon.events.EXCEPTION_HANDLED, handle_exception_handled
        )
    mon.register_callback(tool_id, mon.events.INSTRUCTION, handle_instruction)  # type: ignore[attr-defined]
    return tool_id


def _force_free_tool_id(
    tool_id: int,
    *,
    enabled_codes: dict[int, Any] | None = None,
    enabled_lock: Any = None,
) -> None:
    """Unregister all callbacks, clear local events, and free *tool_id*."""
    mon = sys.monitoring
    mon.set_events(tool_id, 0)  # type: ignore[attr-defined]
    if enabled_codes is not None:
        if enabled_lock is not None:
            with enabled_lock:
                codes = list(enabled_codes.values())
                enabled_codes.clear()
        else:
            codes = list(enabled_codes.values())
            enabled_codes.clear()
        for code in codes:
            try:
                mon.set_local_events(tool_id, code, 0)  # type: ignore[attr-defined]
            except ValueError:
                pass
    mon.register_callback(tool_id, mon.events.PY_START, None)  # type: ignore[attr-defined]
    mon.register_callback(tool_id, mon.events.PY_RESUME, None)  # type: ignore[attr-defined]
    mon.register_callback(tool_id, mon.events.PY_RETURN, None)  # type: ignore[attr-defined]
    mon.register_callback(tool_id, mon.events.PY_UNWIND, None)  # type: ignore[attr-defined]
    mon.register_callback(tool_id, mon.events.EXCEPTION_HANDLED, None)  # type: ignore[attr-defined]
    mon.register_callback(tool_id, mon.events.INSTRUCTION, None)  # type: ignore[attr-defined]
    mon.free_tool_id(tool_id)  # type: ignore[attr-defined]


def teardown_opcode_monitoring(
    tool_id: int | None,
    *,
    enabled_codes: dict[int, Any] | None = None,
    enabled_lock: Any = None,
) -> None:
    """Tear down sys.monitoring for opcode tracing."""
    if tool_id is None:
        return
    with _TOOL_OWNERS_LOCK:
        # Only free a slot we still own; another run may have reclaimed it after
        # we died, in which case we must not stomp on it.
        owner = _TOOL_OWNERS.get(tool_id)
        if owner is not None and owner[0] == threading.get_ident():
            del _TOOL_OWNERS[tool_id]
            if sys.monitoring.get_tool(tool_id) == owner[1]:  # type: ignore[attr-defined]
                _force_free_tool_id(tool_id, enabled_codes=enabled_codes, enabled_lock=enabled_lock)


# ---------------------------------------------------------------------------
# Raw C lock opcode detection (for unpatched _thread.lock / _thread.RLock)
# ---------------------------------------------------------------------------

_RAW_LOCK_SPECIAL_OPS = frozenset({"BEFORE_WITH", "WITH_EXCEPT_START"})


_UNKNOWN_LOCK_METHOD = object()


def _bound_star_method(code: Any, item: Any) -> bool:
    # Unrelated star calls, including explicit __enter__/__exit__, still
    # need the usual observer even if this worker has other adapted methods.
    return bool(
        code.co_consts
        and type(code.co_consts[-1]) is LockCallPlan
        and (item is _UNKNOWN_LOCK_METHOD or is_raw_lock_method(item))
    )


def _unknown_method(name: str) -> Any:
    # A descriptor, for example, may have produced the receiver. Never
    # execute it from the observer to recover the value.
    return _UNKNOWN_LOCK_METHOD if name in ("acquire", "release", "locked") else None


def _parse_raw_lock_acquire_args(
    shadow: ShadowStack, opname: str, arg: int, *, pos_offset: int = 0
) -> tuple[bool, float]:
    """Handle direct C calls left in helpers outside the adapted worker.

    Only a proven untimed acquisition or immediate probe is safe here.
    Unknown values must never silently become a blocking wait. A positive
    deadline needs a replacement call because CPython still runs this CALL.
    """
    _, offset, argc = _call_stack_layout(opname, arg, len(shadow.stack))
    if opname == "CALL_FUNCTION_EX":
        star = shadow.peek(offset - 1)
        kw = shadow.peek(0) if offset == 2 else None
        if type(star) is not tuple or type(kw) is not _ShadowKwargs or kw.pairs is None:
            abort_lock_call("unresolved unpacked arguments")
        names = tuple(name for name, _ in kw.pairs)
        args = list(star[pos_offset:]) + [value for _, value in kw.pairs]
    else:
        names = shadow.peek(0) if opname == "CALL_KW" else shadow.kw_names
        if type(names) is not tuple or len(names) > argc - pos_offset:
            abort_lock_call("unresolved keyword names")
        args = [shadow.peek(offset + i) for i in reversed(range(argc - pos_offset))]
    positional = len(args) - len(names)
    if positional > 2 or any(type(name) is not str for name in names):
        abort_lock_call("unresolved arguments")
    params = ("blocking", "timeout")[:positional] + names
    if len(set(params)) != len(args) or not set(params) <= {"blocking", "timeout"}:
        abort_lock_call("invalid arguments")
    kwargs = dict(zip(params, args, strict=True))
    blocking = kwargs.get("blocking", True)
    timeout = kwargs.get("timeout", -1)
    if type(blocking) not in (bool, int) or type(timeout) not in (int, float, bool):
        abort_lock_call("unresolved arguments")
    if timeout > 0:
        abort_lock_call("timed acquisition outside the worker")
    return bool(blocking), timeout


def _detect_raw_lock_op(opname: str, arg: int, shadow: ShadowStack, code: Any) -> tuple[Any, str, Any, Any] | None:
    """Return ``(raw_lock, op_kind, blocking, timeout)`` if this opcode targets a raw C lock."""
    if opname == "BEFORE_WITH":
        cm = shadow.peek(0)
        if type(cm) in _RAW_LOCK_TYPES:
            return cm, "acquire", True, -1.0
        return None

    if opname == "WITH_EXCEPT_START":
        stack = shadow.stack
        slen = len(stack)
        for depth in (5, 4, 6):
            if depth <= slen:
                cand = stack[-depth]
                cand_type = type(cand)
                if (
                    (cand_type is _BUILTIN_METHOD_TYPE or cand_type is _METHOD_WRAPPER_TYPE)
                    and getattr(cand, "__name__", None) == "__exit__"
                    and type(getattr(cand, "__self__", None)) in _RAW_LOCK_TYPES
                ):
                    return cand.__self__, "release", True, -1.0
        return None

    if opname not in _CALL_OPCODES:
        return None

    for item in _iter_call_callable_candidates(shadow, opname, arg):
        if opname == "CALL_FUNCTION_EX" and _bound_star_method(code, item):
            return None
        if item is _UNKNOWN_LOCK_METHOD:
            abort_lock_call("unresolved receiver")
        item_type = type(item)
        if item_type is _BUILTIN_METHOD_TYPE or item_type is _METHOD_WRAPPER_TYPE:
            self_obj = getattr(item, "__self__", None)
            if type(self_obj) in _RAW_LOCK_TYPES:
                mname = getattr(item, "__name__", None)
                if mname == "__enter__":
                    return self_obj, "acquire", True, -1.0
                if mname == "acquire":
                    blocking, timeout = _parse_raw_lock_acquire_args(shadow, opname, arg)
                    return self_obj, "acquire", blocking, timeout
                if mname in ("release", "__exit__"):
                    return self_obj, "release", True, -1.0
                if mname == "locked":
                    return self_obj, "locked", True, -1.0
                return None
        elif item_type is _WRAPPER_DESCRIPTOR_TYPE or item_type is _METHOD_DESCRIPTOR_TYPE:
            objclass = getattr(item, "__objclass__", None)
            if objclass in _RAW_LOCK_TYPES:
                mname = getattr(item, "__name__", None)
                _, arg_top_offset, eff_argc = _call_stack_layout(opname, arg, len(shadow.stack))
                target = None
                if opname == "CALL_FUNCTION_EX":
                    star = shadow.stack[-arg_top_offset] if 0 < arg_top_offset <= len(shadow.stack) else None
                    if (type(star) is tuple or type(star) is list) and star:
                        target = star[0]
                elif eff_argc >= 1:
                    depth = eff_argc + arg_top_offset
                    if arg_top_offset < depth <= len(shadow.stack):
                        target = shadow.stack[-depth]
                if type(target) in _RAW_LOCK_TYPES:
                    if mname == "__enter__":
                        return target, "acquire", True, -1.0
                    if mname == "acquire":
                        blocking, timeout = _parse_raw_lock_acquire_args(shadow, opname, arg, pos_offset=1)
                        return target, "acquire", blocking, timeout
                    if mname in ("release", "__exit__"):
                        return target, "release", True, -1.0
                    if mname == "locked":
                        return target, "locked", True, -1.0
                return None
    return None


def random_shadow_limit(code: types.CodeType) -> int:
    """Last offset that could feed a native call in a random worker frame.

    Only discard a tail of the frame. Keep the whole frame if control can
    jump back into the tracked prefix or an exception can resume it. A call
    through a local/global alias still needs inspection even when its name
    has nothing to do with locks.
    """
    if code.co_exceptiontable:
        return len(code.co_code)
    fast = _get_fast_instructions(code)
    first_target = len(code.co_code)
    limit = -1
    bound_args: int | None = None
    for offset, ins in _get_instructions(code).items():
        op, arg = fast[offset][:2]
        if ins.is_jump_target:
            first_target = min(first_target, offset)
            bound_args = None
        if op == "LOAD_BOUND_METHOD":
            bound_args = 0
            continue
        if bound_args is not None:
            if op in ("LOAD_CONST", "LOAD_SMALL_INT", "LOAD_COMMON_CONSTANT"):
                bound_args += 1
                continue
            if op in ("PRECALL", "KW_NAMES"):
                continue
            if op == "CALL" and arg == bound_args:
                bound_args = None
                continue
        bound_args = None
        if op in _CALL_OPCODES or op in _RAW_LOCK_SPECIAL_OPS:
            limit = offset
    return limit if limit < first_target else len(code.co_code)


def _advance_lightweight_shadow_stack(
    code: Any, offset: int, frame: Any, shadow: ShadowStack, fast: _FastInstr
) -> None:
    """Update *shadow* without reporting accesses (used by BytecodeShuffler)."""
    op, instr_arg, instr_argval, _, precomputed_effect, is_subscr_binop, _ = fast
    pending_pop_offset = shadow.pending_fallthrough_pop_offset
    if pending_pop_offset is not None:
        shadow.pending_fallthrough_pop_offset = None
        if offset == pending_pop_offset:
            shadow.pop()
    previous_opcode = shadow.last_opcode
    shadow.last_opcode = op

    if op in ("LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_BORROW", "LOAD_FAST_AND_CLEAR", "LOAD_DEREF"):
        shadow.push(frame.f_locals.get(instr_argval))
    elif op in ("LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"):
        if isinstance(instr_argval, tuple) and len(instr_argval) == 2:
            shadow.push(frame.f_locals.get(instr_argval[0]))
            shadow.push(frame.f_locals.get(instr_argval[1]))
        else:
            shadow.push(None)
            shadow.push(None)
    elif op == "LOAD_GLOBAL":
        val = frame.f_globals.get(instr_argval)
        if val is None:
            fb = getattr(frame, "f_builtins", None)
            if isinstance(fb, dict):
                val = fb.get(instr_argval)
        if instr_arg & 1:
            if _PY_VERSION >= (3, 13):
                shadow.push(val)
                shadow.push(None)
            else:
                shadow.push(None)
                shadow.push(val)
        else:
            shadow.push(val)
    elif op == "LOAD_NAME":
        val = frame.f_locals.get(instr_argval)
        if val is None:
            val = frame.f_globals.get(instr_argval)
        if val is None:
            fb = getattr(frame, "f_builtins", None)
            if isinstance(fb, dict):
                val = fb.get(instr_argval)
        shadow.push(val)
    elif op in ("LOAD_CONST", "LOAD_CONST_IMMORTAL", "LOAD_CONST_MORTAL", "LOAD_COMMON_CONSTANT"):
        shadow.push(instr_argval)
    elif op == "LOAD_SMALL_INT":
        shadow.push(instr_arg)
    elif op == "COPY":
        if instr_arg > 0 and len(shadow.stack) >= instr_arg:
            shadow.push(shadow.stack[-instr_arg])
        else:
            shadow.push(None)
    elif op == "SWAP":
        if instr_arg > 0 and len(shadow.stack) >= instr_arg:
            shadow.stack[-1], shadow.stack[-instr_arg] = shadow.stack[-instr_arg], shadow.stack[-1]
    elif op == "LOAD_BOUND_METHOD":
        # The actual attribute lookup and binding happen once in the worker.
        shadow.pop()
        shadow.push(None)
        shadow.push(None)
    elif op == "LOAD_ATTR":
        obj = shadow.pop()
        val = _safe_getattr(obj, instr_argval) if obj is not None else _unknown_method(instr_argval)
        shadow.push(val)
        if _PY_VERSION >= (3, 12) and instr_arg & 1:
            if _PY_VERSION >= (3, 13):
                shadow.push(None)
            elif shadow.stack:
                shadow.stack.insert(-1, None)
            else:
                shadow.push(None)
    elif op == "LOAD_METHOD":
        obj = shadow.pop()
        shadow.push(_safe_getattr(obj, instr_argval) if obj is not None else _unknown_method(instr_argval))
        shadow.push(None)
    elif op == "LOAD_SPECIAL":
        attr = _SPECIAL_NAMES.get(instr_arg, f"__special_{instr_arg}__")
        obj = shadow.pop()
        shadow.push(_safe_getattr(obj, attr) if obj is not None else None)
        shadow.push(None)
    elif op == "BEFORE_WITH":
        cm = shadow.pop()
        shadow.push(_safe_getattr(cm, "__exit__") if cm is not None else None)
        shadow.push(None)
    elif op == "BINARY_SUBSCR" or (op == "BINARY_OP" and is_subscr_binop):
        key = shadow.pop()
        container = shadow.pop()
        shadow.push(_safe_subscr_get(container, key))
    elif op == "BUILD_TUPLE":
        argc = instr_arg or 0
        tuple_items: list[Any] = [shadow.pop() for _ in range(argc)]
        tuple_items.reverse()
        shadow.push(tuple(tuple_items))
    elif op == "DICT_MERGE" or op == "DICT_UPDATE":
        src = shadow.pop()
        dst = shadow.peek(instr_arg - 1) if instr_arg > 0 else None
        if isinstance(dst, _ShadowKwargs):
            dst.merge(src if op == "DICT_MERGE" else None)
    elif op == "BUILD_MAP" and instr_arg == 0:
        shadow.push(_ShadowKwargs())
    elif op in ("BUILD_LIST", "BUILD_MAP", "BUILD_CONST_KEY_MAP", "LIST_TO_TUPLE"):
        # Record the stack effect only. Reconstructing these containers can
        # execute user-defined iteration, comparison or hashing a second time.
        for _ in range(1 - (precomputed_effect or 0)):
            shadow.pop()
        shadow.push(None)

    elif op in _PEEK_BOOL_JUMP_OPCODES:
        shadow.pending_fallthrough_pop_offset = _next_instruction_offset(code, offset)
    elif op == "POP_ITER":
        if previous_opcode == "FOR_ITER":
            shadow.pop()
        shadow.pop()
        if _PY_VERSION >= (3, 15):
            shadow.pop()
    elif op == "STORE_FAST_LOAD_FAST":
        shadow.pop()
        if isinstance(instr_argval, tuple) and len(instr_argval) == 2:
            shadow.push(frame.f_locals.get(instr_argval[1]))
        else:
            shadow.push(None)
    elif op == "KW_NAMES":
        shadow.kw_names = code.co_consts[instr_arg]
    elif op == "PRECALL":
        pass
    elif op in _CALL_OPCODES:
        shadow.kw_names = ()
        if precomputed_effect is not None:
            effect = precomputed_effect
            if _PY_VERSION[:2] == (3, 11) and op == "CALL" and instr_arg > 0:
                effect -= instr_arg
            for _ in range(max(0, -effect)):
                shadow.pop()
            for _ in range(max(0, effect)):
                shadow.push(None)
        else:
            shadow.clear()
        if shadow.stack:
            shadow.stack[-1] = None
        else:
            shadow.push(None)
    elif precomputed_effect is not None:
        for _ in range(max(0, -precomputed_effect)):
            shadow.pop()
        for _ in range(max(0, precomputed_effect)):
            shadow.push(None)
    else:
        shadow.clear()


def intercept_raw_lock_for_random(code: Any, offset: int, frame: Any, shadow: ShadowStack) -> None:
    """Detect and cooperatively intercept raw C lock ops for random bytecode exploration."""
    fast = _get_fast_instructions(code).get(offset)
    if fast is None:
        return
    opname, arg = fast[0], fast[1]
    if opname in _CALL_OPCODES or opname in _RAW_LOCK_SPECIAL_OPS:
        raw_op = _detect_raw_lock_op(opname, arg, shadow, code)
        if raw_op is not None:
            raw_lock, kind, blocking, timeout = raw_op
            if kind == "acquire":
                intercept_raw_lock_acquire(raw_lock, blocking=blocking, timeout=timeout)
            elif kind == "release":
                queue_raw_lock_release(raw_lock)
            elif kind == "locked":
                report_raw_lock_locked(raw_lock)
    _advance_lightweight_shadow_stack(code, offset, frame, shadow, fast)


# ---------------------------------------------------------------------------
# Scheduling coarsening helper
# ---------------------------------------------------------------------------


def process_opcode_with_coarsening(
    code: Any,
    offset: int,
    frame: Any,
    scheduler: Any,
    thread_id: int,
    detect_io: bool,
    inspect_locks: bool = True,
) -> bool:
    """Process an opcode with scheduling coarsening, returning whether we yielded."""
    fast = _get_fast_instructions(code).get(offset)
    if fast is None:
        return False
    opname, arg, _, is_direct_shared, _, _, is_inplace = fast
    if inspect_locks and (opname in _CALL_OPCODES or opname in _RAW_LOCK_SPECIAL_OPS):
        shadow = scheduler.get_shadow_stack(id(frame))
        raw_op = _detect_raw_lock_op(opname, arg, shadow, code)
        if raw_op is not None:
            raw_lock, kind, blocking, timeout = raw_op
            if kind == "acquire":
                intercept_raw_lock_acquire(raw_lock, blocking=blocking, timeout=timeout)
                _process_opcode(frame, scheduler, thread_id)
                return True
            if kind == "release":
                queue_raw_lock_release(raw_lock)
                _process_opcode(frame, scheduler, thread_id)
                return False
            if kind == "locked":
                report_raw_lock_locked(raw_lock)
                _process_opcode(frame, scheduler, thread_id)
                return False
    if is_direct_shared:
        scheduler.report_and_wait(frame, thread_id)
        return True
    if opname in _CALL_OPCODES:
        if detect_io:
            scheduler.report_and_wait(frame, thread_id)
            return True
        shadow = scheduler.get_shadow_stack(id(frame))
        if _call_might_report_access(shadow, arg, opname):
            scheduler.report_and_wait(frame, thread_id)
            return True
        _process_opcode(frame, scheduler, thread_id)
        return False
    if opname in _CONDITIONAL_SHARED_OPCODES:
        shadow = scheduler.get_shadow_stack(id(frame))
        if _conditional_opcode_might_report(opname, arg, is_inplace, shadow):
            scheduler.report_and_wait(frame, thread_id)
            return True
    _process_opcode(frame, scheduler, thread_id)
    return False


# ---------------------------------------------------------------------------
# Unified settrace / sys.monitoring callback factories
# ---------------------------------------------------------------------------
#
# Both _dpor_runtime (sync threads) and async_dpor.py (async tasks) need
# essentially the same instrumentation wiring for sys.settrace (3.11)
# and sys.monitoring (3.12+).  The differences are parameterised:
#
#   get_thread_id()       — how to identify the current thread/task
#   on_opcode(c,o,f,tid)  — what to do per opcode (coarsening or plain)
#   remove_shadow_stack() — cleanup on frame return
#   detect_io             — affects dynamic-code filtering
#   is_active()           — early-out when scheduler is done (sync only)


def make_settrace_callback(
    *,
    get_thread_id: Any,
    on_opcode: Any,
    remove_shadow_stack: Any,
    on_exception_handled: Any = None,
    detect_io: bool = False,
    is_active: Any = None,
    inspect_locks: bool = True,
) -> Any:
    """Create a ``sys.settrace`` callback for opcode tracing."""
    pending_exc_frames: set[int] = set()

    def trace(frame: Any, event: str, arg: Any) -> Any:
        if inspect_locks and getattr(_scheduler_tls, "_pending_raw_lock_ops", None):
            flush_pending_raw_lock_ops()
        if is_active is not None and not is_active():
            return None

        if event == "call":
            filename = frame.f_code.co_filename
            if _should_trace_file(filename):
                if _is_dynamic_code(filename) and not _is_cmdline_user_code(filename, frame.f_globals):
                    if detect_io:
                        return None
                    caller = frame.f_back
                    if caller is None or not _should_trace_file(caller.f_code.co_filename):
                        return None
                frame.f_trace_opcodes = True
                return trace
            return None

        if event == "exception":
            if on_exception_handled is not None:
                pending_exc_frames.add(id(frame))
            return trace

        if event == "opcode":
            if inspect_locks:
                consts = frame.f_code.co_consts
                if consts and type(consts[-1]) is LockCallPlan and frame.f_lasti in consts[-1].hidden:
                    return trace
            thread_id = get_thread_id()
            if thread_id is not None:
                fid = id(frame)
                if fid in pending_exc_frames:
                    pending_exc_frames.discard(fid)
                    if on_exception_handled is not None:
                        on_exception_handled(frame.f_code, frame.f_lasti, frame, thread_id)
                yielded = on_opcode(frame.f_code, frame.f_lasti, frame, thread_id)
                if yielded:
                    # CPython 3.11 bug workaround (PyFrame_LocalsToFast).
                    frame.f_locals  # noqa: B018
            return trace

        if event == "return":
            fid = id(frame)
            pending_exc_frames.discard(fid)
            if remove_shadow_stack is None:
                return trace
            # Do not wipe shadow stack when a generator/coroutine yields (3.11).
            fast = _get_fast_instructions(frame.f_code).get(frame.f_lasti)
            if fast is None or fast[0] not in ("YIELD_VALUE", "RETURN_GENERATOR"):
                remove_shadow_stack(fid)
            return trace

        return trace

    return trace


def make_monitoring_callbacks(
    *,
    get_thread_id: Any,
    on_opcode: Any,
    remove_shadow_stack: Any,
    detect_io: bool = False,
    is_active: Any = None,
    inspect_locks: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """Create ``sys.monitoring`` callbacks for opcode tracing."""
    mon = sys.monitoring

    def handle_py_start(code: Any, instruction_offset: int) -> Any:
        if not _should_trace_file(code.co_filename):
            return mon.DISABLE  # type: ignore[attr-defined]
        if detect_io and _is_dynamic_code(code.co_filename):
            frame = sys._getframe(1)
            if not _is_cmdline_user_code(code.co_filename, frame.f_globals):
                return mon.DISABLE  # type: ignore[attr-defined]
        if _PY_VERSION >= (3, 15) and code.co_name == "<genexpr>":
            thread_id = get_thread_id()
            if thread_id is not None:
                frame = sys._getframe(1)
                on_opcode(code, instruction_offset, frame, thread_id)
        return None

    def handle_py_return(code: Any, instruction_offset: int, retval: Any) -> Any:
        if inspect_locks and getattr(_scheduler_tls, "_pending_raw_lock_ops", None):
            flush_pending_raw_lock_ops()
        if not _should_trace_file(code.co_filename):
            return mon.DISABLE  # type: ignore[attr-defined]
        thread_id = get_thread_id()
        if thread_id is not None:
            frame = sys._getframe(1)
            remove_shadow_stack(id(frame))
        return None

    def handle_py_unwind(code: Any, instruction_offset: int, exc: Any) -> Any:
        if inspect_locks and getattr(_scheduler_tls, "_pending_raw_lock_ops", None):
            flush_pending_raw_lock_ops()
        if not _should_trace_file(code.co_filename):
            return None
        thread_id = get_thread_id()
        if thread_id is not None:
            frame = sys._getframe(1)
            remove_shadow_stack(id(frame))
        return None

    def handle_instruction(code: Any, instruction_offset: int) -> Any:
        if inspect_locks:
            if getattr(_scheduler_tls, "_pending_raw_lock_ops", None):
                flush_pending_raw_lock_ops()
            consts = code.co_consts
            if consts and type(consts[-1]) is LockCallPlan and instruction_offset in consts[-1].hidden:
                # Local instruction events can be disabled per offset. These
                # instructions implement a lookup, never a user scheduling point.
                return mon.DISABLE  # type: ignore[attr-defined]
        if not _should_trace_file(code.co_filename):
            return mon.DISABLE  # type: ignore[attr-defined]
        if is_active is not None and not is_active():
            return None
        if _is_dynamic_code(code.co_filename):
            frame = sys._getframe(1)
            if not _is_cmdline_user_code(code.co_filename, frame.f_globals):
                if detect_io:
                    return mon.DISABLE  # type: ignore[attr-defined]
                caller = frame.f_back
                if caller is None or not _should_trace_file(caller.f_code.co_filename):
                    return None

        thread_id = get_thread_id()
        if thread_id is None:
            return None

        frame = sys._getframe(1)
        on_opcode(code, instruction_offset, frame, thread_id)
        return None

    return handle_py_start, handle_py_return, handle_py_unwind, handle_instruction


# ---------------------------------------------------------------------------
# High-level tracer-backend API
# ---------------------------------------------------------------------------
#
# This is the only API the rest of the codebase should use to install opcode-
# or line-level tracers.  It owns the dispatch between ``sys.settrace``
# (Python 3.11) and ``sys.monitoring`` (3.12+, mandatory on 3.14t free-
# threaded due to CPython issue #118415).
#
# Usage pattern for opcode tracing
# --------------------------------
# Opcode tracing is logically "global per scheduler".  ``sys.monitoring`` is
# globally registered and fires for every thread automatically; ``sys.settrace``
# is per-thread and must be installed inside each worker thread.
# The handle returned by ``start_opcode_trace`` captures both modes:
#
#     handle = start_opcode_trace(get_thread_id=..., on_opcode=..., ...)
#     try:
#         # In each worker thread:
#         install_thread_opcode_trace(handle)   # no-op on sys.monitoring
#         try:
#             ...do work...
#         finally:
#             uninstall_thread_opcode_trace(handle)
#     finally:
#         stop_opcode_trace(handle)
#
# Usage pattern for line tracing
# ------------------------------
# Line tracing always uses ``sys.settrace`` (no opcode events, so the
# free-threading bug does not apply).  Install per-thread:
#
#     install_thread_line_trace(trace_function)
#     try:
#         ...do work...
#     finally:
#         uninstall_thread_line_trace()


class OpcodeTraceHandle:
    """Opaque handle returned by :func:`start_opcode_trace`.

    Carries enough state to install/uninstall per-thread tracers (settrace
    backend) and to tear down the global monitoring tool (monitoring backend).
    """

    __slots__ = ("_enabled_codes", "_enabled_lock", "_settrace_callback", "_tool_id", "using_monitoring")

    def __init__(
        self,
        *,
        using_monitoring: bool,
        tool_id: int | None,
        settrace_callback: Any,
        enabled_codes: dict[int, Any] | None = None,
        enabled_lock: Any = None,
    ) -> None:
        self.using_monitoring = using_monitoring
        self._tool_id = tool_id
        self._settrace_callback = settrace_callback
        self._enabled_codes = enabled_codes
        self._enabled_lock = enabled_lock


def start_opcode_trace(
    *,
    get_thread_id: Any,
    on_opcode: Any,
    remove_shadow_stack: Any = None,
    on_exception_handled: Any = None,
    detect_io: bool = False,
    is_active: Any = None,
    tool_name: str = "frontrun",
    tool_kind: ToolKind = "profiler",
    monitor_returns: bool = True,
    inspect_locks: bool = True,
) -> OpcodeTraceHandle:
    """Start opcode-level tracing using the appropriate backend.

    On Python 3.12+ this immediately installs ``sys.monitoring`` callbacks
    using per-code-object local ``INSTRUCTION``/``PY_RETURN`` events enabled
    on demand from ``PY_START``/``PY_RESUME``, so untraced stdlib/frontrun
    code incurs zero per-instruction callback overhead.  On Python 3.11 it
    constructs a ``sys.settrace`` callback installed per worker thread.
    """

    def _noop_remove_shadow_stack(_frame_id: int) -> None:
        return None

    _remove_shadow_stack = remove_shadow_stack if remove_shadow_stack is not None else _noop_remove_shadow_stack

    if _USE_SYS_MONITORING:
        mon = sys.monitoring
        tool_id_val = _resolve_tool_id(tool_kind)
        local_events = mon.events.INSTRUCTION | (mon.events.PY_RETURN if monitor_returns else 0)  # type: ignore[attr-defined]
        enabled_lock = real_lock()
        # Track code objects by identity (holding a reference until teardown so
        # id() cannot be reused mid-session).  Using id(code) avoids CodeType.__eq__
        # conflating distinct exec()/eval() code objects with identical bytecode,
        # and calling set_local_events() unconditionally on first entry avoids a
        # CPython 3.12 bug where freeing another tool (e.g. OPTIMIZER_ID)
        # de-instruments bytecode while leaving stale get_local_events() bits on
        # PROFILER_ID.
        enabled_codes: dict[int, Any] = {}

        _, handle_py_return, handle_py_unwind, handle_instruction = make_monitoring_callbacks(
            get_thread_id=get_thread_id,
            on_opcode=on_opcode,
            remove_shadow_stack=_remove_shadow_stack,
            detect_io=detect_io,
            is_active=is_active,
            inspect_locks=inspect_locks,
        )

        def _enable_local_for_code(code: Any) -> Any:
            if not _should_trace_file(code.co_filename):
                return mon.DISABLE  # type: ignore[attr-defined]
            if _is_dynamic_code(code.co_filename):
                # Depth 2: _enable_local_for_code -> handle_py_start/resume -> user frame
                frame = sys._getframe(2)
                if not _is_cmdline_user_code(code.co_filename, frame.f_globals):
                    if detect_io:
                        return mon.DISABLE  # type: ignore[attr-defined]
                    caller = frame.f_back
                    if caller is None or not _should_trace_file(caller.f_code.co_filename):
                        return None
            cid = id(code)
            if cid not in enabled_codes:
                with enabled_lock:
                    if cid not in enabled_codes:
                        try:
                            mon.set_local_events(tool_id_val, code, local_events)  # type: ignore[attr-defined]
                            enabled_codes[cid] = code
                        except ValueError:
                            return None
            return None

        def handle_py_start(code: Any, instruction_offset: int) -> Any:
            res = _enable_local_for_code(code)
            if res is mon.DISABLE:  # type: ignore[attr-defined]
                return res
            if _PY_VERSION >= (3, 15) and code.co_name == "<genexpr>":
                thread_id = get_thread_id()
                if thread_id is not None:
                    frame = sys._getframe(1)
                    on_opcode(code, instruction_offset, frame, thread_id)
            return None

        def handle_py_resume(code: Any, instruction_offset: int) -> Any:
            return _enable_local_for_code(code)

        handle_exception_handled: Any = None
        if on_exception_handled is not None:

            def _handle_exc(code: Any, instruction_offset: int, exc: Any) -> Any:
                if inspect_locks and getattr(_scheduler_tls, "_pending_raw_lock_ops", None):
                    flush_pending_raw_lock_ops()
                if not _should_trace_file(code.co_filename):
                    return None
                if _is_dynamic_code(code.co_filename):
                    frame = sys._getframe(1)
                    if not _is_cmdline_user_code(code.co_filename, frame.f_globals):
                        if detect_io:
                            return None
                        caller = frame.f_back
                        if caller is None or not _should_trace_file(caller.f_code.co_filename):
                            return None
                thread_id = get_thread_id()
                if thread_id is not None:
                    frame = sys._getframe(1)
                    on_exception_handled(code, instruction_offset, frame, thread_id)
                return None

            handle_exception_handled = _handle_exc

        tool_id = setup_opcode_monitoring(
            tool_name=tool_name,
            handle_py_start=handle_py_start,
            handle_py_resume=handle_py_resume,
            handle_py_return=handle_py_return,
            handle_py_unwind=handle_py_unwind,
            handle_exception_handled=handle_exception_handled,
            handle_instruction=handle_instruction,
            tool_kind=tool_kind,
            monitor_returns=monitor_returns,
            local_instruction_events=True,
        )
        return OpcodeTraceHandle(
            using_monitoring=True,
            tool_id=tool_id,
            settrace_callback=None,
            enabled_codes=enabled_codes,
            enabled_lock=enabled_lock,
        )

    trace_callback = make_settrace_callback(
        get_thread_id=get_thread_id,
        on_opcode=on_opcode,
        remove_shadow_stack=remove_shadow_stack,
        on_exception_handled=on_exception_handled,
        detect_io=detect_io,
        is_active=is_active,
        inspect_locks=inspect_locks,
    )
    return OpcodeTraceHandle(using_monitoring=False, tool_id=None, settrace_callback=trace_callback)


def install_thread_opcode_trace(handle: OpcodeTraceHandle) -> None:
    """Install opcode tracing on the current thread.

    No-op when the sys.monitoring backend is in use (it is global, not
    per-thread).  On the sys.settrace backend, this calls
    ``sys.settrace(handle's callback)``.
    """
    if handle.using_monitoring:
        return
    sys.settrace(handle._settrace_callback)


def uninstall_thread_opcode_trace(handle: OpcodeTraceHandle) -> None:
    """Uninstall opcode tracing on the current thread.

    No-op when the sys.monitoring backend is in use.  On the sys.settrace
    backend, this calls ``sys.settrace(None)``.
    """
    if handle.using_monitoring:
        return
    sys.settrace(None)


def stop_opcode_trace(handle: OpcodeTraceHandle) -> None:
    """Stop opcode tracing and free any backend resources."""
    if handle.using_monitoring:
        teardown_opcode_monitoring(
            handle._tool_id,
            enabled_codes=handle._enabled_codes,
            enabled_lock=handle._enabled_lock,
        )


def install_thread_line_trace(trace_fn: Any) -> None:
    """Install a sys.settrace line-level trace function on the current thread.

    Used by ``_trace_marker_runtime`` for marker-based scheduling.  Line
    tracing is per-thread and does not use opcode events, so the
    free-threading PEP 669 path does not apply.
    """
    sys.settrace(trace_fn)


def uninstall_thread_line_trace() -> None:
    """Remove the sys.settrace function from the current thread."""
    sys.settrace(None)
