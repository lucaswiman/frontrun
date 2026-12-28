"""Bind raw lock methods in private copies of synchronous worker functions.

An opcode notification observes a CALL but cannot consume the call or provide
its result. In particular, simulating a timeout there would be followed by a
second native wait. Bind the cooperative method after normal attribute lookup
and let Python evaluate all arguments and invoke it exactly once. No module,
class, closure cell or original function is modified.
"""

from __future__ import annotations

import dis
import sys
import types
from collections.abc import Callable
from functools import lru_cache
from typing import Any, Never, TypeVar, cast

from frontrun._cooperative import _RAW_LOCK_TYPES, get_context, get_raw_lock_proxy
from frontrun._deadlock import SchedulerAbort

_METHODS = frozenset({"acquire", "release", "locked"})
_T = TypeVar("_T")


class UnmodeledLockCallError(Exception):
    """A pre-opcode hook cannot faithfully model this native call."""


def abort_lock_call(reason: str) -> Never:
    error = UnmodeledLockCallError(
        f"Cannot model a raw lock call ({reason}). Move the call into the worker or "
        "create the lock with threading.Lock or threading.RLock during setup."
    )
    ctx = get_context()
    if ctx is None:
        raise error
    ctx[0].report_error(error)
    raise SchedulerAbort(str(error))


def is_raw_lock_method(method: Any) -> bool:
    if type(method) is types.BuiltinMethodType:
        return type(method.__self__) in _RAW_LOCK_TYPES and method.__name__ in _METHODS
    if type(method) is types.MethodDescriptorType:
        return method.__objclass__ in _RAW_LOCK_TYPES and method.__name__ in _METHODS
    return False


def bind_lock_method(method: Any) -> Any:
    if not is_raw_lock_method(method):
        return method
    if type(method) is types.BuiltinMethodType:
        return getattr(get_raw_lock_proxy(method.__self__), method.__name__)

    def unbound(lock: Any, /, *args: Any, **kwargs: Any) -> Any:
        if type(lock) is not method.__objclass__:
            return method(lock, *args, **kwargs)
        return getattr(get_raw_lock_proxy(lock), method.__name__)(*args, **kwargs)

    return unbound


class LockCallPlan:
    """Offsets in a private worker clone. Only the original operations get turns."""

    __slots__ = ("hidden", "methods")

    def __init__(self, hidden: set[int], methods: set[int]) -> None:
        self.hidden = frozenset(hidden)
        self.methods = frozenset(methods)


@lru_cache(maxsize=256)
def _adapt_code(_identity: int, code: types.CodeType) -> types.CodeType:
    # Code objects with different source files can compare equal. Include
    # their identity in the bounded cache, and never cache closures or workers.
    # Use the assembler to recalculate jumps, exception ranges, stack size,
    # cache entries and source positions across CPython versions.
    from bytecode import Bytecode, Instr

    instructions = Bytecode.from_code(code)
    hidden: set[int] = set()
    methods: set[int] = set()
    for index in reversed(range(len(instructions))):
        op = instructions[index]
        if not isinstance(op, Instr) or op.name not in ("LOAD_METHOD", "LOAD_ATTR", "CALL_FUNCTION_EX"):
            continue
        loc = op.location
        if op.name == "CALL_FUNCTION_EX":
            # Star calls use an ordinary attribute load. Bind the callable
            # in its call slot so merely inspecting a method stays transparent.
            # The NULL slot moved above the callable in 3.13. Since 3.14
            # there is always a kwargs slot, even with no keyword arguments.
            kwargs_slot = sys.version_info >= (3, 14) or bool(cast(int, op.arg) & 1)
            depth = 2 + int(kwargs_slot) + int(sys.version_info >= (3, 13))
            before = [Instr("SWAP", depth, location=loc)]
            after = [Instr("SWAP", depth, location=loc), op]
            hidden.update((id(before[0]), id(after[0])))
        else:
            if sys.version_info >= (3, 12):
                is_call, name = cast(tuple[bool, str], op.arg)
            else:
                is_call, name = op.name == "LOAD_METHOD", op.arg
            if not is_call or name not in _METHODS:
                continue
            # Keep descriptor lookup in the worker's own frame.
            attr = (False, name) if sys.version_info >= (3, 12) else name
            before = [Instr("LOAD_ATTR", attr, location=loc)]
            after = [Instr("PUSH_NULL", location=loc)]
            if sys.version_info < (3, 13):
                after.append(Instr("SWAP", 2, location=loc))
            methods.add(id(before[0]))
            hidden.update(map(id, after))
        null = Instr("PUSH_NULL", location=loc)
        bind = Instr("LOAD_CONST", cast(Any, bind_lock_method), location=loc)
        # Rotate [method, callable, NULL] (NULL first before 3.13)
        # to put the single argument on top.
        replacement = [bind, null] if sys.version_info >= (3, 13) else [null, bind]
        replacement.extend([Instr("SWAP", 2, location=loc), Instr("SWAP", 3, location=loc)])
        if sys.version_info < (3, 12):
            replacement.append(Instr("PRECALL", 1, location=loc))
        replacement.append(Instr("CALL", 1, location=loc))
        hidden.update(map(id, replacement))
        instructions[index : index + 1] = before + replacement + after
    if not hidden:
        return code

    # Resolve offsets *after* assembly, including caches and widened operands.
    # Keep the plan with the private code so no registration or teardown is
    # needed. A mismatch must fail before running a misaligned schedule.
    adapted = instructions.to_code()
    logical = (op for op in instructions if isinstance(op, Instr) and op.name != "EXTENDED_ARG")
    hidden_offsets: set[int] = set()
    method_offsets: set[int] = set()
    prefixes: list[int] = []
    for ins in dis.get_instructions(adapted):
        if ins.opname == "EXTENDED_ARG":
            prefixes.append(ins.offset)
            continue
        item = next(logical)
        if id(item) in hidden:
            hidden_offsets.update(prefixes)
            hidden_offsets.add(ins.offset)
        elif id(item) in methods:
            method_offsets.add(ins.offset)
        prefixes.clear()
    if next(logical, None) is not None or len(method_offsets) != len(methods) or len(hidden_offsets) < len(hidden):
        raise RuntimeError("Cannot align lock instrumentation with worker bytecode")
    plan = LockCallPlan(hidden_offsets, method_offsets)
    return adapted.replace(co_consts=(*adapted.co_consts, plan))


def adapt_lock_calls(worker: Callable[[_T], Any]) -> Callable[[_T], Any]:
    """Prepare the same worker for exploration and replay."""
    if type(worker) is types.MethodType:
        method = cast(types.MethodType, worker)
        return types.MethodType(adapt_lock_calls(method.__func__), method.__self__)
    if type(worker) is not types.FunctionType:
        return worker
    original = worker.__code__
    if not _METHODS.intersection(original.co_names) or (
        original.co_consts and type(original.co_consts[-1]) is LockCallPlan
    ):
        return worker
    code = _adapt_code(id(original), original)
    if code is original:
        return worker
    adapted = types.FunctionType(code, worker.__globals__, worker.__name__, worker.__defaults__, worker.__closure__)
    adapted.__kwdefaults__ = worker.__kwdefaults__
    return adapted
