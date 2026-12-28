"""Bind raw lock methods in private copies of synchronous worker functions.

An opcode notification observes a CALL but cannot consume the call or provide
its result. In particular, simulating a timeout there would be followed by a
second native wait. Bind the cooperative method after normal attribute lookup
and let Python evaluate all arguments and invoke it exactly once. No module,
class, closure cell or original function is modified.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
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


def _adapt_code(code: types.CodeType) -> types.CodeType:
    if not _METHODS.intersection(code.co_names) or any(c is bind_lock_method for c in code.co_consts):
        return code

    # Use the assembler to recalculate jumps, exception ranges, stack size,
    # cache entries and source positions across CPython versions.
    from bytecode import Bytecode, Instr

    instructions = Bytecode.from_code(code)
    changed = False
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
        null = Instr("PUSH_NULL", location=loc)
        bind = Instr("LOAD_CONST", cast(Any, bind_lock_method), location=loc)
        # Rotate [method, callable, NULL] (NULL first before 3.13)
        # to put the single argument on top.
        replacement = [bind, null] if sys.version_info >= (3, 13) else [null, bind]
        replacement.extend([Instr("SWAP", 2, location=loc), Instr("SWAP", 3, location=loc)])
        if sys.version_info < (3, 12):
            replacement.append(Instr("PRECALL", 1, location=loc))
        replacement.append(Instr("CALL", 1, location=loc))
        instructions[index : index + 1] = before + replacement + after
        changed = True
    return instructions.to_code() if changed else code


def adapt_lock_calls(worker: Callable[[_T], Any]) -> Callable[[_T], Any]:
    """Prepare the same worker for exploration and replay."""
    if type(worker) is types.MethodType:
        method = cast(types.MethodType, worker)
        return types.MethodType(adapt_lock_calls(method.__func__), method.__self__)
    if type(worker) is not types.FunctionType:
        return worker
    code = _adapt_code(worker.__code__)
    if code is worker.__code__:
        return worker
    adapted = types.FunctionType(code, worker.__globals__, worker.__name__, worker.__defaults__, worker.__closure__)
    adapted.__kwdefaults__ = worker.__kwdefaults__
    return adapted
