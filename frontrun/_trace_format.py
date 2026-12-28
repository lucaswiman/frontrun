"""Trace recording, filtering, and formatting for comprehensible race condition errors.

When frontrun finds a race condition, the raw counterexample is a list of thread
indices — one per bytecode instruction. This module transforms that into a
human-readable "story" of which source lines executed in which order.

The pipeline:
1. **Record** a TraceEvent at each opcode during the failing run.
2. **Filter** to events that touch shared state (LOAD_ATTR/STORE_ATTR, etc.)
3. **Deduplicate** consecutive events from the same thread on the same source line.
4. **Classify** the conflict pattern (lost update, order violation, etc.)
5. **Format** as an interleaved source-line trace.
"""

from __future__ import annotations

import dis
import linecache
import os
import weakref
from dataclasses import dataclass, field, replace
from typing import Any

from frontrun._real_threading import lock as real_lock

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TraceEvent:
    """A single recorded event from the trace."""

    step_index: int
    thread_id: int
    filename: str
    lineno: int
    function_name: str
    opcode: str
    access_type: str | None = None  # "read", "write", or None
    attr_name: str | None = None  # e.g. "value", "balance"
    obj_type_name: str | None = None  # e.g. "Counter", "BankAccount"
    call_chain: list[str] | None = None  # e.g. ["DB.dict", "do_incrs"]
    detail: str | None = None  # e.g. SQL text summary for C-level DB I/O


@dataclass(slots=True)
class SourceLineEvent:
    """A deduplicated, source-level event for display."""

    thread_id: int
    filename: str
    lineno: int
    function_name: str
    source_line: str
    access_type: str | None = None  # "read", "write", or None (if mixed, "read+write")
    attr_name: str | None = None
    obj_type_name: str | None = None
    call_chain: list[str] | None = None
    detail: str | None = None
    opcodes: list[tuple[str, str | None]] = field(default_factory=list, repr=False, compare=False)


# ---------------------------------------------------------------------------
# Frame introspection helpers
# ---------------------------------------------------------------------------


def qualified_name(frame: Any) -> str:
    """Get a qualified function name from a frame (e.g. ``DB.dict``)."""
    return frame.f_code.co_qualname


def build_call_chain(frame: Any, *, filter_fn: Any, max_depth: int = 3) -> list[str] | None:
    """Walk user-code frames from *frame* upward, returning qualified names.

    ``filter_fn(filename) -> bool`` selects which frames are user code
    (typically :func:`frontrun._tracing.should_trace_file`).
    Returns ``None`` when the chain would be empty.
    """
    chain: list[str] = []
    f: Any = frame
    while f is not None and len(chain) < max_depth:
        if filter_fn(f.f_code.co_filename):
            chain.append(qualified_name(f))
        f = f.f_back
    return chain or None


# ---------------------------------------------------------------------------
# Trace recorder
# ---------------------------------------------------------------------------


class TraceRecorder:
    """Accumulates TraceEvent objects during a single execution.

    Thread-safe: multiple threads call ``record()`` concurrently, each
    holding the scheduler lock (so ordering is deterministic).
    """

    __slots__ = ("events", "_step", "_lock", "enabled")

    def __init__(self, *, enabled: bool = True) -> None:
        self.events: list[TraceEvent] = []
        self._step = 0
        self._lock = real_lock()
        self.enabled = enabled

    def record(
        self,
        thread_id: int,
        frame: Any,
        opcode: str | None = None,
        access_type: str | None = None,
        attr_name: str | None = None,
        obj: Any = None,
        obj_type_name: str | None = None,
        call_chain: list[str] | None = None,
    ) -> None:
        """Record one trace event from a frame object."""
        if not self.enabled:
            return
        code = frame.f_code
        if obj_type_name is None and obj is not None:
            obj_type_name = type(obj).__name__

        with self._lock:
            step = self._step
            self._step += 1
            ev = TraceEvent(
                step_index=step,
                thread_id=thread_id,
                filename=code.co_filename,
                lineno=frame.f_lineno,
                function_name=code.co_name,
                opcode=opcode or "",
                access_type=access_type,
                attr_name=attr_name,
                obj_type_name=obj_type_name,
                call_chain=call_chain,
            )
            self.events.append(ev)

    def record_io(
        self,
        thread_id: int,
        resource_id: str,
        kind: str,
        *,
        call_chain: list[str] | None = None,
        detail: str | None = None,
    ) -> None:
        """Record an I/O event that has no Python frame (e.g. C-level socket I/O)."""
        if not self.enabled:
            return
        with self._lock:
            step = self._step
            self._step += 1
            ev = TraceEvent(
                step_index=step,
                thread_id=thread_id,
                filename="<C extension>",
                lineno=0,
                function_name="",
                opcode="IO",
                access_type=kind,
                attr_name=resource_id,
                obj_type_name="IO",
                call_chain=call_chain,
                detail=detail,
            )
            self.events.append(ev)

    def record_from_opcode(
        self,
        thread_id: int,
        frame: Any,
    ) -> None:
        """Record an event using the frame's current instruction.

        Used by the bytecode explorer, which doesn't do shadow-stack
        analysis. We inspect the instruction to extract access info.
        """
        if not self.enabled:
            return
        code = frame.f_code
        offset = frame.f_lasti
        instr = _get_instruction(code, offset)
        if instr is None:
            return

        op = instr.opname
        access_type: str | None = None
        attr_name: str | None = None

        if op == "LOAD_ATTR":
            access_type = "read"
            attr_name = instr.argval
        elif op == "STORE_ATTR":
            access_type = "write"
            attr_name = instr.argval
        elif op == "DELETE_ATTR":
            access_type = "write"
            attr_name = instr.argval
        elif op in ("BINARY_SUBSCR", "STORE_SUBSCR", "DELETE_SUBSCR"):
            access_type = "write" if op.startswith(("STORE", "DELETE")) else "read"
        elif op == "BINARY_OP":
            argrepr = instr.argrepr
            if argrepr and ("[" in argrepr or "NB_SUBSCR" in argrepr.upper()):
                access_type = "read"
        else:
            # Not an interesting opcode
            return

        self.record(
            thread_id=thread_id,
            frame=frame,
            opcode=op,
            access_type=access_type,
            attr_name=attr_name,
        )


# Lightweight instruction cache (separate from DPOR's to avoid cross-module coupling).
#
# Keyed weakly by the code object itself so GC'd dynamic code objects are evicted
# automatically instead of leaking memory, while live code objects cannot collide
# on reused id() values.
_instr_cache: weakref.WeakKeyDictionary[Any, dict[int, dis.Instruction]] = weakref.WeakKeyDictionary()


def _get_instruction(code: Any, offset: int) -> dis.Instruction | None:
    mapping = _instr_cache.get(code)
    if mapping is None:
        mapping = {}
        for inst in dis.get_instructions(code):
            mapping[inst.offset] = inst
        _instr_cache[code] = mapping
    return mapping.get(offset)


# ---------------------------------------------------------------------------
# Filtering and deduplication
# ---------------------------------------------------------------------------


def _is_shared_access(ev: TraceEvent) -> bool:
    """Return True if this event represents an access to shared state."""
    return ev.access_type is not None


def filter_to_shared_accesses(events: list[TraceEvent]) -> list[TraceEvent]:
    """Keep only events that access shared mutable state."""
    return [ev for ev in events if _is_shared_access(ev)]


def deduplicate_to_source_lines(events: list[TraceEvent]) -> list[SourceLineEvent]:
    """Collapse consecutive events from the same thread+line into one SourceLineEvent.

    When multiple opcodes on the same source line produce events (e.g.,
    LOAD_ATTR then STORE_ATTR for ``self.value += 1``), merge them into
    a single entry with a combined access_type — but only when they
    access the same (obj_type, attr_name) key.  Events with different
    keys on the same line get separate entries so that filtering can
    distinguish them later (e.g. an attribute read vs an I/O event).
    """
    if not events:
        return []

    result: list[SourceLineEvent] = []
    prev_tid = -1
    prev_lineno = -1
    prev_filename = ""
    prev_key: tuple[str | None, str | None] = (None, None)

    for ev in events:
        same_line = ev.thread_id == prev_tid and ev.lineno == prev_lineno and ev.filename == prev_filename
        ev_key = (ev.obj_type_name, ev.attr_name)
        same_key = ev_key == prev_key

        ev_opcode: str | None = getattr(ev, "opcode", None)
        ev_opcodes: list[tuple[str, str | None]] = (
            [(ev_opcode, ev.attr_name)] if ev_opcode is not None else list(getattr(ev, "opcodes", ()))
        )

        if same_line and same_key and result:
            last = result[-1]
            # Merge access types
            if last.access_type != ev.access_type and ev.access_type is not None:
                if last.access_type is None:
                    last.access_type = ev.access_type
                elif last.access_type == "read" and ev.access_type in ("write", "read+write"):
                    last.access_type = "read+write"
                elif last.access_type == "write" and ev.access_type in ("read", "read+write"):
                    last.access_type = "read+write"
            # Prefer more specific attr/detail info
            if ev.attr_name is not None and last.attr_name is None:
                last.attr_name = ev.attr_name
            if ev.obj_type_name is not None and last.obj_type_name is None:
                last.obj_type_name = ev.obj_type_name
            if ev.detail is not None and last.detail is None:
                last.detail = ev.detail
            last.opcodes.extend(ev_opcodes)
        else:
            source_line = linecache.getline(ev.filename, ev.lineno).strip()
            result.append(
                SourceLineEvent(
                    thread_id=ev.thread_id,
                    filename=ev.filename,
                    lineno=ev.lineno,
                    function_name=ev.function_name,
                    source_line=source_line,
                    access_type=ev.access_type,
                    attr_name=ev.attr_name,
                    obj_type_name=ev.obj_type_name,
                    call_chain=ev.call_chain,
                    detail=ev.detail,
                    opcodes=ev_opcodes,
                )
            )
            prev_tid = ev.thread_id
            prev_lineno = ev.lineno
            prev_filename = ev.filename
            prev_key = ev_key

    return result


# ---------------------------------------------------------------------------
# Conflict pattern classification
# ---------------------------------------------------------------------------


@dataclass
class ConflictInfo:
    """Description of the conflict pattern found in the trace."""

    pattern: str  # "lost_update", "stale_read", "write_write", "order_violation", "unknown"
    summary: str  # One-line human-readable explanation
    attr_name: str | None = None  # attribute involved, if identifiable


def classify_conflict(events: list[SourceLineEvent]) -> ConflictInfo:
    """Examine a filtered, deduplicated trace and classify the conflict type.

    Looks for classic patterns:
    - Lost update: R_a R_b W_a W_b (or R_a R_b W_b W_a)
    - Write-write: W_a W_b on same attribute without intervening sync
    """
    if not events:
        return ConflictInfo(pattern="unknown", summary="No shared-state accesses recorded.")

    # Track per-attribute access sequences across threads.
    # Expand merged "read+write" source-line events (such as ``x += 1``) into
    # ordered read/write steps so two threads executing an augmented assign on
    # the same line are recognized as a lost update rather than write-write.
    attr_accesses: dict[tuple[str | None, str], list[tuple[int, str]]] = {}
    io_attrs: set[tuple[str | None, str]] = set()
    for ev in events:
        key = (ev.obj_type_name, ev.attr_name or "(unknown)")
        seq = attr_accesses.setdefault(key, [])
        atype = ev.access_type or "unknown"
        if atype == "read+write":
            if ev.opcodes and ev.opcodes[0][0].startswith(("STORE", "DELETE")):
                seq.append((ev.thread_id, "write"))
                seq.append((ev.thread_id, "read"))
            else:
                seq.append((ev.thread_id, "read"))
                seq.append((ev.thread_id, "write"))
        else:
            seq.append((ev.thread_id, atype))
        if ev.obj_type_name == "IO":
            io_attrs.add(key)

    # Process non-I/O attributes first so Python-level conflicts take
    # priority over raw socket-level ones in the summary line.
    io_fallback: ConflictInfo | None = None
    for attr_key, accesses in attr_accesses.items():
        obj_type, attr_name = attr_key
        attr_display = f"{obj_type}.{attr_name}" if obj_type and obj_type != "IO" else attr_name
        threads_involved = sorted({tid for tid, _ in accesses})
        if len(threads_involved) < 2:
            continue

        is_io = attr_key in io_attrs

        # Check for lost-update pattern: two threads both read before either writes
        # Pattern: R_a ... R_b ... W_a ... W_b (or W_b before W_a)
        first_read: dict[int, int] = {}  # thread -> index of first read
        first_write: dict[int, int] = {}  # thread -> index of first write
        for i, (tid, atype) in enumerate(accesses):
            if atype in ("read", "read+write") and tid not in first_read:
                first_read[tid] = i
            if atype in ("write", "read+write") and tid not in first_write:
                first_write[tid] = i

        # Look for pairs where both threads read before either writes
        for t_a in threads_involved:
            for t_b in threads_involved:
                if t_a >= t_b:
                    continue
                r_a = first_read.get(t_a)
                r_b = first_read.get(t_b)
                w_a = first_write.get(t_a)
                w_b = first_write.get(t_b)

                if r_a is not None and r_b is not None and w_a is not None and w_b is not None:
                    # Both read before both write?
                    writes_start = min(w_a, w_b)
                    if r_a < writes_start and r_b < writes_start:
                        if is_io:
                            if io_fallback is None or io_fallback.pattern != "lost_update":
                                io_fallback = ConflictInfo(
                                    pattern="lost_update",
                                    summary=(
                                        f"Lost update via database I/O: threads {t_a} and {t_b} "
                                        f"both queried {attr_display} before either committed."
                                    ),
                                    attr_name=attr_name,
                                )
                        else:
                            return ConflictInfo(
                                pattern="lost_update",
                                summary=(
                                    f"Lost update: threads {t_a} and {t_b} both read "
                                    f"{attr_display} before either wrote it back."
                                ),
                                attr_name=attr_name,
                            )

        # Check for write-write without reads (simple overwrite)
        for t_a in threads_involved:
            for t_b in threads_involved:
                if t_a >= t_b:
                    continue
                w_a = first_write.get(t_a)
                w_b = first_write.get(t_b)
                if w_a is not None and w_b is not None:
                    if is_io:
                        io_fallback = io_fallback or ConflictInfo(
                            pattern="write_write",
                            summary=(
                                f"Concurrent database I/O: threads {t_a} and {t_b} both sent queries to {attr_display}."
                            ),
                            attr_name=attr_name,
                        )
                    else:
                        return ConflictInfo(
                            pattern="write_write",
                            summary=f"Write-write conflict: threads {t_a} and {t_b} both wrote to {attr_display}.",
                            attr_name=attr_name,
                        )

    if io_fallback is not None:
        return io_fallback

    # Fallback: we recorded shared accesses but couldn't classify the pattern
    all_threads = sorted({ev.thread_id for ev in events})
    return ConflictInfo(
        pattern="unknown",
        summary=f"Race condition involving threads {', '.join(map(str, all_threads))}.",
    )


# ---------------------------------------------------------------------------
# Trace condensation
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CollapsedRun:
    """Placeholder for a collapsed sequence of events from one thread."""

    count: int
    thread_id: int


def _find_conflicting_keys(events: list[SourceLineEvent]) -> set[tuple[str | None, str | None]]:
    """Find (obj_type, attr_name) pairs accessed by multiple threads with at least one write."""
    key_threads: dict[tuple[str | None, str | None], set[int]] = {}
    key_has_write: set[tuple[str | None, str | None]] = set()
    for ev in events:
        key = (ev.obj_type_name, ev.attr_name)
        key_threads.setdefault(key, set()).add(ev.thread_id)
        if ev.access_type in ("write", "read+write"):
            key_has_write.add(key)
    return {key for key, tids in key_threads.items() if len(tids) > 1 and key in key_has_write}


def _collapse_runs(lines: list[SourceLineEvent], *, max_lines: int) -> list[SourceLineEvent | CollapsedRun]:
    """Collapse consecutive same-thread events, keeping first and last of each run."""
    if not lines:
        return []

    # Group into runs of consecutive events from the same thread
    runs: list[tuple[int, list[SourceLineEvent]]] = []
    current_tid = -1
    current_run: list[SourceLineEvent] = []
    for ev in lines:
        if ev.thread_id != current_tid:
            if current_run:
                runs.append((current_tid, current_run))
            current_tid = ev.thread_id
            current_run = [ev]
        else:
            current_run.append(ev)
    if current_run:
        runs.append((current_tid, current_run))

    result: list[SourceLineEvent | CollapsedRun] = []
    for tid, run in runs:
        if len(run) <= 3:
            result.extend(run)
        else:
            result.append(run[0])
            result.append(CollapsedRun(count=len(run) - 2, thread_id=tid))
            result.append(run[-1])

    # Final cap: if still too long, take first half + last half.
    # Account for the CollapsedRun placeholder taking one slot.
    if len(result) > max_lines:
        first_half = max_lines // 2
        second_half = max_lines - first_half - 1  # -1 for the CollapsedRun
        dropped = result[first_half : len(result) - second_half] if second_half > 0 else result[first_half:]
        omitted = sum(item.count if isinstance(item, CollapsedRun) else 1 for item in dropped)
        tail = result[-second_half:] if second_half > 0 else []
        result = result[:first_half] + [CollapsedRun(count=omitted, thread_id=-1)] + tail

    return result


def _merge_consecutive(events: list[SourceLineEvent]) -> list[SourceLineEvent]:
    """Merge consecutive same-thread same-line events after filtering.

    After conflict-key filtering removes irrelevant events, previously
    non-adjacent entries with the same thread+line may become neighbours.
    This pass collapses them just like :func:`deduplicate_to_source_lines`.
    """
    if not events:
        return []
    result: list[SourceLineEvent] = [replace(events[0], opcodes=list(events[0].opcodes))]
    for ev in events[1:]:
        prev = result[-1]
        if (
            ev.thread_id == prev.thread_id
            and ev.lineno == prev.lineno
            and ev.filename == prev.filename
            and (ev.obj_type_name, ev.attr_name) == (prev.obj_type_name, prev.attr_name)
        ):
            if ev.access_type in ("write", "read+write") and prev.access_type == "read":
                prev.access_type = "read+write"
            elif ev.access_type in ("read", "read+write") and prev.access_type == "write":
                prev.access_type = "read+write"
            if ev.detail is not None and prev.detail is None:
                prev.detail = ev.detail
            prev.opcodes.extend(ev.opcodes)
        else:
            result.append(replace(ev, opcodes=list(ev.opcodes)))
    return result


def condense_trace(lines: list[SourceLineEvent], *, max_lines: int = 30) -> list[SourceLineEvent | CollapsedRun]:
    """Condense a trace to show only the essential interleaving.

    Strategy:
    1. Always filter to events involved in cross-thread data conflicts
       (same attribute accessed by 2+ threads with at least one write).
       After filtering, re-merge consecutive same-line events that were
       previously separated by now-removed entries.
    2. If still too long, collapse single-thread runs (keep first/last).
    3. Cap at ``max_lines``.

    Returns a mixed list of :class:`SourceLineEvent` and :class:`CollapsedRun`
    placeholders for the formatter to render.
    """
    # Always try to filter to cross-thread conflicting attributes —
    # this removes method lookups, lock accesses, and other noise
    # regardless of overall trace length.
    conflicting_keys = _find_conflicting_keys(lines)
    if conflicting_keys:
        filtered = [ev for ev in lines if (ev.obj_type_name, ev.attr_name) in conflicting_keys]
        if filtered:
            merged = _merge_consecutive(filtered)
            if len(merged) <= max_lines:
                return list(merged)
            lines = merged

    if len(lines) <= max_lines:
        return list(lines)

    # Strategy 2: collapse single-thread runs
    return _collapse_runs(lines, max_lines=max_lines)


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def format_trace(
    events: list[TraceEvent],
    *,
    num_threads: int,
    thread_names: list[str] | None = None,
    num_explored: int = 0,
    invariant_desc: str | None = None,
    show_opcodes: bool = False,
    reproduction_attempts: int = 0,
    reproduction_successes: int = 0,
    max_lines: int = 30,
) -> str:
    """Format a trace as a human-readable interleaved source-line display.

    Args:
        events: Raw trace events from a TraceRecorder.
        num_threads: Total number of threads.
        thread_names: Optional display names for threads.
        num_explored: Number of interleavings explored before finding the bug.
        invariant_desc: Description of the violated invariant.
        show_opcodes: If True, include opcode-level detail for each line.
        reproduction_attempts: How many times the schedule was replayed.
        reproduction_successes: How many replays reproduced the failure.
        max_lines: Maximum trace lines before condensation (default 30).

    Returns:
        Multi-line string suitable for printing or attaching to test output.
    """
    if thread_names is None:
        thread_names = [f"Thread {i}" for i in range(num_threads)]

    # Filter and deduplicate
    shared = filter_to_shared_accesses(events)
    if not shared:
        return _format_no_shared_accesses(num_explored=num_explored)

    lines = deduplicate_to_source_lines(shared)
    if not lines:
        return _format_no_shared_accesses(num_explored=num_explored)

    conflict = classify_conflict(lines)

    # Condense trace to show only the essential interleaving
    condensed = condense_trace(lines, max_lines=max_lines)

    # Build output
    parts: list[str] = []

    # Header
    if num_explored > 0:
        parts.append(f"Race condition found after {num_explored} interleavings.\n")
    else:
        parts.append("Race condition found.\n")

    # Conflict summary
    parts.append(f"  {conflict.summary}\n")

    # Interleaved trace
    parts.append("")
    max_thread_label = max((len(name) for name in thread_names), default=8)

    for item in condensed:
        if isinstance(item, CollapsedRun):
            if item.thread_id >= 0:
                thread_label = (
                    thread_names[item.thread_id] if item.thread_id < len(thread_names) else f"Thread {item.thread_id}"
                )
                parts.append(f"  {'':>{max_thread_label}} | ... {item.count} more lines from {thread_label}")
            else:
                parts.append(f"  {'':>{max_thread_label}} | ... {item.count} more lines omitted")
            continue

        line_ev = item
        tname = (
            thread_names[line_ev.thread_id] if line_ev.thread_id < len(thread_names) else f"Thread {line_ev.thread_id}"
        )
        label = tname.ljust(max_thread_label)

        # I/O events from C extensions have no source location
        is_io = line_ev.obj_type_name == "IO"
        if is_io:
            resource = line_ev.attr_name or "unknown"
            io_verb = {"read": "recv", "write": "send", "read+write": "send/recv"}.get(
                line_ev.access_type or "", line_ev.access_type or ""
            )
            parts.append(f"  {label} | {io_verb} {resource}")
            if line_ev.detail:
                indent = " " * (2 + max_thread_label) + " | "
                parts.append(f"{indent}{line_ev.detail}")
        else:
            short_file = _short_filename(line_ev.filename)
            loc = f"{short_file}:{line_ev.lineno}"
            access_tag = ""
            if line_ev.access_type:
                access_tag = f"  [{line_ev.access_type}]"
                if line_ev.attr_name:
                    if line_ev.obj_type_name:
                        access_tag = f"  [{line_ev.access_type} {line_ev.obj_type_name}.{line_ev.attr_name}]"
                    else:
                        access_tag = f"  [{line_ev.access_type} {line_ev.attr_name}]"

            src = line_ev.source_line
            parts.append(f"  {label} | {loc:<25s} {src}")
            if access_tag:
                indent = " " * (2 + max_thread_label) + " | "
                parts.append(f"{indent}{access_tag.lstrip()}")
        if line_ev.call_chain:
            indent = " " * (2 + max_thread_label) + " | "
            chain_str = " <- ".join(line_ev.call_chain)
            parts.append(f"{indent}Called from {chain_str}")

        # Optional opcode detail
        if show_opcodes:
            for op_name, op_attr in line_ev.opcodes:
                attr_detail = f" .{op_attr}" if op_attr else ""
                parts.append(f"  {'':>{max_thread_label}} |   {op_name}{attr_detail}")

    # Invariant description
    if invariant_desc:
        parts.append("")
        parts.append(f"  Invariant violated: {invariant_desc}")

    # Reproduction stats
    if reproduction_attempts > 0:
        parts.append("")
        pct = round(reproduction_successes * 100 / reproduction_attempts)
        parts.append(f"  Reproduced {reproduction_successes}/{reproduction_attempts} times ({pct}%)")

    parts.append("")
    return "\n".join(parts)


def _format_no_shared_accesses(*, num_explored: int = 0) -> str:
    """Fallback when no shared-state accesses were detected."""
    if num_explored > 0:
        return f"Race condition found after {num_explored} interleavings (no shared-state accesses recorded).\n"
    return "Race condition found (no shared-state accesses recorded).\n"


def _short_filename(path: str) -> str:
    """Convert an absolute path to a short display name."""
    return os.path.basename(path)
