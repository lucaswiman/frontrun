"""Interactive HTML report for DPOR exploration visualization.

Records per-execution data (schedule traces, thread switch points with
source/stack context, detected races) and generates a self-contained HTML
file with an SVG timeline viewer built on web components.
"""

from __future__ import annotations

import json
import linecache
import os
from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Global sentinel set by the pytest plugin (--frontrun-report flag)
# ---------------------------------------------------------------------------
_global_report_path: str | None = None

# Maximum number of executions to record (avoid unbounded memory)
_MAX_RECORDED_EXECUTIONS = 1000


def _strip_none(d: dict[str, Any], *, keep: frozenset[str] = frozenset()) -> dict[str, Any]:
    """Remove keys with None values to reduce JSON size.

    Keys listed in *keep* are preserved even when their value is None.
    """
    return {k: v for k, v in d.items() if v is not None or k in keep}


_SAFE_SCALAR_TYPES = (int, float, bool, complex, type(None))
_MAX_SAFE_CONTAINER_ITEMS = 8
_MAX_SAFE_REPR_DEPTH = 2


def _safe_repr_inner(obj: Any, max_len: int, depth: int) -> str:
    """Format *obj* without invoking any user-defined ``__repr__`` or property."""
    obj_type = type(obj)
    if obj_type in _SAFE_SCALAR_TYPES:
        return repr(obj)
    if obj_type is str:
        # Slice before repr() so huge strings aren't copied in full.
        return repr(obj[: max_len + 1])
    if obj_type in (bytes, bytearray):
        return repr(bytes(obj[: max_len + 1]))
    if depth >= _MAX_SAFE_REPR_DEPTH:
        return f"<{obj_type.__name__}>"
    if obj_type is tuple:
        items = [_safe_repr_inner(v, max_len, depth + 1) for v in obj[:_MAX_SAFE_CONTAINER_ITEMS]]
        if len(obj) > _MAX_SAFE_CONTAINER_ITEMS:
            items.append("...")
        suffix = "," if len(obj) == 1 else ""
        return f"({', '.join(items)}{suffix})"
    if obj_type is list:
        items = [_safe_repr_inner(v, max_len, depth + 1) for v in obj[:_MAX_SAFE_CONTAINER_ITEMS]]
        if len(obj) > _MAX_SAFE_CONTAINER_ITEMS:
            items.append("...")
        return f"[{', '.join(items)}]"
    if obj_type in (set, frozenset):
        items = []
        for idx, v in enumerate(obj):
            if idx >= _MAX_SAFE_CONTAINER_ITEMS:
                items.append("...")
                break
            items.append(_safe_repr_inner(v, max_len, depth + 1))
        inner = ", ".join(items)
        if obj_type is frozenset:
            return f"frozenset({{{inner}}})"
        return f"{{{inner}}}" if inner else "set()"
    if obj_type is dict:
        items = []
        for idx, (k, v) in enumerate(obj.items()):
            if idx >= _MAX_SAFE_CONTAINER_ITEMS:
                items.append("...")
                break
            items.append(f"{_safe_repr_inner(k, max_len, depth + 1)}: {_safe_repr_inner(v, max_len, depth + 1)}")
        return f"{{{', '.join(items)}}}"
    try:
        return object.__repr__(obj)
    except Exception:
        return f"<{obj_type.__name__}>"


def _safe_repr(obj: Any, max_len: int = 80) -> str:  # pyright: ignore[reportUnusedFunction] — imported by _dpor_runtime at runtime
    """Return a truncated, side-effect-free repr suitable for JSON embedding.

    Never invokes user-defined ``__repr__`` methods (which could mutate shared
    state and alter race outcomes during exploration).
    """
    r = _safe_repr_inner(obj, max_len, 0)
    if len(r) > max_len:
        return r[: max_len - 3] + "..."
    return r


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class StepEvent:
    """Lightweight per-step record: what happened at each schedule step."""

    thread_id: int
    filename: str
    lineno: int
    function_name: str
    opcode: str
    source_line: str
    access_type: str | None = None
    attr_name: str | None = None
    obj_type_name: str | None = None
    value_repr: str | None = None  # repr of the value loaded/stored


@dataclass(slots=True)
class SwitchPoint:
    """Data captured at a thread switch during one DPOR execution."""

    schedule_index: int
    from_thread: int | None  # None at the very start
    to_thread: int
    filename: str
    lineno: int
    function_name: str
    opcode: str
    source_line: str
    shadow_stack_top5: list[str]
    access_type: str | None = None
    attr_name: str | None = None
    obj_type_name: str | None = None


@dataclass(slots=True)
class LockEvent:
    """A lock acquire or release event recorded during one DPOR execution."""

    schedule_index: int
    thread_id: int
    event_type: str  # "acquire" or "release"
    lock_id: int  # Python id() of the lock object


@dataclass(slots=True)
class ExecutionRecord:
    """Record of one DPOR execution."""

    index: int
    schedule_trace: list[int]
    switch_points: list[SwitchPoint]
    invariant_held: bool | None
    was_deadlock: bool
    race_info: list[dict[str, Any]] | None = None
    step_events: dict[int, StepEvent] = field(default_factory=dict)
    lock_events: list[LockEvent] = field(default_factory=list)
    # Length of schedule_trace at the moment an error was first detected.
    # Steps at/after this index are teardown artifacts; renderer should stop here.
    deadlock_at: int | None = None
    # Human-readable description of the deadlock cycle, e.g.
    # "thread 0 -> lock 0x... -> thread 1 -> lock 0x... -> thread 0"
    deadlock_cycle_description: str | None = None
    truncated: bool = False


@dataclass
class ExplorationReport:
    """Full DPOR exploration data for visualization."""

    num_threads: int
    thread_names: list[str]
    executions: list[ExecutionRecord] = field(default_factory=list)
    source_files: dict[str, list[str]] = field(default_factory=dict)
    truncated: bool = False
    omitted_executions: int = 0

    def _collect_source_files(self) -> None:
        """Populate source_files from filenames referenced in switch points and step events."""
        seen: set[str] = set()
        for ex in self.executions:
            for sp in ex.switch_points:
                if sp.filename and sp.filename not in seen and not sp.filename.startswith("<"):
                    seen.add(sp.filename)
            for se in ex.step_events.values():
                if se.filename and se.filename not in seen and not se.filename.startswith("<"):
                    seen.add(se.filename)
        for filename in sorted(seen):
            try:
                linecache.checkcache(filename)
                lines = linecache.getlines(filename)
                self.source_files[filename] = [line.rstrip("\n") for line in lines]
            except Exception:
                pass

    def to_json(self) -> str:
        """Serialize to JSON string for embedding in HTML."""
        self._collect_source_files()
        _sp_keep = frozenset({"from_thread"})
        exec_dicts = []
        for ex in self.executions:
            # Only serialize step_events referenced by race_info — the race
            # modal is the only consumer. Pruning BEFORE asdict() avoids
            # deep-converting thousands of unreferenced StepEvent objects.
            referenced_steps: set[int] = set()
            if ex.race_info:
                for race in ex.race_info:
                    referenced_steps.add(race["prev_step"])
                    referenced_steps.add(race["current_step"])
            step_events = {
                str(k): _strip_none(asdict(ex.step_events[k])) for k in referenced_steps if k in ex.step_events
            }
            d: dict[str, Any] = {
                "index": ex.index,
                "schedule_trace": ex.schedule_trace,
                "switch_points": [_strip_none(asdict(sp), keep=_sp_keep) for sp in ex.switch_points],
                "invariant_held": ex.invariant_held,
                "was_deadlock": ex.was_deadlock,
                "race_info": ex.race_info,
                "step_events": step_events,
                "lock_events": [_strip_none(asdict(le)) for le in ex.lock_events],
                "deadlock_at": ex.deadlock_at,
                "deadlock_cycle_description": ex.deadlock_cycle_description,
                "truncated": True if ex.truncated else None,
            }
            # Remove top-level None fields (race_info, deadlock_at, deadlock_cycle_description)
            exec_dicts.append(_strip_none(d, keep=frozenset({"invariant_held"})))
        # Fail closed when the recording cap was reached: callers that stop
        # appending at _MAX_RECORDED_EXECUTIONS without passing explicit
        # omitted counts may have dropped later executions (including a late
        # counterexample).
        is_truncated = self.truncated or self.omitted_executions > 0 or len(self.executions) >= _MAX_RECORDED_EXECUTIONS
        data: dict[str, Any] = {
            "version": 1,
            "num_threads": self.num_threads,
            "thread_names": self.thread_names,
            "executions": exec_dicts,
            "source_files": self.source_files,
        }
        if is_truncated:
            data["truncated"] = True
        if self.omitted_executions > 0:
            data["omitted_executions"] = self.omitted_executions
        return json.dumps(data, separators=(",", ":"), allow_nan=False)


# ---------------------------------------------------------------------------
# HTML report generation
# ---------------------------------------------------------------------------

_TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "_report_template.html")
_JSON_PLACEHOLDER = "/* __DPOR_REPORT_DATA__ */"


def generate_html_report(report: ExplorationReport, output_path: str) -> None:
    """Generate a self-contained HTML report file."""
    with open(_TEMPLATE_PATH, encoding="utf-8") as f:
        template = f.read()
    json_data = report.to_json()
    # Escape '<' (blocks </script>, <!--, etc.) and JS line separators so raw
    # source strings can never break out of the embedded JSON script tag.
    json_data = json_data.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    html = template.replace(_JSON_PLACEHOLDER, json_data)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
