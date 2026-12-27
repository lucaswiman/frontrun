from __future__ import annotations

import ast
import linecache
from collections.abc import Callable
from typing import Any

from frontrun._opcode_observer import install_thread_line_trace, uninstall_thread_line_trace
from frontrun._tracing import should_trace_file


def _is_non_executable_line(filename: str, lineno: int) -> bool:
    """Whether *lineno* in *filename* is a comment-only or blank line.

    Such lines never produce their own ``line`` trace event, so a marker placed
    there is legitimately attached to the following executable line (the
    ``# frontrun: name`` above an ``await`` pattern).  An executable line, by
    contrast, would fire its own event when it runs — so a marker on it must
    only fire when it actually executed, not merely because the next physical
    line ran (finding 8).
    """
    source = linecache.getline(filename, lineno)
    if not source:
        # Unknown/unreadable line: be conservative and treat as executable so we
        # don't fire for a line we can't verify ran.
        return False
    stripped = source.strip()
    return stripped == "" or stripped.startswith("#")


def _release_execution_lock_safely(coordinator: Any) -> None:
    try:
        coordinator._execution_lock.release()
    except RuntimeError:
        pass


def _wait_for_marker(coordinator: Any, execution_name: str, marker_name: str) -> None:
    if coordinator.error is not None:
        # A previous marker already recorded a coordinator error (e.g. a
        # schedule stall).  The worker frame keeps being traced (returning None
        # from a 'line' event does not stop tracing), so a later marker
        # re-enters here with the execution lock already released.  Releasing
        # it again would raise RuntimeError('release unlocked lock') which,
        # via report_error, would overwrite and mask the original diagnostic.
        # Re-raise the existing error without touching the lock.
        raise coordinator.error
    coordinator._execution_lock.release()
    coordinator.wait_for_turn(execution_name, marker_name, _reacquire_execution_lock=True)
    if coordinator.error:
        raise coordinator.error


_COMPOUND_STMTS = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.TryStar,
    ast.Match,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
)

# Per-file cache mapping source text -> {lineno: (start_line, end_line)} for
# multiline statements (and compound statement headers). Keyed by filename with
# source identity check via linecache.getlines so edits are picked up cleanly.
_STMT_SPAN_CACHE: dict[str, tuple[str, dict[int, tuple[int, int]]]] = {}


def _get_multiline_stmt_span(filename: str, lineno: int) -> tuple[int, int]:
    """Return ``(start_line, end_line)`` for the statement at *lineno*.

    Single-line statements (and unparseable files) return ``(lineno, lineno)``.
    For compound statements, only the header lines before the body are spanned
    so entering the loop/branch body immediately clears the active span.
    """
    lines = linecache.getlines(filename)
    if not lines:
        return (lineno, lineno)
    source = "".join(lines)
    cached = _STMT_SPAN_CACHE.get(filename)
    if cached is not None and cached[0] == source:
        return cached[1].get(lineno, (lineno, lineno))

    spans: dict[int, tuple[int, int]] = {}
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        _STMT_SPAN_CACHE[filename] = (source, spans)
        return (lineno, lineno)

    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        start = getattr(node, "lineno", None)
        end = getattr(node, "end_lineno", None)
        if start is None or end is None:
            continue
        if isinstance(node, _COMPOUND_STMTS):
            body = getattr(node, "body", None) or None
            if body is not None:
                body_start = getattr(body[0], "lineno", start)
                end = max(start, body_start - 1)
            elif isinstance(node, ast.Match) and node.cases:
                case_start = getattr(node.cases[0].pattern, "lineno", start)
                end = max(start, case_start - 1)
            else:
                end = start
        if end > start:
            for ln in range(start, end + 1):
                # Prefer the innermost multiline span when statements nest.
                existing = spans.get(ln)
                if existing is None or (end - start) < (existing[1] - existing[0]):
                    spans[ln] = (start, end)

    _STMT_SPAN_CACHE[filename] = (source, spans)
    return spans.get(lineno, (lineno, lineno))


def build_trace_function(
    coordinator: Any,
    marker_registry: Any,
    execution_name: str,
    *,
    include_previous_line: bool,
) -> Callable[[Any, str, Any], Any]:
    """Build a trace function that blocks execution when markers are reached."""
    _last_current_line_marker: dict[int, tuple[str, int]] = {}
    _last_prev_line_fired: dict[int, tuple[str, int, int, int]] = {}
    _active_inline_span: dict[int, tuple[str, int, int, int]] = {}
    # Last executed (filename, lineno) per frame id, so we can tell whether the
    # physically-preceding line actually ran (vs. was skipped) — see finding 8.
    _last_executed: dict[int, tuple[str, int]] = {}

    def trace_function(frame: Any, event: str, arg: Any) -> Any:
        try:
            if event == "call":
                if not should_trace_file(frame.f_code.co_filename):
                    return None
                return trace_function
            if event == "return":
                if include_previous_line:
                    frame_id = id(frame)
                    _last_executed.pop(frame_id, None)
                    _last_current_line_marker.pop(frame_id, None)
                    _last_prev_line_fired.pop(frame_id, None)
                    _active_inline_span.pop(frame_id, None)
                return None
            if event != "line":
                return trace_function

            marker_registry.scan_frame(frame)

            filename = frame.f_code.co_filename
            lineno = frame.f_lineno
            # _last_executed / per-frame marker state are only consulted by the
            # prev-line marker branch below; skip the per-line bookkeeping
            # entirely when that feature is off (this trace function runs on
            # every traced line).
            prev_executed: tuple[str, int] | None = None
            frame_id = id(frame)
            if include_previous_line:
                prev_executed = _last_executed.get(frame_id)
                _last_executed[frame_id] = (filename, lineno)
                active_inline = _active_inline_span.get(frame_id)
                if active_inline is not None and (
                    active_inline[0] != filename or not (active_inline[2] <= lineno <= active_inline[3])
                ):
                    _active_inline_span.pop(frame_id, None)
                    active_inline = None
                last_prev = _last_prev_line_fired.get(frame_id)
                if last_prev is not None and (last_prev[0] != filename or not (last_prev[2] <= lineno <= last_prev[3])):
                    _last_prev_line_fired.pop(frame_id, None)
                    last_prev = None
            else:
                active_inline = None
                last_prev = None

            marker_name = marker_registry.get_marker(filename, lineno)
            if marker_name:
                if include_previous_line:
                    # Suppress re-entry to a multiline statement's opening line
                    # after evaluating its arguments; single-line statements
                    # (span_end == span_start) are never suppressed so tight
                    # single-line loops still fire on every iteration.
                    if active_inline is not None and active_inline[1] == lineno and active_inline[3] > active_inline[2]:
                        return trace_function
                    span_start, span_end = _get_multiline_stmt_span(filename, lineno)
                    if span_end > span_start:
                        _active_inline_span[frame_id] = (filename, lineno, span_start, span_end)
                    _last_current_line_marker[frame_id] = (filename, lineno)
                    _last_prev_line_fired.pop(frame_id, None)
                _wait_for_marker(coordinator, execution_name, marker_name)
                return trace_function

            if (
                include_previous_line
                and lineno > 1
                and _last_current_line_marker.get(frame_id) != (filename, lineno - 1)
            ):
                # Locate a standalone marker gating this executable line.
                # Comment/blank lines emit no line event of their own, so a
                # marker on one gates the next executable line even when
                # further blank/comment lines separate the two.  Scan back over
                # that contiguous non-executable run; stopping at the first
                # executable line keeps a marker above one statement from
                # leaking onto a later one.  A marker on the immediately
                # preceding *executable* line fires only when that line
                # actually ran — otherwise it would report a step that didn't.
                prev_marker: str | None = None
                if _is_non_executable_line(filename, lineno - 1):
                    probe = lineno - 1
                    while probe >= 1 and _is_non_executable_line(filename, probe):
                        candidate = marker_registry.get_marker(filename, probe)
                        if candidate is not None:
                            prev_marker = candidate
                            break
                        probe -= 1
                elif prev_executed == (filename, lineno - 1):
                    prev_marker = marker_registry.get_marker(filename, lineno - 1)

                if prev_marker is not None and last_prev is None:
                    span_start, span_end = _get_multiline_stmt_span(filename, lineno)
                    _last_prev_line_fired[frame_id] = (filename, lineno, span_start, span_end)
                    _wait_for_marker(coordinator, execution_name, prev_marker)

            return trace_function
        except Exception as error:
            _release_execution_lock_safely(coordinator)
            coordinator.report_error(error)
            raise

    return trace_function


def run_traced_callable(
    coordinator: Any,
    execution_name: str,
    body: Callable[[], None],
    error_sink: dict[str, BaseException],
    trace_function: Callable[[Any, str, Any], Any] | None = None,
) -> None:
    """Run a callable with tracing enabled and guaranteed cleanup."""
    error: BaseException | None = None
    try:
        coordinator._execution_lock.acquire()
        install_thread_line_trace(trace_function)
        body()
    except BaseException as exc:
        error = exc
        error_sink[execution_name] = exc
    finally:
        uninstall_thread_line_trace()
        _release_execution_lock_safely(coordinator)
        if error is not None:
            if isinstance(error, Exception):
                coordinator.report_error(error)
            else:
                coordinator.report_error(
                    RuntimeError(f"marker worker {execution_name!r} terminated with {type(error).__name__}")
                )
