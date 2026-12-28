"""Red-phase regression tests for PR #293 review findings: xproc, trace markers, report, CLI, docs."""

from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from frontrun._dpor_runtime.xproc.dpor_coordinator import (
    DporCrossProcessCoordinator,
    _parse_sql_rid,
    _RelayDporScheduler,
)
from frontrun._dpor_runtime.xproc.worker import ThreadLauncher
from frontrun.cli import _build_env
from frontrun.trace_markers import explore_marker_interleavings


def _run_xproc_pair(rid0: str, kind0: str, rid1: str, kind1: str) -> int:
    def make_worker(rid: str, kind: str):
        def worker(proxy) -> None:
            proxy.io_report(rid, kind)
            proxy.report_and_wait(None, 0)

        return worker

    coord = DporCrossProcessCoordinator(
        num_workers=2,
        deadlock_timeout=5.0,
        preemption_bound=None,
    )
    result = coord.explore(
        worker_set=ThreadLauncher([make_worker(rid0, kind0), make_worker(rid1, kind1)]),
        setup=lambda: None,
        invariant=lambda: True,
    )
    assert result.ok is True, f"unexpected failure: {result}"
    return result.iterations


def test_xproc_sql_bridge_conflicts_for_primary_write_vs_table_read_and_case_and_temporal() -> None:
    failures: list[str] = []

    cases = [
        ("a_primary_write_vs_table_read", "sql:users:(('id', 1),)", "write", "sql:users", "read"),
        ("b_primary_weak_write_vs_table_read", "sql:users:(('id', 1),)", "weak_write", "sql:users", "read"),
        (
            "c_table_case_folding",
            "sql:Users:(('email', 'a'),)",
            "weak_write",
            "sql:users:(('id', 1),)",
            "weak_write",
        ),
        (
            "d_temporal_omitted_from_bridge",
            "sql:users:history:2024:(('email', 'a'),)",
            "weak_write",
            "sql:users:(('id', 1),)",
            "weak_write",
        ),
    ]
    for label, rid0, kind0, rid1, kind1 in cases:
        iters = _run_xproc_pair(rid0, kind0, rid1, kind1)
        if iters < 2:
            failures.append(f"{label}: expected >= 2 interleavings, got {iters}")

    parsed = _parse_sql_rid("sql:users:(('amount', Decimal('10.00')),)")
    if parsed is None or parsed[3] != ("amount",):
        failures.append(f"e_non_literal_colset: expected colset ('amount',), got {parsed!r}")

    assert not failures, "\n".join(failures)


def test_multiline_inline_marker_allows_distinct_marker_on_later_line() -> None:
    def combine(a: object, b: object) -> tuple[object, object]:
        return (a, b)

    def worker(events: list[str]) -> None:
        combine(  # frontrun: m1
            events.append("arg1"),
            events.append("arg2"),  # frontrun: m2
        )

    def noop(events: list[str]) -> None:
        _ = events

    result = explore_marker_interleavings(
        setup=list,
        threads={
            "t1": (worker, ["m1", "m2"]),
            "t2": (noop, []),
        },
        invariant=lambda events: events == ["arg1", "arg2"],
        deadlock_timeout=1.0,
        timeout=2.0,
    )
    assert result.property_holds is True, (
        f"expected property_holds=True, got {result} (explanation={result.explanation!r})"
    )


def test_html_report_truncated_execution_not_colored_red() -> None:
    template_path = Path(__file__).resolve().parent.parent / "frontrun" / "_report_template.html"
    content = template_path.read_text(encoding="utf-8")
    assert "!exec.invariant_held" not in content, (
        "report template still uses bare `!exec.invariant_held`, "
        "which colors truncated executions (invariant_held === null) red"
    )


def test_relay_dpor_scheduler_mark_done_pre_scheduled_step_accounting() -> None:
    class _FakeEngine:
        def schedule(self, execution: _FakeExecution) -> int | None:
            runnable = execution.runnable_threads()
            return runnable[0] if runnable else None

    class _FakeExecution:
        def __init__(self, trace: list[int]) -> None:
            self.schedule_trace = trace
            self._done: set[int] = set()

        def runnable_threads(self) -> list[int]:
            return [tid for tid in (0, 1) if tid not in self._done]

        def finish_thread(self, thread_id: int) -> None:
            self._done.add(thread_id)

    # Exiting after executing the last planned step (so the next step was
    # already pre-scheduled, len(trace) > initial_tree_depth) is NOT an early exit.
    completed_sched = _RelayDporScheduler(
        _FakeEngine(),
        _FakeExecution([0, 1, 0]),
        num_threads=2,
        initial_tree_depth=2,
    )
    completed_sched.mark_done(0)
    assert completed_sched._early_replay_exit is False

    # Exiting while still sitting on the pre-scheduled last prefix step
    # (len(trace) == initial_tree_depth) IS an early exit: that step never ran.
    unexecuted_last_sched = _RelayDporScheduler(
        _FakeEngine(),
        _FakeExecution([0, 1]),
        num_threads=2,
        initial_tree_depth=2,
    )
    unexecuted_last_sched.mark_done(1)
    assert unexecuted_last_sched._early_replay_exit is True

    # Strictly shallower (len(trace) < initial_tree_depth) IS also an early exit.
    shallow_sched = _RelayDporScheduler(
        _FakeEngine(),
        _FakeExecution([0]),
        num_threads=2,
        initial_tree_depth=2,
    )
    shallow_sched.mark_done(0)
    assert shallow_sched._early_replay_exit is True


def test_cli_build_env_path_precedence_and_darwin_spaces() -> None:
    venv_bin = str(Path(sys.executable).parent)
    failures: list[str] = []

    with patch.dict(os.environ, {"PATH": f"/usr/bin{os.pathsep}{venv_bin}{os.pathsep}/bin"}, clear=True):
        env = _build_env(None)
        first = env["PATH"].split(os.pathsep)[0]
        if first != venv_bin:
            failures.append(f"PATH precedence: expected first entry {venv_bin!r}, got {first!r} (PATH={env['PATH']!r})")

    darwin_lib = "/Library/My Libs/foo.dylib"
    with (
        patch.dict(os.environ, {"DYLD_INSERT_LIBRARIES": darwin_lib}, clear=True),
        patch.object(platform, "system", return_value="Darwin"),
    ):
        env = _build_env(Path("/opt/frontrun/libfrontrun_io.dylib"))
        dyld = env["DYLD_INSERT_LIBRARIES"]
        if darwin_lib not in dyld.split(":"):
            failures.append(f"Darwin spaces: expected {darwin_lib!r} intact in DYLD_INSERT_LIBRARIES={dyld!r}")

    assert not failures, "\n".join(failures)


def test_docs_conf_strict_error_preserves_subprocess_stderr() -> None:
    conf_path = Path(__file__).resolve().parent.parent / "docs" / "conf.py"
    spec = importlib.util.spec_from_file_location("docs_conf_under_test", conf_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    exc = subprocess.CalledProcessError(
        1,
        ["cmd"],
        output="some stdout",
        stderr="specific failure detail",
    )
    with (
        patch.dict(os.environ, {"FRONTRUN_STRICT_DOCS": "1"}, clear=False),
        patch.object(subprocess, "run", side_effect=exc),
        pytest.raises(RuntimeError) as exc_info,
    ):
        mod._run_example("ex.py", "out.html")

    assert "specific failure detail" in str(exc_info.value), (
        f"RuntimeError message did not preserve subprocess stderr: {exc_info.value!r}"
    )
