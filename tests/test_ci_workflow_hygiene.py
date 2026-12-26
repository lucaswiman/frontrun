"""Hygiene checks for CI workflows, docs build, scripts, and tri-state result usage."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


def _parse_jobs(text: str) -> dict[str, str]:
    """Split a GitHub Actions workflow's top-level ``jobs:`` mapping into ``{job_id: body}``."""
    match = re.search(r"^jobs:\s*$", text, re.MULTILINE)
    if match is None:
        return {}
    lines = text[match.end() :].splitlines()
    jobs: dict[str, str] = {}
    current_name: str | None = None
    current_lines: list[str] = []
    for line in lines:
        if line and not line.startswith((" ", "\t", "#")):
            break
        job_header = re.match(r"^  ([A-Za-z0-9_-]+):\s*(?:#.*)?$", line)
        if job_header:
            if current_name is not None:
                jobs[current_name] = "\n".join(current_lines)
            current_name = job_header.group(1)
            current_lines = []
        elif current_name is not None:
            current_lines.append(line)
    if current_name is not None:
        jobs[current_name] = "\n".join(current_lines)
    return jobs


def _iter_run_blocks(text: str) -> list[tuple[int, str]]:
    """Return ``(line_number, body)`` for every ``run:`` step in a YAML workflow."""
    lines = text.splitlines()
    blocks: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        m = re.match(r"^(\s*)run:\s*(.*)$", lines[i])
        if m:
            indent = len(m.group(1))
            rest = m.group(2).strip()
            line_no = i + 1
            if rest in {"|", "|-", "|+", ">", ">-", ">+"}:
                body_lines: list[str] = []
                i += 1
                while i < len(lines):
                    cur = lines[i]
                    if cur.strip() == "":
                        body_lines.append(cur)
                        i += 1
                        continue
                    cur_indent = len(cur) - len(cur.lstrip(" "))
                    if cur_indent <= indent:
                        break
                    body_lines.append(cur)
                    i += 1
                blocks.append((line_no, "\n".join(body_lines)))
                continue
            blocks.append((line_no, rest))
        i += 1
    return blocks


def _iter_rust_cache_workspaces(text: str) -> list[tuple[int, str]]:
    """Return ``(line_number, workspaces_value)`` for every ``Swatinem/rust-cache`` step."""
    lines = text.splitlines()
    results: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        if "Swatinem/rust-cache" in lines[i]:
            step_indent = len(lines[i]) - len(lines[i].lstrip(" "))
            if lines[i].lstrip().startswith("- "):
                step_indent += 2
            j = i + 1
            while j < len(lines):
                cur = lines[j]
                if cur.strip() == "":
                    j += 1
                    continue
                if cur.lstrip().startswith("- ") and (len(cur) - len(cur.lstrip(" "))) <= step_indent - 2:
                    break
                cur_indent = len(cur) - len(cur.lstrip(" "))
                if cur_indent < step_indent:
                    break
                ws_match = re.match(r"^(\s*)workspaces:\s*(.*)$", cur)
                if ws_match:
                    ws_indent = len(ws_match.group(1))
                    ws_rest = ws_match.group(2).strip()
                    if ws_rest in {"|", "|-", "|+", ">", ">-", ">+"}:
                        ws_lines: list[str] = []
                        k = j + 1
                        while k < len(lines):
                            wcur = lines[k]
                            if wcur.strip() == "":
                                k += 1
                                continue
                            w_indent = len(wcur) - len(wcur.lstrip(" "))
                            if w_indent <= ws_indent:
                                break
                            ws_lines.append(wcur.strip())
                            k += 1
                        results.append((j + 1, " ".join(ws_lines)))
                    else:
                        results.append((j + 1, ws_rest))
                    break
                j += 1
        i += 1
    return results


@pytest.mark.parametrize("workflow_name", ["build-wheels.yml", "publish.yml"])
def test_release_workflows_do_not_interpolate_untrusted_expressions_in_run(workflow_name: str) -> None:
    """Release workflows must pass inputs.* and github.ref_name via env:, not directly inside run:."""
    path = WORKFLOWS_DIR / workflow_name
    text = path.read_text(encoding="utf-8")
    offenders = [
        f"{workflow_name}:run@{line_no}: {match.group(0)}"
        for line_no, body in _iter_run_blocks(text)
        for match in re.finditer(r"\$\{\{\s*(inputs\.[^}]+|github\.ref_name\b[^}]*)\}\}", body)
    ]
    assert not offenders, "Direct expression interpolation in run: blocks:\n" + "\n".join(offenders)


def test_publish_workflow_has_top_level_read_permissions() -> None:
    """publish.yml must declare top-level permissions: contents: read."""
    text = (WORKFLOWS_DIR / "publish.yml").read_text(encoding="utf-8")
    perm_match = re.search(r"^permissions:\s*\n((?:[ \t]+.*\n?)*)", text, re.MULTILINE)
    assert perm_match is not None, "publish.yml is missing top-level permissions:"
    block = perm_match.group(1)
    assert re.search(r"^\s+contents:\s*read\s*(?:#.*)?$", block, re.MULTILINE), (
        f"publish.yml top-level permissions must include 'contents: read', got:\n{block}"
    )


@pytest.mark.parametrize("workflow_name", ["build-wheels.yml", "publish.yml"])
def test_release_workflows_define_timeout_minutes_on_jobs(workflow_name: str) -> None:
    """Every runnable job (with runs-on:) in release workflows must set timeout-minutes."""
    text = (WORKFLOWS_DIR / workflow_name).read_text(encoding="utf-8")
    jobs = _parse_jobs(text)
    assert jobs, f"No jobs parsed from {workflow_name}"
    missing = [
        job_id
        for job_id, body in jobs.items()
        if re.search(r"^    runs-on:", body, re.MULTILINE)
        and not re.search(r"^    timeout-minutes:\s*\d+", body, re.MULTILINE)
    ]
    assert not missing, f"{workflow_name} jobs missing timeout-minutes: {missing}"


def test_docs_workflow_enables_strict_docs() -> None:
    """docs.yml must set FRONTRUN_STRICT_DOCS to 1 so broken interactive examples fail CI."""
    text = (WORKFLOWS_DIR / "docs.yml").read_text(encoding="utf-8")
    assert re.search(r"""FRONTRUN_STRICT_DOCS\s*[:=]\s*["']?1["']?""", text), (
        "docs.yml does not set FRONTRUN_STRICT_DOCS to '1'"
    )


def test_ci_rust_cache_includes_crates_io() -> None:
    """Every Swatinem/rust-cache step in ci.yml must include crates/io in workspaces."""
    text = (WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8")
    workspaces = _iter_rust_cache_workspaces(text)
    assert workspaces, "No Swatinem/rust-cache steps found in ci.yml"
    missing = [f"line {line_no}: {ws!r}" for line_no, ws in workspaces if "crates/io" not in ws.split()]
    assert not missing, "ci.yml rust-cache workspaces missing 'crates/io':\n" + "\n".join(missing)


def test_ci_lint_job_does_not_compile_rust_crates() -> None:
    """The lint job in ci.yml must not invoke make check or uv pip install -e .[dev]."""
    text = (WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8")
    jobs = _parse_jobs(text)
    assert "lint" in jobs, "ci.yml is missing 'lint' job"
    lint_body = jobs["lint"]
    assert not re.search(r"\bmake\s+check\b", lint_body), (
        "ci.yml lint job invokes 'make check', which compiles Rust crates without rust-toolchain/cache"
    )
    assert not re.search(r"uv\s+pip\s+install\s+-e\s+\.\[dev\]", lint_body), (
        "ci.yml lint job runs 'uv pip install -e .[dev]', which compiles Rust crates without rust-toolchain/cache"
    )


def test_screenshot_deadlock_adds_repo_root_to_sys_path(tmp_path: Path) -> None:
    """scripts/screenshot_deadlock.py must import cleanly even when repo root is absent from sys.path."""
    scripts_dir = REPO_ROOT / "scripts"
    script_path = scripts_dir / "screenshot_deadlock.py"
    snippet = (
        "import importlib.util, sys; "
        f"repo = {str(REPO_ROOT)!r}; "
        f"scripts = {str(scripts_dir)!r}; "
        "sys.path[:] = [p for p in sys.path if p not in ('', repo)]; "
        "sys.path.insert(0, scripts); "
        f"spec = importlib.util.spec_from_file_location('screenshot_deadlock', {str(script_path)!r}); "
        "assert spec is not None and spec.loader is not None; "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "assert callable(mod.run_exploration)"
    )
    env = {**os.environ, "PYTHONPATH": ""}
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Importing scripts/screenshot_deadlock.py failed:\n{proc.stderr}"


@pytest.mark.parametrize(
    "rel_path",
    [
        "README.md",
        "SKILL.md",
        "tests/_clock_differential_helpers.py",
        "tests/test_search_strategies.py",
        "tests/test_dpor_transaction_atomic.py",
        "tests/test_integration_redis_dpor.py",
    ],
)
def test_no_conflating_not_property_holds_checks(rel_path: str) -> None:
    """Docs and tests must distinguish False from inconclusive None rather than using `not result.property_holds`."""
    path = REPO_ROOT / rel_path
    text = path.read_text(encoding="utf-8")
    matches = [
        f"{rel_path}:{line_no}: {line.strip()}"
        for line_no, line in enumerate(text.splitlines(), start=1)
        if re.search(r"\bnot\s+result\.property_holds\b", line)
    ]
    assert not matches, "Found tri-state-conflating `not result.property_holds`:\n" + "\n".join(matches)

    if rel_path == "tests/test_search_strategies.py":
        assert not re.search(
            r'if\s+result\.property_holds:\s*\n\s*results\[key\]\s*=\s*\{[^}]*"found":\s*"NO"[^}]*\}\s*\n\s*else:',
            text,
        ), "tests/test_search_strategies.py still uses `if result.property_holds: ... else:` (treats None as found)"
