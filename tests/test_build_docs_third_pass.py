"""Third-pass regression tests (RED phase) for build backend, Makefile, CI, docs, clock oracle, and benchmarks."""

from __future__ import annotations

import json
import re
import runpy
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

import build_backend
from frontrun.common import InterleavingResult
from tests._clock_differential_helpers import run_clock_oracle

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# H4 — clock differential oracle must reject failures without counterexamples
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_role", ["virtual", "explored", "real_dpor", "real_random"])
def test_clock_oracle_rejects_failure_without_counterexample(bad_role: str) -> None:
    """run_clock_oracle must fail when any clock callback reports property_holds=False with counterexample=None."""
    pass_result = InterleavingResult(property_holds=True, num_explored=1, exhausted=True)
    bad_result = InterleavingResult(property_holds=False, counterexample=None, num_explored=1)

    def explore_dpor(spec: Any, clock: str, **kwargs: Any) -> InterleavingResult:
        if clock == "virtual" and bad_role == "virtual":
            return bad_result
        if clock == "explored" and bad_role == "explored":
            return bad_result
        if clock == "real" and bad_role == "real_dpor":
            return bad_result
        return pass_result

    def explore_random_real(spec: Any) -> InterleavingResult:
        if bad_role == "real_random":
            return bad_result
        return pass_result

    with pytest.raises(AssertionError):
        run_clock_oracle(
            spec="synthetic",
            explore_dpor=explore_dpor,
            explore_random_real=explore_random_real,
            cap=10,
            require_failures=True,
        )


# ---------------------------------------------------------------------------
# M1 — build_backend.py must forward --target from config_settings to crates/io
# ---------------------------------------------------------------------------


def test_build_backend_forwards_target_from_config_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """build_wheel must forward --target <triple> from config_settings when compiling crates/io."""
    pkg_dir = tmp_path / "frontrun"
    pkg_dir.mkdir()
    manifest = tmp_path / "crates" / "io" / "Cargo.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("[package]\nname = 'frontrun_io'\nversion = '0.0.0'\n", encoding="utf-8")

    monkeypatch.setattr(build_backend, "_PACKAGE_DIR", pkg_dir)
    monkeypatch.setattr(build_backend, "_IO_MANIFEST", manifest)
    monkeypatch.setattr(build_backend, "_preload_library_name", lambda: "libfrontrun_io.so")
    monkeypatch.setattr(build_backend.shutil, "which", lambda _cmd: "/usr/bin/cargo")
    monkeypatch.delenv("CARGO_BUILD_TARGET", raising=False)

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        if "metadata" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"target_directory": str(tmp_path / "target")})
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="")

    monkeypatch.setattr(build_backend.subprocess, "run", fake_run)
    monkeypatch.setattr(build_backend, "_maturin_build_wheel", lambda *_a, **_kw: "fake.whl")

    build_backend.build_wheel(
        str(tmp_path),
        config_settings={"maturin.build-args": "--target aarch64-unknown-linux-gnu"},
    )

    build_cmds = [cmd for cmd in recorded_cmds if "build" in cmd]
    assert build_cmds, "expected cargo build command for crates/io"
    assert "--target" in build_cmds[0] and "aarch64-unknown-linux-gnu" in build_cmds[0], (
        f"cargo build for crates/io did not receive --target triple: {build_cmds[0]!r}"
    )


# ---------------------------------------------------------------------------
# M3 & L1 — Makefile venv target path and build-io Cargo env vars
# ---------------------------------------------------------------------------


def test_makefile_venv_target_matches_bin_activate() -> None:
    """Makefile venv dependency target must match .venv-%/bin/activate (the file actually touched)."""
    text = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    assert re.search(r"^\.venv-%/bin/activate:", text, re.MULTILINE), (
        "Makefile rule still uses '.venv-%/activate' instead of '.venv-%/bin/activate'"
    )


def test_makefile_build_io_honors_cargo_env_vars() -> None:
    """Makefile build-io target must honor CARGO_TARGET_DIR and CARGO_BUILD_TARGET."""
    text = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    m = re.search(r"^build-io:.*?(?=\n\S|\Z)", text, re.MULTILINE | re.DOTALL)
    assert m is not None, "could not find build-io rule in Makefile"
    recipe = m.group(0)
    assert "CARGO_TARGET_DIR" in recipe, "build-io recipe ignores CARGO_TARGET_DIR"
    assert "CARGO_BUILD_TARGET" in recipe, "build-io recipe ignores CARGO_BUILD_TARGET"


# ---------------------------------------------------------------------------
# M4 — pyproject.toml dev dependencies must include maturin
# ---------------------------------------------------------------------------


def test_pyproject_dev_deps_include_maturin() -> None:
    """[project.optional-dependencies].dev must include maturin so fresh make check type-checks build_backend.py."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dev_deps: list[str] = data["project"]["optional-dependencies"]["dev"]
    assert any(dep.lower().startswith("maturin") for dep in dev_deps), (
        f"maturin missing from pyproject.toml dev dependencies: {dev_deps!r}"
    )


# ---------------------------------------------------------------------------
# M5 & M7 — CI workflow runs cargo test for both crates & covers doc/script paths
# ---------------------------------------------------------------------------


def test_ci_workflow_runs_cargo_test_for_both_crates() -> None:
    """ci.yml must run cargo test for both crates/dpor and crates/io."""
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "cargo test" in text, "ci.yml never runs cargo test"
    assert "crates/io" in text and re.search(r"cargo test[^\n]*crates/io", text), (
        "ci.yml does not run cargo test for crates/io"
    )


def test_ci_workflow_paths_cover_docs_and_scripts() -> None:
    """ci.yml push/pull_request path filters must include scripts/, README.md, SKILL.md, and CHANGELOG.rst."""
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    on_block = text.split("\njobs:", 1)[0]
    required = ["scripts/", "README.md", "SKILL.md", "CHANGELOG.rst"]
    for section in ("push:", "pull_request:"):
        assert section in on_block
    push_part = on_block.split("push:", 1)[1].split("pull_request:", 1)[0]
    pr_part = on_block.split("pull_request:", 1)[1]
    for path_pat in required:
        assert path_pat in push_part, f"ci.yml on.push.paths missing {path_pat!r}"
        assert path_pat in pr_part, f"ci.yml on.pull_request.paths missing {path_pat!r}"


# ---------------------------------------------------------------------------
# M11 — docs/search.rst renamed to docs/search_strategies.rst
# ---------------------------------------------------------------------------


def test_docs_search_rst_renamed_to_search_strategies() -> None:
    """docs/search.rst must be renamed to docs/search_strategies.rst so Sphinx does not overwrite it."""
    assert (REPO_ROOT / "docs" / "search_strategies.rst").exists(), "docs/search_strategies.rst does not exist"
    assert not (REPO_ROOT / "docs" / "search.rst").exists(), "docs/search.rst still collides with Sphinx search.html"


# ---------------------------------------------------------------------------
# L5 — bench_dining_philosophers.py even-length median
# ---------------------------------------------------------------------------


def test_bench_dining_philosophers_even_median(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """bench_dining_philosophers.py must compute (a + b) / 2 median for even run counts."""
    import frontrun

    bench_path = REPO_ROOT / "benchmarks" / "bench_dining_philosophers.py"
    runs = iter(
        [
            InterleavingResult(property_holds=False, num_explored=1, explanation="d1"),
            InterleavingResult(property_holds=False, num_explored=3, explanation="d2"),
        ]
    )
    perf_vals = iter([0.0, 1.0, 0.0, 3.0])

    monkeypatch.setattr(frontrun, "explore", lambda **_kw: next(runs))
    monkeypatch.setattr("time.perf_counter", lambda: next(perf_vals))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "benchmarks").mkdir()
    monkeypatch.setattr("sys.argv", [str(bench_path), "even_test", "2"])

    runpy.run_path(str(bench_path), run_name="__main__")
    saved = json.loads((tmp_path / "benchmarks" / "even_test_results.json").read_text(encoding="utf-8"))
    assert saved["median_time"] == 2.0, f"expected even median 2.0 for [1.0, 3.0], got {saved['median_time']!r}"
