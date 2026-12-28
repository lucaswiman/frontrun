"""Tests for version resolution in .github/workflows/docs.yml."""

from __future__ import annotations

import os
import re
import subprocess
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "docs.yml"


def _extract_inject_version_script() -> str:
    text = DOCS_WORKFLOW.read_text(encoding="utf-8")
    step_match = re.search(
        r"- name: Inject release version\n(.*?)(?=\n\s+- (?:name|uses):|\Z)",
        text,
        re.DOTALL,
    )
    assert step_match is not None, "Could not locate 'Inject release version' step in docs.yml"
    step_body = step_match.group(1)
    run_match = re.search(r"run:\s*\|\n(.*)", step_body, re.DOTALL)
    assert run_match is not None, "Could not locate run block in 'Inject release version' step"
    return textwrap.dedent(run_match.group(1))


def _init_git_repo(repo: Path) -> None:
    (repo / "Cargo.toml").write_text('[workspace.package]\nversion = "0.0.0"\n', encoding="utf-8")
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True, env=env)
    subprocess.run(["git", "add", "Cargo.toml"], cwd=repo, check=True, capture_output=True, env=env)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True, env=env)


def _run_inject_step(repo: Path, env_overrides: dict[str, str]) -> subprocess.CompletedProcess[str]:
    script = _extract_inject_version_script()
    env = {**os.environ, **env_overrides}
    return subprocess.run(["bash", "-euo", "pipefail", "-c", script], cwd=repo, env=env, capture_output=True, text=True)


def test_docs_workflow_declares_version_input_and_full_checkout() -> None:
    """docs.yml must expose an optional workflow_dispatch version input, wire its env, and fetch tags."""
    text = DOCS_WORKFLOW.read_text(encoding="utf-8")
    dispatch_section = text.split("workflow_dispatch:", 1)[1].split("\npermissions:", 1)[0]
    assert re.search(r"^\s+version:\s*$", dispatch_section, re.MULTILINE), (
        "workflow_dispatch.inputs in docs.yml must declare an optional 'version' input"
    )
    assert "fetch-depth: 0" in text, "docs.yml checkout step must set fetch-depth: 0 so reachable release tags exist"
    step_match = re.search(
        r"- name: Inject release version\n(.*?)(?=\n\s+- (?:name|uses):|\Z)",
        text,
        re.DOTALL,
    )
    assert step_match is not None
    step_body = step_match.group(1)
    assert "INPUT_VERSION: ${{ inputs.version }}" in step_body
    assert "DEPLOY: ${{ inputs.deploy }}" in step_body
    assert "EVENT_NAME: ${{ github.event_name }}" in step_body


def test_docs_workflow_inject_version_explicit_input(tmp_path: Path) -> None:
    """An explicit workflow_dispatch version input (with or without leading 'v') overrides non-SemVer ref."""
    for raw_version, expected in [("0.8.0", "0.8.0"), ("v0.8.1", "0.8.1")]:
        repo = tmp_path / raw_version
        repo.mkdir()
        _init_git_repo(repo)
        res = _run_inject_step(
            repo,
            {
                "RAW_REF": "main",
                "INPUT_VERSION": raw_version,
                "DEPLOY": "true",
                "EVENT_NAME": "workflow_dispatch",
            },
        )
        assert res.returncode == 0, f"inject step failed: stdout={res.stdout!r} stderr={res.stderr!r}"
        cargo = (repo / "Cargo.toml").read_text(encoding="utf-8")
        assert f'version = "{expected}"' in cargo, f"expected version {expected!r} in Cargo.toml, got:\n{cargo}"


def test_docs_workflow_inject_version_rejects_invalid_explicit_version(tmp_path: Path) -> None:
    """An invalid explicit version input must fail fast rather than silently shipping 0.0.0."""
    _init_git_repo(tmp_path)
    res = _run_inject_step(
        tmp_path,
        {
            "RAW_REF": "main",
            "INPUT_VERSION": "not-a-semver",
            "DEPLOY": "false",
            "EVENT_NAME": "workflow_dispatch",
        },
    )
    assert res.returncode != 0, f"expected failure for invalid INPUT_VERSION, got stdout={res.stdout!r}"
    assert 'version = "0.0.0"' in (tmp_path / "Cargo.toml").read_text(encoding="utf-8")


def test_docs_workflow_inject_version_falls_back_to_latest_reachable_tag(tmp_path: Path) -> None:
    """When ref is a branch (e.g. main) and version input is empty, inject the latest reachable SemVer tag."""
    _init_git_repo(tmp_path)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "tag", "v0.7.0"], cwd=tmp_path, check=True, env=env)
    subprocess.run(["git", "commit", "--allow-empty", "-m", "rc"], cwd=tmp_path, check=True, env=env)
    subprocess.run(["git", "tag", "v0.8.0-rc1"], cwd=tmp_path, check=True, env=env)
    subprocess.run(["git", "commit", "--allow-empty", "-m", "release"], cwd=tmp_path, check=True, env=env)
    subprocess.run(["git", "tag", "v0.8.0"], cwd=tmp_path, check=True, env=env)
    # Create an unmerged side branch with a higher tag that must NOT be selected for main.
    subprocess.run(["git", "checkout", "-b", "future"], cwd=tmp_path, check=True, capture_output=True, env=env)
    subprocess.run(["git", "commit", "--allow-empty", "-m", "future"], cwd=tmp_path, check=True, env=env)
    subprocess.run(["git", "tag", "v9.9.9"], cwd=tmp_path, check=True, env=env)
    subprocess.run(["git", "checkout", "main"], cwd=tmp_path, check=True, capture_output=True, env=env)
    subprocess.run(["git", "commit", "--allow-empty", "-m", "post-release"], cwd=tmp_path, check=True, env=env)

    res = _run_inject_step(
        tmp_path,
        {
            "RAW_REF": "main",
            "INPUT_VERSION": "",
            "DEPLOY": "true",
            "EVENT_NAME": "workflow_dispatch",
        },
    )
    assert res.returncode == 0, f"inject step failed: stdout={res.stdout!r} stderr={res.stderr!r}"
    cargo = (tmp_path / "Cargo.toml").read_text(encoding="utf-8")
    assert 'version = "0.8.0"' in cargo, f"expected fallback to reachable tag v0.8.0, got:\n{cargo}"


def test_docs_workflow_inject_version_fails_deploy_when_no_version_resolvable(tmp_path: Path) -> None:
    """Deploying with no SemVer ref, version input, or reachable tag must fail instead of publishing 0.0.0."""
    _init_git_repo(tmp_path)
    res = _run_inject_step(
        tmp_path,
        {
            "RAW_REF": "main",
            "INPUT_VERSION": "",
            "DEPLOY": "true",
            "EVENT_NAME": "workflow_dispatch",
        },
    )
    assert res.returncode != 0, f"expected deploy without resolvable version to fail, got stdout={res.stdout!r}"


def test_docs_workflow_inject_version_release_event_uses_ref(tmp_path: Path) -> None:
    """Published GitHub releases continue injecting version directly from the release tag ref."""
    _init_git_repo(tmp_path)
    res = _run_inject_step(
        tmp_path,
        {
            "RAW_REF": "v0.9.1",
            "INPUT_VERSION": "",
            "DEPLOY": "",
            "EVENT_NAME": "release",
        },
    )
    assert res.returncode == 0, f"inject step failed: stdout={res.stdout!r} stderr={res.stderr!r}"
    assert 'version = "0.9.1"' in (tmp_path / "Cargo.toml").read_text(encoding="utf-8")
