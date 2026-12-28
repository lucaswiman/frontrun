"""Tests for first-class agent skill packaging and QuickStart / README instructions."""

from __future__ import annotations

import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_canonical_skill_file_exists_with_valid_frontmatter() -> None:
    skill_path = _REPO_ROOT / "skills" / "frontrun" / "SKILL.md"
    assert skill_path.is_file(), f"Missing canonical Agent Skills file at {skill_path}"
    text = skill_path.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", text, flags=re.DOTALL)
    assert m is not None, "skills/frontrun/SKILL.md must begin with YAML frontmatter (--- ... ---)"
    frontmatter = m.group(1)
    assert re.search(r"^name:\s*frontrun\s*$", frontmatter, flags=re.MULTILINE), (
        f"Frontmatter must declare 'name: frontrun'; got:\n{frontmatter}"
    )
    assert re.search(r"^description:\s*\S+", frontmatter, flags=re.MULTILINE), (
        f"Frontmatter must declare a non-empty 'description:'; got:\n{frontmatter}"
    )


def test_root_skill_md_matches_canonical_skill() -> None:
    root_skill = _REPO_ROOT / "SKILL.md"
    canonical_skill = _REPO_ROOT / "skills" / "frontrun" / "SKILL.md"
    assert root_skill.exists(), "Root SKILL.md should remain accessible"
    assert root_skill.read_text(encoding="utf-8") == canonical_skill.read_text(encoding="utf-8")


def test_ci_workflow_triggers_on_skills_directory() -> None:
    ci_text = (_REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert ci_text.count("'skills/**'") >= 2, "ci.yml push and pull_request paths must include 'skills/**'"


def test_readme_has_early_skill_install_with_gh_claude_codex_agy() -> None:
    readme = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    approaches_pos = readme.find("## Usage Approaches")
    assert approaches_pos != -1
    early = readme[:approaches_pos]

    assert "gh skill install lucaswiman/frontrun" in early, (
        "README must show `gh skill install lucaswiman/frontrun` early (before Usage Approaches)"
    )
    assert "claude" in early.lower(), "README early skill install must include Claude Code example"
    assert "codex" in early.lower(), "README early skill install must include Codex example"
    assert "antigravity" in early.lower() or "agy" in early.lower(), (
        "README early skill install must include Antigravity (agy) example"
    )
