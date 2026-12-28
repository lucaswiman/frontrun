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


def test_readme_and_quickstart_opening_pitch_is_concise() -> None:
    readme = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    intro = readme.split("## Sixty seconds", 1)[0]
    assert "preemption_bound" not in intro, "README opening pitch should not be cluttered with preemption_bound"
    assert "exhausted" not in intro, "README opening pitch should not be cluttered with exhausted caveats"

    after_example = readme.split("## Sixty seconds", 1)[1].split("## Use with AI Coding Agents", 1)[0]
    assert "preemption_bound=None" in after_example
    assert "result.exhausted is True" in after_example
    assert "exhausted is not False" not in readme
    assert "django_dpor" in readme and "sqlalchemy_dpor" in readme, "README should mention frontrun.contrib ORM helpers"

    quickstart = (_REPO_ROOT / "docs" / "quickstart.rst").read_text(encoding="utf-8")
    qs_intro = quickstart.split(".. code-block:: python", 1)[0]
    assert "preemption_bound" not in qs_intro, "quickstart opening paragraph should not be cluttered with bounds"
    assert "exhausted" not in qs_intro
    assert "result.exhausted is True" in quickstart
    assert "exhausted is not False" not in quickstart


def test_skill_includes_orm_and_redis_recipes_and_updated_guidance() -> None:
    skill = (_REPO_ROOT / "skills" / "frontrun" / "SKILL.md").read_text(encoding="utf-8")
    for token in (
        "django_dpor",
        "sqlalchemy_dpor",
        "get_connection",
        "lock_timeout",
        "warn_nondeterministic_sql=False",
        "detect_io=True",
        "FrontrunEnvironmentWarning",
        "result.exhausted is True",
    ):
        assert token in skill, f"skills/frontrun/SKILL.md should document {token!r}"
    assert "exhausted is not False" not in skill
    assert "move the call directly into the Python worker" not in skill


def test_readme_and_docs_document_run_modes_without_bytecode_rewriting_claims() -> None:
    readme = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    after_example = readme.split("## Sixty seconds", 1)[1].split("## Use with AI Coding Agents", 1)[0]
    assert "--frontrun-patch-locks" in after_example
    assert "frontrun pytest" in after_example
    assert "**Tip:**" not in after_example

    installation = (_REPO_ROOT / "docs" / "installation.rst").read_text(encoding="utf-8")
    assert "adapts\na private copy" not in installation
    assert "adapts a private copy" not in installation
