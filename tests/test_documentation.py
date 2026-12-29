"""Regression checks for user-facing examples."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_examples_do_not_accept_inconclusive_results_as_failures() -> None:
    # Both verdicts can be None. An example demonstrating a bug must require False.
    ambiguous = re.compile(r"^\s*assert\s+not\s+\w+\.(?:property_holds|ok)\b")
    matches = [
        f"{path.name}:{number}"
        for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.rst"))]
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if ambiguous.match(line)
    ]
    assert not matches, f"Use 'is False' to distinguish a failure from an inconclusive run in {matches}"


def test_guide_pages_do_not_collide_with_sphinx_generated_pages() -> None:
    # The HTML builder silently overwrites a guide named search.rst with its search form.
    guides = {path.stem for path in (ROOT / "docs").glob("*.rst")}
    assert not guides.intersection({"search", "genindex", "py-modindex"})


def test_package_ships_pep561_py_typed_marker() -> None:
    assert (ROOT / "frontrun" / "py.typed").is_file()

