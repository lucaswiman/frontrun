"""Tests for Sphinx SEO configuration in docs/conf.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import sphinx_sitemap

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_CONF = REPO_ROOT / "docs" / "conf.py"


def _load_docs_conf(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("frontrun_docs_conf_seo_test", DOCS_CONF)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_docs_conf_sets_keyword_rich_html_title(monkeypatch: pytest.MonkeyPatch) -> None:
    """docs/conf.py must define a concise, keyword-rich html_title replacing Sphinx's default."""
    conf = _load_docs_conf(monkeypatch)

    html_title = getattr(conf, "html_title", None)
    assert isinstance(html_title, str) and html_title.strip(), (
        "docs/conf.py must set html_title instead of falling back to '<project> <release> documentation'"
    )

    lowered = html_title.lower()
    for keyword in ("frontrun", "deterministic", "concurrency", "python"):
        assert keyword in lowered, f"html_title {html_title!r} is missing SEO keyword {keyword!r}"

    assert "documentation" not in lowered, f"html_title {html_title!r} should not use default 'documentation' suffix"
    assert conf.release not in html_title, f"html_title {html_title!r} should not embed version {conf.release!r}"
    assert len(html_title) <= 65, f"html_title {html_title!r} ({len(html_title)} chars) exceeds SERP length budget"


def test_docs_conf_excludes_modules_from_sitemap(monkeypatch: pytest.MonkeyPatch) -> None:
    """sitemap_excludes must exclude viewcode _modules/ pages while keeping real docs pages."""
    conf = _load_docs_conf(monkeypatch)
    excludes: list[str] = list(getattr(conf, "sitemap_excludes", []))

    excluded_samples = [
        "_modules/index.html",
        "_modules/frontrun/explore.html",
        "_modules/frontrun/_dpor_runtime/xproc/coordinator.html",
        "_modules/",
        "search.html",
        "genindex.html",
        "py-modindex.html",
    ]
    for link in excluded_samples:
        assert sphinx_sitemap.is_excluded(link, excludes), (
            f"expected {link!r} to be excluded by sitemap_excludes={excludes!r}"
        )

    included_samples = [
        "index.html",
        "quickstart.html",
        "dpor.html",
        "dpor_guide.html",
        "api_reference.html",
    ]
    for link in included_samples:
        assert not sphinx_sitemap.is_excluded(link, excludes), (
            f"expected documentation page {link!r} to remain in sitemap (sitemap_excludes={excludes!r})"
        )
