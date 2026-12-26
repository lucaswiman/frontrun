"""Unit tests for build_backend.py and integration-helper DATABASE_URL parsing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import build_backend
from tests.django_test_helpers import configure_django


def test_build_backend_resolves_cargo_target_dir_and_build_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """_compile_preload_library must honor CARGO_TARGET_DIR and CARGO_BUILD_TARGET."""
    pkg_dir = tmp_path / "frontrun"
    pkg_dir.mkdir()
    manifest = tmp_path / "crates" / "io" / "Cargo.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("[package]\nname = 'frontrun_io'\nversion = '0.0.0'\n")

    custom_target_dir = tmp_path / "custom_target"
    triple = "x86_64-unknown-linux-gnu"
    lib_name = "libfrontrun_io.so"
    built_lib = custom_target_dir / triple / "release" / lib_name
    built_lib.parent.mkdir(parents=True)

    monkeypatch.setattr(build_backend, "_PACKAGE_DIR", pkg_dir)
    monkeypatch.setattr(build_backend, "_IO_MANIFEST", manifest)
    monkeypatch.setattr(build_backend, "_preload_library_name", lambda: lib_name)
    monkeypatch.setattr(build_backend.shutil, "which", lambda _cmd: "/usr/bin/cargo")
    monkeypatch.setenv("CARGO_TARGET_DIR", str(custom_target_dir))
    monkeypatch.setenv("CARGO_BUILD_TARGET", triple)

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "metadata" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"target_directory": str(custom_target_dir)}))
        built_lib.write_bytes(b"fresh-elf")
        return subprocess.CompletedProcess(cmd, 0, stdout="")

    monkeypatch.setattr(build_backend.subprocess, "run", fake_run)

    build_backend._compile_preload_library()
    assert (pkg_dir / lib_name).read_bytes() == b"fresh-elf"


def test_build_backend_removes_stale_preload_library_on_failed_compile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed crates/io build must not leave a stale libfrontrun_io.* in frontrun/."""
    pkg_dir = tmp_path / "frontrun"
    pkg_dir.mkdir()
    stale_so = pkg_dir / "libfrontrun_io.so"
    stale_so.write_bytes(b"stale-wrong-arch")
    manifest = tmp_path / "crates" / "io" / "Cargo.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("[package]\nname = 'frontrun_io'\nversion = '0.0.0'\n")

    monkeypatch.setattr(build_backend, "_PACKAGE_DIR", pkg_dir)
    monkeypatch.setattr(build_backend, "_IO_MANIFEST", manifest)
    monkeypatch.setattr(build_backend, "_preload_library_name", lambda: "libfrontrun_io.so")
    monkeypatch.setattr(build_backend.shutil, "which", lambda _cmd: "/usr/bin/cargo")

    def failing_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(build_backend.subprocess, "run", failing_run)

    build_backend._compile_preload_library()
    assert not stale_so.exists(), "stale preload library survived failed compile"


def test_configure_django_parses_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """configure_django must honor DATABASE_URL (host, port, user, password, db name)."""
    monkeypatch.setenv("DATABASE_URL", "postgresql://pguser:pgpass@dbhost:5433/frontrun_ci")

    captured: dict[str, Any] = {}
    setup_called = False

    class FakeSettings:
        configured = False

        def configure(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    def fake_setup() -> None:
        nonlocal setup_called
        setup_called = True

    configure_django(SimpleNamespace(setup=fake_setup), FakeSettings(), "ignored_fallback")
    assert setup_called
    db = captured["DATABASES"]["default"]
    assert db["ENGINE"] == "django.db.backends.postgresql"
    assert db["NAME"] == "frontrun_ci"
    assert db["USER"] == "pguser"
    assert db["PASSWORD"] == "pgpass"
    assert db["HOST"] == "dbhost"
    assert db["PORT"] == "5433"


def test_build_backend_preserves_existing_preload_library_when_cargo_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When cargo is not on PATH, _compile_preload_library must not delete an existing preload library."""
    pkg_dir = tmp_path / "frontrun"
    pkg_dir.mkdir()
    existing_so = pkg_dir / "libfrontrun_io.so"
    existing_so.write_bytes(b"preexisting-elf")
    manifest = tmp_path / "crates" / "io" / "Cargo.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("[package]\nname = 'frontrun_io'\nversion = '0.0.0'\n")

    monkeypatch.setattr(build_backend, "_PACKAGE_DIR", pkg_dir)
    monkeypatch.setattr(build_backend, "_IO_MANIFEST", manifest)
    monkeypatch.setattr(build_backend, "_preload_library_name", lambda: "libfrontrun_io.so")
    monkeypatch.setattr(build_backend.shutil, "which", lambda _cmd: None)

    build_backend._compile_preload_library()
    assert existing_so.exists(), "existing preload library was deleted even though cargo was missing"
    assert existing_so.read_bytes() == b"preexisting-elf"
