"""In-tree PEP 517 build backend that wraps maturin.

maturin's own backend builds only the ``frontrun._dpor`` extension (from
``crates/dpor``). It knows nothing about the sibling ``crates/io`` crate, which
compiles the ``LD_PRELOAD`` / ``DYLD_INSERT_LIBRARIES`` I/O interception library
(``libfrontrun_io.{so,dylib}``). The CI wheel jobs build that crate explicitly
and copy the artifact into the package, so binary wheels are complete — but a
source install builds the wheel through this PEP 517 backend, where nothing
otherwise compiles ``crates/io``. The result was a wheel missing the preload
library, silently degrading ``frontrun`` to Python monkey-patching only (see
issue #246).

This module re-exports every maturin PEP 517 hook unchanged and overrides the
wheel-producing hooks to first compile ``crates/io`` and drop the resulting
shared library into ``frontrun/``. maturin's ``include`` config
(``frontrun/libfrontrun_io.*``, wheel format) then packages it into the wheel,
exactly as it does for the CI-built wheels.

Degradation is deliberate and quiet where a preload library is not expected:

* On Windows there is no Unix preload library — the documented behavior is
  DPOR-only — so the compile step is skipped entirely.
* If a Rust toolchain is unavailable on ``PATH``, we emit a warning and
  continue without deleting any pre-existing preload library. Because maturin
  1.16+ can bootstrap a temporary Rust toolchain via ``puccinialin``, a fresh
  wheel build that succeeds without building ``crates/io`` is rejected after
  maturin returns rather than silently shipping a wheel missing the preload
  library.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

# Re-export the maturin hooks we do not override so this module is a drop-in
# PEP 517 backend. Frontends look these names up on the backend object.
from maturin import (  # noqa: F401
    build_editable as _maturin_build_editable,
)
from maturin import (
    build_sdist as build_sdist,
)
from maturin import (
    build_wheel as _maturin_build_wheel,
)
from maturin import (
    get_requires_for_build_editable as get_requires_for_build_editable,
)
from maturin import (
    get_requires_for_build_sdist as get_requires_for_build_sdist,
)
from maturin import (
    get_requires_for_build_wheel as get_requires_for_build_wheel,
)
from maturin import (
    prepare_metadata_for_build_editable as prepare_metadata_for_build_editable,
)
from maturin import (
    prepare_metadata_for_build_wheel as prepare_metadata_for_build_wheel,
)

_HERE = Path(__file__).resolve().parent
_IO_MANIFEST = _HERE / "crates" / "io" / "Cargo.toml"
_PACKAGE_DIR = _HERE / "frontrun"


def _preload_library_name() -> str | None:
    """Return the preload library filename for this platform, or ``None``.

    Windows is DPOR-only and has no Unix preload library, so it returns
    ``None`` and the compile step is skipped.
    """
    if sys.platform == "darwin":
        return "libfrontrun_io.dylib"
    if sys.platform == "win32":
        return None
    return "libfrontrun_io.so"


def _warn(message: str) -> None:
    print(f"build_backend: {message}", file=sys.stderr)


def _extract_build_target(config_settings: Mapping[str, object] | None) -> str | None:
    """Extract the Cargo ``--target`` triple from ``config_settings`` or ``CARGO_BUILD_TARGET``."""
    if config_settings:
        for key in ("maturin.build-args", "build-args"):
            raw = config_settings.get(key)
            if isinstance(raw, str):
                tokens = shlex.split(raw)
            elif isinstance(raw, (list, tuple)):
                tokens = [str(item) for item in raw]
            else:
                continue
            for idx, token in enumerate(tokens):
                if token == "--target" and idx + 1 < len(tokens):
                    triple = tokens[idx + 1].strip()
                    if triple:
                        return triple
                if token.startswith("--target="):
                    triple = token.split("=", 1)[1].strip()
                    if triple:
                        return triple
    env_target = os.environ.get("CARGO_BUILD_TARGET", "").strip()
    return env_target or None


def _resolve_io_artifact(cargo: str, lib_name: str, target: str | None = None) -> Path:
    """Resolve the compiled ``crates/io`` release artifact path.

    Honors ``CARGO_TARGET_DIR`` (via ``cargo metadata`` or env fallback) and
    ``target`` / ``CARGO_BUILD_TARGET`` (cross-compilation target triple
    subdirectory).
    """
    target_dir: Path | None = None
    try:
        meta = subprocess.run(
            [cargo, "metadata", "--format-version", "1", "--no-deps", "--manifest-path", str(_IO_MANIFEST)],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(meta.stdout)
        raw_dir = parsed.get("target_directory")
        if isinstance(raw_dir, str) and raw_dir:
            target_dir = Path(raw_dir)
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass

    if target_dir is None:
        env_target_dir = os.environ.get("CARGO_TARGET_DIR")
        target_dir = Path(env_target_dir) if env_target_dir else _IO_MANIFEST.parent / "target"

    build_target = target if target is not None else (os.environ.get("CARGO_BUILD_TARGET", "").strip() or None)
    if build_target:
        return target_dir / build_target / "release" / lib_name
    return target_dir / "release" / lib_name


def _remove_stale_preload_libraries() -> None:
    """Unlink any previously copied preload libraries so a failed build cannot package stale binaries."""
    if not _PACKAGE_DIR.exists():
        return
    for stale in _PACKAGE_DIR.glob("libfrontrun_io.*"):
        try:
            stale.unlink()
        except OSError:
            pass


def _compile_preload_library(config_settings: Mapping[str, object] | None = None) -> bool:
    """Compile ``crates/io`` and copy the result into the ``frontrun`` package.

    Returns ``True`` when the build step was skipped specifically because
    ``cargo`` was missing on ``PATH`` and no preload library was already
    present in ``_PACKAGE_DIR``.
    """
    lib_name = _preload_library_name()
    if lib_name is None:
        _warn("no preload library on this platform (DPOR-only); skipping crates/io build")
        return False
    if not _IO_MANIFEST.exists():
        _warn(f"crates/io sources not found at {_IO_MANIFEST}; skipping preload library build")
        return False

    cargo = shutil.which("cargo")
    if cargo is None:
        _warn("cargo not found on PATH; cannot compile crates/io preload library")
        return not (_PACKAGE_DIR / lib_name).exists()

    _remove_stale_preload_libraries()

    target = _extract_build_target(config_settings)
    cmd = [cargo, "build", "--release", "--manifest-path", str(_IO_MANIFEST)]
    if target is not None:
        cmd.extend(["--target", target])

    try:
        subprocess.run(cmd, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        _warn(f"failed to build crates/io ({exc}); wheel will ship without the preload library")
        return False

    built = _resolve_io_artifact(cargo, lib_name, target=target)
    if not built.exists():
        _warn(f"expected {built} after build but it is missing; wheel will ship without the preload library")
        return False

    _PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, _PACKAGE_DIR / lib_name)
    _warn(f"bundled preload library {lib_name} into the wheel")
    return False


def _ensure_preload_built_if_cargo_was_missing(missing_cargo_without_lib: bool) -> None:
    if missing_cargo_without_lib:
        lib_name = _preload_library_name()
        if lib_name is not None and not (_PACKAGE_DIR / lib_name).exists():
            raise RuntimeError(
                f"maturin finished without {lib_name}: cargo was not found on PATH to build crates/io "
                "(install Rust/cargo on PATH before building from source)"
            )


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, object] | None = None,
    metadata_directory: str | None = None,
) -> str:
    missing_cargo = _compile_preload_library(config_settings)
    wheel = _maturin_build_wheel(wheel_directory, config_settings, metadata_directory)
    _ensure_preload_built_if_cargo_was_missing(missing_cargo)
    return wheel


def build_editable(
    wheel_directory: str,
    config_settings: dict[str, object] | None = None,
    metadata_directory: str | None = None,
) -> str:
    missing_cargo = _compile_preload_library(config_settings)
    wheel = _maturin_build_editable(wheel_directory, config_settings, metadata_directory)
    _ensure_preload_built_if_cargo_was_missing(missing_cargo)
    return wheel
