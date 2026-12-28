"""frontrun CLI — launch subprocesses with I/O interception.

Usage::

    frontrun pytest -vv tests/test_concurrency.py
    frontrun python -c "print('hello')"
    frontrun uvicorn myapp:app

The CLI sets up the environment so that:

1. ``LD_PRELOAD`` (Linux) or ``DYLD_INSERT_LIBRARIES`` (macOS) points to
   ``libfrontrun_io.so`` / ``libfrontrun_io.dylib``, which intercepts libc
   I/O syscall wrappers (``connect``, ``send``, ``recv``, ``read``,
   ``write``, ``close``, etc.) and reports fd-to-resource mappings back
   to the DPOR scheduler.
2. ``FRONTRUN_ACTIVE=1`` is set so that the frontrun library knows it is
   running under the CLI and should apply monkey-patching automatically.
3. The subprocess inherits the rest of the parent environment.
"""

from __future__ import annotations

import os
import platform
import re
import signal
import subprocess
import sys
import threading
import warnings
from pathlib import Path
from typing import Any

from frontrun.common import FrontrunEnvironmentWarning

# Environment variable that signals frontrun is active
FRONTRUN_ACTIVE_ENV = "FRONTRUN_ACTIVE"

# Environment variable pointing to the preload library path
FRONTRUN_PRELOAD_LIB_ENV = "FRONTRUN_PRELOAD_LIB"

# Saved reference so tests that still monkeypatch subprocess.run keep working
# while normal invocations use Popen for SIGTERM/SIGHUP forwarding.
_ORIG_SUBPROCESS_RUN = subprocess.run


def _find_preload_library() -> Path | None:
    """Locate the compiled libfrontrun_io shared library.

    Search order:
    1. ``FRONTRUN_PRELOAD_LIB`` environment variable (explicit override)
    2. Next to this Python file (in-tree / editable install)
    3. In the crates/io build directory (development layout)
    """
    # 1. Explicit override
    env_path = os.environ.get(FRONTRUN_PRELOAD_LIB_ENV)
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        print(
            f"frontrun: warning: {FRONTRUN_PRELOAD_LIB_ENV}={env_path!r} does not exist; falling back to default search",
            file=sys.stderr,
        )

    system = platform.system()
    if system == "Darwin":
        lib_name = "libfrontrun_io.dylib"
    else:
        lib_name = "libfrontrun_io.so"

    # 2. Next to this file (installed or copied by build)
    here = Path(__file__).resolve().parent
    candidate = here / lib_name
    if candidate.is_file():
        return candidate

    # 3. In the crates/io build directory (development layout)
    project_root = here.parent
    for build_dir in [
        project_root / "crates" / "io" / "target" / "release",
        project_root / "crates" / "io" / "target" / "debug",
        project_root / "target" / "release",
        project_root / "target" / "debug",
    ]:
        candidate = build_dir / lib_name
        if candidate.is_file():
            return candidate

    return None


def _build_env(preload_lib: Path | None) -> dict[str, str]:
    """Build the subprocess environment with frontrun activation."""
    env = os.environ.copy()
    env[FRONTRUN_ACTIVE_ENV] = "1"

    # Add the directory of the current Python executable (venv's bin) to PATH
    # so that commands like 'pytest' resolve to the same venv
    venv_bin = str(Path(sys.executable).parent)
    existing_path = env.get("PATH", "")
    if existing_path:
        path_parts = existing_path.split(os.pathsep)
        if not path_parts or path_parts[0] != venv_bin:
            remaining = [p for p in path_parts if p != venv_bin]
            env["PATH"] = os.pathsep.join([venv_bin, *remaining])
    else:
        env["PATH"] = venv_bin

    if preload_lib is not None:
        lib_str = str(preload_lib)
        env[FRONTRUN_PRELOAD_LIB_ENV] = lib_str

        system = platform.system()
        preload_var = "DYLD_INSERT_LIBRARIES" if system == "Darwin" else "LD_PRELOAD"
        existing = env.get(preload_var, "")
        if existing:
            raw_entries = existing.split(":") if system == "Darwin" else re.split(r"[:\s]+", existing)
            entries = [e for e in raw_entries if e and e != lib_str]
            env[preload_var] = ":".join([lib_str, *entries])
        else:
            env[preload_var] = lib_str
    else:
        env.pop(FRONTRUN_PRELOAD_LIB_ENV, None)

    return env


def _warn_macos_sip(command: str, *, path: str | None = None) -> None:
    """Warn if the target command may be SIP-protected on macOS.

    macOS System Integrity Protection strips ``DYLD_INSERT_LIBRARIES``
    from system binaries (those under ``/usr/bin/``, ``/usr/sbin/``,
    etc.).  The preload library silently has no effect in that case.
    Homebrew, pyenv, conda, and venv Python installs are unaffected.
    """
    import shutil

    resolved = os.path.realpath(shutil.which(command, path=path) or command)
    sip_prefixes = ("/usr/bin/", "/usr/sbin/", "/usr/libexec/", "/bin/", "/sbin/")
    if any(resolved.startswith(p) for p in sip_prefixes):
        print(
            f"frontrun: warning: {resolved} may be a macOS SIP-protected binary; "
            "DYLD_INSERT_LIBRARIES will be stripped by the kernel. "
            "Use a Homebrew, pyenv, or venv Python instead.",
            file=sys.stderr,
        )


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``frontrun`` CLI command."""
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print("Usage: frontrun <command> [args...]", file=sys.stderr)
        print(file=sys.stderr)
        print("Run a command with frontrun I/O interception enabled.", file=sys.stderr)
        print(file=sys.stderr)
        print("Examples:", file=sys.stderr)
        print("  frontrun pytest -vv tests/", file=sys.stderr)
        print("  frontrun python -c \"import requests; requests.get('http://example.com')\"", file=sys.stderr)
        print("  frontrun uvicorn myapp:app", file=sys.stderr)
        print(file=sys.stderr)
        print("Environment variables:", file=sys.stderr)
        print(f"  {FRONTRUN_ACTIVE_ENV}=1       Set automatically; signals frontrun is active", file=sys.stderr)
        print(f"  {FRONTRUN_PRELOAD_LIB_ENV}  Override path to libfrontrun_io.so/.dylib", file=sys.stderr)
        return 1

    preload_lib = _find_preload_library()
    env = _build_env(preload_lib)
    if preload_lib is not None:
        print(f"frontrun: using preload library {preload_lib}", file=sys.stderr)
        if platform.system() == "Darwin":
            _warn_macos_sip(argv[0], path=env.get("PATH"))
    else:
        print(
            "frontrun: preload library not found; running with monkey-patching only",
            file=sys.stderr,
        )

    if subprocess.run is not _ORIG_SUBPROCESS_RUN:
        try:
            result = subprocess.run(argv, env=env)
            if result.returncode < 0:
                return 128 + (-result.returncode)
            return result.returncode
        except FileNotFoundError:
            print(f"frontrun: command not found: {argv[0]}", file=sys.stderr)
            return 127
        except PermissionError:
            print(f"frontrun: permission denied: {argv[0]}", file=sys.stderr)
            return 126
        except KeyboardInterrupt:
            return 130

    try:
        proc = subprocess.Popen(argv, env=env)
    except FileNotFoundError:
        print(f"frontrun: command not found: {argv[0]}", file=sys.stderr)
        return 127
    except PermissionError:
        print(f"frontrun: permission denied: {argv[0]}", file=sys.stderr)
        return 126

    prev_handlers: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        forward_signals = [signal.SIGTERM]
        if hasattr(signal, "SIGHUP"):
            forward_signals.append(signal.SIGHUP)

        def _forward(signum: int, _frame: Any) -> None:
            try:
                proc.send_signal(signum)
            except OSError:
                pass

        for sig in forward_signals:
            prev_handlers[sig] = signal.signal(sig, _forward)

    try:
        returncode = proc.wait()
        if returncode < 0:
            return 128 + (-returncode)
        return returncode
    except KeyboardInterrupt:
        # When parent and child share a process group, the kernel already
        # delivered SIGINT to both; forwarding another SIGINT would send it
        # twice and could interrupt the child's cleanup handler.
        same_pgroup = False
        if hasattr(os, "getpgid"):
            try:
                same_pgroup = os.getpgid(proc.pid) == os.getpgrp()
            except OSError:
                same_pgroup = False
        if not same_pgroup:
            try:
                proc.send_signal(signal.SIGINT)
            except OSError:
                pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return 130
    finally:
        for sig, handler in prev_handlers.items():
            signal.signal(sig, handler)


def is_active() -> bool:
    """Return True if running under the ``frontrun`` CLI."""
    return os.environ.get(FRONTRUN_ACTIVE_ENV) == "1"


def require_active(caller: str) -> None:
    """Skip or raise if not running under the ``frontrun`` CLI.

    When called under **pytest** (detected via ``_pytest`` in
    ``sys.modules``), this raises ``pytest.skip`` so the test is
    reported as skipped with a helpful message.

    When called outside pytest, raises ``RuntimeError``.
    """
    if is_active():
        return

    # Also allow if cooperative patching is explicitly active
    # (e.g. --frontrun-patch-locks or direct patch_locks() call)
    from frontrun._cooperative import is_patched

    if is_patched():
        return

    msg = (
        f"{caller}() requires the frontrun CLI environment. "
        "Run your command with: frontrun pytest ... "
        "or use --frontrun-patch-locks"
    )

    if "_pytest" in sys.modules:
        import pytest

        pytest.skip(msg)
    else:
        raise RuntimeError(msg)


# Emit the unpatched-environment advisory at most once per process so
# test suites running dozens of explorations are not spammed on every call.
_unpatched_env_warned: bool = False


def warn_if_unpatched_env(caller: str) -> None:
    """Warn once per process if running without initial lock patching or the ``frontrun`` CLI.

    Pure-Python threading exploration works without the CLI via scoped
    in-place stdlib method patching and opcode-level interception of raw C
    locks, so we proceed rather than skipping or raising.  Emits a
    :class:`FrontrunEnvironmentWarning` (a :class:`UserWarning` subclass)
    recommending ``pytest --frontrun-patch-locks`` or ``frontrun pytest``
    for best compatibility with pre-imported libraries and C-level I/O
    interception.
    """
    global _unpatched_env_warned
    if _unpatched_env_warned:
        return

    if is_active():
        return

    from frontrun._cooperative import is_patched

    if is_patched():
        return

    _unpatched_env_warned = True

    # Point the warning at the first caller frame outside the frontrun package.
    stacklevel = 2
    frame = sys._getframe(1)
    frontrun_dir = str(Path(__file__).resolve().parent)
    while frame is not None and str(Path(frame.f_code.co_filename).resolve()).startswith(frontrun_dir):
        stacklevel += 1
        frame = frame.f_back

    warnings.warn(
        f"{caller}() is running without initial lock patching or C-level I/O interception. "
        "Pure-Python concurrency tests work automatically, but for best compatibility with "
        "pre-imported libraries and C-level I/O run with `pytest --frontrun-patch-locks` "
        "or `frontrun pytest ...` (emitted once per process; filter FrontrunEnvironmentWarning to silence).",
        FrontrunEnvironmentWarning,
        stacklevel=stacklevel,
    )


if __name__ == "__main__":
    sys.exit(main())
