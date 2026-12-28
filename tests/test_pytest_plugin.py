"""Tests for the frontrun pytest plugin and lock-patching infrastructure."""

import os
import subprocess
import sys
import textwrap
import threading

import pytest

from frontrun._cooperative import (
    CooperativeLock,
    patch_locks,
    unpatch_locks,
)


@pytest.mark.parametrize(
    ("cli", "options", "patched", "fail_import"),
    [
        (False, "", False, False),
        (False, "--frontrun-patch-locks", True, False),
        (True, "", True, False),
        (True, "--no-frontrun-patch-locks --frontrun-patch-locks", False, False),
        (False, "--frontrun-patch-locks", True, True),
    ],
)
def test_initial_conftest_locks_and_cleanup(tmp_path, cli, options, patched, fail_import):
    env = os.environ.copy()
    for key in ("LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "FRONTRUN_PRELOAD_LIB"):
        env.pop(key, None)
    env.update(FRONTRUN_ACTIVE=str(int(cli)), PYTEST_ADDOPTS=options)
    (tmp_path / "conftest.py").write_text(
        textwrap.dedent(f"""\
            from threading import Lock, RLock
            from queue import Queue
            from frontrun._cooperative import CooperativeLock, CooperativeRLock, CooperativeQueue
            for factory, expected in [(Lock, CooperativeLock), (RLock, CooperativeRLock), (Queue, CooperativeQueue)]:
                assert (factory is expected) is {patched}
            if {fail_import}:
                raise RuntimeError("deliberate conftest failure")
        """)
    )
    (tmp_path / "test_example.py").write_text(
        textwrap.dedent(f"""\
            import threading
            from conftest import Lock
            from frontrun._cooperative import _patch_count
            assert threading.Lock is Lock
            def test_patch_count():
                assert _patch_count == {int(patched)}
        """)
    )
    script = textwrap.dedent(f"""\
        import _thread, pytest, threading
        original = threading.Lock
        allocate = _thread.allocate_lock
        status = pytest.main(["-q"])
        assert threading.Lock is original and _thread.allocate_lock is allocate
        assert status == {4 if fail_import else 0}, status
    """)
    proc = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=45
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    if fail_import:
        assert "deliberate conftest failure" in proc.stderr


# ---------------------------------------------------------------------------
# patch_locks / unpatch_locks reference counting
# ---------------------------------------------------------------------------


class TestPatchLocksRefCounting:
    """Test that patch_locks/unpatch_locks reference counting is correct.

    The pytest plugin patches locks before collection, so threading.Lock is
    already CooperativeLock when these tests run.  Each test adds its own
    patch_locks/unpatch_locks on top of the plugin's baseline.
    """

    def test_plugin_patches_by_default(self):
        """The pytest plugin has already patched threading.Lock."""
        assert threading.Lock is CooperativeLock

    def test_extra_patch_unpatch(self):
        """An extra patch/unpatch pair on top of the plugin's baseline is a no-op."""
        patch_locks()
        try:
            assert threading.Lock is CooperativeLock
        finally:
            unpatch_locks()
        # Still patched — the plugin's patch_locks() call remains.
        assert threading.Lock is CooperativeLock

    def test_nested_patch_unpatch(self):
        """Multiple extra patch calls require matching unpatch calls."""
        patch_locks()
        patch_locks()
        try:
            assert threading.Lock is CooperativeLock
            unpatch_locks()
            # Still patched — one more extra + the plugin baseline
            assert threading.Lock is CooperativeLock
        finally:
            unpatch_locks()
        # Still patched — the plugin's baseline remains
        assert threading.Lock is CooperativeLock

    def test_over_unpatch_does_not_corrupt_count(self):
        """Extra unpatches beyond the plugin baseline don't break future patches."""
        # First unpatch consumes the plugin's baseline (count 1 → 0).
        # Second unpatch is a no-op (count stays at 0).
        unpatch_locks()
        unpatch_locks()
        # Re-patch
        patch_locks()
        assert threading.Lock is CooperativeLock
        # Don't unpatch here — the first unpatch_locks() consumed the
        # plugin's baseline count, so our patch_locks() above restores
        # the count to 1 which is exactly the plugin's expected state.


class TestPytestUnconfigureTracksPatching:
    """pytest_unconfigure should unpatch based on whether configure actually patched,
    not by re-evaluating _should_patch() which may give a different answer."""

    def test_env_var_change_does_not_prevent_unpatch(self):
        """If FRONTRUN_ACTIVE is cleared during a test session,
        pytest_unconfigure should still unpatch if pytest_configure patched."""
        import frontrun._cooperative as _coop
        from frontrun.pytest_plugin import pytest_configure, pytest_unconfigure

        class FakeConfig:
            """Minimal pytest.Config stub for testing."""

            _options: dict[str, object] = {}

            def getoption(self, name: str, default: object = None) -> object:
                return self._options.get(name, default)

        config = FakeConfig()

        # Simulate: FRONTRUN_ACTIVE=1 at configure time
        old_env = os.environ.get("FRONTRUN_ACTIVE")
        os.environ["FRONTRUN_ACTIVE"] = "1"
        count_before = _coop._patch_count
        try:
            pytest_configure(config)  # type: ignore[arg-type]
            count_after_configure = _coop._patch_count

            # Simulate: test clears the env var
            del os.environ["FRONTRUN_ACTIVE"]

            # Bug: _should_patch re-evaluates is_active(), which returns False
            # because FRONTRUN_ACTIVE is gone, so unpatch is skipped.
            pytest_unconfigure(config)  # type: ignore[arg-type]
            count_after_unconfigure = _coop._patch_count

            assert count_after_unconfigure == count_before, (
                f"pytest_unconfigure failed to unpatch: count went from {count_before} → "
                f"{count_after_configure} (configure) → {count_after_unconfigure} (unconfigure). "
                f"Expected it to return to {count_before}."
            )
        finally:
            if old_env is not None:
                os.environ["FRONTRUN_ACTIVE"] = old_env
            elif "FRONTRUN_ACTIVE" not in os.environ:
                pass
            # Ensure we're back to a sane state
            while _coop._patch_count > count_before:
                unpatch_locks()
