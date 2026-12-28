"""Pytest fixtures and thread-cleanup guard for the frontrun test suite."""

import os
import shutil
import subprocess
import sys
import threading
import time

import pytest

# Add parent directory to path so we can import frontrun
_frontrun_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _frontrun_path not in sys.path:
    sys.path.insert(0, _frontrun_path)


def pytest_configure(config):
    """Register test-suite-specific pytest markers."""
    config.addinivalue_line(
        "markers",
        "intentionally_leaves_dangling_threads: mark test as intentionally leaving threads alive (e.g., deadlock tests that cannot be cleaned up)",
    )


@pytest.fixture
def zero_config_locks():
    """Exercise the plain Python path even when the suite uses frontrun pytest."""
    from frontrun._cooperative import is_patched, patch_locks, unpatch_locks

    startup = is_patched()
    if startup:
        unpatch_locks()
    try:
        assert not is_patched()
        yield
    finally:
        if startup:
            patch_locks()


@pytest.fixture(autouse=True)
def _check_thread_cleanup(request):
    """Auto-used fixture that verifies all non-daemon threads are cleaned up after each test.

    This catches tests that start threads but don't properly join them, which would
    otherwise cause pytest to hang at exit. By checking explicitly, we get clear
    error messages instead of silent hangs.

    Also prints diagnostic info about daemon threads that are still alive (these won't
    block exit but may indicate tests that create intentionally deadlocked threads).
    """
    initial_threads = set(threading.enumerate())

    yield

    final_threads = set(threading.enumerate())
    new_threads = final_threads - initial_threads

    main_thread = threading.main_thread()
    alive_threads = [t for t in new_threads if t != main_thread and t.is_alive()]

    daemon_threads = [t for t in alive_threads if t.daemon]
    non_daemon_threads = [t for t in alive_threads if not t.daemon]

    if alive_threads:
        print(f"\n[THREAD CLEANUP] Test: {request.node.nodeid}")
        for t in alive_threads:
            status = "daemon" if t.daemon else "NON-DAEMON"
            print(f"  - {t.name} (ident={t.ident}, {status}, alive={t.is_alive()})")

    # Non-daemon threads block pytest exit — always fail on these
    if non_daemon_threads:
        thread_info = ", ".join(f"{t.name} (ident={t.ident})" for t in non_daemon_threads)
        pytest.fail(
            f"Test {request.node.nodeid} left {len(non_daemon_threads)} non-daemon thread(s) running: {thread_info}. "
            f"All threads must be joined before test completion."
        )

    # Daemon threads don't block exit but still indicate cleanup issues
    if daemon_threads and not request.node.get_closest_marker("intentionally_leaves_dangling_threads"):
        thread_info = ", ".join(f"{t.name} (ident={t.ident})" for t in daemon_threads)
        pytest.fail(
            f"Test {request.node.nodeid} left {len(daemon_threads)} daemon thread(s) running: {thread_info}. "
            f"All threads must be joined before test completion. "
            f"If this is intentional (e.g., testing deadlocks that cannot be cleaned up), "
            f"mark the test with @pytest.mark.intentionally_leaves_dangling_threads"
        )


# ---------------------------------------------------------------------------
# Shared Redis fixture
# ---------------------------------------------------------------------------

# Use a non-default port to avoid colliding with a user's Redis installation.
# CI can override via REDIS_PORT env var (e.g. when using a service container).
_REDIS_PORT = int(os.environ.get("REDIS_PORT", "16399"))


@pytest.fixture(scope="module")
def redis_port():
    """Provide a Redis port, starting a server if one isn't already listening.

    Yields the port number (int).  Skips the whole module if redis-py is not
    installed, if no Redis is reachable on that port, and redis-server is not
    available to start one.

    Note: when an existing Redis server responds on ``REDIS_PORT``, this fixture
    reuses it without isolating database contents. Tests must scope and clean up
    only their own keys (never call ``flushdb()``).
    """
    try:
        import redis as redis_lib
    except ImportError:
        pytest.skip("redis package not installed")

    r = redis_lib.Redis(port=_REDIS_PORT)
    try:
        r.ping()
        r.close()
        yield _REDIS_PORT
        return
    except redis_lib.ConnectionError:
        r.close()

    if not shutil.which("redis-server"):
        pytest.skip("redis-server not installed and no Redis listening on port " + str(_REDIS_PORT))

    proc = subprocess.Popen(
        ["redis-server", "--port", str(_REDIS_PORT), "--save", "", "--appendonly", "no", "--loglevel", "warning"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 5.0
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        r = redis_lib.Redis(port=_REDIS_PORT)
        try:
            r.ping()
            ready = True
            break
        except redis_lib.ConnectionError:
            time.sleep(0.05)
        finally:
            r.close()
    if not ready:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        pytest.skip("Could not start redis-server")
    yield _REDIS_PORT
    proc.terminate()
    proc.wait(timeout=5)
