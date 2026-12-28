"""Third-pass regression tests for LD_PRELOAD I/O, SQL suppression, and patching."""

from __future__ import annotations

import asyncio
import os
import socket
import sqlite3
import tempfile
import threading

import frontrun
from frontrun import _io_detection
from frontrun import _sql_endpoint_suppression as suppression
from frontrun._dpor_core.utils import stable_str_key
from frontrun._dpor_runtime.preload_bridge import _PreloadBridge, _sql_write_to_dpor_accesses
from frontrun._patching import PatchRecord, patch_method, restore_patches
from frontrun._preload_io import IOEventDispatcher, PreloadIOEvent
from frontrun._sql_cursor import patch_sql, unpatch_sql


class TestExecutemanyIteratorPreservation:
    """Finding #2: SQL instrumentation must not exhaust executemany() iterators."""

    def test_executemany_does_not_exhaust_iterator(self) -> None:
        patch_sql()
        prev_reporter = _io_detection.get_io_reporter()
        events: list[tuple[str, str]] = []
        _io_detection.set_io_reporter(lambda res, kind: events.append((res, kind)))
        suppression.clear_permanent_suppressions()
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE TABLE accounts (id INTEGER PRIMARY KEY, balance INTEGER)")
            conn.execute("INSERT INTO accounts VALUES (1, 0), (2, 0)")
            conn.commit()

            params = iter([(10, 1), (20, 2)])
            conn.executemany("UPDATE accounts SET balance = ? WHERE id = ?", params)
            rows = conn.execute("SELECT id, balance FROM accounts ORDER BY id").fetchall()
            assert rows == [(1, 10), (2, 20)]
        finally:
            conn.close()
            suppression.clear_permanent_suppressions()
            _io_detection.set_io_reporter(prev_reporter)
            unpatch_sql()


class TestDispatcherPollDeliveryBarrier:
    """Finding #3: IOEventDispatcher.poll() must wait for in-flight listener delivery."""

    def test_poll_waits_for_in_flight_listener_dispatch(self) -> None:
        r, w = os.pipe()
        os.set_blocking(r, False)
        dispatcher = IOEventDispatcher(record_events=False)
        dispatcher._read_fd = r

        entered_first = threading.Event()
        allow_first_to_finish = threading.Event()
        second_delivered = threading.Event()
        poll_done = threading.Event()
        delivered_on_poll_return: list[bool] = []

        def slow_listener(_event: PreloadIOEvent) -> None:
            entered_first.set()
            allow_first_to_finish.wait(timeout=1.0)

        def observer_listener(_event: PreloadIOEvent) -> None:
            second_delivered.set()

        dispatcher.add_listener(slow_listener)
        dispatcher.add_listener(observer_listener)

        try:
            os.write(w, b"write\tfile:/tmp/barrier-test\t3\t1\t1\n")

            reader_thread = threading.Thread(target=dispatcher._read_parse_dispatch)
            reader_thread.start()
            assert entered_first.wait(timeout=1.0)

            def run_poll() -> None:
                dispatcher.poll()
                delivered_on_poll_return.append(second_delivered.is_set())
                poll_done.set()

            poll_thread = threading.Thread(target=run_poll)
            poll_thread.start()
            poll_done.wait(timeout=0.15)
            allow_first_to_finish.set()
            poll_thread.join(timeout=2.0)
            reader_thread.join(timeout=2.0)

            assert delivered_on_poll_return == [True]
        finally:
            allow_first_to_finish.set()
            dispatcher._read_fd = None
            os.close(r)
            os.close(w)


class TestFinalNativeIoDrainedAtTeardown:
    """Finding #4: Final os.write() with no trailing os.close() must still reach DPOR."""

    def test_final_os_write_without_close_is_detected_by_dpor(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "counter.txt").encode()

            class State:
                def __init__(self) -> None:
                    init_fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                    os.write(init_fd, b"0")
                    os.close(init_fd)
                    self.write_fds = [
                        os.open(path, os.O_WRONLY),
                        os.open(path, os.O_WRONLY),
                    ]

            def make_worker(idx: int):
                def increment(state: State) -> None:
                    fd_r = os.open(path, os.O_RDONLY)
                    data = os.read(fd_r, 100)
                    os.close(fd_r)
                    val = int(data) if data else 0
                    os.write(state.write_fds[idx], str(val + 1).encode())

                return increment

            def check_invariant(state: State) -> bool:
                try:
                    fd = os.open(path, os.O_RDONLY)
                    data = os.read(fd, 100)
                    os.close(fd)
                    return data != b"" and int(data) == 2
                finally:
                    for wfd in state.write_fds:
                        os.close(wfd)

            result = frontrun.explore(
                setup=State,
                workers=[make_worker(0), make_worker(1)],
                invariant=check_invariant,
                detect_io=True,
                max_executions=30,
                reproduce_on_failure=0,
            )
            assert result.property_holds is False, (
                f"DPOR should detect lost update when final os.write() has no trailing os.close(); "
                f"explored {result.num_explored} interleavings"
            )


class TestSqlWriteSuppressionScoping:
    """Finding #5: suppress_sql_write() must be scoped to the suppressing worker/TID."""

    def test_suppress_sql_write_on_one_thread_does_not_suppress_another_thread(self) -> None:
        suppression.clear_permanent_suppressions()
        bridge = _PreloadBridge()
        other_tid = threading.get_native_id() + 999999
        bridge.register_thread(other_tid, 1)
        sql = "UPDATE accounts SET balance = 1"
        try:
            suppression.suppress_sql_write(sql)
            event = PreloadIOEvent(kind="sql_write", resource_id=sql, fd=7, pid=os.getpid(), tid=other_tid)
            bridge.listener(event)
            drained = bridge.drain(1)
            assert drained, "suppress_sql_write() on one thread hid raw sql_write on another thread"
        finally:
            bridge.clear()
            suppression.clear_permanent_suppressions()


class TestRawSqlAndDbapiConflictIdentity:
    """Finding #6: Raw sql_write accesses must conflict with scoped DBAPI accesses."""

    def test_raw_sql_write_conflicts_with_scoped_dbapi_access(self) -> None:
        suppression.clear_permanent_suppressions()
        bridge = _PreloadBridge()
        tid = threading.get_native_id()
        bridge.register_thread(tid, 0)
        sql = "UPDATE accounts SET balance = 1"
        try:
            event = PreloadIOEvent(kind="sql_write", resource_id=sql, fd=7, pid=os.getpid(), tid=tid)
            bridge.listener(event)
            raw_accesses = [(res_id, kind) for _key, kind, res_id, _detail, _chain in bridge.drain(0)]
            dbapi_accesses = _sql_write_to_dpor_accesses(sql, db_scope="abc123")
            has_conflict = any(
                raw_res == db_res and "write" in (raw_kind, db_kind)
                for raw_res, raw_kind in raw_accesses
                for db_res, db_kind in dbapi_accesses
            )
            assert has_conflict, (
                f"raw sql_write accesses {raw_accesses!r} do not conflict with scoped DBAPI accesses {dbapi_accesses!r}"
            )
        finally:
            bridge.clear()
            suppression.clear_permanent_suppressions()


class TestSkipLockedWriteIntent:
    """Finding #9: SELECT ... FOR UPDATE SKIP LOCKED must emit a write access."""

    def test_select_for_update_skip_locked_emits_write_for_table(self) -> None:
        pairs = _sql_write_to_dpor_accesses("SELECT * FROM jobs FOR UPDATE SKIP LOCKED")
        assert ("sql:jobs", "write") in pairs


class TestDispatcherListenerErrorTracking:
    """Finding #13: Listener exceptions must be tracked rather than silently discarded."""

    def test_listener_exception_is_tracked_not_silently_discarded(self) -> None:
        r, w = os.pipe()
        os.set_blocking(r, False)
        dispatcher = IOEventDispatcher(record_events=False)
        dispatcher._read_fd = r

        def failing_listener(_event: PreloadIOEvent) -> None:
            raise RuntimeError("boom")

        dispatcher.add_listener(failing_listener)
        try:
            os.write(w, b"write\tfile:/tmp/err-test\t3\t1\t1\n")
            dispatcher.poll()
            error_count = getattr(dispatcher, "error_count", 0)
            errors = getattr(dispatcher, "errors", ())
            assert error_count > 0 or bool(errors), "listener exception was silently discarded"
        finally:
            dispatcher._read_fd = None
            os.close(r)
            os.close(w)


class TestPeerFromFdPreservesBlockingMode:
    """Finding #15: _peer_from_fd must not mutate the original socket's blocking mode."""

    def test_peer_from_fd_does_not_mutate_socket_blocking_mode(self) -> None:
        prev_timeout = socket.getdefaulttimeout()
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client: socket.socket | None = None
        accepted: socket.socket | None = None
        try:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            addr = server.getsockname()

            client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client.connect(addr)
            accepted, _ = server.accept()

            assert os.get_blocking(client.fileno()) is True
            socket.setdefaulttimeout(1.0)
            peer = suppression._peer_from_fd(client.fileno())
            assert peer is not None
            assert os.get_blocking(client.fileno()) is True
        finally:
            socket.setdefaulttimeout(prev_timeout)
            if accepted is not None:
                accepted.close()
            if client is not None:
                client.close()
            server.close()


class TestUdpMessagePeerReporting:
    """Finding #18: UDP sendmsg/recvmsg/recvmsg_into/connected sendto peer reporting."""

    def test_unconnected_udp_sendmsg_reports_explicit_destination(self) -> None:
        events: list[tuple[str, str]] = []
        _io_detection.patch_io()
        prev = _io_detection.get_io_reporter()
        _io_detection.set_io_reporter(lambda res, kind: events.append((res, kind)))
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sender.bind(("127.0.0.1", 0))
            receiver.bind(("127.0.0.1", 0))
            dst = receiver.getsockname()
            sender.sendmsg([b"hi"], [], 0, dst)
            assert (f"socket:127.0.0.1:{dst[1]}", "write") in events
        finally:
            sender.close()
            receiver.close()
            _io_detection.set_io_reporter(prev)
            _io_detection.unpatch_io()

    def test_unconnected_udp_recvmsg_reports_source_peer(self) -> None:
        events: list[tuple[str, str]] = []
        _io_detection.patch_io()
        prev = _io_detection.get_io_reporter()
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sender.bind(("127.0.0.1", 0))
            receiver.bind(("127.0.0.1", 0))
            src = sender.getsockname()
            sender.sendto(b"hi", receiver.getsockname())

            _io_detection.set_io_reporter(lambda res, kind: events.append((res, kind)))
            data, _anc, _flags, peer = receiver.recvmsg(1024)
            assert data == b"hi"
            assert peer == src
            assert (f"socket:127.0.0.1:{src[1]}", "read") in events
        finally:
            sender.close()
            receiver.close()
            _io_detection.set_io_reporter(prev)
            _io_detection.unpatch_io()

    def test_unconnected_udp_recvmsg_into_reports_source_peer(self) -> None:
        events: list[tuple[str, str]] = []
        _io_detection.patch_io()
        prev = _io_detection.get_io_reporter()
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sender.bind(("127.0.0.1", 0))
            receiver.bind(("127.0.0.1", 0))
            src = sender.getsockname()
            sender.sendto(b"hi", receiver.getsockname())

            _io_detection.set_io_reporter(lambda res, kind: events.append((res, kind)))
            buf = bytearray(1024)
            nbytes, _anc, _flags, peer = receiver.recvmsg_into([buf])
            assert bytes(buf[:nbytes]) == b"hi"
            assert peer == src
            assert (f"socket:127.0.0.1:{src[1]}", "read") in events
        finally:
            sender.close()
            receiver.close()
            _io_detection.set_io_reporter(prev)
            _io_detection.unpatch_io()

    def test_connected_udp_sendto_prefers_explicit_destination(self) -> None:
        events: list[tuple[str, str]] = []
        _io_detection.patch_io()
        prev = _io_detection.get_io_reporter()
        _io_detection.set_io_reporter(lambda res, kind: events.append((res, kind)))
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        peer_a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        peer_b = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            peer_a.bind(("127.0.0.1", 0))
            peer_b.bind(("127.0.0.1", 0))
            sender.connect(peer_a.getsockname())
            dst_b = peer_b.getsockname()
            events.clear()
            sender.sendto(b"hi", dst_b)
            assert (f"socket:127.0.0.1:{dst_b[1]}", "write") in events
        finally:
            sender.close()
            peer_a.close()
            peer_b.close()
            _io_detection.set_io_reporter(prev)
            _io_detection.unpatch_io()


class TestAsyncioSuppressionTaskIsolation:
    """Finding #19: Suppression must not leak into a child asyncio task after parent exits."""

    def test_suppression_does_not_leak_into_child_asyncio_task(self) -> None:
        async def run() -> bool:
            parent_exited = asyncio.Event()
            scope_mgr = _io_detection.EndpointIOSuppression()

            async def child() -> bool:
                await parent_exited.wait()
                return _io_detection.is_endpoint_io_suppressed()

            with scope_mgr.scope(suppress_native_tid=False):
                task = asyncio.create_task(child())

            parent_exited.set()
            return await task

        assert asyncio.run(run()) is False


class TestNonUtf8FilenameStableStrKey:
    """Finding #20: stable_str_key must handle surrogateescape non-UTF-8 paths."""

    def test_stable_str_key_handles_surrogateescape_filename(self) -> None:
        key = stable_str_key("file:/tmp/\udcff")
        assert isinstance(key, int)


class TestPatchMethodInheritedRestoration:
    """Finding #24: patch_method must restore inherited methods and descriptors cleanly."""

    def test_patch_method_restores_inherited_method_without_copying_onto_subclass(self) -> None:
        class Base:
            def foo(self) -> str:
                return "base"

        class Sub(Base):
            pass

        originals: dict[tuple[object, str], object] = {}
        patches: list[PatchRecord] = []

        assert patch_method(
            Base,
            "foo",
            originals=originals,
            patches=patches,
            make_wrapper=lambda orig: lambda self: f"wrapped:{orig(self)}",
        )
        assert patch_method(
            Sub,
            "foo",
            originals=originals,
            patches=patches,
            make_wrapper=lambda orig: lambda self: f"sub:{orig(self)}",
        )

        restore_patches(patches)

        assert "foo" not in Sub.__dict__
        assert Sub().foo() == "base"

    def test_patch_method_preserves_classmethod_and_staticmethod_descriptors(self) -> None:
        class Cls:
            @classmethod
            def cm(cls) -> type:
                return cls

            @staticmethod
            def sm() -> int:
                return 42

        originals: dict[tuple[object, str], object] = {}
        patches: list[PatchRecord] = []

        assert patch_method(
            Cls,
            "cm",
            originals=originals,
            patches=patches,
            make_wrapper=lambda orig: orig,
        )
        assert patch_method(
            Cls,
            "sm",
            originals=originals,
            patches=patches,
            make_wrapper=lambda orig: orig,
        )

        restore_patches(patches)

        assert isinstance(Cls.__dict__["cm"], classmethod)
        assert isinstance(Cls.__dict__["sm"], staticmethod)
        assert Cls.cm() is Cls
        assert Cls.sm() == 42
