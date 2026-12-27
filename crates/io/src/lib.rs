//! LD_PRELOAD / DYLD_INSERT_LIBRARIES library for frontrun I/O interception.
//!
//! Intercepts libc I/O syscall wrappers (`connect`, `send`, `recv`, `read`,
//! `write`, `close`, etc.) to maintain a file-descriptor → resource mapping.
//!
//! Events are transmitted to the Python side over a persistent pipe fd
//! (`FRONTRUN_IO_FD`, or updated in-process via `frontrun_io_set_pipe_fd`).
//! `FRONTRUN_IO_FD` accepts either `<fd>` (explicitly inherited via `pass_fds`)
//! or `<pid>:<fd>` (scoped to the originating PID so `O_CLOEXEC` pipes never
//! collide with unrelated fds in child processes).
//!
//! ## Platform differences
//!
//! **Linux:** The dynamic linker resolves symbols in LD_PRELOAD libraries first,
//! so defining `write()` etc. directly interposes them. We forward to the real
//! libc functions via `dlsym(RTLD_NEXT, ...)`, eagerly resolved at library init.
//!
//! **macOS:** Two-level namespaces prevent simple symbol overriding. Instead we
//! define `frontrun_write()` etc. and register a `__DATA,__interpose` table that
//! tells dyld to replace calls to libSystem's functions with ours. Forwarding
//! uses raw arm64 syscalls (`svc #0x80`) to avoid infinite recursion (since
//! `dlsym` itself calls `write`/`close` internally).

use libc::{
    c_int, c_void, iovec, msghdr, size_t, sockaddr, socklen_t, ssize_t, AF_INET, AF_INET6, AF_UNIX,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

mod sql_extract;

#[cfg(not(target_os = "macos"))]
use libc::{c_char, RTLD_NEXT};

// Fail at compile time on unsupported macOS architectures.
#[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
compile_error!("macOS I/O interception requires aarch64 (Apple Silicon)");

// ---------------------------------------------------------------------------
// Library lifecycle: readiness, fork safety, pipe fd transport
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
static READY: AtomicBool = AtomicBool::new(false);

/// Set in the post-fork child via `pthread_atfork` so a forked child never
/// acquires a potentially locked `FD_MAP` mutex or writes to an inherited pipe.
static FORKED_CHILD: AtomicBool = AtomicBool::new(false);

/// Pipe write fd (`-2` = uninitialized, `-1` = disabled, `>= 0` = active fd).
static PIPE_FD: AtomicI32 = AtomicI32::new(-2);

/// Monotonic pipe generation bumped on every `frontrun_io_set_pipe_fd` call so
/// a stalled writer that acquires `PIPE_WRITE_LOCK` after shutdown (or after a
/// new dispatcher reused the same fd number) never writes into a reused fd.
static PIPE_GEN: AtomicU64 = AtomicU64::new(0);

/// Pipe read fd excluded from interception so Python's reader thread never
/// recurses into `FD_MAP` while draining events.
static PIPE_READ_FD: AtomicI32 = AtomicI32::new(-1);

/// Serializes writes to the event pipe so lines exceeding `PIPE_BUF` (4096 B on
/// Linux, 512 B on macOS) or split across partial `write()` calls never
/// interleave mid-record.
static PIPE_WRITE_LOCK: Mutex<()> = Mutex::new(());

/// Fast-path indicator for whether `FD_MAP` holds any entries. Lets `close()`
/// and `dup2()` skip locking `FD_MAP` altogether when inactive and empty.
static FD_MAP_NONEMPTY: AtomicBool = AtomicBool::new(false);

/// Parse `FRONTRUN_IO_FD` value: accepts `"<fd>"` or `"<pid>:<fd>"`.
/// When PID-scoped, returns `None` if `pid != current_pid`.
fn parse_pipe_fd_env(val: &str, current_pid: c_int) -> Option<c_int> {
    if let Some((pid_str, fd_str)) = val.split_once(':') {
        let pid = pid_str.parse::<c_int>().ok()?;
        if pid != current_pid {
            return None;
        }
        let fd = fd_str.parse::<c_int>().ok()?;
        (fd >= 0).then_some(fd)
    } else {
        let fd = val.parse::<c_int>().ok()?;
        (fd >= 0).then_some(fd)
    }
}

/// Read `FRONTRUN_IO_FD` once via `libc::getenv` during single-threaded library
/// initialization (never from syscall hooks, avoiding POSIX `getenv`/`setenv`
/// data races with Python's `os.environ`).
unsafe fn init_pipe_fd_from_env() {
    let raw = libc::getenv(c"FRONTRUN_IO_FD".as_ptr());
    let fd = if raw.is_null() {
        -1
    } else {
        #[cfg(target_os = "macos")]
        let pid = raw_syscall::getpid();
        #[cfg(not(target_os = "macos"))]
        let pid = libc::getpid();

        std::ffi::CStr::from_ptr(raw)
            .to_str()
            .ok()
            .and_then(|s| parse_pipe_fd_env(s, pid))
            .unwrap_or(-1)
    };
    let _ = PIPE_FD.compare_exchange(-2, fd, Ordering::AcqRel, Ordering::Acquire);
}

unsafe extern "C" fn after_fork_child() {
    FORKED_CHILD.store(true, Ordering::Release);
    PIPE_GEN.fetch_add(1, Ordering::AcqRel);
    let wfd = PIPE_FD.swap(-1, Ordering::AcqRel);
    let rfd = PIPE_READ_FD.swap(-1, Ordering::AcqRel);
    // Async-signal-safe: close inherited pipe ends so a forked child cannot
    // hold the parent's pipe write end open and block parent EOF/shutdown.
    if wfd >= 0 {
        #[cfg(target_os = "macos")]
        let _ = raw_syscall::close(wfd);
        #[cfg(not(target_os = "macos"))]
        if let Some(real_close) = linux_symbols::close() {
            let _ = real_close(wfd);
        } else {
            let _ = libc::close(wfd);
        }
    }
    if rfd >= 0 && rfd != wfd {
        #[cfg(target_os = "macos")]
        let _ = raw_syscall::close(rfd);
        #[cfg(not(target_os = "macos"))]
        if let Some(real_close) = linux_symbols::close() {
            let _ = real_close(rfd);
        } else {
            let _ = libc::close(rfd);
        }
    }
}

#[cfg(target_os = "macos")]
#[used]
#[link_section = "__DATA,__mod_init_func"]
static INIT_FN: unsafe extern "C" fn() = {
    unsafe extern "C" fn _frontrun_io_init() {
        init_pipe_fd_from_env();
        libc::pthread_atfork(None, None, Some(after_fork_child));
        READY.store(true, Ordering::Release);
    }
    _frontrun_io_init
};

#[cfg(not(target_os = "macos"))]
#[used]
#[link_section = ".init_array"]
static INIT_FN: unsafe extern "C" fn() = {
    unsafe extern "C" fn _frontrun_io_init() {
        linux_symbols::init_all();
        init_pipe_fd_from_env();
        libc::pthread_atfork(None, None, Some(after_fork_child));
    }
    _frontrun_io_init
};

#[inline]
fn interception_active() -> bool {
    #[cfg(target_os = "macos")]
    if !READY.load(Ordering::Acquire) {
        return false;
    }
    if THREAD_BYPASS.try_with(|b| b.get()).unwrap_or(false) {
        return false;
    }
    !FORKED_CHILD.load(Ordering::Acquire) && PIPE_FD.load(Ordering::Acquire) >= 0
}

#[inline]
fn should_maintain_fd_map() -> bool {
    #[cfg(target_os = "macos")]
    if !READY.load(Ordering::Acquire) {
        return false;
    }
    !FORKED_CHILD.load(Ordering::Acquire)
        && (PIPE_FD.load(Ordering::Acquire) >= 0 || FD_MAP_NONEMPTY.load(Ordering::Relaxed))
}

// ---------------------------------------------------------------------------
// Real libc function pointers — Linux only (resolved once in constructor,
// with lazy fallback if a hook runs before `.init_array`).
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "macos"))]
mod linux_symbols {
    use super::*;

    pub type ConnectFn = unsafe extern "C" fn(c_int, *const sockaddr, socklen_t) -> c_int;
    pub type SendFn = unsafe extern "C" fn(c_int, *const c_void, size_t, c_int) -> ssize_t;
    pub type SendtoFn =
        unsafe extern "C" fn(c_int, *const c_void, size_t, c_int, *const sockaddr, socklen_t) -> ssize_t;
    pub type SendmsgFn = unsafe extern "C" fn(c_int, *const msghdr, c_int) -> ssize_t;
    pub type WriteFn = unsafe extern "C" fn(c_int, *const c_void, size_t) -> ssize_t;
    pub type WritevFn = unsafe extern "C" fn(c_int, *const iovec, c_int) -> ssize_t;
    pub type RecvFn = unsafe extern "C" fn(c_int, *mut c_void, size_t, c_int) -> ssize_t;
    pub type RecvfromFn =
        unsafe extern "C" fn(c_int, *mut c_void, size_t, c_int, *mut sockaddr, *mut socklen_t) -> ssize_t;
    pub type RecvmsgFn = unsafe extern "C" fn(c_int, *mut msghdr, c_int) -> ssize_t;
    pub type ReadFn = unsafe extern "C" fn(c_int, *mut c_void, size_t) -> ssize_t;
    pub type ReadvFn = unsafe extern "C" fn(c_int, *const iovec, c_int) -> ssize_t;
    pub type CloseFn = unsafe extern "C" fn(c_int) -> c_int;
    pub type CloseRangeFn = unsafe extern "C" fn(libc::c_uint, libc::c_uint, c_int) -> c_int;
    pub type Dup2Fn = unsafe extern "C" fn(c_int, c_int) -> c_int;
    pub type Dup3Fn = unsafe extern "C" fn(c_int, c_int, c_int) -> c_int;

    macro_rules! define_sym {
        ($fn_name:ident, $sym_name:literal, $ty:ty) => {
            pub fn $fn_name() -> Option<$ty> {
                static ADDR: AtomicUsize = AtomicUsize::new(0);
                static RESOLVED: AtomicBool = AtomicBool::new(false);
                if !RESOLVED.load(Ordering::Acquire) {
                    let sym = unsafe { libc::dlsym(RTLD_NEXT, $sym_name.as_ptr() as *const c_char) };
                    if !sym.is_null() {
                        ADDR.store(sym as usize, Ordering::Release);
                    }
                    RESOLVED.store(true, Ordering::Release);
                }
                let addr = ADDR.load(Ordering::Acquire);
                if addr != 0 {
                    Some(unsafe { std::mem::transmute::<usize, $ty>(addr) })
                } else {
                    None
                }
            }
        };
    }

    define_sym!(connect, "connect\0", ConnectFn);
    define_sym!(send, "send\0", SendFn);
    define_sym!(sendto, "sendto\0", SendtoFn);
    define_sym!(sendmsg, "sendmsg\0", SendmsgFn);
    define_sym!(write, "write\0", WriteFn);
    define_sym!(writev, "writev\0", WritevFn);
    define_sym!(recv, "recv\0", RecvFn);
    define_sym!(recvfrom, "recvfrom\0", RecvfromFn);
    define_sym!(recvmsg, "recvmsg\0", RecvmsgFn);
    define_sym!(read, "read\0", ReadFn);
    define_sym!(readv, "readv\0", ReadvFn);
    define_sym!(close, "close\0", CloseFn);
    define_sym!(close_range, "close_range\0", CloseRangeFn);
    define_sym!(dup2, "dup2\0", Dup2Fn);
    define_sym!(dup3, "dup3\0", Dup3Fn);

    pub fn init_all() {
        let _ = connect();
        let _ = send();
        let _ = sendto();
        let _ = sendmsg();
        let _ = write();
        let _ = writev();
        let _ = recv();
        let _ = recvfrom();
        let _ = recvmsg();
        let _ = read();
        let _ = readv();
        let _ = close();
        let _ = close_range();
        let _ = dup2();
        let _ = dup3();
    }
}

// ---------------------------------------------------------------------------
// Portable errno helpers + RAII guard
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
unsafe fn set_errno(val: c_int) {
    *libc::__errno_location() = val;
}

#[cfg(target_os = "macos")]
unsafe fn set_errno(val: c_int) {
    *libc::__error() = val;
}

#[cfg(target_os = "linux")]
unsafe fn get_errno() -> c_int {
    *libc::__errno_location()
}

#[cfg(target_os = "macos")]
unsafe fn get_errno() -> c_int {
    *libc::__error()
}

struct ErrnoGuard {
    saved: c_int,
}

impl ErrnoGuard {
    fn save() -> Self {
        Self {
            saved: unsafe { get_errno() },
        }
    }
}

impl Drop for ErrnoGuard {
    fn drop(&mut self) {
        unsafe { set_errno(self.saved) };
    }
}

// ---------------------------------------------------------------------------
// Portable thread-id helper
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn get_tid() -> i64 {
    unsafe { libc::syscall(libc::SYS_gettid) as i64 }
}

#[cfg(target_os = "macos")]
fn get_tid() -> i64 {
    let mut tid: u64 = 0;
    unsafe {
        libc::pthread_threadid_np(0 as libc::pthread_t, &mut tid);
    }
    tid as i64
}

// ---------------------------------------------------------------------------
// Raw arm64 syscall wrappers — macOS only
// ---------------------------------------------------------------------------

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod raw_syscall {
    use libc::{c_int, c_void, iovec, msghdr, size_t, sockaddr, socklen_t, ssize_t};

    const SYS_CLASS_UNIX: u64 = 0x2000000;

    const SYS_READ: u64 = SYS_CLASS_UNIX | 3;
    const SYS_WRITE: u64 = SYS_CLASS_UNIX | 4;
    const SYS_CLOSE: u64 = SYS_CLASS_UNIX | 6;
    const SYS_GETPID: u64 = SYS_CLASS_UNIX | 20;
    const SYS_RECVMSG: u64 = SYS_CLASS_UNIX | 27;
    const SYS_SENDMSG: u64 = SYS_CLASS_UNIX | 28;
    const SYS_RECVFROM: u64 = SYS_CLASS_UNIX | 29;
    const SYS_GETPEERNAME: u64 = SYS_CLASS_UNIX | 31;
    const SYS_DUP2: u64 = SYS_CLASS_UNIX | 90;
    const SYS_FCNTL: u64 = SYS_CLASS_UNIX | 92;
    const SYS_CONNECT: u64 = SYS_CLASS_UNIX | 98;
    const SYS_READV: u64 = SYS_CLASS_UNIX | 120;
    const SYS_WRITEV: u64 = SYS_CLASS_UNIX | 121;
    const SYS_SENDTO: u64 = SYS_CLASS_UNIX | 133;

    #[inline(always)]
    unsafe fn syscall6(num: u64, a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64) -> i64 {
        let ret: u64;
        let err: u64;
        core::arch::asm!(
            "svc #0x80",
            "cset {err:w}, cs",
            inout("x16") num => _,
            inout("x0") a0 => ret,
            inout("x1") a1 => _,
            inout("x2") a2 => _,
            inout("x3") a3 => _,
            inout("x4") a4 => _,
            inout("x5") a5 => _,
            err = out(reg) err,
            options(nostack),
        );
        if err != 0 {
            super::set_errno(ret as c_int);
            -1
        } else {
            ret as i64
        }
    }

    pub unsafe fn write(fd: c_int, buf: *const c_void, count: size_t) -> ssize_t {
        syscall6(SYS_WRITE, fd as u64, buf as u64, count as u64, 0, 0, 0) as ssize_t
    }

    pub unsafe fn read(fd: c_int, buf: *mut c_void, count: size_t) -> ssize_t {
        syscall6(SYS_READ, fd as u64, buf as u64, count as u64, 0, 0, 0) as ssize_t
    }

    pub unsafe fn close(fd: c_int) -> c_int {
        syscall6(SYS_CLOSE, fd as u64, 0, 0, 0, 0, 0) as c_int
    }

    pub unsafe fn dup2(oldfd: c_int, newfd: c_int) -> c_int {
        syscall6(SYS_DUP2, oldfd as u64, newfd as u64, 0, 0, 0, 0) as c_int
    }

    pub unsafe fn connect(fd: c_int, addr: *const sockaddr, addrlen: socklen_t) -> c_int {
        syscall6(SYS_CONNECT, fd as u64, addr as u64, addrlen as u64, 0, 0, 0) as c_int
    }

    pub unsafe fn sendto(
        fd: c_int,
        buf: *const c_void,
        len: size_t,
        flags: c_int,
        addr: *const sockaddr,
        addrlen: socklen_t,
    ) -> ssize_t {
        syscall6(
            SYS_SENDTO,
            fd as u64,
            buf as u64,
            len as u64,
            flags as u64,
            addr as u64,
            addrlen as u64,
        ) as ssize_t
    }

    pub unsafe fn send(fd: c_int, buf: *const c_void, len: size_t, flags: c_int) -> ssize_t {
        sendto(fd, buf, len, flags, std::ptr::null(), 0)
    }

    pub unsafe fn sendmsg(fd: c_int, msg: *const msghdr, flags: c_int) -> ssize_t {
        syscall6(SYS_SENDMSG, fd as u64, msg as u64, flags as u64, 0, 0, 0) as ssize_t
    }

    pub unsafe fn recvfrom(
        fd: c_int,
        buf: *mut c_void,
        len: size_t,
        flags: c_int,
        addr: *mut sockaddr,
        addrlen: *mut socklen_t,
    ) -> ssize_t {
        syscall6(
            SYS_RECVFROM,
            fd as u64,
            buf as u64,
            len as u64,
            flags as u64,
            addr as u64,
            addrlen as u64,
        ) as ssize_t
    }

    pub unsafe fn recv(fd: c_int, buf: *mut c_void, len: size_t, flags: c_int) -> ssize_t {
        recvfrom(fd, buf, len, flags, std::ptr::null_mut(), std::ptr::null_mut())
    }

    pub unsafe fn recvmsg(fd: c_int, msg: *mut msghdr, flags: c_int) -> ssize_t {
        syscall6(SYS_RECVMSG, fd as u64, msg as u64, flags as u64, 0, 0, 0) as ssize_t
    }

    pub unsafe fn writev(fd: c_int, iov: *const iovec, iovcnt: c_int) -> ssize_t {
        syscall6(SYS_WRITEV, fd as u64, iov as u64, iovcnt as u64, 0, 0, 0) as ssize_t
    }

    pub unsafe fn readv(fd: c_int, iov: *const iovec, iovcnt: c_int) -> ssize_t {
        syscall6(SYS_READV, fd as u64, iov as u64, iovcnt as u64, 0, 0, 0) as ssize_t
    }

    pub unsafe fn getpid() -> c_int {
        syscall6(SYS_GETPID, 0, 0, 0, 0, 0, 0) as c_int
    }

    pub unsafe fn getpeername(fd: c_int, addr: *mut sockaddr, addrlen: *mut socklen_t) -> c_int {
        syscall6(SYS_GETPEERNAME, fd as u64, addr as u64, addrlen as u64, 0, 0, 0) as c_int
    }

    pub unsafe fn fcntl(fd: c_int, cmd: c_int, arg: *mut c_void) -> c_int {
        syscall6(SYS_FCNTL, fd as u64, cmd as u64, arg as u64, 0, 0, 0) as c_int
    }
}

// ---------------------------------------------------------------------------
// Per-thread reentrancy guard (signal-safe compiler barrier)
// ---------------------------------------------------------------------------

thread_local! {
    static IN_HOOK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static THREAD_BYPASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SOCKET_SUPPRESS_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Enable or disable interception on the current thread only.
///
/// Used by Python's `frontrun-io-reader` background thread so reading and
/// dispatching pipe events never re-enters `FD_MAP` or logs self-traffic.
#[no_mangle]
pub extern "C" fn frontrun_io_set_thread_bypass(enabled: c_int) {
    let _ = THREAD_BYPASS.try_with(|b| b.set(enabled != 0));
}

/// Adjust the current thread's synchronous socket-suppression depth.
///
/// When depth > 0, `log_event()` drops `socket:*` events atomically at syscall
/// time while leaving `file:*` and `sql_write` events untouched.
/// Passing `0` resets the depth to `0`.
#[no_mangle]
pub extern "C" fn frontrun_io_set_socket_suppress(delta: c_int) {
    let _ = SOCKET_SUPPRESS_DEPTH.try_with(|d| {
        let cur = d.get();
        let next = if delta > 0 {
            cur.saturating_add(delta as u32)
        } else if delta < 0 {
            cur.saturating_sub(delta.unsigned_abs())
        } else {
            0
        };
        d.set(next);
    });
}

struct ReentrancyGuard;

impl ReentrancyGuard {
    fn enter() -> Option<Self> {
        // Use `try_with` so hook invocations during thread teardown (after TLS
        // destruction) safely bail out instead of panicking across FFI.
        IN_HOOK
            .try_with(|flag| {
                if flag.get() {
                    None
                } else {
                    flag.set(true);
                    std::sync::atomic::compiler_fence(Ordering::SeqCst);
                    Some(ReentrancyGuard)
                }
            })
            .ok()
            .flatten()
    }
}

impl Drop for ReentrancyGuard {
    fn drop(&mut self) {
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
        let _ = IN_HOOK.try_with(|flag| flag.set(false));
    }
}

// ---------------------------------------------------------------------------
// Global fd → resource map (with negative caching + generation counters)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum FdEntry {
    Tracked(String),
    Ignored,
}

const MAX_FD_GENERATIONS: usize = 4096;

struct FdMap {
    map: HashMap<c_int, FdEntry>,
    generations: HashMap<c_int, u64>,
    global_epoch: u64,
}

impl FdMap {
    fn new() -> Self {
        FdMap {
            map: HashMap::new(),
            generations: HashMap::new(),
            global_epoch: 0,
        }
    }

    fn generation(&self, fd: c_int) -> (u64, u64) {
        (self.global_epoch, self.generations.get(&fd).copied().unwrap_or(0))
    }

    #[allow(dead_code)]
    fn insert(&mut self, fd: c_int, entry: FdEntry) {
        self.map.insert(fd, entry);
        FD_MAP_NONEMPTY.store(true, Ordering::Relaxed);
    }

    /// Insert `entry` only if `fd` has not been closed/reassigned since `expected_gen`.
    fn insert_if_gen(&mut self, fd: c_int, expected_gen: (u64, u64), entry: FdEntry) {
        if self.generation(fd) == expected_gen {
            self.map.insert(fd, entry);
            FD_MAP_NONEMPTY.store(true, Ordering::Relaxed);
        }
    }

    fn get(&self, fd: c_int) -> Option<&FdEntry> {
        self.map.get(&fd)
    }

    fn remove(&mut self, fd: c_int) -> Option<FdEntry> {
        let removed = self.map.remove(&fd);
        if self.generations.len() >= MAX_FD_GENERATIONS && !self.generations.contains_key(&fd) {
            self.global_epoch = self.global_epoch.wrapping_add(1);
            self.generations.clear();
        } else {
            let gen = self.generations.entry(fd).or_insert(0);
            *gen = gen.wrapping_add(1);
        }
        if self.map.is_empty() {
            FD_MAP_NONEMPTY.store(false, Ordering::Relaxed);
        }
        removed
    }

    fn remove_range(&mut self, first: u32, last: u32) {
        // Bump global_epoch unconditionally so concurrent uncached lookups for
        // descriptors in `[first, last]` cannot insert stale resolutions after
        // `close_range` completes.
        self.global_epoch = self.global_epoch.wrapping_add(1);
        self.generations.clear();
        if self.map.is_empty() {
            return;
        }
        self.map
            .retain(|&fd, _| !(fd >= 0 && (fd as u32) >= first && (fd as u32) <= last));
        if self.map.is_empty() {
            FD_MAP_NONEMPTY.store(false, Ordering::Relaxed);
        }
    }

    fn clear(&mut self) {
        self.global_epoch = self.global_epoch.wrapping_add(1);
        self.generations.clear();
        self.map.clear();
        FD_MAP_NONEMPTY.store(false, Ordering::Relaxed);
    }
}

static FD_MAP: LazyLock<Mutex<FdMap>> = LazyLock::new(|| Mutex::new(FdMap::new()));

// ---------------------------------------------------------------------------
// Pipe-based event transport (FRONTRUN_IO_FD / ctypes)
// ---------------------------------------------------------------------------

/// Directly set (or reset) the pipe fd used for event transport.
///
/// Pass `-1` to disable pipe transport. Acquiring and releasing
/// `PIPE_WRITE_LOCK` after bumping `PIPE_GEN` and storing `PIPE_FD = -1`
/// establishes an exact mutex barrier: every writer already holding
/// `PIPE_WRITE_LOCK` finishes before this returns, and any stalled writer that
/// acquires `PIPE_WRITE_LOCK` later sees the changed `(PIPE_GEN, PIPE_FD)` and
/// aborts without writing to a closed/reused descriptor.
#[no_mangle]
pub extern "C" fn frontrun_io_set_pipe_fd(fd: c_int) {
    PIPE_GEN.fetch_add(1, Ordering::AcqRel);
    PIPE_FD.store(-1, Ordering::Release);
    {
        let _barrier = PIPE_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    }
    if fd >= 0 {
        // Clear any stale negative/positive entries cached before enabling.
        if let Some(_guard) = ReentrancyGuard::enter() {
            let mut map = FD_MAP.lock().unwrap_or_else(|e| e.into_inner());
            map.clear();
        }
        PIPE_GEN.fetch_add(1, Ordering::AcqRel);
        PIPE_FD.store(fd, Ordering::Release);
    }
}

/// Set (or clear) the read end of the event pipe so that `read()`
/// interception skips it entirely. Pass `-1` to clear.
#[no_mangle]
pub extern "C" fn frontrun_io_set_pipe_read_fd(fd: c_int) {
    PIPE_READ_FD.store(fd, Ordering::Release);
}

#[inline]
fn is_pipe_fd(fd: c_int) -> bool {
    fd == PIPE_FD.load(Ordering::Relaxed) || fd == PIPE_READ_FD.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// Low-level write helper (uses real write, not our interceptor)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
unsafe fn write_one(fd: c_int, buf: &[u8]) -> ssize_t {
    raw_syscall::write(fd, buf.as_ptr() as *const c_void, buf.len())
}

#[cfg(not(target_os = "macos"))]
unsafe fn write_one(fd: c_int, buf: &[u8]) -> ssize_t {
    match linux_symbols::write() {
        Some(real_write) => real_write(fd, buf.as_ptr() as *const c_void, buf.len()),
        None => -1,
    }
}

fn write_to_fd_locked(fd: c_int, buf: &[u8]) {
    let mut written: usize = 0;
    while written < buf.len() {
        let n = unsafe { write_one(fd, &buf[written..]) };
        if n > 0 {
            written += n as usize;
            continue;
        }
        if n == 0 {
            break;
        }
        let err = unsafe { get_errno() };
        if err == libc::EINTR {
            continue;
        }
        break;
    }
}

#[cfg(test)]
fn write_to_fd(fd: c_int, buf: &[u8]) {
    let _write_guard = PIPE_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    write_to_fd_locked(fd, buf);
}

fn write_pipe_record(expected_fd: c_int, expected_gen: u64, buf: &[u8]) {
    let _write_guard = PIPE_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if PIPE_GEN.load(Ordering::Acquire) != expected_gen || PIPE_FD.load(Ordering::Acquire) != expected_fd {
        return;
    }
    write_to_fd_locked(expected_fd, buf);
}

// ---------------------------------------------------------------------------
// Event logging
// ---------------------------------------------------------------------------

/// Look up or lazily map `fd` in a single pass with negative caching and
/// generation-checked insertion (prevents TOCTOU fd-reuse poisoning).
/// Caller MUST hold `ReentrancyGuard`.
fn get_or_map_fd(fd: c_int) -> Option<String> {
    if fd < 0 {
        return None;
    }
    let expected_gen = {
        let map = FD_MAP.lock().unwrap_or_else(|e| e.into_inner());
        match map.get(fd) {
            Some(FdEntry::Tracked(r)) => return Some(r.clone()),
            Some(FdEntry::Ignored) => return None,
            None => map.generation(fd),
        }
    };

    let resolved = fd_to_resource_via_getpeername(fd).or_else(|| fd_to_file_resource(fd));
    {
        let mut map = FD_MAP.lock().unwrap_or_else(|e| e.into_inner());
        match &resolved {
            Some(resource) => map.insert_if_gen(fd, expected_gen, FdEntry::Tracked(resource.clone())),
            None => map.insert_if_gen(fd, expected_gen, FdEntry::Ignored),
        }
    }
    resolved
}

/// Report an I/O event for a tracked fd. Caller checks `interception_active()`.
fn report_fd_io(fd: c_int, kind: &str) {
    let _guard = match ReentrancyGuard::enter() {
        Some(g) => g,
        None => return,
    };
    let _errno = ErrnoGuard::save();
    if let Some(resource) = get_or_map_fd(fd) {
        log_event(kind, &resource, fd);
    }
}

/// Cap PostgreSQL wire-query inspection to 64 KiB to avoid scanning huge buffers.
const MAX_PG_INSPECT_BYTES: usize = 64 * 1024;

/// Copy up to `MAX_PG_INSPECT_BYTES` from a caller `send()` buffer using
/// relaxed atomic byte loads so we never create an immutable `&[u8]` aliasing
/// a concurrently mutated Python `bytearray` buffer.
///
/// # Safety
/// `buf` must be valid for `len` bytes for the duration of the copy.
unsafe fn snapshot_send_prefix(buf: *const c_void, len: size_t) -> Option<Vec<u8>> {
    if buf.is_null() || len == 0 || len > MAX_PG_INSPECT_BYTES {
        return None;
    }
    let mut out = Vec::with_capacity(len);
    let base = buf as *const AtomicU8;
    for i in 0..len {
        out.push((*base.add(i)).load(Ordering::Relaxed));
    }
    Some(out)
}

/// Snapshot a `send()` buffer prefix only when `fd` is a tracked socket and
/// we are not already inside a hook. Saves/restores `errno` and holds
/// `ReentrancyGuard` across the `FD_MAP` / `getpeername()` lookup.
///
/// # Safety
/// `buf` must be valid for `len` bytes for the duration of the copy.
unsafe fn snapshot_send_prefix_for_fd(fd: c_int, buf: *const c_void, len: size_t) -> Option<Vec<u8>> {
    if fd < 0 || is_pipe_fd(fd) || buf.is_null() || len == 0 || len > MAX_PG_INSPECT_BYTES {
        return None;
    }
    let _guard = ReentrancyGuard::enter()?;
    let _errno = ErrnoGuard::save();
    let resource = get_or_map_fd(fd)?;
    if !resource.starts_with("socket:") {
        return None;
    }
    snapshot_send_prefix(buf, len)
}

/// Try to extract SQL from a snapshotted PostgreSQL wire-protocol `send()` buffer.
/// Reports a `sql_write` event if SQL is found, otherwise falls back
/// to the standard `report_fd_io(fd, "write")` path.
fn report_send_snapshot(fd: c_int, snapshot: Option<&[u8]>) {
    let _guard = match ReentrancyGuard::enter() {
        Some(g) => g,
        None => return,
    };
    let _errno = ErrnoGuard::save();

    if let Some(buf_slice) = snapshot {
        if !buf_slice.is_empty() {
            let queries = sql_extract::extract_pg_queries(buf_slice);
            if !queries.is_empty() {
                for sql in queries {
                    log_event("sql_write", sql, fd);
                }
                return;
            }
        }
    }
    if let Some(resource) = get_or_map_fd(fd) {
        log_event("write", &resource, fd);
    }
}

/// Escape a resource string so it can be embedded in a single tab-separated,
/// newline-terminated event line without breaking the framing.
fn escape_resource(resource: &str) -> std::borrow::Cow<'_, str> {
    if !resource
        .bytes()
        .any(|b| matches!(b, b'\\' | b'\t' | b'\n'))
    {
        return std::borrow::Cow::Borrowed(resource);
    }
    let mut out = String::with_capacity(resource.len() + 8);
    for ch in resource.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    std::borrow::Cow::Owned(out)
}

fn log_event(kind: &str, resource: &str, fd: c_int) {
    // Drop suppressed socket events synchronously at syscall time (before
    // writing to the pipe). `file:` and `sql_write` events are never dropped.
    if kind != "sql_write"
        && resource.starts_with("socket:")
        && SOCKET_SUPPRESS_DEPTH.try_with(|d| d.get() > 0).unwrap_or(false)
    {
        return;
    }
    // Snapshot generation before fd; write_pipe_record rechecks both under
    // PIPE_WRITE_LOCK so frontrun_io_set_pipe_fd(-1) is an exact barrier.
    let pipe_gen = PIPE_GEN.load(Ordering::Acquire);
    let pipe_fd = PIPE_FD.load(Ordering::Acquire);
    if pipe_fd < 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    let pid = unsafe { raw_syscall::getpid() };
    #[cfg(not(target_os = "macos"))]
    let pid = unsafe { libc::getpid() };

    let tid = get_tid();
    let escaped = escape_resource(resource);
    let line = format!("{}\t{}\t{}\t{}\t{}\n", kind, escaped, fd, pid, tid);
    write_pipe_record(pipe_fd, pipe_gen, line.as_bytes());
}

// ---------------------------------------------------------------------------
// sockaddr → resource string (UB-free unaligned/bounds-checked reads)
// ---------------------------------------------------------------------------

fn unix_socket_resource(path_bytes: &[u8]) -> String {
    if path_bytes.is_empty() {
        return "socket:unix:".to_string();
    }
    if path_bytes[0] == 0 {
        let name = &path_bytes[1..];
        format!("socket:unix:abstract:{}", hex_escape_bytes(name))
    } else {
        let len = path_bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(path_bytes.len());
        format!("socket:unix:{}", hex_escape_bytes(&path_bytes[..len]))
    }
}

fn hex_escape_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        if b == b'\\' {
            out.push_str("\\\\");
        } else if b.is_ascii_graphic() || b == b' ' {
            out.push(b as char);
        } else {
            out.push_str(&format!("\\x{:02x}", b));
        }
    }
    out
}

fn sockaddr_to_resource(addr: *const sockaddr, addrlen: socklen_t) -> Option<String> {
    let len = addrlen as usize;
    let family_offset = std::mem::offset_of!(sockaddr, sa_family);
    let min_family_len = family_offset + std::mem::size_of::<libc::sa_family_t>();
    if addr.is_null() || len < min_family_len {
        return None;
    }

    unsafe {
        let family_ptr = (addr as *const u8).add(family_offset) as *const libc::sa_family_t;
        let family = std::ptr::read_unaligned(family_ptr) as c_int;

        if family == AF_INET && len >= std::mem::size_of::<libc::sockaddr_in>() {
            let sin = std::ptr::read_unaligned(addr as *const libc::sockaddr_in);
            let ip = u32::from_be(sin.sin_addr.s_addr);
            let port = u16::from_be(sin.sin_port);
            let a = (ip >> 24) & 0xff;
            let b = (ip >> 16) & 0xff;
            let c = (ip >> 8) & 0xff;
            let d = ip & 0xff;
            Some(format!("socket:{}.{}.{}.{}:{}", a, b, c, d, port))
        } else if family == AF_INET6 && len >= std::mem::size_of::<libc::sockaddr_in6>() {
            let sin6 = std::ptr::read_unaligned(addr as *const libc::sockaddr_in6);
            let port = u16::from_be(sin6.sin6_port);
            let octets = sin6.sin6_addr.s6_addr;
            Some(format!(
                "socket:[{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}]:{}",
                octets[0], octets[1], octets[2], octets[3],
                octets[4], octets[5], octets[6], octets[7],
                octets[8], octets[9], octets[10], octets[11],
                octets[12], octets[13], octets[14], octets[15],
                port
            ))
        } else if family == AF_UNIX {
            let sun_path_offset = std::mem::offset_of!(libc::sockaddr_un, sun_path);
            if len <= sun_path_offset {
                return None;
            }
            let max_sun_path = std::mem::size_of::<libc::sockaddr_un>() - sun_path_offset;
            let path_len = (len - sun_path_offset).min(max_sun_path);
            let path_ptr = (addr as *const u8).add(sun_path_offset);
            let path_bytes = std::slice::from_raw_parts(path_ptr, path_len);
            if path_bytes.is_empty() {
                return None;
            }
            Some(unix_socket_resource(path_bytes))
        } else {
            None
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn fd_to_resource_via_getpeername(fd: c_int) -> Option<String> {
    unsafe {
        let mut addr: libc::sockaddr_storage = std::mem::zeroed();
        let mut addrlen: socklen_t = std::mem::size_of::<libc::sockaddr_storage>() as socklen_t;
        let ret = libc::getpeername(fd, &mut addr as *mut _ as *mut sockaddr, &mut addrlen);
        if ret == 0 {
            sockaddr_to_resource(&addr as *const _ as *const sockaddr, addrlen)
        } else {
            None
        }
    }
}

#[cfg(target_os = "macos")]
fn fd_to_resource_via_getpeername(fd: c_int) -> Option<String> {
    unsafe {
        let mut addr: libc::sockaddr_storage = std::mem::zeroed();
        let mut addrlen: socklen_t = std::mem::size_of::<libc::sockaddr_storage>() as socklen_t;
        let ret = raw_syscall::getpeername(fd, &mut addr as *mut _ as *mut sockaddr, &mut addrlen);
        if ret == 0 {
            sockaddr_to_resource(&addr as *const _ as *const sockaddr, addrlen)
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Helper: check if fd is a regular file and get its path
// ---------------------------------------------------------------------------

fn is_ignored_device_path(path: &str) -> bool {
    matches!(path, "/dev/null" | "/dev/zero" | "/dev/urandom" | "/dev/random")
}

#[cfg(target_os = "linux")]
fn fd_to_file_resource(fd: c_int) -> Option<String> {
    let link_path = format!("/proc/self/fd/{}", fd);
    match std::fs::read_link(&link_path) {
        Ok(target) => {
            let path_str = target.to_string_lossy();
            if path_str.starts_with('/')
                && !path_str.ends_with(" (deleted)")
                && !is_ignored_device_path(&path_str)
            {
                Some(format!("file:{}", path_str))
            } else {
                None
            }
        }
        Err(_) => None,
    }
}

#[cfg(target_os = "macos")]
fn fd_to_file_resource(fd: c_int) -> Option<String> {
    let mut buf = [0i8; libc::PATH_MAX as usize];
    let ret = unsafe { raw_syscall::fcntl(fd, libc::F_GETPATH, buf.as_mut_ptr() as *mut c_void) };
    if ret == -1 {
        return None;
    }
    let cstr = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
    let path_str = cstr.to_string_lossy();
    if path_str.starts_with('/') && !is_ignored_device_path(&path_str) {
        Some(format!("file:{}", path_str))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Shared instrumentation helpers for hooks
// ---------------------------------------------------------------------------

fn snapshot_fd_gen(fd: c_int) -> Option<(u64, u64)> {
    if !interception_active() || fd < 0 {
        return None;
    }
    let _guard = ReentrancyGuard::enter()?;
    let map = FD_MAP.lock().unwrap_or_else(|e| e.into_inner());
    Some(map.generation(fd))
}

fn handle_connect_result(
    fd: c_int,
    expected_gen: Option<(u64, u64)>,
    addr: *const sockaddr,
    addrlen: socklen_t,
    result: c_int,
    saved_errno: c_int,
) {
    if !interception_active() {
        return;
    }
    if result == 0 || saved_errno == libc::EINPROGRESS {
        if let Some(_guard) = ReentrancyGuard::enter() {
            if let Some(resource) = sockaddr_to_resource(addr, addrlen) {
                {
                    let mut map = FD_MAP.lock().unwrap_or_else(|e| e.into_inner());
                    match expected_gen {
                        Some(g) => map.insert_if_gen(fd, g, FdEntry::Tracked(resource.clone())),
                        None => map.insert(fd, FdEntry::Tracked(resource.clone())),
                    }
                }
                log_event("connect", &resource, fd);
            }
        }
    }
}

fn handle_sendmsg_pre(fd: c_int, msg: *const msghdr) {
    if !interception_active() {
        return;
    }
    if let Some(_guard) = ReentrancyGuard::enter() {
        let _errno = ErrnoGuard::save();
        if !msg.is_null() {
            let (name, namelen) = unsafe { ((*msg).msg_name as *const sockaddr, (*msg).msg_namelen) };
            if !name.is_null() && namelen > 0 {
                if let Some(resource) = sockaddr_to_resource(name, namelen) {
                    log_event("write", &resource, fd);
                    return;
                }
            }
        }
        if let Some(resource) = get_or_map_fd(fd) {
            log_event("write", &resource, fd);
        }
    }
}

fn handle_recvmsg_post(fd: c_int, result: ssize_t, msg: *mut msghdr, in_namelen: socklen_t) {
    if !interception_active() || result < 0 {
        return;
    }
    if let Some(_guard) = ReentrancyGuard::enter() {
        let _errno = ErrnoGuard::save();
        if !msg.is_null() {
            let (name, out_namelen) = unsafe { ((*msg).msg_name as *const sockaddr, (*msg).msg_namelen) };
            let namelen = out_namelen.min(in_namelen);
            if !name.is_null() && namelen > 0 {
                if let Some(resource) = sockaddr_to_resource(name, namelen) {
                    log_event("read", &resource, fd);
                    return;
                }
            }
        }
        if let Some(resource) = get_or_map_fd(fd) {
            log_event("read", &resource, fd);
        }
    }
}

fn handle_sendto_pre(fd: c_int, dest_addr: *const sockaddr, addrlen: socklen_t) {
    if !interception_active() {
        return;
    }
    if let Some(_guard) = ReentrancyGuard::enter() {
        let _errno = ErrnoGuard::save();
        if !dest_addr.is_null() {
            if let Some(resource) = sockaddr_to_resource(dest_addr, addrlen) {
                log_event("write", &resource, fd);
                return;
            }
        }
        if let Some(resource) = get_or_map_fd(fd) {
            log_event("write", &resource, fd);
        }
    }
}

fn handle_recvfrom_post(
    fd: c_int,
    result: ssize_t,
    src_addr: *mut sockaddr,
    addrlen: *mut socklen_t,
    in_len: socklen_t,
) {
    if !interception_active() || result < 0 {
        return;
    }
    if let Some(_guard) = ReentrancyGuard::enter() {
        let _errno = ErrnoGuard::save();
        if !src_addr.is_null() && !addrlen.is_null() {
            let len = unsafe { *addrlen }.min(in_len);
            if len > 0 {
                if let Some(resource) = sockaddr_to_resource(src_addr as *const sockaddr, len) {
                    log_event("read", &resource, fd);
                    return;
                }
            }
        }
        if let Some(resource) = get_or_map_fd(fd) {
            log_event("read", &resource, fd);
        }
    }
}

fn forget_fd(fd: c_int) {
    if fd >= 0 && !is_pipe_fd(fd) && should_maintain_fd_map() {
        if let Some(_guard) = ReentrancyGuard::enter() {
            let _errno = ErrnoGuard::save();
            let mut map = FD_MAP.lock().unwrap_or_else(|e| e.into_inner());
            map.remove(fd);
        }
    }
}

// ===========================================================================
// Intercepted libc functions — Linux (LD_PRELOAD + dlsym)
// ===========================================================================

#[cfg(not(target_os = "macos"))]
mod linux_intercept {
    use super::*;

    #[no_mangle]
    pub unsafe extern "C" fn connect(fd: c_int, addr: *const sockaddr, addrlen: socklen_t) -> c_int {
        let real = match linux_symbols::connect() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        let expected_gen = snapshot_fd_gen(fd);
        let result = real(fd, addr, addrlen);
        let saved_errno = get_errno();
        handle_connect_result(fd, expected_gen, addr, addrlen, result, saved_errno);
        set_errno(saved_errno);
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn send(fd: c_int, buf: *const c_void, len: size_t, flags: c_int) -> ssize_t {
        let real = match linux_symbols::send() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        let prefix = if interception_active() {
            snapshot_send_prefix_for_fd(fd, buf, len)
        } else {
            None
        };
        let result = real(fd, buf, len, flags);
        if result >= 0 && interception_active() {
            let saved_errno = get_errno();
            let sent = result as usize;
            let slice = prefix.as_deref().map(|b| &b[..sent.min(b.len())]);
            report_send_snapshot(fd, slice);
            set_errno(saved_errno);
        }
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn sendto(
        fd: c_int,
        buf: *const c_void,
        len: size_t,
        flags: c_int,
        dest_addr: *const sockaddr,
        addrlen: socklen_t,
    ) -> ssize_t {
        let real = match linux_symbols::sendto() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        handle_sendto_pre(fd, dest_addr, addrlen);
        real(fd, buf, len, flags, dest_addr, addrlen)
    }

    #[no_mangle]
    pub unsafe extern "C" fn sendmsg(fd: c_int, msg: *const msghdr, flags: c_int) -> ssize_t {
        let real = match linux_symbols::sendmsg() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        handle_sendmsg_pre(fd, msg);
        real(fd, msg, flags)
    }

    #[no_mangle]
    pub unsafe extern "C" fn write(fd: c_int, buf: *const c_void, count: size_t) -> ssize_t {
        let real = match linux_symbols::write() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        if fd > 2 && !is_pipe_fd(fd) && interception_active() {
            report_fd_io(fd, "write");
        }
        real(fd, buf, count)
    }

    #[no_mangle]
    pub unsafe extern "C" fn writev(fd: c_int, iov: *const iovec, iovcnt: c_int) -> ssize_t {
        let real = match linux_symbols::writev() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        if fd > 2 && !is_pipe_fd(fd) && interception_active() {
            report_fd_io(fd, "write");
        }
        real(fd, iov, iovcnt)
    }

    #[no_mangle]
    pub unsafe extern "C" fn recv(fd: c_int, buf: *mut c_void, len: size_t, flags: c_int) -> ssize_t {
        let real = match linux_symbols::recv() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        if interception_active() {
            report_fd_io(fd, "read");
        }
        real(fd, buf, len, flags)
    }

    #[no_mangle]
    pub unsafe extern "C" fn recvfrom(
        fd: c_int,
        buf: *mut c_void,
        len: size_t,
        flags: c_int,
        src_addr: *mut sockaddr,
        addrlen: *mut socklen_t,
    ) -> ssize_t {
        let real = match linux_symbols::recvfrom() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        if src_addr.is_null() {
            if interception_active() {
                report_fd_io(fd, "read");
            }
            return real(fd, buf, len, flags, src_addr, addrlen);
        }

        let in_len = if !addrlen.is_null() { *addrlen } else { 0 };
        let result = real(fd, buf, len, flags, src_addr, addrlen);
        handle_recvfrom_post(fd, result, src_addr, addrlen, in_len);
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn recvmsg(fd: c_int, msg: *mut msghdr, flags: c_int) -> ssize_t {
        let real = match linux_symbols::recvmsg() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        let in_namelen = if !msg.is_null() { (*msg).msg_namelen } else { 0 };
        let result = real(fd, msg, flags);
        handle_recvmsg_post(fd, result, msg, in_namelen);
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn read(fd: c_int, buf: *mut c_void, count: size_t) -> ssize_t {
        let real = match linux_symbols::read() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        if fd > 2 && !is_pipe_fd(fd) && interception_active() {
            report_fd_io(fd, "read");
        }
        real(fd, buf, count)
    }

    #[no_mangle]
    pub unsafe extern "C" fn readv(fd: c_int, iov: *const iovec, iovcnt: c_int) -> ssize_t {
        let real = match linux_symbols::readv() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        if fd > 2 && !is_pipe_fd(fd) && interception_active() {
            report_fd_io(fd, "read");
        }
        real(fd, iov, iovcnt)
    }

    #[no_mangle]
    pub unsafe extern "C" fn close(fd: c_int) -> c_int {
        let real = match linux_symbols::close() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        // Invalidate BEFORE real close so a concurrent open() reusing `fd`
        // cannot hit a stale cached entry, and bump again AFTER real close to
        // reject any concurrent uncached lookup that resolved the old fd.
        forget_fd(fd);
        let result = real(fd);
        let saved_errno = get_errno();
        forget_fd(fd);
        set_errno(saved_errno);
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn close_range(first: libc::c_uint, last: libc::c_uint, flags: c_int) -> c_int {
        let real = match linux_symbols::close_range() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        let closing = (flags & libc::CLOSE_RANGE_CLOEXEC as c_int) == 0;
        if closing && should_maintain_fd_map() {
            if let Some(_guard) = ReentrancyGuard::enter() {
                let _errno = ErrnoGuard::save();
                let mut map = FD_MAP.lock().unwrap_or_else(|e| e.into_inner());
                map.remove_range(first, last);
            }
        }
        let result = real(first, last, flags);
        if result == 0 && closing && should_maintain_fd_map() {
            if let Some(_guard) = ReentrancyGuard::enter() {
                let _errno = ErrnoGuard::save();
                let mut map = FD_MAP.lock().unwrap_or_else(|e| e.into_inner());
                map.remove_range(first, last);
            }
        }
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn dup2(oldfd: c_int, newfd: c_int) -> c_int {
        let real = match linux_symbols::dup2() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        forget_fd(newfd);
        let result = real(oldfd, newfd);
        if result >= 0 {
            let saved_errno = get_errno();
            forget_fd(newfd);
            set_errno(saved_errno);
        }
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn dup3(oldfd: c_int, newfd: c_int, flags: c_int) -> c_int {
        let real = match linux_symbols::dup3() {
            Some(f) => f,
            None => {
                set_errno(libc::ENOSYS);
                return -1;
            }
        };

        forget_fd(newfd);
        let result = real(oldfd, newfd, flags);
        if result >= 0 {
            let saved_errno = get_errno();
            forget_fd(newfd);
            set_errno(saved_errno);
        }
        result
    }
}

// ===========================================================================
// Intercepted libc functions — macOS (DYLD_INSERT_LIBRARIES + __interpose)
// ===========================================================================

#[cfg(target_os = "macos")]
mod macos_intercept {
    use super::*;

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_connect(
        fd: c_int,
        addr: *const sockaddr,
        addrlen: socklen_t,
    ) -> c_int {
        let expected_gen = if READY.load(Ordering::Acquire) {
            snapshot_fd_gen(fd)
        } else {
            None
        };
        let result = raw_syscall::connect(fd, addr, addrlen);
        if !READY.load(Ordering::Acquire) {
            return result;
        }
        let saved_errno = get_errno();
        handle_connect_result(fd, expected_gen, addr, addrlen, result, saved_errno);
        set_errno(saved_errno);
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_send(
        fd: c_int,
        buf: *const c_void,
        len: size_t,
        flags: c_int,
    ) -> ssize_t {
        let prefix = if interception_active() {
            snapshot_send_prefix_for_fd(fd, buf, len)
        } else {
            None
        };
        let result = raw_syscall::send(fd, buf, len, flags);
        if result >= 0 && interception_active() {
            let saved_errno = get_errno();
            let sent = result as usize;
            let slice = prefix.as_deref().map(|b| &b[..sent.min(b.len())]);
            report_send_snapshot(fd, slice);
            set_errno(saved_errno);
        }
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_sendto(
        fd: c_int,
        buf: *const c_void,
        len: size_t,
        flags: c_int,
        dest_addr: *const sockaddr,
        addrlen: socklen_t,
    ) -> ssize_t {
        handle_sendto_pre(fd, dest_addr, addrlen);
        raw_syscall::sendto(fd, buf, len, flags, dest_addr, addrlen)
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_sendmsg(fd: c_int, msg: *const msghdr, flags: c_int) -> ssize_t {
        handle_sendmsg_pre(fd, msg);
        raw_syscall::sendmsg(fd, msg, flags)
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_write(fd: c_int, buf: *const c_void, count: size_t) -> ssize_t {
        if fd > 2 && !is_pipe_fd(fd) && interception_active() {
            report_fd_io(fd, "write");
        }
        raw_syscall::write(fd, buf, count)
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_writev(fd: c_int, iov: *const iovec, iovcnt: c_int) -> ssize_t {
        if fd > 2 && !is_pipe_fd(fd) && interception_active() {
            report_fd_io(fd, "write");
        }
        raw_syscall::writev(fd, iov, iovcnt)
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_recv(
        fd: c_int,
        buf: *mut c_void,
        len: size_t,
        flags: c_int,
    ) -> ssize_t {
        if interception_active() {
            report_fd_io(fd, "read");
        }
        raw_syscall::recv(fd, buf, len, flags)
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_recvfrom(
        fd: c_int,
        buf: *mut c_void,
        len: size_t,
        flags: c_int,
        src_addr: *mut sockaddr,
        addrlen: *mut socklen_t,
    ) -> ssize_t {
        if src_addr.is_null() {
            if interception_active() {
                report_fd_io(fd, "read");
            }
            return raw_syscall::recvfrom(fd, buf, len, flags, src_addr, addrlen);
        }
        let in_len = if !addrlen.is_null() { *addrlen } else { 0 };
        let result = raw_syscall::recvfrom(fd, buf, len, flags, src_addr, addrlen);
        handle_recvfrom_post(fd, result, src_addr, addrlen, in_len);
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_recvmsg(fd: c_int, msg: *mut msghdr, flags: c_int) -> ssize_t {
        let in_namelen = if !msg.is_null() { (*msg).msg_namelen } else { 0 };
        let result = raw_syscall::recvmsg(fd, msg, flags);
        handle_recvmsg_post(fd, result, msg, in_namelen);
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_read(fd: c_int, buf: *mut c_void, count: size_t) -> ssize_t {
        if fd > 2 && !is_pipe_fd(fd) && interception_active() {
            report_fd_io(fd, "read");
        }
        raw_syscall::read(fd, buf, count)
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_readv(fd: c_int, iov: *const iovec, iovcnt: c_int) -> ssize_t {
        if fd > 2 && !is_pipe_fd(fd) && interception_active() {
            report_fd_io(fd, "read");
        }
        raw_syscall::readv(fd, iov, iovcnt)
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_close(fd: c_int) -> c_int {
        forget_fd(fd);
        let result = raw_syscall::close(fd);
        let saved_errno = get_errno();
        forget_fd(fd);
        set_errno(saved_errno);
        result
    }

    #[no_mangle]
    pub unsafe extern "C" fn frontrun_dup2(oldfd: c_int, newfd: c_int) -> c_int {
        forget_fd(newfd);
        let result = raw_syscall::dup2(oldfd, newfd);
        if result >= 0 {
            let saved_errno = get_errno();
            forget_fd(newfd);
            set_errno(saved_errno);
        }
        result
    }
}

#[cfg(target_os = "macos")]
mod interpose {
    use super::macos_intercept::*;

    #[repr(C)]
    struct InterposeEntry {
        replacement: *const (),
        original: *const (),
    }

    // SAFETY: These are immutable function pointers resolved at load time.
    unsafe impl Sync for InterposeEntry {}

    #[link_section = "__DATA,__interpose"]
    #[used]
    static INTERPOSE_TABLE: [InterposeEntry; 13] = [
        InterposeEntry {
            replacement: frontrun_connect as *const (),
            original: libc::connect as *const (),
        },
        InterposeEntry {
            replacement: frontrun_send as *const (),
            original: libc::send as *const (),
        },
        InterposeEntry {
            replacement: frontrun_sendto as *const (),
            original: libc::sendto as *const (),
        },
        InterposeEntry {
            replacement: frontrun_sendmsg as *const (),
            original: libc::sendmsg as *const (),
        },
        InterposeEntry {
            replacement: frontrun_write as *const (),
            original: libc::write as *const (),
        },
        InterposeEntry {
            replacement: frontrun_writev as *const (),
            original: libc::writev as *const (),
        },
        InterposeEntry {
            replacement: frontrun_recv as *const (),
            original: libc::recv as *const (),
        },
        InterposeEntry {
            replacement: frontrun_recvfrom as *const (),
            original: libc::recvfrom as *const (),
        },
        InterposeEntry {
            replacement: frontrun_recvmsg as *const (),
            original: libc::recvmsg as *const (),
        },
        InterposeEntry {
            replacement: frontrun_read as *const (),
            original: libc::read as *const (),
        },
        InterposeEntry {
            replacement: frontrun_readv as *const (),
            original: libc::readv as *const (),
        },
        InterposeEntry {
            replacement: frontrun_close as *const (),
            original: libc::close as *const (),
        },
        InterposeEntry {
            replacement: frontrun_dup2 as *const (),
            original: libc::dup2 as *const (),
        },
    ];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_escape_resource_plain() {
        assert_eq!(escape_resource("file:/tmp/data.db"), "file:/tmp/data.db");
        assert_eq!(escape_resource("socket:127.0.0.1:5432"), "socket:127.0.0.1:5432");
        assert_eq!(escape_resource(""), "");
    }

    #[test]
    fn test_escape_resource_tab() {
        assert_eq!(escape_resource("SELECT\t1"), "SELECT\\t1");
    }

    #[test]
    fn test_escape_resource_newline() {
        assert_eq!(escape_resource("UPDATE t\nSET x = 1"), "UPDATE t\\nSET x = 1");
    }

    #[test]
    fn test_escape_resource_backslash() {
        assert_eq!(escape_resource("a\\b"), "a\\\\b");
        assert_eq!(escape_resource("a\\tb"), "a\\\\tb");
    }

    #[test]
    fn test_escape_resource_combined() {
        assert_eq!(escape_resource("a\tb\nc\\d"), "a\\tb\\nc\\\\d");
    }

    #[test]
    fn test_escape_resource_preserves_utf8() {
        assert_eq!(escape_resource("SELECT 'café'\n"), "SELECT 'café'\\n");
    }

    #[test]
    fn test_unix_socket_resource_empty() {
        assert_eq!(unix_socket_resource(&[]), "socket:unix:");
    }

    #[test]
    fn test_unix_socket_resource_path() {
        assert_eq!(
            unix_socket_resource(b"/var/run/postgresql/.s.PGSQL.5432\0extra"),
            "socket:unix:/var/run/postgresql/.s.PGSQL.5432"
        );
    }

    #[test]
    fn test_unix_socket_resource_abstract_empty_name() {
        assert_eq!(unix_socket_resource(b"\0"), "socket:unix:abstract:");
    }

    #[test]
    fn test_unix_socket_resource_abstract_distinct_names() {
        assert_eq!(unix_socket_resource(b"\0sock_a"), "socket:unix:abstract:sock_a");
        assert_eq!(unix_socket_resource(b"\0sock_b"), "socket:unix:abstract:sock_b");
    }

    #[test]
    fn test_unix_socket_resource_abstract_binary_name() {
        assert_eq!(
            unix_socket_resource(&[0, b'a', 0xff, b'\t', b'\\']),
            "socket:unix:abstract:a\\xff\\x09\\\\"
        );
    }

    #[test]
    fn test_parse_pipe_fd_env_pid_scoped() {
        assert_eq!(parse_pipe_fd_env("1234:7", 1234), Some(7));
        assert_eq!(parse_pipe_fd_env("1234:7", 9999), None);
        assert_eq!(parse_pipe_fd_env("7", 9999), Some(7));
        assert_eq!(parse_pipe_fd_env("-1", 1234), None);
        assert_eq!(parse_pipe_fd_env("1234:-1", 1234), None);
    }

    #[test]
    fn test_sockaddr_short_unix_and_unaligned_inet() {
        // Short AF_UNIX buffer (smaller than sizeof(sockaddr_un)).
        let sun_path_offset = std::mem::offset_of!(libc::sockaddr_un, sun_path);
        let mut short_unix = vec![0u8; sun_path_offset + 6];
        let family_bytes = (AF_UNIX as libc::sa_family_t).to_ne_bytes();
        let family_offset = std::mem::offset_of!(sockaddr, sa_family);
        short_unix[family_offset..family_offset + family_bytes.len()].copy_from_slice(&family_bytes);
        short_unix[sun_path_offset..sun_path_offset + 6].copy_from_slice(b"/tmp/s");
        assert_eq!(
            sockaddr_to_resource(short_unix.as_ptr() as *const sockaddr, short_unix.len() as socklen_t),
            Some("socket:unix:/tmp/s".to_string())
        );

        // Unaligned AF_INET buffer (shifted by 1 byte).
        let mut sin: libc::sockaddr_in = unsafe { std::mem::zeroed() };
        sin.sin_family = AF_INET as libc::sa_family_t;
        sin.sin_port = 5432u16.to_be();
        sin.sin_addr.s_addr = u32::from_be_bytes([127, 0, 0, 1]).to_be();
        let mut unaligned = vec![0u8; 1 + std::mem::size_of::<libc::sockaddr_in>()];
        unsafe {
            std::ptr::copy_nonoverlapping(
                &sin as *const _ as *const u8,
                unaligned.as_mut_ptr().add(1),
                std::mem::size_of::<libc::sockaddr_in>(),
            );
        }
        assert_eq!(
            sockaddr_to_resource(
                unsafe { unaligned.as_ptr().add(1) } as *const sockaddr,
                std::mem::size_of::<libc::sockaddr_in>() as socklen_t
            ),
            Some("socket:127.0.0.1:5432".to_string())
        );

        // Truncated 1-byte buffer must return None without reading past addrlen.
        let one_byte = [0u8; 1];
        assert_eq!(sockaddr_to_resource(one_byte.as_ptr() as *const sockaddr, 1), None);
    }

    #[test]
    fn test_fd_map_generation_prevents_stale_insert() {
        let mut map = FdMap::new();
        let gen0 = map.generation(5);
        map.remove(5);
        map.insert_if_gen(5, gen0, FdEntry::Tracked("file:/tmp/stale".to_string()));
        assert_eq!(map.get(5), None);
        let gen1 = map.generation(5);
        map.insert_if_gen(5, gen1, FdEntry::Tracked("file:/tmp/fresh".to_string()));
        assert_eq!(map.get(5), Some(&FdEntry::Tracked("file:/tmp/fresh".to_string())));
    }

    #[test]
    fn test_unnamed_unix_sockaddr_returns_none() {
        // Unnamed AF_UNIX socket (e.g., socketpair / asyncio self-pipe) has
        // addrlen == offsetof(sockaddr_un, sun_path). Must return None rather
        // than over-merging all unnamed socketpairs into "socket:unix:".
        let sun_path_offset = std::mem::offset_of!(libc::sockaddr_un, sun_path);
        let mut unnamed = vec![0u8; sun_path_offset];
        let family_bytes = (AF_UNIX as libc::sa_family_t).to_ne_bytes();
        let family_offset = std::mem::offset_of!(sockaddr, sa_family);
        unnamed[family_offset..family_offset + family_bytes.len()].copy_from_slice(&family_bytes);
        assert_eq!(
            sockaddr_to_resource(unnamed.as_ptr() as *const sockaddr, unnamed.len() as socklen_t),
            None
        );
    }

    #[test]
    fn test_pipe_writes_concurrent_large_lines_are_atomic() {
        // Concurrent writes exceeding POSIX PIPE_BUF and the 64 KiB Linux pipe
        // capacity must be serialized so partial writes never interleave mid-record.
        let mut fds = [-1i32; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let (rfd, wfd) = (fds[0], fds[1]);

        let num_threads = 4usize;
        let writes_per_thread = 6usize;
        let payload_len = 80_000usize; // > 64 KiB Linux pipe buffer -> guaranteed partial writes!

        let reader = std::thread::spawn(move || {
            // Brief delay lets multiple writers fill the pipe and block on partial writes.
            std::thread::sleep(std::time::Duration::from_millis(15));
            let mut all = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = unsafe { libc::read(rfd, chunk.as_mut_ptr() as *mut c_void, chunk.len()) };
                if n <= 0 {
                    break;
                }
                all.extend_from_slice(&chunk[..n as usize]);
            }
            unsafe { libc::close(rfd) };
            String::from_utf8(all).expect("valid utf-8 pipe output")
        });

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(num_threads));
        let mut handles = Vec::new();
        for t in 0..num_threads {
            let b = barrier.clone();
            let marker = (b'A' + t as u8) as char;
            let body: String = std::iter::repeat_n(marker, payload_len).collect();
            handles.push(std::thread::spawn(move || {
                let line = format!("write\t{t}\t{t}\t{body}\n");
                b.wait();
                for _ in 0..writes_per_thread {
                    write_to_fd(wfd, line.as_bytes());
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        unsafe { libc::close(wfd) };

        let output = reader.join().unwrap();
        let lines: Vec<&str> = output.lines().collect();
        assert_eq!(lines.len(), num_threads * writes_per_thread);
        for line in lines {
            let parts: Vec<&str> = line.split('\t').collect();
            assert_eq!(parts.len(), 4, "corrupted/interleaved line: len={}", line.len());
            let tid: usize = parts[1].parse().expect("numeric tid");
            let expected_char = (b'A' + tid as u8) as char;
            assert_eq!(parts[3].len(), payload_len);
            assert!(
                parts[3].bytes().all(|b| b == expected_char as u8),
                "line body interleaved with another thread's bytes"
            );
        }
    }

    /// Third-pass regression (S2.16): `remove_range` must invalidate concurrent
    /// snapshots for uncached descriptors in `[first, last]`.
    #[test]
    fn test_third_pass_fd_map_remove_range_invalidates_uncached_snapshot() {
        let mut map = FdMap::new();
        let gen0 = map.generation(7);
        map.remove_range(5, 10);
        map.insert_if_gen(7, gen0, FdEntry::Tracked("file:/tmp/stale".to_string()));
        assert_eq!(
            map.get(7),
            None,
            "remove_range(5, 10) must invalidate an in-flight snapshot for uncached fd 7"
        );
    }

    /// Third-pass regression (S2.22): `clear()` must prune accumulated per-fd
    /// generation entries while still invalidating earlier snapshots.
    #[test]
    fn test_third_pass_fd_map_clear_prunes_generations_and_invalidates() {
        let mut map = FdMap::new();
        for fd in 10..200 {
            map.remove(fd);
        }
        let gen0 = map.generation(42);
        map.clear();
        assert!(
            map.generations.is_empty(),
            "clear() must prune per-fd generation storage, still had {} entries",
            map.generations.len()
        );
        map.insert_if_gen(42, gen0, FdEntry::Tracked("file:/tmp/stale".to_string()));
        assert_eq!(
            map.get(42),
            None,
            "snapshot taken before clear() must still be rejected by insert_if_gen"
        );
    }

    static TEST_PIPE_GUARD: Mutex<()> = Mutex::new(());

    #[test]
    fn test_thread_bypass_disables_interception_active() {
        let _lock = TEST_PIPE_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let mut pipe_fds = [-1i32; 2];
        assert_eq!(unsafe { libc::pipe(pipe_fds.as_mut_ptr()) }, 0);
        let (rfd, wfd) = (pipe_fds[0], pipe_fds[1]);
        frontrun_io_set_pipe_read_fd(rfd);
        frontrun_io_set_pipe_fd(wfd);

        assert!(interception_active());
        frontrun_io_set_thread_bypass(1);
        assert!(!interception_active());
        // Bypass must be per-thread only.
        let other_active = std::thread::spawn(interception_active).join().unwrap();
        assert!(other_active);
        frontrun_io_set_thread_bypass(0);
        assert!(interception_active());

        frontrun_io_set_pipe_fd(-1);
        frontrun_io_set_pipe_read_fd(-1);
        unsafe {
            libc::close(wfd);
            libc::close(rfd);
        }
    }

    #[test]
    fn test_socket_suppress_depth_drops_socket_only() {
        let _lock = TEST_PIPE_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let mut pipe_fds = [-1i32; 2];
        assert_eq!(unsafe { libc::pipe(pipe_fds.as_mut_ptr()) }, 0);
        let (rfd, wfd) = (pipe_fds[0], pipe_fds[1]);
        frontrun_io_set_pipe_read_fd(rfd);
        frontrun_io_set_pipe_fd(wfd);

        // Nested increment: depth 0 -> 1 -> 2 -> 1 (still suppressed) -> 0 (unsuppressed).
        frontrun_io_set_socket_suppress(1);
        log_event("write", "socket:127.0.0.1:5432", 10);
        log_event("write", "file:/tmp/kept.txt", 11);
        log_event("sql_write", "UPDATE accounts SET balance = 1", 10);

        frontrun_io_set_socket_suppress(1);
        frontrun_io_set_socket_suppress(-1);
        // Depth is still 1, so socket event must still be dropped.
        log_event("read", "socket:127.0.0.1:5432", 10);

        frontrun_io_set_socket_suppress(-1);
        // Depth is now 0, so socket event must be emitted.
        log_event("write", "socket:127.0.0.1:9999", 10);

        // Extra decrement must saturate at 0 rather than wrapping.
        frontrun_io_set_socket_suppress(-5);
        log_event("read", "socket:127.0.0.1:8888", 10);

        frontrun_io_set_pipe_fd(-1);
        frontrun_io_set_pipe_read_fd(-1);
        unsafe { libc::close(wfd) };

        let mut out = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            let r = unsafe { libc::read(rfd, chunk.as_mut_ptr() as *mut c_void, chunk.len()) };
            if r <= 0 {
                break;
            }
            out.extend_from_slice(&chunk[..r as usize]);
        }
        unsafe { libc::close(rfd) };

        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("socket:127.0.0.1:5432"), "suppressed socket leaked: {text:?}");
        assert!(text.contains("file:/tmp/kept.txt"), "file event dropped: {text:?}");
        assert!(
            text.contains("UPDATE accounts SET balance = 1"),
            "sql_write event dropped: {text:?}"
        );
        assert!(text.contains("socket:127.0.0.1:9999"), "post-restore socket missing: {text:?}");
        assert!(
            text.contains("socket:127.0.0.1:8888"),
            "saturated decrement suppressed socket: {text:?}"
        );
    }

    #[test]
    fn test_snapshot_send_prefix_for_fd_skips_reentrant_and_non_socket() {
        let _lock = TEST_PIPE_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let mut pipe_fds = [-1i32; 2];
        assert_eq!(unsafe { libc::pipe(pipe_fds.as_mut_ptr()) }, 0);
        let (rfd, wfd) = (pipe_fds[0], pipe_fds[1]);
        let payload = b"Q\x00\x00\x00\x0eSELECT 1;\x00";

        // Non-socket fd must return None without dereferencing payload.
        assert_eq!(
            unsafe { snapshot_send_prefix_for_fd(wfd, payload.as_ptr() as *const c_void, payload.len()) },
            None
        );

        // Connected TCP socket should snapshot bytes normally.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = std::net::TcpStream::connect(addr).unwrap();
        let _accepted = listener.accept().unwrap();
        use std::os::fd::AsRawFd;
        let sock_fd = client.as_raw_fd();

        assert_eq!(
            unsafe { snapshot_send_prefix_for_fd(sock_fd, payload.as_ptr() as *const c_void, payload.len()) },
            Some(payload.to_vec())
        );

        // While ReentrancyGuard is held on this thread, must return None.
        let _guard = ReentrancyGuard::enter().expect("enter guard");
        assert_eq!(
            unsafe { snapshot_send_prefix_for_fd(sock_fd, payload.as_ptr() as *const c_void, payload.len()) },
            None
        );
        drop(_guard);

        unsafe {
            libc::close(wfd);
            libc::close(rfd);
        }
    }

    /// Third-pass regression (S2.1): `recvfrom` with a caller buffer smaller than
    /// the returned `addrlen` must clamp to the original buffer capacity instead
    /// of reading past `in_len` into trailing memory.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn test_third_pass_recvfrom_truncated_addr_clamps_to_input_capacity() {
        let _lock = TEST_PIPE_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let mut pipe_fds = [-1i32; 2];
        assert_eq!(unsafe { libc::pipe(pipe_fds.as_mut_ptr()) }, 0);
        let (rfd, wfd) = (pipe_fds[0], pipe_fds[1]);
        frontrun_io_set_pipe_read_fd(rfd);
        frontrun_io_set_pipe_fd(wfd);

        let srv = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let cli = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let srv_addr = srv.local_addr().unwrap();
        cli.send_to(b"hi", srv_addr).unwrap();

        // Allocate a full sockaddr_in pre-filled with a sentinel peer (127.0.0.1:9999),
        // then tell recvfrom the buffer capacity is ONLY 2 bytes. Linux writes only
        // sa_family (2 bytes) and overwrites addrlen with 16; bytes 2..16 stay sentinel.
        let mut sentinel: libc::sockaddr_in = unsafe { std::mem::zeroed() };
        sentinel.sin_family = AF_INET as libc::sa_family_t;
        sentinel.sin_port = 9999u16.to_be();
        sentinel.sin_addr.s_addr = u32::from_be_bytes([127, 0, 0, 1]).to_be();
        let mut addrlen: socklen_t = 2;
        let mut buf = [0u8; 16];

        use std::os::fd::AsRawFd;
        let n = unsafe {
            linux_intercept::recvfrom(
                srv.as_raw_fd(),
                buf.as_mut_ptr() as *mut c_void,
                buf.len(),
                0,
                &mut sentinel as *mut libc::sockaddr_in as *mut sockaddr,
                &mut addrlen,
            )
        };
        assert_eq!(n, 2);
        assert_eq!(addrlen as usize, std::mem::size_of::<libc::sockaddr_in>());

        frontrun_io_set_pipe_fd(-1);
        frontrun_io_set_pipe_read_fd(-1);
        unsafe { libc::close(wfd) };

        let mut out = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            let r = unsafe { libc::read(rfd, chunk.as_mut_ptr() as *mut c_void, chunk.len()) };
            if r <= 0 {
                break;
            }
            out.extend_from_slice(&chunk[..r as usize]);
        }
        unsafe { libc::close(rfd) };

        let text = String::from_utf8(out).unwrap();
        assert!(
            !text.contains("127.0.0.1:9999"),
            "recvfrom read past the 2-byte input capacity into sentinel bytes: {text:?}"
        );
    }

    /// Third-pass regression (S2.18): zero-length UDP datagrams on unconnected
    /// sockets must still report the peer address from `recvfrom`.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn test_third_pass_recvfrom_zero_length_datagram_reports_peer() {
        let _lock = TEST_PIPE_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let mut pipe_fds = [-1i32; 2];
        assert_eq!(unsafe { libc::pipe(pipe_fds.as_mut_ptr()) }, 0);
        let (rfd, wfd) = (pipe_fds[0], pipe_fds[1]);
        frontrun_io_set_pipe_read_fd(rfd);
        frontrun_io_set_pipe_fd(wfd);

        let srv = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let cli = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let srv_addr = srv.local_addr().unwrap();
        let cli_addr = cli.local_addr().unwrap();
        cli.send_to(b"", srv_addr).unwrap();

        let mut src: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
        let mut addrlen: socklen_t = std::mem::size_of::<libc::sockaddr_storage>() as socklen_t;
        let mut buf = [0u8; 16];

        use std::os::fd::AsRawFd;
        let n = unsafe {
            linux_intercept::recvfrom(
                srv.as_raw_fd(),
                buf.as_mut_ptr() as *mut c_void,
                buf.len(),
                0,
                &mut src as *mut libc::sockaddr_storage as *mut sockaddr,
                &mut addrlen,
            )
        };
        assert_eq!(n, 0);

        frontrun_io_set_pipe_fd(-1);
        frontrun_io_set_pipe_read_fd(-1);
        unsafe { libc::close(wfd) };

        let mut out = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            let r = unsafe { libc::read(rfd, chunk.as_mut_ptr() as *mut c_void, chunk.len()) };
            if r <= 0 {
                break;
            }
            out.extend_from_slice(&chunk[..r as usize]);
        }
        unsafe { libc::close(rfd) };

        let text = String::from_utf8(out).unwrap();
        let expected = format!("socket:127.0.0.1:{}", cli_addr.port());
        assert!(
            text.contains(&expected),
            "zero-length UDP recvfrom must report peer {expected}, got: {text:?}"
        );
    }
}
