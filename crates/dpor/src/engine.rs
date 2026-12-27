//! The DPOR engine: orchestrates systematic exploration of interleavings.
//!
//! Implements race detection and happens-before tracking for DPOR.
//!
//! **Paper ref**: Abdulla et al., "Source Sets: A Foundation for Optimal
//! Dynamic Partial Order Reduction", JACM 2017.
//!
//! **Current algorithm**: Deferred race detection (Algorithm 2 style,
//! JACM'17 p.24 lines 1-6): races are collected during execution as
//! `PendingRace` entries and processed in `advance()`, where the full trace
//! is available for computing `notdep` sequences. Happens-before is tracked
//! via vector clocks (Section 10, JACM'17 p.34-35).

use std::collections::{HashMap, HashSet};

use crate::access::{Access, AccessKind};
use crate::object::{ObjectId, ObjectState};
use crate::path::{Path, PendingRace, SearchStrategy, TraceStatus};
use crate::thread::Thread;
use crate::vv::VersionVec;

/// Synchronization events that affect the happens-before relation.
/// Paper: happens-before is defined in Definition 3.2 (JACM'17 p.12-13).
/// Lock acquire/release create happens-before edges; thread spawn/join
/// establish causal ordering between parent and child.
#[derive(Clone, Debug)]
pub enum SyncEvent {
    LockAcquire { lock_id: u64 },
    LockRelease { lock_id: u64 },
    /// A non-blocking (`blocking=False`) acquire *attempt*, successful or not.
    ///
    /// Unlike a blocking acquire, a failed trylock is observable behavior:
    /// the caller takes a different branch instead of waiting.  The engine
    /// must therefore explore "attempt while held" vs "attempt after
    /// release" orderings (see `process_deferred_lock_releases`).
    LockAttempt { lock_id: u64, acquired: bool },
    ThreadJoin { joined_thread: usize },
    ThreadSpawn { child_thread: usize },
}

/// Per-execution state. Reset at the start of each execution.
pub struct Execution {
    pub threads: Vec<Thread>,
    pub objects: HashMap<ObjectId, ObjectState>,
    pub active_thread: usize,
    pub lock_release_vv: HashMap<u64, VersionVec>,
    pub aborted: bool,
    pub truncated: bool,
    pub schedule_trace: Vec<usize>,
    /// Per-step vector clock snapshots captured when each scheduling step ran
    /// (and updated for same-step synchronization), so delayed pinned reports
    /// (`process_*_access_at`) evaluate happens-before against the clock at their
    /// attributed step rather than post-synchronization clocks.
    pub step_dpor_vv: Vec<VersionVec>,
    pub step_io_vv: Vec<VersionVec>,
}

impl Execution {
    pub fn new(num_threads: usize) -> Self {
        Self {
            threads: (0..num_threads).map(|i| Thread::new(i, num_threads)).collect(),
            objects: HashMap::new(),
            active_thread: 0,
            lock_release_vv: HashMap::new(),
            aborted: false,
            truncated: false,
            schedule_trace: Vec::new(),
            step_dpor_vv: Vec::new(),
            step_io_vv: Vec::new(),
        }
    }

    pub fn finish_thread(&mut self, thread_id: usize) {
        self.threads[thread_id].finished = true;
    }

    pub fn block_thread(&mut self, thread_id: usize) {
        self.threads[thread_id].blocked = true;
        self.threads[thread_id].was_blocked = true;
    }

    pub fn unblock_thread(&mut self, thread_id: usize) {
        self.threads[thread_id].blocked = false;
    }

    pub fn runnable_threads(&self) -> Vec<usize> {
        self.threads.iter().filter(|t| t.is_runnable()).map(|t| t.id).collect()
    }
}

/// A lock release event recorded during execution for deferred backtracking.
#[derive(Clone, Debug)]
struct DeferredLockRelease {
    thread_id: usize,
    path_id: usize,
    lock_id: u64,
}

/// A lock acquire event recorded during execution for deferred backtracking.
#[derive(Clone, Debug)]
struct DeferredLockAcquire {
    thread_id: usize,
    path_id: usize,
    lock_id: u64,
}

/// A non-blocking acquire attempt (trylock) recorded during execution.
///
/// Used by `process_deferred_lock_releases` to insert backtracks at the
/// release position of the same lock: reversing (release, attempt) lets the
/// attempting thread run while the lock is still held, so its trylock FAILS
/// and the failure branch (e.g. "assume the holder will drain the queue")
/// gets explored.  Without this, lost-wakeup races behind
/// `acquire(blocking=False)` are invisible to DPOR.
#[derive(Clone, Debug)]
struct DeferredLockAttempt {
    thread_id: usize,
    path_id: usize,
    lock_id: u64,
    acquired: bool,
}

/// The main DPOR engine.
///
/// Uses deferred race detection (Algorithm 2 style, JACM'17 p.24 lines 1-6):
/// races are collected during execution as `PendingRace` entries and processed
/// at maximal executions (in `advance()`), where the full trace is available
/// for computing `notdep` sequences.
pub struct DporEngine {
    pub path: Path,
    num_threads: usize,
    max_executions: Option<u64>,
    executions_completed: u64,
    max_branches: usize,
    /// Races detected during the current execution, deferred for processing.
    /// Paper ref: Algorithm 2 lines 1-6 (JACM'17 p.24) — races are collected
    /// during execution and processed at maximal executions where the full
    /// trace is available for computing notdep sequences.
    pending_races: Vec<PendingRace>,
    /// Lock releases collected during the current execution.
    /// Processed in `next_execution()` for inter-critical-section backtracking.
    deferred_lock_releases: Vec<DeferredLockRelease>,
    /// Lock acquires collected during the current execution.
    /// Used to determine whether a release should trigger backtracking.
    deferred_lock_acquires: Vec<DeferredLockAcquire>,
    /// Non-blocking acquire attempts collected during the current execution.
    /// Used by release backtracking to explore trylock-failure branches.
    deferred_lock_attempts: Vec<DeferredLockAttempt>,
    /// Resource group mapping: object_id → group_id.
    ///
    /// Objects in the same resource group (e.g., same SQL table) are related;
    /// objects in different groups are independent. When races are detected on
    /// objects with resource groups, inline wakeup insertion is skipped in
    /// favor of deferred notdep processing. This prevents backtrack explosion
    /// from intermediate operations on unrelated tables (Defect #15).
    resource_groups: HashMap<ObjectId, u64>,
    /// One-shot preference for the next newly-created scheduling branch.
    preferred_thread: Option<usize>,
}

impl DporEngine {
    /// XOR mask to derive virtual object IDs for lock acquire conflict tracking.
    const LOCK_OBJECT_XOR: u64 = 0x4C4F_434B_4C4F_434B; // "LOCKLOCK"

    pub fn new(
        num_threads: usize,
        preemption_bound: Option<u32>,
        max_branches: usize,
        max_executions: Option<u64>,
        search_strategy: SearchStrategy,
    ) -> Self {
        Self {
            path: Path::new(preemption_bound, search_strategy),
            num_threads,
            max_executions,
            executions_completed: 0,
            max_branches,
            pending_races: Vec::new(),
            deferred_lock_releases: Vec::new(),
            deferred_lock_acquires: Vec::new(),
            deferred_lock_attempts: Vec::new(),
            resource_groups: HashMap::new(),
            preferred_thread: None,
        }
    }

    pub fn begin_execution(&self) -> Execution {
        Execution::new(self.num_threads)
    }

    pub fn schedule(&mut self, execution: &mut Execution) -> Option<usize> {
        let runnable = execution.runnable_threads();
        if runnable.is_empty() {
            execution.aborted = true;
            return None;
        }
        if self.path.current_position() >= self.max_branches {
            execution.aborted = true;
            execution.truncated = true;
            return None;
        }
        let preferred = self.preferred_thread;
        let replaying = self.path.current_position() < self.path.depth();
        let Some(chosen) = self.path.schedule_preferred(&runnable, execution.active_thread, self.num_threads, preferred) else {
            execution.aborted = true;
            return None;
        };
        if !replaying && preferred == Some(chosen) {
            self.preferred_thread = None;
        }
        execution.threads[chosen].dpor_vv.increment(chosen);
        execution.threads[chosen].io_vv.increment(chosen);
        execution.active_thread = chosen;
        execution.schedule_trace.push(chosen);
        let pid = self.path.current_position() - 1;
        if execution.step_dpor_vv.len() <= pid {
            execution.step_dpor_vv.resize(pid + 1, VersionVec::new(self.num_threads));
            execution.step_io_vv.resize(pid + 1, VersionVec::new(self.num_threads));
        }
        execution.step_dpor_vv[pid] = execution.threads[chosen].dpor_vv.clone();
        execution.step_io_vv[pid] = execution.threads[chosen].io_vv.clone();
        Some(chosen)
    }

    /// Roll back a just-scheduled no-op transition (e.g. a clock actor step
    /// that did not fire) from both `execution` and `self.path` so trace indices,
    /// vector clocks, and `max_branches` remain exact.
    pub fn discard_last_schedule_step(&mut self, execution: &mut Execution, thread_id: usize) {
        if execution.schedule_trace.last() != Some(&thread_id) {
            return;
        }
        if self.path.discard_last_step(thread_id) {
            execution.schedule_trace.pop();
            execution.step_dpor_vv.pop();
            execution.step_io_vv.pop();
            let cur_dpor = execution.threads[thread_id].dpor_vv.get(thread_id);
            execution.threads[thread_id]
                .dpor_vv
                .set(thread_id, cur_dpor.saturating_sub(1));
            let cur_io = execution.threads[thread_id].io_vv.get(thread_id);
            execution.threads[thread_id]
                .io_vv
                .set(thread_id, cur_io.saturating_sub(1));
            execution.active_thread = execution.schedule_trace.last().copied().unwrap_or(0);
        } else {
            execution.schedule_trace.pop();
        }
    }

    pub fn prefer_next_thread(&mut self, thread_id: usize) {
        self.preferred_thread = Some(thread_id);
    }

    /// Shared implementation for all access-recording entry points.
    #[allow(clippy::too_many_arguments)]
    fn record_access_impl(
        &mut self,
        execution: &mut Execution,
        thread_id: usize,
        object_id: ObjectId,
        kind: AccessKind,
        current_path_id: usize,
        use_io_vv: bool,
        span_recording: bool,
        check_resource_group: bool,
        is_attribute_race: bool,
    ) {
        let current_vv = if self.path.branch_active_thread(current_path_id) == Some(thread_id)
            && current_path_id < execution.step_dpor_vv.len()
        {
            if use_io_vv {
                execution.step_io_vv[current_path_id].clone()
            } else {
                execution.step_dpor_vv[current_path_id].clone()
            }
        } else if use_io_vv {
            execution.threads[thread_id].io_vv.clone()
        } else {
            execution.threads[thread_id].dpor_vv.clone()
        };

        let object_state = execution.objects.entry(object_id).or_default();
        let has_group = check_resource_group && self.has_resource_group(object_id);
        let path = &self.path;
        let resource_groups = &self.resource_groups;
        let pending_races = &mut self.pending_races;

        object_state.for_each_dependent_access(kind, thread_id, |prev_access| {
            let (earlier_pid, later_pid, later_thread, is_concurrent) =
                if prev_access.path_id <= current_path_id {
                    (
                        prev_access.path_id,
                        current_path_id,
                        thread_id,
                        !prev_access.happens_before(&current_vv),
                    )
                } else {
                    // Delayed pinned report arrived after a physically later access:
                    // normalize direction so `prev_path_id < current_path_id`.
                    (
                        current_path_id,
                        prev_access.path_id,
                        prev_access.thread_id,
                        !current_vv.partial_le(&prev_access.dpor_vv),
                    )
                };
            if is_concurrent {
                let skip_inline = has_group
                    && path.has_cross_group_intermediates(
                        earlier_pid,
                        later_pid,
                        resource_groups,
                    );
                pending_races.push(PendingRace {
                    prev_path_id: earlier_pid,
                    current_path_id: later_pid,
                    thread_id: later_thread,
                    race_object: Some(object_id),
                    inline_skipped: skip_inline,
                    is_attribute_race: is_attribute_race || prev_access.is_attribute,
                });
            }
        });

        let access = Access::with_attribute(current_path_id, current_vv, thread_id, is_attribute_race);
        if span_recording {
            object_state.record_access_span(access, kind);
        } else {
            object_state.record_access(access, kind);
        }

        // Record access for sleep set independence checks.
        self.path.record_access(current_path_id, object_id, kind);
    }

    /// Report a shared memory access and detect races.
    ///
    /// Collect races as accesses arrive. Backtracking runs in `advance()` on
    /// the completed trace so late access and synchronization reports are visible.
    pub fn process_access(
        &mut self,
        execution: &mut Execution,
        thread_id: usize,
        object_id: ObjectId,
        kind: AccessKind,
    ) {
        let current_path_id = self.path.current_position().saturating_sub(1);
        self.process_access_at(execution, thread_id, object_id, kind, current_path_id);
    }

    /// Like [`process_access`] but attributes the access to an explicit
    /// scheduling step. Async DPOR schedules the next task before the current
    /// await-delimited segment executes, so using the live path position would
    /// attach the segment's accesses to the following scheduling choice.
    pub fn process_access_at(
        &mut self,
        execution: &mut Execution,
        thread_id: usize,
        object_id: ObjectId,
        kind: AccessKind,
        current_path_id: usize,
    ) {
        self.record_access_impl(
            execution,
            thread_id,
            object_id,
            kind,
            current_path_id,
            false,
            false,
            false,
            true,
        );
    }

    /// Like [`process_access`] but uses span recording semantics (keeps the
    /// earliest *and* latest access per thread rather than only the latest).
    /// Uses the regular `dpor_vv` for happens-before computation, so
    /// lock-based synchronization is still respected.
    pub fn process_first_access(
        &mut self,
        execution: &mut Execution,
        thread_id: usize,
        object_id: ObjectId,
        kind: AccessKind,
    ) {
        let current_path_id = self.path.current_position().saturating_sub(1);
        self.process_first_access_at(execution, thread_id, object_id, kind, current_path_id);
    }

    /// Like [`process_first_access`] but attributes the access to an explicit
    /// scheduling step.
    pub fn process_first_access_at(
        &mut self,
        execution: &mut Execution,
        thread_id: usize,
        object_id: ObjectId,
        kind: AccessKind,
        current_path_id: usize,
    ) {
        self.record_access_impl(
            execution,
            thread_id,
            object_id,
            kind,
            current_path_id,
            false,
            true,
            false,
            false,
        );
    }

    /// Like [`process_access`] but uses `dpor_vv` (lock-aware) with
    /// `record_access_span` recording semantics. Intended for I/O operations
    /// that go through Python-level code (Redis, SQL) where Python locks are
    /// tracked by `report_sync` and should be respected.
    pub fn process_synced_io_access(
        &mut self,
        execution: &mut Execution,
        thread_id: usize,
        object_id: ObjectId,
        kind: AccessKind,
    ) {
        let current_path_id = self.path.current_position().saturating_sub(1);
        self.process_synced_io_access_at(execution, thread_id, object_id, kind, current_path_id);
    }

    /// Like [`process_synced_io_access`] but pins attribution to `current_path_id`.
    pub fn process_synced_io_access_at(
        &mut self,
        execution: &mut Execution,
        thread_id: usize,
        object_id: ObjectId,
        kind: AccessKind,
        current_path_id: usize,
    ) {
        self.record_access_impl(
            execution,
            thread_id,
            object_id,
            kind,
            current_path_id,
            false,
            true,
            true,
            false,
        );
    }

    /// Like [`process_access`] but uses the thread's `io_vv` instead of
    /// `dpor_vv`. Because `io_vv` does not include lock-based happens-before
    /// edges, I/O accesses from different threads always appear potentially
    /// concurrent — even when they occur inside separate lock acquisitions.
    pub fn process_io_access(
        &mut self,
        execution: &mut Execution,
        thread_id: usize,
        object_id: ObjectId,
        kind: AccessKind,
    ) {
        let current_path_id = self.path.current_position().saturating_sub(1);
        self.process_io_access_at(execution, thread_id, object_id, kind, current_path_id);
    }

    /// Like [`process_io_access`] but uses a specific `path_id`.
    pub fn process_io_access_at(
        &mut self,
        execution: &mut Execution,
        thread_id: usize,
        object_id: ObjectId,
        kind: AccessKind,
        current_path_id: usize,
    ) {
        self.record_access_impl(
            execution,
            thread_id,
            object_id,
            kind,
            current_path_id,
            true,
            true,
            false,
            false,
        );
    }

    /// Process a synchronization event (lock acquire/release, thread spawn/join)
    /// with an optional explicit `path_id` for lock events.
    ///
    /// Updates vector clocks to establish happens-before edges (JACM'17 Def 3.2).
    /// Lock acquire/release create edges via vector clock joins; thread spawn/join
    /// establish causal ordering between parent and child.
    ///
    /// The `path_id` parameter pins lock-related I/O accesses to the scheduling
    /// step the reporting thread is executing when the event happens. When
    /// `path_id` is `None`, the current `path.current_position().saturating_sub(1)`
    /// is used.
    pub fn process_sync(
        &mut self,
        execution: &mut Execution,
        thread_id: usize,
        event: SyncEvent,
        path_id: Option<usize>,
    ) {
        let pid = path_id.unwrap_or_else(|| self.path.current_position().saturating_sub(1));
        match event {
            SyncEvent::LockAcquire { .. }
            | SyncEvent::LockAttempt { .. }
            | SyncEvent::LockRelease { .. } => self.path.mark_lock_synchronization(pid),
            SyncEvent::ThreadJoin { .. } | SyncEvent::ThreadSpawn { .. } => {
                self.path.mark_synchronization(pid);
            }
        }
        match event {
            SyncEvent::LockAcquire { lock_id } => {
                if let Some(release_vv) = execution.lock_release_vv.get(&lock_id).cloned() {
                    execution.threads[thread_id].dpor_vv.join(&release_vv);
                    // Propagate the acquired happens-before edge to `pid` and any
                    // already pre-scheduled later steps of `thread_id` (e.g. from
                    // `before_sync_retry` committing the next step before acquire).
                    for p in pid..execution.step_dpor_vv.len() {
                        if self.path.branch_active_thread(p) == Some(thread_id) {
                            execution.step_dpor_vv[p].join(&release_vv);
                        }
                    }
                }
                let lock_obj_id = lock_id ^ Self::LOCK_OBJECT_XOR;
                self.process_io_access_at(execution, thread_id, lock_obj_id, AccessKind::Write, pid);
                // Record for deferred lock release backtracking.
                self.deferred_lock_acquires.push(DeferredLockAcquire {
                    thread_id,
                    path_id: pid,
                    lock_id,
                });
            }
            SyncEvent::LockAttempt { lock_id, acquired } => {
                let lock_obj_id = lock_id ^ Self::LOCK_OBJECT_XOR;
                if !acquired {
                    self.process_io_access_at(execution, thread_id, lock_obj_id, AccessKind::Write, pid);
                } else {
                    self.path.record_access(pid, lock_obj_id, AccessKind::Write);
                }
                self.deferred_lock_attempts.push(DeferredLockAttempt {
                    thread_id,
                    path_id: pid,
                    lock_id,
                    acquired,
                });
            }
            SyncEvent::LockRelease { lock_id } => {
                let lock_obj_id = lock_id ^ Self::LOCK_OBJECT_XOR;
                self.path.record_access(pid, lock_obj_id, AccessKind::Write);
                let vv = execution.threads[thread_id].dpor_vv.clone();
                execution.lock_release_vv.insert(lock_id, vv);
                // Publish the pre-release clock, then advance the releaser's
                // local epoch so post-release accesses remain concurrent with
                // the acquirer's post-wake accesses.
                execution.threads[thread_id].dpor_vv.increment(thread_id);
                let post_epoch = execution.threads[thread_id].dpor_vv.get(thread_id);
                for p in pid..execution.step_dpor_vv.len() {
                    if self.path.branch_active_thread(p) == Some(thread_id)
                        && execution.step_dpor_vv[p].get(thread_id) < post_epoch
                    {
                        execution.step_dpor_vv[p].set(thread_id, post_epoch);
                    }
                }
                self.deferred_lock_releases.push(DeferredLockRelease {
                    thread_id,
                    path_id: pid,
                    lock_id,
                });
            }
            SyncEvent::ThreadJoin { joined_thread } => {
                let joined_dpor_vv = execution.threads[joined_thread].dpor_vv.clone();
                let joined_io_vv = execution.threads[joined_thread].io_vv.clone();
                execution.threads[thread_id].dpor_vv.join(&joined_dpor_vv);
                execution.threads[thread_id].io_vv.join(&joined_io_vv);
                for p in pid..execution.step_dpor_vv.len() {
                    if self.path.branch_active_thread(p) == Some(thread_id) {
                        execution.step_dpor_vv[p].join(&joined_dpor_vv);
                        execution.step_io_vv[p].join(&joined_io_vv);
                    }
                }
            }
            SyncEvent::ThreadSpawn { child_thread } => {
                let parent_dpor_vv = execution.threads[thread_id].dpor_vv.clone();
                let parent_io_vv = execution.threads[thread_id].io_vv.clone();
                execution.threads[child_thread].dpor_vv.join(&parent_dpor_vv);
                execution.threads[child_thread].io_vv.join(&parent_io_vv);
                // Advance the parent's clocks after publishing the pre-spawn
                // prefix so post-spawn parent accesses remain concurrent with
                // the child thread.
                execution.threads[thread_id].dpor_vv.increment(thread_id);
                execution.threads[thread_id].io_vv.increment(thread_id);
                let post_dpor = execution.threads[thread_id].dpor_vv.get(thread_id);
                let post_io = execution.threads[thread_id].io_vv.get(thread_id);
                for p in pid..execution.step_dpor_vv.len() {
                    match self.path.branch_active_thread(p) {
                        Some(t) if t == child_thread => {
                            execution.step_dpor_vv[p].join(&parent_dpor_vv);
                            execution.step_io_vv[p].join(&parent_io_vv);
                        }
                        Some(t) if t == thread_id => {
                            if execution.step_dpor_vv[p].get(thread_id) < post_dpor {
                                execution.step_dpor_vv[p].set(thread_id, post_dpor);
                            }
                            if execution.step_io_vv[p].get(thread_id) < post_io {
                                execution.step_io_vv[p].set(thread_id, post_io);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    /// Use a completed run to validate the cached footprints of sleeping actors.
    pub fn next_execution_after(&mut self, execution: &Execution) -> bool {
        self.advance(Some(execution))
    }

    fn advance(&mut self, execution: Option<&Execution>) -> bool {
        self.preferred_thread = None;
        self.executions_completed += 1;
        if let Some(max) = self.max_executions {
            if self.executions_completed >= max {
                self.pending_races.clear();
                self.deferred_lock_releases.clear();
                self.deferred_lock_acquires.clear();
                self.deferred_lock_attempts.clear();
                return false;
            }
        }
        // Process deferred races: compute notdep sequences and insert into
        // wakeup trees. This must happen before step() so that the wakeup
        // trees are populated with the correct sequences.
        let races = std::mem::take(&mut self.pending_races);
        for race in &races {
            if !race.inline_skipped {
                self.path.insert_race_wakeup(
                    race.prev_path_id, race.current_path_id, race.thread_id
                );
            }
        }
        self.path.process_deferred_races(&races);

        self.process_deferred_lock_releases();

        self.path.previous_trace_status = (0..self.num_threads).map(|tid| {
            match execution.and_then(|run| run.threads.get(tid)) {
                Some(thread) if thread.finished && thread.was_blocked => TraceStatus::Contended,
                Some(thread) if thread.finished => TraceStatus::Complete,
                _ => TraceStatus::Incomplete,
            }
        }).collect();
        self.path.step()
    }

    /// Process deferred lock releases for inter-critical-section backtracking.
    ///
    /// For each lock release by thread T, check if T later acquired any lock
    /// in this execution. If so, insert backtrack opportunities at the release
    /// position for all other runnable threads, enabling exploration of
    /// interleavings between T's critical sections.
    fn process_deferred_lock_releases(&mut self) {
        let releases = std::mem::take(&mut self.deferred_lock_releases);
        let acquires = std::mem::take(&mut self.deferred_lock_acquires);
        let attempts = std::mem::take(&mut self.deferred_lock_attempts);

        // Track which threads actually touched each lock in this execution so
        // private locks (used by a single thread) do not trigger combinatorial
        // inter-critical-section wakeups for unrelated threads.
        let mut threads_by_lock: HashMap<u64, HashSet<usize>> = HashMap::new();
        let mut acquires_by_thread: Vec<Vec<(usize, u64)>> = vec![Vec::new(); self.num_threads];
        for acq in &acquires {
            threads_by_lock.entry(acq.lock_id).or_default().insert(acq.thread_id);
            if let Some(list) = acquires_by_thread.get_mut(acq.thread_id) {
                list.push((acq.path_id, acq.lock_id));
            }
        }
        for rel in &releases {
            threads_by_lock.entry(rel.lock_id).or_default().insert(rel.thread_id);
        }
        for attempt in &attempts {
            threads_by_lock.entry(attempt.lock_id).or_default().insert(attempt.thread_id);
        }

        // Index attempts by lock_id (preserving execution order) to avoid
        // O(releases * attempts) scanning.
        let mut attempts_by_lock: HashMap<u64, Vec<&DeferredLockAttempt>> = HashMap::new();
        for attempt in &attempts {
            attempts_by_lock.entry(attempt.lock_id).or_default().push(attempt);
        }

        for release in &releases {
            let later_acquires = acquires_by_thread
                .get(release.thread_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let next_acq_pid = later_acquires
                .iter()
                .filter(|&&(pid, _)| pid > release.path_id)
                .map(|&(pid, _)| pid)
                .min();
            if let Some(next_acq_pid) = next_acq_pid {
                // Advance past uninterrupted pure steps of `release.thread_id`
                // between `release.path_id + 1` and `next_acq_pid` so the
                // inter-critical-section wakeup lands at `next_acq_pid` (or the
                // first intervening sync/other-thread step) and deduplicates
                // with `next_acq_pid`'s LockAcquire wakeup instead of spawning
                // redundant branches on intervening private opcodes.
                let mut pid = release.path_id + 1;
                while pid < next_acq_pid
                    && self.path.branch_is_pure_thread_step(pid, release.thread_id)
                {
                    pid += 1;
                }
                let mut wake_threads: HashSet<usize> = HashSet::new();
                if let Some(users) = threads_by_lock.get(&release.lock_id) {
                    for &tid in users {
                        if tid != release.thread_id {
                            wake_threads.insert(tid);
                        }
                    }
                }
                for &(acq_pid, acq_lock) in later_acquires {
                    if acq_pid > release.path_id {
                        if let Some(users) = threads_by_lock.get(&acq_lock) {
                            for &tid in users {
                                if tid != release.thread_id {
                                    wake_threads.insert(tid);
                                }
                            }
                        }
                    }
                }
                let mut sorted_wakes: Vec<usize> = wake_threads.into_iter().collect();
                sorted_wakes.sort_unstable();
                for tid in sorted_wakes {
                    self.path.insert_wakeup(pid, tid);
                }
            }

            if let Some(lock_attempts) = attempts_by_lock.get(&release.lock_id) {
                for attempt in lock_attempts {
                    if attempt.thread_id != release.thread_id {
                        if attempt.path_id > release.path_id {
                            self.path.insert_reversal_wakeup(
                                release.path_id,
                                attempt.path_id,
                                attempt.thread_id,
                            );
                        } else if !attempt.acquired {
                            self.path.insert_reversal_wakeup(
                                attempt.path_id,
                                release.path_id,
                                release.thread_id,
                            );
                        }
                    }
                }
            }
        }
    }

    pub fn executions_completed(&self) -> u64 {
        self.executions_completed
    }

    pub fn tree_depth(&self) -> usize {
        self.path.depth()
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Return a snapshot of the pending races detected during the current execution.
    /// Call before `next_execution()` which consumes them.
    pub fn pending_races(&self) -> &[PendingRace] {
        &self.pending_races
    }

    /// Register that `object_id` belongs to resource group `group_id`.
    ///
    /// Objects in the same resource group (e.g., SQL resources from the same
    /// table) are related; objects in different groups are independent. When
    /// a race is detected on an object with a resource group, inline wakeup
    /// insertion is skipped in favor of deferred notdep processing. This
    /// prevents backtrack explosion from intermediate operations on unrelated
    /// tables (Defect #15: Operation Coalescing for Unrelated Tables).
    pub fn register_resource_group(&mut self, object_id: ObjectId, group_id: u64) {
        self.resource_groups.insert(object_id, group_id);
    }

    /// Check if an object has a registered resource group.
    fn has_resource_group(&self, object_id: ObjectId) -> bool {
        self.resource_groups.contains_key(&object_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_preferred_thread_survives_replayed_prefix() {
        let mut engine = DporEngine::new(3, None, 100, None, SearchStrategy::Dfs);
        let mut first = engine.begin_execution();

        assert_eq!(engine.schedule(&mut first), Some(0));
        engine.process_access(&mut first, 0, 123, AccessKind::Write);
        first.block_thread(0);
        assert_eq!(engine.schedule(&mut first), Some(1));
        engine.process_access(&mut first, 1, 123, AccessKind::Write);

        assert!(engine.next_execution_after(&first));
        let mut replay = engine.begin_execution();
        engine.prefer_next_thread(2);

        assert_eq!(engine.schedule(&mut replay), Some(1), "the retained prefix remains authoritative");
        assert_eq!(
            engine.schedule(&mut replay),
            Some(2),
            "the preference must apply at the first newly-created scheduling point"
        );
    }

    #[test]
    fn test_two_threads_no_conflict() {
        let mut engine = DporEngine::new(2, None, 1000, None, SearchStrategy::Dfs);
        let mut execution = engine.begin_execution();

        let t0 = engine.schedule(&mut execution).unwrap();
        assert_eq!(t0, 0);
        engine.process_access(&mut execution, 0, 1, AccessKind::Write);
        execution.finish_thread(0);

        let t1 = engine.schedule(&mut execution).unwrap();
        assert_eq!(t1, 1);
        engine.process_access(&mut execution, 1, 2, AccessKind::Write);
        execution.finish_thread(1);

        assert!(!engine.next_execution_after(&execution));
        assert_eq!(engine.executions_completed(), 1);
    }

    /// Explore programs in which each thread performs one memory access.
    /// An unfinished execution must fail the test, not count as a trace.
    fn single_access_trace_count(accesses: &[(ObjectId, AccessKind)]) -> u64 {
        let mut engine = DporEngine::new(accesses.len(), None, 100_000, None, SearchStrategy::Dfs);
        loop {
            let mut execution = engine.begin_execution();
            for _ in accesses {
                let chosen = engine.schedule(&mut execution).expect("unfinished program");
                let (object, kind) = accesses[chosen];
                engine.process_access(&mut execution, chosen, object, kind);
                execution.finish_thread(chosen);
            }
            assert!(execution.runnable_threads().is_empty());
            if !engine.next_execution_after(&execution) {
                return engine.executions_completed();
            }
        }
    }

    #[test]
    fn test_single_access_trace_counts() {
        use AccessKind::{Read as R, Write as W};
        type TraceCountCase<'a> = (&'a str, &'a [(ObjectId, AccessKind)], u64);
        let cases: &[TraceCountCase<'_>] = &[
            ("independent writes", &[(0, W), (1, W)], 1),
            ("independent reads", &[(1, R), (1, R)], 1),
            ("two writers", &[(1, W), (1, W)], 2),
            ("three writers", &[(1, W), (1, W), (1, W)], 6),
            ("four writers", &[(1, W), (1, W), (1, W), (1, W)], 24),
            // Each subset of readers before the writer defines a distinct trace.
            // Both initial writer positions guard against losing earlier readers.
            ("readers then writer", &[(1, R), (1, R), (1, W)], 4),
            ("writer then readers", &[(1, W), (1, R), (1, R)], 4),
            ("four readers", &[(1, W), (1, R), (1, R), (1, R), (1, R)], 16),
            ("independent pairs", &[(1, W), (1, W), (2, W), (2, W)], 4),
        ];
        for &(name, accesses, expected) in cases {
            assert_eq!(single_access_trace_count(accesses), expected, "{name}");
        }
    }

    #[test]
    fn test_independent_intermediate_trace_bound() {
        use AccessKind::Write;
        // Two trace classes; hybrid inline/deferred wakeups may revisit one
        // via an independent intermediate. Preserve the existing bounded claim.
        let count = single_access_trace_count(&[(1, Write), (2, Write), (1, Write)]);
        assert!((2..=4).contains(&count), "independent intermediate: {count}");
    }

    #[test]
    fn bounded_search_preserves_race_reversals() {
        use AccessKind::{Read, Write};
        let cases = [
            (1, [[(0, Write), (0, Write)], [(1, Read), (0, Read)], [(0, Read), (0, Read)]], [0, 2, 2, 0, 1, 1]),
            (2, [[(0, Write), (1, Read)], [(1, Write), (0, Read)], [(1, Read), (0, Read)]], [2, 1, 1, 0, 0, 2]),
        ];
        for (bound, ops, target) in cases {
            let mut engine = DporEngine::new(3, Some(bound), 100, None, SearchStrategy::Dfs);
            loop {
                let mut execution = engine.begin_execution();
                let mut pc = [0; 3];
                for _ in 0..6 {
                    let tid = engine.schedule(&mut execution).expect("unfinished program");
                    let (object, kind) = ops[tid][pc[tid]];
                    engine.process_access(&mut execution, tid, object, kind);
                    pc[tid] += 1;
                    if pc[tid] == ops[tid].len() {
                        execution.finish_thread(tid);
                    }
                }
                if execution.schedule_trace == target {
                    break;
                }
                assert!(engine.next_execution_after(&execution), "missing {target:?} with bound {bound}");
            }
        }
    }

    #[test]
    fn test_counter_lost_update() {
        #[derive(Clone, Debug)]
        struct State {
            counter: i64,
            local: [i64; 2],
        }

        let mut engine = DporEngine::new(2, None, 100_000, None, SearchStrategy::Dfs);
        let thread_ops = [
            [(0u64, AccessKind::Read), (0, AccessKind::Write)],
            [(0u64, AccessKind::Read), (0, AccessKind::Write)],
        ];
        let mut found_bug = false;

        loop {
            let mut execution = engine.begin_execution();
            let mut state = State { counter: 0, local: [0, 0] };
            let mut pcs = [0usize; 2];

            loop {
                for i in 0..2 {
                    if pcs[i] >= thread_ops[i].len() {
                        execution.finish_thread(i);
                    }
                }
                if execution.runnable_threads().is_empty() {
                    break;
                }
                let chosen = match engine.schedule(&mut execution) {
                    Some(t) => t,
                    None => break,
                };
                let pc = pcs[chosen];
                if pc >= thread_ops[chosen].len() {
                    break;
                }
                let (obj_id, kind) = thread_ops[chosen][pc];
                engine.process_access(&mut execution, chosen, obj_id, kind);

                // Apply the step
                match (chosen, pc) {
                    (0, 0) => state.local[0] = state.counter,
                    (0, 1) => state.counter = state.local[0] + 1,
                    (1, 0) => state.local[1] = state.counter,
                    (1, 1) => state.counter = state.local[1] + 1,
                    _ => unreachable!(),
                }
                pcs[chosen] += 1;
            }

            if state.counter != 2 {
                found_bug = true;
            }

            if !engine.next_execution_after(&execution) {
                break;
            }
        }

        assert!(found_bug);
    }

    #[test]
    fn test_post_release_access_races_with_post_acquire_access() {
        let mut engine = DporEngine::new(2, None, 1000, None, SearchStrategy::Dfs);
        let mut execution = engine.begin_execution();
        const LOCK: u64 = 10;
        const OBJECT: u64 = 20;

        assert_eq!(engine.schedule(&mut execution), Some(0));
        engine.process_sync(&mut execution, 0, SyncEvent::LockRelease { lock_id: LOCK }, None);
        engine.process_access(&mut execution, 0, OBJECT, AccessKind::Write);
        execution.finish_thread(0);

        assert_eq!(engine.schedule(&mut execution), Some(1));
        engine.process_sync(&mut execution, 1, SyncEvent::LockAcquire { lock_id: LOCK }, None);
        engine.process_access(&mut execution, 1, OBJECT, AccessKind::Write);

        assert_eq!(engine.pending_races.len(), 1, "post-release work must not be inherited by the acquirer");
    }

    #[test]
    fn test_pre_release_access_remains_ordered_before_post_acquire_access() {
        let mut engine = DporEngine::new(2, None, 1000, None, SearchStrategy::Dfs);
        let mut execution = engine.begin_execution();
        const LOCK: u64 = 10;
        const OBJECT: u64 = 20;

        assert_eq!(engine.schedule(&mut execution), Some(0));
        engine.process_access(&mut execution, 0, OBJECT, AccessKind::Write);
        engine.process_sync(&mut execution, 0, SyncEvent::LockRelease { lock_id: LOCK }, None);
        execution.finish_thread(0);

        assert_eq!(engine.schedule(&mut execution), Some(1));
        engine.process_sync(&mut execution, 1, SyncEvent::LockAcquire { lock_id: LOCK }, None);
        engine.process_access(&mut execution, 1, OBJECT, AccessKind::Read);

        assert!(engine.pending_races.is_empty(), "the release/acquire edge must still order the published prefix");
    }

    /// Model of the multi-lock race (defect #11):
    ///
    /// Thread A: lock(cL), write(count), unlock(cL), lock(sL), write(sum), unlock(sL)
    /// Thread B: lock(cL), read(count), unlock(cL), lock(sL), read(sum), unlock(sL)
    ///
    /// The bug: B can interleave between A's two critical sections, seeing
    /// count=1 but sum=0.  DPOR must explore the ordering where A goes first
    /// on count_lock but B goes first on sum_lock.
    #[test]
    fn test_multi_lock_race_detected() {
        let mut engine = DporEngine::new(2, None, 100_000, None, SearchStrategy::Dfs);

        // Object IDs
        const COUNT: u64 = 1;
        const SUM: u64 = 2;
        const CL: u64 = 100;  // count_lock
        const SL: u64 = 200;  // sum_lock

        // Thread operations: (object_id, access_kind, is_lock_acquire, is_lock_release, lock_id)
        // We model lock acquire/release as sync events + io accesses.
        #[derive(Clone)]
        enum Op {
            LockAcquire(u64),
            Access(u64, AccessKind),
            LockRelease(u64),
        }

        let thread_a = vec![
            Op::LockAcquire(CL),
            Op::Access(COUNT, AccessKind::Write),
            Op::LockRelease(CL),
            Op::LockAcquire(SL),
            Op::Access(SUM, AccessKind::Write),
            Op::LockRelease(SL),
        ];
        let thread_b = vec![
            Op::LockAcquire(CL),
            Op::Access(COUNT, AccessKind::Read),
            Op::LockRelease(CL),
            Op::LockAcquire(SL),
            Op::Access(SUM, AccessKind::Read),
            Op::LockRelease(SL),
        ];
        let thread_ops = [thread_a, thread_b];

        let mut found_bug = false;
        let mut exec_count = 0;

        loop {
            let mut execution = engine.begin_execution();
            let mut count = 0i64;
            let mut sum = 0i64;
            let mut observed_count: Option<i64> = None;
            let mut observed_sum: Option<i64> = None;
            let mut pcs = [0usize; 2];
            let mut locks_held: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();

            loop {
                // Mark finished threads
                for i in 0..2 {
                    if pcs[i] >= thread_ops[i].len() {
                        execution.finish_thread(i);
                    }
                }
                if execution.runnable_threads().is_empty() {
                    break;
                }
                let chosen = match engine.schedule(&mut execution) {
                    Some(t) => t,
                    None => break,
                };
                let pc = pcs[chosen];
                if pc >= thread_ops[chosen].len() {
                    break;
                }

                match &thread_ops[chosen][pc] {
                    Op::LockAcquire(lock_id) => {
                        if let Some(&holder) = locks_held.get(lock_id) {
                            if holder != chosen {
                                // Lock is held by other thread — block
                                execution.block_thread(chosen);
                                continue; // don't advance PC
                            }
                        }
                        locks_held.insert(*lock_id, chosen);
                        engine.process_sync(
                            &mut execution, chosen,
                            SyncEvent::LockAcquire { lock_id: *lock_id },
                            None,
                        );
                    }
                    Op::Access(obj_id, kind) => {
                        engine.process_access(&mut execution, chosen, *obj_id, *kind);
                        // Apply state changes
                        match (chosen, *obj_id, *kind) {
                            (0, 1, AccessKind::Write) => count = 1,
                            (0, 2, AccessKind::Write) => sum = 10,
                            (1, 1, AccessKind::Read) => observed_count = Some(count),
                            (1, 2, AccessKind::Read) => observed_sum = Some(sum),
                            _ => {}
                        }
                    }
                    Op::LockRelease(lock_id) => {
                        locks_held.remove(lock_id);
                        engine.process_sync(
                            &mut execution, chosen,
                            SyncEvent::LockRelease { lock_id: *lock_id },
                            None,
                        );
                        for (tid, &pc_val) in pcs.iter().enumerate() {
                            if tid != chosen
                                && execution.threads[tid].blocked
                                && pc_val < thread_ops[tid].len()
                            {
                                if let Op::LockAcquire(lid) = &thread_ops[tid][pc_val] {
                                    if lid == lock_id {
                                        execution.unblock_thread(tid);
                                    }
                                }
                            }
                        }
                    }
                }
                pcs[chosen] += 1;
            }

            // Check invariant: if B observed count, it should be consistent
            if let (Some(c), Some(s)) = (observed_count, observed_sum) {
                if c > 0 && s != c * 10 {
                    found_bug = true;
                }
            }

            exec_count += 1;
            if !engine.next_execution_after(&execution) {
                break;
            }
        }

        assert!(
            found_bug,
            "DPOR should detect the multi-lock race (count=1, sum=0 interleaving). \
             Explored {exec_count} executions without finding it."
        );
    }

    /// Model of dining philosophers (simplified):
    /// 2 threads, each locks two resources in opposite order.
    /// Thread 0: write(A), write(B)
    /// Thread 1: write(B), write(A)
    /// Should find all interleavings including the deadlock-prone one.
    #[test]
    fn test_two_philosophers_all_orderings() {
        let mut engine = DporEngine::new(2, None, 10000, None, SearchStrategy::Dfs);
        let thread_ops = [
            [(1u64, AccessKind::Write), (2, AccessKind::Write)],
            [(2u64, AccessKind::Write), (1, AccessKind::Write)],
        ];
        let mut exec_count = 0;

        loop {
            let mut execution = engine.begin_execution();
            let mut pcs = [0usize; 2];

            loop {
                for (i, &pc_val) in pcs.iter().enumerate() {
                    if pc_val >= thread_ops[i].len() {
                        execution.finish_thread(i);
                    }
                }
                if execution.runnable_threads().is_empty() {
                    break;
                }
                let chosen = match engine.schedule(&mut execution) {
                    Some(t) => t,
                    None => break,
                };
                let pc = pcs[chosen];
                if pc >= thread_ops[chosen].len() {
                    break;
                }
                let (obj_id, kind) = thread_ops[chosen][pc];
                engine.process_access(&mut execution, chosen, obj_id, kind);
                pcs[chosen] += 1;
            }

            exec_count += 1;
            if !engine.next_execution_after(&execution) {
                break;
            }
        }

        // Without sleep set propagation, classic DPOR explores 6 orderings.
        // With propagation, write(A)♦write(B) (different objects) allows
        // commuting across thread boundaries, reducing to 3 Mazurkiewicz
        // traces (the feasible orderings of A-writes and B-writes):
        //   1. T0A < T1A and T0B < T1B  →  [0,0,1,1]
        //   2. T0A < T1A and T1B < T0B  →  [0,1,1,0] ≡ [1,0,0,1] etc.
        //   3. T1A < T0A and T1B < T0B  →  [1,1,0,0]
        // (The 4th combination T1A<T0A, T0B<T1B creates a cycle and is infeasible.)
        assert!(
            exec_count >= 3,
            "expected at least 3 executions for 2-philosopher, got {exec_count}"
        );
    }

    /// Lastzero(3): models the lastzero benchmark from POPL'14 Fig.4 (p.11).
    ///
    /// Variables: array[0..3] = {0, 0, 0, 0}
    /// Thread 0: searches backward for the last zero:
    ///   for (i := 3; array[i] != 0; i--)
    /// Thread j (j ∈ 1..3): array[j] := array[j-1] + 1
    ///
    /// Thread 0 has data-dependent control flow: each read determines
    /// whether it continues the loop or stops. This creates races between
    /// thread 0's reads and the other threads' writes.
    ///
    /// The distinct traces depend on which array elements thread 0 sees
    /// as zero vs non-zero, which depends on interleaving with writers.
    ///
    /// Paper ref: POPL'14 Table 2 (p.11), Figure 4 (p.11).
    /// For lastzero(5): classic=241, source=79, optimal=64.
    /// lastzero(3) should be significantly smaller.
    ///
    /// This test verifies that DPOR explores a bounded number of traces
    /// for this data-dependent benchmark.
    #[test]
    fn test_lastzero_three() {
        let mut engine = DporEngine::new(4, None, 100_000, None, SearchStrategy::Dfs);
        let mut exec_count = 0;

        loop {
            let mut execution = engine.begin_execution();

            // Thread state: array[0..3], thread 0's loop variable i
            let mut array = [0i64; 4];
            let mut read_vals = [0i64; 4];
            let mut pcs = [0usize; 4]; // program counter per thread
            // Thread 0: reads array[3], array[2], array[1], array[0] in sequence
            //   (stops when it finds a zero)
            // Thread j (1..3): reads array[j-1] (pc=0), writes array[j] (pc=1)
            let mut thread0_i: usize = 3; // loop variable for thread 0
            let mut thread0_done = false;

            loop {
                // Mark finished threads
                for (j, &pc_val) in pcs.iter().enumerate().skip(1) {
                    if pc_val >= 2 {
                        execution.finish_thread(j);
                    }
                }
                if thread0_done {
                    execution.finish_thread(0);
                }
                if execution.runnable_threads().is_empty() {
                    break;
                }
                let chosen = match engine.schedule(&mut execution) {
                    Some(t) => t,
                    None => break,
                };

                if chosen == 0 {
                    // Thread 0: read array[thread0_i]
                    let obj_id = thread0_i as u64;
                    engine.process_access(&mut execution, 0, obj_id, AccessKind::Read);

                    if array[thread0_i] != 0 {
                        // Non-zero: continue loop (decrement i)
                        if thread0_i > 0 {
                            thread0_i -= 1;
                        } else {
                            thread0_done = true;
                        }
                    } else {
                        // Found zero: stop loop
                        thread0_done = true;
                    }
                } else {
                    // Thread j (1..3): two operations
                    let j = chosen;
                    match pcs[j] {
                        0 => {
                            // Read array[j-1]
                            let obj_id = (j - 1) as u64;
                            engine.process_access(&mut execution, j, obj_id, AccessKind::Read);
                            read_vals[j] = array[j - 1];
                            pcs[j] += 1;
                        }
                        1 => {
                            // Write array[j] := read_vals[j] + 1
                            let obj_id = j as u64;
                            engine.process_access(&mut execution, j, obj_id, AccessKind::Write);
                            array[j] = read_vals[j] + 1;
                            pcs[j] += 1;
                        }
                        _ => {}
                    }
                }
            }

            exec_count += 1;
            if !engine.next_execution_after(&execution) {
                break;
            }
        }

        // With trace caching + full sleep propagation, lastzero(3) explores ~43 traces.
        // Data-dependent control flow in thread 0 prevents full optimal reduction.
        // The union-based trace cache is conservative for data-dependent programs.
        assert!(
            exec_count <= 60,
            "lastzero(3) should explore at most 60 traces, got {exec_count}"
        );
    }

    /// Run the physical lock model until the requested outcome is observed.
    fn explore_lock_program(
        engine: &mut DporEngine,
        thread_ops: &[Vec<(&str, u64)>],
        matches: impl Fn(bool, &[(usize, u64)]) -> bool,
    ) -> (u64, bool) {
        let num_threads = thread_ops.len();
        let mut exec_count: u64 = 0;
        loop {
            let mut execution = engine.begin_execution();
            let mut acquisitions = Vec::new();
            let mut pcs = vec![0usize; num_threads];
            let mut locks_held: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
            loop {
                for i in 0..num_threads {
                    if pcs[i] >= thread_ops[i].len() {
                        execution.finish_thread(i);
                    }
                }
                if execution.runnable_threads().is_empty() {
                    break;
                }
                let Some(chosen) = engine.schedule(&mut execution) else { break };
                let pc = pcs[chosen];
                if pc >= thread_ops[chosen].len() {
                    break;
                }
                let (op_type, obj_id) = thread_ops[chosen][pc];
                match op_type {
                    "lock_acquire" => {
                        if let Some(&holder) = locks_held.get(&obj_id) {
                            if holder != chosen {
                                execution.block_thread(chosen);
                                continue;
                            }
                        }
                        acquisitions.push((chosen, obj_id));
                        locks_held.insert(obj_id, chosen);
                        engine.process_sync(&mut execution, chosen, SyncEvent::LockAcquire { lock_id: obj_id }, None);
                    }
                    "lock_release" => {
                        locks_held.remove(&obj_id);
                        engine.process_sync(&mut execution, chosen, SyncEvent::LockRelease { lock_id: obj_id }, None);
                        for tid in 0..num_threads {
                            if tid != chosen && execution.threads[tid].blocked && pcs[tid] < thread_ops[tid].len() {
                                let (t_op, t_id) = thread_ops[tid][pcs[tid]];
                                if t_op == "lock_acquire" && t_id == obj_id {
                                    execution.unblock_thread(tid);
                                }
                            }
                        }
                    }
                    "write" => engine.process_access(&mut execution, chosen, obj_id, AccessKind::Write),
                    _ => panic!("Unknown op: {op_type}"),
                }
                pcs[chosen] += 1;
            }
            exec_count += 1;
            let all_done = pcs.iter().enumerate().all(|(i, pc)| *pc >= thread_ops[i].len());
            if matches(!all_done, &acquisitions) {
                return (exec_count, true);
            }
            if !engine.next_execution_after(&execution) {
                return (exec_count, false);
            }
        }
    }

    #[test]
    fn wakeup_retains_continuation_across_lock_release() {
        let (acq, rel) = ("lock_acquire", "lock_release");
        let ops = [
            vec![(acq, 0), (acq, 1), (rel, 1), (rel, 0)],
            vec![(acq, 1), (acq, 0), (rel, 0), (rel, 1)],
            vec![(acq, 1), (rel, 1), (acq, 0), (rel, 0)],
        ];
        let mut engine = DporEngine::new(3, None, 100, None, SearchStrategy::Dfs);
        let (_, found) = explore_lock_program(&mut engine, &ops, |deadlock, acquisitions| {
            let order = |lock| acquisitions.iter().filter(|(_, id)| *id == lock)
                .map(|(thread, _)| *thread).collect::<Vec<_>>();
            !deadlock && order(0) == [1, 2, 0] && order(1) == [2, 1, 0]
        });
        assert!(found);
    }

    #[test]
    fn a_blocked_prefix_cannot_put_a_contender_to_sleep() {
        let (acq, rel) = ("lock_acquire", "lock_release");
        let ops = [
            vec![(acq, 0), (acq, 1), (rel, 1), (rel, 0)],
            vec![(acq, 0), (rel, 0)],
            vec![(acq, 1), (acq, 0), (rel, 0), (rel, 1)],
        ];
        let mut engine = DporEngine::new(3, None, 100, None, SearchStrategy::Dfs);
        let (_, found) = explore_lock_program(&mut engine, &ops, |deadlock, acquisitions| {
            !deadlock && acquisitions == [(2, 1), (2, 0), (1, 0), (0, 0), (0, 1)]
        });
        assert!(found, "a prior blocked attempt hid a legal acquisition order");
    }

    #[test]
    fn test_four_philosophers_lock_only() {
        // Pure lock-ordering deadlock: acquire left, acquire right, release right, release left
        let mut engine = DporEngine::new(4, Some(2), 100_000, Some(50000), SearchStrategy::Dfs);
        let num_philosophers = 4;

        let thread_ops: Vec<Vec<(&str, u64)>> = (0..num_philosophers)
            .map(|i| {
                let left = i as u64;
                let right = ((i + 1) % num_philosophers) as u64;
                vec![
                    ("lock_acquire", left),
                    ("lock_acquire", right),
                    ("lock_release", right),
                    ("lock_release", left),
                ]
            })
            .collect();

        let (exec_count, deadlock_found) = explore_lock_program(&mut engine, &thread_ops, |deadlock, _| deadlock);

        assert!(
            deadlock_found,
            "4-philosopher lock-only model should find a deadlock within {exec_count} executions"
        );
        assert!(
            exec_count <= 5000,
            "4-philosopher lock-only model should not explode: got {exec_count} executions"
        );
    }

    #[test]
    fn test_three_philosophers_with_write() {
        // Lock + shared write: acquire left, write shared, acquire right, release right, release left
        let mut engine = DporEngine::new(3, Some(2), 100_000, Some(50000), SearchStrategy::Dfs);
        let num_philosophers = 3;

        let thread_ops: Vec<Vec<(&str, u64)>> = (0..num_philosophers)
            .map(|i| {
                let left = i as u64;
                let right = ((i + 1) % num_philosophers) as u64;
                vec![
                    ("lock_acquire", left),
                    ("write", 100),
                    ("lock_acquire", right),
                    ("lock_release", right),
                    ("lock_release", left),
                ]
            })
            .collect();

        let (exec_count, deadlock_found) = explore_lock_program(&mut engine, &thread_ops, |deadlock, _| deadlock);

        assert!(
            deadlock_found,
            "3-philosopher+write model should find a deadlock within {exec_count} executions"
        );
    }

    /// Soundness regression (1.1): data-dependent branching across 3 siblings must
    /// not let a later sibling's `prev_thread_steps` overwrite `explored_accesses`
    /// and suppress a real conflict for a third sibling.
    #[test]
    fn test_data_dependent_sleep_propagation_does_not_miss_outcome() {
        const OBJ_A: u64 = 1;
        const OBJ_X: u64 = 2;
        const OBJ_B: u64 = 3;

        let mut engine = DporEngine::new(3, None, 100, None, SearchStrategy::Dfs);
        let mut saw_x_eq_1 = false;

        loop {
            let mut exec = engine.begin_execution();
            let mut pcs = [0usize; 3];
            let mut a = 0i32;
            let mut b = 0i32;
            let mut x = 0i32;

            while let Some(tid) = engine.schedule(&mut exec) {
                match (tid, pcs[tid]) {
                    (0, 0) => {
                        engine.process_access(&mut exec, 0, OBJ_B, AccessKind::Read);
                        if b == 0 {
                            engine.process_access(&mut exec, 0, OBJ_A, AccessKind::Read);
                            if a == 0 {
                                engine.process_access(&mut exec, 0, OBJ_X, AccessKind::Write);
                                x = 1;
                            }
                        }
                        pcs[0] = 1;
                        exec.finish_thread(0);
                    }
                    (1, 0) => {
                        engine.process_access(&mut exec, 1, OBJ_B, AccessKind::Write);
                        b = 1;
                        pcs[1] = 1;
                        exec.finish_thread(1);
                    }
                    (2, 0) => {
                        engine.process_access(&mut exec, 2, OBJ_X, AccessKind::Write);
                        x = 2;
                        pcs[2] = 1;
                    }
                    (2, 1) => {
                        engine.process_access(&mut exec, 2, OBJ_A, AccessKind::Write);
                        a = 2;
                        pcs[2] = 2;
                        exec.finish_thread(2);
                    }
                    _ => unreachable!(),
                }
            }

            if x == 1 {
                saw_x_eq_1 = true;
            }
            if !engine.next_execution_after(&exec) {
                break;
            }
        }

        assert!(
            saw_x_eq_1,
            "DPOR missed reachable outcome X == 1 (T2:W(X=2) -> T0:R(B==0,A==0),W(X=1) -> T2:W(A=2),T1:W(B=1))"
        );
    }

    /// Soundness regression (1.2a): `Read(X) -> LockRelease(L) -> Write(X)` within
    /// the same scheduling step must still race with another thread's `LockAcquire(L) -> Write(X)`.
    #[test]
    fn test_post_release_write_not_dominated_by_pre_release_read_same_path_id() {
        const OBJ_X: u64 = 10;
        const LOCK_L: u64 = 99;

        let mut engine = DporEngine::new(2, None, 100, None, SearchStrategy::Dfs);
        let mut exec = engine.begin_execution();

        // Step 0: T0 reads X, releases L, then writes X in the same path_id = 0
        assert_eq!(engine.schedule(&mut exec), Some(0));
        engine.process_access_at(&mut exec, 0, OBJ_X, AccessKind::Read, 0);
        engine.process_sync(&mut exec, 0, SyncEvent::LockRelease { lock_id: LOCK_L }, Some(0));
        engine.process_access_at(&mut exec, 0, OBJ_X, AccessKind::Write, 0);
        exec.finish_thread(0);

        // Step 1: T1 acquires L (joins pre-release VV) then writes X
        assert_eq!(engine.schedule(&mut exec), Some(1));
        engine.process_sync(&mut exec, 1, SyncEvent::LockAcquire { lock_id: LOCK_L }, Some(1));
        engine.process_access_at(&mut exec, 1, OBJ_X, AccessKind::Write, 1);
        exec.finish_thread(1);

        let x_races: Vec<_> = engine
            .pending_races()
            .iter()
            .filter(|r| r.race_object == Some(OBJ_X))
            .collect();
        assert!(
            !x_races.is_empty(),
            "post-release Write(X) at same path_id must race with post-acquire Write(X)"
        );
    }

    /// Soundness regression (1.2b): `Read(X) -> LockRelease(L) -> Read(X)` under
    /// span recording at the same `path_id` must retain the post-release VV so
    /// a subsequent `LockAcquire(L) -> Write(X)` detects the race.
    #[test]
    fn test_post_release_span_read_same_path_id_still_races() {
        const OBJ_X: u64 = 11;
        const LOCK_L: u64 = 100;

        let mut engine = DporEngine::new(2, None, 100, None, SearchStrategy::Dfs);
        let mut exec = engine.begin_execution();

        assert_eq!(engine.schedule(&mut exec), Some(0));
        engine.process_first_access_at(&mut exec, 0, OBJ_X, AccessKind::Read, 0);
        engine.process_sync(&mut exec, 0, SyncEvent::LockRelease { lock_id: LOCK_L }, Some(0));
        engine.process_first_access_at(&mut exec, 0, OBJ_X, AccessKind::Read, 0);
        exec.finish_thread(0);

        assert_eq!(engine.schedule(&mut exec), Some(1));
        engine.process_sync(&mut exec, 1, SyncEvent::LockAcquire { lock_id: LOCK_L }, Some(1));
        engine.process_first_access_at(&mut exec, 1, OBJ_X, AccessKind::Write, 1);
        exec.finish_thread(1);

        let x_races: Vec<_> = engine
            .pending_races()
            .iter()
            .filter(|r| r.race_object == Some(OBJ_X))
            .collect();
        assert!(
            !x_races.is_empty(),
            "post-release span Read(X) at same path_id must race with post-acquire Write(X)"
        );
    }

    /// Soundness regression (1.3): an `inline_skipped` resource-grouped race must
    /// not be dropped when an intermediate step in `notdep` was disabled at `e_pos`.
    #[test]
    fn test_inline_skipped_race_with_disabled_intermediate_is_not_dropped() {
        const TABLE_A: u64 = 1;
        const TABLE_B: u64 = 2;
        const GROUP_A: u64 = 100;
        const GROUP_B: u64 = 200;

        let mut engine = DporEngine::new(3, None, 100, None, SearchStrategy::Dfs);
        engine.register_resource_group(TABLE_A, GROUP_A);
        engine.register_resource_group(TABLE_B, GROUP_B);

        let mut orders: Vec<Vec<usize>> = Vec::new();
        loop {
            let mut exec = engine.begin_execution();
            // T1 starts blocked until T0 runs step 0 (models spawn/unblock).
            exec.block_thread(1);
            let mut pcs = [0usize; 3];
            let mut order_a = Vec::new();

            while let Some(tid) = engine.schedule(&mut exec) {
                match (tid, pcs[tid]) {
                    (0, 0) => {
                        engine.process_synced_io_access(&mut exec, 0, TABLE_A, AccessKind::Write);
                        order_a.push(0);
                        exec.unblock_thread(1);
                        pcs[0] = 1;
                        exec.finish_thread(0);
                    }
                    (1, 0) => {
                        engine.process_synced_io_access(&mut exec, 1, TABLE_B, AccessKind::Write);
                        pcs[1] = 1;
                        exec.finish_thread(1);
                    }
                    (2, 0) => {
                        engine.process_synced_io_access(&mut exec, 2, TABLE_A, AccessKind::Write);
                        order_a.push(2);
                        pcs[2] = 1;
                        exec.finish_thread(2);
                    }
                    _ => unreachable!(),
                }
            }
            orders.push(order_a);
            if !engine.next_execution_after(&exec) {
                break;
            }
        }

        assert!(
            orders.contains(&vec![2, 0]),
            "resource-grouped race with T1 disabled at e_pos must still reverse [0, 2] to [2, 0]; got {orders:?}"
        );
    }

    /// Soundness regression (1.7): `ThreadSpawn` must advance the parent's clock
    /// so post-spawn parent accesses remain concurrent with the child.
    #[test]
    fn test_thread_spawn_increments_parent_clock() {
        const OBJ_X: u64 = 42;
        let mut engine = DporEngine::new(2, None, 100, None, SearchStrategy::Dfs);
        let mut exec = engine.begin_execution();

        assert_eq!(engine.schedule(&mut exec), Some(0));
        engine.process_sync(&mut exec, 0, SyncEvent::ThreadSpawn { child_thread: 1 }, Some(0));
        engine.process_access_at(&mut exec, 0, OBJ_X, AccessKind::Write, 0);
        exec.finish_thread(0);

        assert_eq!(engine.schedule(&mut exec), Some(1));
        engine.process_access_at(&mut exec, 1, OBJ_X, AccessKind::Read, 1);
        exec.finish_thread(1);

        assert!(
            !engine.pending_races().is_empty(),
            "post-spawn parent write must race with child read"
        );
    }

    /// Regression (1.8): an unconsumed `preferred_thread` must not leak into the next execution.
    #[test]
    fn test_preferred_thread_does_not_leak_across_executions() {
        let mut engine = DporEngine::new(2, None, 100, None, SearchStrategy::Dfs);
        let mut exec1 = engine.begin_execution();
        assert_eq!(engine.schedule(&mut exec1), Some(0));
        engine.process_access(&mut exec1, 0, 1, AccessKind::Write);
        exec1.finish_thread(0);
        // Set preference while T0 is already finished so it isn't consumed.
        engine.prefer_next_thread(0);
        assert_eq!(engine.schedule(&mut exec1), Some(1));
        engine.process_access(&mut exec1, 1, 1, AccessKind::Write);
        exec1.finish_thread(1);

        assert!(engine.next_execution_after(&exec1));

        let mut exec2 = engine.begin_execution();
        // Pos 0 replays T1; pos 1 is new with runnable [0, 1] and active_thread = 1.
        // Without a leaked preference for T0, active_thread 1 must be chosen at pos 1.
        assert_eq!(engine.schedule(&mut exec2), Some(1));
        assert_eq!(engine.schedule(&mut exec2), Some(1));
    }

    /// Soundness regression: when a deferred lock attempt (e.g. explored-clock
    /// timeout) comes from an actor that was disabled at `release.path_id` and
    /// enabled by another worker afterward, reversing `(release, attempt)` must
    /// wake the enabling worker at `release.path_id` even under unbounded DPOR.
    #[test]
    fn test_deferred_lock_attempt_reversal_wakes_enabling_thread_when_actor_disabled() {
        const LOCK_ID: u64 = 7;
        for bound in [Some(2), None] {
            let mut engine = DporEngine::new(3, bound, 1000, Some(30), SearchStrategy::Dfs);
            let mut saw_timeout_while_held = false;

            loop {
                let mut exec = engine.begin_execution();
                exec.block_thread(2); // clock actor starts disabled
                let mut lock_held_by: Option<usize> = None;
                let mut t0_pc = 0usize;
                let mut t1_pc = 0usize;
                let mut timed_out = false;
                let mut clock_armed = false;

                while let Some(tid) = engine.schedule(&mut exec) {
                    let pid = engine.path.current_position() - 1;
                    match tid {
                        0 => match t0_pc {
                            0 => {
                                lock_held_by = Some(0);
                                engine.process_sync(&mut exec, 0, SyncEvent::LockAcquire { lock_id: LOCK_ID }, Some(pid));
                                t0_pc = 1;
                            }
                            1 => {
                                lock_held_by = None;
                                engine.process_sync(&mut exec, 0, SyncEvent::LockRelease { lock_id: LOCK_ID }, Some(pid));
                                exec.unblock_thread(1);
                                t0_pc = 2;
                                exec.finish_thread(0);
                            }
                            _ => unreachable!(),
                        },
                        1 => match t1_pc {
                            0 => {
                                // Arm timed acquire; clock actor 2 becomes enabled and preferred.
                                clock_armed = true;
                                exec.unblock_thread(2);
                                engine.prefer_next_thread(2);
                                if lock_held_by.is_none() {
                                    lock_held_by = Some(1);
                                    engine.process_sync(&mut exec, 1, SyncEvent::LockAcquire { lock_id: LOCK_ID }, Some(pid));
                                    t1_pc = 1;
                                } else {
                                    exec.block_thread(1);
                                }
                            }
                            1 => {
                                if !timed_out {
                                    lock_held_by = None;
                                    engine.process_sync(&mut exec, 1, SyncEvent::LockRelease { lock_id: LOCK_ID }, Some(pid));
                                }
                                t1_pc = 2;
                                exec.finish_thread(1);
                            }
                            _ => unreachable!(),
                        },
                        2 => {
                            assert!(clock_armed);
                            clock_armed = false;
                            engine.process_sync(
                                &mut exec,
                                2,
                                SyncEvent::LockAttempt { lock_id: LOCK_ID, acquired: false },
                                Some(pid),
                            );
                            if lock_held_by == Some(0) {
                                timed_out = true;
                                saw_timeout_while_held = true;
                                t1_pc = 1;
                                exec.unblock_thread(1);
                            }
                            exec.block_thread(2);
                        }
                        _ => unreachable!(),
                    }
                    if t0_pc == 2 && t1_pc == 2 {
                        exec.finish_thread(2);
                    }
                }

                if saw_timeout_while_held || !engine.next_execution_after(&exec) {
                    break;
                }
            }

            assert!(
                saw_timeout_while_held,
                "failed to explore timeout-before-release with preemption_bound={bound:?}"
            );
        }
    }

    /// Second-pass regression (#12): bounded DPOR must still reverse an
    /// `inline_skipped` (resource-grouped) race when `notdep[0]` fits within
    /// `preemption_bound` but `notdep[1..]` exceeds it.
    #[test]
    fn test_bounded_inline_skipped_race_reverses_when_notdep_tail_exceeds_bound() {
        const UNRELATED: u64 = 1;
        const TABLE_A: u64 = 10;
        const TABLE_B: u64 = 20;
        const GROUP_A: u64 = 100;
        const GROUP_B: u64 = 200;

        let mut engine = DporEngine::new(3, Some(1), 500, None, SearchStrategy::Dfs);
        engine.register_resource_group(TABLE_A, GROUP_A);
        engine.register_resource_group(TABLE_B, GROUP_B);

        let mut orders = Vec::new();
        let mut exec_num = 0usize;
        loop {
            let mut exec = engine.begin_execution();
            let mut pcs = [0usize; 3];
            let mut flag = false;
            let mut order_a = Vec::new();
            while let Some(tid) = engine.schedule(&mut exec) {
                match (tid, pcs[tid]) {
                    (0, 0) => {
                        engine.process_access(&mut exec, 0, UNRELATED, AccessKind::Write);
                        pcs[0] = 1;
                    }
                    (0, 1) => {
                        engine.process_synced_io_access(&mut exec, 0, TABLE_A, AccessKind::Write);
                        order_a.push(0);
                        pcs[0] = 2;
                        exec.finish_thread(0);
                    }
                    (1, 0) => {
                        engine.process_synced_io_access(&mut exec, 1, TABLE_B, AccessKind::Write);
                        pcs[1] = 1;
                        // In exec 0 only, schedule T2 next (preemption 1 at pos 3) while
                        // T1 is still runnable. On replay of notdep=[1, 2] at pos 1, pos 1
                        // chooses T1 (p=1, still runnable), so notdep[1]=T2 at pos 2 needs
                        // p=2 > bound=1 and gets dropped by retain_roots. T1 then sets
                        // `flag = true` at pcs[1]=1, causing T2 to skip TABLE_A and erasing
                        // the race — so [2, 0] (which needs only 1 preemption) is missed!
                        if exec_num == 0 && pcs[2] == 0 {
                            engine.prefer_next_thread(2);
                        }
                    }
                    (1, 1) => {
                        flag = true;
                        engine.process_access(&mut exec, 1, UNRELATED + 1, AccessKind::Write);
                        pcs[1] = 2;
                        exec.finish_thread(1);
                    }
                    (2, 0) => {
                        if !flag {
                            engine.process_synced_io_access(&mut exec, 2, TABLE_A, AccessKind::Write);
                            order_a.push(2);
                        }
                        pcs[2] = 1;
                        exec.finish_thread(2);
                    }
                    _ => unreachable!(),
                }
            }
            orders.push(order_a);
            exec_num += 1;
            if !engine.next_execution_after(&exec) {
                break;
            }
        }

        assert!(
            orders.contains(&vec![2, 0]),
            "bounded DPOR (bound=1) must reverse grouped race [0, 2] to [2, 0]; got {orders:?}"
        );
    }

    /// Third-pass regression (S1.1): preemption_bound=1 must reach schedule `1001`
    /// (which uses 1 preemption) on T0:[W(a), W(b)], T1:[W(b=2), R(b)].
    #[test]
    fn test_third_pass_preemption_bound_1_reaches_1001() {
        const OBJ_A: u64 = 1;
        const OBJ_B: u64 = 2;
        for strategy in [
            SearchStrategy::Dfs,
            SearchStrategy::ConflictFirst,
            SearchStrategy::BitReversal { seed: 0 },
            SearchStrategy::RoundRobin { seed: 0 },
            SearchStrategy::Stride { seed: 0 },
        ] {
            let mut engine = DporEngine::new(2, Some(1), 100, None, strategy.clone());
            let mut saw_r_eq_1 = false;
            loop {
                let mut exec = engine.begin_execution();
                let mut pcs = [0usize; 2];
                let mut b = 0i32;
                let mut r = -1i32;
                while let Some(tid) = engine.schedule(&mut exec) {
                    match (tid, pcs[tid]) {
                        (0, 0) => {
                            engine.process_access(&mut exec, 0, OBJ_A, AccessKind::Write);
                            pcs[0] = 1;
                        }
                        (0, 1) => {
                            engine.process_access(&mut exec, 0, OBJ_B, AccessKind::Write);
                            b = 1;
                            pcs[0] = 2;
                            exec.finish_thread(0);
                        }
                        (1, 0) => {
                            engine.process_access(&mut exec, 1, OBJ_B, AccessKind::Write);
                            b = 2;
                            pcs[1] = 1;
                        }
                        (1, 1) => {
                            engine.process_access(&mut exec, 1, OBJ_B, AccessKind::Read);
                            r = b;
                            pcs[1] = 2;
                            exec.finish_thread(1);
                        }
                        _ => unreachable!(),
                    }
                }
                if r == 1 {
                    saw_r_eq_1 = true;
                }
                if !engine.next_execution_after(&exec) {
                    break;
                }
            }
            assert!(
                saw_r_eq_1,
                "preemption_bound=1 with {strategy:?} missed reachable 1-preemption schedule 1001 (r=1)"
            );
        }
    }

    /// Third-pass regression (S1.2): unbounded DFS must reach completed outcome (1, 1)
    /// on the 3-thread, 2-mutex program where T2 runs to completion first.
    #[test]
    fn test_third_pass_unbounded_dfs_3thread_2mutex_reaches_1_1() {
        const LOCK_X: u64 = 10;
        const LOCK_Y: u64 = 11;
        const OBJ_A: u64 = 100;
        const OBJ_B: u64 = 101;

        let mut engine = DporEngine::new(3, None, 200, Some(2000), SearchStrategy::Dfs);
        let mut saw_1_1 = false;

        loop {
            let mut exec = engine.begin_execution();
            let mut pcs = [0usize; 3];
            let mut locks_held: HashMap<u64, usize> = HashMap::new();
            let mut a = 0i32;
            let mut b = 0i32;
            let mut r0 = -1i32;
            let mut r1 = -1i32;

            while let Some(tid) = engine.schedule(&mut exec) {
                match (tid, pcs[tid]) {
                    // T0: acq X, r0 = a, acq Y, rel Y, rel X
                    (0, 0) => {
                        if let Some(&h) = locks_held.get(&LOCK_X) {
                            if h != 0 {
                                exec.block_thread(0);
                                continue;
                            }
                        }
                        locks_held.insert(LOCK_X, 0);
                        engine.process_sync(&mut exec, 0, SyncEvent::LockAcquire { lock_id: LOCK_X }, None);
                        pcs[0] = 1;
                    }
                    (0, 1) => {
                        engine.process_access(&mut exec, 0, OBJ_A, AccessKind::Read);
                        r0 = a;
                        pcs[0] = 2;
                    }
                    (0, 2) => {
                        if let Some(&h) = locks_held.get(&LOCK_Y) {
                            if h != 0 {
                                exec.block_thread(0);
                                continue;
                            }
                        }
                        locks_held.insert(LOCK_Y, 0);
                        engine.process_sync(&mut exec, 0, SyncEvent::LockAcquire { lock_id: LOCK_Y }, None);
                        pcs[0] = 3;
                    }
                    (0, 3) => {
                        locks_held.remove(&LOCK_Y);
                        engine.process_sync(&mut exec, 0, SyncEvent::LockRelease { lock_id: LOCK_Y }, None);
                        for other in 0..3 {
                            if other != 0
                                && exec.threads[other].blocked
                                && ((other == 1 && pcs[1] == 0) || (other == 2 && pcs[2] == 0))
                            {
                                exec.unblock_thread(other);
                            }
                        }
                        pcs[0] = 4;
                    }
                    (0, 4) => {
                        locks_held.remove(&LOCK_X);
                        engine.process_sync(&mut exec, 0, SyncEvent::LockRelease { lock_id: LOCK_X }, None);
                        for other in 0..3 {
                            if other != 0
                                && exec.threads[other].blocked
                                && ((other == 1 && pcs[1] == 3) || (other == 2 && pcs[2] == 1))
                            {
                                exec.unblock_thread(other);
                            }
                        }
                        pcs[0] = 5;
                        exec.finish_thread(0);
                    }
                    // T1: acq Y, r1 = b, rel Y, acq X, rel X
                    (1, 0) => {
                        if let Some(&h) = locks_held.get(&LOCK_Y) {
                            if h != 1 {
                                exec.block_thread(1);
                                continue;
                            }
                        }
                        locks_held.insert(LOCK_Y, 1);
                        engine.process_sync(&mut exec, 1, SyncEvent::LockAcquire { lock_id: LOCK_Y }, None);
                        pcs[1] = 1;
                    }
                    (1, 1) => {
                        engine.process_access(&mut exec, 1, OBJ_B, AccessKind::Read);
                        r1 = b;
                        pcs[1] = 2;
                    }
                    (1, 2) => {
                        locks_held.remove(&LOCK_Y);
                        engine.process_sync(&mut exec, 1, SyncEvent::LockRelease { lock_id: LOCK_Y }, None);
                        for other in 0..3 {
                            if other != 1
                                && exec.threads[other].blocked
                                && ((other == 0 && pcs[0] == 2) || (other == 2 && pcs[2] == 0))
                            {
                                exec.unblock_thread(other);
                            }
                        }
                        pcs[1] = 3;
                    }
                    (1, 3) => {
                        if let Some(&h) = locks_held.get(&LOCK_X) {
                            if h != 1 {
                                exec.block_thread(1);
                                continue;
                            }
                        }
                        locks_held.insert(LOCK_X, 1);
                        engine.process_sync(&mut exec, 1, SyncEvent::LockAcquire { lock_id: LOCK_X }, None);
                        pcs[1] = 4;
                    }
                    (1, 4) => {
                        locks_held.remove(&LOCK_X);
                        engine.process_sync(&mut exec, 1, SyncEvent::LockRelease { lock_id: LOCK_X }, None);
                        for other in 0..3 {
                            if other != 1
                                && exec.threads[other].blocked
                                && ((other == 0 && pcs[0] == 0) || (other == 2 && pcs[2] == 1))
                            {
                                exec.unblock_thread(other);
                            }
                        }
                        pcs[1] = 5;
                        exec.finish_thread(1);
                    }
                    // T2: acq Y, acq X, a = 1, b = 1, rel X, rel Y
                    (2, 0) => {
                        if let Some(&h) = locks_held.get(&LOCK_Y) {
                            if h != 2 {
                                exec.block_thread(2);
                                continue;
                            }
                        }
                        locks_held.insert(LOCK_Y, 2);
                        engine.process_sync(&mut exec, 2, SyncEvent::LockAcquire { lock_id: LOCK_Y }, None);
                        pcs[2] = 1;
                    }
                    (2, 1) => {
                        if let Some(&h) = locks_held.get(&LOCK_X) {
                            if h != 2 {
                                exec.block_thread(2);
                                continue;
                            }
                        }
                        locks_held.insert(LOCK_X, 2);
                        engine.process_sync(&mut exec, 2, SyncEvent::LockAcquire { lock_id: LOCK_X }, None);
                        pcs[2] = 2;
                    }
                    (2, 2) => {
                        engine.process_access(&mut exec, 2, OBJ_A, AccessKind::Write);
                        a = 1;
                        pcs[2] = 3;
                    }
                    (2, 3) => {
                        engine.process_access(&mut exec, 2, OBJ_B, AccessKind::Write);
                        b = 1;
                        pcs[2] = 4;
                    }
                    (2, 4) => {
                        locks_held.remove(&LOCK_X);
                        engine.process_sync(&mut exec, 2, SyncEvent::LockRelease { lock_id: LOCK_X }, None);
                        for other in 0..3 {
                            if other != 2
                                && exec.threads[other].blocked
                                && ((other == 0 && pcs[0] == 0) || (other == 1 && pcs[1] == 3))
                            {
                                exec.unblock_thread(other);
                            }
                        }
                        pcs[2] = 5;
                    }
                    (2, 5) => {
                        locks_held.remove(&LOCK_Y);
                        engine.process_sync(&mut exec, 2, SyncEvent::LockRelease { lock_id: LOCK_Y }, None);
                        for other in 0..3 {
                            if other != 2
                                && exec.threads[other].blocked
                                && ((other == 0 && pcs[0] == 2) || (other == 1 && pcs[1] == 0))
                            {
                                exec.unblock_thread(other);
                            }
                        }
                        pcs[2] = 6;
                        exec.finish_thread(2);
                    }
                    _ => unreachable!(),
                }
            }

            let all_done = pcs[0] == 5 && pcs[1] == 5 && pcs[2] == 6;
            if all_done && (r0, r1) == (1, 1) {
                saw_1_1 = true;
                break;
            }
            if !engine.next_execution_after(&exec) {
                break;
            }
        }

        assert!(saw_1_1, "unbounded DFS missed reachable mutex-protected outcome (1, 1)");
    }

    /// Third-pass regression (S1.5): delayed pinned reports delivered in reverse
    /// path_id order must still normalize prev_path_id < current_path_id and reverse.
    #[test]
    fn test_third_pass_delayed_pinned_report_reversed_arrival_reverses() {
        let mut engine = DporEngine::new(2, None, 100, None, SearchStrategy::Dfs);
        let mut exec = engine.begin_execution();
        assert_eq!(engine.schedule(&mut exec), Some(0));
        exec.finish_thread(0);
        assert_eq!(engine.schedule(&mut exec), Some(1));
        exec.finish_thread(1);

        // Deliver T1's access at pid=1 BEFORE T0's access at pid=0.
        engine.process_access_at(&mut exec, 1, 37, AccessKind::Write, 1);
        engine.process_access_at(&mut exec, 0, 37, AccessKind::Write, 0);

        assert!(
            engine.next_execution_after(&exec),
            "reversed arrival of pinned accesses at pid 1 then pid 0 must still schedule reversal"
        );
    }

    /// Third-pass regression (S1.6): replay must never return a disabled thread.
    #[test]
    fn test_third_pass_replay_does_not_schedule_disabled_thread() {
        let mut engine = DporEngine::new(2, None, 100, None, SearchStrategy::Dfs);
        let mut exec1 = engine.begin_execution();
        assert_eq!(engine.schedule(&mut exec1), Some(0));
        engine.process_access(&mut exec1, 0, 7, AccessKind::Write);
        exec1.finish_thread(0);
        assert_eq!(engine.schedule(&mut exec1), Some(1));
        engine.process_access(&mut exec1, 1, 7, AccessKind::Write);
        exec1.finish_thread(1);

        assert!(engine.next_execution_after(&exec1));

        // Next execution plans T1 at pos 0, but T1 is blocked.
        let mut exec2 = engine.begin_execution();
        exec2.block_thread(1);
        let chosen = engine.schedule(&mut exec2);
        assert_ne!(
            chosen,
            Some(1),
            "replay must not schedule disabled thread 1 when runnable is [0]"
        );
    }

    /// Third-pass regression (S1.7): a pinned access reported after a LockRelease
    /// at an earlier pre-release path_id must use the pre-release vector clock.
    #[test]
    fn test_third_pass_pinned_access_uses_pre_sync_clock() {
        const LOCK_L: u64 = 50;
        const OBJ_X: u64 = 8;

        let mut engine = DporEngine::new(2, None, 100, None, SearchStrategy::Dfs);
        let mut exec = engine.begin_execution();

        // pid 0: T0 acquires L
        assert_eq!(engine.schedule(&mut exec), Some(0));
        engine.process_sync(&mut exec, 0, SyncEvent::LockAcquire { lock_id: LOCK_L }, Some(0));
        // pid 1: T0 executes write(X), but report is delayed until after release
        assert_eq!(engine.schedule(&mut exec), Some(0));
        // pid 2: T0 releases L
        assert_eq!(engine.schedule(&mut exec), Some(0));
        engine.process_sync(&mut exec, 0, SyncEvent::LockRelease { lock_id: LOCK_L }, Some(2));
        // Delayed report of pid 1's write(X) arrives after release
        engine.process_access_at(&mut exec, 0, OBJ_X, AccessKind::Write, 1);
        exec.finish_thread(0);

        // pid 3: T1 acquires L and reads X
        assert_eq!(engine.schedule(&mut exec), Some(1));
        engine.process_sync(&mut exec, 1, SyncEvent::LockAcquire { lock_id: LOCK_L }, Some(3));
        engine.process_access_at(&mut exec, 1, OBJ_X, AccessKind::Read, 3);
        exec.finish_thread(1);

        let attr_races: Vec<_> = engine
            .pending_races()
            .iter()
            .filter(|r| r.is_attribute_race && r.race_object == Some(OBJ_X))
            .collect();
        assert!(
            attr_races.is_empty(),
            "delayed pinned pre-release write must not falsely race with post-acquire read: {attr_races:?}"
        );
    }

    /// Third-pass regression (S1.8): attribute-race classification must be
    /// symmetric between `process_access` and `process_first_access`.
    #[test]
    fn test_third_pass_attribute_race_classification_is_symmetric() {
        let mut engine_wr = DporEngine::new(2, None, 100, None, SearchStrategy::Dfs);
        let mut exec_wr = engine_wr.begin_execution();
        assert_eq!(engine_wr.schedule(&mut exec_wr), Some(0));
        engine_wr.process_access(&mut exec_wr, 0, 99, AccessKind::Write);
        exec_wr.finish_thread(0);
        assert_eq!(engine_wr.schedule(&mut exec_wr), Some(1));
        engine_wr.process_first_access(&mut exec_wr, 1, 99, AccessKind::Read);
        exec_wr.finish_thread(1);

        let mut engine_rw = DporEngine::new(2, None, 100, None, SearchStrategy::Dfs);
        let mut exec_rw = engine_rw.begin_execution();
        assert_eq!(engine_rw.schedule(&mut exec_rw), Some(0));
        engine_rw.process_first_access(&mut exec_rw, 0, 99, AccessKind::Read);
        exec_rw.finish_thread(0);
        assert_eq!(engine_rw.schedule(&mut exec_rw), Some(1));
        engine_rw.process_access(&mut exec_rw, 1, 99, AccessKind::Write);
        exec_rw.finish_thread(1);

        let wr_attr = engine_wr.pending_races().iter().filter(|r| r.is_attribute_race).count();
        let rw_attr = engine_rw.pending_races().iter().filter(|r| r.is_attribute_race).count();
        assert_eq!(wr_attr, 1, "Write then span-Read must classify as an attribute race");
        assert_eq!(rw_attr, 1, "span-Read then Write must classify as an attribute race");
    }

    /// Third-pass regression (S1.10): two threads each acquiring/releasing only
    /// their own private lock must explore 1 trace, not C(2n, n).
    #[test]
    fn test_third_pass_unrelated_private_locks_do_not_explode() {
        let (acq, rel) = ("lock_acquire", "lock_release");
        let ops = [
            vec![
                (acq, 1), (rel, 1),
                (acq, 1), (rel, 1),
                (acq, 1), (rel, 1),
                (acq, 1), (rel, 1),
                (acq, 1), (rel, 1),
            ],
            vec![
                (acq, 2), (rel, 2),
                (acq, 2), (rel, 2),
                (acq, 2), (rel, 2),
                (acq, 2), (rel, 2),
                (acq, 2), (rel, 2),
            ],
        ];
        let mut engine = DporEngine::new(2, None, 200, Some(500), SearchStrategy::Dfs);
        let (exec_count, _) = explore_lock_program(&mut engine, &ops, |_, _| false);
        assert_eq!(
            exec_count, 1,
            "disjoint private locks have 1 Mazurkiewicz trace, explored {exec_count}"
        );
    }

    /// Third-pass regression (S1.1, 3-worker oracle): bounded DPOR must reach
    /// all outcomes reachable within `preemption_bound=1` (3 outcomes) and
    /// `preemption_bound=2` (14 outcomes) on T0:[a=1,b=1], T1:[b=2,r1=b], T2:[b=3,r2=b].
    #[test]
    fn test_third_pass_preemption_bound_three_worker_matches_exhaustive() {
        const OBJ_A: u64 = 1;
        const OBJ_B: u64 = 2;

        // Exhaustive enumeration of all schedules within preemption bound.
        fn exhaustive_outcomes(bound: u32) -> HashSet<(i32, i32, i32)> {
            let mut out = HashSet::new();
            fn dfs(
                pcs: [usize; 3],
                last: Option<usize>,
                preempts: u32,
                bound: u32,
                state: (i32, i32, i32),
                out: &mut HashSet<(i32, i32, i32)>,
            ) {
                let (b, r1, r2) = state;
                if pcs == [2, 2, 2] {
                    out.insert((b, r1, r2));
                    return;
                }
                for tid in 0..3 {
                    if pcs[tid] >= 2 {
                        continue;
                    }
                    let added = u32::from(last.is_some_and(|p| p != tid && pcs[p] < 2));
                    if preempts + added > bound {
                        continue;
                    }
                    let mut next_pcs = pcs;
                    let (mut nb, mut nr1, mut nr2) = (b, r1, r2);
                    match (tid, pcs[tid]) {
                        (0, 0) => {}
                        (0, 1) => nb = 1,
                        (1, 0) => nb = 2,
                        (1, 1) => nr1 = b,
                        (2, 0) => nb = 3,
                        (2, 1) => nr2 = b,
                        _ => unreachable!(),
                    }
                    next_pcs[tid] += 1;
                    dfs(next_pcs, Some(tid), preempts + added, bound, (nb, nr1, nr2), out);
                }
            }
            dfs([0, 0, 0], None, 0, bound, (0, -1, -1), &mut out);
            out
        }

        for bound in [1u32, 2u32] {
            let expected = exhaustive_outcomes(bound);
            let mut engine = DporEngine::new(3, Some(bound), 200, Some(5000), SearchStrategy::Dfs);
            let mut observed = HashSet::new();
            loop {
                let mut exec = engine.begin_execution();
                let mut pcs = [0usize; 3];
                let mut b = 0i32;
                let mut r1 = -1i32;
                let mut r2 = -1i32;
                while let Some(tid) = engine.schedule(&mut exec) {
                    match (tid, pcs[tid]) {
                        (0, 0) => {
                            engine.process_access(&mut exec, 0, OBJ_A, AccessKind::Write);
                            pcs[0] = 1;
                        }
                        (0, 1) => {
                            engine.process_access(&mut exec, 0, OBJ_B, AccessKind::Write);
                            b = 1;
                            pcs[0] = 2;
                            exec.finish_thread(0);
                        }
                        (1, 0) => {
                            engine.process_access(&mut exec, 1, OBJ_B, AccessKind::Write);
                            b = 2;
                            pcs[1] = 1;
                        }
                        (1, 1) => {
                            engine.process_access(&mut exec, 1, OBJ_B, AccessKind::Read);
                            r1 = b;
                            pcs[1] = 2;
                            exec.finish_thread(1);
                        }
                        (2, 0) => {
                            engine.process_access(&mut exec, 2, OBJ_B, AccessKind::Write);
                            b = 3;
                            pcs[2] = 1;
                        }
                        (2, 1) => {
                            engine.process_access(&mut exec, 2, OBJ_B, AccessKind::Read);
                            r2 = b;
                            pcs[2] = 2;
                            exec.finish_thread(2);
                        }
                        _ => unreachable!(),
                    }
                }
                observed.insert((b, r1, r2));
                if !engine.next_execution_after(&exec) {
                    break;
                }
            }
            assert_eq!(
                observed, expected,
                "3-worker bounded DPOR (bound={bound}) outcomes mismatch exhaustive"
            );
        }
    }

    /// Regression: disjoint locks (`lock_id1 != lock_id2`) must remain independent
    /// in `propagate_sleep` (both record `lock_id ^ LOCK_OBJECT_XOR` in `active_accesses`,
    /// so `opaque_sync` is false). Otherwise N sequential shared locks explode past 2^N.
    #[test]
    fn test_disjoint_locks_preserve_sleep_propagation_2_to_n_traces() {
        for n in [2usize, 3usize] {
            let ops_t: Vec<(&str, u64)> = (0..n)
                .flat_map(|i| {
                    let lid = (i + 1) as u64;
                    [("lock_acquire", lid), ("lock_release", lid)]
                })
                .collect();
            let ops = [ops_t.clone(), ops_t];
            let mut engine = DporEngine::new(2, None, 200, Some(500), SearchStrategy::Dfs);
            let (exec_count, _) = explore_lock_program(&mut engine, &ops, |_, _| false);
            assert_eq!(
                exec_count,
                1u64 << n,
                "N={n} disjoint shared locks should explore exact 2^N Mazurkiewicz traces, explored {exec_count}"
            );
        }

        // Also verify with intervening private steps between lock_release(L_i)
        // and lock_acquire(L_{i+1}) (like Python loop bytecode between commits):
        // deferred lock-release wakeups must advance to next_acq_pid and
        // deduplicate, keeping exact 2^N traces.
        for n in [2usize, 3usize] {
            let mut engine = DporEngine::new(2, None, 200, Some(500), SearchStrategy::Dfs);
            let mut exec_count = 0u64;
            loop {
                let mut exec = engine.begin_execution();
                let mut pcs = [0usize; 2];
                let mut locks_held: HashMap<u64, usize> = HashMap::new();
                // Per row: 0=acq, 1=rel, 2=private_step (except after last row)
                let total_steps = n * 3 - 1;
                loop {
                    for tid in 0..2 {
                        if pcs[tid] >= total_steps {
                            exec.finish_thread(tid);
                        }
                    }
                    if exec.runnable_threads().is_empty() {
                        break;
                    }
                    let Some(chosen) = engine.schedule(&mut exec) else {
                        break;
                    };
                    let pc = pcs[chosen];
                    let row = (pc / 3) as u64 + 1;
                    match pc % 3 {
                        0 => {
                            if let Some(&holder) = locks_held.get(&row) {
                                if holder != chosen {
                                    exec.block_thread(chosen);
                                    continue;
                                }
                            }
                            locks_held.insert(row, chosen);
                            engine.process_sync(&mut exec, chosen, SyncEvent::LockAcquire { lock_id: row }, None);
                        }
                        1 => {
                            locks_held.remove(&row);
                            engine.process_sync(&mut exec, chosen, SyncEvent::LockRelease { lock_id: row }, None);
                            for tid in 0..2 {
                                if tid != chosen && exec.threads[tid].blocked && pcs[tid] % 3 == 0 {
                                    let wait_row = (pcs[tid] / 3) as u64 + 1;
                                    if wait_row == row {
                                        exec.unblock_thread(tid);
                                    }
                                }
                            }
                        }
                        _ => {
                            // Private per-thread object read (models LOAD_ATTR on private cursor)
                            let private_obj = 10_000 + chosen as u64;
                            engine.process_access(&mut exec, chosen, private_obj, AccessKind::Read);
                        }
                    }
                    pcs[chosen] += 1;
                }
                exec_count += 1;
                if !engine.next_execution_after(&exec) {
                    break;
                }
            }
            assert_eq!(
                exec_count,
                1u64 << n,
                "N={n} disjoint shared locks with intervening private steps must explore exact 2^N traces, got {exec_count}"
            );
        }
    }

    /// Regression (PR #293): `discard_last_schedule_step` must NOT pop
    /// `execution.schedule_trace` when `self.path.discard_last_step` returns false.
    #[test]
    fn test_discard_last_schedule_step_preserves_schedule_trace_when_path_rejects() {
        let mut engine = DporEngine::new(2, None, 100, Some(10), SearchStrategy::Dfs);

        // Exec 1: build a 2-step path (pos 0: T0, pos 1: T0) and wake T1 at pos 1.
        let mut exec1 = engine.begin_execution();
        assert_eq!(engine.schedule(&mut exec1), Some(0));
        assert_eq!(engine.schedule(&mut exec1), Some(0));
        engine.path.insert_wakeup(1, 1);
        assert!(engine.next_execution_after(&exec1));

        // Exec 2 (replay): pos=1 < depth=2, so path.discard_last_step(0) must return false.
        let mut exec2 = engine.begin_execution();
        let chosen = engine.schedule(&mut exec2).unwrap();
        assert_eq!(chosen, 0);
        assert_eq!(engine.path.current_position(), 1);
        assert_eq!(engine.path.depth(), 2);

        engine.discard_last_schedule_step(&mut exec2, chosen);

        assert_eq!(
            exec2.schedule_trace,
            vec![0],
            "schedule_trace must not be popped when path.discard_last_step rejects the discard"
        );
        assert_eq!(
            exec2.schedule_trace.len(),
            engine.path.current_position(),
            "schedule_trace length must stay in sync with path.current_position()"
        );
    }
}
