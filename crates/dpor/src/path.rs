//! Exploration tree for Source Sets DPOR.
//!
//! Implements a hybrid of Algorithms 1 and 2 from Abdulla et al., "Source Sets:
//! A Foundation for Optimal Dynamic Partial Order Reduction", JACM 2017.
//!
//! **Current algorithm**: Uses wakeup trees (Algorithm 2, JACM'17 p.24-25) as
//! the exploration structure, with race detection during execution (Algorithm 1
//! style, JACM'17 p.16) as well as deferred notdep processing (Algorithm 2).
//! Sleep sets are propagated across scheduling points using trace caching.
//! Unbounded source-set filtering uses the completed trace to check independence.
//!
//! Each scheduling point (Branch) maintains:
//!
//! - A **wakeup tree** of thread sequences to explore — replaces classic
//!   Backtrack status with ordered, structured exploration.
//!   (Algorithm 2 lines 14-20, JACM'17 p.24-25)
//! - A **sleep set** of threads that should not be re-explored because an
//!   equivalent execution has already been covered.
//!   (Algorithm 2 lines 13, 20, JACM'17 p.24-25)
//! - **Object tracking** per thread to enable independence-based sleep set
//!   propagation across scheduling points (needed for Algorithm 2 line 16:
//!   `Sleep' = {q ∈ sleep(E) | E ⊢ p♦q}`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use crate::access::AccessKind;
use crate::thread::ThreadStatus;
use crate::wakeup_tree::WakeupTree;

/// Access footprint recorded at a single scheduling step: `object_id -> AccessKind`.
type AccessMap = HashMap<u64, AccessKind>;

/// What the preceding run established about one actor's explored step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TraceStatus {
    Complete,
    Contended,
    Incomplete,
}

/// Snapshot of a thread's explored step(s) when it was visited at a branch.
///
/// Stored per-branch (`Branch::explored_steps`) and carried forward in
/// `Branch::propagated_sleep_steps` so sleep-set propagation (JACM'17 Alg. 2
/// line 16: `Sleep' = {q ∈ sleep(E) | E ⊢ p♦q}`) always tests `q`'s actual
/// action(s) in state `s[E]` rather than a stale cross-branch cache.
///
/// When unbounded (`preemption_bound == None`), `steps` holds only the single
/// step at that branch (exact JACM'17 single-step independence). When bounded
/// (`preemption_bound == Some(_)`), `steps` holds the thread's per-step
/// footprints from its own execution rooted at this branch so any later
/// conflict wakes `q` (preventing bounded-DPOR preemption-count pruning while
/// keeping independent prefix opcodes asleep).
#[derive(Clone, Debug)]
pub struct ExploredStep {
    pub steps: Vec<AccessMap>,
    pub synchronization: bool,
    pub opaque_sync: bool,
    pub runnable_change: bool,
    pub(crate) trace_status: TraceStatus,
}

/// Controls the order in which wakeup tree branches are explored.
///
/// All strategies visit exactly the same set of Mazurkiewicz trace equivalence
/// classes (soundness and completeness are preserved). Only the *order* differs,
/// which affects how quickly bugs are found with `stop_on_first=True`.
#[derive(Clone, Debug)]
pub enum SearchStrategy {
    /// Classic DFS: always pick `min_thread()` (lowest thread ID).
    /// Deterministic, no seed. This is the paper's Algorithm 2 default.
    Dfs,
    /// Bit-reversal permutation ordering: at each wakeup tree node, visit
    /// children in bit-reversal order of their position among siblings.
    /// This maximally spreads exploration across distinct conflict points
    /// early (low-discrepancy sequence over the tree).
    ///
    /// The `seed` rotates the permutation, giving different deterministic
    /// orderings that all cover the full tree exactly once.
    BitReversal { seed: u64 },
    /// Round-robin across thread IDs: cycles through available threads in a
    /// rotating order. Each call advances the offset, so consecutive picks
    /// at the same tree level choose different threads.
    ///
    /// The `seed` sets the initial offset.
    RoundRobin { seed: u64 },
    /// Stride-based: picks every s-th sibling (where s is derived from the
    /// seed and chosen coprime to the branching factor). Different seeds
    /// produce different deterministic traversals that each cover the tree
    /// exactly once.
    Stride { seed: u64 },
    /// Reverse-DFS (highest thread ID first): deterministic reverse of DFS's
    /// `min_thread()` ordering, exploring newly backtracked higher-ID threads
    /// before lower-ID ones.
    ConflictFirst,
}

/// A pending race collected during execution for deferred processing.
///
/// Paper ref: Algorithm 2 lines 1-6 (JACM'17 p.24). In Optimal-DPOR,
/// race detection is deferred to maximal executions (when all threads are
/// finished or blocked). Each race is stored as a PendingRace and
/// processed in `next_execution()` where the full execution trace is
/// available for computing notdep sequences.
#[derive(Clone, Debug)]
pub struct PendingRace {
    /// Position of event e (the first racing access).
    pub prev_path_id: usize,
    /// Position of event e' (the second racing access).
    pub current_path_id: usize,
    /// Thread that performed e' (the thread to reverse to).
    pub thread_id: usize,
    /// The shared object involved in the race.
    pub race_object: Option<u64>,
    /// Whether inline wakeup insertion was skipped for this race.
    /// When true, deferred processing must handle single-thread notdep
    /// sequences (len == 1) that would normally be covered by inline
    /// insertion. Set for races on objects with resource groups (Defect #15).
    pub inline_skipped: bool,
    /// Whether this is an attribute-level race (from `process_access` /
    /// `process_first_access`) vs a container-level, I/O, or synthetic race.
    /// Only attribute-level races are "true" data races for the purpose of
    /// `error_on_any_race` mode.
    pub is_attribute_race: bool,
}

/// Check if two sets of (object → access_kind) are independent.
///
/// Two sets are independent if, for every object that appears in both sets,
/// the access kinds are non-conflicting (e.g., both reads).
///
/// Paper ref: JACM'17 Def 3.3 (p.13) — independence is the negation of
/// dependence. We approximate the paper's E ⊢ p♦q (Def 3.3) using access-kind
/// compatibility as a sufficient condition for independence.
fn accesses_are_independent(a: &AccessMap, b: &AccessMap) -> bool {
    // Iterate over the smaller map for efficiency
    let (smaller, larger) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    for (obj, kind_a) in smaller {
        if let Some(kind_b) = larger.get(obj) {
            if kind_a.conflicts(*kind_b) {
                return false;
            }
        }
    }
    true
}

#[derive(Clone, Debug)]
pub struct Branch {
    pub threads: Vec<ThreadStatus>,
    pub active_thread: usize,
    pub preemptions: u32,
    /// Wakeup tree: threads/sequences to explore at this scheduling point.
    /// Paper: wut(E) in Algorithm 2 (JACM'17 p.24).
    pub wakeup: WakeupTree,
    // Explicit synchronization operations (locks, spawn/join via `process_sync`).
    synchronization: bool,
    // Synchronization whose dependencies are NOT captured by `active_accesses`
    // (e.g. ThreadSpawn/ThreadJoin or raw `mark_synchronization`). Lock ops
    // record `lock_id ^ LOCK_OBJECT_XOR` in `active_accesses`, so disjoint
    // locks remain independent in `propagate_sleep`.
    opaque_sync: bool,
    // Runnable-set changes (thread finished/blocked/unblocked) observed by `schedule_preferred`.
    runnable_change: bool,
    /// Sleep set: threads excluded from wakeup tree insertion because
    /// an equivalent execution starting with them has already been explored.
    /// Indexed by thread ID; `true` = sleeping.
    pub sleep: Vec<bool>,
    /// Accesses (object → kind) performed by the active thread at this step.
    pub active_accesses: AccessMap,
    /// For each previously-explored (Visited) thread at this position,
    /// its recorded step snapshot in state `s[E]`.
    pub explored_steps: HashMap<usize, Arc<ExploredStep>>,
    /// Sleep set entries propagated from the previous scheduling point.
    ///
    /// Paper ref: Algorithm 2 line 16 (JACM'17 p.24):
    ///   Sleep' = {q ∈ sleep(E) | E ⊢ p♦q}
    pub propagated_sleep_steps: HashMap<usize, Arc<ExploredStep>>,
}

impl Branch {
    pub fn new(threads: Vec<ThreadStatus>, active_thread: usize, preemptions: u32) -> Self {
        let num_threads = threads.len();
        Self {
            threads,
            active_thread,
            preemptions,
            wakeup: WakeupTree::empty(),
            synchronization: false,
            opaque_sync: false,
            runnable_change: false,
            sleep: vec![false; num_threads],
            active_accesses: HashMap::new(),
            explored_steps: HashMap::new(),
            propagated_sleep_steps: HashMap::new(),
        }
    }
}

/// The exploration tree: manages DFS over scheduling decisions using
/// wakeup trees and sleep sets (Source Sets DPOR).
pub struct Path {
    branches: Vec<Branch>,
    pos: usize,
    preemption_bound: Option<u32>,
    search_strategy: SearchStrategy,
    /// Counter incremented each time we pick a thread from a wakeup tree
    /// (in step() or schedule()). Used by BitReversal to index into the
    /// bit-reversal permutation.
    selection_counter: u64,
    /// Wakeup subtree carried from step() to schedule() for multi-step
    /// wakeup sequence guidance.
    pending_wakeup_subtree: Option<WakeupTree>,
    previous_runnable: Vec<usize>,
    pub(crate) previous_trace_status: Vec<TraceStatus>,
}

impl Path {
    pub fn new(preemption_bound: Option<u32>, search_strategy: SearchStrategy) -> Self {
        Self {
            branches: Vec::new(),
            pos: 0,
            preemption_bound,
            search_strategy,
            selection_counter: 0,
            pending_wakeup_subtree: None,
            previous_runnable: Vec::new(),
            previous_trace_status: Vec::new(),
        }
    }

    pub fn current_position(&self) -> usize {
        self.pos
    }

    pub fn depth(&self) -> usize {
        self.branches.len()
    }

    pub fn branch_active_thread(&self, position: usize) -> Option<usize> {
        self.branches.get(position).map(|b| b.active_thread)
    }

    /// True if branch `position` was executed by `thread_id` without any
    /// synchronization event or runnable-set change.
    pub fn branch_is_pure_thread_step(&self, position: usize, thread_id: usize) -> bool {
        self.branches.get(position).is_some_and(|b| {
            b.active_thread == thread_id && !b.synchronization && !b.runnable_change
        })
    }

    /// Undo the just-scheduled step at `self.pos - 1` when it was a newly created
    /// branch with no physical effect (e.g. a no-op clock-actor transition).
    pub fn discard_last_step(&mut self, thread_id: usize) -> bool {
        if self.pos == 0 {
            return false;
        }
        let last_idx = self.pos - 1;
        if self.branches.get(last_idx).map(|b| b.active_thread) != Some(thread_id) {
            return false;
        }
        // Only pop a newly pushed tip branch that has not yet been explored by siblings.
        if self.pos == self.branches.len() && self.branches[last_idx].explored_steps.is_empty() {
            self.branches.pop();
            self.pos -= 1;
            self.previous_runnable.clear();
            return true;
        }
        false
    }

    pub fn mark_synchronization(&mut self, position: usize) {
        let Some(branch) = self.branches.get_mut(position) else { return };
        if !branch.synchronization || !branch.opaque_sync {
            branch.synchronization = true;
            branch.opaque_sync = true;
            self.refresh_sleep_after(position);
        }
    }

    pub fn mark_lock_synchronization(&mut self, position: usize) {
        let Some(branch) = self.branches.get_mut(position) else { return };
        if !branch.synchronization {
            branch.synchronization = true;
            self.refresh_sleep_after(position);
        }
    }

    fn mark_runnable_change(&mut self, position: usize) {
        let Some(branch) = self.branches.get_mut(position) else { return };
        if !branch.runnable_change {
            branch.runnable_change = true;
            self.refresh_sleep_after(position);
        }
    }

    /// Record that an object was accessed at the given scheduling step.
    ///
    /// When the same object is accessed multiple times at one scheduling
    /// point with different AccessKinds, `AccessKind::merge()` combines them.
    /// If the access arrives after later positions were already opened, their
    /// propagated sleep sets are refreshed.
    pub fn record_access(&mut self, path_id: usize, object_id: u64, kind: AccessKind) {
        if let Some(branch) = self.branches.get_mut(path_id) {
            branch.active_accesses
                .entry(object_id)
                .and_modify(|existing_kind| {
                    *existing_kind = existing_kind.merge(kind);
                })
                .or_insert(kind);
        }
        self.refresh_sleep_after(path_id);
    }

    fn refresh_sleep_after(&mut self, position: usize) {
        for pos in (position + 1)..self.pos.min(self.branches.len()) {
            self.propagate_sleep(pos);
        }
    }

    /// Pick which thread to run at the current scheduling point.
    /// During replay, follows the recorded path; otherwise creates a new branch.
    ///
    /// In Algorithm 2 (JACM'17 p.24), this corresponds to lines 8-12 (choosing
    /// which process to explore) and line 18 (recursive Explore call with
    /// Sleep' = {q ∈ sleep(E) | E ⊢ p♦q}).
    ///
    /// **Sleep set propagation**: At each position, we propagate sleeping
    /// threads from the previous position. A thread q sleeping at position
    /// i-1 stays asleep at position i if q's recorded accesses are
    /// independent of the chosen thread p's accesses at position i-1.
    /// This implements Algorithm 2 line 16 (JACM'17 p.24).
    pub fn schedule(
        &mut self,
        runnable: &[usize],
        current_thread: usize,
        num_threads: usize,
    ) -> Option<usize> {
        self.schedule_preferred(runnable, current_thread, num_threads, None)
    }

    /// Schedule like [`Self::schedule`], but prefer *preferred* when creating
    /// a new branch. Replayed branches remain authoritative.
    pub fn schedule_preferred(
        &mut self,
        runnable: &[usize],
        current_thread: usize,
        num_threads: usize,
        preferred: Option<usize>,
    ) -> Option<usize> {
        if runnable.is_empty() {
            return None;
        }

        if self.pos != 0 && self.previous_runnable != runnable {
            // The engine runs ahead of physical execution by at most one
            // scheduling step. Cover both possible origins of this change.
            for pos in self.pos.saturating_sub(2)..self.pos {
                self.mark_runnable_change(pos);
            }
        }
        self.previous_runnable.clear();
        self.previous_runnable.extend_from_slice(runnable);

        if self.pos < self.branches.len() {
            // Replay: verify the planned thread is actually runnable before
            // advancing state; otherwise signal divergence cleanly.
            let chosen = self.branches[self.pos].active_thread;
            if !runnable.contains(&chosen) {
                return None;
            }
            self.propagate_sleep(self.pos);
            self.branches[self.pos].active_accesses.clear();
            self.branches[self.pos].synchronization = false;
            self.branches[self.pos].opaque_sync = false;
            self.branches[self.pos].runnable_change = false;
            self.pos += 1;
            return Some(chosen);
        }

        // New branch: check wakeup subtree guidance first (Algorithm 2
        // line 17, JACM'17 p.24-25: WuT' = subtree(wut(E), p)), then
        // fall back to preferring the current thread to minimize preemptions.
        // Within a wakeup subtree (multi-step sequence), use min_thread()
        // to follow the sequence as constructed. The search strategy only
        // affects the initial thread choice in step(), not subsequent guided
        // choices within a multi-step wakeup sequence.
        let mut guidance = self.pending_wakeup_subtree.take();
        let allow_unconstrained = guidance.as_ref().is_some_and(WakeupTree::allows_unconstrained);
        let mut threads = vec![ThreadStatus::Disabled; num_threads];
        for &tid in runnable {
            threads[tid] = ThreadStatus::Pending;
        }
        let has_prev = !self.branches.is_empty();
        let prev_preemptions = self.branches.last().map_or(0, |b| b.preemptions);
        let prev_runnable = has_prev && runnable.contains(&current_thread);
        let preemption_bound = self.preemption_bound;
        let within_bound = |tid: usize| -> bool {
            preemption_bound.is_none_or(|bound| {
                let added = u32::from(prev_runnable && tid != current_thread);
                prev_preemptions + added <= bound
            })
        };
        if let Some(tree) = &mut guidance {
            tree.retain_roots(|tid| threads[tid] == ThreadStatus::Pending && within_bound(tid));
        }
        let guided = guidance
            .as_ref()
            .and_then(WakeupTree::min_thread)
            .filter(|&tid| threads[tid] == ThreadStatus::Pending);
        let fallback = if runnable.contains(&current_thread) { current_thread } else { runnable[0] };
        let has_guidance = guidance.as_ref().is_some_and(|t| !t.is_empty());
        let preference = preferred.filter(|&tid| !has_guidance && runnable.contains(&tid) && within_bound(tid));
        let chosen = guided.or(preference).unwrap_or(fallback);

        if let (Some(tree), Some(tid)) = (&mut guidance, guided) {
            let mut suffix = tree.take_subtree(tid);
            if allow_unconstrained && chosen == fallback && !suffix.is_empty() {
                suffix.set_allow_unconstrained(true);
            }
            if !suffix.is_empty() {
                self.pending_wakeup_subtree = Some(suffix);
            }
            tree.remove_branch(tid);
        }

        let is_preemption = prev_runnable && chosen != current_thread;
        let preemptions = prev_preemptions + u32::from(is_preemption);

        threads[chosen] = ThreadStatus::Active;
        let mut branch = Branch::new(threads, chosen, preemptions);
        if let Some(siblings) = guidance {
            if !siblings.is_empty() {
                branch.wakeup = siblings;
            }
        }
        if guided.is_none() && preference.is_some() && chosen != fallback && within_bound(fallback) {
            // Preferring an enabled clock actor changes exploration order.
            // Keep the normal continuation where this worker runs first.
            branch.wakeup.insert(&[fallback]);
        }
        self.branches.push(branch);

        self.propagate_sleep(self.pos);

        if allow_unconstrained
            && guided.is_some()
            && chosen != fallback
            && within_bound(fallback)
            && self.can_insert_thread(self.pos, fallback)
            && !self.branches[self.pos].wakeup.contains_thread(fallback)
        {
            // A terminal wakeup target was extended with a forced continuation;
            // keep the unconstrained default continuation alongside it so
            // formerly-blocked continuations cannot hide valid normal runs.
            self.branches[self.pos].wakeup.insert(&[fallback]);
        }

        self.pos += 1;
        Some(chosen)
    }

    /// Propagate the sleep set from position `pos-1` to position `pos`.
    ///
    /// Implements Algorithm 2 line 16 (JACM'17 p.24):
    ///   `Sleep' = {q ∈ sleep(E) | E ⊢ p♦q}`
    ///
    /// Uses each sleeping thread's own per-branch `ExploredStep` captured when
    /// it was visited in state `s[E]` (never a cross-branch global cache), and
    /// always removes `branches[pos - 1].active_thread` because a thread does
    /// not commute with itself once it has executed.
    fn propagate_sleep(&mut self, pos: usize) {
        if pos == 0 {
            return;
        }

        let prev = pos - 1;
        if self.branches[prev].propagated_sleep_steps.is_empty()
            && !self.branches[prev].sleep.contains(&true)
        {
            self.branches[pos].propagated_sleep_steps.clear();
            return;
        }

        let prev_branch = &self.branches[prev];
        let prev_active_thread = prev_branch.active_thread;
        let prev_sync = prev_branch.synchronization;
        let prev_opaque_sync = prev_branch.opaque_sync;
        let prev_any_sync = prev_sync || prev_branch.runnable_change;
        let prev_accesses = &prev_branch.active_accesses;

        let stays_asleep = |step: &ExploredStep| -> bool {
            match step.trace_status {
                TraceStatus::Contended if prev_any_sync => return false,
                TraceStatus::Incomplete if prev_any_sync || !prev_accesses.is_empty() => return false,
                _ => {}
            }
            if (step.opaque_sync && prev_any_sync)
                || ((step.synchronization || step.runnable_change) && prev_opaque_sync)
            {
                return false;
            }
            if (step.synchronization || step.runnable_change)
                && step.steps.iter().all(HashMap::is_empty)
                && prev_any_sync
            {
                return false;
            }
            step.steps
                .iter()
                .all(|s| accesses_are_independent(s, prev_accesses))
        };

        let mut propagated: HashMap<usize, Arc<ExploredStep>> = HashMap::new();

        // 1. Propagated-sleeping threads from earlier positions.
        for (&tid, step) in &prev_branch.propagated_sleep_steps {
            if tid == prev_active_thread {
                continue;
            }
            if stays_asleep(step) {
                propagated.insert(tid, Arc::clone(step));
            }
        }

        // 2. Locally-sleeping threads (Visited at pos-1).
        for (tid, &is_sleeping) in prev_branch.sleep.iter().enumerate() {
            if !is_sleeping || tid == prev_active_thread {
                continue;
            }
            if let Some(step) = prev_branch.explored_steps.get(&tid) {
                if stays_asleep(step) {
                    propagated.insert(tid, Arc::clone(step));
                }
            }
        }

        self.branches[pos].propagated_sleep_steps = propagated;
    }

    /// Compute the preemption count branch `idx` would have if `thread_id`
    /// were chosen there. Mirrors `recompute_preemptions` so insertion checks
    /// agree with actual preemption counts.
    fn preemptions_if_chosen(&self, idx: usize, thread_id: usize) -> u32 {
        if idx == 0 {
            return 0;
        }
        let prev_branch = &self.branches[idx - 1];
        let prev_active = prev_branch.active_thread;
        let is_preemption = prev_active != thread_id
            && self.branches[idx]
                .threads
                .get(prev_active)
                .is_some_and(|&s| s != ThreadStatus::Disabled);
        prev_branch.preemptions + u32::from(is_preemption)
    }

    /// Insert `thread_id` into the wakeup tree at branch `path_id`, filtering
    /// against sleep sets and preemption bounds.
    pub fn insert_wakeup(&mut self, path_id: usize, thread_id: usize) {
        if path_id >= self.branches.len() {
            return;
        }

        if !self.can_insert_thread(path_id, thread_id)
            || self.branches[path_id].wakeup.contains_thread(thread_id)
        {
            return;
        }

        if let Some(bound) = self.preemption_bound {
            if self.preemptions_if_chosen(path_id, thread_id) > bound {
                self.add_conservative_wakeup(path_id, thread_id, bound);
                return;
            }
        }

        self.branches[path_id].wakeup.insert(&[thread_id]);
    }

    /// Insert a wakeup at `target_pos` to reverse a deferred lock-release /
    /// attempt pair with `actor_thread` at `source_pos`.
    ///
    /// When `actor_thread` is disabled at `target_pos` (for example, an
    /// explored-clock actor only enabled once another worker arms a timed wait,
    /// or a waiter unblocked by an intermediate thread), wakes the first
    /// independent enabling thread from `compute_notdep`.
    pub fn insert_reversal_wakeup(
        &mut self,
        target_pos: usize,
        source_pos: usize,
        actor_thread: usize,
    ) {
        if target_pos >= self.branches.len() {
            return;
        }
        let disabled_at_target = self.branches[target_pos]
            .threads
            .get(actor_thread)
            .copied()
            == Some(ThreadStatus::Disabled);
        if !disabled_at_target {
            self.insert_wakeup(target_pos, actor_thread);
            return;
        }
        if source_pos > target_pos {
            let (notdep, _) = self.compute_notdep(target_pos, source_pos, actor_thread);
            if notdep.len() > 1 {
                self.insert_wakeup(target_pos, notdep[0]);
            }
        }
    }

    /// Another initial can cover the reversal only if its prefix can commute
    /// with the racing event without blocking or exceeding a preemption bound.
    pub fn insert_race_wakeup(&mut self, e_pos: usize, e_prime_pos: usize, thread_id: usize) {
        if self.preemption_bound.is_none()
            && e_pos < self.branches.len()
            && self.can_insert_thread(e_pos, thread_id)
            && !self.branches[e_pos].wakeup.contains_thread(thread_id)
        {
            let (v, commute) = self.compute_notdep(e_pos, e_prime_pos, thread_id);
            if let Some(&q) = v.first() {
                if commute && q != thread_id && self.is_backtracked_at(e_pos, q) {
                    return;
                }
            }
        }
        self.insert_wakeup(e_pos, thread_id);
    }

    /// Is `thread_id` runnable at `path_id` and already in `backtrack(E') ∪
    /// sleep(E')` there -- a root of the wakeup tree, locally explored
    /// (Visited), or sleeping by propagation from an earlier position?
    fn is_backtracked_at(&self, path_id: usize, thread_id: usize) -> bool {
        let branch = &self.branches[path_id];
        let runnable = matches!(
            branch.threads.get(thread_id).copied(),
            Some(ThreadStatus::Pending) | Some(ThreadStatus::Visited)
        );
        if !runnable {
            return false;
        }
        if branch.wakeup.contains_thread(thread_id) {
            return true;
        }
        if branch.sleep.get(thread_id).copied().unwrap_or(false)
            && branch
                .explored_steps
                .get(&thread_id)
                .is_some_and(|s| s.trace_status == TraceStatus::Complete)
        {
            return true;
        }
        branch
            .propagated_sleep_steps
            .get(&thread_id)
            .is_some_and(|s| s.trace_status == TraceStatus::Complete)
    }

    /// Advance to the next unexplored execution path.
    /// Picks the next thread from the wakeup tree at the deepest branch.
    pub fn step(&mut self) -> bool {
        // Under preemption bounding, collect each popped branch's active
        // accesses and synchronization flags by thread so that when we reach
        // the backtrack point we capture the visited thread's branch-local
        // future steps without polluting sibling branches.
        let collect_future = self.preemption_bound.is_some();
        let mut popped_by_thread: HashMap<usize, Vec<AccessMap>> = HashMap::new();
        let mut popped_sync_by_thread: HashMap<usize, bool> = HashMap::new();
        let mut popped_opaque_sync_by_thread: HashMap<usize, bool> = HashMap::new();
        let mut popped_runnable_by_thread: HashMap<usize, bool> = HashMap::new();
        let mut truncated_after_intervention: HashSet<usize> = HashSet::new();

        while let Some(branch) = self.branches.last_mut() {
            let active = branch.active_thread;

            // Remove current thread from wakeup tree (already explored) and check
            // whether this branch has any unexplored sibling BEFORE building an
            // `ExploredStep` snapshot. When popping a branch with no alternatives,
            // moving `active_accesses` directly avoids quadratic cloning under
            // preemption bounding.
            branch.wakeup.remove_branch(active);

            let next_thread = match &self.search_strategy {
                SearchStrategy::Dfs => branch.wakeup.min_thread(),
                SearchStrategy::ConflictFirst => branch.wakeup.root_threads().into_iter().max(),
                SearchStrategy::BitReversal { seed } => {
                    let mut sorted = branch.wakeup.root_threads();
                    if sorted.is_empty() {
                        None
                    } else {
                        sorted.sort_unstable();
                        let idx = bit_reversal_index(self.selection_counter, *seed, sorted.len());
                        self.selection_counter = self.selection_counter.wrapping_add(1);
                        Some(sorted[idx])
                    }
                }
                SearchStrategy::RoundRobin { seed } => {
                    let mut sorted = branch.wakeup.root_threads();
                    if sorted.is_empty() {
                        None
                    } else {
                        sorted.sort_unstable();
                        let n = sorted.len() as u64;
                        let idx = (self.selection_counter.wrapping_add(*seed) % n) as usize;
                        self.selection_counter = self.selection_counter.wrapping_add(1);
                        Some(sorted[idx])
                    }
                }
                SearchStrategy::Stride { seed } => {
                    let mut sorted = branch.wakeup.root_threads();
                    if sorted.is_empty() {
                        None
                    } else {
                        sorted.sort_unstable();
                        let n = sorted.len();
                        let stride = coprime_stride(*seed, n);
                        let idx = (self.selection_counter.wrapping_mul(stride as u64) % n as u64) as usize;
                        self.selection_counter = self.selection_counter.wrapping_add(1);
                        Some(sorted[idx])
                    }
                }
            };
            if let Some(next) = next_thread {
                if active < branch.threads.len() && branch.threads[active] == ThreadStatus::Active {
                    branch.threads[active] = ThreadStatus::Visited;
                    let accesses = std::mem::take(&mut branch.active_accesses);
                    let mut trace_status = self
                        .previous_trace_status
                        .get(active)
                        .copied()
                        .unwrap_or(TraceStatus::Complete);
                    let mut steps = vec![accesses];
                    let mut synchronization = branch.synchronization;
                    let mut opaque_sync = branch.opaque_sync;
                    let mut runnable_change = branch.runnable_change;
                    if collect_future {
                        if let Some(later) = popped_by_thread.remove(&active) {
                            steps.extend(later.into_iter().rev());
                        }
                        if popped_sync_by_thread.remove(&active).unwrap_or(false) {
                            synchronization = true;
                        }
                        if popped_opaque_sync_by_thread.remove(&active).unwrap_or(false) {
                            opaque_sync = true;
                        }
                        if popped_runnable_by_thread.remove(&active).unwrap_or(false) {
                            runnable_change = true;
                        }
                        if truncated_after_intervention.contains(&active) {
                            trace_status = TraceStatus::Incomplete;
                        }
                    }
                    branch.explored_steps.insert(
                        active,
                        Arc::new(ExploredStep {
                            steps,
                            synchronization,
                            opaque_sync,
                            runnable_change,
                            trace_status,
                        }),
                    );
                    if active < branch.sleep.len() {
                        branch.sleep[active] = true;
                    }
                }

                let subtree = branch.wakeup.take_subtree(next);
                self.pending_wakeup_subtree =
                    if subtree.is_empty() { None } else { Some(subtree) };

                branch.threads[next] = ThreadStatus::Active;
                branch.active_thread = next;
                let idx = self.branches.len() - 1;
                self.recompute_preemptions(idx);
                self.pos = 0;
                return true;
            }

            if let Some(popped) = self.branches.pop() {
                if collect_future {
                    let popped_active = popped.active_thread;
                    // Branches are popped in reverse chronological order. Any
                    // other thread whose later steps were already collected did
                    // not run contiguously from the backtrack point because
                    // `popped_active` intervened before those steps; discard
                    // them and mark that thread truncated so its ExploredStep
                    // is downgraded to TraceStatus::Incomplete.
                    popped_by_thread.retain(|&tid, _| {
                        if tid == popped_active {
                            true
                        } else {
                            truncated_after_intervention.insert(tid);
                            false
                        }
                    });
                    for map in [
                        &mut popped_sync_by_thread,
                        &mut popped_opaque_sync_by_thread,
                        &mut popped_runnable_by_thread,
                    ] {
                        map.retain(|&tid, _| {
                            if tid == popped_active {
                                true
                            } else {
                                truncated_after_intervention.insert(tid);
                                false
                            }
                        });
                    }
                    if popped.synchronization {
                        popped_sync_by_thread.insert(popped_active, true);
                    }
                    if popped.opaque_sync {
                        popped_opaque_sync_by_thread.insert(popped_active, true);
                    }
                    if popped.runnable_change {
                        popped_runnable_by_thread.insert(popped_active, true);
                    }
                    if popped_active < popped.threads.len()
                        && popped.threads[popped_active] == ThreadStatus::Active
                        && !popped.active_accesses.is_empty()
                    {
                        popped_by_thread
                            .entry(popped_active)
                            .or_default()
                            .push(popped.active_accesses);
                    }
                }
            }
        }
        false
    }

    /// Recompute `self.branches[idx].preemptions` after its active thread has
    /// been replaced (finding 3).
    ///
    /// Mirrors the formula in `schedule()`: the decision at `idx` is a
    /// preemption iff the new active thread differs from the previous branch's
    /// active thread AND that previous thread was still schedulable at this
    /// branch (i.e. not Disabled/Blocked here — Visited counts because it was
    /// runnable when scheduled). The base is the previous branch's (already
    /// corrected) preemption count, or 0 at the root.
    fn recompute_preemptions(&mut self, idx: usize) {
        let active = self.branches[idx].active_thread;
        self.branches[idx].preemptions = self.preemptions_if_chosen(idx, active);
    }

    /// Check if there are intermediate scheduling steps between `e_pos` and
    /// `e_prime_pos` that access objects from a different resource group than
    /// the racing object's group. This indicates cross-table interference
    /// that would cause backtrack explosion if handled with inline wakeup.
    pub fn has_cross_group_intermediates(
        &self,
        e_pos: usize,
        e_prime_pos: usize,
        resource_groups: &HashMap<u64, u64>,
    ) -> bool {
        if e_prime_pos <= e_pos + 1 || e_pos >= self.branches.len() {
            return false;
        }
        // Collect groups of the racing event's accesses
        let e_groups: std::collections::HashSet<u64> = self.branches[e_pos]
            .active_accesses
            .keys()
            .filter_map(|obj| resource_groups.get(obj).copied())
            .collect();
        if e_groups.is_empty() {
            return false;
        }

        for pos in (e_pos + 1)..e_prime_pos {
            if pos >= self.branches.len() {
                break;
            }
            let step = &self.branches[pos];
            // Skip same-thread events
            if step.active_thread == self.branches[e_pos].active_thread {
                continue;
            }
            for obj_id in step.active_accesses.keys() {
                if let Some(&group) = resource_groups.get(obj_id) {
                    if !e_groups.contains(&group) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Compute the notdep sequence for a race between events at positions
    /// `e_pos` and `e_prime_pos`, where `e_prime_thread` performed e'.
    ///
    /// Paper ref: Algorithm 2 line 4 (JACM'17 p.24):
    ///   v = notdep(e, E).e'
    /// The notdep sequence contains threads of events between e and e' that
    /// are **independent** of e, followed by the racing thread e'.
    ///
    /// An event at position i is excluded from notdep (i.e., is dependent on e) if:
    ///   1. It is by the same thread as e (JACM'17 Def 3.3 p.13: events by the
    ///      same process are ALWAYS dependent regardless of object accesses), OR
    ///   2. Its accesses conflict with e's accesses on a shared object
    ///      (write-write, read-write, etc.)
    ///
    /// The flag records whether prefix coverage is eligible: no intermediate
    /// changes enabledness or synchronizes, and other actors' steps commute with e'.
    /// The resulting sequence, when inserted into the wakeup tree at e's position,
    /// guides exploration to reverse the race: first replay the independent events,
    /// then execute e' before e.
    fn compute_notdep(
        &self,
        e_pos: usize,
        e_prime_pos: usize,
        e_prime_thread: usize,
    ) -> (Vec<usize>, bool) {
        let Some(e_branch) = self.branches.get(e_pos) else {
            return (vec![e_prime_thread], false);
        };
        let e_accesses = &e_branch.active_accesses;
        let e_thread = e_branch.active_thread;
        let num_threads = e_branch.threads.len();

        let mut excluded_threads = vec![false; num_threads];
        if e_thread < num_threads {
            excluded_threads[e_thread] = true;
        }
        let mut excluded_accesses: AccessMap = e_accesses.clone();
        let mut included_sync = false;

        let mut sequence = Vec::new();
        let endpoint = self.branches.get(e_prime_pos);
        let mut commute = endpoint.is_some()
            && !(e_branch.synchronization && e_branch.active_accesses.is_empty())
            && !endpoint.is_some_and(|end| end.synchronization && end.active_accesses.is_empty());
        for pos in (e_pos + 1)..e_prime_pos {
            if let Some(step_branch) = self.branches.get(pos) {
                let step_thread = step_branch.active_thread;
                let step_accesses = &step_branch.active_accesses;
                let disabled_at_e = e_branch
                    .threads
                    .get(step_thread)
                    .is_some_and(|&s| s == ThreadStatus::Disabled);
                let happens_after = excluded_threads.get(step_thread).copied().unwrap_or(false)
                    || (disabled_at_e && !included_sync)
                    || !accesses_are_independent(&excluded_accesses, step_accesses);
                if happens_after {
                    if step_thread < excluded_threads.len() {
                        excluded_threads[step_thread] = true;
                    }
                    for (&obj, &kind) in step_accesses {
                        excluded_accesses
                            .entry(obj)
                            .and_modify(|k| *k = k.merge(kind))
                            .or_insert(kind);
                    }
                } else {
                    sequence.push(step_thread);
                    if step_branch.synchronization || step_branch.runnable_change {
                        included_sync = true;
                    }
                    if step_branch.synchronization
                        || step_branch.runnable_change
                        || (step_thread != e_prime_thread
                            && endpoint.is_some_and(|end| {
                                !accesses_are_independent(step_accesses, &end.active_accesses)
                            }))
                    {
                        commute = false;
                    }
                }
            }
        }
        sequence.push(e_prime_thread);

        (sequence, commute)
    }

    /// Process all deferred races collected during the just-completed execution.
    ///
    /// Races are deduplicated by `(prev_path_id, thread_id)` in a `BTreeMap`
    /// so wakeup tree insertion order is completely deterministic.
    pub fn process_deferred_races(&mut self, races: &[PendingRace]) {
        let mut best: BTreeMap<(usize, usize), &PendingRace> = BTreeMap::new();
        for race in races {
            let key = (race.prev_path_id, race.thread_id);
            best.entry(key)
                .and_modify(|existing| {
                    if race.current_path_id > existing.current_path_id {
                        *existing = race;
                    }
                })
                .or_insert(race);
        }
        for race in best.values() {
            self.process_one_deferred_race(race);
        }
    }

    fn process_one_deferred_race(&mut self, race: &PendingRace) {
        let path_id = race.prev_path_id;
        if path_id >= self.branches.len() {
            return;
        }

        let (notdep, commute) = self.compute_notdep(path_id, race.current_path_id, race.thread_id);

        if notdep.len() == 1 {
            if race.inline_skipped {
                self.insert_wakeup(path_id, notdep[0]);
            }
            return;
        }

        let first_thread = notdep[0];

        // Only insert the multi-step notdep sequence if its initial thread is
        // feasible and within the preemption bound. For `inline_skipped`
        // (resource-grouped) races, fall back to inserting `race.thread_id`
        // directly so the race is never silently dropped.
        let feasible = self.can_insert_thread(path_id, first_thread)
            && self
                .preemption_bound
                .is_none_or(|bound| self.preemptions_if_chosen(path_id, first_thread) <= bound);
        if !feasible {
            if race.inline_skipped {
                self.insert_wakeup(path_id, race.thread_id);
            }
            return;
        }

        let allow_prefix_coverage = self.preemption_bound.is_none() && commute;
        self.branches[path_id].wakeup.insert_sequence(&notdep, allow_prefix_coverage);
        // Under preemption bounding, `notdep[1..]` may exceed the bound during
        // replay and be pruned by `retain_roots`. For `inline_skipped` races
        // (where direct wakeup was omitted), also insert `race.thread_id` so a
        // valid within-bound reversal is never lost.
        if race.inline_skipped && self.preemption_bound.is_some() && first_thread != race.thread_id {
            self.insert_wakeup(path_id, race.thread_id);
        }
    }

    /// Check if `thread_id` can be inserted at `path_id` (runnable, not sleeping).
    fn can_insert_thread(&self, path_id: usize, thread_id: usize) -> bool {
        let branch = &self.branches[path_id];
        if branch.threads.get(thread_id).copied() != Some(ThreadStatus::Pending) {
            return false;
        }
        if branch.sleep.get(thread_id).copied().unwrap_or(false) {
            return false;
        }
        if branch.propagated_sleep_steps.contains_key(&thread_id) {
            return false;
        }
        true
    }

    fn add_conservative_wakeup(&mut self, path_id: usize, thread_id: usize, bound: u32) {
        // 1. Try scheduling `thread_id` at the nearest earlier preemption-drop
        // boundary within bound. Restricting to strict preemption-drop points
        // (`i == 0` or `preemptions_if_chosen(i, t) < preemptions_if_chosen(i + 1, t)`)
        // avoids sliding the same preemption across independent opcodes once
        // the boundary has already been explored.
        for i in (0..path_id).rev() {
            let cost = self.preemptions_if_chosen(i, thread_id);
            if cost > bound {
                continue;
            }
            if i > 0 && cost >= self.preemptions_if_chosen(i + 1, thread_id) {
                continue;
            }
            if !self.can_insert_thread(i, thread_id) {
                continue;
            }
            if self.branches[i].wakeup.contains_thread(thread_id) {
                break;
            }
            self.branches[i].wakeup.insert(&[thread_id]);
            break;
        }

        // 2. A reversal blocked by the preemption budget can also become reachable
        // within bound by eliminating an earlier preemption in `0..=path_id`:
        // start the preempting thread at an earlier strict preemption-drop point
        // (e.g., pos 0 turns `0110` into `1001` within bound=1).
        for p in (1..=path_id).rev() {
            let p_preemptions = self.branches[p].preemptions;
            if p_preemptions <= self.branches[p - 1].preemptions {
                continue;
            }
            let preemptor = self.branches[p].active_thread;
            for j in (0..p).rev() {
                let cost = self.preemptions_if_chosen(j, preemptor);
                if cost >= p_preemptions {
                    continue;
                }
                if j > 0 && cost >= self.preemptions_if_chosen(j + 1, preemptor) {
                    continue;
                }
                if !self.can_insert_thread(j, preemptor) {
                    continue;
                }
                if self.branches[j].wakeup.contains_thread(preemptor) {
                    break;
                }
                self.branches[j].wakeup.insert(&[preemptor]);
                break;
            }
        }
    }
}


/// Compute a stride value coprime to n, derived from the seed.
///
/// For n=1, returns 1. For n>1, tries `seed % (n-1) + 1` and adjusts
/// until gcd(stride, n) == 1.
fn coprime_stride(seed: u64, n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut s = (seed % (n as u64 - 1) + 1) as usize; // 1..n-1
    while gcd(s, n) != 1 {
        s += 1;
        if s >= n {
            s = 1;
        }
    }
    s
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

/// Compute a bit-reversal permutation index.
///
/// Given a counter `step` and `n` items, returns an index in `0..n` such that
/// consecutive steps visit maximally spread positions (low-discrepancy sequence).
///
/// Uses a van der Corput-style construction: reverse the bits of `(step + seed)`
/// in the smallest power-of-two domain >= n, then map to `0..n`.
///
/// For any prefix of `n` consecutive calls, the returned indices cover all `n`
/// positions exactly once (when n is a power of 2) or approximately uniformly
/// (otherwise). Over `n` calls the full permutation is generated.
fn bit_reversal_index(step: u64, seed: u64, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    // Find smallest power of 2 >= n
    let domain = (n as u64).next_power_of_two();
    let bits = domain.trailing_zeros();
    let mask = domain - 1;
    // Fast path for power-of-two n: direct O(1) bit reversal.
    if domain == n as u64 {
        let val = step.wrapping_add(seed) & mask;
        return (val.reverse_bits() >> (64 - bits)) as usize;
    }
    // Non-power-of-two n: take the `target`-th valid (< n) element of the
    // van der Corput permutation of 0..domain, rotated by `seed`. Over any n
    // consecutive steps this produces a true full permutation of 0..n.
    let target = (step.wrapping_add(seed) % (n as u64)) as usize;
    let mut seen = 0usize;
    for k in 0..domain {
        let reversed = (k.reverse_bits() >> (64 - bits)) as usize;
        if reversed < n {
            if seen == target {
                return reversed;
            }
            seen += 1;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bit_reversal_covers_all() {
        // For n=4 (power of 2), 4 steps should cover all indices
        let indices: Vec<usize> = (0..4).map(|s| bit_reversal_index(s, 0, 4)).collect();
        let mut sorted = indices.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2, 3], "bit reversal should cover all 4 indices, got {:?}", indices);
    }

    #[test]
    fn test_bit_reversal_spreads() {
        // First two indices for n=4 should be maximally spread (0 and 2, or similar)
        let first = bit_reversal_index(0, 0, 4);
        let second = bit_reversal_index(1, 0, 4);
        assert_ne!(first, second);
        // They should be far apart (differ by n/2)
        let diff = (first as i64 - second as i64).unsigned_abs() as usize;
        assert_eq!(diff, 2, "first two should be n/2 apart for maximal spread");
    }

    #[test]
    fn test_bit_reversal_seed_rotates() {
        // Different seeds should produce different orderings
        let order_s0: Vec<usize> = (0..4).map(|s| bit_reversal_index(s, 0, 4)).collect();
        let order_s1: Vec<usize> = (0..4).map(|s| bit_reversal_index(s, 1, 4)).collect();
        assert_ne!(order_s0, order_s1);
        // But both should cover all indices
        let mut sorted_s1 = order_s1;
        sorted_s1.sort();
        assert_eq!(sorted_s1, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_bit_reversal_non_power_of_two() {
        // For n=3, should still cover all indices in 3 steps
        let indices: Vec<usize> = (0..3).map(|s| bit_reversal_index(s, 0, 3)).collect();
        let mut sorted = indices;
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2]);
    }

    #[test]
    fn test_bit_reversal_n1() {
        assert_eq!(bit_reversal_index(0, 0, 1), 0);
        assert_eq!(bit_reversal_index(5, 42, 1), 0);
    }

    /// step() replacing a branch's active thread must recompute that branch's
    /// preemption count (finding 3).
    ///
    /// Build: pos0 = T0 (no preemption), pos1 = T0 again (no preemption,
    /// preemptions=0). Insert a wakeup for T1 at pos1, then step(): step picks
    /// T1 at pos1, switching away from the still-runnable T0 — that IS a
    /// preemption, so the branch's preemption count must become 1. Before the
    /// fix it stayed at 0 (the count computed in Branch::new for the original
    /// thread T0).
    #[test]
    fn test_step_recomputes_preemptions_on_active_thread_replacement() {
        let mut path = Path::new(Some(8), SearchStrategy::Dfs);

        // pos 0: runnable [0,1], current 0 -> T0
        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(0));
        // pos 1: runnable [0,1], current 0 -> T0 (no preemption)
        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(0));
        assert_eq!(path.branches[1].preemptions, 0);

        // Insert a wakeup for T1 at pos 1 and step into it.
        path.insert_wakeup(1, 1);
        assert!(path.step());

        // pos 1's active thread is now T1, switching away from runnable T0:
        // that is a preemption, so the count must be 1, not the stale 0.
        assert_eq!(path.branches[1].active_thread, 1);
        assert_eq!(
            path.branches[1].preemptions, 1,
            "switching to T1 away from still-runnable T0 is a preemption"
        );
    }

    /// step() replacing the root branch's active thread keeps preemptions at 0
    /// (there is no previous thread to preempt) — guards against off-by-one in
    /// the recomputation (finding 3).
    #[test]
    fn test_step_recomputes_preemptions_at_root() {
        let mut path = Path::new(Some(8), SearchStrategy::Dfs);

        // pos 0: runnable [0,1], current 0 -> T0
        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(0));
        assert_eq!(path.branches[0].preemptions, 0);

        path.insert_wakeup(0, 1);
        assert!(path.step());

        // Root branch now starts with T1; with no preceding thread there is
        // nothing to preempt, so the count stays 0.
        assert_eq!(path.branches[0].active_thread, 1);
        assert_eq!(path.branches[0].preemptions, 0, "root branch has no thread to preempt");
    }

    #[test]
    fn test_new_path() {
        let path = Path::new(None, SearchStrategy::Dfs);
        assert_eq!(path.depth(), 0);
        assert_eq!(path.current_position(), 0);
    }

    #[test]
    fn test_schedule_prefers_current_thread() {
        let mut path = Path::new(None, SearchStrategy::Dfs);
        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(0));
        assert_eq!(path.depth(), 1);
    }

    /// A local scheduling preference must not replace wakeup-tree guidance.
    ///
    /// The pending subtree is the suffix of a multi-step notdep sequence and
    /// is required to reverse a previously observed race.  Dropping it to run
    /// a newly enabled clock actor can lose that race-reversing execution.
    #[test]
    fn test_schedule_preference_does_not_override_pending_wakeup_sequence() {
        let mut path = Path::new(None, SearchStrategy::Dfs);
        let mut pending = WakeupTree::empty();
        pending.insert(&[2]);
        path.pending_wakeup_subtree = Some(pending);

        assert_eq!(
            path.schedule_preferred(&[0, 1, 2], 0, 3, Some(1)),
            Some(2),
            "the pending race-reversing sequence must remain authoritative"
        );
    }

    #[test]
    fn preference_keeps_default_unbounded_continuation() {
        let mut path = Path::new(None, SearchStrategy::Dfs);
        assert_eq!(path.schedule_preferred(&[0, 1], 0, 2, Some(1)), Some(1));
        assert!(path.step());
        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(0));
    }

    #[test]
    fn guided_siblings_keep_their_continuations() {
        let mut path = Path::new(None, SearchStrategy::Dfs);
        let mut pending = WakeupTree::empty();
        pending.insert(&[1, 0]);
        pending.insert(&[2, 1]);
        path.pending_wakeup_subtree = Some(pending);
        let runnable = [0, 1, 2];
        assert_eq!(path.schedule(&runnable, 0, 3), Some(1));
        assert_eq!(path.schedule(&runnable, 1, 3), Some(0));
        assert!(path.step());
        assert_eq!(path.schedule(&runnable, 0, 3), Some(2));
        assert_eq!(path.schedule(&runnable, 2, 3), Some(1));
    }

    #[test]
    fn test_insert_wakeup_and_step() {
        let mut path = Path::new(None, SearchStrategy::Dfs);
        path.schedule(&[0, 1], 0, 2);
        path.insert_wakeup(0, 1);
        assert!(path.step());
        let chosen = path.schedule(&[0, 1], 0, 2);
        assert_eq!(chosen, Some(1));
    }

    #[test]
    fn test_step_exhausted() {
        let mut path = Path::new(None, SearchStrategy::Dfs);
        path.schedule(&[0, 1], 0, 2);
        assert!(!path.step());
    }

    #[test]
    fn test_full_exploration_two_threads() {
        let mut path = Path::new(None, SearchStrategy::Dfs);
        let mut executions = Vec::new();

        let chosen = path.schedule(&[0, 1], 0, 2).unwrap();
        executions.push(chosen);
        path.insert_wakeup(0, 1);

        assert!(path.step());
        let chosen = path.schedule(&[0, 1], 0, 2).unwrap();
        executions.push(chosen);

        assert!(!path.step());
        assert_eq!(executions, vec![0, 1]);
    }

    #[test]
    fn test_preemption_bounding_zero() {
        let mut path = Path::new(Some(0), SearchStrategy::Dfs);
        path.schedule(&[0, 1], 0, 2); // pos 0: T0 (0 preemptions)
        path.schedule(&[0, 1], 0, 2); // pos 1: T0 still runnable
        // Switching to T1 at pos 1 preempts runnable T0 (1 preemption > bound 0),
        // so conservative wakeup falls back to pos 0 (starting with T1 has 0 preemptions).
        path.insert_wakeup(1, 1);
        assert!(
            !path.branches[1].wakeup.contains_thread(1),
            "preempting runnable T0 at pos 1 must be suppressed under bound=0"
        );
        assert!(
            path.branches[0].wakeup.contains_thread(1),
            "starting with T1 at pos 0 has 0 preemptions and is allowed as conservative wakeup"
        );
    }

    // --- Source Sets / Wakeup Tree specific tests ---

    #[test]
    fn test_wakeup_tree_min_index_ordering() {
        // step() picks the minimum thread ID from the wakeup tree
        let mut path = Path::new(None, SearchStrategy::Dfs);
        path.schedule(&[0, 1, 2], 0, 3);
        path.insert_wakeup(0, 2); // add 2 first
        path.insert_wakeup(0, 1); // add 1 second

        // step() should pick the minimum index (1), not insertion order (2)
        assert!(path.step());
        let chosen = path.schedule(&[0, 1, 2], 0, 3);
        assert_eq!(chosen, Some(1));
    }

    #[test]
    fn test_sleep_set_visited_thread() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);
        path.schedule(&[0, 1, 2], 0, 3);
        path.record_access(0, 100, AccessKind::Write);
        path.insert_wakeup(0, 1);

        assert!(path.step());

        path.insert_wakeup(0, 0); // 0 is Visited, so this should be a no-op
        assert!(!path.branches[0].wakeup.contains_thread(0));
    }

    #[test]
    fn test_visited_thread_excluded_from_wakeup() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);
        path.schedule(&[0, 1, 2], 0, 3);
        path.record_access(0, 100, AccessKind::Write);

        path.insert_wakeup(0, 1);

        assert!(path.step());
        assert!(path.branches[0].sleep[0]);
        assert_eq!(path.branches[0].threads[0], ThreadStatus::Visited);
        assert_eq!(path.branches[0].threads[1], ThreadStatus::Active);

        path.insert_wakeup(0, 0);
        path.insert_wakeup(0, 2);
        assert!(!path.branches[0].wakeup.contains_thread(0));
        assert!(path.branches[0].wakeup.contains_thread(2));
    }

    #[test]
    fn test_duplicate_wakeup_rejected() {
        let mut path = Path::new(None, SearchStrategy::Dfs);
        path.schedule(&[0, 1], 0, 2);
        path.insert_wakeup(0, 1);
        path.insert_wakeup(0, 1); // duplicate
        assert_eq!(path.branches[0].wakeup.root_threads(), vec![1]);
    }

    #[test]
    fn test_wakeup_disabled_thread_rejected() {
        let mut path = Path::new(None, SearchStrategy::Dfs);
        path.schedule(&[0], 0, 2); // Only thread 0 is runnable; thread 1 is Disabled
        path.insert_wakeup(0, 1);
        assert!(path.branches[0].wakeup.is_empty());
    }

    #[test]
    fn test_all_racing_threads_added() {
        let mut path = Path::new(None, SearchStrategy::Dfs);
        path.schedule(&[0, 1, 2, 3], 0, 4);

        path.insert_wakeup(0, 1);
        path.insert_wakeup(0, 2);
        path.insert_wakeup(0, 3);

        assert_eq!(path.branches[0].wakeup.root_threads(), vec![1, 2, 3]);
    }

    /// Verify that `contains_thread` in `insert_wakeup()` correctly deduplicates:
    /// same thread is rejected, different threads are added.
    #[test]
    fn test_source_set_check_via_contains_thread() {
        let mut path = Path::new(None, SearchStrategy::Dfs);
        path.schedule(&[0, 1, 2, 3], 0, 4);

        path.insert_wakeup(0, 1);
        assert!(path.branches[0].wakeup.contains_thread(1));

        path.insert_wakeup(0, 2);
        assert!(path.branches[0].wakeup.contains_thread(2));

        path.insert_wakeup(0, 1);
        assert_eq!(path.branches[0].wakeup.root_threads(), vec![1, 2]);
    }

    // --- Sleep set propagation tests ---

    #[test]
    fn test_propagated_sleep_during_replay() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1, 2], 0, 3);
        path.record_access(0, 100, AccessKind::Write);
        path.schedule(&[1, 2], 1, 3);
        path.record_access(1, 200, AccessKind::Read);

        path.insert_wakeup(0, 1);
        path.insert_wakeup(1, 2);

        assert!(path.step());

        let chosen = path.schedule(&[0, 1, 2], 0, 3);
        assert_eq!(chosen, Some(0));
        path.record_access(0, 100, AccessKind::Write);

        let chosen = path.schedule(&[1, 2], 1, 3);
        assert_eq!(chosen, Some(2));

        assert!(
            path.branches[1].propagated_sleep_steps.is_empty(),
            "Nothing propagated from pos 0 (no sleeping threads there)"
        );
        assert!(path.branches[1].sleep[1]);
    }

    #[test]
    fn test_propagation_to_new_branches_via_explored_steps() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1], 0, 2);
        path.record_access(0, 100, AccessKind::Write);
        path.schedule(&[1], 1, 2);
        path.record_access(1, 200, AccessKind::Read);

        path.insert_wakeup(0, 1);

        assert!(path.step());

        let chosen = path.schedule(&[0, 1], 0, 2);
        assert_eq!(chosen, Some(1));
        path.record_access(0, 200, AccessKind::Read);

        path.schedule(&[0], 0, 2);

        assert!(
            path.branches[1].propagated_sleep_steps.contains_key(&0),
            "T0 should be propagated to new branch (independent: obj 100 vs obj 200)"
        );
    }

    #[test]
    fn test_sleep_propagation_wakes_on_conflict_at_new_branch() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1], 0, 2);
        path.record_access(0, 100, AccessKind::Write);
        path.schedule(&[1], 1, 2);
        path.record_access(1, 100, AccessKind::Write);

        path.insert_wakeup(0, 1);

        assert!(path.step());

        let chosen = path.schedule(&[0, 1], 0, 2);
        assert_eq!(chosen, Some(1));
        path.record_access(0, 100, AccessKind::Write);

        path.schedule(&[0], 0, 2);

        assert!(
            !path.branches[1].propagated_sleep_steps.contains_key(&0),
            "T0 should NOT be propagated (Write vs Write conflict on obj 100)"
        );
    }

    // --- Deferred race / notdep tests ---

    #[test]
    fn test_compute_notdep_basic() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1, 2], 0, 3);
        path.record_access(0, 1, AccessKind::Write);
        path.schedule(&[1, 2], 1, 3);
        path.record_access(1, 2, AccessKind::Write);
        path.schedule(&[2], 2, 3);
        path.record_access(2, 1, AccessKind::Write);

        let notdep = path.compute_notdep(0, 2, 2).0;
        assert_eq!(notdep, vec![1, 2], "T1 is independent of T0, then T2 races");
    }

    #[test]
    fn test_compute_notdep_dependent_intermediate() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1, 2], 0, 3);
        path.record_access(0, 1, AccessKind::Write);
        path.schedule(&[1, 2], 1, 3);
        path.record_access(1, 1, AccessKind::Write);
        path.schedule(&[2], 2, 3);
        path.record_access(2, 1, AccessKind::Write);

        let notdep = path.compute_notdep(0, 2, 2).0;
        assert_eq!(notdep, vec![2], "T1 is dependent (same obj Write), excluded");
    }

    #[test]
    fn test_compute_notdep_adjacent() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1], 0, 2);
        path.record_access(0, 1, AccessKind::Write);
        path.schedule(&[1], 1, 2);
        path.record_access(1, 1, AccessKind::Write);

        let notdep = path.compute_notdep(0, 1, 1).0;
        assert_eq!(notdep, vec![1], "Adjacent race: just the racing thread");
    }

    #[test]
    fn test_compute_notdep_excludes_same_thread() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1], 0, 2);
        path.record_access(0, 1, AccessKind::Write);
        path.schedule(&[0, 1], 0, 2);
        path.record_access(1, 2, AccessKind::Read);
        path.schedule(&[1], 1, 2);
        path.record_access(2, 1, AccessKind::Write);

        let notdep = path.compute_notdep(0, 2, 1).0;
        assert_eq!(
            notdep,
            vec![1],
            "Same-thread event at pos 1 excluded even though objects differ"
        );
    }

    #[test]
    fn test_compute_notdep_transitive_happens_after() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1, 2], 0, 3);
        path.record_access(0, 1, AccessKind::Write);
        path.schedule(&[1, 2], 1, 3);
        path.record_access(1, 1, AccessKind::Write);
        path.schedule(&[1, 2], 1, 3);
        path.record_access(2, 2, AccessKind::Write);
        path.schedule(&[2], 2, 3);
        path.record_access(3, 1, AccessKind::Write);

        let notdep = path.compute_notdep(0, 3, 2).0;
        assert_eq!(
            notdep,
            vec![2],
            "pos2 (T1 W(Y)) happens-after e transitively via T1 program order and must be excluded"
        );
    }

    /// Transitive happens-after closure across a conflict chain: an event
    /// conflicting with an already-excluded event is itself excluded.
    #[test]
    fn test_compute_notdep_conflict_chain_closure() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1, 2, 3], 0, 4);
        path.record_access(0, 1, AccessKind::Write);
        path.schedule(&[1, 2, 3], 1, 4);
        path.record_access(1, 1, AccessKind::Write);
        path.schedule(&[1, 2, 3], 1, 4);
        path.record_access(2, 2, AccessKind::Write);
        path.schedule(&[2, 3], 2, 4);
        path.record_access(3, 2, AccessKind::Write);
        path.schedule(&[3], 3, 4);
        path.record_access(4, 1, AccessKind::Write);

        let notdep = path.compute_notdep(0, 4, 3).0;
        assert_eq!(
            notdep,
            vec![3],
            "pos3 (T2 W(Y)) conflicts with already-excluded pos2 and must be excluded"
        );
    }

    #[test]
    fn test_process_deferred_race_inserts_notdep() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1, 2], 0, 3);
        path.record_access(0, 1, AccessKind::Write);
        path.schedule(&[1, 2], 1, 3);
        path.record_access(1, 2, AccessKind::Write);
        path.schedule(&[2], 2, 3);
        path.record_access(2, 1, AccessKind::Write);

        let race = PendingRace {
            prev_path_id: 0,
            current_path_id: 2,
            thread_id: 2,
            race_object: Some(1),
            inline_skipped: false,
            is_attribute_race: false,
        };

        path.process_deferred_races(&[race]);

        let wakeup = &path.branches[0].wakeup;
        assert!(wakeup.contains_thread(1), "notdep [1,2] starts with T1");
        let leaves = wakeup.leaf_sequences();
        assert_eq!(leaves, vec![vec![1, 2]], "full notdep sequence [1, 2]");
    }

    #[test]
    fn test_record_access_merges_read_weakread_to_read() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1], 0, 2);

        path.record_access(0, 200, AccessKind::Read);
        path.record_access(0, 200, AccessKind::WeakRead);

        let merged_kind = path.branches[0].active_accesses.get(&200).unwrap();
        assert_eq!(*merged_kind, AccessKind::Read);
    }

    #[test]
    fn test_record_access_merges_weakread_read_to_read() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1], 0, 2);

        path.record_access(0, 200, AccessKind::WeakRead);
        path.record_access(0, 200, AccessKind::Read);

        let merged_kind = path.branches[0].active_accesses.get(&200).unwrap();
        assert_eq!(*merged_kind, AccessKind::Read);
    }

    #[test]
    fn test_record_access_merges_read_write_to_write() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1], 0, 2);

        path.record_access(0, 200, AccessKind::Read);
        path.record_access(0, 200, AccessKind::Write);

        let merged_kind = path.branches[0].active_accesses.get(&200).unwrap();
        assert_eq!(*merged_kind, AccessKind::Write);
    }

    #[test]
    fn test_record_access_merge_keeps_read_independent_of_weakread() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1], 0, 2);
        path.record_access(0, 200, AccessKind::Read);
        path.record_access(0, 200, AccessKind::WeakRead);

        path.schedule(&[1], 1, 2);
        path.record_access(1, 200, AccessKind::WeakRead);

        path.insert_wakeup(0, 1);

        assert!(path.step());

        let chosen = path.schedule(&[0, 1], 0, 2);
        assert_eq!(chosen, Some(1));
        path.record_access(0, 200, AccessKind::WeakRead);

        path.schedule(&[0], 0, 2);

        assert!(
            path.branches[1].propagated_sleep_steps.contains_key(&0),
            "T0 should stay asleep at pos 1 (Read vs WeakRead is independent)"
        );
    }

    #[test]
    fn test_propagated_sleep_wakes_on_conflict_during_replay() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1, 2], 0, 3);
        path.record_access(0, 100, AccessKind::Write);
        path.schedule(&[1, 2], 1, 3);
        path.record_access(1, 100, AccessKind::Read);

        path.insert_wakeup(0, 2);
        path.insert_wakeup(1, 2);

        assert!(path.step());

        path.schedule(&[0, 1, 2], 0, 3);
        path.record_access(0, 100, AccessKind::Write);

        path.schedule(&[1, 2], 1, 3);

        assert!(
            !path.branches[1].propagated_sleep_steps.contains_key(&1),
            "T1 should NOT be propagated (Write vs Read conflict on obj 100)"
        );
    }

    #[test]
    fn test_sleeping_thread_wakes_when_step_conflicts() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1], 0, 2);
        path.record_access(0, 100, AccessKind::Write);
        path.schedule(&[0, 1], 0, 2);
        path.record_access(1, 200, AccessKind::Write);
        path.schedule(&[1], 1, 2);
        path.record_access(2, 300, AccessKind::Read);

        path.insert_wakeup(0, 1);
        path.step();

        let chosen = path.schedule(&[0, 1], 0, 2);
        assert_eq!(chosen, Some(1));
        path.record_access(0, 100, AccessKind::Write);

        path.schedule(&[0], 0, 2);

        assert!(
            !path.branches[1].propagated_sleep_steps.contains_key(&0),
            "T0 should wake up because its step at pos 0 writes obj 100"
        );
    }

    #[test]
    fn test_per_step_independence_avoids_false_wakeup() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1], 0, 2);
        path.record_access(0, 100, AccessKind::WeakWrite);
        path.schedule(&[0, 1], 0, 2);
        path.record_access(1, 100, AccessKind::Read);
        path.schedule(&[1], 1, 2);
        path.record_access(2, 100, AccessKind::WeakRead);

        path.insert_wakeup(0, 1);
        path.step();

        let chosen = path.schedule(&[0, 1], 0, 2);
        assert_eq!(chosen, Some(1));
        path.record_access(0, 100, AccessKind::WeakRead);

        path.schedule(&[0], 0, 2);

        assert!(
            path.branches[1].propagated_sleep_steps.contains_key(&0),
            "T0 should stay asleep: step 0 WeakWrite is independent of WeakRead"
        );
    }

    #[test]
    fn test_per_step_keeps_real_conflicts() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        path.schedule(&[0, 1], 0, 2);
        path.record_access(0, 100, AccessKind::Write);
        path.schedule(&[1], 1, 2);
        path.record_access(1, 100, AccessKind::Read);

        path.insert_wakeup(0, 1);
        path.step();

        let chosen = path.schedule(&[0, 1], 0, 2);
        assert_eq!(chosen, Some(1));
        path.record_access(0, 100, AccessKind::Read);

        path.schedule(&[0], 0, 2);

        assert!(
            !path.branches[1].propagated_sleep_steps.contains_key(&0),
            "T0 must wake up: Write vs Read is a real conflict"
        );
    }

    /// Regression (1.5): preemption bounding must allow non-preemptive choices,
    /// sibling preemptions within bound, and reverting to prev_active.
    #[test]
    fn test_preemption_bound_allows_valid_non_preemptive_and_sibling_choices() {
        let mut path = Path::new(Some(1), SearchStrategy::Dfs);
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(0)); // pos 0: T0 (preemptions=0)
        path.insert_wakeup(1, 1); // no-op yet
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(0)); // pos 1: T0 (preemptions=0)
        path.insert_wakeup(1, 1);
        assert!(path.step());
        // Replay pos 0 (T0), pos 1 (T1, preemptions=1 == bound)
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(0));
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(1));
        assert_eq!(path.branches[1].preemptions, 1);

        // Sibling preemption at pos 1 (replacing T1 with T2 still has prev_preemptions=0 + 1 == 1 <= bound).
        path.insert_wakeup(1, 2);
        assert!(
            path.branches[1].wakeup.contains_thread(2),
            "sibling preemption T2 at pos 1 uses 1 <= bound=1 preemption and must be allowed"
        );

        // At pos 2, T1 finished (only [0, 2] runnable). Switching between T0 and T2
        // has 0 added preemptions (1 + 0 == 1 <= bound).
        assert_eq!(path.schedule(&[0, 2], 1, 3), Some(0));
        assert_eq!(path.branches[2].preemptions, 1);
        path.insert_wakeup(2, 2);
        assert!(
            path.branches[2].wakeup.contains_thread(2),
            "non-preemptive choice at pos 2 when prev_active finished must be allowed at bound=1"
        );
    }

    /// Regression (1.6): once a sleeping thread actually executes at `prev`, it
    /// must be removed from `propagated_sleep_steps` at `prev + 1`.
    #[test]
    fn test_propagate_sleep_wakes_thread_after_it_executes() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(0));
        path.record_access(0, 100, AccessKind::Read);
        assert_eq!(path.schedule(&[1], 1, 2), Some(1));
        path.record_access(1, 200, AccessKind::Read);
        path.insert_wakeup(0, 1);
        assert!(path.step());

        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(1));
        path.record_access(0, 200, AccessKind::Read);
        assert_eq!(path.schedule(&[0], 0, 2), Some(0));
        assert!(path.branches[1].propagated_sleep_steps.contains_key(&0));
        path.record_access(1, 100, AccessKind::Read);
        assert_eq!(path.schedule(&[0], 0, 2), Some(0));
        assert!(
            !path.branches[2].propagated_sleep_steps.contains_key(&0),
            "thread 0 executed at pos 1 and must not remain in propagated sleep set at pos 2"
        );
    }

    /// Regression (1.9): `schedule_preferred` must retain runnable wakeup-tree
    /// siblings and `fallback` even when `preemption_bound` is set.
    #[test]
    fn test_schedule_preferred_retains_siblings_and_fallback_with_preemption_bound() {
        let mut path = Path::new(Some(2), SearchStrategy::Dfs);
        let mut pending = WakeupTree::empty();
        pending.insert(&[0]); // Disabled at pos 0 below
        pending.insert(&[1, 2]);
        pending.insert(&[2, 1]);
        path.pending_wakeup_subtree = Some(pending);

        assert_eq!(path.schedule(&[1, 2], 1, 3), Some(1));
        assert!(
            path.branches[0].wakeup.contains_thread(2),
            "runnable sibling T2 must be retained in wakeup tree under preemption_bound"
        );
    }

    /// Regression (1.4): `add_conservative_wakeup` must not insert duplicate earlier
    /// wakeups when an eligible branch already has `thread_id` in its wakeup tree.
    #[test]
    fn test_add_conservative_wakeup_does_not_duplicate_earlier_branch() {
        let mut path = Path::new(Some(1), SearchStrategy::Dfs);
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(0));
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(0));
        path.insert_wakeup(2, 1); // out of bounds
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(0));
        path.insert_wakeup(2, 1);
        assert!(path.step());
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(0));
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(0));
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(1));
        assert_eq!(path.schedule(&[0, 1, 2], 1, 3), Some(1));
        assert_eq!(path.branches[2].preemptions, 1);
        assert_eq!(path.branches[3].preemptions, 1);

        path.insert_wakeup(2, 2);
        assert!(path.branches[2].wakeup.contains_thread(2));

        path.insert_wakeup(3, 2);
        assert!(
            !path.branches[1].wakeup.contains_thread(2),
            "add_conservative_wakeup should stop at pos 2 where T2 is already in wakeup"
        );
    }

    /// Second-pass regression (#11): `propagate_sleep` must wake a sleeping
    /// synchronizing step (e.g. LockAttempt with active_accesses={lock_L: Write})
    /// when `prev` executes a synchronizing step (e.g. LockRelease with empty
    /// active_accesses).
    #[test]
    fn test_propagate_sleep_wakes_sync_step_with_accesses_on_sync() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);

        // Exec 1: T0 runs LockAttempt(L, acquired=false) -> sync + Write(lock_L)
        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(0));
        path.record_access(0, 999, AccessKind::Write);
        path.mark_synchronization(0);
        assert_eq!(path.schedule(&[1], 1, 2), Some(1));
        path.mark_synchronization(1);
        path.insert_wakeup(0, 1);
        assert!(path.step());

        // Exec 2: T1 runs LockRelease(L) -> sync with empty active_accesses.
        // T0 is in branch[0].sleep with synchronization=true AND non-empty steps.
        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(1));
        path.mark_synchronization(0);
        assert_eq!(path.schedule(&[0], 0, 2), Some(0));

        assert!(
            !path.branches[1].propagated_sleep_steps.contains_key(&0),
            "T0's synchronizing LockAttempt must wake across T1's synchronizing LockRelease"
        );
    }

    /// Second-pass regression (MEDIUM #6): `bit_reversal_index` must yield a
    /// full permutation over `n` consecutive calls for non-power-of-two `n = 5`.
    #[test]
    fn test_bit_reversal_non_power_of_two_five_full_permutation() {
        let mut seen = Vec::new();
        for step in 0..5u64 {
            seen.push(bit_reversal_index(step, 0, 5));
        }
        let mut sorted = seen.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            vec![0, 1, 2, 3, 4],
            "bit_reversal_index(step, 0, 5) must cover all 5 indices without duplicates, got {seen:?}"
        );
    }

    /// Second-pass regression (MEDIUM #4): `compute_notdep` must treat
    /// `e_branch.synchronization` as non-commuting with `e_prime`.
    #[test]
    fn test_compute_notdep_respects_e_branch_synchronization() {
        use crate::access::AccessKind;
        let mut path = Path::new(None, SearchStrategy::Dfs);
        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(0));
        path.mark_synchronization(0);
        assert_eq!(path.schedule(&[1], 1, 2), Some(1));
        path.record_access(1, 50, AccessKind::Write);

        let (_notdep, commute) = path.compute_notdep(0, 1, 1);
        assert!(
            !commute,
            "compute_notdep must not report commute=true when e_branch performed a synchronization op"
        );
    }

    /// Regression (PR #293): under preemption bounding, `Path::step()`'s
    /// `collect_future` must not leak a thread's later step across an
    /// intervening step executed by a different thread into `ExploredStep.steps`.
    #[test]
    fn test_preemption_bound_collect_future_does_not_leak_post_intervention_steps() {
        const OBJ_A: u64 = 10;
        const OBJ_B: u64 = 20;
        const OBJ_C: u64 = 30;

        let mut path = Path::new(Some(2), SearchStrategy::Dfs);

        // Execute: pos 0 = T0 (Write OBJ_A), pos 1 = T2 (Write OBJ_B), pos 2 = T0 (Write OBJ_C).
        let mut guidance = WakeupTree::empty();
        guidance.insert(&[0, 2, 0]);
        path.pending_wakeup_subtree = Some(guidance);
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(0));
        path.record_access(0, OBJ_A, AccessKind::Write);
        assert_eq!(path.schedule(&[0, 1, 2], 0, 3), Some(2));
        path.record_access(1, OBJ_B, AccessKind::Write);
        assert_eq!(path.schedule(&[0, 1, 2], 2, 3), Some(0));
        path.record_access(2, OBJ_C, AccessKind::Write);

        // Backtrack to branch 0 and switch to T1. Popping pos 2 (T0: OBJ_C)
        // followed by intervening pos 1 (T2: OBJ_B) must not leak T0's
        // post-intervention access to OBJ_C into branch 0's ExploredStep.
        path.insert_wakeup(0, 1);
        assert!(path.step());
        assert_eq!(path.branches[0].active_thread, 1);

        let explored = path.branches[0]
            .explored_steps
            .get(&0)
            .expect("T0 must have an ExploredStep snapshot at branch 0 after backtracking to T1");
        assert!(
            !explored.steps.iter().any(|s| s.contains_key(&OBJ_C)),
            "T0's ExploredStep at branch 0 must not leak post-intervention access to OBJ_C across T2's step at branch 1; got {:?}",
            explored.steps
        );
    }

    /// Regression (PR #293): `propagate_sleep` must wake a sleeping step with
    /// `runnable_change = true` (even with non-empty independent accesses and
    /// `synchronization = false`, `opaque_sync = false`) when `prev_branch` has
    /// `opaque_sync = true` (`synchronization = false`).
    #[test]
    fn test_propagate_sleep_opaque_sync_vs_runnable_change() {
        let mut path = Path::new(None, SearchStrategy::Dfs);

        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(0));
        assert_eq!(path.schedule(&[0, 1], 0, 2), Some(0));

        // Configure branch 0 as T1 executing an opaque sync (synchronization = false).
        let mut step0_accesses = HashMap::new();
        step0_accesses.insert(100, AccessKind::Read);
        path.branches[0].active_thread = 1;
        path.branches[0].synchronization = false;
        path.branches[0].opaque_sync = true;
        path.branches[0].runnable_change = false;
        path.branches[0].active_accesses = HashMap::from([(200, AccessKind::Read)]);
        path.branches[0].sleep[0] = true;
        path.branches[0].explored_steps.insert(
            0,
            Arc::new(ExploredStep {
                steps: vec![step0_accesses],
                synchronization: false,
                opaque_sync: false,
                runnable_change: true,
                trace_status: TraceStatus::Complete,
            }),
        );

        path.propagate_sleep(1);

        assert!(
            !path.branches[1].propagated_sleep_steps.contains_key(&0),
            "sleeping step with runnable_change=true and non-empty independent accesses must wake across prev_branch with opaque_sync=true"
        );
    }
}
