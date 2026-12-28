//! Shared object tracking for DPOR.
//!
//! Tracks per-thread access history to each shared object. This is the
//! concrete implementation of the dependency relation used for race detection.
//! Paper: two events are **dependent** when they access the same object and
//! at least one is a write (JACM'17 Section 3.3 p.13-14). Independent events
//! can be reordered without changing the resulting state (Def 3.3).

use crate::access::{Access, AccessKind};

/// Opaque integer ID for shared objects.
pub type ObjectId = u64;

/// Earliest and latest access of one kind by one thread.
///
/// Most recording modes keep a single access (`last == None`). Span recording
/// keeps both endpoints when they occur at distinct scheduling steps: the
/// earliest access gives the most useful wakeup tree insertion point for
/// read-then-write patterns (e.g. between a SELECT and UPDATE in a
/// transaction), while the latest access is required for soundness — a later
/// read (e.g. a SELECT *after* an UPDATE on the same row) must still race with
/// other threads' writes. When two span accesses occur at the same `path_id`
/// (e.g. separated by an in-step `LockRelease`), the later access supersedes
/// `first` because its vector clock is monotonically `>=` the earlier one.
#[derive(Clone, Debug)]
struct AccessSpan {
    first: Access,
    last: Option<Access>,
}

impl AccessSpan {
    fn new(access: Access) -> Self {
        Self { first: access, last: None }
    }

    /// Iterate the distinct accesses in this span.
    fn entries(&self) -> impl Iterator<Item = &Access> {
        std::iter::once(&self.first).chain(self.last.as_ref())
    }

    /// Whether this span contains an access at `path_id` whose vector clock is
    /// `>=` `other.dpor_vv` (so any race with `other` is also a race with it).
    fn dominates(&self, other: &Access) -> bool {
        self.entries().any(|a| {
            a.path_id == other.path_id
                && other.dpor_vv.partial_le(&a.dpor_vv)
                && (!other.is_attribute || a.is_attribute)
        })
    }
}

/// Tracks per-thread accesses to a shared object for DPOR.
///
/// Indexed by dense `thread_id` in `Vec<Option<AccessSpan>>` for deterministic
/// iteration order and zero-hash hot-path lookup.
///
/// Maintains per-thread spans of read and write accesses. A **Write** by
/// another thread depends on *both* the reads and the writes from each other
/// thread, because the wakeup tree insertions differ: inserting at a read
/// position allows the scheduler to interleave between a read and a subsequent
/// write on the same object (TOCTOU bugs), while inserting at the write
/// position only reorders complete read-write pairs.
#[derive(Clone, Debug)]
pub struct ObjectState {
    /// Per-thread read access span.
    per_thread_read: Vec<Option<AccessSpan>>,
    /// Per-thread write access span.
    per_thread_write: Vec<Option<AccessSpan>>,
    /// Per-thread weak-write access span.
    per_thread_weak_write: Vec<Option<AccessSpan>>,
    /// Per-thread weak-read access span.
    per_thread_weak_read: Vec<Option<AccessSpan>>,
}

impl ObjectState {
    pub fn new() -> Self {
        Self {
            per_thread_read: Vec::new(),
            per_thread_write: Vec::new(),
            per_thread_weak_write: Vec::new(),
            per_thread_weak_read: Vec::new(),
        }
    }

    fn slots_for_kind(&self, kind: AccessKind) -> &[Option<AccessSpan>] {
        match kind {
            AccessKind::Read => &self.per_thread_read,
            AccessKind::Write => &self.per_thread_write,
            AccessKind::WeakWrite => &self.per_thread_weak_write,
            AccessKind::WeakRead => &self.per_thread_weak_read,
        }
    }

    fn slots_for_mut(&mut self, kind: AccessKind) -> &mut Vec<Option<AccessSpan>> {
        match kind {
            AccessKind::Read => &mut self.per_thread_read,
            AccessKind::Write => &mut self.per_thread_write,
            AccessKind::WeakWrite => &mut self.per_thread_weak_write,
            AccessKind::WeakRead => &mut self.per_thread_weak_read,
        }
    }

    /// Visit all accesses that `kind` by `current_thread` depends on, in
    /// deterministic `(AccessKind::ALL, thread_id)` order without allocating.
    ///
    /// An access at `(thread, path_id)` is skipped as dominated only if an
    /// earlier conflicting kind already recorded an access at the same
    /// `(thread, path_id)` with vector clock `>=` this access's vector clock
    /// (so every race with this access is also caught by the dominating one).
    pub fn for_each_dependent_access<'a>(&'a self, kind: AccessKind, current_thread: usize, mut f: impl FnMut(&'a Access)) {
        for (index, previous_kind) in AccessKind::ALL.into_iter().enumerate() {
            if !kind.conflicts(previous_kind) {
                continue;
            }
            for (thread, slot) in self.slots_for_kind(previous_kind).iter().enumerate() {
                if thread == current_thread {
                    continue;
                }
                let Some(span) = slot else { continue };
                for access in span.entries() {
                    let dominated = AccessKind::ALL[..index].iter().any(|prior_kind| {
                        kind.conflicts(*prior_kind)
                            && self
                                .slots_for_kind(*prior_kind)
                                .get(thread)
                                .and_then(Option::as_ref)
                                .is_some_and(|prior_span| prior_span.dominates(access))
                    });
                    if !dominated {
                        f(access);
                    }
                }
            }
        }
    }

    /// Returns all accesses that `kind` by `current_thread` depends on.
    pub fn dependent_accesses(&self, kind: AccessKind, current_thread: usize) -> Vec<&Access> {
        let mut result = Vec::new();
        self.for_each_dependent_access(kind, current_thread, |access| result.push(access));
        result
    }

    /// Record the **latest** access per thread (single-entry semantics):
    /// each new access replaces the previous one, unless an out-of-order pinned
    /// report arrives with an older `path_id`.
    pub fn record_access(&mut self, mut access: Access, kind: AccessKind) {
        let thread_id = access.thread_id;
        let slots = self.slots_for_mut(kind);
        if thread_id >= slots.len() {
            slots.resize(thread_id + 1, None);
        }
        if let Some(existing) = &slots[thread_id] {
            if access.path_id < existing.first.path_id {
                return;
            }
            if existing.first.path_id == access.path_id {
                access.is_attribute |= existing.first.is_attribute;
            }
        }
        slots[thread_id] = Some(AccessSpan::new(access));
    }

    /// Like [`record_access`] but tracks both the earliest and latest access
    /// per thread. Keeping only either endpoint is unsound whenever a thread
    /// can touch the same object twice: for synced I/O (SQL/Redis) a thread
    /// that writes a row and later reads it back (UPDATE ... ; SELECT ...)
    /// would drop the later read, and for Python memory a second
    /// `LOAD_GLOBAL` of the same name would drop the re-read.
    pub fn record_access_span(&mut self, mut access: Access, kind: AccessKind) {
        let thread_id = access.thread_id;
        let slots = self.slots_for_mut(kind);
        if thread_id >= slots.len() {
            slots.resize(thread_id + 1, None);
        }
        match &mut slots[thread_id] {
            Some(span) => {
                if access.path_id < span.first.path_id {
                    let prev_first = std::mem::replace(&mut span.first, access);
                    if span.last.is_none() {
                        span.last = Some(prev_first);
                    }
                } else if span.first.path_id == access.path_id {
                    access.is_attribute |= span.first.is_attribute;
                    span.first = access;
                } else if span.last.as_ref().is_none_or(|last| access.path_id >= last.path_id) {
                    if let Some(last) = &span.last {
                        if last.path_id == access.path_id {
                            access.is_attribute |= last.is_attribute;
                        }
                    }
                    span.last = Some(access);
                }
            }
            slot @ None => {
                *slot = Some(AccessSpan::new(access));
            }
        }
    }
}

impl Default for ObjectState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vv::VersionVec;

    /// Second-pass regression (#13): updating `span.first` on an out-of-order
    /// pinned report at `span.first.path_id` must NOT discard `span.last`.
    #[test]
    fn test_record_access_span_preserves_last_on_out_of_order_first_update() {
        let mut state = ObjectState::new();
        let vv0 = VersionVec::new(2);
        let mut vv2 = VersionVec::new(2);
        vv2.increment(0);

        state.record_access_span(Access::new(0, vv0.clone(), 0), AccessKind::Read);
        state.record_access_span(Access::new(2, vv2, 0), AccessKind::Read);
        // Out-of-order delayed report pinned to path_id=0 arrives after path_id=2.
        state.record_access_span(Access::new(0, vv0, 0), AccessKind::Read);

        let deps = state.dependent_accesses(AccessKind::Write, 1);
        let pids: Vec<usize> = deps.iter().map(|a| a.path_id).collect();
        assert!(
            pids.contains(&2),
            "span.last (path_id=2) must not be wiped out by pinned report at path_id=0; got {pids:?}"
        );
    }

    /// Second-pass regression (MEDIUM #7f): `record_access` must not overwrite
    /// a newer `path_id` when an out-of-order pinned report arrives with an older `path_id`.
    #[test]
    fn test_record_access_ignores_older_path_id() {
        let mut state = ObjectState::new();
        let mut vv2 = VersionVec::new(2);
        vv2.increment(0);
        let vv0 = VersionVec::new(2);

        state.record_access(Access::new(2, vv2, 0), AccessKind::Write);
        state.record_access(Access::new(0, vv0, 0), AccessKind::Write);

        let deps = state.dependent_accesses(AccessKind::Read, 1);
        assert_eq!(
            deps.first().map(|a| a.path_id),
            Some(2),
            "older out-of-order path_id=0 must not overwrite newer path_id=2"
        );
    }

    /// Regression (PR #293): recording a non-attribute access at the same `path_id`
    /// as an existing attribute access must preserve `is_attribute == true` in both
    /// `record_access` and `record_access_span` (for both `first` and `last`).
    #[test]
    fn test_record_access_and_span_preserve_is_attribute_true_on_same_path_id() {
        let vv0 = VersionVec::new(2);
        let mut vv2 = VersionVec::new(2);
        vv2.increment(0);

        // 1. record_access at path_id=0
        let mut single = ObjectState::new();
        single.record_access(Access::with_attribute(0, vv0.clone(), 0, true), AccessKind::Write);
        single.record_access(Access::with_attribute(0, vv0.clone(), 0, false), AccessKind::Write);
        let single_ok = single
            .dependent_accesses(AccessKind::Read, 1)
            .first()
            .is_some_and(|a| a.path_id == 0 && a.is_attribute);

        // 2. record_access_span first at path_id=0
        let mut span = ObjectState::new();
        span.record_access_span(Access::with_attribute(0, vv0.clone(), 0, true), AccessKind::Write);
        span.record_access_span(Access::with_attribute(0, vv0.clone(), 0, false), AccessKind::Write);
        let span_first_ok = span
            .dependent_accesses(AccessKind::Read, 1)
            .iter()
            .find(|a| a.path_id == 0)
            .is_some_and(|a| a.is_attribute);

        // 3. record_access_span last at path_id=2
        span.record_access_span(Access::with_attribute(2, vv2.clone(), 0, true), AccessKind::Write);
        span.record_access_span(Access::with_attribute(2, vv2.clone(), 0, false), AccessKind::Write);
        let span_last_ok = span
            .dependent_accesses(AccessKind::Read, 1)
            .iter()
            .find(|a| a.path_id == 2)
            .is_some_and(|a| a.is_attribute);

        assert_eq!(
            (single_ok, span_first_ok, span_last_ok),
            (true, true, true),
            "is_attribute=true must be preserved on same-path_id updates: record_access={single_ok}, span.first={span_first_ok}, span.last={span_last_ok}"
        );
    }
}
