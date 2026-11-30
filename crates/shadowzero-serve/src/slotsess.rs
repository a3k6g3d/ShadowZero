//! The session as `answer()` sees it, for one request: either the whole `GpuSession` (`Direct`, one request at a time, as ever) or a conversation slot of a pair that several requests
//! share (`Slot`; docs/PLAN_PAIR_PIPELINING_2026-11-19.md, P2).  A `Slot` handle calls what a speculation round needs one stage at a time, each under that stage's lock
//! (`dflash_draft`: the second stage; `snapshot_again`, `step_batch_verify(_top)` and `rollback`: the first stage's part, then the second's), so that while one request is in the
//! second stage another can be in the first; everything else (a prompt, a reset, a restore, a snapshot, a single-token step) takes both locks for the length of the call, and
//! `begin_exclusive` / `end_exclusive` hold both across several calls (the prompt phase of `answer`, which lends the expert cache).  The stages' slot is switched at the start of each
//! call (`activate_slot`), so a call always runs on its own conversation.

use shadowzero_cuda::session::{GpuSession, PairParts, Snapshot, VerifyTree, MAX_VERIFY};
use std::sync::{Mutex, MutexGuard};

fn lock(m: &Mutex<()>) -> MutexGuard<'_, ()> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

type VerifyBatchOut = (Vec<Vec<f32>>, Vec<Vec<(f32, u32)>>);

/// A pair taken apart for the requests that share it: the two stage locks and what `answer` asks the session that does not change.
pub struct SlotPair<'c, 'm> {
    parts: PairParts<'c, 'm>,
    a_lock: Mutex<()>,
    b_lock: Mutex<()>,
    pub slots: usize,
    capacity: usize,
    batch_max: usize,
    top_ok: bool,
    tree_ok: bool,
    has_mtp: bool,
    has_cert_head_proxy: bool,
    drafter_min_p: Option<f32>,
}

impl<'c, 'm> SlotPair<'c, 'm> {
    /// Takes `sess` (a pair with conversation slots) apart.  The caller must not use `sess` until the last handle is gone.
    pub fn new(sess: &mut GpuSession<'c, 'm>) -> Result<Self, String> {
        let slots = sess.slots();
        let has_cert_head_proxy = sess.has_cert_head_proxy();
        let parts = sess.parts()?;
        let (capacity, batch_max) = (sess.capacity(), sess.batch_max);
        let has_mtp = sess.mtp.is_some();
        let drafter_min_p = sess.drafter().map(|d| d.min_p);
        // SAFETY: nothing else is running yet.
        let top_ok = unsafe { parts.b() }.top_available(2);
        // SAFETY: nothing else is running yet.
        let tree_ok = unsafe { parts.a() }.tree_verify_available(2) && unsafe { parts.b() }.tree_verify_available(2);
        Ok(SlotPair { parts, a_lock: Mutex::new(()), b_lock: Mutex::new(()), slots, capacity, batch_max, top_ok, tree_ok, has_mtp, has_cert_head_proxy, drafter_min_p })
    }

    pub fn handle(&self, slot: usize) -> SlotHandle<'_, 'c, 'm> {
        assert!(slot < self.slots);
        SlotHandle { pair: self, slot, held: None, b_lease: None, pending_a_rb: None, times: [0.0; 4], lease_since: None, gave_up: 0, rounds: 0 }
    }
}

enum PendingRb {
    Linear(Vec<u32>),
    Tree(Vec<usize>, Vec<u32>),
}

pub struct SlotHandle<'a, 'c, 'm> {
    pair: &'a SlotPair<'c, 'm>,
    slot: usize,
    held: Option<(MutexGuard<'a, ()>, MutexGuard<'a, ()>)>,
    /// The second stage's lock, kept from a verify pass through the accept test, the rollback and the next draft until the next verify's first half (the engine's round, as the
    /// probe's second-stage section: the request that has just been in the second stage goes on with it, and releases it when it needs the first stage).  Taken second, after the
    /// first stage's, when both are needed; the first stage is only `try_lock`ed while this is held (`with_a`).
    b_lease: Option<MutexGuard<'a, ()>>,
    /// A rollback of this conversation whose second-stage half is done and whose first-stage half waits for the next `snapshot_again` (or `flush_round`): the first stage's work
    /// for the next round runs after the second stage's lease is given up, so that another request's second-stage pass is not held back by it (the probe's section order).
    pending_a_rb: Option<PendingRb>,
    /// `SHADOWZERO_SLOT_TIMES=1`: seconds waiting for the first / second stage's lock, holding the second stage's lease, inside the first stage's parts; leases given up for a busy first stage
    times: [f64; 4],
    lease_since: Option<std::time::Instant>,
    gave_up: usize,
    rounds: usize,
}

fn times_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHADOWZERO_SLOT_TIMES").is_ok_and(|v| v == "1"))
}

impl<'a, 'c, 'm> SlotHandle<'a, 'c, 'm> {
    /// `f` on the whole pair with this conversation active, both stage locks held (here, or by `begin_exclusive`).
    fn excl<R>(&mut self, f: impl FnOnce(&mut GpuSession<'c, 'm>) -> R) -> R {
        if self.pending_a_rb.take().is_some() {
            // a path of `answer` that does not flush the round (it should: `flush_round`): the first stage would be one rollback behind the second
            eprintln!("shadowzero serve: slot {}: a rollback of the first stage was still pending at a whole-pair call", self.slot);
        }
        self.b_lease = None; // the lock order is the first stage's, then the second's
        let guards = if self.held.is_none() { Some((lock(&self.pair.a_lock), lock(&self.pair.b_lock))) } else { None };
        // SAFETY: both stage locks are held, so no other thread is inside either stage.
        let (a, b) = unsafe { (self.pair.parts.a(), self.pair.parts.b()) };
        b.section_begin();
        a.section_begin();
        a.activate(self.slot);
        let r = f(a);
        drop(guards);
        r
    }

    pub fn begin_exclusive(&mut self) {
        if self.held.is_none() {
            self.held = Some((lock(&self.pair.a_lock), lock(&self.pair.b_lock)));
        }
    }

    pub fn end_exclusive(&mut self) {
        self.held = None;
        self.drop_lease();
        self.pending_a_rb = None;
        if times_on() && self.rounds > 0 {
            eprintln!("slot {}: {} rounds; waiting for the first stage {:.2} s, for the second {:.2} s; second stage held {:.2} s; inside the first stage {:.2} s; leases given up {}",
                      self.slot, self.rounds, self.times[0], self.times[1], self.times[2], self.times[3], self.gave_up);
            self.times = [0.0; 4];
            self.gave_up = 0;
            self.rounds = 0;
        }
    }

    /// `f` on the first stage alone, this conversation active there.  With the second stage's lease held the first stage is only tried: when another request is in it, the lease is
    /// given back first (that request may be waiting for the second stage before it leaves the first), then the first stage is waited for.
    fn drop_lease(&mut self) {
        if self.b_lease.take().is_some() {
            if let Some(t) = self.lease_since.take() {
                self.times[2] += t.elapsed().as_secs_f64();
            }
        }
    }

    fn with_a<R>(&mut self, f: impl FnOnce(&mut GpuSession<'c, 'm>) -> R) -> R {
        let t_a = std::time::Instant::now();
        let _g = if self.held.is_some() {
            None
        } else if self.b_lease.is_some() {
            match self.pair.a_lock.try_lock() {
                Ok(g) => Some(g),
                Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => {
                    self.gave_up += 1;
                    self.drop_lease();
                    Some(lock(&self.pair.a_lock))
                }
            }
        } else {
            Some(lock(&self.pair.a_lock))
        };
        if times_on() {
            self.times[0] += t_a.elapsed().as_secs_f64();
        }
        // SAFETY: the first stage's lock is held (here or by `begin_exclusive`).
        let a = unsafe { self.pair.parts.a() };
        a.section_begin();
        a.activate_slot(self.slot);
        let t_in = std::time::Instant::now();
        let r = f(a);
        if times_on() {
            self.times[3] += t_in.elapsed().as_secs_f64();
        }
        r
    }

    /// The second stage with this conversation active, its lock kept (leased) until the next verify pass's first half or the end of the request.
    fn lease_b(&mut self) -> &'a mut GpuSession<'c, 'm> {
        if self.held.is_none() && self.b_lease.is_none() {
            let t = std::time::Instant::now();
            self.b_lease = Some(lock(&self.pair.b_lock));
            if times_on() {
                self.times[1] += t.elapsed().as_secs_f64();
                self.lease_since = Some(std::time::Instant::now());
            }
        }
        // SAFETY: the second stage's lock is held (leased here or by `begin_exclusive`); the lease is only given up between calls.
        let b = unsafe { self.pair.parts.b() };
        b.section_begin();
        b.activate_slot(self.slot);
        b
    }

    fn verify(&mut self, tokens: &[u32], top: bool, need_k: usize) -> VerifyBatchOut {
        // another request may use the second stage while this one's first half runs
        self.drop_lease();
        self.rounds += 1;
        let src = self.with_a(|a| a.stage_a_verify(tokens));
        self.lease_b().stage_b_verify_k(src, tokens, top, need_k)
    }

    fn verify_tree(&mut self, tokens: &[u32], tree: VerifyTree, top: bool, need_k: usize) -> VerifyBatchOut {
        self.drop_lease();
        self.rounds += 1;
        let src = self.with_a(|a| a.stage_a_verify_tree(tokens, tree));
        self.lease_b().stage_b_verify_tree_k(src, tokens, tree, top, need_k)
    }

    fn snapshot_again(&mut self, snap: &mut Snapshot<'c>) -> Result<(), String> {
        if self.held.is_some() {
            return self.excl(|a| a.snapshot_again(snap));
        }
        let ps = snap.peer_mut().ok_or("the snapshot of a pair has no second stage")?;
        self.lease_b().snapshot_again_local(ps)?;
        // the second stage is free for another request while the first stage does its part (a deferred rollback, then the snapshot)
        self.drop_lease();
        let pending = self.pending_a_rb.take();
        self.with_a(|a| {
            match pending {
                Some(PendingRb::Linear(kept)) if !a.rollback_replay_local(snap, &kept)? => {
                    return Err("rollback: the first stage did not record the pass the second stage replayed".to_string());
                }
                Some(PendingRb::Tree(rows, kept)) if !a.rollback_replay_tree_local(snap, &rows, &kept)? => {
                    return Err("rollback_tree: the first stage did not record the pass the second stage replayed".to_string());
                }
                _ => {}
            }
            a.snapshot_again_local(snap)
        })
    }

    /// Applies a deferred rollback now (the end of a request's rounds, or a step that is not a round): `snap` is the round's snapshot.
    fn flush_round(&mut self, snap: Option<&Snapshot<'c>>) -> Result<(), String> {
        let Some(pending) = self.pending_a_rb.take() else { return Ok(()) };
        let snap = snap.ok_or("a rollback is pending but the round has no snapshot")?;
        self.b_lease = None;
        match pending {
            PendingRb::Linear(kept) => {
                if !self.with_a(|a| a.rollback_replay_local(snap, &kept))? {
                    return Err("rollback: the first stage did not record the pass the second stage replayed".into());
                }
            }
            PendingRb::Tree(rows, kept) => {
                if !self.with_a(|a| a.rollback_replay_tree_local(snap, &rows, &kept))? {
                    return Err("rollback_tree: the first stage did not record the pass the second stage replayed".into());
                }
            }
        }
        Ok(())
    }

    fn rollback(&mut self, snap: &Snapshot<'c>, kept: &[u32]) -> Result<(), String> {
        if self.held.is_some() {
            return self.excl(|a| a.rollback(snap, kept));
        }
        let ps = snap.peer().ok_or("the snapshot of a pair has no second stage")?;
        if self.lease_b().rollback_replay_local(ps, kept)? {
            // the first stage replays the same tokens with the next snapshot, after the second stage's lease is given up
            self.pending_a_rb = Some(PendingRb::Linear(kept.to_vec()));
            return Ok(());
        }
        // the pass did not record them: the whole pair goes back and reads the kept tokens again (the second stage has restored already: once more is harmless)
        self.excl(|a| a.rollback(snap, kept))
    }

    fn rollback_tree(&mut self, snap: &Snapshot<'c>, kept_rows: &[usize], kept_toks: &[u32]) -> Result<(), String> {
        if self.held.is_some() {
            return self.excl(|a| a.rollback_tree(snap, kept_rows, kept_toks));
        }
        let ps = snap.peer().ok_or("the snapshot of a pair has no second stage")?;
        if self.lease_b().rollback_replay_tree_local(ps, kept_rows, kept_toks)? {
            self.pending_a_rb = Some(PendingRb::Tree(kept_rows.to_vec(), kept_toks.to_vec()));
            return Ok(());
        }
        self.excl(|a| a.rollback_tree(snap, kept_rows, kept_toks))
    }
}

/// What `answer()` calls on its session.
pub enum SessApi<'a, 'c, 'm> {
    Direct(&'a mut GpuSession<'c, 'm>),
    Slot(SlotHandle<'a, 'c, 'm>),
}

macro_rules! both {
    ($self:ident, $s:ident => $direct:expr, $h:ident => $slot:expr) => {
        match $self {
            SessApi::Direct($s) => $direct,
            SessApi::Slot($h) => $slot,
        }
    };
}

impl<'a, 'c, 'm> SessApi<'a, 'c, 'm> {
    pub fn capacity(&self) -> usize {
        both!(self, s => s.capacity(), h => h.pair.capacity)
    }
    /// The rows a pass may have now: it grows when a long prompt has lent the expert cache and the KV tail (`lend_cache`), so it is read off the session, not remembered.
    pub fn batch_rows(&mut self) -> usize {
        both!(self, s => s.batch_rows(), h => h.excl(|a| a.batch_rows()))
    }
    pub fn has_cert_head_proxy(&self) -> bool {
        both!(self, s => s.has_cert_head_proxy(), h => h.pair.has_cert_head_proxy)
    }
    pub fn has_mtp(&self) -> bool {
        both!(self, s => s.mtp.is_some(), h => h.pair.has_mtp)
    }
    pub fn has_drafter(&self) -> bool {
        both!(self, s => s.drafter().is_some(), h => h.pair.drafter_min_p.is_some())
    }
    pub fn drafter_min_p(&self) -> Option<f32> {
        both!(self, s => s.drafter().map(|d| d.min_p), h => h.pair.drafter_min_p)
    }
    pub fn tokens(&mut self) -> Vec<u32> {
        both!(self, s => s.tokens().to_vec(), h => h.excl(|a| a.tokens().to_vec()))
    }
    pub fn reset(&mut self) {
        both!(self, s => s.reset(), h => { h.pending_a_rb = None; h.excl(|a| a.reset()) })
    }
    pub fn step(&mut self, token: u32) -> Vec<f32> {
        both!(self, s => s.step(token), h => h.excl(|a| a.step(token)))
    }
    pub fn step_top(&mut self, token: u32) -> Option<Vec<(f32, u32)>> {
        self.step_top_k(token, 64)
    }
    pub fn step_top_k(&mut self, token: u32, need_k: usize) -> Option<Vec<(f32, u32)>> {
        both!(self, s => s.step_top_k(token, need_k), h => h.excl(|a| a.step_top_k(token, need_k)))
    }
    pub fn step_batch(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        both!(self, s => s.step_batch(tokens), h => h.excl(|a| a.step_batch(tokens)))
    }
    pub fn step_batch_last(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        both!(self, s => s.step_batch_last(tokens), h => h.excl(|a| a.step_batch_last(tokens)))
    }
    pub fn prefill_batch(&mut self, tokens: &[u32]) {
        both!(self, s => s.prefill_batch(tokens), h => h.excl(|a| a.prefill_batch(tokens)))
    }
    pub fn step_batch_verify(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        match self {
            SessApi::Direct(s) => s.step_batch_verify(tokens),
            SessApi::Slot(h) if h.held.is_some() || tokens.len() > MAX_VERIFY || tokens.len() > h.pair.batch_max => h.excl(|a| a.step_batch_verify(tokens)),
            SessApi::Slot(h) => h.verify(tokens, false, 64).0,
        }
    }
    pub fn step_batch_verify_top(&mut self, tokens: &[u32]) -> Option<Vec<Vec<(f32, u32)>>> {
        self.step_batch_verify_top_k(tokens, 64)
    }
    pub fn step_batch_verify_top_k(&mut self, tokens: &[u32], need_k: usize) -> Option<Vec<Vec<(f32, u32)>>> {
        match self {
            SessApi::Direct(s) => s.step_batch_verify_top_k(tokens, need_k),
            SessApi::Slot(h) if h.held.is_some() => h.excl(|a| a.step_batch_verify_top_k(tokens, need_k)),
            SessApi::Slot(h) => {
                if !h.pair.top_ok || !(2..=MAX_VERIFY.min(h.pair.batch_max)).contains(&tokens.len()) {
                    return None;
                }
                Some(h.verify(tokens, true, need_k).1)
            }
        }
    }
    pub fn tree_verify_available(&self, m: usize) -> bool {
        both!(self, s => s.tree_verify_available(m), h => h.pair.tree_ok && (2..=MAX_VERIFY.min(h.pair.batch_max)).contains(&m))
    }
    pub fn step_batch_verify_tree(&mut self, tokens: &[u32], tree: VerifyTree) -> Vec<Vec<f32>> {
        match self {
            SessApi::Direct(s) => s.step_batch_verify_tree(tokens, tree),
            SessApi::Slot(h) if h.held.is_some() || tokens.len() > MAX_VERIFY || tokens.len() > h.pair.batch_max => h.excl(|a| a.step_batch_verify_tree(tokens, tree)),
            SessApi::Slot(h) => h.verify_tree(tokens, tree, false, 64).0,
        }
    }
    pub fn step_batch_verify_tree_top_k(&mut self, tokens: &[u32], tree: VerifyTree, need_k: usize) -> Option<Vec<Vec<(f32, u32)>>> {
        match self {
            SessApi::Direct(s) => s.step_batch_verify_tree_top_k(tokens, tree, need_k),
            SessApi::Slot(h) if h.held.is_some() => h.excl(|a| a.step_batch_verify_tree_top_k(tokens, tree, need_k)),
            SessApi::Slot(h) => {
                if !h.pair.top_ok || !h.pair.tree_ok || !(2..=MAX_VERIFY.min(h.pair.batch_max)).contains(&tokens.len()) {
                    return None;
                }
                Some(h.verify_tree(tokens, tree, true, need_k).1)
            }
        }
    }
    pub fn snapshot(&mut self, with_kv: bool) -> Result<Snapshot<'c>, String> {
        both!(self, s => s.snapshot(with_kv), h => h.excl(|a| a.snapshot(with_kv)))
    }
    pub fn snapshot_to(&mut self, with_kv: bool, host: bool) -> Result<Snapshot<'c>, String> {
        both!(self, s => s.snapshot_to(with_kv, host), h => h.excl(|a| a.snapshot_to(with_kv, host)))
    }
    pub fn snapshot_again(&mut self, snap: &mut Snapshot<'c>) -> Result<(), String> {
        both!(self, s => s.snapshot_again(snap), h => h.snapshot_again(snap))
    }
    pub fn restore_conv(&mut self, snap: &Snapshot<'c>) -> Result<(), String> {
        both!(self, s => s.restore_conv(snap), h => h.excl(|a| a.restore_conv(snap)))
    }
    pub fn rollback(&mut self, snap: &Snapshot<'c>, kept: &[u32]) -> Result<(), String> {
        both!(self, s => s.rollback(snap, kept), h => h.rollback(snap, kept))
    }
    pub fn rollback_tree(&mut self, snap: &Snapshot<'c>, kept_rows: &[usize], kept_toks: &[u32]) -> Result<(), String> {
        both!(self, s => s.rollback_tree(snap, kept_rows, kept_toks), h => h.rollback_tree(snap, kept_rows, kept_toks))
    }
    pub fn restore_cache(&mut self) {
        both!(self, s => s.restore_cache(), h => h.excl(|a| a.restore_cache()))
    }
    pub fn lend_cache(&mut self, long: bool) -> bool {
        both!(self, s => s.lend_cache(long), h => h.excl(|a| a.lend_cache(long)))
    }
    pub fn hint_prompt(&mut self, n: usize) {
        both!(self, s => s.hint_prompt(n), h => h.excl(|a| a.hint_prompt(n)))
    }
    pub fn release_ram(&mut self, bytes: usize, why: &str) -> usize {
        both!(self, s => s.release_ram(bytes, why), h => h.excl(|a| a.release_ram(bytes, why)))
    }
    pub fn set_pictures(&mut self, pics: Vec<(usize, usize, usize, std::sync::Arc<Vec<f32>>)>) {
        both!(self, s => s.set_pictures(pics), h => h.excl(|a| a.set_pictures(pics)))
    }
    pub fn note_verify(&mut self, keep: usize, m: usize) {
        match self {
            SessApi::Direct(s) => s.note_verify(keep, m),
            SessApi::Slot(_) => {} // the speculation statistics of the one-request mode (SHADOWZERO_SPEC_BYTES)
        }
    }
    pub fn mtp_draft(&mut self, next: u32, k: usize, min_p: f32) -> Vec<u32> {
        match self {
            SessApi::Direct(s) => s.mtp_draft(next, k, min_p),
            SessApi::Slot(_) => Vec::new(), // conversation slots do not go with the MTP head
        }
    }
    pub fn dflash_draft(&mut self, next: u32, k: usize, min_p: f32) -> Vec<u32> {
        both!(self, s => s.dflash_draft(next, k, min_p), h => h.lease_b().dflash_draft(next, k, min_p))
    }
    pub fn dflash_draft_scored(&mut self, next: u32, k: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        both!(self, s => s.dflash_draft_scored(next, k), h => h.lease_b().dflash_draft_scored(next, k))
    }
    pub fn dflash_draft_scored_branch(&mut self, next: u32, k: usize) -> shadowzero_cuda::dflash::SampledDraft {
        both!(self, s => s.dflash_draft_scored_branch(next, k), h => h.lease_b().dflash_draft_scored_branch(next, k))
    }
    pub fn dflash_draft_sampled(&mut self, next: u32, k: usize, opts: shadowzero_cuda::dflash::DraftSampleOpts) -> shadowzero_cuda::dflash::SampledDraft {
        both!(self, s => s.dflash_draft_sampled(next, k, opts), h => h.lease_b().dflash_draft_sampled(next, k, opts))
    }
    /// The first stage's half of the last rollback, if it is still to do: `snap` is the snapshot the round's rollbacks go back to.  `answer` calls it where the rounds end and before a
    /// step that is not a round (a no-op for a whole session).
    pub fn flush_round(&mut self, snap: Option<&Snapshot<'c>>) -> Result<(), String> {
        match self {
            SessApi::Direct(_) => Ok(()),
            SessApi::Slot(h) => h.flush_round(snap),
        }
    }
    /// Holds both stages across the following calls (a no-op for a whole session).
    pub fn begin_exclusive(&mut self) {
        if let SessApi::Slot(h) = self {
            h.begin_exclusive();
        }
    }
    pub fn end_exclusive(&mut self) {
        if let SessApi::Slot(h) = self {
            h.end_exclusive();
        }
    }
    /// `f` on the whole session (this conversation active, both stages held): for what is read off the session between requests.
    pub fn with_session<R>(&mut self, f: impl FnOnce(&mut GpuSession<'c, 'm>) -> R) -> R {
        both!(self, s => f(s), h => h.excl(f))
    }
}
