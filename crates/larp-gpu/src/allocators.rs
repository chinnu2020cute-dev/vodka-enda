//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and kept for the next
//! thread that needs one. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: direct lists, copy queue lists, compute queue lists,
/// and bulk direct lists for large texture uploads.
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
pub(crate) const BULK_DIRECT: usize = 3;
const NUM_KINDS: usize = 4;
const KINDS: [D3D12_COMMAND_LIST_TYPE; NUM_KINDS] = [
    D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_COMPUTE,
    D3D12_COMMAND_LIST_TYPE_DIRECT,
];

/// Maximum command lists opened on one allocator per `Reset` cycle.
/// AMD RDNA 4 drivers spin for ~5-7.5 ms when an allocator exceeds its
/// initial 16-chunk slab; heavy worker draw lists can span 2 chunks and
/// bulk texture upload lists can span several, so cap at 10 (1 for bulk).
const MAX_OPENS_PER_RESET: u32 = 10;
const MAX_BULK_OPENS_PER_RESET: u32 = 1;

fn parse_alloc_switch(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether command allocators reset asynchronously on `larp-alloc-reset-{0,1}`
/// and rotate within their initial slab cap (`LARP_ALLOC_ASYNC_RESET`, default
/// on; `0`/`off`/`false`/`no` restores synchronous reset and unbounded opens).
fn async_reset_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_alloc_switch(std::env::var("LARP_ALLOC_ASYNC_RESET").ok().as_deref()))
}

/// Whether startup pre-creates and touches command allocators on `larp-prewarm-aux`
/// (`LARP_ALLOC_PREWARM`, default on; `0`/`off`/`false`/`no` disables prewarm).
fn alloc_prewarm_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_alloc_switch(std::env::var("LARP_ALLOC_PREWARM").ok().as_deref()))
}

#[inline]
fn max_opens_for_with(kind: usize, enabled: bool) -> u32 {
    if !enabled {
        u32::MAX
    } else if kind == BULK_DIRECT {
        MAX_BULK_OPENS_PER_RESET
    } else {
        MAX_OPENS_PER_RESET
    }
}

#[inline]
fn max_opens_for(kind: usize) -> u32 {
    max_opens_for_with(kind, async_reset_enabled())
}

#[inline]
fn can_open_more(kind: usize, opens: u32) -> bool {
    opens < max_opens_for(kind)
}

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    opens: AtomicU32,
    /// An exclusive native recording. Check busy allocators without
    /// acquiring their lease-state locks.
    recording: AtomicBool,
    state: Mutex<State>,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// In a thread's allocators for the frame ([`Taken`]): lists may still
    /// be opened on it.
    taken: bool,
    /// The last frame a list was opened on it, for the counts.
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            self.pooled.recording.store(false, Release);
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            self.pooled.recording.store(false, Release);
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

struct ResetState<T> {
    free: [Vec<T>; NUM_KINDS],
    pending: [VecDeque<T>; NUM_KINDS],
    in_flight: [usize; NUM_KINDS],
}

/// Coordinates already-reset allocators with those queued for background reset.
struct ResetQueue<T> {
    state: Mutex<ResetState<T>>,
    work: Condvar,
    ready: Condvar,
}

enum Take<T> {
    Free(T),
    Pending(T),
    Empty,
}

impl<T> ResetQueue<T> {
    const fn new() -> Self {
        Self {
            state: Mutex::new(ResetState {
                free: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                pending: [VecDeque::new(), VecDeque::new(), VecDeque::new(), VecDeque::new()],
                in_flight: [0; NUM_KINDS],
            }),
            work: Condvar::new(),
            ready: Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ResetState<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn free_len(&self) -> usize {
        self.lock().free.iter().map(Vec::len).sum()
    }

    fn free_len_of(&self, kind: usize) -> usize {
        self.lock().free[kind].len()
    }

    fn push_free(&self, kind: usize, item: T) {
        let mut state = self.lock();
        state.free[kind].push(item);
        self.ready.notify_all();
    }

    fn enqueue(&self, kind: usize, item: T) {
        let mut state = self.lock();
        state.pending[kind].push_back(item);
        self.work.notify_one();
    }

    fn pop_work(&self) -> (usize, T) {
        let mut state = self.lock();
        loop {
            for kind in 0..NUM_KINDS {
                if let Some(item) = state.pending[kind].pop_front() {
                    state.in_flight[kind] += 1;
                    return (kind, item);
                }
            }
            state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn finish_work(&self, kind: usize, item: T) {
        let mut state = self.lock();
        state.free[kind].push(item);
        state.in_flight[kind] = state.in_flight[kind].saturating_sub(1);
        self.ready.notify_all();
    }

    fn take(&self, kind: usize, wait_limit: Duration, steal_pending: bool) -> Take<T> {
        let deadline = Instant::now() + wait_limit;
        let mut state = self.lock();
        loop {
            if let Some(item) = state.free[kind].pop() {
                return Take::Free(item);
            }
            if !wait_limit.is_zero()
                && (state.in_flight[kind] > 0 || !state.pending[kind].is_empty())
                && let Some(remaining) = deadline.checked_duration_since(Instant::now())
            {
                let (next, _) = self.ready.wait_timeout(state, remaining).unwrap_or_else(|e| e.into_inner());
                state = next;
                continue;
            }
            if steal_pending && let Some(item) = state.pending[kind].pop_front() {
                return Take::Pending(item);
            }
            return Take::Empty;
        }
    }
}

/// Allocators reset or waiting for reset, by kind.
static POOL: ResetQueue<Arc<Pooled>> = ResetQueue::new();

fn reset_allocator(pooled: &Pooled) {
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    pooled.opens.store(0, Relaxed);
    COUNTS[RESET].fetch_add(1, Relaxed);
}

/// Pre-creates and touches command allocators on the startup prewarm thread so
/// hot frames do not create cold allocators behind `CreateHeap`.
pub(crate) fn prewarm(device: &ID3D12Device) {
    if !alloc_prewarm_enabled() {
        return;
    }
    const TARGETS: [(usize, usize); 3] = [(DIRECT, 240), (COPY, 20), (BULK_DIRECT, 144)];
    let started = Instant::now();
    let mut made = 0usize;
    for (kind, target) in TARGETS {
        let Ok(list) = closed_list(kind, device) else {
            continue;
        };
        while POOL.free_len_of(kind) < target {
            // SAFETY: plain object creation.
            let Ok(allocator) = (unsafe { device.CreateCommandAllocator::<ID3D12CommandAllocator>(KINDS[kind]) }) else {
                break;
            };
            // SAFETY: `list` is freshly closed and never submitted, so resetting
            // `allocator` immediately after closing `list` is valid and forces
            // initial command-chunk allocation off the frame path.
            if unsafe { list.Reset(&allocator, None) }.is_err()
                || unsafe { list.Close() }.is_err()
                || unsafe { allocator.Reset() }.is_err()
            {
                break;
            }
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            POOL.push_free(
                kind,
                Arc::new(Pooled {
                    allocator,
                    kind,
                    opens: AtomicU32::new(0),
                    recording: AtomicBool::new(false),
                    state: Mutex::default(),
                }),
            );
            made += 1;
        }
    }
    tracing::info!(made, ms = started.elapsed().as_millis(), "command allocators pre-warmed");
}

fn worker_started() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| {
        let mut started = 0usize;
        for i in 0..2usize {
            let thread_name = format!("larp-alloc-reset-{i}");
            let spawn_name = thread_name.clone();
            if std::thread::Builder::new()
                .name(spawn_name)
                .spawn(move || {
                    larp_tracy::thread_name(&thread_name);
                    loop {
                        let (kind, pooled) = POOL.pop_work();
                        reset_allocator(&pooled);
                        POOL.finish_work(kind, pooled);
                    }
                })
                .is_ok()
            {
                started += 1;
            }
        }
        started > 0
    })
}

/// How many allocators are kept for reuse now, for the card memory summary:
/// none is ever dropped, and each keeps the most it ever recorded.
pub(crate) fn pooled() -> usize {
    POOL.free_len()
}

/// Queues an allocator no lease and no thread holds for background reset
/// (falling back to synchronous reset when disabled or if workers could not spawn).
fn free(pooled: Arc<Pooled>) {
    if async_reset_enabled() && worker_started() {
        POOL.enqueue(pooled.kind, pooled);
    } else {
        reset_allocator(&pooled);
        POOL.push_free(pooled.kind, pooled);
    }
}

/// A thread's allocators for the frame, by kind.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; NUM_KINDS],
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

fn keep_in_taken(kind: usize, opens_after_claim: u32) -> bool {
    can_open_more(kind, opens_after_claim)
}

#[cfg(test)]
mod tests {
    use super::{
        BULK_DIRECT, DIRECT, MAX_BULK_OPENS_PER_RESET, MAX_OPENS_PER_RESET, ResetQueue, Take,
        drain_preserving_capacity, max_opens_for_with, parse_alloc_switch,
    };
    use std::time::Duration;

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut released = Vec::new();

        drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

        assert_eq!(released, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }

    #[test]
    fn reset_queue_prefers_free_then_pending_and_tracks_in_flight() {
        let q = ResetQueue::new();
        q.enqueue(DIRECT, 10);
        q.push_free(DIRECT, 20);
        assert_eq!(q.free_len(), 1);
        assert!(matches!(q.take(DIRECT, Duration::ZERO, true), Take::Free(20)));
        assert!(matches!(q.take(DIRECT, Duration::ZERO, true), Take::Pending(10)));
        assert!(matches!(q.take(DIRECT, Duration::ZERO, true), Take::Empty));

        q.enqueue(DIRECT, 30);
        let (kind, item) = q.pop_work();
        assert_eq!((kind, item), (DIRECT, 30));
        assert!(matches!(q.take(DIRECT, Duration::ZERO, true), Take::Empty));
        q.finish_work(kind, item);
        assert!(matches!(q.take(DIRECT, Duration::ZERO, true), Take::Free(30)));
    }

    #[test]
    fn reset_queue_skips_pending_when_not_stealing_and_isolates_bulk_direct() {
        let q = ResetQueue::new();
        q.enqueue(DIRECT, 10);
        assert!(matches!(q.take(DIRECT, Duration::ZERO, false), Take::Empty));
        let (kind, item) = q.pop_work();
        assert_eq!((kind, item), (DIRECT, 10));
        q.finish_work(kind, item);
        assert!(matches!(q.take(DIRECT, Duration::ZERO, false), Take::Free(10)));

        q.push_free(BULK_DIRECT, 99);
        assert!(matches!(q.take(DIRECT, Duration::ZERO, false), Take::Empty));
        assert!(matches!(q.take(BULK_DIRECT, Duration::ZERO, false), Take::Free(99)));
    }

    #[test]
    fn reset_queue_waits_for_in_flight_before_stealing_pending() {
        use std::sync::Arc;

        let q = Arc::new(ResetQueue::new());
        q.enqueue(DIRECT, 10);
        q.enqueue(DIRECT, 42);
        let (kind, item) = q.pop_work();
        assert_eq!((kind, item), (DIRECT, 10));

        let q_worker = q.clone();
        let finisher = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(2));
            q_worker.finish_work(kind, item);
        });

        assert!(matches!(q.take(DIRECT, Duration::from_millis(50), true), Take::Free(10)));
        finisher.join().unwrap();
        assert!(matches!(q.take(DIRECT, Duration::ZERO, true), Take::Pending(42)));
    }

    #[test]
    fn opens_cap_rotates_within_slab() {
        assert!(max_opens_for_with(DIRECT, true) == MAX_OPENS_PER_RESET);
        assert!(max_opens_for_with(BULK_DIRECT, true) == MAX_BULK_OPENS_PER_RESET);
        assert!(max_opens_for_with(DIRECT, false) == u32::MAX);
        assert!(max_opens_for_with(BULK_DIRECT, false) == u32::MAX);
        assert!(super::can_open_more(DIRECT, 0));
        assert!(super::can_open_more(DIRECT, 9));
        assert!(!super::can_open_more(DIRECT, 10));
        assert!(super::can_open_more(BULK_DIRECT, 0));
        assert!(!super::can_open_more(BULK_DIRECT, 1));
        assert!(!super::keep_in_taken(BULK_DIRECT, 1));
        assert!(super::keep_in_taken(DIRECT, 9));
        assert!(!super::keep_in_taken(DIRECT, 10));
    }

    #[test]
    fn alloc_switches_default_on_and_opt_out() {
        assert!(parse_alloc_switch(None));
        assert!(parse_alloc_switch(Some("1")));
        assert!(parse_alloc_switch(Some("on")));
        assert!(parse_alloc_switch(Some("true")));
        assert!(!parse_alloc_switch(Some("0")));
        assert!(!parse_alloc_switch(Some("off")));
        assert!(!parse_alloc_switch(Some("false")));
        assert!(!parse_alloc_switch(Some("no")));
        assert!(!parse_alloc_switch(Some(" OFF ")));
        assert_eq!(max_opens_for_with(DIRECT, false), u32::MAX);
        assert_eq!(max_opens_for_with(BULK_DIRECT, false), u32::MAX);
    }
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for kind in &mut self.by_kind {
            drain_preserving_capacity(kind, |pooled| {
                let mut state = lock(&pooled);
                state.taken = false;
                if state.leases == 0 {
                    drop(state);
                    free(pooled);
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const {
        RefCell::new(Taken { frame: 0, by_kind: [Vec::new(), Vec::new(), Vec::new(), Vec::new()] })
    };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = if !can_open_more(kind, 1) {
        let p = take(kind, false)?;
        claim(&p, frame);
        Ok(p)
    } else {
        TAKEN
            .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
                let mut taken = taken.borrow_mut();
                if taken.frame != frame {
                    taken.let_go();
                    taken.frame = frame;
                }
                let mut i = 0;
                while i < taken.by_kind[kind].len() {
                    if !can_open_more(kind, taken.by_kind[kind][i].opens.load(Relaxed)) {
                        let pooled = taken.by_kind[kind].swap_remove(i);
                        let mut state = lock(&pooled);
                        state.taken = false;
                        if state.leases == 0 {
                            drop(state);
                            free(pooled);
                        }
                    } else {
                        i += 1;
                    }
                }
                let found = taken.by_kind[kind]
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, p)| claim(p, frame))
                    .map(|(idx, p)| (idx, p.clone()));
                match found {
                    Some((idx, p)) => {
                        if !keep_in_taken(kind, p.opens.load(Relaxed)) {
                            taken.by_kind[kind].swap_remove(idx);
                            lock(&p).taken = false;
                        }
                        Ok(p)
                    }
                    None => {
                        let p = take(kind, true)?;
                        claim(&p, frame);
                        if keep_in_taken(kind, p.opens.load(Relaxed)) {
                            taken.by_kind[kind].push(p.clone());
                        } else {
                            lock(&p).taken = false;
                        }
                        Ok(p)
                    }
                }
            })
            .unwrap_or_else(|_| {
                // The thread is ending: one allocator for this list alone.
                let p = take(kind, false)?;
                claim(&p, frame);
                Ok(p)
            })
    }?;
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it and
/// it has not reached its per-reset open cap.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    if pooled.recording.load(Relaxed) || !can_open_more(pooled.kind, pooled.opens.load(Relaxed)) {
        return false;
    }
    if pooled.recording.swap(true, Acquire) {
        return false;
    }
    let mut state = lock(pooled);
    if !can_open_more(pooled.kind, pooled.opens.load(Relaxed)) {
        drop(state);
        pooled.recording.store(false, Release);
        return false;
    }
    pooled.opens.fetch_add(1, Relaxed);
    state.leases += 1;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept or made, taken by a thread (`taken`)
/// or by one list alone.
fn take(kind: usize, taken: bool) -> windows::core::Result<Arc<Pooled>> {
    let wait = if async_reset_enabled() { Duration::from_micros(100) } else { Duration::ZERO };
    let pooled = match POOL.take(kind, wait, true) {
        Take::Free(p) => p,
        Take::Pending(p) => {
            reset_allocator(&p);
            p
        }
        Take::Empty => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            crate::made::at(if kind == COPY { "copy command allocator" } else { "command allocator" }, 0);
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind,
                opens: AtomicU32::new(0),
                recording: AtomicBool::new(false),
                state: Mutex::default(),
            })
        }
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); and allocators alive.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): host lists sent that hold no work
/// by `crate::host::HostList::untouched` (no draw, dispatch, copy, clear,
/// texture state or bottom-of-pipe write; barriers on no texture and state
/// alone do not count).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// A host list with no work by that measure was sent (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn sent_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped] = [USED, RESET, LISTS, SKIPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = POOL.free_len();
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists sent that hold no work (no draw, dispatch, copy, clear, texture state or bottom-of-pipe write) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them reset and free; host lists not sent as they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        skipped as f64 / frames,
    );
}
