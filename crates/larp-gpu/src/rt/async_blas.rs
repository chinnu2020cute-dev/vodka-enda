#![cfg_attr(not(test), allow(dead_code))]
//! Dedicated async-compute bottom-level acceleration structure builder
//! (`LARP_RT_ASYNC_BLAS=1`, strictly default OFF).
//!
//! Phase 0 implements the pure state machine, admission policy, dependency
//! pre-signal guard, monotonic slot ring, dual-fence retirement queue,
//! GPU-wait elision tracker, visibility/compaction gating helpers, telemetry
//! counters, and non-blocking diagnostic summary helper. No D3D12 command
//! queue, fence, allocator, or worker thread is created while disabled (or in
//! Phase 0).
//!
//! # Global Lock-Rank Hierarchy
//!
//! Every lock in the async BLAS path obeys a strict partial order. A holder of
//! a lower rank may acquire a higher rank, **never** the reverse:
//!
//! - **Rank 0**: Guest arena lock (never acquired while holding any `larp-gpu` lock).
//! - **Rank 1**: `Host::submitted` (may call `on_tiles_signaled` / `wait_on_queue`;
//!   MUST NEVER acquire `MAP`, `SLABS`, `POOL`, `LIVE`, or perform a CPU wait on
//!   the async BLAS fence).
//! - **Rank 2**: `QUEUE_ORDER` (never acquired by the async BLAS worker).
//! - **Rank 3**: `rt::BLOCKS` (acquired alone or before `rt::MAP`).
//! - **Rank 4**: `rt::LIVE` -> **Rank 4.5**: `rt::LIVE_SLAB` (never `MAP -> LIVE`).
//! - **Rank 5**: `rt::MAP` (may acquire `SLABS`, `POOL`, `SPARSE`, `async_blas::STATE`).
//! - **Rank 6**: `rt::SLABS`, `rt::POOL`, `Host::waited` / `copy_waited`,
//!   `async_blas::SUBMIT_LOCK` (serializes `ExecuteCommandLists` + `Signal` on
//!   the async compute queue only; never blocks on GPU fences or acquires
//!   `Host::submitted`).
//! - **Rank 7**: `sparse::SPARSE` (never acquires any `rt` or `async_blas` lock).
//! - **Rank 8**: `async_blas::STATE` (strict leaf mutex: NO D3D12 `Wait` or
//!   `ExecuteCommandLists`, NO COM or `DualRetired` `Drop` inside the lock,
//!   and NO callbacks into `rt`, `host`, or `sparse`).
//! - **Rank 9**: `Host::RETIRED` (leaf retirement queue).
//!
//! Diagnostic slot inspection (`dred_summary_from`) uses `try_lock()` only so
//! crash reporting can never block if another thread holds the slot mutex.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, TryLockError};

/// Default maximum in-flight async compute command lists.
pub(super) const DEFAULT_INFLIGHT: usize = 8;
/// Inclusive clamp bounds for `LARP_RT_ASYNC_BLAS_INFLIGHT`.
pub(super) const MIN_INFLIGHT: usize = 1;
pub(super) const MAX_INFLIGHT: usize = 16;

/// Default maximum queued + dependency-waiting batches.
pub(super) const DEFAULT_MAX_PENDING: usize = 64;
/// Inclusive clamp bounds for `LARP_RT_ASYNC_BLAS_MAX_PENDING`.
pub(super) const MIN_MAX_PENDING: usize = 8;
pub(super) const MAX_MAX_PENDING: usize = 256;

/// Default per-wave packed scratch cap in MiB on the async compute queue.
pub(super) const DEFAULT_SCRATCH_MB: u64 = 8;
/// Inclusive clamp bounds for `LARP_RT_ASYNC_BLAS_SCRATCH_MB`.
pub(super) const MIN_SCRATCH_MB: u64 = 2;
pub(super) const MAX_SCRATCH_MB: u64 = 64;

/// Runtime configuration parsed from `LARP_RT_ASYNC_BLAS*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Config {
    /// Strictly opt-in (`LARP_RT_ASYNC_BLAS=1/on/true/yes`).
    pub(super) enabled: bool,
    /// Max in-flight compute command lists (`LARP_RT_ASYNC_BLAS_INFLIGHT`, `1..=16`).
    pub(super) max_in_flight: usize,
    /// Max queued + dep-waiting batches (`LARP_RT_ASYNC_BLAS_MAX_PENDING`, `8..=256`).
    pub(super) max_pending: usize,
    /// Per-wave scratch cap in MiB (`LARP_RT_ASYNC_BLAS_SCRATCH_MB`, `2..=64`).
    pub(super) scratch_mb: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            enabled: false,
            max_in_flight: DEFAULT_INFLIGHT,
            max_pending: DEFAULT_MAX_PENDING,
            scratch_mb: DEFAULT_SCRATCH_MB,
        }
    }
}

impl Config {
    /// Pure parser for unit testing without mutating process environment.
    pub(super) fn parse(
        enabled: Option<&str>,
        inflight: Option<&str>,
        max_pending: Option<&str>,
        scratch_mb: Option<&str>,
    ) -> Self {
        Self {
            enabled: parse_enabled(enabled),
            max_in_flight: parse_clamped_usize(inflight, DEFAULT_INFLIGHT, MIN_INFLIGHT, MAX_INFLIGHT),
            max_pending: parse_clamped_usize(
                max_pending,
                DEFAULT_MAX_PENDING,
                MIN_MAX_PENDING,
                MAX_MAX_PENDING,
            ),
            scratch_mb: parse_clamped_u64(
                scratch_mb,
                DEFAULT_SCRATCH_MB,
                MIN_SCRATCH_MB,
                MAX_SCRATCH_MB,
            ),
        }
    }

    /// Reads configuration from the current process environment.
    #[allow(dead_code)]
    pub(super) fn from_env() -> Self {
        Self::parse(
            std::env::var("LARP_RT_ASYNC_BLAS").ok().as_deref(),
            std::env::var("LARP_RT_ASYNC_BLAS_INFLIGHT").ok().as_deref(),
            std::env::var("LARP_RT_ASYNC_BLAS_MAX_PENDING").ok().as_deref(),
            std::env::var("LARP_RT_ASYNC_BLAS_SCRATCH_MB").ok().as_deref(),
        )
    }

    /// Per-wave packed scratch cap in bytes.
    #[inline]
    pub(super) fn scratch_bytes(&self) -> u64 {
        self.scratch_mb << 20
    }
}

/// Strict opt-in parser: only `"1"`, `"on"`, `"true"`, or `"yes"` (trimmed,
/// ASCII case-insensitive) enable the feature; unset, empty, off words, and
/// unrecognized values stay disabled.
pub(super) fn parse_enabled(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

fn parse_clamped_usize(raw: Option<&str>, default: usize, min: usize, max: usize) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(default, |v| v.clamp(min, max))
}

fn parse_clamped_u64(raw: Option<&str>, default: u64, min: u64, max: u64) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(default, |v| v.clamp(min, max))
}

/// Cached process-wide async BLAS configuration.
#[allow(dead_code)]
pub(super) fn config() -> Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    *CONFIG.get_or_init(Config::from_env)
}

/// Whether `LARP_RT_ASYNC_BLAS` is explicitly enabled for this run.
#[allow(dead_code)]
#[inline]
pub(super) fn enabled() -> bool {
    config().enabled
}

/// Fence dependencies captured strictly after each producer queue's `Signal`
/// has already returned (Pre-Signal Invariant).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Deps {
    pub(super) copy_fence: u64,
    pub(super) tiles_fence: u64,
    pub(super) gfx_fence: u64,
}

/// Published producer fence values snapshot passed into pure decision helpers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Signalled {
    pub(super) copy_sent: u64,
    pub(super) tiles_sent: u64,
    pub(super) gfx_sent: u64,
}

impl Deps {
    /// True iff every required producer signal has already returned from
    /// `Signal` on its queue, making `ID3D12CommandQueue::Wait` acyclic.
    #[inline]
    pub(super) fn all_signalled(self, s: Signalled) -> bool {
        self.copy_fence <= s.copy_sent
            && self.tiles_fence <= s.tiles_sent
            && self.gfx_fence <= s.gfx_sent
    }
}

/// Reason a build batch fell back to synchronous Direct-queue recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum FallbackReason {
    Disabled = 0,
    Unavailable = 1,
    DeviceLost = 2,
    ContainsTopLevel = 3,
    DynamicBuildNotAdmitted = 4,
    HasGuestScratch = 5,
    HasGuestPostBuild = 6,
    SourceDirtyOrBatchedCopy = 7,
    CompactingConflict = 8,
    QueueFull = 9,
    PendingFull = 10,
    VramPressure = 11,
}

impl FallbackReason {
    pub(super) const COUNT: usize = 12;

    pub(super) const ALL: [Self; Self::COUNT] = [
        Self::Disabled,
        Self::Unavailable,
        Self::DeviceLost,
        Self::ContainsTopLevel,
        Self::DynamicBuildNotAdmitted,
        Self::HasGuestScratch,
        Self::HasGuestPostBuild,
        Self::SourceDirtyOrBatchedCopy,
        Self::CompactingConflict,
        Self::QueueFull,
        Self::PendingFull,
        Self::VramPressure,
    ];

    #[inline]
    pub(super) const fn index(self) -> usize {
        self as usize
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Unavailable => "unavailable",
            Self::DeviceLost => "device_lost",
            Self::ContainsTopLevel => "top_level",
            Self::DynamicBuildNotAdmitted => "dynamic",
            Self::HasGuestScratch => "guest_scratch",
            Self::HasGuestPostBuild => "guest_postbuild",
            Self::SourceDirtyOrBatchedCopy => "dirty_src",
            Self::CompactingConflict => "compacting",
            Self::QueueFull => "queue_full",
            Self::PendingFull => "pending_full",
            Self::VramPressure => "vram_pressure",
        }
    }
}

/// Pure admission decision inputs for one batch (unit-testable without D3D12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BatchFacts {
    pub(super) enabled: bool,
    pub(super) available: bool,
    pub(super) device_lost: bool,
    pub(super) has_top: bool,
    pub(super) is_static_rehydrate: bool,
    pub(super) has_guest_scratch: bool,
    pub(super) has_guest_postbuild: bool,
    pub(super) has_dirty_or_batched_src: bool,
    pub(super) has_compacting_dest: bool,
    pub(super) in_flight: usize,
    pub(super) max_in_flight: usize,
    pub(super) pending: usize,
    pub(super) max_pending: usize,
    pub(super) vram_pressure: bool,
    pub(super) est_transient_bytes: u64,
    pub(super) pressure_transient_cap: u64,
}

/// Enforces every Phase-1 admission guard before routing a batch to async
/// compute. Returns `Err(reason)` to trigger synchronous Direct fallback.
pub(super) fn admit(f: BatchFacts) -> Result<(), FallbackReason> {
    if !f.enabled {
        return Err(FallbackReason::Disabled);
    }
    if f.device_lost {
        return Err(FallbackReason::DeviceLost);
    }
    if !f.available {
        return Err(FallbackReason::Unavailable);
    }
    if f.has_top {
        return Err(FallbackReason::ContainsTopLevel);
    }
    if !f.is_static_rehydrate {
        return Err(FallbackReason::DynamicBuildNotAdmitted);
    }
    if f.has_guest_scratch {
        return Err(FallbackReason::HasGuestScratch);
    }
    if f.has_guest_postbuild {
        return Err(FallbackReason::HasGuestPostBuild);
    }
    if f.has_dirty_or_batched_src {
        return Err(FallbackReason::SourceDirtyOrBatchedCopy);
    }
    if f.has_compacting_dest {
        return Err(FallbackReason::CompactingConflict);
    }
    if f.in_flight >= f.max_in_flight {
        return Err(FallbackReason::QueueFull);
    }
    if f.pending >= f.max_pending {
        return Err(FallbackReason::PendingFull);
    }
    if f.vram_pressure && f.est_transient_bytes > f.pressure_transient_cap {
        return Err(FallbackReason::VramPressure);
    }
    Ok(())
}

/// Lifecycle state of one async BLAS command-list slot (pure state machine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SlotState {
    Idle,
    Recording,
    InFlight { fence: u64 },
}

/// Pure transition tracker for `max_in_flight` command-list slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SlotRing {
    pub(super) states: Vec<SlotState>,
    pub(super) next_fence: u64,
    pub(super) signalled: u64,
    pub(super) completed: u64,
}

/// Normalizes a D3D12 `ID3D12Fence::GetCompletedValue()` readback: `u64::MAX`
/// signals `DXGI_ERROR_DEVICE_REMOVED` and never represents completed work.
#[inline]
pub(super) fn valid_completed(raw: u64, signalled: u64) -> Option<u64> {
    (raw != u64::MAX).then(|| raw.min(signalled))
}

impl SlotRing {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            states: vec![SlotState::Idle; cap.max(1)],
            next_fence: 1,
            signalled: 0,
            completed: 0,
        }
    }

    /// Reclaims every in-flight slot whose fence has completed on the GPU.
    /// `completed` is strictly monotonic, clamps to `signalled`, and ignores
    /// `u64::MAX` (D3D12 device removal).
    pub(super) fn reclaim(&mut self, completed_hw: u64) -> Vec<usize> {
        let Some(hw) = valid_completed(completed_hw, self.signalled) else {
            return Vec::new();
        };
        self.completed = self.completed.max(hw);
        let mut freed = Vec::new();
        for (i, st) in self.states.iter_mut().enumerate() {
            if let SlotState::InFlight { fence } = *st
                && fence <= self.completed
            {
                *st = SlotState::Idle;
                freed.push(i);
            }
        }
        freed
    }

    /// Marks the first `Idle` slot as `Recording` and returns its index.
    pub(super) fn acquire_idle(&mut self) -> Option<usize> {
        let idx = self.states.iter().position(|s| *s == SlotState::Idle)?;
        self.states[idx] = SlotState::Recording;
        Some(idx)
    }

    /// Assigns the next monotonic fence to a `Recording` slot and transitions
    /// it to `InFlight`. Returns `None` if `idx` is not `Recording` or if
    /// `next_fence` would reach `u64::MAX` (the D3D12 device-removed sentinel).
    /// Callers hold `SUBMIT_LOCK` (rank 6) across `ExecuteCommandLists` + `Signal`
    /// so `signalled` stays strictly ordered.
    pub(super) fn commit_signal(&mut self, idx: usize) -> Option<u64> {
        if !matches!(self.states.get(idx), Some(SlotState::Recording)) || self.next_fence == u64::MAX {
            return None;
        }
        let f = self.next_fence;
        self.next_fence += 1;
        self.states[idx] = SlotState::InFlight { fence: f };
        self.signalled = f;
        Some(f)
    }

    /// Returns a failed `Recording` slot to `Idle` without consuming or
    /// rewinding `next_fence`. Returns `false` if `idx` is not `Recording`.
    pub(super) fn abort_recording(&mut self, idx: usize) -> bool {
        if !matches!(self.states.get(idx), Some(SlotState::Recording)) {
            return false;
        }
        self.states[idx] = SlotState::Idle;
        true
    }

    /// Count of slots currently in `Recording` or `InFlight`.
    pub(super) fn in_flight_count(&self) -> usize {
        self.states
            .iter()
            .filter(|s| matches!(s, SlotState::InFlight { .. } | SlotState::Recording))
            .count()
    }
}

/// Dual-fence retirement record: kept alive until both the main host
/// submission timeline and the async compute fence pass their tags.
#[derive(Debug)]
pub(super) struct DualRetired<T> {
    pub(super) host_tag: u64,
    pub(super) async_tag: u64,
    pub(super) item: T,
}

/// True iff both timelines have reached the retirement tags. Returns `false`
/// when a required timeline reports `u64::MAX` (D3D12 device removal). When
/// `async_tag == 0`, the item is released as soon as `host_finished >= host_tag`.
#[inline]
pub(super) fn ready_to_drop(
    host_tag: u64,
    async_tag: u64,
    host_finished: u64,
    async_completed: u64,
) -> bool {
    if host_finished == u64::MAX || (async_tag != 0 && async_completed == u64::MAX) {
        return false;
    }
    host_finished >= host_tag && (async_tag == 0 || async_completed >= async_tag)
}

/// Container that extracts ready items so callers always drop them **outside**
/// rank-8 locks.
#[derive(Debug)]
pub(super) struct DualRetireQueue<T> {
    items: Vec<DualRetired<T>>,
}

impl<T> Default for DualRetireQueue<T> {
    fn default() -> Self {
        Self { items: Vec::new() }
    }
}

impl<T> DualRetireQueue<T> {
    pub(super) fn push(&mut self, host_tag: u64, async_tag: u64, item: T) {
        self.items.push(DualRetired {
            host_tag,
            async_tag,
            item,
        });
    }

    /// Removes and returns all items ready to drop at `(host_finished, async_completed)`.
    pub(super) fn take_ready(&mut self, host_finished: u64, async_completed: u64) -> Vec<T> {
        let mut ready = Vec::new();
        let mut i = 0;
        while i < self.items.len() {
            if ready_to_drop(
                self.items[i].host_tag,
                self.items[i].async_tag,
                host_finished,
                async_completed,
            ) {
                ready.push(self.items.swap_remove(i).item);
            } else {
                i += 1;
            }
        }
        ready
    }

    pub(super) fn len(&self) -> usize {
        self.items.len()
    }
}

/// Outcome of asking [`GpuWaitTracker`] whether a consumer queue must emit a
/// GPU-side `Wait(async_blas_fence, req)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WaitDecision {
    /// Already covered by an earlier wait or completed on the GPU.
    Elide,
    /// Emit `consumer_queue.Wait(&async_blas_fence, fence)`.
    Emit(u64),
    /// Refused: `req` exceeds the highest fence whose `Signal` has returned.
    RefuseUnsignalled { req: u64, signalled: u64 },
}

/// Per-consumer-queue GPU wait deduplicator and Pre-Signal guard.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct GpuWaitTracker {
    already_waited: u64,
    emitted: u64,
    elided: u64,
    unsignalled_wait_attempts: u64,
}

impl GpuWaitTracker {
    /// Non-mutating wait decision. Call [`Self::record_emitted`] only after
    /// `Queue::Wait(&fence, req)` succeeds so a failed wait never advances the
    /// high-water mark.
    pub(super) fn plan_wait(
        &self,
        req: u64,
        completed_hw: u64,
        signalled: u64,
    ) -> WaitDecision {
        if req == 0 {
            return WaitDecision::Elide;
        }
        if req == u64::MAX || req > signalled {
            return WaitDecision::RefuseUnsignalled { req, signalled };
        }
        let completed = valid_completed(completed_hw, signalled);
        if req <= self.already_waited || completed.is_some_and(|hw| req <= hw) {
            return WaitDecision::Elide;
        }
        WaitDecision::Emit(req)
    }

    pub(super) fn record_emitted(&mut self, req: u64) {
        self.already_waited = self.already_waited.max(req);
        self.emitted += 1;
    }

    pub(super) fn record_elided(&mut self) {
        self.elided += 1;
    }

    pub(super) fn record_refused(&mut self) {
        self.unsignalled_wait_attempts += 1;
    }

    #[inline]
    pub(super) fn hwm(&self) -> u64 {
        self.already_waited
    }

    #[inline]
    pub(super) fn emitted(&self) -> u64 {
        self.emitted
    }

    #[inline]
    pub(super) fn elided(&self) -> u64 {
        self.elided
    }

    #[inline]
    pub(super) fn unsignalled_wait_attempts(&self) -> u64 {
        self.unsignalled_wait_attempts
    }
}

/// Publication state of a bottom-level structure built on the async queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum AsyncBuildState {
    /// Built synchronously on the caller's Direct/Compute list.
    #[default]
    Sync,
    /// Prepared for async compute, but `Signal(N)` has not returned yet.
    Pending { epoch: u64 },
    /// `Signal(fence)` has returned on the async compute queue (`fence > 0`).
    Signalled { fence: u64 },
}

/// Pure visibility gate enforcing the Visibility Invariant: an unsignalled
/// async BLAS is never exposed to `live()` or TLAS snapshot callers.
#[derive(Clone, Debug)]
pub(super) struct VisibilityGate<V> {
    prev_live: Option<V>,
    prev_fence: u64,
    current: Option<V>,
    state: AsyncBuildState,
    next_gen: u64,
}

impl<V: Clone> VisibilityGate<V> {
    /// Constructs a gate with an already-visible synchronous baseline (if any).
    pub(super) fn new_sync(existing: Option<V>) -> Self {
        Self {
            prev_live: None,
            prev_fence: 0,
            current: existing,
            state: AsyncBuildState::Sync,
            next_gen: 1,
        }
    }

    /// Transitions the entry to an `UNRECORDED` async replacement while
    /// retaining the previously visible baseline (if any). Rejects overlapping
    /// replacements while already `Pending`, returning the unaccepted value.
    pub(super) fn begin_async_replace(&mut self, pending_new: V) -> Result<u64, V> {
        if matches!(self.state, AsyncBuildState::Pending { .. }) {
            return Err(pending_new);
        }
        if let Some((vis, vis_fence)) = self.visible() {
            self.prev_live = Some(vis);
            self.prev_fence = vis_fence;
        } else {
            self.prev_live = None;
            self.prev_fence = 0;
        }
        let epoch = self.next_gen;
        self.next_gen = self.next_gen.saturating_add(1);
        self.current = Some(pending_new);
        self.state = AsyncBuildState::Pending { epoch };
        Ok(epoch)
    }

    /// Publishes the pending replacement matching `epoch` after `Signal(fence)`
    /// has returned. Enforces `0 < fence < u64::MAX` in release builds.
    pub(super) fn commit_signal(&mut self, epoch: u64, fence: u64) -> bool {
        if fence == 0 || fence == u64::MAX || self.state != (AsyncBuildState::Pending { epoch }) {
            return false;
        }
        self.state = AsyncBuildState::Signalled { fence };
        self.prev_live = None;
        self.prev_fence = 0;
        true
    }

    /// Cancels a `Pending { epoch }` replacement, restoring `prev_live` with its
    /// prior `Sync`/`Signalled` state and returning the cancelled entry.
    pub(super) fn abort_async_replace(&mut self, epoch: u64) -> Option<V> {
        if self.state != (AsyncBuildState::Pending { epoch }) {
            return None;
        }
        let cancelled = self.current.take();
        self.current = self.prev_live.take();
        self.state = if self.prev_fence == 0 {
            AsyncBuildState::Sync
        } else {
            AsyncBuildState::Signalled { fence: self.prev_fence }
        };
        self.prev_fence = 0;
        cancelled
    }

    /// Returns the currently visible entry and the async fence that must be
    /// waited on before a consumer reads it (`0` for synchronous entries).
    pub(super) fn visible(&self) -> Option<(V, u64)> {
        match self.state {
            AsyncBuildState::Sync => self.current.clone().map(|v| (v, 0)),
            AsyncBuildState::Pending { .. } => self.prev_live.clone().map(|v| (v, self.prev_fence)),
            AsyncBuildState::Signalled { fence } => self.current.clone().map(|v| (v, fence)),
        }
    }

    /// Snapshots visible entries and computes `max_async_fence` in a single pass.
    pub(super) fn snapshot_live<'a>(
        gates: impl IntoIterator<Item = &'a Self>,
    ) -> (Vec<V>, u64)
    where
        V: 'a,
    {
        let mut out = Vec::new();
        let mut max_fence = 0u64;
        for gate in gates {
            if let Some((entry, fence)) = gate.visible() {
                out.push(entry);
                max_fence = max_fence.max(fence);
            }
        }
        (out, max_fence)
    }
}

/// Zero-stall compaction admission helper for prebuilt-BLAS compaction:
/// skips any candidate with an in-flight async build, an unsignalled /
/// incomplete async ready fence, or a device-removed sentinel (`u64::MAX`).
#[inline]
pub(super) fn can_compact_candidate(
    async_pending: bool,
    async_ready_fence: u64,
    async_completed: u64,
) -> bool {
    if async_pending || async_completed == u64::MAX {
        return false;
    }
    if async_ready_fence > 0 && async_completed < async_ready_fence {
        return false;
    }
    true
}

/// Atomic telemetry counters reported in diagnostics lines.
pub(super) struct Telemetry {
    pub(super) enqueued_batches: AtomicU64,
    pub(super) enqueued_blas: AtomicU64,
    pub(super) waves_submitted: AtomicU64,
    pub(super) max_wave_size: AtomicU64,
    pub(super) in_flight_now: AtomicU64,
    pub(super) in_flight_hwm: AtomicU64,
    pub(super) waiting_deps_now: AtomicU64,
    pub(super) waiting_deps_hwm: AtomicU64,
    pub(super) fallback_counts: [AtomicU64; FallbackReason::COUNT],
    pub(super) direct_gpu_waits_emitted: AtomicU64,
    pub(super) direct_gpu_waits_elided: AtomicU64,
    pub(super) dual_retired_pending: AtomicU64,
    pub(super) dual_retired_dropped: AtomicU64,
    pub(super) scratch_pool_bytes: AtomicU64,
    pub(super) decode_pool_bytes: AtomicU64,
    pub(super) async_build_gpu_us_sum: AtomicU64,
    pub(super) async_build_gpu_us_samples: AtomicU64,
    pub(super) unsignalled_wait_attempts: AtomicU64,
    pub(super) invalid_dest_overwrites: AtomicU64,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl Telemetry {
    pub(super) const fn new() -> Self {
        const Z: AtomicU64 = AtomicU64::new(0);
        Self {
            enqueued_batches: Z,
            enqueued_blas: Z,
            waves_submitted: Z,
            max_wave_size: Z,
            in_flight_now: Z,
            in_flight_hwm: Z,
            waiting_deps_now: Z,
            waiting_deps_hwm: Z,
            fallback_counts: [Z; FallbackReason::COUNT],
            direct_gpu_waits_emitted: Z,
            direct_gpu_waits_elided: Z,
            dual_retired_pending: Z,
            dual_retired_dropped: Z,
            scratch_pool_bytes: Z,
            decode_pool_bytes: Z,
            async_build_gpu_us_sum: Z,
            async_build_gpu_us_samples: Z,
            unsignalled_wait_attempts: Z,
            invalid_dest_overwrites: Z,
        }
    }

    #[inline]
    pub(super) fn record_fallback(&self, reason: FallbackReason) {
        self.fallback_counts[reason.index()].fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn update_hwm(target: &AtomicU64, value: u64) {
        target.fetch_max(value, Ordering::Relaxed);
    }

    pub(super) fn format_line(&self) -> String {
        let mut fallbacks = String::new();
        for reason in FallbackReason::ALL {
            let n = self.fallback_counts[reason.index()].load(Ordering::Relaxed);
            if n > 0 {
                if !fallbacks.is_empty() {
                    fallbacks.push(' ');
                }
                let _ = write!(fallbacks, "{}={n}", reason.name());
            }
        }
        let samples = self.async_build_gpu_us_samples.load(Ordering::Relaxed);
        let avg_us = if samples > 0 {
            self.async_build_gpu_us_sum.load(Ordering::Relaxed) as f64 / samples as f64
        } else {
            0.0
        };
        let scratch_mb = self.scratch_pool_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
        let decode_mb = self.decode_pool_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
        format!(
            "async_blas: batches={} blas={} waves={} max_wave={} in_flight={}/{} \
             waiting={}/{} waits={}/{} retired={}/{} scratch_mb={scratch_mb:.2} \
             decode_mb={decode_mb:.2} gpu_us_avg={avg_us:.1} unsignalled_waits={} \
             invalid_overwrites={} fallbacks=[{fallbacks}]",
            self.enqueued_batches.load(Ordering::Relaxed),
            self.enqueued_blas.load(Ordering::Relaxed),
            self.waves_submitted.load(Ordering::Relaxed),
            self.max_wave_size.load(Ordering::Relaxed),
            self.in_flight_now.load(Ordering::Relaxed),
            self.in_flight_hwm.load(Ordering::Relaxed),
            self.waiting_deps_now.load(Ordering::Relaxed),
            self.waiting_deps_hwm.load(Ordering::Relaxed),
            self.direct_gpu_waits_emitted.load(Ordering::Relaxed),
            self.direct_gpu_waits_elided.load(Ordering::Relaxed),
            self.dual_retired_pending.load(Ordering::Relaxed),
            self.dual_retired_dropped.load(Ordering::Relaxed),
            self.unsignalled_wait_attempts.load(Ordering::Relaxed),
            self.invalid_dest_overwrites.load(Ordering::Relaxed),
        )
    }
}

/// Process-wide telemetry counters (zero-cost atomics; no queue allocated in Phase 0).
#[allow(dead_code)]
pub(super) static TELEMETRY: Telemetry = Telemetry::new();

/// Snapshot of one active async BLAS slot for non-blocking DRED diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SlotSummary {
    pub(super) slot: usize,
    pub(super) fence: u64,
    pub(super) dests: usize,
    pub(super) cmd_list_ptr: usize,
}

/// Non-blocking DRED breadcrumb formatter. Uses `try_lock()` so crash reporting
/// returns immediately with `"busy"` if another thread holds `slots`.
pub(super) fn dred_summary_from(
    slots: &Mutex<Vec<SlotSummary>>,
    raw_cmd_list_ptr: usize,
    completed: u64,
    signalled: u64,
) -> String {
    match slots.try_lock() {
        Ok(guard) => {
            let matched = if raw_cmd_list_ptr != 0 {
                guard.iter().find(|s| s.cmd_list_ptr == raw_cmd_list_ptr)
            } else {
                None
            };
            let prefix = match matched {
                Some(s) => format!(
                    "(async_blas slot={} fence={} dests={})",
                    s.slot, s.fence, s.dests
                ),
                None => String::new(),
            };
            format!(
                "{prefix}; async_blas fence completed={completed} signalled={signalled} \
                 in_flight={}",
                guard.len()
            )
        }
        Err(TryLockError::WouldBlock) => format!(
            "(async_blas busy); async_blas fence completed={completed} signalled={signalled} \
             in_flight=busy"
        ),
        Err(TryLockError::Poisoned(e)) => {
            let guard = e.into_inner();
            format!(
                "(async_blas poisoned); async_blas fence completed={completed} \
                 signalled={signalled} in_flight={}",
                guard.len()
            )
        }
    }
}

/// Phase-0 entry point for DRED reporting: no D3D12 queue exists yet, so this
/// never blocks or allocates GPU objects.
pub(super) fn dred_summary(_raw_cmd_list_ptr: usize) -> String {
    "; async_blas fence completed=0 signalled=0 in_flight=0".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Condvar};
    use std::thread;

    thread_local! {
        static HOLDING_STATE_LOCK: Cell<bool> = const { Cell::new(false) };
    }

    fn base_facts() -> BatchFacts {
        BatchFacts {
            enabled: true,
            available: true,
            device_lost: false,
            has_top: false,
            is_static_rehydrate: true,
            has_guest_scratch: false,
            has_guest_postbuild: false,
            has_dirty_or_batched_src: false,
            has_compacting_dest: false,
            in_flight: 0,
            max_in_flight: 8,
            pending: 0,
            max_pending: 64,
            vram_pressure: false,
            est_transient_bytes: 1 << 20,
            pressure_transient_cap: 16 << 20,
        }
    }

    #[test]
    fn env_parsing_defaults_strictly_off() {
        for off in [None, Some(""), Some(" "), Some("0"), Some("off"), Some("OFF"), Some("false"), Some("no"), Some("2"), Some("disabled")] {
            let cfg = Config::parse(off, None, None, None);
            assert!(!cfg.enabled, "expected disabled for {off:?}");
            assert_eq!(cfg.max_in_flight, DEFAULT_INFLIGHT);
            assert_eq!(cfg.max_pending, DEFAULT_MAX_PENDING);
            assert_eq!(cfg.scratch_mb, DEFAULT_SCRATCH_MB);
            assert_eq!(cfg.scratch_bytes(), DEFAULT_SCRATCH_MB << 20);
        }
        for on in [Some("1"), Some("on"), Some("TRUE"), Some(" yes "), Some("Yes\r")] {
            let cfg = Config::parse(on, None, None, None);
            assert!(cfg.enabled, "expected enabled for {on:?}");
        }
        let lo = Config::parse(Some("1"), Some("0"), Some("1"), Some("0"));
        assert_eq!(lo.max_in_flight, 1);
        assert_eq!(lo.max_pending, 8);
        assert_eq!(lo.scratch_mb, 2);

        let hi = Config::parse(Some("1"), Some("99"), Some("999"), Some("512"));
        assert_eq!(hi.max_in_flight, 16);
        assert_eq!(hi.max_pending, 256);
        assert_eq!(hi.scratch_mb, 64);

        let bad = Config::parse(Some("1"), Some("abc"), Some("-5"), Some("4.5"));
        assert_eq!(bad.max_in_flight, DEFAULT_INFLIGHT);
        assert_eq!(bad.max_pending, DEFAULT_MAX_PENDING);
        assert_eq!(bad.scratch_mb, DEFAULT_SCRATCH_MB);
    }

    #[test]
    fn admit_enforces_every_phase1_guard() {
        assert_eq!(admit(base_facts()), Ok(()));

        let mut f = base_facts();
        f.enabled = false;
        assert_eq!(admit(f), Err(FallbackReason::Disabled));

        let mut f = base_facts();
        f.device_lost = true;
        assert_eq!(admit(f), Err(FallbackReason::DeviceLost));

        let mut f = base_facts();
        f.available = false;
        assert_eq!(admit(f), Err(FallbackReason::Unavailable));

        let mut f = base_facts();
        f.has_top = true;
        assert_eq!(admit(f), Err(FallbackReason::ContainsTopLevel));

        let mut f = base_facts();
        f.is_static_rehydrate = false;
        assert_eq!(admit(f), Err(FallbackReason::DynamicBuildNotAdmitted));

        let mut f = base_facts();
        f.has_guest_scratch = true;
        assert_eq!(admit(f), Err(FallbackReason::HasGuestScratch));

        let mut f = base_facts();
        f.has_guest_postbuild = true;
        assert_eq!(admit(f), Err(FallbackReason::HasGuestPostBuild));

        let mut f = base_facts();
        f.has_dirty_or_batched_src = true;
        assert_eq!(admit(f), Err(FallbackReason::SourceDirtyOrBatchedCopy));

        let mut f = base_facts();
        f.has_compacting_dest = true;
        assert_eq!(admit(f), Err(FallbackReason::CompactingConflict));

        let mut f = base_facts();
        f.in_flight = f.max_in_flight;
        assert_eq!(admit(f), Err(FallbackReason::QueueFull));

        let mut f = base_facts();
        f.pending = f.max_pending;
        assert_eq!(admit(f), Err(FallbackReason::PendingFull));

        let mut f = base_facts();
        f.vram_pressure = true;
        f.est_transient_bytes = f.pressure_transient_cap;
        assert_eq!(admit(f), Ok(()), "at cap under pressure is admitted");

        f.est_transient_bytes = f.pressure_transient_cap + 1;
        assert_eq!(admit(f), Err(FallbackReason::VramPressure));

        // Verify telemetry records each fallback reason distinctly.
        let t = Telemetry::new();
        for reason in FallbackReason::ALL {
            t.record_fallback(reason);
        }
        Telemetry::update_hwm(&t.in_flight_hwm, 5);
        Telemetry::update_hwm(&t.in_flight_hwm, 3);
        let line = t.format_line();
        assert!(line.contains("in_flight=0/5"));
        for reason in FallbackReason::ALL {
            assert!(
                line.contains(&format!("{}=1", reason.name())),
                "missing {} in {line}",
                reason.name()
            );
        }
    }

    #[test]
    fn deps_pre_signal_invariant() {
        let sig = Signalled {
            copy_sent: 10,
            tiles_sent: 20,
            gfx_sent: 30,
        };
        assert!(Deps::default().all_signalled(sig));
        assert!(
            Deps {
                copy_fence: 10,
                tiles_fence: 20,
                gfx_fence: 30,
            }
            .all_signalled(sig)
        );
        assert!(
            !Deps {
                copy_fence: 11,
                tiles_fence: 20,
                gfx_fence: 30,
            }
            .all_signalled(sig)
        );
        assert!(
            !Deps {
                copy_fence: 10,
                tiles_fence: 21,
                gfx_fence: 30,
            }
            .all_signalled(sig)
        );
        assert!(
            !Deps {
                copy_fence: 10,
                tiles_fence: 20,
                gfx_fence: 31,
            }
            .all_signalled(sig)
        );
    }

    #[test]
    fn slot_ring_monotonic_fence_and_reclaim() {
        let mut ring = SlotRing::new(4);
        assert_eq!(ring.in_flight_count(), 0);

        let slots: Vec<usize> = (0..4).map(|_| ring.acquire_idle().unwrap()).collect();
        assert_eq!(slots, vec![0, 1, 2, 3]);
        assert_eq!(ring.acquire_idle(), None);
        assert_eq!(ring.in_flight_count(), 4);

        // Abort slot 2 out of order; fence sequence remains untouched and slot 2 becomes Idle.
        assert!(ring.abort_recording(2));
        assert!(!ring.abort_recording(2));
        assert!(!ring.abort_recording(99));
        assert_eq!(ring.states[2], SlotState::Idle);
        assert_eq!(ring.next_fence, 1);
        assert_eq!(ring.in_flight_count(), 3);

        let reacquired = ring.acquire_idle().unwrap();
        assert_eq!(reacquired, 2);
        assert_eq!(ring.commit_signal(0), Some(1));
        // Committing or aborting an InFlight slot is rejected without corrupting state.
        assert_eq!(ring.commit_signal(0), None);
        assert!(!ring.abort_recording(0));
        assert_eq!(ring.commit_signal(1), Some(2));
        assert_eq!(ring.commit_signal(2), Some(3));
        assert_eq!(ring.commit_signal(3), Some(4));
        assert_eq!(ring.signalled, 4);
        assert_eq!(ring.next_fence, 5);
        assert_eq!(ring.in_flight_count(), 4);

        // Device-removed sentinel (u64::MAX) and values past signalled are rejected/clamped.
        assert!(ring.reclaim(u64::MAX).is_empty());
        assert_eq!(ring.completed, 0);
        assert_eq!(ring.reclaim(99), vec![0, 1, 2, 3]);
        assert_eq!(ring.completed, 4);
        assert_eq!(ring.in_flight_count(), 0);

        // Fresh check: partial reclaim, clamping, and monotonic completed.
        let mut ring2 = SlotRing::new(4);
        for _ in 0..4 {
            let i = ring2.acquire_idle().unwrap();
            assert!(ring2.commit_signal(i).is_some());
        }
        assert_eq!(ring2.reclaim(2), vec![0, 1]);
        assert_eq!(ring2.completed, 2);
        assert!(ring2.reclaim(1).is_empty());
        assert_eq!(ring2.completed, 2);
        assert!(ring2.reclaim(u64::MAX).is_empty());
        assert_eq!(ring2.completed, 2);
        assert_eq!(ring2.reclaim(4), vec![2, 3]);
        assert_eq!(ring2.completed, 4);
        assert_eq!(ring2.in_flight_count(), 0);
    }

    #[test]
    fn dual_retired_waits_for_both_timelines() {
        assert!(!ready_to_drop(10, 5, 10, 4));
        assert!(!ready_to_drop(10, 5, 9, 5));
        assert!(ready_to_drop(10, 5, 10, 5));
        assert!(ready_to_drop(10, 5, 12, 7));
        // Device-removed sentinel never authorizes dropping live objects.
        assert!(!ready_to_drop(10, 5, u64::MAX, 5));
        assert!(!ready_to_drop(10, 5, 10, u64::MAX));
        assert!(!ready_to_drop(10, 0, u64::MAX, 0));

        // Fast-path async_tag == 0 ignores async_completed.
        assert!(!ready_to_drop(10, 0, 9, 99));
        assert!(ready_to_drop(10, 0, 10, 0));
        assert!(ready_to_drop(10, 0, 10, u64::MAX));

        let mut q = DualRetireQueue::default();
        q.push(10, 5, "dual");
        q.push(10, 0, "sync");
        assert!(q.take_ready(9, 5).is_empty());
        assert_eq!(q.take_ready(10, 4), vec!["sync"]);
        assert_eq!(q.len(), 1);
        assert_eq!(q.take_ready(10, 5), vec!["dual"]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn gpu_wait_elides_completed_and_tracks_hwm() {
        let mut tracker = GpuWaitTracker::default();
        assert_eq!(tracker.plan_wait(0, 0, 10), WaitDecision::Elide);
        assert_eq!(tracker.hwm(), 0);
        assert_eq!(tracker.elided(), 0);

        // Device-removed sentinel (u64::MAX) is never treated as completed.
        assert_eq!(tracker.plan_wait(3, u64::MAX, 10), WaitDecision::Emit(3));
        assert_eq!(tracker.hwm(), 0);
        assert_eq!(
            tracker.plan_wait(u64::MAX, 4, u64::MAX),
            WaitDecision::RefuseUnsignalled {
                req: u64::MAX,
                signalled: u64::MAX,
            }
        );

        // Already completed on GPU -> elide without raising HWM.
        assert_eq!(tracker.plan_wait(3, 4, 10), WaitDecision::Elide);
        tracker.record_elided();
        assert_eq!(tracker.elided(), 1);
        assert_eq!(tracker.hwm(), 0);

        // Active unsignalled wait attempt -> refused & counted.
        assert_eq!(
            tracker.plan_wait(11, 4, 10),
            WaitDecision::RefuseUnsignalled {
                req: 11,
                signalled: 10,
            }
        );
        tracker.record_refused();
        assert_eq!(tracker.unsignalled_wait_attempts(), 1);
        assert_eq!(tracker.hwm(), 0);

        // Failed Queue::Wait does not advance HWM when record_emitted is not called.
        assert_eq!(tracker.plan_wait(7, 4, 10), WaitDecision::Emit(7));
        assert_eq!(tracker.hwm(), 0);
        assert_eq!(tracker.plan_wait(7, 4, 10), WaitDecision::Emit(7));
        tracker.record_emitted(7);
        assert_eq!(tracker.hwm(), 7);
        assert_eq!(tracker.emitted(), 1);

        // Covered by already_waited -> elide.
        assert_eq!(tracker.plan_wait(6, 4, 10), WaitDecision::Elide);
        tracker.record_elided();
        assert_eq!(tracker.plan_wait(7, 4, 10), WaitDecision::Elide);
        tracker.record_elided();
        assert_eq!(tracker.elided(), 3);
        assert_eq!(tracker.hwm(), 7);

        // Newer signalled fence -> emit exact req and advance HWM.
        assert_eq!(tracker.plan_wait(10, 4, 10), WaitDecision::Emit(10));
        tracker.record_emitted(10);
        assert_eq!(tracker.hwm(), 10);
        assert_eq!(tracker.emitted(), 2);
        assert_eq!(tracker.unsignalled_wait_attempts(), 1);
    }

    #[test]
    fn visibility_never_exposes_unsignalled_async_blas() {
        // Brand-new BLAS stays omitted until Signal(N) commits with matching gen and valid fence.
        let mut fresh = VisibilityGate::new_sync(None);
        let g1 = fresh.begin_async_replace("new_blas_v1").unwrap();
        assert_eq!(fresh.visible(), None);
        // Reject overlapping Pending replacement, fence == 0, u64::MAX, and wrong gen.
        assert_eq!(fresh.begin_async_replace("dup"), Err("dup"));
        assert!(!fresh.commit_signal(g1, 0));
        assert!(!fresh.commit_signal(g1, u64::MAX));
        assert!(!fresh.commit_signal(g1 + 1, 7));
        assert_eq!(fresh.visible(), None);
        assert!(fresh.commit_signal(g1, 7));
        assert_eq!(fresh.visible(), Some(("new_blas_v1", 7)));

        // Abort fresh Pending rolls back to None.
        let mut aborted_fresh = VisibilityGate::new_sync(None);
        let ga = aborted_fresh.begin_async_replace("cancelled_v1").unwrap();
        assert_eq!(aborted_fresh.abort_async_replace(ga + 1), None);
        assert_eq!(aborted_fresh.abort_async_replace(ga), Some("cancelled_v1"));
        assert_eq!(aborted_fresh.visible(), None);

        // Replacement over an existing sync BLAS keeps exposing prev_live until Signal(N) or abort.
        let mut replaced = VisibilityGate::new_sync(Some("old_sync_blas"));
        assert_eq!(replaced.visible(), Some(("old_sync_blas", 0)));
        let gs = replaced.begin_async_replace("cancelled_sync_rep").unwrap();
        assert_eq!(replaced.abort_async_replace(gs), Some("cancelled_sync_rep"));
        assert_eq!(replaced.visible(), Some(("old_sync_blas", 0)));
        let g2 = replaced.begin_async_replace("new_blas_v2").unwrap();
        assert_eq!(replaced.visible(), Some(("old_sync_blas", 0)));

        let (entries, max_fence) = VisibilityGate::snapshot_live([&fresh, &replaced]);
        assert_eq!(entries, vec!["new_blas_v1", "old_sync_blas"]);
        assert_eq!(max_fence, 7);

        assert!(replaced.commit_signal(g2, 12));
        assert_eq!(replaced.visible(), Some(("new_blas_v2", 12)));
        let (entries, max_fence) = VisibilityGate::snapshot_live([&fresh, &replaced]);
        assert_eq!(entries, vec!["new_blas_v1", "new_blas_v2"]);
        assert_eq!(max_fence, 12);

        // Second async replacement over an already-signalled async BLAS keeps fence 12 on abort too.
        let g3 = replaced.begin_async_replace("new_blas_v3").unwrap();
        assert_eq!(replaced.visible(), Some(("new_blas_v2", 12)));
        assert_eq!(replaced.abort_async_replace(g3), Some("new_blas_v3"));
        assert_eq!(replaced.visible(), Some(("new_blas_v2", 12)));
    }

    #[test]
    fn compact_prebuilt_skips_pending_or_incomplete_async_blas() {
        assert!(can_compact_candidate(false, 0, 0));
        assert!(!can_compact_candidate(true, 0, 100));
        assert!(!can_compact_candidate(true, 9, 100));
        assert!(!can_compact_candidate(false, 9, 8));
        assert!(!can_compact_candidate(false, 9, u64::MAX));
        assert!(!can_compact_candidate(false, 0, u64::MAX));
        assert!(can_compact_candidate(false, 9, 9));
        assert!(can_compact_candidate(false, 9, 15));
    }

    struct DropCheck {
        dropped: Arc<AtomicUsize>,
    }

    impl Drop for DropCheck {
        fn drop(&mut self) {
            assert!(
                !HOLDING_STATE_LOCK.with(Cell::get),
                "DualRetired item dropped while holding state lock"
            );
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct StressJob {
        deps: Deps,
    }

    struct StressState {
        ring: SlotRing,
        waiting_deps: VecDeque<StressJob>,
        ready: VecDeque<StressJob>,
        retired: DualRetireQueue<DropCheck>,
        signalled_deps: Signalled,
        hw_completed: u64,
        host_started: u64,
        host_finished: u64,
        total_enqueued: usize,
        total_completed: usize,
        total_fallback: usize,
        total_retired_pushed: usize,
        producer_done: bool,
        worker_done: bool,
    }

    struct StressShared {
        state: Mutex<StressState>,
        wake: Condvar,
        dropped: Arc<AtomicUsize>,
    }

    #[inline]
    fn next_rand(seed: &mut u64) -> u64 {
        let mut x = *seed;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *seed = x;
        x
    }

    fn with_state_lock<R>(shared: &StressShared, f: impl FnOnce(&mut StressState) -> R) -> R {
        let mut guard = shared.state.lock().unwrap();
        HOLDING_STATE_LOCK.with(|flag| flag.set(true));
        let out = f(&mut guard);
        HOLDING_STATE_LOCK.with(|flag| flag.set(false));
        out
    }

    #[test]
    fn multi_threaded_stress_no_deadlock_or_drop_under_lock() {
        const WAVES: usize = 10_000;
        const RING_CAP: usize = 8;
        const MAX_PENDING: usize = 64;

        let dropped = Arc::new(AtomicUsize::new(0));
        let shared = Arc::new(StressShared {
            state: Mutex::new(StressState {
                ring: SlotRing::new(RING_CAP),
                waiting_deps: VecDeque::new(),
                ready: VecDeque::new(),
                retired: DualRetireQueue::default(),
                signalled_deps: Signalled::default(),
                hw_completed: 0,
                host_started: 0,
                host_finished: 0,
                total_enqueued: 0,
                total_completed: 0,
                total_fallback: 0,
                total_retired_pushed: 0,
                producer_done: false,
                worker_done: false,
            }),
            wake: Condvar::new(),
            dropped: dropped.clone(),
        });

        let producer_shared = shared.clone();
        let producer = thread::spawn(move || {
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;
            for _ in 0..WAVES {
                let r = next_rand(&mut rng);
                let to_drop = with_state_lock(&producer_shared, |st| {
                    // Periodically publish producer signals and advance host timeline.
                    st.signalled_deps.copy_sent += r & 1;
                    st.signalled_deps.tiles_sent += (r >> 1) & 1;
                    st.signalled_deps.gfx_sent += (r >> 2) & 1;
                    st.host_started += 1;

                    let pending = st.waiting_deps.len() + st.ready.len();
                    let facts = BatchFacts {
                        enabled: true,
                        available: true,
                        device_lost: false,
                        has_top: (r & 0x3f) == 0,
                        is_static_rehydrate: (r & 0x1f) != 1,
                        has_guest_scratch: (r & 0x3f) == 2,
                        has_guest_postbuild: (r & 0x3f) == 3,
                        has_dirty_or_batched_src: (r & 0x3f) == 4,
                        has_compacting_dest: (r & 0x3f) == 5,
                        in_flight: st.ring.in_flight_count(),
                        max_in_flight: RING_CAP,
                        pending,
                        max_pending: MAX_PENDING,
                        vram_pressure: (r & 0x0f) == 0,
                        est_transient_bytes: ((r >> 8) & 0x1f) << 20,
                        pressure_transient_cap: 16 << 20,
                    };

                    if admit(facts).is_ok() {
                        let lag_copy = (r >> 16) & 1;
                        let lag_tiles = (r >> 17) & 1;
                        let lag_gfx = (r >> 18) & 1;
                        let deps = Deps {
                            copy_fence: st.signalled_deps.copy_sent + lag_copy,
                            tiles_fence: st.signalled_deps.tiles_sent + lag_tiles,
                            gfx_fence: st.signalled_deps.gfx_sent + lag_gfx,
                        };
                        if deps.all_signalled(st.signalled_deps) {
                            st.ready.push_back(StressJob { deps });
                        } else {
                            st.waiting_deps.push_back(StressJob { deps });
                        }
                        st.total_enqueued += 1;
                        let async_tag = if (r & 0x03) == 0 {
                            0
                        } else {
                            st.ring.signalled.max(st.ring.next_fence)
                        };
                        st.retired.push(
                            st.host_started,
                            async_tag,
                            DropCheck {
                                dropped: producer_shared.dropped.clone(),
                            },
                        );
                        st.total_retired_pushed += 1;
                    } else {
                        st.total_fallback += 1;
                    }

                    // Opportunistically drain ready retirements outside the lock.
                    if st.host_finished + 3 < st.host_started {
                        st.host_finished += 1;
                    }
                    st.retired.take_ready(st.host_finished, st.ring.completed)
                });
                drop(to_drop);
                producer_shared.wake.notify_all();
            }

            with_state_lock(&producer_shared, |st| {
                // Ensure every waiting dependency is eventually satisfiable.
                let mut max_copy = st.signalled_deps.copy_sent;
                let mut max_tiles = st.signalled_deps.tiles_sent;
                let mut max_gfx = st.signalled_deps.gfx_sent;
                for job in &st.waiting_deps {
                    max_copy = max_copy.max(job.deps.copy_fence);
                    max_tiles = max_tiles.max(job.deps.tiles_fence);
                    max_gfx = max_gfx.max(job.deps.gfx_fence);
                }
                st.signalled_deps = Signalled {
                    copy_sent: max_copy,
                    tiles_sent: max_tiles,
                    gfx_sent: max_gfx,
                };
                st.producer_done = true;
            });
            producer_shared.wake.notify_all();
        });

        let worker_shared = shared.clone();
        let worker = thread::spawn(move || {
            loop {
                let acquired: Option<(usize, StressJob)>;
                let to_drop: Vec<DropCheck>;
                let mut done = false;

                {
                    let mut guard = worker_shared.state.lock().unwrap();
                    HOLDING_STATE_LOCK.with(|flag| flag.set(true));

                    // Promote dependency-satisfied jobs.
                    let mut remaining = VecDeque::new();
                    while let Some(job) = guard.waiting_deps.pop_front() {
                        if job.deps.all_signalled(guard.signalled_deps) {
                            guard.ready.push_back(job);
                        } else {
                            remaining.push_back(job);
                        }
                    }
                    guard.waiting_deps = remaining;

                    let hw = guard.hw_completed;
                    let _ = guard.ring.reclaim(hw);
                    assert!(guard.ring.completed <= guard.ring.signalled);
                    assert!(guard.ring.signalled < guard.ring.next_fence);

                    if !guard.ready.is_empty()
                        && let Some(idx) = guard.ring.acquire_idle()
                    {
                        let job = guard.ready.pop_front().unwrap();
                        acquired = Some((idx, job));
                    } else if guard.producer_done
                        && guard.waiting_deps.is_empty()
                        && guard.ready.is_empty()
                    {
                        guard.worker_done = true;
                        acquired = None;
                        done = true;
                    } else {
                        HOLDING_STATE_LOCK.with(|flag| flag.set(false));
                        let _guard = worker_shared
                            .wake
                            .wait_while(guard, |st| {
                                let has_slot = st.ring.in_flight_count() < RING_CAP
                                    || st.hw_completed > st.ring.completed;
                                let has_promotable = st
                                    .waiting_deps
                                    .iter()
                                    .any(|j| j.deps.all_signalled(st.signalled_deps));
                                let has_work = !st.ready.is_empty() || has_promotable;
                                !((has_work && has_slot)
                                    || (st.producer_done
                                        && st.waiting_deps.is_empty()
                                        && st.ready.is_empty()))
                            })
                            .unwrap();
                        continue;
                    }

                    let (hf, ac) = (guard.host_finished, guard.ring.completed);
                    to_drop = guard.retired.take_ready(hf, ac);
                    HOLDING_STATE_LOCK.with(|flag| flag.set(false));
                }

                // Drop retired items outside the state lock.
                drop(to_drop);

                if done {
                    worker_shared.wake.notify_all();
                    break;
                }

                if let Some((idx, job)) = acquired {
                    // Simulate recording outside the state lock.
                    let to_drop = with_state_lock(&worker_shared, |st| {
                        assert!(job.deps.all_signalled(st.signalled_deps));
                        let fence = st.ring.commit_signal(idx).expect("slot acquired as Recording");
                        assert!(st.ring.completed <= st.ring.signalled);
                        assert!(st.ring.signalled < st.ring.next_fence);
                        if st.hw_completed < fence {
                            st.hw_completed = st.hw_completed.max(fence.saturating_sub(1));
                        }
                        st.total_completed += 1;
                        st.retired.take_ready(st.host_finished, st.ring.completed)
                    });
                    drop(to_drop);
                    worker_shared.wake.notify_all();
                }
            }
        });

        let consumer_shared = shared.clone();
        let consumer = thread::spawn(move || {
            loop {
                let mut done = false;
                let to_drop = with_state_lock(&consumer_shared, |st| {
                    st.hw_completed = st.ring.signalled;
                    let _ = st.ring.reclaim(st.hw_completed);
                    st.host_finished = st.host_started;
                    assert!(st.ring.completed <= st.ring.signalled);
                    assert!(st.ring.signalled < st.ring.next_fence);
                    if st.worker_done
                        && st.ring.in_flight_count() == 0
                        && st.retired.len() == 0
                    {
                        done = true;
                    }
                    st.retired.take_ready(st.host_finished, st.ring.completed)
                });
                drop(to_drop);
                consumer_shared.wake.notify_all();
                if done {
                    break;
                }
                thread::yield_now();
            }
        });

        producer.join().unwrap();
        worker.join().unwrap();
        consumer.join().unwrap();

        with_state_lock(&shared, |st| {
            assert_eq!(st.total_enqueued + st.total_fallback, WAVES);
            assert_eq!(st.total_completed, st.total_enqueued);
            assert_eq!(st.ring.in_flight_count(), 0);
            assert_eq!(st.retired.len(), 0);
            assert!(st.ring.completed <= st.ring.signalled);
            assert!(st.ring.signalled < st.ring.next_fence);
            assert_eq!(
                dropped.load(Ordering::Relaxed),
                st.total_retired_pushed,
                "leaked DualRetired items"
            );
        });
    }

    #[test]
    fn dred_summary_uses_try_lock_without_blocking() {
        let slots = Arc::new(Mutex::new(vec![SlotSummary {
            slot: 2,
            fence: 42,
            dests: 7,
            cmd_list_ptr: 0x1234_5678,
        }]));

        // Unlocked path matches exact command list pointer.
        let hit = dred_summary_from(&slots, 0x1234_5678, 40, 42);
        assert!(hit.contains("(async_blas slot=2 fence=42 dests=7)"), "{hit}");
        assert!(hit.contains("completed=40 signalled=42 in_flight=1"), "{hit}");

        let miss = dred_summary_from(&slots, 0xdead_beef, 40, 42);
        assert!(!miss.contains("slot=2"), "{miss}");
        assert!(miss.contains("completed=40 signalled=42 in_flight=1"), "{miss}");

        // Held mutex must return immediately with "busy" annotation.
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder_slots = slots.clone();
        let holder = thread::spawn(move || {
            let _guard = holder_slots.lock().unwrap();
            locked_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        });
        locked_rx.recv().unwrap();

        let started = std::time::Instant::now();
        let busy = dred_summary_from(&slots, 0x1234_5678, 40, 42);
        assert!(started.elapsed() < std::time::Duration::from_millis(200));
        assert!(busy.contains("busy"), "{busy}");

        release_tx.send(()).unwrap();
        holder.join().unwrap();

        // Phase-0 stub stays non-blocking and reports idle.
        let idle = dred_summary(0);
        assert!(idle.contains("completed=0 signalled=0 in_flight=0"), "{idle}");
    }
}
