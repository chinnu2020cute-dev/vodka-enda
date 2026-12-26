// Copyright (C) 2026 the vodka-rdna contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! Sparse tile-backed memory for depth/stencil UAV twins (`LARP_TWIN_PAGES`).
//!
//! When enabled, a depth twin is created as a reserved 2D texture whose single
//! tile span (`Class::DepthTwins`) stays mapped while any subresource is open
//! for UAV access or referenced by an in-flight command list. Once all open
//! subresources leave UAV access, the span is held for [`KEEP_AFTER_LEAVE_MS`]
//! before being dropped so `sparse::send` can unmap it at a paced rate
//! (`LARP_TWIN_PAGES_BACK`) without head-of-line blocking geometry or RT unmaps.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};

use crate::sparse::{Class, Span, Sparse};

const MAX_SUBRESOURCES: u32 = u64::BITS;
const KEEP_AFTER_LEAVE_MS: u64 = 10_000;
const IDLE_REFRESH_MIN_MS: u64 = 1_000;
const AUTO_VRAM_CEILING: u64 = 10 << 30;

fn should_refresh_idle(prev: Option<u64>, now: u64) -> bool {
    prev.is_none_or(|p| now.saturating_sub(p) >= IDLE_REFRESH_MIN_MS)
}

fn parse_enabled(raw: Option<&str>, auto_on: bool) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        _ => auto_on,
    }
}

pub(crate) fn enabled() -> bool {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    static LOGGED: OnceLock<()> = OnceLock::new();
    let asked = ENV.get_or_init(|| std::env::var("LARP_TWIN_PAGES").ok());
    let auto_on = crate::cardmem::tight_budget()
        || crate::host::host().is_some_and(|h| {
            let mem = h.adapter_memory();
            mem != 0 && mem <= AUTO_VRAM_CEILING
        });
    let on = parse_enabled(asked.as_deref(), auto_on);
    LOGGED.get_or_init(|| {
        tracing::info!(
            on,
            auto = asked.as_deref().is_none_or(|v| v.trim().is_empty()),
            auto_on,
            "depth twins: sparse tile-backed pages (LARP_TWIN_PAGES)"
        );
    });
    on
}

/// Bitmask of all `mips * slices` subresources on one plane (`0` if empty or `> 64`).
pub(crate) fn all_subresources_mask(mips: u32, slices: u32) -> u64 {
    let total = mips.saturating_mul(slices);
    if (1..=MAX_SUBRESOURCES).contains(&total) {
        u64::MAX >> (MAX_SUBRESOURCES - total)
    } else {
        0
    }
}

/// Bitmask covering the subresources on `plane` named by a barrier's 6-word
/// descriptor (`[index_or_mip, mip_count, first_slice, slice_count, first_plane,
/// plane_count]`) for a texture with `mips` levels and `slices` array layers
/// (`<= 64` total per plane). Matches `barriers::subresource_in_range`.
pub(crate) fn subresource_mask(sub: [u32; 6], mips: u32, slices: u32, plane: u32) -> u64 {
    let total = mips.saturating_mul(slices);
    if total == 0 || total > MAX_SUBRESOURCES {
        return 0;
    }
    let all = u64::MAX >> (MAX_SUBRESOURCES - total);
    match sub {
        [u32::MAX, 0, ..] => all,
        [index, 0, ..] => {
            if index / total == plane {
                1u64 << (index % total)
            } else {
                0
            }
        }
        [mip, mip_count, slice, slice_count, first_plane, plane_count] => {
            if plane < first_plane || plane >= first_plane.saturating_add(plane_count) {
                return 0;
            }
            let mut mask = 0u64;
            let s_end = slice.saturating_add(slice_count).min(slices);
            let m_end = mip.saturating_add(mip_count).min(mips);
            for s in slice..s_end {
                for m in mip..m_end {
                    let bit = m + s * mips;
                    if bit < MAX_SUBRESOURCES {
                        mask |= 1u64 << bit;
                    }
                }
            }
            mask
        }
    }
}

#[derive(Default)]
struct TwinState {
    open_mask: u64,
    held_span: Option<Span>,
    left_at_ms: Option<u64>,
    was_mapped: bool,
}

impl TwinState {
    /// Publish an open range only after it has backing. In particular, a failed
    /// first use must not cancel idle expiry or leave a phantom open plane.
    fn try_enter(&mut self, mask: u64, ensure: impl FnOnce(&mut Self) -> bool) -> Result<(), ()> {
        if mask != 0 {
            if !ensure(self) {
                return Err(());
            }
            self.apply_enter(mask);
        }
        Ok(())
    }

    fn apply_enter(&mut self, mask: u64) {
        self.open_mask |= mask;
        self.left_at_ms = None;
    }

    fn apply_leave(&mut self, mask: u64, now: u64) -> bool {
        self.open_mask &= !mask;
        self.try_arm_idle(now)
    }

    fn try_arm_idle(&mut self, now: u64) -> bool {
        if self.open_mask == 0 && self.held_span.is_some() && should_refresh_idle(self.left_at_ms, now) {
            self.left_at_ms = Some(now);
            true
        } else {
            false
        }
    }

    fn can_expire(&self, at: u64) -> bool {
        self.left_at_ms == Some(at) && self.open_mask == 0
    }
}

pub(crate) struct TwinPages {
    sparse: Arc<Sparse>,
    mips: u32,
    slices: u32,
    plane: u32,
    state: Mutex<TwinState>,
    // Inject exhaustion on one real reserved resource without consuming VRAM
    // or changing the behaviour of concurrent tests or other planes.
    #[cfg(test)]
    pub(super) fail_backing: std::sync::atomic::AtomicBool,
}

static IDLE_TWINS: Mutex<VecDeque<(u64, Weak<TwinPages>)>> = Mutex::new(VecDeque::new());
static MADE: AtomicU64 = AtomicU64::new(0);
static WHOLE_BYTES: AtomicU64 = AtomicU64::new(0);
static ACTIVE_TWINS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static REMAPPED: AtomicU64 = AtomicU64::new(0);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Pushes `(at_ms, pages)` onto the idle release queue. Callers must NOT hold
/// `TwinPages::state` or `Twin::plane_pages` to preserve lock ordering.
pub(crate) fn enqueue_idle(at_ms: u64, pages: &Arc<TwinPages>) {
    lock(&IDLE_TWINS).push_back((at_ms, Arc::downgrade(pages)));
}

impl TwinPages {
    /// Creates a reserved 2D depth-twin texture backed by `Class::DepthTwins`
    /// tiles for `plane` (`0` for single-plane depth or depth plane twin, `1`
    /// for stencil colour twin). When `starts_open` is true, its tiles start
    /// mapped and open; otherwise it stays unmapped until first UAV view/barrier
    /// use. Returns `None` if disabled, unsupported, or the texture has more
    /// than 64 subresources.
    pub(crate) fn try_make(
        desc: &D3D12_RESOURCE_DESC,
        state: D3D12_RESOURCE_STATES,
        plane: u32,
        starts_open: bool,
    ) -> Option<(ID3D12Resource, Arc<Self>)> {
        let mips = u32::from(desc.MipLevels);
        let slices = u32::from(desc.DepthOrArraySize);
        let all = all_subresources_mask(mips, slices);
        if !enabled() || all == 0 {
            return None;
        }
        let sparse = Sparse::texture(desc, state, Class::DepthTwins)?;
        let size = sparse.size();
        let resource = sparse.resource().clone();
        let initial = if starts_open {
            let span = sparse.whole()?;
            ACTIVE_TWINS.fetch_add(1, Relaxed);
            ACTIVE_BYTES.fetch_add(size, Relaxed);
            TwinState {
                open_mask: all,
                held_span: Some(span),
                left_at_ms: None,
                was_mapped: true,
            }
        } else {
            TwinState::default()
        };
        WHOLE_BYTES.fetch_add(size, Relaxed);
        MADE.fetch_add(1, Relaxed);
        let pages = Arc::new(Self {
            sparse,
            mips,
            slices,
            plane,
            state: Mutex::new(initial),
            #[cfg(test)]
            fail_backing: Default::default(),
        });
        Some((resource, pages))
    }

    fn ensure_held_locked(&self, st: &mut TwinState) -> bool {
        if st.held_span.is_some() {
            return true;
        }
        #[cfg(test)]
        if self.fail_backing.load(Relaxed) {
            return false;
        }
        let Some(held) = self.sparse.whole() else {
            return false;
        };
        if st.was_mapped {
            REMAPPED.fetch_add(1, Relaxed);
        }
        st.was_mapped = true;
        st.held_span = Some(held);
        ACTIVE_TWINS.fetch_add(1, Relaxed);
        ACTIVE_BYTES.fetch_add(self.sparse.size(), Relaxed);
        true
    }

    /// Ensures the twin's tiles are mapped when a descriptor view is bound,
    /// scheduling idle expiry if no UAV barrier currently holds it open.
    pub(crate) fn touch(self: &Arc<Self>) -> Option<()> {
        let now = crate::host::now_ms();
        let enqueue = {
            let mut st = lock(&self.state);
            if !self.ensure_held_locked(&mut st) {
                return None;
            }
            st.try_arm_idle(now)
        };
        if enqueue {
            enqueue_idle(now, self);
        }
        Some(())
    }

    /// Ensures this twin's tiles are mapped for a command list recording work
    /// against `sub` (without mutating `open_mask`, which advances strictly in
    /// submission order via [`Self::submit_enter`] / [`Self::submit_leave`]).
    /// Returns `Ok(None)` when `sub` does not touch this plane, or `Err(())` if
    /// tile allocation failed.
    pub(crate) fn pin(self: &Arc<Self>, sub: [u32; 6]) -> Result<Option<Span>, ()> {
        let mask = subresource_mask(sub, self.mips, self.slices, self.plane);
        if mask == 0 {
            return Ok(None);
        }
        self.pin_whole().map(Some)
    }

    /// Ensures this twin's tiles are mapped for a command list (e.g. legacy UAV
    /// barrier), arming idle expiry if no UAV layout currently holds it open.
    pub(crate) fn pin_whole(self: &Arc<Self>) -> Result<Span, ()> {
        let now = crate::host::now_ms();
        let (list_span, enqueue) = {
            let mut st = lock(&self.state);
            if !self.ensure_held_locked(&mut st) {
                return Err(());
            }
            let Some(span) = self.sparse.whole() else {
                return Err(());
            };
            (span, st.try_arm_idle(now))
        };
        if enqueue {
            enqueue_idle(now, self);
        }
        Ok(list_span)
    }

    /// Returns a list-held [`Span`] if this twin is already mapped and `sub`
    /// touches this plane; never maps an unmapped twin or mutates `open_mask`.
    pub(crate) fn hold_mapped(&self, sub: [u32; 6]) -> Option<Span> {
        if subresource_mask(sub, self.mips, self.slices, self.plane) == 0 {
            return None;
        }
        let st = lock(&self.state);
        st.held_span.as_ref().map(|_| {
            self.sparse.whole().unwrap_or_else(|| {
                crate::host::fail(format_args!("failed to retain an already mapped depth twin"))
            })
        })
    }

    /// Submission-order entry for an already computed subresource `mask`.
    pub(crate) fn submit_enter_mask(&self, mask: u64) -> Result<(), ()> {
        lock(&self.state).try_enter(mask, |st| self.ensure_held_locked(st))
    }

    /// Submission-order entry for barrier range `sub`.
    pub(crate) fn submit_enter(&self, sub: [u32; 6]) -> Result<(), ()> {
        let mask = subresource_mask(sub, self.mips, self.slices, self.plane);
        self.submit_enter_mask(mask)
    }

    /// Submission-order leave for an already computed subresource `mask`.
    /// Returns `Some(now_ms)` when the caller must call [`enqueue_idle`] after
    /// dropping any outer locks.
    pub(crate) fn submit_leave_mask_no_queue(&self, mask: u64) -> Option<u64> {
        if mask == 0 {
            return None;
        }
        let now = crate::host::now_ms();
        let mut st = lock(&self.state);
        st.apply_leave(mask, now).then_some(now)
    }

    /// Submission-order leave for barrier range `sub`.
    pub(crate) fn submit_leave(self: &Arc<Self>, sub: [u32; 6]) {
        let mask = subresource_mask(sub, self.mips, self.slices, self.plane);
        if let Some(now) = self.submit_leave_mask_no_queue(mask) {
            enqueue_idle(now, self);
        }
    }
}

impl Drop for TwinPages {
    fn drop(&mut self) {
        if self
            .state
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .held_span
            .is_some()
        {
            ACTIVE_TWINS.fetch_sub(1, Relaxed);
            ACTIVE_BYTES.fetch_sub(self.sparse.size(), Relaxed);
        }
        MADE.fetch_sub(1, Relaxed);
        WHOLE_BYTES.fetch_sub(self.sparse.size(), Relaxed);
    }
}

/// Drops idle twin spans older than [`KEEP_AFTER_LEAVE_MS`], handing their
/// tiles to `sparse::send`'s paced `idle_twins` queue.
pub(crate) fn sweep_idle(now_ms: u64) {
    let cutoff = now_ms.saturating_sub(KEEP_AFTER_LEAVE_MS);
    loop {
        let entry = {
            let mut q = lock(&IDLE_TWINS);
            if q.front().is_none_or(|&(at, _)| at > cutoff) {
                return;
            }
            q.pop_front()
        };
        let Some((at, weak)) = entry else { return };
        let Some(pages) = weak.upgrade() else { continue };
        let dropped = {
            let mut st = lock(&pages.state);
            if st.can_expire(at) {
                st.left_at_ms = None;
                st.held_span.take()
            } else {
                None
            }
        };
        if dropped.is_some() {
            ACTIVE_TWINS.fetch_sub(1, Relaxed);
            ACTIVE_BYTES.fetch_sub(pages.sparse.size(), Relaxed);
            RELEASED.fetch_add(1, Relaxed);
            drop(dropped);
        }
    }
}

/// One-line summary of sparse depth-twin usage for diagnostics/logs, or `None`
/// if no sparse twins were created.
pub(crate) fn summary() -> Option<String> {
    let made = MADE.load(Relaxed);
    if made == 0 {
        return None;
    }
    let whole_mb = WHOLE_BYTES.load(Relaxed) >> 20;
    let active = ACTIVE_TWINS.load(Relaxed);
    let active_mb = ACTIVE_BYTES.load(Relaxed) >> 20;
    let released = RELEASED.load(Relaxed);
    let remapped = REMAPPED.load(Relaxed);
    Some(format!(
        "depth twin pages: {made} sparse twins ({whole_mb} MiB virtual, {active} mapped / {active_mb} MiB live), released {released}, remapped {remapped}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_first_pin_cannot_open_a_plane_or_cancel_expiry() {
        let mut state = TwinState { left_at_ms: Some(12), ..Default::default() };
        assert_eq!(state.try_enter(0, |_| panic!("unrelated plane")), Ok(()));
        assert_eq!(state.try_enter(2, |_| false), Err(()));
        assert!(state.can_expire(12));
        assert_eq!(state.try_enter(2, |_| true), Ok(()));
        assert_eq!(state.open_mask, 2);
        assert_eq!(state.left_at_ms, None);
        assert_eq!(state.try_enter(4, |_| false), Err(()));
        assert_eq!(state.open_mask, 2);
    }

    #[test]
    fn parse_enabled_respects_explicit_values_and_auto_default() {
        assert!(!parse_enabled(None, false));
        assert!(parse_enabled(None, true));
        assert!(parse_enabled(Some("auto"), true));
        assert!(!parse_enabled(Some("auto"), false));
        for on in ["1", "on", "TRUE", " yes "] {
            assert!(parse_enabled(Some(on), false), "{on}");
        }
        for off in ["0", "off", "False", "no"] {
            assert!(!parse_enabled(Some(off), true), "{off}");
        }
    }

    #[test]
    fn subresource_mask_handles_all_single_ranges_and_planes() {
        // 3 mips x 2 slices = 6 subresources per plane.
        assert_eq!(subresource_mask([u32::MAX, 0, 0, 0, 0, 0], 3, 2, 0), 0b11_1111);
        assert_eq!(subresource_mask([u32::MAX, 0, 0, 0, 0, 0], 3, 2, 1), 0b11_1111);

        // Flat indices route strictly to their own plane.
        assert_eq!(subresource_mask([4, 0, 0, 0, 0, 0], 3, 2, 0), 1 << 4);
        assert_eq!(subresource_mask([4, 0, 0, 0, 0, 0], 3, 2, 1), 0);
        assert_eq!(subresource_mask([9, 0, 0, 0, 0, 0], 3, 2, 0), 0);
        assert_eq!(subresource_mask([9, 0, 0, 0, 0, 0], 3, 2, 1), 1 << 3);
        assert_eq!(subresource_mask([12, 0, 0, 0, 0, 0], 3, 2, 0), 0);
        assert_eq!(subresource_mask([12, 0, 0, 0, 0, 0], 3, 2, 1), 0);

        // Range descriptors filter by FirstPlane / NumPlanes.
        // mip 1..3, slice 0..2 on 3 mips x 2 slices -> bits 1,2,4,5.
        assert_eq!(subresource_mask([1, 2, 0, 2, 0, 1], 3, 2, 0), 0b11_0110);
        assert_eq!(subresource_mask([1, 2, 0, 2, 0, 1], 3, 2, 1), 0);
        assert_eq!(subresource_mask([1, 2, 0, 2, 1, 1], 3, 2, 0), 0);
        assert_eq!(subresource_mask([1, 2, 0, 2, 1, 1], 3, 2, 1), 0b11_0110);
        assert_eq!(subresource_mask([1, 2, 0, 2, 0, 2], 3, 2, 0), 0b11_0110);
        assert_eq!(subresource_mask([1, 2, 0, 2, 0, 2], 3, 2, 1), 0b11_0110);
        assert_eq!(subresource_mask([1, 2, 0, 2, 0, 0], 3, 2, 0), 0);

        // > 64 subresources per plane returns 0 safely.
        assert_eq!(all_subresources_mask(8, 9), 0);
        assert_eq!(subresource_mask([u32::MAX, 0, 0, 0, 0, 0], 8, 9, 0), 0);
    }

    #[test]
    fn idle_refresh_throttles_within_one_second() {
        assert!(should_refresh_idle(None, 0));
        assert!(should_refresh_idle(None, 500));
        assert!(!should_refresh_idle(Some(1_000), 1_000));
        assert!(!should_refresh_idle(Some(1_000), 1_999));
        assert!(should_refresh_idle(Some(1_000), 2_000));
        assert!(!should_refresh_idle(Some(5_000), 4_000));
    }

    #[test]
    fn twin_state_tracks_open_mask_idle_throttle_cancel_and_expiry() {
        let mut st = TwinState::default();
        assert_eq!(st.open_mask, 0);
        assert!(!st.try_arm_idle(100), "unmapped twin must not arm idle");

        // Enter subresources 0 and 1 (without a real D3D12 Span; expiry checks only state flags).
        st.apply_enter(0b01);
        assert_eq!(st.open_mask, 0b01);
        assert_eq!(st.left_at_ms, None);
        st.apply_enter(0b10);
        assert_eq!(st.open_mask, 0b11);

        // Closing one subresource keeps the twin open.
        assert!(!st.apply_leave(0b01, 1_000));
        assert_eq!(st.open_mask, 0b10);
        assert_eq!(st.left_at_ms, None);

        // Closing the final subresource arms idle only when mapped.
        assert!(!st.apply_leave(0b10, 1_000));
        assert_eq!(st.open_mask, 0);

        // Simulate a mapped state: leave arms idle, throttles within 1 s, refreshes after 1 s.
        // We check the state transition directly by setting `left_at_ms` through `should_refresh_idle`
        // and verifying `apply_enter` cancels expiry and `can_expire` enforces exact timestamp + closed mask.
        st.left_at_ms = Some(1_000);
        assert!(!st.can_expire(999));
        assert!(st.can_expire(1_000));

        // Re-enter cancels pending expiry.
        st.apply_enter(0b01);
        assert_eq!(st.left_at_ms, None);
        assert!(!st.can_expire(1_000));
        assert!(!st.apply_leave(0b01, 1_500));
    }
}
