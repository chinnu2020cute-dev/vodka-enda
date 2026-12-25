// SPDX-License-Identifier: GPL-3.0-or-later
//! Adaptive startup preload retention, warm-blob fast skip, hysteretic
//! background refill, and lock-free per-frame rebuild pacing for graphics PSOs.
//!
//! Dynamic `copy_cap - room` headroom scaling and hysteretic background refill
//! are adapted in design from Coroq's `preload_card.rs` (`GPL-3.0-or-later`).
//!
//! Switches (all runtime-only; none affect shader translation or blob keys):
//! - `LARP_PIPELINE_UNSEEN`: `auto` (default), `release` (`1`/`on`/`true`/`yes`),
//!   `force`, or `keep` (`0`/`off`/`false`/`no`).
//! - `LARP_PRELOAD_ROOM_MB`: headroom reserved under `cardmem::copy_cap` for
//!   `TIER_DRAWN` PSOs (default `1024` MiB; `0` = strict 60% budget ceiling).
//! - `LARP_PRELOAD_REFILL`: enable background refill when VRAM/RAM recover
//!   (default on outside `keep`; `0`/`off`/`false`/`no` disables).
//! - `LARP_PRELOAD_PAST_CEILING`: keep/refill `TIER_DRAWN` past the VRAM ceiling
//!   on non-tight-budget (`>= 10 GiB`) cards while host commit and physical RAM
//!   remain spacious (default on; `0`/`off`/`false`/`no` disables).
//! - `LARP_PIPELINE_REBUILD_BUDGET_MS`: per-frame synchronous rebuild cap for
//!   deferred async-geometry PSOs (default `6` ms, clamped to `0..=50`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::{TIER_DRAWN, TIER_NO_DEPTH_OTHER, TIER_NO_DEPTH_SHADOW, TIER_NONE};

pub(super) const SWITCH_MODE: &str = "LARP_PIPELINE_UNSEEN";
pub(super) const SWITCH_REBUILD_BUDGET: &str = "LARP_PIPELINE_REBUILD_BUDGET_MS";
const SWITCH_ROOM_MB: &str = "LARP_PRELOAD_ROOM_MB";
const SWITCH_REFILL: &str = "LARP_PRELOAD_REFILL";
const SWITCH_PAST_CEILING: &str = "LARP_PRELOAD_PAST_CEILING";

const BASE_TENTHS: u64 = 6;
const LOWER_UNSEEN_TENTHS: u64 = 5;
const DEFAULT_ROOM_MB: u64 = 1024;
const HOST_STAY_MIN_BYTES: u64 = 4 << 30;
const HOST_REFILL_MIN_BYTES: u64 = 6 << 30;
const REFILL_MARGIN_BYTES: u64 = 512 << 20;
const DEFAULT_REBUILD_BUDGET_MS: u64 = 6;
const MAX_REBUILD_BUDGET_MS: u64 = 50;
const SAMPLE_STRIDE: u64 = 32;

pub(super) const REFILL_INTERVAL: Duration = Duration::from_secs(2);
pub(super) const REFILL_BATCH: usize = 64;
pub(super) const MIN_DRAWN_FOR_RELEASE: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Auto,
    Release,
    ForceRelease,
    Keep,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CardSample {
    pub(super) budget: u64,
    pub(super) used: u64,
    pub(super) copy_cap: u64,
    pub(super) tight: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HostSample {
    pub(super) commit: u64,
    pub(super) phys: u64,
}

fn parse_mode(value: Option<&str>) -> Mode {
    let Some(raw) = value else {
        return Mode::Auto;
    };
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "" | "auto" => Mode::Auto,
        "release" | "1" | "on" | "true" | "yes" => Mode::Release,
        "force" => Mode::ForceRelease,
        "keep" | "0" | "off" | "false" | "no" => Mode::Keep,
        _ => {
            tracing::warn!(
                value = raw,
                "{SWITCH_MODE}: unrecognized value (expected auto, release, force, or keep); using auto"
            );
            Mode::Auto
        }
    }
}

fn parse_room_bytes(value: Option<&str>) -> Option<u64> {
    let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(DEFAULT_ROOM_MB << 20);
    };
    match raw.parse::<u64>() {
        Ok(0) => None,
        Ok(mb) => Some(mb.saturating_mul(1 << 20)),
        Err(_) => {
            tracing::warn!(
                value = raw,
                "{SWITCH_ROOM_MB}: unrecognized megabyte value (expected 0 or unsigned integer); using {DEFAULT_ROOM_MB} MiB"
            );
            Some(DEFAULT_ROOM_MB << 20)
        }
    }
}

fn parse_bool_default_on(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn parse_rebuild_budget_ms(value: Option<&str>) -> u64 {
    let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_REBUILD_BUDGET_MS;
    };
    match raw.parse::<u64>() {
        Ok(ms) => ms.min(MAX_REBUILD_BUDGET_MS),
        Err(_) => {
            tracing::warn!(
                value = raw,
                "{SWITCH_REBUILD_BUDGET}: unrecognized millisecond value (expected 0..={MAX_REBUILD_BUDGET_MS}); using {DEFAULT_REBUILD_BUDGET_MS} ms"
            );
            DEFAULT_REBUILD_BUDGET_MS
        }
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_mode(std::env::var(SWITCH_MODE).ok().as_deref());
        tracing::info!(
            mode = ?m,
            "{SWITCH_MODE}: graphics pipeline preload retention mode (auto, release, force, or keep)"
        );
        m
    })
}

fn room_bytes() -> Option<u64> {
    static ROOM: OnceLock<Option<u64>> = OnceLock::new();
    *ROOM.get_or_init(|| {
        let room = parse_room_bytes(std::env::var(SWITCH_ROOM_MB).ok().as_deref());
        tracing::info!(
            room_mb = room.map(|b| b >> 20),
            "{SWITCH_ROOM_MB}: room reserved under placed-copy cap for drawn pipelines (0 = 60% budget only)"
        );
        room
    })
}

pub(super) fn refill_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let m = mode();
        let asked = parse_bool_default_on(std::env::var(SWITCH_REFILL).ok().as_deref());
        let on = m != Mode::Keep && asked;
        tracing::info!(
            on,
            interval_s = REFILL_INTERVAL.as_secs(),
            batch = REFILL_BATCH,
            margin_mb = REFILL_MARGIN_BYTES >> 20,
            "{SWITCH_REFILL}: background refill of deferred preload pipelines"
        );
        on
    })
}

fn past_ceiling_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_bool_default_on(std::env::var(SWITCH_PAST_CEILING).ok().as_deref());
        tracing::info!(
            on,
            stay_floor_mb = HOST_STAY_MIN_BYTES >> 20,
            refill_floor_mb = HOST_REFILL_MIN_BYTES >> 20,
            "{SWITCH_PAST_CEILING}: keep/refill drawn pipelines past VRAM ceiling on >=10 GiB cards with host RAM headroom"
        );
        on
    })
}

fn rebuild_budget_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        let ms = parse_rebuild_budget_ms(std::env::var(SWITCH_REBUILD_BUDGET).ok().as_deref());
        tracing::info!(
            budget_ms = ms,
            "{SWITCH_REBUILD_BUDGET}: per-frame synchronous rebuild cap for deferred async geometry"
        );
        ms
    })
}

pub(super) fn tier_ceiling(tier: u8, mode: Mode, card: CardSample, room_bytes: Option<u64>) -> u64 {
    let six = card.budget / 10 * BASE_TENTHS;
    if mode == Mode::Keep {
        return six;
    }
    match tier {
        TIER_DRAWN => room_bytes.map_or(six, |room| six.max(card.copy_cap.saturating_sub(room))),
        TIER_NO_DEPTH_SHADOW => six,
        TIER_NO_DEPTH_OTHER | TIER_NONE => card.budget / 10 * LOWER_UNSEEN_TENTHS,
        _ => six,
    }
}

fn force_defers_tier(tier: u8, mode: Mode, drawn_count: usize) -> bool {
    tier != TIER_DRAWN
        && (mode == Mode::ForceRelease || (mode == Mode::Release && drawn_count >= MIN_DRAWN_FOR_RELEASE))
}

static CARD_CEILING_HIT: AtomicBool = AtomicBool::new(false);

pub(super) fn card_ceiling_hit() -> bool {
    CARD_CEILING_HIT.load(Ordering::Relaxed)
}

fn allows_keep_with_reason(
    tier: u8,
    mode: Mode,
    drawn_count: usize,
    card: Option<CardSample>,
    host: impl FnOnce() -> Option<HostSample>,
    room_bytes: Option<u64>,
    past_ceiling: bool,
) -> (bool, bool) {
    if force_defers_tier(tier, mode, drawn_count) {
        return (false, false);
    }
    let Some(c) = card else {
        return (true, false);
    };
    if c.used <= tier_ceiling(tier, mode, c, room_bytes) {
        return (true, false);
    }
    if mode != Mode::Keep && tier == TIER_DRAWN && past_ceiling && !c.tight {
        let ok = host().is_some_and(|h| h.commit >= HOST_STAY_MIN_BYTES && h.phys >= HOST_STAY_MIN_BYTES);
        return (ok, !ok);
    }
    (false, true)
}

#[cfg(test)]
pub(super) fn allows_keep(
    tier: u8,
    mode: Mode,
    drawn_count: usize,
    card: Option<CardSample>,
    host: impl FnOnce() -> Option<HostSample>,
    room_bytes: Option<u64>,
    past_ceiling: bool,
) -> bool {
    allows_keep_with_reason(tier, mode, drawn_count, card, host, room_bytes, past_ceiling).0
}

pub(super) fn allows_refill(
    tier: u8,
    mode: Mode,
    drawn_count: usize,
    card: Option<CardSample>,
    host: impl FnOnce() -> Option<HostSample>,
    room_bytes: Option<u64>,
    past_ceiling: bool,
) -> bool {
    if mode == Mode::Keep || force_defers_tier(tier, mode, drawn_count) {
        return false;
    }
    let Some(c) = card else {
        return false;
    };
    if c.used.saturating_add(REFILL_MARGIN_BYTES) <= tier_ceiling(tier, mode, c, room_bytes) {
        return true;
    }
    if tier == TIER_DRAWN && past_ceiling && !c.tight {
        return host().is_some_and(|h| h.commit >= HOST_REFILL_MIN_BYTES && h.phys >= HOST_REFILL_MIN_BYTES);
    }
    false
}

pub(super) fn refill_eligible_tier(tier: u8, mode: Mode, drawn_count: usize) -> bool {
    if mode == Mode::Keep {
        return false;
    }
    !force_defers_tier(tier, mode, drawn_count)
}

pub(super) fn refill_eligible(tier: u8, drawn_count: usize) -> bool {
    refill_enabled() && refill_eligible_tier(tier, mode(), drawn_count)
}

pub(super) fn live_card_sample() -> Option<CardSample> {
    let f = crate::cardmem::figures()?;
    Some(CardSample {
        budget: f.budget,
        used: f.used,
        copy_cap: crate::cardmem::copy_cap(f.budget),
        tight: crate::cardmem::tight_budget(),
    })
}

fn to_host_sample(headroom: Option<(u64, u64)>) -> Option<HostSample> {
    headroom.map(|(commit, phys)| HostSample { commit, phys })
}

struct TierSampler {
    checks: [AtomicU64; 4],
    cached: [AtomicBool; 4],
}

impl TierSampler {
    const fn new() -> Self {
        Self {
            checks: [const { AtomicU64::new(0) }; 4],
            cached: [const { AtomicBool::new(true) }; 4],
        }
    }

    fn allows(&self, tier: u8, eval: impl FnOnce() -> bool) -> bool {
        let idx = (tier as usize).min(3);
        if self.checks[idx].fetch_add(1, Ordering::Relaxed).is_multiple_of(SAMPLE_STRIDE) {
            let ok = eval();
            self.cached[idx].store(ok, Ordering::Relaxed);
            ok
        } else {
            self.cached[idx].load(Ordering::Relaxed)
        }
    }
}

static SAMPLER: TierSampler = TierSampler::new();

pub(super) fn live_allows_keep(
    tier: u8,
    drawn_count: usize,
    host: impl FnOnce() -> Option<(u64, u64)>,
) -> bool {
    let m = mode();
    if force_defers_tier(tier, m, drawn_count) {
        return false;
    }
    SAMPLER.allows(tier, || {
        let (ok, hit_card_ceiling) = allows_keep_with_reason(
            tier,
            m,
            drawn_count,
            live_card_sample(),
            || to_host_sample(host()),
            room_bytes(),
            past_ceiling_enabled(),
        );
        if hit_card_ceiling {
            CARD_CEILING_HIT.store(true, Ordering::Relaxed);
        }
        ok
    })
}

pub(super) fn live_allows_keep_fresh(
    tier: u8,
    drawn_count: usize,
    host: impl FnOnce() -> Option<(u64, u64)>,
) -> bool {
    let (ok, hit_card_ceiling) = allows_keep_with_reason(
        tier,
        mode(),
        drawn_count,
        live_card_sample(),
        || to_host_sample(host()),
        room_bytes(),
        past_ceiling_enabled(),
    );
    if hit_card_ceiling {
        CARD_CEILING_HIT.store(true, Ordering::Relaxed);
    }
    ok
}

pub(super) fn allows_refill_snapshot(
    tier: u8,
    drawn_count: usize,
    card: Option<CardSample>,
    headroom: Option<(u64, u64)>,
) -> bool {
    allows_refill(
        tier,
        mode(),
        drawn_count,
        card,
        || to_host_sample(headroom),
        room_bytes(),
        past_ceiling_enabled(),
    )
}

const SPENT_BITS: u32 = 22;
const SPENT_MASK: u64 = (1u64 << SPENT_BITS) - 1;
const IN_FLIGHT_SHIFT: u32 = 22;
const IN_FLIGHT_MASK: u64 = 0xF;
const FRAME_SHIFT: u32 = 26;
const FRAME_MASK: u64 = (1u64 << (64 - FRAME_SHIFT)) - 1;
const UNSET_FRAME: u64 = FRAME_MASK;

fn normalize_frame(frame: u64) -> u64 {
    let f = frame & FRAME_MASK;
    if f == UNSET_FRAME { f - 1 } else { f }
}

const fn pack(frame: u64, in_flight: u64, spent_us: u64) -> u64 {
    (frame << FRAME_SHIFT)
        | ((in_flight & IN_FLIGHT_MASK) << IN_FLIGHT_SHIFT)
        | (spent_us & SPENT_MASK)
}

/// Lock-free single-word per-frame rebuild budget allowing at most one
/// concurrent synchronous rebuild of deferred async geometry per frame.
pub(super) struct RebuildBudget {
    state: AtomicU64,
}

impl RebuildBudget {
    pub(super) const fn new() -> Self {
        Self { state: AtomicU64::new(pack(UNSET_FRAME, 0, 0)) }
    }

    pub(super) fn try_acquire(&self, frame: u64, budget_us: u64) -> Option<u64> {
        if budget_us == 0 {
            return None;
        }
        let f = normalize_frame(frame);
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let cur_frame = (cur >> FRAME_SHIFT) & FRAME_MASK;
            let in_flight = (cur >> IN_FLIGHT_SHIFT) & IN_FLIGHT_MASK;
            let spent_us = cur & SPENT_MASK;
            let next = if cur_frame == UNSET_FRAME || f > cur_frame {
                pack(f, 1, 0)
            } else if f < cur_frame || in_flight > 0 || spent_us >= budget_us {
                return None;
            } else {
                pack(f, 1, spent_us)
            };
            match self.state.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(f),
                Err(actual) => cur = actual,
            }
        }
    }

    pub(super) fn release(&self, frame_slot: u64, elapsed_us: u64) {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let cur_frame = (cur >> FRAME_SHIFT) & FRAME_MASK;
            if cur_frame != frame_slot {
                return;
            }
            let in_flight = (cur >> IN_FLIGHT_SHIFT) & IN_FLIGHT_MASK;
            let spent_us = cur & SPENT_MASK;
            let next = pack(
                cur_frame,
                in_flight.saturating_sub(1),
                spent_us.saturating_add(elapsed_us).min(SPENT_MASK),
            );
            match self.state.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }
}

static REBUILD_BUDGET: RebuildBudget = RebuildBudget::new();
static DEFERRED_PRELOADS: AtomicU64 = AtomicU64::new(0);
static REFILLED: AtomicU64 = AtomicU64::new(0);
static DEFERRED_GEO_SKIPPED: AtomicU64 = AtomicU64::new(0);
static DEFERRED_GEO_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SYNC_DEFERRED_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn record_wait(bucket: &[AtomicU64; 3], took: Duration) -> u64 {
    let us = took.as_micros().min(u64::MAX as u128) as u64;
    bucket[0].fetch_add(1, Ordering::Relaxed);
    bucket[1].fetch_add(us, Ordering::Relaxed);
    bucket[2].fetch_max(us, Ordering::Relaxed);
    us
}

pub(super) struct RebuildPermit {
    budget: &'static RebuildBudget,
    frame_slot: u64,
    began: Instant,
    active: bool,
}

impl RebuildPermit {
    pub(super) fn cancel(mut self) {
        self.active = false;
        self.budget.release(self.frame_slot, 0);
    }
}

impl Drop for RebuildPermit {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let elapsed_us = record_wait(&DEFERRED_GEO_WAITS, self.began.elapsed());
        self.budget.release(self.frame_slot, elapsed_us);
    }
}

pub(super) fn try_acquire_rebuild(frame: u64) -> Option<RebuildPermit> {
    let budget_us = rebuild_budget_ms().saturating_mul(1_000);
    match REBUILD_BUDGET.try_acquire(frame, budget_us) {
        Some(frame_slot) => Some(RebuildPermit {
            budget: &REBUILD_BUDGET,
            frame_slot,
            began: Instant::now(),
            active: true,
        }),
        None => {
            DEFERRED_GEO_SKIPPED.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

pub(super) fn note_deferred_preload() {
    DEFERRED_PRELOADS.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn note_refilled() {
    REFILLED.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn note_sync_deferred_wait(took: Duration) {
    record_wait(&SYNC_DEFERRED_WAITS, took);
}

fn format_wait(bucket: &[AtomicU64; 3]) -> String {
    let count = bucket[0].load(Ordering::Relaxed);
    let total_ms = bucket[1].load(Ordering::Relaxed) as f64 / 1_000.0;
    let max_ms = bucket[2].load(Ordering::Relaxed) as f64 / 1_000.0;
    format!("{count} ({total_ms:.1} ms total, max {max_ms:.1} ms)")
}

pub(crate) fn summary() -> Option<String> {
    let m = mode();
    let deferred = DEFERRED_PRELOADS.load(Ordering::Relaxed);
    let refilled = REFILLED.load(Ordering::Relaxed);
    let geo_count = DEFERRED_GEO_WAITS[0].load(Ordering::Relaxed);
    let skipped = DEFERRED_GEO_SKIPPED.load(Ordering::Relaxed);
    let sync_count = SYNC_DEFERRED_WAITS[0].load(Ordering::Relaxed);
    if m == Mode::Keep && deferred == 0 && refilled == 0 && geo_count == 0 && skipped == 0 && sync_count == 0 {
        return None;
    }
    Some(format!(
        "pipelines retention ({SWITCH_MODE}={m:?}, budget {} ms): deferred {deferred}, refilled {refilled}; \
         deferred geometry waits {}, skipped over budget {skipped}; deferred sync waits {}",
        rebuild_budget_ms(),
        format_wait(&DEFERRED_GEO_WAITS),
        format_wait(&SYNC_DEFERRED_WAITS),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn card_16g(used: u64) -> CardSample {
        let budget = 14_400 * MIB;
        CardSample {
            budget,
            used,
            copy_cap: budget / 10 * 8,
            tight: false,
        }
    }

    fn card_8g(used: u64) -> CardSample {
        let budget = 7_200 * MIB;
        CardSample {
            budget,
            used,
            copy_cap: budget / 10 * 8 - 512 * MIB,
            tight: true,
        }
    }

    #[test]
    fn env_parsers_handle_expected_values() {
        assert_eq!(parse_mode(None), Mode::Auto);
        assert_eq!(parse_mode(Some(" AUTO ")), Mode::Auto);
        assert_eq!(parse_mode(Some("release")), Mode::Release);
        assert_eq!(parse_mode(Some("1")), Mode::Release);
        assert_eq!(parse_mode(Some("yes")), Mode::Release);
        assert_eq!(parse_mode(Some("force")), Mode::ForceRelease);
        assert_eq!(parse_mode(Some("keep")), Mode::Keep);
        assert_eq!(parse_mode(Some("0")), Mode::Keep);
        assert_eq!(parse_mode(Some("bogus")), Mode::Auto);

        assert_eq!(parse_room_bytes(None), Some(DEFAULT_ROOM_MB << 20));
        assert_eq!(parse_room_bytes(Some("0")), None);
        assert_eq!(parse_room_bytes(Some("512")), Some(512 * MIB));
        assert_eq!(parse_room_bytes(Some("bad")), Some(DEFAULT_ROOM_MB << 20));

        assert!(parse_bool_default_on(None));
        assert!(parse_bool_default_on(Some("1")));
        assert!(!parse_bool_default_on(Some("0")));
        assert!(!parse_bool_default_on(Some("off")));

        assert_eq!(parse_rebuild_budget_ms(None), DEFAULT_REBUILD_BUDGET_MS);
        assert_eq!(parse_rebuild_budget_ms(Some("0")), 0);
        assert_eq!(parse_rebuild_budget_ms(Some("12")), 12);
        assert_eq!(parse_rebuild_budget_ms(Some("999")), MAX_REBUILD_BUDGET_MS);
    }

    #[test]
    fn tier_ceilings_order_drawn_above_shadows_above_other() {
        let c16 = card_16g(0);
        let room = Some(DEFAULT_ROOM_MB << 20);
        let drawn = tier_ceiling(TIER_DRAWN, Mode::Auto, c16, room);
        let shadow = tier_ceiling(TIER_NO_DEPTH_SHADOW, Mode::Auto, c16, room);
        let other = tier_ceiling(TIER_NO_DEPTH_OTHER, Mode::Auto, c16, room);
        let extra = tier_ceiling(TIER_NONE, Mode::Auto, c16, room);

        assert_eq!(drawn, c16.copy_cap - 1024 * MIB);
        assert_eq!(shadow, c16.budget / 10 * 6);
        assert_eq!(other, c16.budget / 10 * 5);
        assert_eq!(extra, other);
        assert!(drawn > shadow && shadow > other);

        // With room=0, drawn reverts to 60%.
        assert_eq!(tier_ceiling(TIER_DRAWN, Mode::Auto, c16, None), shadow);
        // On a small 8 GB card, max(60%, copy_cap - 1 GiB) keeps 60%.
        let c8 = card_8g(0);
        assert_eq!(tier_ceiling(TIER_DRAWN, Mode::Auto, c8, room), c8.budget / 10 * 6);
        // Keep mode uses strict 60% for every tier.
        assert_eq!(tier_ceiling(TIER_DRAWN, Mode::Keep, c16, room), shadow);
        assert_eq!(tier_ceiling(TIER_NO_DEPTH_OTHER, Mode::Keep, c16, room), shadow);
    }

    #[test]
    fn allows_keep_and_refill_enforce_modes_tight_guard_and_hysteresis() {
        let room = Some(DEFAULT_ROOM_MB << 20);
        let spacious = Some(HostSample { commit: 8 * GIB, phys: 8 * GIB });
        let mid_host = Some(HostSample { commit: 5 * GIB, phys: 5 * GIB });
        let tight_host = Some(HostSample { commit: 3 * GIB, phys: 3 * GIB });

        let c16_high = card_16g(13 * GIB);
        // Non-tight card past VRAM ceiling keeps drawn when host >= 4 GiB, refills only >= 6 GiB.
        assert!(allows_keep(TIER_DRAWN, Mode::Auto, 1_000, Some(c16_high), || spacious, room, true));
        assert!(allows_keep(TIER_DRAWN, Mode::Auto, 1_000, Some(c16_high), || mid_host, room, true));
        assert!(!allows_keep(TIER_DRAWN, Mode::Auto, 1_000, Some(c16_high), || tight_host, room, true));
        assert!(allows_refill(TIER_DRAWN, Mode::Auto, 1_000, Some(c16_high), || spacious, room, true));
        assert!(!allows_refill(TIER_DRAWN, Mode::Auto, 1_000, Some(c16_high), || mid_host, room, true));
        // Unseen tiers never bypass the VRAM ceiling even on spacious hosts.
        assert!(!allows_keep(TIER_NO_DEPTH_SHADOW, Mode::Auto, 1_000, Some(c16_high), || spacious, room, true));
        assert!(!allows_refill(TIER_NO_DEPTH_SHADOW, Mode::Auto, 1_000, Some(c16_high), || spacious, room, true));

        // Tight 8 GB card never stays past VRAM ceiling even with lots of host RAM.
        let c8_high = card_8g(6 * GIB);
        assert!(!allows_keep(TIER_DRAWN, Mode::Auto, 1_000, Some(c8_high), || spacious, room, true));
        assert!(!allows_refill(TIER_DRAWN, Mode::Auto, 1_000, Some(c8_high), || spacious, room, true));

        // Card hysteresis requires 512 MiB free below the ceiling before refill.
        let shadow_ceil = card_16g(0).budget / 10 * 6;
        assert!(!allows_refill(TIER_NO_DEPTH_SHADOW, Mode::Auto, 1_000, Some(card_16g(shadow_ceil - 400 * MIB)), || spacious, room, true));
        assert!(allows_refill(TIER_NO_DEPTH_SHADOW, Mode::Auto, 1_000, Some(card_16g(shadow_ceil - 600 * MIB)), || spacious, room, true));

        // Release mode gates unseen tiers once >= MIN_DRAWN_FOR_RELEASE drawn PSOs exist.
        assert!(allows_keep(TIER_NO_DEPTH_SHADOW, Mode::Release, MIN_DRAWN_FOR_RELEASE - 1, Some(card_16g(0)), || spacious, room, true));
        assert!(!allows_keep(TIER_NO_DEPTH_SHADOW, Mode::Release, MIN_DRAWN_FOR_RELEASE, Some(card_16g(0)), || spacious, room, true));
        assert!(!allows_keep(TIER_NO_DEPTH_SHADOW, Mode::ForceRelease, 0, Some(card_16g(0)), || spacious, room, true));
        assert!(allows_keep(TIER_DRAWN, Mode::ForceRelease, 0, Some(card_16g(0)), || spacious, room, true));
        assert!(!refill_eligible_tier(TIER_NO_DEPTH_SHADOW, Mode::Release, MIN_DRAWN_FOR_RELEASE));
        assert!(refill_eligible_tier(TIER_DRAWN, Mode::Release, MIN_DRAWN_FOR_RELEASE));
        assert!(!refill_eligible_tier(TIER_DRAWN, Mode::Keep, MIN_DRAWN_FOR_RELEASE));
    }

    #[test]
    fn parse_room_bytes_handles_zero_variants_and_invalid_inputs() {
        assert_eq!(parse_room_bytes(Some("0")), None);
        assert_eq!(parse_room_bytes(Some("00")), None);
        assert_eq!(parse_room_bytes(Some("+0")), None);
        assert_eq!(parse_room_bytes(Some("   ")), Some(DEFAULT_ROOM_MB << 20));
        assert_eq!(parse_room_bytes(Some("abc")), Some(DEFAULT_ROOM_MB << 20));
        assert_eq!(parse_rebuild_budget_ms(Some("abc")), DEFAULT_REBUILD_BUDGET_MS);
        assert_eq!(parse_rebuild_budget_ms(Some("")), DEFAULT_REBUILD_BUDGET_MS);
    }

    #[test]
    fn tier_sampler_samples_every_stride_independently() {
        let sampler = TierSampler::new();
        let mut calls = [0usize; 2];
        for tick in 0..SAMPLE_STRIDE {
            let drawn = sampler.allows(TIER_DRAWN, || {
                calls[0] += 1;
                false
            });
            let shadow = sampler.allows(TIER_NO_DEPTH_SHADOW, || {
                calls[1] += 1;
                true
            });
            assert!(!drawn, "tick {tick}");
            assert!(shadow, "tick {tick}");
        }
        assert_eq!(calls, [1, 1]);
        assert!(sampler.allows(TIER_DRAWN, || {
            calls[0] += 1;
            true
        }));
        assert!(!sampler.allows(TIER_NO_DEPTH_SHADOW, || {
            calls[1] += 1;
            false
        }));
        assert_eq!(calls, [2, 2]);
    }

    #[test]
    fn allows_keep_evaluates_host_headroom_lazily_and_tracks_card_ceiling() {
        use std::cell::Cell;
        let room = Some(DEFAULT_ROOM_MB << 20);
        let calls = Cell::new(0usize);
        let host = || {
            calls.set(calls.get() + 1);
            Some(HostSample { commit: 8 * GIB, phys: 8 * GIB })
        };

        // Under ceiling: host closure skipped, card_ceiling not hit.
        assert_eq!(allows_keep_with_reason(TIER_DRAWN, Mode::Auto, 1_000, Some(card_16g(0)), host, room, true), (true, false));
        // Unseen tier over ceiling: host closure skipped, card_ceiling hit.
        assert_eq!(allows_keep_with_reason(TIER_NO_DEPTH_SHADOW, Mode::Auto, 1_000, Some(card_16g(13 * GIB)), host, room, true), (false, true));
        // Tight card over ceiling: host closure skipped, card_ceiling hit.
        assert_eq!(allows_keep_with_reason(TIER_DRAWN, Mode::Auto, 1_000, Some(card_8g(6 * GIB)), host, room, true), (false, true));
        // Release force-defer: host closure skipped, card_ceiling NOT hit.
        assert_eq!(allows_keep_with_reason(TIER_NO_DEPTH_SHADOW, Mode::Release, MIN_DRAWN_FOR_RELEASE, Some(card_16g(0)), host, room, true), (false, false));
        assert_eq!(calls.get(), 0);

        // Non-tight card TIER_DRAWN over ceiling: host closure IS called once.
        assert_eq!(allows_keep_with_reason(TIER_DRAWN, Mode::Auto, 1_000, Some(card_16g(13 * GIB)), host, room, true), (true, false));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn rebuild_budget_is_single_flight_bounded_and_stale_safe() {
        let budget = RebuildBudget::new();
        assert_eq!(budget.try_acquire(10, 0), None);

        // First acquire on frame 10 succeeds; concurrent second acquire is denied.
        let s1 = budget.try_acquire(10, 6_000).expect("first acquire");
        assert_eq!(budget.try_acquire(10, 6_000), None);
        budget.release(s1, 3_500);

        // Remaining budget allows another rebuild in frame 10.
        let s2 = budget.try_acquire(10, 6_000).expect("second acquire");
        budget.release(s2, 2_500);
        // Spent 6_000 == budget 6_000: exhausted for frame 10.
        assert_eq!(budget.try_acquire(10, 6_000), None);

        // Frame 11 resets spent and ignores stale frame 10 acquires and releases.
        let s3 = budget.try_acquire(11, 6_000).expect("frame 11 acquire");
        assert_eq!(budget.try_acquire(10, 6_000), None);
        budget.release(s1, 5_000);
        budget.release(s3, 1_000);
        assert!(budget.try_acquire(11, 6_000).is_some());

        // UNSET_FRAME wraparound normalizes cleanly.
        let wrap = RebuildBudget::new();
        let ws = wrap.try_acquire(UNSET_FRAME, 6_000).expect("wrapped frame");
        assert_ne!(ws, UNSET_FRAME);
        wrap.release(ws, 100);
    }

    #[test]
    fn rebuild_permit_cancel_releases_in_flight_without_charging() {
        static TEST_BUDGET: RebuildBudget = RebuildBudget::new();
        let slot = TEST_BUDGET.try_acquire(42, 6_000).expect("acquire");
        let permit = RebuildPermit {
            budget: &TEST_BUDGET,
            frame_slot: slot,
            began: Instant::now(),
            active: true,
        };
        permit.cancel();
        let state = TEST_BUDGET.state.load(Ordering::Acquire);
        assert_eq!((state >> IN_FLIGHT_SHIFT) & IN_FLIGHT_MASK, 0);
        assert_eq!(state & SPENT_MASK, 0);
        assert!(TEST_BUDGET.try_acquire(42, 6_000).is_some());
    }
}
