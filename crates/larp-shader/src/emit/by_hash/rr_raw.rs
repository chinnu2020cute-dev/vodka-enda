//! The title's reflection programs whose code changes when Ray Reconstruction is given the
//! reflections before the title's own denoiser (`LARP_RR_RAW`, [`crate::emit::set_rr_raw`]).
//! Ported from larp-more-better v0.8.1 (GPL-3.0; raw reflections by Beer), with the ray
//! pattern fixed at its default: every surface layer traces every ray.
//!
//! The reflection rays are drawn from white noise instead of the title's tiled noise table
//! (the network takes a pattern that repeats for detail), the culling keeps every ray, and
//! the material pass's dithered thresholds are taken where the title dithers them. The
//! byte offsets are those of the programs' own code, which is never updated.

use super::Feed;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

pub(in crate::emit) const OPAQUE: u64 = 0xfd83_93c7_f4e0_e3da;
pub(in crate::emit) const WATER: u64 = 0x0494_59e0_c78e_0d50;
pub(in crate::emit) const WATER_SSR: u64 = 0x1127_6d0c_8bbe_180a;
pub(in crate::emit) const CULL: u64 = 0x03e3_e267_83a5_799b;
pub(in crate::emit) const MATERIAL: u64 = 0xf0c9_1b4d_2578_f5bf;
/// The programs changed.
pub const RR_RAW: [u64; 5] = [OPAQUE, WATER, WATER_SSR, CULL, MATERIAL];
/// Part of the cache key of each of them while on: raised when what is done to them changes.
const TAG: u64 = 0x5252_5f52_4157_0001;

static ON: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    pub(in crate::emit) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Changes the reflection programs from now on. For the whole process, before the first
/// translation: programs translated earlier stay as they are.
pub fn set_rr_raw() {
    ON.store(true, Relaxed);
}

/// Whether the reflection programs are changed.
pub fn rr_raw_on() -> bool {
    #[cfg(test)]
    if TEST_ON.get() {
        return true;
    }
    ON.load(Relaxed)
}

/// Whether program `hash` is changed now.
pub(in crate::emit) fn applies(hash: u64) -> bool {
    RR_RAW.contains(&hash) && rr_raw_on()
}

pub(super) fn feed(f: &mut Feed, hash: u64) -> bool {
    let on = applies(hash);
    if on {
        f.u64(TAG);
    }
    on
}

/// The material pass's dithered compares.
pub(in crate::emit) const DITHER: [usize; 8] =
    [0x334c, 0x3408, 0x34b8, 0x3730, 0x37dc, 0x3a68, 0x3b14, 0x3bc4];

/// Where a pass that starts reflection rays holds what the new noise is made from.
#[derive(Clone, Copy)]
pub(in crate::emit) struct Prepass {
    /// An instruction that reads the frame's number, and the SGPR it is in.
    pub frame: (usize, u8),
    /// A one-dword load from the frame's constants.
    pub constants: usize,
    /// The read of the title's noise table.
    pub table: usize,
    /// The conversions of the table's two bytes.
    pub cvt: [usize; 2],
}

pub(in crate::emit) fn prepass(hash: u64) -> Option<Prepass> {
    Some(match hash {
        OPAQUE => Prepass { frame: (0x19dc, 56), constants: 0x1960, table: 0x1aac, cvt: [0x1abc, 0x1ab8] },
        WATER => Prepass { frame: (0x654, 4), constants: 0x5c8, table: 0x6dc, cvt: [0x6e8, 0x6ec] },
        WATER_SSR => Prepass { frame: (0x7b0, 26), constants: 0x74c, table: 0x80c, cvt: [0x818, 0x81c] },
        _ => return None,
    })
}
