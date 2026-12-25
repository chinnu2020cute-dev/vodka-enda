//! Ported from MiniXS (GPL-3.0), crates/larp-hle/src/modules/bink.rs.
//!
//! Skipping the title's Bink movies (`LARP_SKIP_BINK`, `LARP_SKIP_INTRO`). The
//! title's own Bink DLL stays loaded and opens every movie as before, but a
//! skipped movie lets the title's own decode run for its first frame (so the
//! frame buffers are not left zeroed/green) and is then put on its last frame,
//! decoding nothing more, so the title's own end-of-movie check ends it at
//! once.
//!
//! Off unless asked for or running an unattended benchmark:
//! - `LARP_SKIP_BINK=1` skips every movie that does not loop (logos, intros,
//!   cutscenes); `all` skips looping ones too (menu backgrounds, which then
//!   stay dark); `0` turns all Bink skipping off. `LARP_SKIP_BINK` takes
//!   precedence over `LARP_SKIP_INTRO` and benchmark auto-skip.
//! - `LARP_SKIP_INTRO=1` (or `on`/`true`/`yes`) skips non-looping boot/splash
//!   movies before the first in-game world tick (`crate::world::since()`),
//!   regardless of resolution, frame count, or movie order. On builds where
//!   the in-game tick hook is not placed, it falls back to skipping a single
//!   `(3840, 2160, 450)` or `(1920, 1080, 450)` movie without burning the
//!   fallback on an earlier unrelated movie.
//! - When neither variable is explicitly set, `LARP_DRIVE_BENCH=1` or a
//!   non-empty `LARP_INPUT_SCRIPT` enables intro skipping automatically (set
//!   `LARP_SKIP_INTRO=0` or `LARP_SKIP_BINK=0` to keep the intro).
//!
//! Only the exports a player loop calls on an open movie are wrapped; they
//! all take the movie first and at most three integer or pointer arguments,
//! so a wrapper passes all four argument registers on unchanged. Opening,
//! frame buffers, sound and the decoding threads go straight to the DLL.
//! Each movie is looked at once, on the first of these calls for it, when
//! its looping flag is final (`BinkSetWillLoop` may change it after opening).
//!
//! Imports bound by the loader are wrapped ([`SkipMovies`]): those of the
//! executable and its DLLs at startup (beneath the FidelityFX interposer,
//! which only looks at its own DLL), and those of DLLs the title loads
//! later; a Bink export looked up with `GetProcAddress` is not.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_loader::{ImportResolver, Provenance, Resolution};
use larp_pe::ImportSymbol;

/// Which movies are skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Mode {
    Off,
    /// Movies that play once.
    NotLooping,
    All,
    /// Non-looping startup movies before the world comes up.
    Intro,
}

/// The intro's known dimensions and frame count (4K Series X and 1080p Series S)
/// used only as a fallback when the in-game tick hook is unavailable.
const INTRO: (u32, u32, u32) = (3840, 2160, 450);
const INTRO_1080: (u32, u32, u32) = (1920, 1080, 450);
/// Whether the fallback intro match has already been skipped ([`Mode::Intro`]).
static FALLBACK_SKIPPED: AtomicBool = AtomicBool::new(false);

/// Skips Bink movies via `SkipMovies` import wrappers (`1`: non-looping movies,
/// `all`: looping too, `0`: off, overriding `LARP_SKIP_INTRO` and benchmark
/// auto-skip). First frame is decoded via the title's own call before pinning
/// to the last frame.
const SKIP_BINK_ENV: &str = "LARP_SKIP_BINK";
/// Skips non-looping boot/splash Bink movies before the first in-game world
/// tick (any resolution, frame count, or order; falls back to one-shot
/// 4K/1080p 450-frame match if unhooked). Accepts switch words
/// (`1`/`on`/`true`/`yes`, `0`/`off`/`false`/`no`). Enabled automatically for
/// `LARP_DRIVE_BENCH=1` or non-empty `LARP_INPUT_SCRIPT` unless
/// `LARP_SKIP_INTRO=0` or `LARP_SKIP_BINK=0` is set.
const SKIP_INTRO_ENV: &str = "LARP_SKIP_INTRO";
/// Enables unattended benchmark drive mode; when set to a truthy switch word
/// and neither `LARP_SKIP_INTRO` nor `LARP_SKIP_BINK` is set, intro skipping
/// is enabled automatically.
const DRIVE_BENCH_ENV: &str = "LARP_DRIVE_BENCH";

fn parse_bink_mode(value: Option<&OsStr>) -> Option<Mode> {
    match larp_core::switch::word_in(SKIP_BINK_ENV, value, &["0", "1", "all"]) {
        Some("0") => Some(Mode::Off),
        Some("1") => Some(Mode::NotLooping),
        Some("all") => Some(Mode::All),
        _ => None,
    }
}

/// Pure switch parser mirroring `larp_core::switch::on`, distinguishing unset
/// or empty (`None`) from an explicit on (`Some(true)`) or off (`Some(false)`).
fn parse_switch(name: &str, value: Option<&OsStr>) -> Option<bool> {
    let raw = value?;
    let lossy = raw.to_string_lossy();
    let trimmed = lossy.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => {
            tracing::warn!("{name}: {raw:?} is not a switch word, read as on; use 1 or 0");
            Some(true)
        }
    }
}

/// Resolves the active skip mode and whether it was enabled automatically for
/// a benchmark run.
fn resolve_mode(
    skip_bink: Option<&OsStr>,
    skip_intro: Option<&OsStr>,
    input_script: Option<&OsStr>,
    drive_bench: Option<&OsStr>,
) -> (Mode, bool) {
    if let Some(bink) = parse_bink_mode(skip_bink) {
        return (bink, false);
    }
    if let Some(intro) = parse_switch(SKIP_INTRO_ENV, skip_intro) {
        return (if intro { Mode::Intro } else { Mode::Off }, false);
    }
    let bench = input_script.is_some_and(|v| !v.to_string_lossy().trim().is_empty())
        || parse_switch(DRIVE_BENCH_ENV, drive_bench) == Some(true);
    if bench {
        return (Mode::Intro, true);
    }
    (Mode::Off, false)
}

/// Decides whether a newly seen movie should be skipped.
fn should_skip_movie(
    mode: u8,
    width: u32,
    height: u32,
    frames: u32,
    looping: bool,
    world_hooked: bool,
    world_started: bool,
) -> bool {
    should_skip_movie_with(
        mode,
        width,
        height,
        frames,
        looping,
        world_hooked,
        world_started,
        &FALLBACK_SKIPPED,
    )
}

#[allow(clippy::too_many_arguments)]
fn should_skip_movie_with(
    mode: u8,
    width: u32,
    height: u32,
    frames: u32,
    looping: bool,
    world_hooked: bool,
    world_started: bool,
    fallback_skipped: &AtomicBool,
) -> bool {
    if frames == 0 {
        return false;
    }
    if mode == Mode::Off as u8 {
        return false;
    }
    if mode == Mode::All as u8 {
        return true;
    }
    if mode == Mode::NotLooping as u8 {
        return !looping;
    }
    if mode == Mode::Intro as u8 {
        if looping {
            return false;
        }
        if world_hooked {
            return !world_started;
        }
        let matches_intro = (width, height, frames) == INTRO || (width, height, frames) == INTRO_1080;
        return matches_intro && !fallback_skipped.swap(true, Ordering::Relaxed);
    }
    false
}

/// The start of the player's movie structure (`HBINK` points at it).
#[repr(C)]
#[allow(dead_code)] // the layout; not every field is read
struct Movie {
    width: u32,
    height: u32,
    frames: u32,
    /// The frame shown now, from 1.
    frame_num: u32,
    last_frame_num: u32,
    frame_rate: u32,
    frame_rate_div: u32,
    read_error: u32,
    open_flags: u32,
}
const _: () = assert!(std::mem::offset_of!(Movie, open_flags) == 0x20);

/// `open_flags`: the movie starts over after its last frame.
const WILL_LOOP: u32 = 0x80;

/// The wrapped exports, in the order of [`WRAPPERS`].
const NAMES: [&str; 9] = [
    "BinkClose",
    "BinkWait",
    "BinkShouldSkip",
    "BinkDoFrame",
    "BinkDoFrameAsync",
    "BinkDoFrameAsyncMulti",
    "BinkDoFrameAsyncWait",
    "BinkNextFrame",
    "BinkGoto",
];
const CLOSE: usize = 0;
const DO_FRAME: usize = 3;
const DO_FRAME_ASYNC: usize = 4;
const DO_FRAME_ASYNC_MULTI: usize = 5;
const DO_FRAME_ASYNC_WAIT: usize = 6;

/// Skip calls tolerated while waiting for the title to request the first-frame
/// decode before settling the movie anyway (2 s at 60 Hz).
const FIRST_CALLS: u32 = 120;

type Export = extern "system" fn(*mut Movie, usize, usize, usize) -> usize;

const WRAPPERS: [Export; 9] = [
    close,
    wait,
    should_skip,
    do_frame,
    do_frame_async,
    do_frame_async_multi,
    do_frame_async_wait,
    next_frame,
    goto,
];

/// Where an open movie is in the skip/first-frame priming state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Not skipped: every call goes to the DLL.
    Played,
    /// Skipped, waiting for the title's own first-frame decode call so frame
    /// buffers are populated before settling (avoids zeroed green frames).
    First,
    /// Skipped, a first-frame decode call is currently executing in the DLL.
    Decoding,
    /// Skipped, asynchronous first-frame decode started: waiting for it to finish.
    Started,
    /// Skipped and pinned to its last frame; only `BinkClose` reaches the DLL.
    Settled,
}

#[derive(Clone, Copy)]
struct Seen {
    phase: Phase,
    calls: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Forward,
    Skip,
    /// Return a specific value without forwarding (e.g., `0` for async calls
    /// arriving while a first-frame decode is already in flight).
    Return(usize),
}

/// The DLL's own address of each wrapped export (0 until bound).
static ORIGINALS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];
/// The [`Mode`] the wrappers were bound with.
static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
/// Open movies seen so far, and their current [`Phase`].
static MOVIES: Mutex<Option<HashMap<usize, Seen>>> = Mutex::new(None);

/// The address an import of `dll!name` found at `address` is bound to:
/// a wrapper when movies are skipped and it is a wrapped Bink export.
pub fn wrap(dll: &str, name: &str, address: usize) -> usize {
    static FROM_ENV: OnceLock<Mode> = OnceLock::new();
    let mode = *FROM_ENV.get_or_init(|| {
        let (mode, auto_bench) = resolve_mode(
            std::env::var_os(SKIP_BINK_ENV).as_deref(),
            std::env::var_os(SKIP_INTRO_ENV).as_deref(),
            std::env::var_os("LARP_INPUT_SCRIPT").as_deref(),
            std::env::var_os(DRIVE_BENCH_ENV).as_deref(),
        );
        if mode != Mode::Off {
            if auto_bench {
                tracing::info!(
                    ?mode,
                    "Bink intro skipped automatically for benchmark run (set LARP_SKIP_INTRO=0 or LARP_SKIP_BINK=0 to keep it)"
                );
            } else {
                tracing::info!(?mode, "Bink movies are skipped");
            }
        }
        mode
    });
    wrap_with(mode, dll, name, address)
}

fn wrap_with(mode: Mode, dll: &str, name: &str, address: usize) -> usize {
    let is_bink = dll
        .get(..4)
        .is_some_and(|start| start.eq_ignore_ascii_case("bink"));
    if mode == Mode::Off || !is_bink || address == 0 {
        return address;
    }
    let Some(i) = NAMES.iter().position(|&n| n == name) else {
        return address;
    };
    // One Bink DLL: the wrappers call the first one's exports.
    let first = ORIGINALS[i].compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
    if first.is_err_and(|bound| bound != address) {
        tracing::warn!(dll, name, "a second Bink DLL: its movies are not skipped");
        return address;
    }
    MODE.store(mode as u8, Ordering::Relaxed);
    WRAPPERS[i] as usize
}

/// Calls the DLL's own export `i`.
fn forward(i: usize, movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    let address = ORIGINALS[i].load(Ordering::Acquire);
    // SAFETY: only a wrapper calls this, and a wrapper is only bound once
    // its original is stored; every wrapped export has this shape (see the
    // module comment).
    let original: Export = unsafe { std::mem::transmute::<usize, Export>(address) };
    original(movie, a, b, c)
}

fn movies() -> std::sync::MutexGuard<'static, Option<HashMap<usize, Seen>>> {
    MOVIES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets a skipped movie's cursor to its last frame so the title ends it.
fn settle(movie: *mut Movie) {
    // SAFETY: the title passes the handle the DLL opened; the DLL does not
    // run for this movie any more (except to close it).
    unsafe {
        let frames = (*movie).frames;
        (*movie).frame_num = frames;
        (*movie).last_frame_num = frames;
    }
}

/// Chooses whether wrapper `i` forwards to the DLL or answers immediately,
/// deciding whether a newly seen movie is skipped and tracking its first-frame
/// decode phase.
fn decide(i: usize, movie: *mut Movie) -> Action {
    if movie.is_null() {
        return Action::Forward;
    }
    let mut movies = movies();
    let movies = movies.get_or_insert_with(HashMap::new);
    let seen = movies.entry(movie as usize).or_insert_with(|| {
        // SAFETY: the title passes the handle the DLL opened; it points at
        // the movie structure, which starts with `Movie`.
        let m = unsafe { &*movie };
        let looping = m.open_flags & WILL_LOOP != 0;
        let mode = MODE.load(Ordering::Relaxed);
        let world_hooked = crate::world::hooked();
        let world_started = crate::world::since().is_some();
        let skip = should_skip_movie(
            mode,
            m.width,
            m.height,
            m.frames,
            looping,
            world_hooked,
            world_started,
        );
        let has_sync = ORIGINALS[DO_FRAME].load(Ordering::Acquire) != 0;
        let has_async = ORIGINALS[DO_FRAME_ASYNC_WAIT].load(Ordering::Acquire) != 0
            && (ORIGINALS[DO_FRAME_ASYNC].load(Ordering::Acquire) != 0
                || ORIGINALS[DO_FRAME_ASYNC_MULTI].load(Ordering::Acquire) != 0);
        let has_decode = has_sync || has_async;
        let phase = if !skip {
            Phase::Played
        } else if has_decode {
            Phase::First
        } else {
            Phase::Settled
        };
        tracing::info!(
            width = m.width,
            height = m.height,
            frames = m.frames,
            looping,
            world_hooked,
            world_started,
            skip,
            "Bink movie"
        );
        Seen { phase, calls: 0 }
    });
    let has_async_wait = ORIGINALS[DO_FRAME_ASYNC_WAIT].load(Ordering::Acquire) != 0;
    let action = match (seen.phase, i) {
        (Phase::Played, _) => Action::Forward,
        (Phase::First, DO_FRAME) => {
            seen.phase = Phase::Decoding;
            Action::Forward
        }
        (Phase::First, DO_FRAME_ASYNC | DO_FRAME_ASYNC_MULTI) if has_async_wait => {
            seen.phase = Phase::Decoding;
            Action::Forward
        }
        (Phase::Decoding, DO_FRAME_ASYNC | DO_FRAME_ASYNC_MULTI | DO_FRAME_ASYNC_WAIT) => {
            Action::Return(0)
        }
        (Phase::Started, DO_FRAME_ASYNC | DO_FRAME_ASYNC_MULTI) => Action::Return(0),
        (Phase::Started, DO_FRAME_ASYNC_WAIT) => Action::Forward,
        _ => Action::Skip,
    };
    if seen.phase == Phase::First && action == Action::Skip {
        seen.calls += 1;
        if seen.calls >= FIRST_CALLS {
            tracing::warn!(
                "Bink movie skipped without its first frame decoded: no decode was requested"
            );
            seen.phase = Phase::Settled;
        }
    }
    if seen.phase == Phase::Settled {
        settle(movie);
    }
    action
}

/// Advances the state machine after a forwarded decode or async wait returns.
fn decoded(i: usize, movie: *mut Movie, result: usize) {
    let mut movies = movies();
    let Some(seen) = movies.as_mut().and_then(|m| m.get_mut(&(movie as usize))) else {
        return;
    };
    let ok = (result as u32) != 0;
    match (seen.phase, i) {
        (Phase::Decoding, DO_FRAME) => {
            seen.phase = Phase::Settled;
            settle(movie);
            tracing::info!("Bink movie skipped: first frame decoded, now on last frame");
        }
        (Phase::Decoding, DO_FRAME_ASYNC | DO_FRAME_ASYNC_MULTI) => {
            if ok {
                seen.phase = Phase::Started;
            } else {
                seen.phase = Phase::First;
                seen.calls += 1;
                if seen.calls >= FIRST_CALLS {
                    tracing::warn!(
                        "Bink movie skipped without its first frame decoded: async decode did not start"
                    );
                    seen.phase = Phase::Settled;
                    settle(movie);
                }
            }
        }
        (Phase::Started, DO_FRAME_ASYNC_WAIT) if ok => {
            seen.phase = Phase::Settled;
            settle(movie);
            tracing::info!("Bink movie skipped: first frame decoded, now on last frame");
        }
        _ => {}
    }
}

extern "system" fn close(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if let Some(movies) = movies().as_mut() {
        movies.remove(&(movie as usize));
    }
    forward(CLOSE, movie, a, b, c)
}

/// Generates the wrapper of export `$i` (in [`NAMES`]): it answers
/// `$skipped` for a skipped movie and calls the DLL for any other (and for
/// a skipped movie's own first-frame decode).
macro_rules! wrapper {
    ($name:ident, $i:literal, $skipped:expr) => {
        extern "system" fn $name(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
            match decide($i, movie) {
                Action::Skip => return $skipped,
                Action::Return(value) => return value,
                Action::Forward => {}
            }
            let result = forward($i, movie, a, b, c);
            if !movie.is_null() {
                decoded($i, movie, result);
            }
            result
        }
    };
}

// No waiting for the frame's time; nothing to skip; decoding done at once
// (a started asynchronous decode is reported started and finished); no
// advancing or seeking off the last frame.
wrapper!(wait, 1, 0);
wrapper!(should_skip, 2, 0);
wrapper!(do_frame, 3, 0);
wrapper!(do_frame_async, 4, 1);
wrapper!(do_frame_async_multi, 5, 1);
wrapper!(do_frame_async_wait, 6, 1);
wrapper!(next_frame, 7, 0);
wrapper!(goto, 8, 0);

/// Resolves through `inner`, binding the title's Bink exports to the
/// wrappers above when skipping is enabled.
pub struct SkipMovies<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for SkipMovies<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match (self.inner.resolve(dll, symbol), symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap(dll, name, address),
                provenance: Provenance::Title,
            },
            (found, _) => found,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_values() {
        let mode = |v: &str| parse_bink_mode(Some(OsStr::new(v)));
        assert_eq!(parse_bink_mode(None), None);
        assert_eq!(mode(""), None);
        assert_eq!(mode("   "), None);
        assert_eq!(mode("yes"), None);
        assert_eq!(mode("0"), Some(Mode::Off));
        assert_eq!(mode(" 0 "), Some(Mode::Off));
        assert_eq!(mode("1"), Some(Mode::NotLooping));
        assert_eq!(mode("all"), Some(Mode::All));
        assert_eq!(mode(" ALL "), Some(Mode::All));
    }

    #[test]
    fn resolve_mode_precedence_and_bench_defaults() {
        fn s(v: &str) -> Option<&OsStr> {
            Some(OsStr::new(v))
        }
        assert_eq!(resolve_mode(None, None, None, None), (Mode::Off, false));
        for on in ["1", "on", "TRUE", "yes", " 1 "] {
            assert_eq!(resolve_mode(None, s(on), None, None), (Mode::Intro, false));
        }
        for off in ["0", "off", "FALSE", "no", " 0 "] {
            assert_eq!(resolve_mode(None, s(off), None, None), (Mode::Off, false));
            assert_eq!(resolve_mode(None, None, None, s(off)), (Mode::Off, false));
        }
        assert_eq!(resolve_mode(None, None, None, s("1")), (Mode::Intro, true));
        assert_eq!(
            resolve_mode(None, None, s("route.txt"), None),
            (Mode::Intro, true)
        );
        // Whitespace-only input script does not trigger benchmark auto-skip.
        assert_eq!(
            resolve_mode(None, None, s("   "), None),
            (Mode::Off, false)
        );
        // Unknown LARP_SKIP_INTRO switch word reads as on (mirrors switch::on).
        assert_eq!(
            resolve_mode(None, s("bogus"), None, None),
            (Mode::Intro, false)
        );
        // Invalid LARP_SKIP_BINK word falls through to LARP_SKIP_INTRO.
        assert_eq!(
            resolve_mode(s("yes"), s("1"), None, None),
            (Mode::Intro, false)
        );
        // Explicit opt-outs override benchmark auto-skip.
        assert_eq!(
            resolve_mode(None, s("0"), s("route.txt"), s("1")),
            (Mode::Off, false)
        );
        assert_eq!(
            resolve_mode(s("0"), None, s("route.txt"), s("1")),
            (Mode::Off, false)
        );
        // LARP_SKIP_BINK takes precedence over LARP_SKIP_INTRO in all valid modes.
        assert_eq!(
            resolve_mode(s("0"), s("1"), None, None),
            (Mode::Off, false)
        );
        assert_eq!(
            resolve_mode(s("0"), s("1"), s("route.txt"), s("1")),
            (Mode::Off, false)
        );
        assert_eq!(
            resolve_mode(s("1"), s("0"), None, None),
            (Mode::NotLooping, false)
        );
        assert_eq!(
            resolve_mode(s("all"), s("0"), None, None),
            (Mode::All, false)
        );
    }

    #[test]
    fn should_skip_pre_world_and_fallback() {
        let intro = Mode::Intro as u8;
        // Pre-world with hook installed: skip every non-looping movie of any size/length.
        assert!(should_skip_movie(intro, 3840, 2160, 450, false, true, false));
        assert!(should_skip_movie(intro, 1920, 1080, 450, false, true, false));
        assert!(should_skip_movie(intro, 1920, 1080, 180, false, true, false));
        assert!(should_skip_movie(intro, 1280, 720, 90, false, true, false));
        // Never skip looping menu backgrounds or zero-frame movies.
        assert!(!should_skip_movie(intro, 3840, 2160, 450, true, true, false));
        assert!(!should_skip_movie(intro, 3840, 2160, 0, false, true, false));
        // Once the world has started, Mode::Intro skips nothing.
        assert!(!should_skip_movie(intro, 3840, 2160, 450, false, true, true));
        assert!(!should_skip_movie(intro, 1920, 1080, 450, false, true, true));

        // Fallback (world not hooked): unrelated movie does not burn the one-shot match.
        let fallback = AtomicBool::new(false);
        assert!(!should_skip_movie_with(intro, 1920, 1080, 180, false, false, false, &fallback));
        assert!(should_skip_movie_with(intro, 3840, 2160, 450, false, false, false, &fallback));
        assert!(!should_skip_movie_with(intro, 3840, 2160, 450, false, false, false, &fallback));
        assert!(!should_skip_movie_with(intro, 1920, 1080, 450, false, false, false, &fallback));
        // 1080p Series S intro also matches fallback once.
        let fallback_1080 = AtomicBool::new(false);
        assert!(should_skip_movie_with(intro, 1920, 1080, 450, false, false, false, &fallback_1080));
        assert!(!should_skip_movie_with(intro, 1920, 1080, 450, false, false, false, &fallback_1080));
    }

    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static CLOSED: AtomicUsize = AtomicUsize::new(0);
    static DO_FRAME_CALLS: AtomicUsize = AtomicUsize::new(0);
    static ASYNC_CALLS: AtomicUsize = AtomicUsize::new(0);
    static ASYNC_MULTI_CALLS: AtomicUsize = AtomicUsize::new(0);
    static ASYNC_WAIT_CALLS: AtomicUsize = AtomicUsize::new(0);
    static ASYNC_RET: AtomicUsize = AtomicUsize::new(1);
    static ASYNC_MULTI_RET: AtomicUsize = AtomicUsize::new(1);
    static WAIT_RET: AtomicUsize = AtomicUsize::new(0);
    static REENTER_IN_DECODE: AtomicBool = AtomicBool::new(false);

    extern "system" fn dll_wait(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CALLS.fetch_add(1, Ordering::Relaxed);
        7
    }
    extern "system" fn dll_next(movie: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the test's own movie.
        unsafe { (*movie).frame_num += 1 };
        0
    }
    extern "system" fn dll_close(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CLOSED.fetch_add(1, Ordering::Relaxed);
        0
    }
    extern "system" fn dll_do_frame(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        DO_FRAME_CALLS.fetch_add(1, Ordering::Relaxed);
        0
    }
    extern "system" fn dll_async(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        ASYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        ASYNC_RET.load(Ordering::Relaxed)
    }
    extern "system" fn dll_async_multi(movie: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        ASYNC_MULTI_CALLS.fetch_add(1, Ordering::Relaxed);
        if REENTER_IN_DECODE.swap(false, Ordering::Relaxed) {
            // Re-enter while Phase::Decoding is held (MOVIES lock must be released).
            for _ in 0..(FIRST_CALLS + 5) {
                assert_eq!(wait(movie, 0, 0, 0), 0);
                // SAFETY: the test's own movie.
                assert_eq!(unsafe { (*movie).frame_num }, 1);
            }
            assert_eq!(do_frame_async_wait(movie, 0, 0, 0), 0);
            assert_eq!(do_frame_async_multi(movie, 0, 0, 0), 0);
            // SAFETY: the test's own movie.
            assert_eq!(unsafe { (*movie).frame_num }, 1);
        }
        ASYNC_MULTI_RET.load(Ordering::Relaxed)
    }
    extern "system" fn dll_async_wait(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        ASYNC_WAIT_CALLS.fetch_add(1, Ordering::Relaxed);
        WAIT_RET.load(Ordering::Relaxed)
    }

    fn movie(frames: u32, open_flags: u32) -> Box<Movie> {
        Box::new(Movie {
            width: 1920,
            height: 1080,
            frames,
            frame_num: 1,
            last_frame_num: 0,
            frame_rate: 30,
            frame_rate_div: 1,
            read_error: 0,
            open_flags,
        })
    }

    // The wrappers' state is global and ORIGINALS[i] is write-once, so bind in
    // strict stage order inside one test.
    #[test]
    fn skips_movies_and_passes_the_rest_through() {
        let bind = |mode, dll: &str, name: &str, f: Export| -> Export {
            let address = wrap_with(mode, dll, name, f as usize);
            // SAFETY: either `f` or a wrapper of the same type.
            unsafe { std::mem::transmute::<usize, Export>(address) }
        };
        let dll = "Bink2Host.dll";
        // Off, other DLLs and exports that are not wrapped stay as they are.
        assert_eq!(wrap_with(Mode::Off, dll, "BinkWait", 0x1000), 0x1000);
        assert_eq!(wrap_with(Mode::All, "game.dll", "BinkWait", 0x1000), 0x1000);
        assert_eq!(wrap_with(Mode::All, dll, "BinkGetRects", 0x1000), 0x1000);

        let wait = bind(Mode::NotLooping, dll, "BinkWait", dll_wait);
        let next = bind(Mode::NotLooping, dll, "BinkNextFrame", dll_next);
        let close = bind(Mode::NotLooping, dll, "BinkClose", dll_close);
        assert_ne!(wait as usize, dll_wait as *const () as usize);
        // A second Bink DLL keeps its own exports.
        assert_eq!(
            wrap_with(Mode::NotLooping, "bink2other.dll", "BinkWait", 0x2000),
            0x2000
        );

        // Stage 1: without any decode export bound, a movie that plays once
        // settles on its last frame at its first wait; the DLL is not called until close.
        let mut intro = movie(300, 0);
        let intro_ptr: *mut Movie = &mut *intro;
        assert_eq!(wait(intro_ptr, 0, 0, 0), 0);
        assert_eq!((intro.frame_num, intro.last_frame_num), (300, 300));
        assert_eq!(next(intro_ptr, 0, 0, 0), 0);
        assert_eq!(intro.frame_num, 300);
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);

        // A looping one plays.
        let mut menu = movie(120, WILL_LOOP);
        let menu_ptr: *mut Movie = &mut *menu;
        assert_eq!(wait(menu_ptr, 0, 0, 0), 7);
        next(menu_ptr, 0, 0, 0);
        assert_eq!(menu.frame_num, 2);
        assert_eq!(CALLS.load(Ordering::Relaxed), 2);

        close(intro_ptr, 0, 0, 0);
        close(menu_ptr, 0, 0, 0);
        assert_eq!(CLOSED.load(Ordering::Relaxed), 2);
        assert!(movies().as_ref().unwrap().is_empty());

        // With `all`, looping movies are skipped too (decided per movie,
        // when it is first seen).
        bind(Mode::All, dll, "BinkWait", dll_wait);
        let mut menu = movie(120, WILL_LOOP);
        let menu_ptr: *mut Movie = &mut *menu;
        assert_eq!(wait(menu_ptr, 0, 0, 0), 0);
        assert_eq!(menu.frame_num, 120);
        close(menu_ptr, 0, 0, 0);
        // A null handle (a failed open) goes to the DLL.
        assert_eq!(wait(std::ptr::null_mut(), 0, 0, 0), 7);

        // Stage 2: bind BinkDoFrameAsyncMulti only (no BinkDoFrameAsyncWait yet).
        // `has_decode` requires BinkDoFrameAsyncWait for the async path, so the
        // movie must settle immediately on wait rather than stalling.
        let do_async_multi = bind(Mode::NotLooping, dll, "BinkDoFrameAsyncMulti", dll_async_multi);
        let mut no_wait = movie(300, 0);
        let no_wait_ptr: *mut Movie = &mut *no_wait;
        assert_eq!(wait(no_wait_ptr, 0, 0, 0), 0);
        assert_eq!((no_wait.frame_num, no_wait.last_frame_num), (300, 300));
        close(no_wait_ptr, 0, 0, 0);
        assert!(movies().as_ref().unwrap().is_empty());

        // Stage 3: bind BinkDoFrameAsyncWait and BinkDoFrameAsync.
        let do_async_wait = bind(Mode::NotLooping, dll, "BinkDoFrameAsyncWait", dll_async_wait);
        let do_async = bind(Mode::NotLooping, dll, "BinkDoFrameAsync", dll_async);

        // Async launch failure (0) returns to Phase::First so a retry succeeds.
        ASYNC_MULTI_CALLS.store(0, Ordering::Relaxed);
        ASYNC_WAIT_CALLS.store(0, Ordering::Relaxed);
        ASYNC_MULTI_RET.store(0, Ordering::Relaxed);
        WAIT_RET.store(1, Ordering::Relaxed);
        let mut retry = movie(300, 0);
        let retry_ptr: *mut Movie = &mut *retry;
        assert_eq!(wait(retry_ptr, 0, 0, 0), 0);
        assert_eq!(do_async_multi(retry_ptr, 0, 0, 0), 0);
        assert_eq!(retry.frame_num, 1);
        assert_eq!(ASYNC_MULTI_CALLS.load(Ordering::Relaxed), 1);
        ASYNC_MULTI_RET.store(1, Ordering::Relaxed);
        assert_eq!(do_async_multi(retry_ptr, 0, 0, 0), 1);
        assert_eq!(ASYNC_MULTI_CALLS.load(Ordering::Relaxed), 2);
        assert_eq!(do_async_wait(retry_ptr, 0, 0, 0), 1);
        assert_eq!((retry.frame_num, retry.last_frame_num), (300, 300));
        close(retry_ptr, 0, 0, 0);
        assert!(movies().as_ref().unwrap().is_empty());

        // Repeated async launch failures (0) hit FIRST_CALLS and settle.
        ASYNC_MULTI_CALLS.store(0, Ordering::Relaxed);
        ASYNC_MULTI_RET.store(0, Ordering::Relaxed);
        let mut fail_cap = movie(300, 0);
        let fail_cap_ptr: *mut Movie = &mut *fail_cap;
        for _ in 0..(FIRST_CALLS - 1) {
            assert_eq!(do_async_multi(fail_cap_ptr, 0, 0, 0), 0);
            assert_eq!(fail_cap.frame_num, 1);
        }
        assert_eq!(do_async_multi(fail_cap_ptr, 0, 0, 0), 0);
        assert_eq!((fail_cap.frame_num, fail_cap.last_frame_num), (300, 300));
        assert_eq!(ASYNC_MULTI_CALLS.load(Ordering::Relaxed), FIRST_CALLS as usize);
        assert_eq!(do_async_multi(fail_cap_ptr, 0, 0, 0), 1);
        assert_eq!(ASYNC_MULTI_CALLS.load(Ordering::Relaxed), FIRST_CALLS as usize);
        close(fail_cap_ptr, 0, 0, 0);
        assert!(movies().as_ref().unwrap().is_empty());

        // Re-entrancy during Phase::Decoding, Phase::Started surviving
        // > FIRST_CALLS intervening waits after FIRST_CALLS - 1 Phase::First
        // waits, and 64-bit upper-bits check on BinkDoFrameAsyncWait (S32).
        ASYNC_MULTI_CALLS.store(0, Ordering::Relaxed);
        ASYNC_WAIT_CALLS.store(0, Ordering::Relaxed);
        ASYNC_MULTI_RET.store(1, Ordering::Relaxed);
        WAIT_RET.store(0, Ordering::Relaxed);
        REENTER_IN_DECODE.store(true, Ordering::Relaxed);
        let mut primed = movie(300, 0);
        let primed_ptr: *mut Movie = &mut *primed;
        for _ in 0..(FIRST_CALLS - 1) {
            assert_eq!(wait(primed_ptr, 0, 0, 0), 0);
            assert_eq!(primed.frame_num, 1);
        }
        assert_eq!(do_async_multi(primed_ptr, 0, 0, 0), 1);
        assert_eq!(ASYNC_MULTI_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(ASYNC_WAIT_CALLS.load(Ordering::Relaxed), 0);
        for _ in 0..(FIRST_CALLS + 5) {
            assert_eq!(wait(primed_ptr, 0, 0, 0), 0);
            assert_eq!(primed.frame_num, 1);
        }
        // Duplicate async launch while Phase::Started returns 0 without calling DLL.
        assert_eq!(do_async_multi(primed_ptr, 0, 0, 0), 0);
        assert_eq!(ASYNC_MULTI_CALLS.load(Ordering::Relaxed), 1);
        // Async wait still pending (0) and upper-32-bits-only garbage stay in Phase::Started.
        assert_eq!(do_async_wait(primed_ptr, 0, 0, 0), 0);
        assert_eq!(primed.frame_num, 1);
        WAIT_RET.store(0x1_0000_0000usize, Ordering::Relaxed);
        assert_eq!(do_async_wait(primed_ptr, 0, 0, 0), 0x1_0000_0000usize);
        assert_eq!(primed.frame_num, 1);
        assert_eq!(ASYNC_WAIT_CALLS.load(Ordering::Relaxed), 2);
        // Nonzero lower 32 bits -> settle onto last frame.
        WAIT_RET.store(0x1_0000_0001usize, Ordering::Relaxed);
        assert_eq!(do_async_wait(primed_ptr, 0, 0, 0), 0x1_0000_0001usize);
        assert_eq!(ASYNC_WAIT_CALLS.load(Ordering::Relaxed), 3);
        assert_eq!((primed.frame_num, primed.last_frame_num), (300, 300));
        // Subsequent calls are skipped without reaching the DLL.
        assert_eq!(next(primed_ptr, 0, 0, 0), 0);
        assert_eq!(do_async_multi(primed_ptr, 0, 0, 0), 1);
        assert_eq!(do_async_wait(primed_ptr, 0, 0, 0), 1);
        assert_eq!(ASYNC_MULTI_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(ASYNC_WAIT_CALLS.load(Ordering::Relaxed), 3);
        close(primed_ptr, 0, 0, 0);
        assert!(movies().as_ref().unwrap().is_empty());

        // BinkDoFrameAsync priming path (First -> Decoding -> Started -> Settled).
        ASYNC_CALLS.store(0, Ordering::Relaxed);
        ASYNC_WAIT_CALLS.store(0, Ordering::Relaxed);
        ASYNC_RET.store(1, Ordering::Relaxed);
        WAIT_RET.store(1, Ordering::Relaxed);
        let mut async_one = movie(240, 0);
        let async_one_ptr: *mut Movie = &mut *async_one;
        assert_eq!(wait(async_one_ptr, 0, 0, 0), 0);
        assert_eq!(do_async(async_one_ptr, 0, 0, 0), 1);
        assert_eq!(ASYNC_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(async_one.frame_num, 1);
        assert_eq!(do_async(async_one_ptr, 0, 0, 0), 0);
        assert_eq!(ASYNC_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(do_async_wait(async_one_ptr, 0, 0, 0), 1);
        assert_eq!((async_one.frame_num, async_one.last_frame_num), (240, 240));
        close(async_one_ptr, 0, 0, 0);
        assert!(movies().as_ref().unwrap().is_empty());

        // If no decode is ever requested, settle after FIRST_CALLS skipped calls.
        let mut stalled = movie(300, 0);
        let stalled_ptr: *mut Movie = &mut *stalled;
        for _ in 0..(FIRST_CALLS - 1) {
            assert_eq!(wait(stalled_ptr, 0, 0, 0), 0);
            assert_eq!(stalled.frame_num, 1);
        }
        assert_eq!(wait(stalled_ptr, 0, 0, 0), 0);
        assert_eq!((stalled.frame_num, stalled.last_frame_num), (300, 300));
        close(stalled_ptr, 0, 0, 0);
        assert!(movies().as_ref().unwrap().is_empty());

        // Intro fallback (world hook not installed in tests): non-intro logo
        // plays and does not burn the one-shot intro skip.
        FALLBACK_SKIPPED.store(false, Ordering::Relaxed);
        ASYNC_MULTI_RET.store(1, Ordering::Relaxed);
        WAIT_RET.store(1, Ordering::Relaxed);
        bind(Mode::Intro, dll, "BinkWait", dll_wait);
        let calls_before = CALLS.load(Ordering::Relaxed);
        let mut logo = movie(180, 0);
        let logo_ptr: *mut Movie = &mut *logo;
        assert_eq!(wait(logo_ptr, 0, 0, 0), 7);
        assert_eq!(CALLS.load(Ordering::Relaxed), calls_before + 1);
        let mut first = movie(450, 0);
        (first.width, first.height) = (3840, 2160);
        let first_ptr: *mut Movie = &mut *first;
        assert_eq!(wait(first_ptr, 0, 0, 0), 0);
        assert_eq!(do_async_multi(first_ptr, 0, 0, 0), 1);
        assert_eq!(do_async_wait(first_ptr, 0, 0, 0), 1);
        assert_eq!(first.frame_num, 450);
        let mut again = movie(450, 0);
        (again.width, again.height) = (3840, 2160);
        let again_ptr: *mut Movie = &mut *again;
        assert_eq!(wait(again_ptr, 0, 0, 0), 7);
        for m in [logo_ptr, first_ptr, again_ptr] {
            close(m, 0, 0, 0);
        }

        // Stage 4: synchronous BinkDoFrame priming (First -> Decoding -> Settled).
        DO_FRAME_CALLS.store(0, Ordering::Relaxed);
        let do_sync = bind(Mode::NotLooping, dll, "BinkDoFrame", dll_do_frame);
        let mut sync_one = movie(180, 0);
        let sync_one_ptr: *mut Movie = &mut *sync_one;
        assert_eq!(wait(sync_one_ptr, 0, 0, 0), 0);
        assert_eq!(sync_one.frame_num, 1);
        assert_eq!(do_sync(sync_one_ptr, 0, 0, 0), 0);
        assert_eq!(DO_FRAME_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!((sync_one.frame_num, sync_one.last_frame_num), (180, 180));
        assert_eq!(do_sync(sync_one_ptr, 0, 0, 0), 0);
        assert_eq!(DO_FRAME_CALLS.load(Ordering::Relaxed), 1);
        close(sync_one_ptr, 0, 0, 0);
        assert!(movies().as_ref().unwrap().is_empty());
    }
}
