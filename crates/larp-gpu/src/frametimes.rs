//! Every time between presents, for benchmarks:
//! `LARP_FRAMETIMES=<file>` appends one line per present, the microseconds
//! since the one before, flushed every second, so a run that is killed
//! loses at most its last second. Unset, one load a present.

use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// 0 not read yet, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);
static OUT: Mutex<Option<(std::io::BufWriter<std::fs::File>, Instant)>> = Mutex::new(None);
/// Microseconds of times written since the last `# presents` line.
static SINCE_PRESENTS: AtomicU64 = AtomicU64::new(0);
/// The title's window is the active app (it starts so: its first
/// `WM_ACTIVATEAPP` of 1 is no change).
static ACTIVE: AtomicBool = AtomicBool::new(true);
/// A `# presents` line about every this many microseconds of play.
const PRESENTS_EVERY_US: u64 = 5_000_000;

pub(crate) fn enabled() -> bool {
    STATE.load(Relaxed) == 2
}

/// Notes one time between presents, in microseconds.
pub(crate) fn note(us: u64) {
    let state = match STATE.load(Relaxed) {
        0 => {
            let file = std::env::var_os("LARP_FRAMETIMES")
                .filter(|v| !v.is_empty())
                .and_then(|path| std::fs::OpenOptions::new().create(true).append(true).open(path).ok());
            let on = file.is_some();
            if let Some(file) = file {
                *OUT.lock().unwrap_or_else(|e| e.into_inner()) = Some((std::io::BufWriter::new(file), Instant::now()));
            }
            STATE.store(if on { 2 } else { 1 }, Relaxed);
            if on { 2 } else { 1 }
        }
        s => s,
    };
    if state != 2 {
        return;
    }
    let mut out = OUT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((w, flushed)) = out.as_mut() {
        let _ = writeln!(w, "{us}");
        if presents_due(&SINCE_PRESENTS, us) {
            // Cumulative pictures shown, every backend's generated frames
            // included (the F9 overlay's figure): not game frames.
            let _ = writeln!(w, "# presents {}", crate::overlay::perf::displayed());
        }
        if flushed.elapsed().as_secs() >= 1 {
            let _ = w.flush();
            *flushed = Instant::now();
        }
    }
}

/// Adds `us` to `acc`; true (and `acc` starts over) once it reaches
/// [`PRESENTS_EVERY_US`].
fn presents_due(acc: &AtomicU64, us: u64) -> bool {
    let total = acc.load(Relaxed).saturating_add(us);
    if total >= PRESENTS_EVERY_US {
        acc.store(0, Relaxed);
        true
    } else {
        acc.store(total, Relaxed);
        false
    }
}

/// The window's app was activated or deactivated (`WM_ACTIVATEAPP`): a
/// `# focus-lost` or `# focus-gained` line on a change only.
pub(crate) fn focus(active: bool) {
    if ACTIVE.swap(active, Relaxed) != active {
        mark(if active { "focus-gained" } else { "focus-lost" });
    }
}

/// Starts a segment: a line `# <label>` among the times, flushed, so a
/// summary can split a run (the input script's `mark`). Nothing when
/// `LARP_FRAMETIMES` is unset or no frame was presented yet.
pub fn mark(label: &str) {
    let mut out = OUT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((w, flushed)) = out.as_mut() {
        let _ = writeln!(w, "# {label}");
        let _ = w.flush();
        *flushed = Instant::now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presents_line_is_due_about_every_five_seconds_of_play() {
        let acc = AtomicU64::new(0);
        let mut lines = 0;
        for _ in 0..1000 {
            lines += u32::from(presents_due(&acc, 16_667));
        }
        // 1000 frames of 16.667 ms is 16.7 s: three lines.
        assert_eq!(lines, 3);
        assert!(presents_due(&acc, u64::MAX), "a huge time is due, without overflow");
        assert_eq!(acc.load(Relaxed), 0);
    }

    #[test]
    fn focus_marks_only_on_a_change() {
        ACTIVE.store(true, Relaxed);
        focus(true);
        assert!(ACTIVE.load(Relaxed));
        focus(false);
        assert!(!ACTIVE.load(Relaxed));
        focus(false);
        focus(true);
        assert!(ACTIVE.load(Relaxed));
    }
}
