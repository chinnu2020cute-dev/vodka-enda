//! Benchmark history: how long each Play session ran, how it ended and the game
//! frame rate it produced. Local launcher data only: never part of Config, profiles
//! or diagnostics bundles.
//!
//! The tab is called Benchmark; this module, its commands (`perf_*`), the event
//! (`perf-changed`) and the config key (`launch.recordPerformance`) keep their first
//! names so the backend and the frontend stay wire compatible.
//!
//! The game appends the microseconds between game frames to the file named by
//! `LARP_FRAMETIMES` (`crates/larp-gpu/src/frametimes.rs`), plus `# label` marks:
//! `world-up`, `focus-lost`, `focus-gained`, `settings` and `presents <n>`. A
//! session's file lives in `performance/pending/` beside a small metadata file
//! (settings, hardware and build snapshot, the setting changes seen so far) and a
//! lock file the launcher holds while it supervises the game. When the game ends the
//! launcher summarizes the file into `performance/history.json`; a pending file left
//! behind by a dead launcher is summarized at the next launcher start.
use std::{
    collections::BTreeMap,
    fs::{self, File, TryLockError},
    io::{BufRead, BufReader, ErrorKind, Read},
    path::{Path, PathBuf},
    process::ExitStatus,
    sync::Mutex,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, State};

use crate::{
    Launcher, Reply,
    config::Config,
    hardware::Hardware,
    reply,
    settings::{self, Values},
};

const DIR: &str = "performance";
const PENDING: &str = "pending";
const FILE: &str = "history.json";
const VERSION: u64 = 2;
/// Sessions kept; the oldest are dropped first.
const MAX_SESSIONS: usize = 200;
/// A session shorter than this is not worth keeping unless it crashed.
const MIN_SECONDS: u64 = 10;
/// A present further apart than this is a pause (loading, alt-tab, suspend), not a frame.
const PAUSE_US: u64 = 5_000_000;
/// One interval never counts for more than this (about eleven days), so sums cannot overflow.
const MAX_INTERVAL_US: u64 = 1_000_000_000_000;
/// Fewer counted frames than this carry no meaningful statistics.
const MIN_FRAMES: usize = 60;
const MAX_POINTS: usize = 120;
const MAX_NAME_CHARS: usize = 80;
const MAX_HISTORY_BYTES: u64 = 32 * 1024 * 1024;
const MAX_META_BYTES: u64 = 256 * 1024;
const MAX_FRAMES_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ARCHIVE_BYTES: u64 = 256 * 1024 * 1024;
/// About fifteen hours at 150 fps; a longer run is summarized up to this point.
const MAX_FRAMES: usize = 8_000_000;
/// How often the settings file's modification time is looked at while the game runs.
const WATCH_EVERY: Duration = Duration::from_secs(1);
/// A displayed frame rate needs at least this much counted time between present marks.
const MIN_PRESENT_US: u64 = 2_000_000;
const MAX_ENV_VALUE_CHARS: usize = 200;
const MAX_ENV_ENTRIES: usize = 100;
const MAX_MODS: usize = 200;
/// A pending file this recently written may belong to a game that outlived a crashed launcher.
const LIVE_WINDOW: Duration = Duration::from_secs(60);
const STALE: Duration = Duration::from_secs(30 * 24 * 3600);

/// One mutex for every read and write of the history file.
static HISTORY: Mutex<()> = Mutex::new(());

fn guard() -> std::sync::MutexGuard<'static, ()> {
    HISTORY.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Outcome {
    Exited,
    Stopped,
    Crashed,
    Interrupted,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", default)]
pub(crate) struct HardwareInfo {
    gpu: Option<String>,
    driver: Option<String>,
    cpu: Option<String>,
    ram_gb: Option<f64>,
    vram_gb: Option<f64>,
    os: Option<String>,
    display_resolution: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct Entry {
    key: String,
    value: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Stats {
    /// Which segment these are the statistics of (0 for a run without settings changes).
    #[serde(default)]
    segment_index: u32,
    frames: u64,
    measured_seconds: f64,
    paused_seconds: f64,
    #[serde(default)]
    excluded_seconds: f64,
    avg_fps: f64,
    peak_fps: f64,
    min_fps: f64,
    /// Mean of the slowest 1% / 0.1% of the frames (the F9 overlay's definition).
    #[serde(default, deserialize_with = "deserialize_available_low")]
    low1_fps: Option<f64>,
    #[serde(default, deserialize_with = "deserialize_available_low")]
    low01_fps: Option<f64>,
    /// FPS of the 99th / 99.9th percentile frame time (CapFrameX, scripts/test-route.ps1).
    #[serde(default)]
    low1_percentile_fps: f64,
    #[serde(default)]
    low01_percentile_fps: f64,
    /// Pictures shown per second (with frame generation), from the game's present
    /// count; `None` when the game did not report it.
    #[serde(default)]
    displayed_fps: Option<f64>,
    frame_time_median_ms: f64,
    frame_time_p99_ms: f64,
    longest_frame_ms: f64,
    stutters: u64,
}

fn deserialize_available_low<'de, D>(deserializer: D) -> std::result::Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(deserializer)?.filter(|fps| fps.is_finite() && *fps > 0.0))
}

/// One setting that changed while the game ran.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Change {
    at_seconds: f64,
    key: String,
    from: String,
    to: String,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub(crate) enum Reason {
    #[serde(rename = "start")]
    Start,
    #[serde(rename = "settings-change")]
    SettingsChange,
}

/// A stretch of the run with one configuration: from world-up (or the first frame)
/// to the next settings change (or the end).
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Segment {
    index: u32,
    start_seconds: f64,
    end_seconds: f64,
    reason: Reason,
    stats: Option<Stats>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", default)]
pub(crate) struct Build {
    launcher: String,
    larp: Option<String>,
    commit: Option<String>,
    console: String,
}

/// Frame generation of the run (from its starting settings).
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", default)]
pub(crate) struct Fg {
    backend: Option<String>,
    multiplier: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum ExclusionReason {
    #[default]
    Manual,
    IncludedRange,
}

/// A reversible range on a segment's original counted-time axis.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Exclusion {
    segment_index: u32,
    start_seconds: f64,
    end_seconds: f64,
    #[serde(default)]
    reason: ExclusionReason,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Session {
    id: String,
    name: Option<String>,
    started_at: u64,
    duration_seconds: u64,
    outcome: Outcome,
    exit_code: Option<i32>,
    launcher_version: String,
    hardware: HardwareInfo,
    /// The settings at launch (`settings` in the first version of the history).
    #[serde(alias = "settings", default)]
    start_settings: Vec<Entry>,
    /// The same keys read again when the game exited.
    #[serde(default)]
    end_settings: Vec<Entry>,
    #[serde(default)]
    changes: Vec<Change>,
    #[serde(default)]
    changed_during_run: bool,
    #[serde(default)]
    segments: Vec<Segment>,
    #[serde(default)]
    build: Build,
    #[serde(default)]
    env: Vec<Entry>,
    #[serde(default)]
    mods: Vec<String>,
    #[serde(default)]
    pipelines_compiling: Option<bool>,
    #[serde(default)]
    fg: Fg,
    stats: Option<Stats>,
    series: Vec<f64>,
    series_step_seconds: f64,
    #[serde(default)]
    series_bounds: Vec<f64>,
    #[serde(default)]
    series_segment_index: u32,
    #[serde(default)]
    exclusions: Vec<Exclusion>,
    #[serde(default)]
    editable: bool,
}

#[derive(Deserialize, Serialize)]
struct History {
    version: u64,
    sessions: Vec<Session>,
}

impl History {
    fn empty() -> Self {
        Self {
            version: VERSION,
            sessions: Vec::new(),
        }
    }

    fn save(&self, path: &Path) -> Result<()> {
        settings::atomic_write(path, &serde_json::to_vec(self)?)
    }
}

// Only the reserved runner or an exclusive clear may quarantine malformed data.
// A read failure (e.g. a sharing violation) is never evidence of corruption, and a
// file written by a newer launcher is never touched.
fn load(path: &Path, recover: bool) -> Result<Option<History>> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Some(History::empty())),
        Err(error) => return Err(error.into()),
    };
    let mut bytes = Vec::new();
    file.take(MAX_HISTORY_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_HISTORY_BYTES {
        return Ok(None);
    }
    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) {
        if value["version"].as_u64().is_some_and(|v| v > VERSION) {
            return Ok(None);
        }
        if let Ok(mut history) = serde_json::from_value::<History>(value)
            && (1..=VERSION).contains(&history.version)
        {
            history.version = VERSION;
            return Ok(Some(history));
        }
    }
    if !recover {
        return Ok(None);
    }
    fs::rename(path, path.with_extension("json.bad"))?;
    Ok(Some(History::empty()))
}

fn history_path(base: &Path) -> PathBuf {
    base.join(DIR).join(FILE)
}

fn pending_dir(base: &Path) -> PathBuf {
    base.join(DIR).join(PENDING)
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------

pub(crate) struct Summary {
    stats: Option<Stats>,
    series: Vec<f64>,
    step: f64,
    bounds: Vec<f64>,
}

fn round(value: f64, places: i32) -> f64 {
    let scale = 10f64.powi(places);
    (value * scale).round() / scale
}

/// A `# label` line of the frame time file. Unknown labels are not marks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mark {
    WorldUp,
    FocusLost,
    FocusGained,
    Settings,
    /// The game's cumulative present count.
    Presents(u64),
}

fn parse_mark(text: &str) -> Option<Mark> {
    let label = text.strip_prefix('#')?.trim();
    let (word, rest) = label.split_once(char::is_whitespace).unwrap_or((label, ""));
    match word.to_ascii_lowercase().as_str() {
        "world-up" => Some(Mark::WorldUp),
        "focus-lost" => Some(Mark::FocusLost),
        "focus-gained" => Some(Mark::FocusGained),
        "settings" => Some(Mark::Settings),
        "presents" => rest.trim().parse().ok().map(Mark::Presents),
        _ => None,
    }
}

/// One segment while the file is read.
struct Open {
    start_us: u64,
    end_us: u64,
    counted: Vec<u64>,
    counted_us: u64,
    paused_us: u64,
    original_counted_us: u64,
    excluded_us: u64,
    /// The last present mark inside this segment: counted time so far and the count.
    presents: Option<(u64, u64)>,
    present_delta: u64,
    present_us: u64,
}

impl Open {
    fn new(start_us: u64) -> Self {
        Self {
            start_us,
            end_us: start_us,
            counted: Vec::new(),
            counted_us: 0,
            paused_us: 0,
            original_counted_us: 0,
            excluded_us: 0,
            presents: None,
            present_delta: 0,
            present_us: 0,
        }
    }
}

/// Splits the frame time file into segments as it is read, in order.
///
/// The timeline is every interval added up, paused or not. `world-up` discards what
/// came before (loading). Between `focus-lost` and `focus-gained`, and for the one
/// interval after the latter (it spans the gap), time is a pause. A `settings` mark
/// closes a segment and opens the next. Independent of marks, an interval of five
/// seconds or more is a pause too (suspend, a game build without focus marks).
struct Segmenter {
    timeline_us: u64,
    world_up_us: Option<u64>,
    segments: Vec<Open>,
    unfocused: bool,
    straddling: bool,
    settings_marks: Vec<u64>,
    frames_read: usize,
    exclusions: Vec<Exclusion>,
}

impl Segmenter {
    fn new() -> Self {
        Self {
            timeline_us: 0,
            world_up_us: None,
            segments: vec![Open::new(0)],
            unfocused: false,
            straddling: false,
            settings_marks: Vec::new(),
            frames_read: 0,
            exclusions: Vec::new(),
        }
    }

    fn current(&mut self) -> &mut Open {
        self.segments.last_mut().expect("one segment")
    }

    fn interval(&mut self, us: u64) {
        self.frames_read += 1;
        self.timeline_us += us;
        let pause = self.unfocused || self.straddling || us >= PAUSE_US;
        self.straddling = false;
        let index = self.segments.len() as u32 - 1;
        let start = self.current().original_counted_us as f64 / 1e6;
        let end = (self.current().original_counted_us + us) as f64 / 1e6;
        let excluded = !pause
            && self.exclusions.iter().any(|range| {
                range.segment_index == index
                    && start < range.end_seconds
                    && end > range.start_seconds
            });
        let segment = self.current();
        if !pause {
            segment.original_counted_us += us;
        }
        if pause {
            segment.paused_us += us;
            segment.presents = None;
        } else if excluded {
            segment.excluded_us += us;
            segment.presents = None;
        } else {
            segment.counted.push(us);
            segment.counted_us += us;
        }
    }

    fn mark(&mut self, mark: Mark) {
        let now = self.timeline_us;
        match mark {
            Mark::WorldUp => {
                if self.world_up_us.is_none() {
                    self.world_up_us = Some(now);
                    self.segments = vec![Open::new(now)];
                    self.unfocused = false;
                    self.straddling = false;
                }
            }
            Mark::FocusLost => {
                self.unfocused = true;
                self.current().presents = None;
            }
            Mark::FocusGained => {
                if self.unfocused {
                    self.unfocused = false;
                    self.straddling = true;
                }
            }
            Mark::Settings => {
                self.settings_marks.push(now);
                self.current().end_us = now;
                self.segments.push(Open::new(now));
            }
            Mark::Presents(count) => {
                let paused = self.unfocused || self.straddling;
                let segment = self.current();
                if paused {
                    segment.presents = None;
                    return;
                }
                let counted = segment.counted_us;
                if let Some((before_us, before)) = segment.presents
                    && count >= before
                    && counted > before_us
                {
                    segment.present_delta += count - before;
                    segment.present_us += counted - before_us;
                }
                segment.presents = Some((counted, count));
            }
        }
    }

    fn finish(mut self) -> Parsed {
        let end = self.timeline_us;
        self.current().end_us = end;
        let us = |value: u64| round(value as f64 / 1e6, 1);
        let mut segments = Vec::new();
        let mut headline: Option<(u64, Summary)> = None;
        let counted_seconds = self
            .segments
            .iter()
            .map(|open| open.original_counted_us as f64 / 1e6)
            .collect();
        for (index, open) in self.segments.into_iter().enumerate() {
            let measured = open.counted_us;
            let present_us = open.present_us;
            let present_delta = open.present_delta;
            let mut summary = summarize_counted(open.counted, open.paused_us);
            if let Some(stats) = &mut summary.stats {
                stats.excluded_seconds = round(open.excluded_us as f64 / 1e6, 3);
                stats.segment_index = index as u32;
                if present_delta > 0 && present_us >= MIN_PRESENT_US {
                    stats.displayed_fps =
                        Some(round(present_delta as f64 / (present_us as f64 / 1e6), 1));
                }
            }
            segments.push(Segment {
                index: index as u32,
                start_seconds: us(open.start_us),
                end_seconds: us(open.end_us),
                reason: if index == 0 {
                    Reason::Start
                } else {
                    Reason::SettingsChange
                },
                stats: summary.stats.clone(),
            });
            // The longest measured segment is the headline; the earlier one on a tie.
            if summary.stats.is_some() && headline.as_ref().is_none_or(|(best, _)| measured > *best)
            {
                headline = Some((measured, summary));
            }
        }
        Parsed {
            counted_seconds,
            segments,
            headline: headline.map(|(_, summary)| summary).unwrap_or(Summary {
                stats: None,
                series: Vec::new(),
                step: 1.0,
                bounds: Vec::new(),
            }),
            settings_marks: self
                .settings_marks
                .iter()
                .map(|&mark| round(mark as f64 / 1e6, 1))
                .collect(),
            world_up_seconds: self.world_up_us.map(|mark| mark as f64 / 1e6),
            total_seconds: end as f64 / 1e6,
        }
    }
}

/// What a frame time file says.
pub(crate) struct Parsed {
    counted_seconds: Vec<f64>,
    segments: Vec<Segment>,
    headline: Summary,
    /// The frame timeline position of each `settings` mark, in seconds.
    settings_marks: Vec<f64>,
    world_up_seconds: Option<f64>,
    total_seconds: f64,
}

/// Parses the game's frame time file: one integer of microseconds per line. Lines
/// starting with `#` are marks (unknown ones are skipped), anything else that is not
/// a positive integer is ignored. Stops after [`MAX_FRAMES`] intervals.
fn parse_file(reader: impl BufRead) -> Parsed {
    parse_excluded(reader, &[])
}

fn parse_excluded(reader: impl BufRead, exclusions: &[Exclusion]) -> Parsed {
    let mut segmenter = Segmenter::new();
    segmenter.exclusions = exclusions.to_vec();
    for line in reader.split(b'\n') {
        let Ok(line) = line else { break };
        let text = String::from_utf8_lossy(&line);
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        if text.starts_with('#') {
            if let Some(mark) = parse_mark(text) {
                segmenter.mark(mark);
            }
        } else if let Ok(us) = text.parse::<u64>()
            && us > 0
        {
            segmenter.interval(us.min(MAX_INTERVAL_US));
            if segmenter.frames_read >= MAX_FRAMES {
                break;
            }
        }
    }
    segmenter.finish()
}

fn read_parsed(path: &Path) -> Parsed {
    match File::open(path) {
        Ok(file) => parse_file(BufReader::new(file.take(MAX_FRAMES_BYTES))),
        Err(_) => parse_file(&b""[..]),
    }
}

/// Statistics over the microseconds between game frames, as a file without marks
/// reads: intervals of five seconds or more are pauses.
#[cfg(test)]
pub(crate) fn summarize(intervals: &[u64]) -> Summary {
    let mut segmenter = Segmenter::new();
    for &us in intervals.iter().filter(|&&us| us > 0) {
        segmenter.interval(us);
    }
    segmenter.finish().headline
}

/// Statistics over one segment's counted intervals (microseconds between game frames).
///
/// Paused time is left out of the distribution and reported as `paused_seconds`.
/// Everything else counts, so a shader hitch still hurts the lows. Fewer than 60
/// counted frames give no statistics.
fn summarize_counted(counted: Vec<u64>, paused_us: u64) -> Summary {
    if counted.len() < MIN_FRAMES {
        return Summary {
            stats: None,
            series: Vec::new(),
            step: 1.0,
            bounds: Vec::new(),
        };
    }
    let frames = counted.len();
    let measured_us: u64 = counted.iter().sum();
    let measured = measured_us as f64 / 1e6;
    let avg = frames as f64 / measured;

    // One-second buckets over the counted time. Only full buckets feed the peak and
    // the minimum; without one, the average stands in.
    let mut buckets: Vec<(u64, u64)> = Vec::new();
    let (mut count, mut time) = (0u64, 0u64);
    for &us in &counted {
        count += 1;
        time += us;
        if time >= 1_000_000 {
            buckets.push((count, time));
            (count, time) = (0, 0);
        }
    }
    if buckets.is_empty() {
        buckets.push((frames as u64, measured_us));
    }
    let fps_of = |(count, time): (u64, u64)| count as f64 / (time as f64 / 1e6);
    let rates: Vec<f64> = buckets.iter().map(|&b| fps_of(b)).collect();
    let peak = rates.iter().copied().fold(f64::MIN, f64::max);
    let min = rates.iter().copied().fold(f64::MAX, f64::min);

    if count > 0 && buckets.iter().map(|b| b.1).sum::<u64>() < measured_us {
        // Keep the final partial second editable, without changing peak/min.
        buckets.push((count, time));
    }
    let group = buckets.len().div_ceil(MAX_POINTS);
    let series: Vec<f64> = buckets
        .chunks(group)
        .map(|chunk| {
            let (count, time) = chunk.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            round(fps_of((count, time)), 1)
        })
        .collect();
    let mut bounds = vec![0.0];
    let mut elapsed = 0u64;
    for chunk in buckets.chunks(group) {
        elapsed += chunk.iter().map(|b| b.1).sum::<u64>();
        bounds.push(elapsed as f64 / 1e6);
    }
    let bucket_us: u64 = buckets.iter().map(|b| b.1).sum();
    let step = round(bucket_us as f64 / 1e6 / series.len() as f64, 2);

    let mut sorted = counted;
    sorted.sort_unstable();
    let low = |share: usize| {
        if frames < share {
            return None;
        }
        let n = frames.div_ceil(share).max(1);
        let slowest: u64 = sorted[frames - n..].iter().sum();
        Some(1e6 / (slowest as f64 / n as f64))
    };
    let percentile_us = |per_mille: usize| sorted[(frames * per_mille).div_ceil(1000) - 1];
    let median_us = if frames % 2 == 1 {
        sorted[frames / 2] as f64
    } else {
        (sorted[frames / 2 - 1] as f64 + sorted[frames / 2] as f64) / 2.0
    };
    let p99_us = percentile_us(990);
    let p999_us = percentile_us(999);
    let longest_us = sorted[frames - 1];
    let threshold_ms = (median_us * 2.0 / 1000.0).max(25.0);
    let stutters = sorted
        .iter()
        .rev()
        .take_while(|&&us| us as f64 / 1000.0 > threshold_ms)
        .count();

    Summary {
        stats: Some(Stats {
            segment_index: 0,
            frames: frames as u64,
            measured_seconds: round(measured, 1),
            paused_seconds: round(paused_us as f64 / 1e6, 1),
            excluded_seconds: 0.0,
            avg_fps: round(avg, 1),
            peak_fps: round(peak, 1),
            min_fps: round(min, 1),
            low1_fps: low(100).map(|fps| round(fps, 1)),
            low01_fps: low(1000).map(|fps| round(fps, 1)),
            low1_percentile_fps: round(1e6 / p99_us as f64, 1),
            low01_percentile_fps: round(1e6 / p999_us as f64, 1),
            displayed_fps: None,
            frame_time_median_ms: round(median_us / 1000.0, 2),
            frame_time_p99_ms: round(p99_us as f64 / 1000.0, 2),
            longest_frame_ms: round(longest_us as f64 / 1000.0, 2),
            stutters: stutters as u64,
        }),
        series,
        step,
        bounds,
    }
}

/// The outcome of a finished (or not yet finished: `None`) run.
pub(crate) fn outcome_of(
    cancelled: bool,
    polled: &Result<Option<ExitStatus>>,
) -> Option<(Outcome, Option<i32>)> {
    match polled {
        Ok(None) => None,
        // A signal delivery or wait error is a failure even after Stop.
        Err(_) => Some((Outcome::Crashed, None)),
        Ok(Some(status)) if cancelled => Some((Outcome::Stopped, status.code())),
        Ok(Some(status)) if status.success() => Some((Outcome::Exited, status.code())),
        Ok(Some(status)) => Some((Outcome::Crashed, status.code())),
    }
}

// ---------------------------------------------------------------------------
// Snapshot of the settings and hardware a session ran with
// ---------------------------------------------------------------------------

/// The launch options worth comparing, by their wire names in `LaunchOptions`.
const LAUNCH_KEYS: &[&str] = &[
    "console",
    "resolution",
    "dlssPreset",
    "dlssInt8",
    "rt",
    "mipBias",
    "vsync",
    "allowTearing",
    "asyncCompute",
    "ultrawide",
    "graphicsPreset",
    "graphicsOverride",
    "cpuOptimized",
    "useMfgUnlocker",
    "streamBudget",
    "cardBudget",
    "keptMipsMb",
    "lazyPipelines",
    "subrenderWorkers",
    "pipelineWorkers",
    "noLetterbox",
    "weatherFix",
    "rainFix",
    "dstorageCacheGb",
    "diagnosticMode",
];

fn launch_value(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Bool(true) => "on".into(),
        serde_json::Value::Bool(false) => "off".into(),
        serde_json::Value::Null => settings::DEFAULT.into(),
        serde_json::Value::String(text) if text.is_empty() => settings::DEFAULT.into(),
        serde_json::Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// The Graphics and Display settings (as the game reads them from `settings.ini`) and
/// the relevant launch options, as plain strings. No paths or custom environment.
fn snapshot_settings(config: &Config, saved: &Values) -> Vec<Entry> {
    let mut entries: Vec<Entry> = settings::SETTINGS
        .iter()
        .filter(|def| !def.ini_only() && !def.at_launch())
        .map(|def| Entry {
            key: def.key.to_owned(),
            value: saved
                .get(def.key)
                .cloned()
                .unwrap_or_else(|| settings::DEFAULT.into()),
        })
        .collect();
    if let Ok(serde_json::Value::Object(launch)) = serde_json::to_value(&config.launch) {
        entries.extend(LAUNCH_KEYS.iter().filter_map(|key| {
            Some(Entry {
                key: format!("launch.{key}"),
                value: launch_value(launch.get(*key)?),
            })
        }));
    }
    entries
}

fn snapshot_hardware(hardware: &Hardware) -> HardwareInfo {
    let gb = |bytes: u64| round(bytes as f64 / (1u64 << 30) as f64, 1);
    HardwareInfo {
        gpu: hardware.gpu.clone(),
        driver: hardware
            .rdna
            .amd_driver
            .clone()
            .or_else(|| hardware.driver.clone()),
        cpu: hardware.rdna.cpu.name.clone(),
        ram_gb: hardware.rdna.ram_bytes.map(gb),
        vram_gb: hardware.vram_bytes.map(|b| gb(b as u64)),
        os: Some(hardware.os.clone()).filter(|os| !os.is_empty()),
        display_resolution: hardware
            .display_width
            .zip(hardware.display_height)
            .map(|(w, h)| format!("{w}x{h}")),
    }
}

/// Frame generation as the settings file at launch says it: the multiplier is 1 when
/// it is off, unknown (`None`) while the setting is still on its default.
fn snapshot_fg(saved: &Values) -> Fg {
    let multiplier = match saved.get("frame_generation").map(String::as_str) {
        None => None,
        Some("off") => Some(1),
        Some(value) => value
            .strip_suffix('x')
            .and_then(|n| n.parse::<u32>().ok())
            .filter(|n| (2..=8).contains(n)),
    };
    let backend = saved
        .get("frame_generator")
        .filter(|_| multiplier.is_some_and(|n| n > 1))
        .cloned();
    Fg {
        backend,
        multiplier,
    }
}

/// The user's home directories as they may appear in a value: the profile variables,
/// in both slash styles.
fn home_dirs() -> Vec<String> {
    let mut homes = Vec::new();
    for key in ["USERPROFILE", "HOME"] {
        if let Ok(home) = std::env::var(key) {
            homes.push(home);
        }
    }
    homes
        .into_iter()
        .flat_map(|home| [home.replace('\\', "/"), home.replace('/', "\\")])
        .filter(|home| home.trim_matches(['/', '\\']).len() > 2)
        .collect()
}

/// Replaces the home directory (any case, either slash) with `~`, and any
/// `\Users\<name>` or `/home/<name>` prefix whose name the variables did not reveal.
fn hide_home(value: &str, homes: &[String]) -> String {
    let mut text = value.to_owned();
    for home in homes {
        let home = home.trim_end_matches(['/', '\\']).to_ascii_lowercase();
        while let Some(at) = text.to_ascii_lowercase().find(&home) {
            text.replace_range(at..at + home.len(), "~");
        }
    }
    for folder in ["\\users\\", "/users/", "/home/"] {
        let mut from = 0;
        while let Some(at) = text.to_ascii_lowercase()[from..].find(folder) {
            let at = from + at;
            let name = at + folder.len();
            let end = text[name..]
                .find(['/', '\\'])
                .map_or(text.len(), |i| name + i);
            // Start of the drive or root part this path begins at.
            let begin = text[..at]
                .char_indices()
                .rev()
                .find(|(_, c)| c.is_whitespace() || matches!(c, '"' | ';' | '='))
                .map_or(0, |(i, c)| i + c.len_utf8());
            text.replace_range(begin..end, "~");
            from = begin + 1;
        }
    }
    text
}

fn safe_env_value(value: &str, homes: &[String]) -> String {
    let hidden = hide_home(value, homes);
    if hidden
        .chars()
        .any(|character| matches!(character, '/' | '\\'))
    {
        "<path omitted>".to_owned()
    } else {
        hidden
    }
}

/// The `LARP_*` variables the user set, from the launcher's environment and the
/// custom variables, with values shortened and the home directory hidden. No other
/// variable is ever stored.
fn user_env(
    process: impl Iterator<Item = (String, String)>,
    custom: &BTreeMap<String, String>,
    homes: &[String],
) -> Vec<Entry> {
    let mut found: BTreeMap<String, String> = BTreeMap::new();
    for (key, value) in process.chain(custom.iter().map(|(k, v)| (k.clone(), v.clone()))) {
        let key = key.to_ascii_uppercase();
        // The ones the launcher itself passes to the game are not the user's.
        if key.starts_with("LARP_") && key != "LARP_FRAMETIMES" && key != "LARP_SETTINGS_FILE" {
            found.insert(key, value);
        }
    }
    found
        .into_iter()
        .take(MAX_ENV_ENTRIES)
        .map(|(key, value)| Entry {
            key,
            value: safe_env_value(&value, homes)
                .chars()
                .take(MAX_ENV_VALUE_CHARS)
                .collect(),
        })
        .collect()
}

/// Names (never paths) of the mods the game loads from this configuration.
fn loaded_mods(config: &Config) -> Vec<String> {
    let list = crate::mods::list(config);
    let mut names: Vec<String> = Vec::new();
    let native = !list.no_mods && !config.launch.disable_native_mods;
    if native {
        names.extend(
            list.mods
                .iter()
                .filter(|m| m.enabled)
                .map(|m| m.name.clone()),
        );
    }
    if let Some(vise) = list.vise.as_ref().filter(|v| v.enabled) {
        names.extend(
            vise.plugins
                .iter()
                .filter(|m| m.enabled)
                .map(|m| m.name.clone()),
        );
        names.extend(
            vise.scripts
                .iter()
                .filter(|m| m.enabled)
                .map(|m| m.name.clone()),
        );
    }
    names.extend(
        list.script_hooks
            .iter()
            .filter(|hook| hook.enabled)
            .map(|hook| hook.name.clone()),
    );
    names.sort_unstable();
    names.dedup();
    names.truncate(MAX_MODS);
    names
}

fn snapshot_build(config: &Config) -> Build {
    let commit = env!("VODKA_SOURCE_COMMIT");
    Build {
        launcher: env!("CARGO_PKG_VERSION").to_owned(),
        larp: crate::updater::installed_build_id(&config.paths.larp_exe),
        commit: Some(commit.to_owned()).filter(|c| !c.is_empty() && c != "dev"),
        console: config.launch.console.clone(),
    }
}

// ---------------------------------------------------------------------------
// Pending files and the running session
// ---------------------------------------------------------------------------

/// What `<id>.json` in `pending/` holds until the run is summarized.
#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct Meta {
    id: String,
    started_at: u64,
    duration_seconds: u64,
    launcher_version: String,
    hardware: HardwareInfo,
    #[serde(alias = "settings")]
    start_settings: Vec<Entry>,
    /// The settings as last seen; the start ones until a change was logged.
    #[serde(default)]
    end_settings: Vec<Entry>,
    #[serde(default)]
    changes: Vec<Change>,
    /// How many of `changes` were found by each look at the settings file, so the
    /// n-th look can be matched to the n-th `# settings` mark.
    #[serde(default)]
    change_batches: Vec<usize>,
    #[serde(default)]
    build: Build,
    #[serde(default)]
    env: Vec<Entry>,
    #[serde(default)]
    mods: Vec<String>,
    #[serde(default)]
    fg: Fg,
    /// When (seconds into the run) the game's log said every queued pipeline was made.
    #[serde(default)]
    queue_made_seconds: Option<f64>,
}

/// The files of one session in `pending/`. Dropping it before the game was started
/// removes them; once a [`Recording`] owns it they stay for recovery.
pub(crate) struct Pending {
    base: PathBuf,
    id: String,
    meta: Meta,
    settings_path: Option<PathBuf>,
    lock: Option<File>,
    keep: bool,
}

fn files(dir: &Path, id: &str) -> [PathBuf; 3] {
    ["frames", "json", "lock"].map(|ext| dir.join(format!("{id}.{ext}")))
}

impl Pending {
    /// The file the game appends its frame times to.
    pub(crate) fn frames_path(&self) -> PathBuf {
        pending_dir(&self.base).join(format!("{}.frames", self.id))
    }

    fn write_meta(&self) -> Result<()> {
        let path = pending_dir(&self.base).join(format!("{}.json", self.id));
        settings::atomic_write(&path, &serde_json::to_vec(&self.meta)?)
    }

    fn remove_files(&mut self) {
        self.lock = None;
        for file in files(&pending_dir(&self.base), &self.id) {
            let _ = fs::remove_file(file);
        }
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if !self.keep {
            self.remove_files();
        }
    }
}

pub(crate) fn custom_frametimes(config: &Config) -> Option<&str> {
    config.launch.custom_env.iter()
        .find(|(key, _)| key.eq_ignore_ascii_case("LARP_FRAMETIMES"))
        .map(|(_, value)| value.as_str())
}

/// Reserves the files of a Play session. `None` when recording is off, the user
/// set `LARP_FRAMETIMES` themselves (`user_set`, from the environment) or the files
/// cannot be created: a launch never fails over its history.
pub(crate) fn begin(
    base: &Path,
    config: &Config,
    hardware: &Hardware,
    saved: &Values,
    user_set: bool,
) -> Option<Pending> {
    if !config.launch.record_performance || user_set || custom_frametimes(config).is_some() {
        return None;
    }

    let mut pending = create(
        base,
        snapshot_hardware(hardware),
        snapshot_settings(config, saved),
    )
    .ok()?;
    pending.meta.fg = snapshot_fg(saved);
    pending.meta.build = snapshot_build(config);
    pending.meta.env = user_env(
        std::env::vars_os()
            .filter_map(|(k, v)| Some((k.to_str()?.to_owned(), v.to_str()?.to_owned()))),
        &config.launch.custom_env,
        &home_dirs(),
    );
    pending.meta.mods = loaded_mods(config);
    pending.settings_path = Some(match &config.session_settings {
        Some(path) => path.clone(),
        None => settings::path(&config.paths.data_dir),
    });
    pending.write_meta().ok()?;
    Some(pending)
}

fn create(base: &Path, hardware: HardwareInfo, settings: Vec<Entry>) -> Result<Pending> {
    let dir = pending_dir(base);
    fs::create_dir_all(&dir)?;
    let known: Vec<String> = {
        let _guard = guard();
        load(&history_path(base), false)
            .ok()
            .flatten()
            .map(|h| h.sessions.into_iter().map(|s| s.id).collect())
            .unwrap_or_default()
    };
    let mut id = now_ms();
    loop {
        let name = id.to_string();
        let [frames, meta, lock] = files(&dir, &name);
        let taken = known.contains(&name) || frames.exists() || meta.exists() || lock.exists();
        if !taken {
            // The game appends to this file; creating it now reserves the name.
            File::create_new(&frames)?;
            let lock_file = File::options().create_new(true).write(true).open(&lock)?;
            lock_file
                .try_lock()
                .map_err(|e| anyhow::anyhow!("Locking the session: {e}"))?;
            let pending = Pending {
                base: base.to_owned(),
                id: name.clone(),
                meta: Meta {
                    id: name,
                    started_at: (id / 1000) as u64,
                    duration_seconds: 0,
                    launcher_version: env!("CARGO_PKG_VERSION").to_owned(),
                    hardware,
                    end_settings: settings.clone(),
                    start_settings: settings,
                    changes: Vec::new(),
                    change_batches: Vec::new(),
                    build: Build::default(),
                    env: Vec::new(),
                    mods: Vec::new(),
                    fg: Fg::default(),
                    queue_made_seconds: None,
                },
                settings_path: None,
                lock: Some(lock_file),
                keep: false,
            };
            pending.write_meta()?;
            return Ok(pending);
        }
        id += 1;
    }
}

/// Puts the changes found by each look at the settings file on the frame timeline,
/// where the game marked them: the n-th look takes the position of the n-th
/// `# settings` mark. Looks without a mark keep their wall-clock time.
fn align_changes(changes: &mut [Change], batches: &[usize], marks: &[f64]) {
    let mut from = 0;
    for (look, &end) in batches.iter().enumerate() {
        let end = end.clamp(from, changes.len());
        if let Some(&at) = marks.get(look) {
            for change in &mut changes[from..end] {
                change.at_seconds = at;
            }
        }
        from = end;
    }
}

/// Whether the game was still making pipelines once the world was up. The log only
/// says when the startup queue was empty; without that line, or without a world-up
/// mark to compare it with, it is unknown.
fn pipelines_compiling(meta: &Meta, parsed: &Parsed, duration_seconds: u64) -> Option<bool> {
    let made = meta.queue_made_seconds?;
    let world_up = parsed.world_up_seconds?;
    // The frame timeline ends with the run: world-up was this long before the end.
    let world_up_in_run = duration_seconds as f64 - (parsed.total_seconds - world_up);
    Some(made > world_up_in_run)
}

/// Builds the stored session from a run's frame times.
fn build_session(
    meta: Meta,
    parsed: Parsed,
    duration_seconds: u64,
    outcome: Outcome,
    exit_code: Option<i32>,
) -> Session {
    let pipelines = pipelines_compiling(&meta, &parsed, duration_seconds);
    let mut changes = meta.changes;
    align_changes(&mut changes, &meta.change_batches, &parsed.settings_marks);
    let end_settings = if meta.end_settings.is_empty() {
        meta.start_settings.clone()
    } else {
        meta.end_settings
    };
    Session {
        id: meta.id,
        name: None,
        started_at: meta.started_at,
        duration_seconds,
        outcome,
        exit_code,
        launcher_version: meta.launcher_version,
        hardware: meta.hardware,
        start_settings: meta.start_settings,
        end_settings,
        changed_during_run: parsed.segments.len() > 1 || !changes.is_empty(),
        changes,
        segments: parsed.segments,
        build: meta.build,
        env: meta.env,
        mods: meta.mods,
        pipelines_compiling: pipelines,
        fg: meta.fg,
        series_segment_index: parsed
            .headline
            .stats
            .as_ref()
            .map_or(0, |s| s.segment_index),
        series_bounds: parsed.headline.bounds,
        exclusions: Vec::new(),
        editable: false,
        stats: parsed.headline.stats,
        series: parsed.headline.series,
        series_step_seconds: parsed.headline.step,
    }
}

fn keep(session: &Session) -> bool {
    session.duration_seconds >= MIN_SECONDS || session.outcome == Outcome::Crashed
}

/// Appends a session, enforcing the retention cap. `recover` lets damaged data be
/// quarantined (the runner only).
#[cfg(test)]
fn append(base: &Path, session: Session, recover: bool) -> Result<()> {
    let _guard = guard();
    append_locked(base, session, recover)
}

fn append_recorded(base: &Path, session: Session, source: &Path, recover: bool) -> Result<()> {
    let _guard = guard();
    if let Err(error) = retain_capture(base, &session.id, source) {
        eprintln!(
            "Benchmark {} cannot be edited because frame retention failed: {error:#}",
            session.id
        );
    }
    append_locked(base, session, recover)
}

fn append_locked(base: &Path, session: Session, recover: bool) -> Result<()> {
    let path = history_path(base);
    let Some(mut history) = load(&path, recover)? else {
        bail!("Unsupported performance history file");
    };
    history.sessions.retain(|s| s.id != session.id);
    history.sessions.push(session);
    // A recovered session may be older than ones already stored: keep start order.
    history.sessions.sort_by_key(|s| s.started_at);
    if history.sessions.len() > MAX_SESSIONS {
        let excess = history.sessions.len() - MAX_SESSIONS;
        history.sessions.drain(..excess);
    }
    history.save(&path)?;
    prune_saved_captures(base, &history.sessions);
    Ok(())
}

fn capture_path(base: &Path, id: &str) -> Result<PathBuf> {
    ensure!(
        !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()),
        "Invalid session id"
    );
    Ok(base.join(DIR).join("captures").join(format!("{id}.frames")))
}

fn retain_capture(base: &Path, id: &str, source: &Path) -> Result<()> {
    let path = capture_path(base, id)?;
    fs::create_dir_all(path.parent().context("Missing capture directory")?)?;
    let file = File::open(source).context("Cannot retain benchmark frame times")?;
    let mut bytes = Vec::new();
    file.take(MAX_FRAMES_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= MAX_FRAMES_BYTES,
        "Benchmark frame capture is too large to retain"
    );
    settings::atomic_write(&path, &bytes)
}

fn remove_capture(base: &Path, id: &str) -> Result<()> {
    let path = capture_path(base, id)?;
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn prune_saved_captures(base: &Path, sessions: &[Session]) {
    if let Err(error) = prune_captures(base, sessions) {
        eprintln!("Performance history saved, but capture cleanup failed: {error:#}");
    }
}

fn prune_captures(base: &Path, sessions: &[Session]) -> Result<()> {
    let entries = match fs::read_dir(base.join(DIR).join("captures")) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    for entry in entries {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "frames")
            && let Some(id) = path.file_stem().and_then(|s| s.to_str())
            && !id.is_empty()
            && id.bytes().all(|b| b.is_ascii_digit())
            && !sessions.iter().any(|s| s.id == id)
        {
            remove_capture(base, id)?;
        }
    }
    let mut captures = Vec::new();
    for session in sessions {
        let path = capture_path(base, &session.id)?;
        match fs::metadata(&path) {
            Ok(meta) => captures.push((session, meta.len())),
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    captures.sort_by_key(|(session, _)| session.started_at);
    let mut bytes: u64 = captures.iter().map(|(_, size)| size).sum();
    for (session, size) in captures {
        if bytes <= MAX_ARCHIVE_BYTES {
            break;
        }
        eprintln!(
            "Benchmark capture {} expired at the 256 MiB storage limit; its summary is kept",
            session.id
        );
        remove_capture(base, &session.id)?;
        bytes -= size;
    }
    Ok(())
}

/// Summarizes a pending session into the history and removes its raw file. Returns
/// whether the history changed.
fn finish(
    pending: &mut Pending,
    duration_seconds: u64,
    outcome: Outcome,
    exit_code: Option<i32>,
    recover: bool,
) -> Result<bool> {
    let parsed = read_parsed(&pending.frames_path());
    let mut meta = pending.meta.clone();
    meta.duration_seconds = duration_seconds;
    let session = build_session(meta, parsed, duration_seconds, outcome, exit_code);
    if !keep(&session) {
        pending.remove_files();
        return Ok(false);
    }
    append_recorded(&pending.base, session, &pending.frames_path(), recover)?;
    pending.remove_files();
    Ok(true)
}

/// Watches the settings file the game and the launcher share, for changes made while
/// the game runs (the in-game F10 overlay). Driven by the runner's poll loop: no thread.
struct Watch {
    path: PathBuf,
    /// The settings-file keys of the snapshot; only these are tracked.
    keys: Vec<String>,
    known: Values,
    /// The modification time whose content is already compared.
    applied: Option<SystemTime>,
    /// A newer modification time and when it was first seen: it must be seen twice,
    /// a poll apart, before the file is read (a write in progress is not read).
    seen: Option<(SystemTime, Duration)>,
    next: Duration,
}

fn modified(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok()?.modified().ok()
}

impl Watch {
    fn new(path: PathBuf, start: &[Entry]) -> Self {
        let keys: Vec<String> = start
            .iter()
            .filter(|e| !e.key.starts_with("launch."))
            .map(|e| e.key.clone())
            .collect();
        let known = start
            .iter()
            .filter(|e| keys.contains(&e.key))
            .map(|e| (e.key.clone(), e.value.clone()))
            .collect();
        Self {
            applied: modified(&path),
            path,
            keys,
            known,
            seen: None,
            next: WATCH_EVERY,
        }
    }

    /// Reads the file and returns what differs from the last known state, or `None`
    /// when it cannot be read as a whole (missing, empty, half written): try again.
    fn diff(&mut self, at: Duration) -> Option<Vec<Change>> {
        let text = settings::read_optional(&self.path).ok()?;
        if text.trim().is_empty() {
            return None;
        }
        let now = settings::parse(&text);
        let at_seconds = round(at.as_secs_f64(), 1);
        let mut found = Vec::new();
        for key in &self.keys {
            let to = now
                .get(key)
                .cloned()
                .unwrap_or_else(|| settings::DEFAULT.into());
            let from = self
                .known
                .get(key)
                .cloned()
                .unwrap_or_else(|| settings::DEFAULT.into());
            if from != to {
                found.push(Change {
                    at_seconds,
                    key: key.clone(),
                    from,
                    to: to.clone(),
                });
            }
            self.known.insert(key.clone(), to);
        }
        Some(found)
    }

    /// About once a second: whether the file changed and what in it.
    fn tick(&mut self, elapsed: Duration) -> Vec<Change> {
        if elapsed < self.next {
            return Vec::new();
        }
        self.next = elapsed + WATCH_EVERY;
        let Some(mtime) = modified(&self.path) else {
            return Vec::new();
        };
        if self.applied == Some(mtime) {
            self.seen = None;
            return Vec::new();
        }
        match self.seen {
            Some((seen, first)) if seen == mtime => match self.diff(first) {
                Some(found) => {
                    self.applied = Some(mtime);
                    self.seen = None;
                    found
                }
                None => Vec::new(),
            },
            _ => {
                self.seen = Some((mtime, elapsed));
                Vec::new()
            }
        }
    }

    /// The last look, when the game has exited: whatever is not logged yet.
    fn last(&mut self, elapsed: Duration) -> Vec<Change> {
        self.diff(elapsed).unwrap_or_default()
    }
}

/// The start snapshot with the settings-file values as last known.
fn end_entries(start: &[Entry], known: &Values) -> Vec<Entry> {
    start
        .iter()
        .map(|entry| Entry {
            key: entry.key.clone(),
            value: known
                .get(&entry.key)
                .filter(|_| !entry.key.starts_with("launch."))
                .unwrap_or(&entry.value)
                .clone(),
        })
        .collect()
}

/// The running session of a Play launch, driven from the runner's poll loop with the
/// same clock as playtime: wrapper setup and sleep are excluded.
pub(crate) struct Recording {
    pending: Pending,
    watch: Option<Watch>,
    last: Option<Instant>,
    started: bool,
    elapsed: Duration,
    next_save: u64,
}

impl Recording {
    pub(crate) fn start(mut pending: Pending, wrapped: bool, now: Instant) -> Self {
        // From here on the files outlive this value, for recovery.
        pending.keep = true;
        let watch = pending
            .settings_path
            .clone()
            .map(|path| Watch::new(path, &pending.meta.start_settings));
        Self {
            pending,
            watch,
            last: (!wrapped).then_some(now),
            started: !wrapped,
            elapsed: Duration::ZERO,
            next_save: 60,
        }
    }

    pub(crate) fn guest_started(&mut self, now: Instant) {
        self.last = Some(now);
        self.started = true;
    }

    /// A line of the game's output, lower case. Only the one that says the startup
    /// pipeline queue is empty matters.
    pub(crate) fn log_line(&mut self, lower: &str) {
        if self.pending.meta.queue_made_seconds.is_none()
            && lower.contains("pipelines: every queued one is made")
        {
            self.pending.meta.queue_made_seconds = Some(round(self.elapsed.as_secs_f64(), 1));
            let _ = self.pending.write_meta();
        }
    }

    /// Records what a look at the settings file found, and saves it for recovery.
    fn log_changes(&mut self, found: Vec<Change>) {
        if found.is_empty() {
            return;
        }
        let meta = &mut self.pending.meta;
        meta.changes.extend(found);
        meta.change_batches.push(meta.changes.len());
        if let Some(watch) = &self.watch {
            meta.end_settings = end_entries(&meta.start_settings, &watch.known);
        }
        let _ = self.pending.write_meta();
    }

    /// Call on every poll. Returns true when the history changed (the session was
    /// summarized on the final poll).
    pub(crate) fn observe(
        &mut self,
        now: Instant,
        polled: &Result<Option<ExitStatus>>,
        cancelled: bool,
    ) -> bool {
        let finished = !matches!(polled, Ok(None));
        if let Some(previous) = self.last {
            self.last = (!finished).then_some(now);
            let step = now.saturating_duration_since(previous);
            if step <= Duration::from_secs(30) {
                self.elapsed += step;
            }
        }
        let seconds = self.elapsed.as_secs();
        if !finished {
            if self.started
                && let Some(watch) = &mut self.watch
            {
                let found = watch.tick(self.elapsed);
                self.log_changes(found);
            }
            if seconds >= self.next_save {
                self.next_save = seconds + 60;
                self.pending.meta.duration_seconds = seconds;
                let _ = self.pending.write_meta();
            }
            return false;
        }
        let Some((outcome, code)) = outcome_of(cancelled, polled) else {
            return false;
        };
        if !self.started {
            // The Linux runner never reached the guest: nothing was played.
            self.pending.remove_files();
            return false;
        }
        if let Some(watch) = &mut self.watch {
            let found = watch.last(self.elapsed);
            self.log_changes(found);
        }
        match finish(&mut self.pending, seconds, outcome, code, true) {
            Ok(changed) => changed,
            Err(error) => {
                eprintln!("Cannot save benchmark {}: {error:#}", self.pending.id);
                false
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Recovery of sessions whose launcher died
// ---------------------------------------------------------------------------

/// Whether a process (the game) still has the frame file open. Windows only: it is
/// the one place a share-nothing open fails for that reason; elsewhere the age check stands.
fn held_open(path: &Path) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // ERROR_SHARING_VIOLATION
        matches!(
            File::options().read(true).share_mode(0).open(path),
            Err(error) if error.raw_os_error() == Some(32)
        )
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

fn age(path: &Path) -> Option<Duration> {
    fs::metadata(path).ok()?.modified().ok()?.elapsed().ok()
}

/// Summarizes pending sessions nobody supervises any more as `interrupted`. A file
/// whose lock a live launcher holds, or that was written to a moment ago (a game that
/// outlived its launcher), is left for a later start. Returns whether the history changed.
pub(crate) fn recover(base: &Path) -> bool {
    let dir = pending_dir(base);
    let Ok(entries) = fs::read_dir(&dir) else {
        return false;
    };
    let mut changed = false;
    let mut ids: Vec<String> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            let id = stem.to_owned();
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    for id in ids {
        let [frames, meta_path, lock_path] = files(&dir, &id);
        let newest = [&frames, &meta_path, &lock_path]
            .iter()
            .filter_map(|p| age(p))
            .min();
        // Never remove what a live launcher holds.
        let lock = match File::options().write(true).open(&lock_path) {
            Ok(file) => match file.try_lock() {
                Ok(()) => Some(file),
                Err(TryLockError::WouldBlock) => continue,
                Err(TryLockError::Error(_)) => continue,
            },
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(_) => continue,
        };
        if newest.is_some_and(|age| age < LIVE_WINDOW) || held_open(&frames) {
            continue;
        }
        let meta = File::open(&meta_path).ok().and_then(|file| {
            let mut bytes = Vec::new();
            file.take(MAX_META_BYTES + 1).read_to_end(&mut bytes).ok()?;
            serde_json::from_slice::<Meta>(&bytes).ok()
        });
        let remove = |lock: Option<File>| {
            drop(lock);
            for file in [&frames, &meta_path, &lock_path] {
                let _ = fs::remove_file(file);
            }
        };
        let Some(meta) = meta else {
            // Raw data without its snapshot cannot be shown; keep it a while, then drop it.
            if newest.is_none_or(|age| age > STALE) {
                remove(lock);
            }
            continue;
        };
        let parsed = read_parsed(&frames);
        let duration = meta.duration_seconds.max(parsed.total_seconds as u64);
        let session = build_session(meta, parsed, duration, Outcome::Interrupted, None);
        if !keep(&session) {
            remove(lock);
            continue;
        }
        match append_recorded(base, session, &frames, false) {
            Ok(()) => {
                changed = true;
                remove(lock);
            }
            Err(error) => {
                eprintln!("Cannot recover benchmark {id}: {error:#}");
                if newest.is_none_or(|age| age > STALE) {
                    remove(lock);
                }
            }
        }
    }
    changed
}

/// Recovery off the UI thread, then `perf-changed` when it found anything.
pub(crate) fn recover_in_background(app: &AppHandle, base: PathBuf) {
    let app = app.clone();
    std::thread::spawn(move || {
        if recover(&base) {
            let _ = app.emit("perf-changed", ());
        }
    });
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

fn list_in(base: &Path) -> Vec<Session> {
    let _guard = guard();
    let mut sessions = load(&history_path(base), false)
        .ok()
        .flatten()
        .map(|h| h.sessions)
        .unwrap_or_default();
    sessions.reverse();
    for session in &mut sessions {
        session.editable = session.series_bounds.len() == session.series.len() + 1
            && capture_path(base, &session.id).is_ok_and(|p| p.is_file());
    }
    sessions
}

fn edit(base: &Path, change: impl FnOnce(&mut Vec<Session>) -> Result<bool>) -> Result<bool> {
    let _guard = guard();
    let path = history_path(base);
    let Some(mut history) = load(&path, false)? else {
        bail!("Unsupported performance history file");
    };
    let changed = change(&mut history.sessions)?;
    if changed {
        history.save(&path)?;
        prune_saved_captures(base, &history.sessions);
    } else {
        prune_captures(base, &history.sessions)?;
    }
    Ok(changed)
}

fn rename_in(base: &Path, id: &str, name: Option<String>) -> Result<bool> {
    let name = name
        .map(|n| {
            n.trim()
                .chars()
                .take(MAX_NAME_CHARS)
                .collect::<String>()
                .trim()
                .to_owned()
        })
        .filter(|n| !n.is_empty());
    edit(base, |sessions| {
        let session = sessions
            .iter_mut()
            .find(|s| s.id == id)
            .context("Session not found")?;
        let changed = session.name != name;
        session.name = name;
        Ok(changed)
    })
}

fn delete_in(base: &Path, ids: &[String]) -> Result<bool> {
    edit(base, |sessions| {
        let before = sessions.len();
        sessions.retain(|s| !ids.contains(&s.id));
        Ok(sessions.len() != before)
    })
}

fn clear_in(base: &Path, recover: bool) -> Result<bool> {
    let _guard = guard();
    let path = history_path(base);
    let Some(history) = load(&path, recover)? else {
        bail!("Unsupported performance history file");
    };
    if history.sessions.is_empty() && path.exists() {
        prune_captures(base, &[])?;
        return Ok(false);
    }
    History::empty().save(&path)?;
    prune_saved_captures(base, &[]);
    Ok(true)
}

fn exclude_in(base: &Path, id: &str, ranges: Vec<Exclusion>) -> Result<bool> {
    ensure!(
        ranges.len() <= 100,
        "At most 100 excluded ranges are allowed"
    );
    edit_frame_ranges(base, id, |_| Ok(ranges))
}

fn include_in(base: &Path, id: &str, selection: Exclusion) -> Result<bool> {
    edit_frame_ranges(base, id, |original| {
        let duration = *original
            .counted_seconds
            .get(selection.segment_index as usize)
            .filter(|&&duration| duration > 0.0)
            .context("Segment has no editable frame data")?;
        ensure!(
            selection.start_seconds.is_finite()
                && selection.end_seconds.is_finite()
                && selection.start_seconds >= 0.0
                && selection.start_seconds < selection.end_seconds
                && selection.end_seconds <= duration,
            "Included range must have finite ordered times within the original measured time"
        );
        let mut ranges = Vec::new();
        for (index, &end) in original.counted_seconds.iter().enumerate() {
            if end <= 0.0 {
                continue;
            }
            let index = index as u32;
            if index != selection.segment_index {
                ranges.push(Exclusion {
                    segment_index: index,
                    start_seconds: 0.0,
                    end_seconds: end,
                    reason: ExclusionReason::IncludedRange,
                });
            } else {
                if selection.start_seconds > 0.0 {
                    ranges.push(Exclusion {
                        segment_index: index,
                        start_seconds: 0.0,
                        end_seconds: selection.start_seconds,
                        reason: ExclusionReason::IncludedRange,
                    });
                }
                if selection.end_seconds < end {
                    ranges.push(Exclusion {
                        segment_index: index,
                        start_seconds: selection.end_seconds,
                        end_seconds: end,
                        reason: ExclusionReason::IncludedRange,
                    });
                }
            }
        }
        Ok(ranges)
    })
}

fn edit_frame_ranges(
    base: &Path,
    id: &str,
    ranges: impl FnOnce(&Parsed) -> Result<Vec<Exclusion>>,
) -> Result<bool> {
    edit(base, |sessions| {
        let session = sessions
            .iter_mut()
            .find(|s| s.id == id)
            .context("Session not found")?;
        let mut file = File::open(capture_path(base, id)?)
            .context("Original frame times are unavailable; this session cannot be edited")?;
        ensure!(
            file.metadata()?.len() <= MAX_FRAMES_BYTES,
            "Benchmark frame capture is too large"
        );
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let original = parse_file(bytes.as_slice());
        let mut ranges = ranges(&original)?;
        for range in &ranges {
            ensure!(
                range.start_seconds.is_finite()
                    && range.end_seconds.is_finite()
                    && range.start_seconds >= 0.0
                    && range.start_seconds < range.end_seconds,
                "Excluded range must have finite times with start before end"
            );
            let duration = original
                .counted_seconds
                .get(range.segment_index as usize)
                .filter(|&&duration| duration > 0.0)
                .context("Segment has no editable frame data")?;
            ensure!(
                range.end_seconds <= duration + 0.1,
                "Excluded range extends beyond the original measured time"
            );
        }
        ranges.sort_by(|a, b| {
            a.segment_index
                .cmp(&b.segment_index)
                .then_with(|| a.start_seconds.total_cmp(&b.start_seconds))
        });
        let mut merged: Vec<Exclusion> = Vec::new();
        for range in ranges {
            if let Some(last) = merged.last_mut()
                && last.segment_index == range.segment_index
                && range.start_seconds <= last.end_seconds
            {
                last.end_seconds = last.end_seconds.max(range.end_seconds);
            } else {
                merged.push(range);
            }
        }
        let parsed = parse_excluded(bytes.as_slice(), &merged);
        session.segments = parsed.segments;
        session.stats = parsed.headline.stats;
        session.exclusions = merged;
        Ok(true)
    })
}

fn changed(app: &AppHandle, result: Result<bool>) -> Reply<()> {
    reply(result.map(|changed| {
        if changed {
            let _ = app.emit("perf-changed", ());
        }
    }))
}

#[tauri::command]
pub(crate) async fn perf_list(state: State<'_, Launcher>) -> Reply<Vec<Session>> {
    Ok(list_in(&state.base))
}

#[tauri::command]
pub(crate) async fn perf_rename(
    app: AppHandle,
    state: State<'_, Launcher>,
    id: String,
    name: Option<String>,
) -> Reply<()> {
    changed(&app, rename_in(&state.base, &id, name))
}

#[tauri::command]
pub(crate) async fn perf_include(
    app: AppHandle,
    state: State<'_, Launcher>,
    id: String,
    selection: Exclusion,
) -> Reply<()> {
    let base = state.base.clone();
    let result =
        tauri::async_runtime::spawn_blocking(move || include_in(&base, &id, selection)).await;
    changed(
        &app,
        result
            .map_err(anyhow::Error::from)
            .and_then(|result| result),
    )
}

#[tauri::command]
pub(crate) async fn perf_exclude(
    app: AppHandle,
    state: State<'_, Launcher>,
    id: String,
    exclusions: Vec<Exclusion>,
) -> Reply<()> {
    let base = state.base.clone();
    let result =
        tauri::async_runtime::spawn_blocking(move || exclude_in(&base, &id, exclusions)).await;
    changed(
        &app,
        result
            .map_err(anyhow::Error::from)
            .and_then(|result| result),
    )
}

#[tauri::command]
pub(crate) async fn perf_delete(
    app: AppHandle,
    state: State<'_, Launcher>,
    ids: Vec<String>,
) -> Reply<()> {
    changed(&app, delete_in(&state.base, &ids))
}

#[tauri::command]
pub(crate) async fn perf_clear(app: AppHandle, state: State<'_, Launcher>) -> Reply<()> {
    // Damaged data is only quarantined while no run can be finishing.
    let idle = !state.runner.busy();
    changed(&app, clear_in(&state.base, idle))
}

#[tauri::command]
pub(crate) async fn perf_export(
    state: State<'_, Launcher>,
    path: String,
    ids: Vec<String>,
    format: String,
) -> Reply<()> {
    reply(export_in(&state.base, Path::new(&path), &ids, &format))
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

/// `YYYY-MM-DDTHH:MM:SSZ` for a unix time in seconds.
fn iso8601(secs: u64) -> String {
    let (days, rest) = ((secs / 86400) as i64, secs % 86400);
    // Civil from days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

fn csv_cell(text: &str) -> String {
    let mut cell = text.to_owned();
    // A spreadsheet would run a cell that starts like a formula; a plain number is no formula.
    if cell.starts_with(['=', '+', '-', '@', '\t', '\r']) && cell.parse::<f64>().is_err() {
        cell.insert(0, '\'');
    }
    if cell.contains([',', '"', '\r', '\n']) {
        cell = format!("\"{}\"", cell.replace('"', "\"\""));
    }
    cell
}

fn number(value: Option<f64>) -> String {
    value.map(|v| v.to_string()).unwrap_or_default()
}

fn count<T: ToString>(value: Option<T>) -> String {
    value.map(|v| v.to_string()).unwrap_or_default()
}

/// The columns of the one-row-per-run CSV, in order, before the `start.<key>` and
/// `end.<key>` columns. Each is described in the JSON export's `readme.csvColumns`;
/// the CSV itself is a header row and data rows only, so it stays machine readable.
const CSV_COLUMNS: &[&str] = &[
    "id",
    "startedAt",
    "durationSeconds",
    "outcome",
    "exitCode",
    "changedDuringRun",
    "changeCount",
    "segmentCount",
    "segmentIndex",
    "frames",
    "measuredSeconds",
    "pausedSeconds",
    "excludedSeconds",
    "exclusionCount",
    "avgFps",
    "peakFps",
    "minFps",
    "low1Fps",
    "low01Fps",
    "low1PercentileFps",
    "low01PercentileFps",
    "displayedFps",
    "frameTimeMedianMs",
    "frameTimeP99Ms",
    "longestFrameMs",
    "stutters",
    "fgBackend",
    "fgMultiplier",
    "gpu",
    "driver",
    "cpu",
    "ramGb",
    "vramGb",
    "os",
    "displayResolution",
    "launcher",
    "larp",
    "commit",
    "console",
    "pipelinesCompiling",
    "name",
];

fn outcome_name(outcome: Outcome) -> String {
    serde_json::to_value(outcome)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default()
}

/// The values of [`CSV_COLUMNS`] for one run.
fn csv_cells(session: &Session) -> Vec<String> {
    let stats = session.stats.as_ref();
    let hardware = &session.hardware;
    vec![
        session.id.clone(),
        iso8601(session.started_at),
        session.duration_seconds.to_string(),
        outcome_name(session.outcome),
        count(session.exit_code),
        session.changed_during_run.to_string(),
        session.changes.len().to_string(),
        session.segments.len().to_string(),
        count(stats.map(|s| s.segment_index)),
        count(stats.map(|s| s.frames)),
        number(stats.map(|s| s.measured_seconds)),
        number(stats.map(|s| s.paused_seconds)),
        number(stats.map(|s| s.excluded_seconds)),
        session.exclusions.len().to_string(),
        number(stats.map(|s| s.avg_fps)),
        number(stats.map(|s| s.peak_fps)),
        number(stats.map(|s| s.min_fps)),
        number(stats.and_then(|s| s.low1_fps)),
        number(stats.and_then(|s| s.low01_fps)),
        number(stats.map(|s| s.low1_percentile_fps)),
        number(stats.map(|s| s.low01_percentile_fps)),
        number(stats.and_then(|s| s.displayed_fps)),
        number(stats.map(|s| s.frame_time_median_ms)),
        number(stats.map(|s| s.frame_time_p99_ms)),
        number(stats.map(|s| s.longest_frame_ms)),
        count(stats.map(|s| s.stutters)),
        session.fg.backend.clone().unwrap_or_default(),
        count(session.fg.multiplier),
        hardware.gpu.clone().unwrap_or_default(),
        hardware.driver.clone().unwrap_or_default(),
        hardware.cpu.clone().unwrap_or_default(),
        number(hardware.ram_gb),
        number(hardware.vram_gb),
        hardware.os.clone().unwrap_or_default(),
        hardware.display_resolution.clone().unwrap_or_default(),
        session.build.launcher.clone(),
        session.build.larp.clone().unwrap_or_default(),
        session.build.commit.clone().unwrap_or_default(),
        session.build.console.clone(),
        count(session.pipelines_compiling),
        session.name.clone().unwrap_or_default(),
    ]
}

/// A setting key seen in the exported runs, sorted.
fn setting_keys<'a>(entries: impl Iterator<Item = &'a Entry>) -> Vec<&'a str> {
    let mut keys: Vec<&str> = Vec::new();
    for entry in entries {
        if !keys.contains(&entry.key.as_str()) {
            keys.push(&entry.key);
        }
    }
    keys.sort_unstable();
    keys
}

fn csv_line(cells: &[String]) -> String {
    let cells: Vec<String> = cells.iter().map(|c| csv_cell(c)).collect();
    let mut line = cells.join(",");
    line.push_str("\r\n");
    line
}

/// One row per run, wide: [`CSV_COLUMNS`], then `start.<key>` and `end.<key>` for
/// every setting key in the exported runs (empty where a run has none).
fn to_csv(sessions: &[Session]) -> String {
    let start = setting_keys(sessions.iter().flat_map(|s| &s.start_settings));
    let end = setting_keys(sessions.iter().flat_map(|s| &s.end_settings));
    let mut header: Vec<String> = CSV_COLUMNS.iter().map(|c| (*c).to_owned()).collect();
    header.extend(start.iter().map(|k| format!("start.{k}")));
    header.extend(end.iter().map(|k| format!("end.{k}")));
    let mut text = csv_line(&header);
    for session in sessions {
        let mut cells = csv_cells(session);
        let value = |entries: &[Entry], key: &str| {
            entries
                .iter()
                .find(|e| e.key == key)
                .map(|e| e.value.clone())
                .unwrap_or_default()
        };
        cells.extend(start.iter().map(|k| value(&session.start_settings, k)));
        cells.extend(end.iter().map(|k| value(&session.end_settings, k)));
        text.push_str(&csv_line(&cells));
    }
    text
}

const CHANGES_COLUMNS: &[&str] = &["runId", "startedAt", "atSeconds", "key", "from", "to"];

/// One row per setting change that happened while a game ran.
fn to_changes_csv(sessions: &[Session]) -> String {
    let header: Vec<String> = CHANGES_COLUMNS.iter().map(|c| (*c).to_owned()).collect();
    let mut text = csv_line(&header);
    for session in sessions {
        for change in &session.changes {
            text.push_str(&csv_line(&[
                session.id.clone(),
                iso8601(session.started_at),
                change.at_seconds.to_string(),
                change.key.clone(),
                change.from.clone(),
                change.to.clone(),
            ]));
        }
    }
    text
}

/// What each field of an exported session means, by its path (`[]` is an array
/// item). The test `the_readme_defines_every_exported_field` keeps it complete.
#[rustfmt::skip]
const FIELD_DOCS: &[(&str, &str)] = &[
    ("id", "Unique id of the run (its start time in milliseconds)."),
    ("name", "A label the user gave the run, or null."),
    ("startedAt", "When the run started, Unix time in seconds (UTC)."),
    ("durationSeconds", "Seconds the game ran, from launch to exit. Includes loading and pauses. Computer sleep is not counted."),
    ("outcome", "How the run ended: exited, stopped, crashed or interrupted (see readme.outcomes)."),
    ("exitCode", "The game's exit code, or null when unknown (interrupted runs, failed waits)."),
    ("launcherVersion", "Version of the launcher that recorded the run."),
    ("hardware", "The computer the run was recorded on."),
    ("hardware.gpu", "Graphics card name."),
    ("hardware.driver", "Graphics driver version."),
    ("hardware.cpu", "Processor name."),
    ("hardware.ramGb", "Installed memory in GiB."),
    ("hardware.vramGb", "Graphics memory in GiB."),
    ("hardware.os", "Operating system."),
    ("hardware.displayResolution", "Resolution of the primary display, WxH."),
    ("startSettings", "Game and launcher settings at launch: a list of key/value pairs. Values are the text the settings file holds, on/off for launch switches, and 'default' where the setting was not set."),
    ("startSettings[].key", "Setting name. Keys starting with 'launch.' are launcher options; the others are in-game settings."),
    ("startSettings[].value", "Setting value."),
    ("endSettings", "The same keys read again when the game exited. Differs from startSettings only where in-game settings changed during the run (launch.* keys cannot change while it runs)."),
    ("endSettings[].key", "Setting name."),
    ("endSettings[].value", "Setting value at exit."),
    ("changes", "Every in-game setting change seen during the run, in order. Empty when none."),
    ("changes[].atSeconds", "When the change happened, in seconds. With the game's marks it is the position on the frame timeline (the same axis as segments[].startSeconds, counted from the game's first frame, loading included); otherwise seconds since the launcher started supervising the game, which runs a little ahead."),
    ("changes[].key", "The setting that changed (an in-game setting from startSettings)."),
    ("changes[].from", "Value before the change."),
    ("changes[].to", "Value after the change."),
    ("changedDuringRun", "true when settings changed during the run (more than one segment or a non-empty changes list). Such a run mixes configurations: compare its segments, not the run as a whole."),
    ("segments", "The run split at each in-game settings change. A run without changes has one segment. Without the game's marks (older builds) there is one segment."),
    ("segments[].index", "Position of the segment, from 0."),
    ("segments[].startSeconds", "Start on the frame timeline in seconds: world-up for the first segment, the change for the others."),
    ("segments[].endSeconds", "End on the frame timeline in seconds: the next change, or the end of the recording."),
    ("segments[].reason", "'start' for the first segment, 'settings-change' for each one a change opened."),
    ("segments[].stats", "Statistics of the segment with the same fields as 'stats', or null when it had fewer than 60 counted frames."),
    ("build", "The software the run used."),
    ("build.launcher", "Launcher version."),
    ("build.larp", "Build id of the game runtime (larp.exe), or null when unknown."),
    ("build.commit", "Source commit the launcher was built from, or null for development builds."),
    ("build.console", "Console profile the game ran as: series-x, series-s or ps5-pro."),
    ("env", "LARP_* environment variables the user set (from the launcher's environment or its custom variables). No other variable is recorded."),
    ("env[].key", "Variable name."),
    ("env[].value", "Value, cut to 200 characters, with the user's home folder replaced by ~."),
    ("mods", "Names (no paths) of the mods the game loaded."),
    ("pipelinesCompiling", "true when the game's log showed shader pipelines still being made after the world was up, false when it did not, null when unknown (needs the game's log line and its world-up mark)."),
    ("fg", "Frame generation of the run, as set at launch."),
    ("fg.backend", "Frame generator at launch (dlss, fsr, xess or mvfg), or null when frame generation was off or not set."),
    ("fg.multiplier", "Frame generation multiplier at launch: 1 when off, 2 for 2x and so on, null when the setting was left on its default."),
    ("stats", "Headline statistics: those of the run's longest segment (see stats.segmentIndex), or null when no segment had 60 counted frames. All of them are about GAME frames, before frame generation."),
    ("stats.segmentIndex", "Which segment these are the statistics of."),
    ("stats.frames", "Game frames counted (pauses and loading are not counted)."),
    ("stats.measuredSeconds", "Seconds of the counted frames."),
    ("stats.pausedSeconds", "Seconds left out as pauses in this segment: the game without focus (alt-tab), and any single frame of 5 seconds or more."),
    ("stats.excludedSeconds", "Seconds of frames ignored by manual timeline filtering, including frames outside a selected included range; separate from automatically detected paused time."),
    ("stats.avgFps", "Average Game FPS: counted frames divided by their time."),
    ("stats.peakFps", "Highest Game FPS of any full second."),
    ("stats.minFps", "Lowest Game FPS of any full second."),
    ("stats.low1Fps", "1% low as the mean of the slowest 1% of frames, as FPS, or null until the segment has 100 frames. This is the F9 overlay's definition."),
    ("stats.low01Fps", "0.1% low as the mean of the slowest 0.1% of frames, as FPS, or null until the segment has 1000 frames."),
    ("stats.low1PercentileFps", "FPS of the 99th percentile frame time: 99% of frames were at least this fast. This is how CapFrameX and scripts/test-route.ps1 report 1% lows."),
    ("stats.low01PercentileFps", "FPS of the 99.9th percentile frame time."),
    ("stats.displayedFps", "Pictures shown per second, frame generation included, from the game's present count; null when the game did not report it."),
    ("stats.frameTimeMedianMs", "Median frame time in milliseconds."),
    ("stats.frameTimeP99Ms", "99th percentile frame time in milliseconds."),
    ("stats.longestFrameMs", "Slowest counted frame in milliseconds."),
    ("stats.stutters", "Frames slower than twice the median and 25 ms."),
    ("series", "Original unedited Game FPS over seriesSegmentIndex, at most 120 values. Excluded portions stay visible as context; stats are recalculated from retained frame times."),
    ("seriesStepSeconds", "Seconds of counted time each value of 'series' covers."),
    ("seriesBounds", "Original counted-time bucket boundaries in seconds, one more boundary than series values. Empty in older records."),
    ("seriesSegmentIndex", "Segment represented by the original chart; it can differ from the edited headline segment."),
    ("exclusions", "Ignored ranges on each segment's original counted-time axis. Selecting a range to include stores its complement and ignores every other settings segment. Whole frames intersecting ignored ranges are removed from statistics."),
    ("exclusions[].segmentIndex", "Segment to which the exclusion applies."),
    ("exclusions[].startSeconds", "Start in original counted seconds within that segment."),
    ("exclusions[].endSeconds", "End in original counted seconds within that segment."),
    ("exclusions[].reason", "Why the range is excluded: 'manual' for a user trim or 'included-range' for the complement created when a range is selected for inclusion."),
    ("editable", "Whether retained original frame times are currently available locally. Raw captures are not included in exports."),
];

/// What each CSV column of the one-row-per-run export holds (the column names are
/// the field names above unless said otherwise).
#[rustfmt::skip]
const CSV_DOCS: &[(&str, &str)] = &[
    ("id", "Run id."),
    ("startedAt", "Start of the run, ISO 8601 UTC."),
    ("durationSeconds", "As the field of the same name."),
    ("outcome", "exited, stopped, crashed or interrupted."),
    ("exitCode", "Exit code, empty when unknown."),
    ("changedDuringRun", "true or false."),
    ("changeCount", "Number of in-game setting changes during the run (length of changes)."),
    ("segmentCount", "Number of segments."),
    ("segmentIndex", "The stats.* columns below are those of this segment, the run's longest."),
    ("frames", "stats.frames"),
    ("measuredSeconds", "stats.measuredSeconds"),
    ("pausedSeconds", "stats.pausedSeconds"),
    ("excludedSeconds", "stats.excludedSeconds"),
    ("exclusionCount", "Number of ignored ranges in the run; an included selection can produce multiple ignored ranges."),
    ("avgFps", "stats.avgFps (Game FPS, before frame generation)."),
    ("peakFps", "stats.peakFps"),
    ("minFps", "stats.minFps"),
    ("low1Fps", "stats.low1Fps: mean of the slowest 1% of frames, as FPS; empty until 100 frames."),
    ("low01Fps", "stats.low01Fps: mean of the slowest 0.1% of frames, as FPS; empty until 1000 frames."),
    ("low1PercentileFps", "stats.low1PercentileFps: FPS of the 99th percentile frame time."),
    ("low01PercentileFps", "stats.low01PercentileFps: FPS of the 99.9th percentile frame time."),
    ("displayedFps", "stats.displayedFps, empty when unknown."),
    ("frameTimeMedianMs", "stats.frameTimeMedianMs"),
    ("frameTimeP99Ms", "stats.frameTimeP99Ms"),
    ("longestFrameMs", "stats.longestFrameMs"),
    ("stutters", "stats.stutters"),
    ("fgBackend", "fg.backend, empty when off or unknown."),
    ("fgMultiplier", "fg.multiplier, empty when unknown."),
    ("gpu", "hardware.gpu"),
    ("driver", "hardware.driver"),
    ("cpu", "hardware.cpu"),
    ("ramGb", "hardware.ramGb"),
    ("vramGb", "hardware.vramGb"),
    ("os", "hardware.os"),
    ("displayResolution", "hardware.displayResolution"),
    ("launcher", "build.launcher"),
    ("larp", "build.larp"),
    ("commit", "build.commit"),
    ("console", "build.console"),
    ("pipelinesCompiling", "true, false or empty when unknown."),
    ("name", "The label the user gave the run."),
    ("start.<key>", "One column per setting key in startSettings across the exported runs, 'start.' + the key. Empty where a run has no such key."),
    ("end.<key>", "The same for endSettings, 'end.' + the key."),
];

fn docs(list: &[(&str, &str)]) -> serde_json::Value {
    serde_json::Value::Object(
        list.iter()
            .map(|(key, text)| ((*key).to_owned(), serde_json::json!(text)))
            .collect(),
    )
}

/// The plain-English explanation at the top of the JSON export, so a person or an
/// analysis tool can read the file without anything else.
fn readme() -> serde_json::Value {
    serde_json::json!({
        "about": "Benchmark history exported from the VODKA launcher. Every entry in 'sessions' is one ordinary play session (not a fixed test scene), recorded from the game's own frame times. Results are only comparable between sessions of similar play: the same place, activity and settings.",
        "gameFps": "All FPS figures are Game FPS: how many times the game itself produced a new frame each second, measured at the game's frame loop (the same number as the title-bar FPS counter). Frame generation (DLSS, FSR, XeSS or MVFG) inserts extra pictures between those frames, so the pictures shown on screen per second are the Game FPS times the frame generation multiplier. 'fg' says what was on at launch; 'stats.displayedFps' is the shown rate when the game reported it.",
        "lows": {
            "low1Fps and low01Fps": "Mean of the slowest 1% (0.1%) of frames, converted to FPS: sort all frame times, average the slowest 1% (0.1%), take 1000 / that many ms. Same as the F9 overlay. Null until there are at least 100 (1%) or 1000 (0.1%) frames.",
            "low1PercentileFps and low01PercentileFps": "FPS of the frame time at the 99th (99.9th) percentile: the frame time 99% (99.9%) of frames were at or below. Same as CapFrameX and scripts/test-route.ps1. It is never lower than the mean-of-slowest figure; the two differ when a few frames are much slower than the percentile.",
            "avgFps": "Counted frames divided by their total time (not the mean of the per-second rates).",
            "peakFps and minFps": "Highest and lowest FPS over any full second of counted time.",
            "stutters": "Counted frames slower than twice the median frame time and than 25 ms."
        },
        "segmentsAndPauses": {
            "worldUp": "The game marks the first in-game tick of the world ('# world-up'). Everything before it is loading and is discarded. Without the mark nothing is discarded.",
            "pauses": "Time with the game window without focus (between the game's focus-lost and focus-gained marks, and the frame that spans the gap) and any single frame of 5 seconds or more is a pause: left out of every statistic and summed into stats.pausedSeconds.",
            "segments": "Each time an in-game setting is applied (the F10 overlay) the run is split: the statistics are computed per segment, in 'segments'. The headline 'stats' (and 'series') are those of the segment with the most counted time; stats.segmentIndex says which. A segment with fewer than 60 counted frames has null stats.",
            "oldBuilds": "A game build without these marks gives one segment, no loading trimmed, and only the 5 second pause rule."
        },
        "mixedConfigurations": "A session with changedDuringRun = true ran with more than one configuration. Its headline stats describe one segment only; do not treat the session as one configuration. 'startSettings' is the configuration at launch, 'endSettings' at exit, 'changes' lists every change in between.",
        "outcomes": {
            "exited": "The game closed normally.",
            "stopped": "The user pressed Stop in the launcher.",
            "crashed": "The game exited with an error code or the launcher lost track of it. Kept even when short.",
            "interrupted": "The launcher closed or died while the game ran; the session was recovered from the frame times file later. Its duration and end settings are approximate."
        },
        "privacy": "Stored on this computer only and exported only when you choose. User-defined LARP_* variables are recorded; other custom variables and the launcher's LARP_FRAMETIMES and LARP_SETTINGS_FILE are omitted. Values are cut to 200 characters; values containing path separators are replaced by <path omitted>, and an exact home-folder value is replaced by ~. Mods are names without paths. Review LARP_* values before sharing exports.",
        "fields": docs(FIELD_DOCS),
        "csvColumns": docs(CSV_DOCS),
        "relatedFiles": "The CSV exports have a header row and data rows only. 'changes-csv' has one row per setting change: runId, startedAt, atSeconds, key, from, to."
    })
}

fn to_json(sessions: &[Session]) -> Result<Vec<u8>> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    Ok(serde_json::to_vec_pretty(&serde_json::json!({
        "format": "vodka-benchmark",
        "version": 3,
        "exportedAt": iso8601(now),
        "readme": readme(),
        "sessions": sessions,
    }))?)
}

fn export_in(base: &Path, path: &Path, ids: &[String], format: &str) -> Result<()> {
    ensure!(path.is_absolute(), "Choose a file to export to");
    ensure!(!path.is_dir(), "Choose a file, not a folder");
    let mut sessions = list_in(base);
    if !ids.is_empty() {
        sessions.retain(|s| ids.contains(&s.id));
        ensure!(!sessions.is_empty(), "No matching sessions to export");
    }
    let data = match format {
        "json" => to_json(&sessions)?,
        "csv" => to_csv(&sessions).into_bytes(),
        "changes-csv" => to_changes_csv(&sessions).into_bytes(),
        other => bail!("Unknown export format {other}"),
    };
    settings::atomic_write(path, &data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    use std::os::unix::process::ExitStatusExt;
    #[cfg(windows)]
    use std::os::windows::process::ExitStatusExt;

    fn stats(intervals: &[u64]) -> Stats {
        summarize(intervals).stats.unwrap()
    }

    #[test]
    fn uniform_sixty_fps_has_flat_statistics() {
        let intervals = vec![16_667u64; 3600];
        let summary = summarize(&intervals);
        let s = summary.stats.unwrap();
        assert_eq!(s.frames, 3600);
        assert_eq!(s.avg_fps, 60.0);
        assert_eq!((s.peak_fps, s.min_fps), (60.0, 60.0));
        assert_eq!((s.low1_fps, s.low01_fps), (Some(60.0), Some(60.0)));
        assert_eq!(s.frame_time_median_ms, 16.67);
        assert_eq!(s.frame_time_p99_ms, 16.67);
        assert_eq!(s.stutters, 0);
        assert_eq!(s.paused_seconds, 0.0);
        assert_eq!(summary.series.len(), 60);
        assert!(summary.series.iter().all(|&fps| fps == 60.0));
        assert_eq!(summary.step, 1.0);
    }

    #[test]
    fn stutters_pull_the_lows_down_but_not_the_average_much() {
        let mut intervals = vec![10_000u64; 1990];
        intervals.extend([100_000u64; 10]);
        let s = stats(&intervals);
        assert_eq!(s.stutters, 10);
        assert_eq!(s.longest_frame_ms, 100.0);
        assert_eq!(s.frame_time_median_ms, 10.0);
        // The slowest 1% (20 frames) are 10 hitches and 10 normal frames.
        assert_eq!(
            s.low1_fps,
            Some(round(1e6 / ((10.0 * 100_000.0 + 10.0 * 10_000.0) / 20.0), 1))
        );
        assert_eq!(s.low01_fps, Some(10.0));
        assert!(s.avg_fps > 90.0 && s.avg_fps < 100.0);
        assert!(s.min_fps < s.peak_fps);
        assert_eq!(
            s.frame_time_p99_ms, 10.0,
            "the 99th percentile rank is below the hitches"
        );
    }

    #[test]
    fn avg_is_frames_over_time_not_the_mean_of_rates() {
        // 100 frames at 100 fps and 100 frames at 20 fps: 200 frames in 6 s.
        let mut intervals = vec![10_000u64; 100];
        intervals.extend([50_000u64; 100]);
        let s = stats(&intervals);
        assert_eq!(s.avg_fps, round(200.0 / 6.0, 1));
    }

    #[test]
    fn pauses_are_excluded_from_the_distribution_and_summed() {
        let mut intervals = vec![10_000u64; 600];
        intervals.push(5_000_000);
        intervals.push(12_000_000);
        intervals.push(4_999_999); // just under a pause: a real (terrible) frame
        let s = stats(&intervals);
        assert_eq!(s.frames, 601);
        assert_eq!(s.paused_seconds, 17.0);
        assert_eq!(s.longest_frame_ms, 5000.0);
        assert!(s.stutters >= 1);
    }

    #[test]
    fn tiny_inputs_have_no_statistics() {
        assert!(summarize(&[]).stats.is_none());
        assert!(summarize(&[16_000; 59]).stats.is_none());
        assert!(summarize(&[16_000; 59]).series.is_empty());
        assert!(summarize(&[6_000_000; 100]).stats.is_none());
        let short = summarize(&[8_000; 60]).stats.unwrap();
        // Half a second of data: no full bucket, so the average stands in.
        assert_eq!(
            (short.peak_fps, short.min_fps),
            (short.avg_fps, short.avg_fps)
        );
        assert_eq!(summarize(&[8_000; 60]).series, vec![125.0]);
        let eighty_four = summarize(&[20_000; 84]).stats.unwrap();
        assert_eq!(eighty_four.low1_fps, None);
        assert_eq!(eighty_four.low01_fps, None);
        assert!(summarize(&[20_000; 100]).stats.unwrap().low1_fps.is_some());
        assert!(summarize(&[20_000; 999]).stats.unwrap().low01_fps.is_none());
        assert!(summarize(&[20_000; 1000]).stats.unwrap().low01_fps.is_some());
    }

    #[test]
    fn long_runs_are_downsampled_to_at_most_120_points() {
        let intervals = vec![10_000u64; 100 * 3600]; // an hour at 100 fps
        let summary = summarize(&intervals);
        assert!(summary.series.len() <= MAX_POINTS && summary.series.len() > 100);
        assert!(summary.series.iter().all(|&fps| fps == 100.0));
        assert!((summary.step * summary.series.len() as f64 - 3600.0).abs() < 5.0);
    }

    #[test]
    fn unknown_marks_and_garbage_lines_are_ignored() {
        let text = "# start\n16000\r\n\nabc\n-5\n0\n 17000 \n# scene 2\n1.5\n18000";
        let parsed = parse_file(text.as_bytes());
        assert_eq!(parsed.total_seconds, 0.051);
        assert_eq!(parsed.segments.len(), 1);
        assert!(parsed.world_up_seconds.is_none());
        let big = format!("{}\n", u64::MAX);
        assert_eq!(parse_file(big.as_bytes()).total_seconds, 1_000_000.0);
    }

    #[test]
    fn outcomes_follow_the_exit_and_the_stop_button() {
        let ok = Ok(Some(ExitStatus::default()));
        let bad = Ok(Some(ExitStatus::from_raw(256)));
        assert_eq!(outcome_of(false, &Ok(None)), None);
        assert_eq!(outcome_of(false, &ok).unwrap().0, Outcome::Exited);
        assert_eq!(outcome_of(true, &ok).unwrap().0, Outcome::Stopped);
        assert_eq!(outcome_of(true, &bad).unwrap().0, Outcome::Stopped);
        let (outcome, code) = outcome_of(false, &bad).unwrap();
        assert_eq!(outcome, Outcome::Crashed);
        assert!(code.is_some());
        let error: Result<Option<ExitStatus>> = Err(anyhow::anyhow!("wait failed"));
        assert_eq!(outcome_of(true, &error), Some((Outcome::Crashed, None)));
    }

    #[test]
    fn long_pauses_are_counted_in_full() {
        let mut intervals = vec![10_000u64; 600];
        intervals.push(28_800_000_000);
        let stats = summarize(&intervals).stats.unwrap();
        assert_eq!(stats.paused_seconds, 28_800.0);
    }

    #[test]
    fn an_older_session_appended_later_keeps_start_order() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        append(base, session(20, Outcome::Exited), false).unwrap();
        append(base, session(10, Outcome::Interrupted), false).unwrap();
        let ids: Vec<String> = list_in(base).into_iter().map(|s| s.id).collect();
        assert_eq!(ids, vec!["20", "10"]);
    }

    #[cfg(windows)]
    #[test]
    fn a_frame_file_a_process_holds_open_is_not_recovered() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("a.frames");
        fs::write(&path, "1\n").unwrap();
        assert!(!held_open(&path));
        let _open = File::options().append(true).open(&path).unwrap();
        assert!(held_open(&path));
    }

    fn session(id: u64, outcome: Outcome) -> Session {
        Session {
            id: id.to_string(),
            name: None,
            started_at: 1_700_000_000 + id,
            duration_seconds: 600,
            outcome,
            exit_code: None,
            launcher_version: "test".into(),
            hardware: HardwareInfo {
                gpu: Some("Radeon RX 7900 GRE".into()),
                ..Default::default()
            },
            start_settings: vec![Entry {
                key: "launch.vsync".into(),
                value: "off".into(),
            }],
            end_settings: Vec::new(),
            changes: Vec::new(),
            changed_during_run: false,
            segments: Vec::new(),
            build: Build::default(),
            env: Vec::new(),
            mods: Vec::new(),
            pipelines_compiling: None,
            fg: Fg::default(),
            stats: None,
            series: Vec::new(),
            series_step_seconds: 1.0,
            series_bounds: Vec::new(),
            series_segment_index: 0,
            exclusions: Vec::new(),
            editable: false,
        }
    }

    fn hardware() -> HardwareInfo {
        HardwareInfo::default()
    }

    #[test]
    fn manual_exclusions_recompute_frames_and_can_be_undone() {
        let raw = "10000\n".repeat(200);
        let original = parse_file(raw.as_bytes());
        let ranges = vec![Exclusion {
            segment_index: 0,
            start_seconds: 0.0,
            end_seconds: 1.0,
            reason: ExclusionReason::Manual,
        }];
        let edited = parse_excluded(raw.as_bytes(), &ranges);
        assert_eq!(edited.headline.stats.as_ref().unwrap().frames, 100);
        assert_eq!(
            edited.headline.stats.as_ref().unwrap().measured_seconds,
            1.0
        );
        assert_eq!(
            edited.headline.stats.as_ref().unwrap().excluded_seconds,
            1.0
        );
        assert_eq!(
            parse_excluded(raw.as_bytes(), &[]).headline.stats,
            original.headline.stats
        );
    }

    #[test]
    fn manual_exclusions_use_original_counted_time_and_do_not_cross_segments() {
        let raw = format!(
            "{}# focus-lost\n5000000\n# focus-gained\n10000\n{}# settings\n{}",
            "10000\n".repeat(100),
            "10000\n".repeat(100),
            "20000\n".repeat(100)
        );
        let ranges = vec![Exclusion {
            segment_index: 0,
            start_seconds: 1.0,
            end_seconds: 2.0,
            reason: ExclusionReason::Manual,
        }];
        let edited = parse_excluded(raw.as_bytes(), &ranges);
        assert_eq!(edited.segments[0].stats.as_ref().unwrap().frames, 100);
        assert_eq!(edited.segments[1].stats.as_ref().unwrap().frames, 100);
        assert_eq!(edited.segments[1].stats.as_ref().unwrap().avg_fps, 50.0);
    }

    #[test]
    fn manual_exclusions_persist_recompute_lows_and_restore_original_capture() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("original.frames");
        let raw = format!("{}500000\n{}", "10000\n".repeat(100), "10000\n".repeat(100));
        fs::write(&source, &raw).unwrap();
        let parsed = parse_file(raw.as_bytes());
        let mut run = session(1, Outcome::Exited);
        run.segments = parsed.segments;
        run.stats = parsed.headline.stats.clone();
        run.series = parsed.headline.series;
        run.series_bounds = parsed.headline.bounds;
        let original = run.stats.clone();
        let chart = run.series.clone();
        retain_capture(temp.path(), "1", &source).unwrap();
        append(temp.path(), run, false).unwrap();
        exclude_in(
            temp.path(),
            "1",
            vec![
                Exclusion {
                    segment_index: 0,
                    start_seconds: 1.0,
                    end_seconds: 1.25,
                    reason: ExclusionReason::Manual,
                },
                Exclusion {
                    segment_index: 0,
                    start_seconds: 1.25,
                    end_seconds: 1.5,
                    reason: ExclusionReason::Manual,
                },
            ],
        )
        .unwrap();
        let edited = list_in(temp.path()).remove(0);
        assert!(edited.editable);
        assert_eq!(edited.exclusions.len(), 1);
        let stats = edited.stats.unwrap();
        assert_eq!(stats.frames, 200);
        assert_eq!(stats.avg_fps, 100.0);
        assert_eq!(stats.low1_fps, Some(100.0));
        assert_eq!(stats.low01_fps, None);
        assert_eq!(stats.stutters, 0);
        assert_eq!(stats.excluded_seconds, 0.5);
        assert_eq!(
            edited.series, chart,
            "original chart remains available for undo"
        );
        assert_eq!(
            fs::read(&source).unwrap(),
            fs::read(capture_path(temp.path(), "1").unwrap()).unwrap()
        );
        exclude_in(temp.path(), "1", vec![]).unwrap();
        assert_eq!(list_in(temp.path())[0].stats, original);
        delete_in(temp.path(), &["1".into()]).unwrap();
        assert!(!capture_path(temp.path(), "1").unwrap().exists());
    }

    #[test]
    fn included_range_keeps_only_selected_frames_and_segment_and_is_reversible() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("original.frames");
        let raw = format!(
            "{}# settings\n{}",
            "10000\n".repeat(200),
            "20000\n".repeat(400)
        );
        fs::write(&source, &raw).unwrap();
        let parsed = parse_file(raw.as_bytes());
        let mut run = session(1, Outcome::Exited);
        run.segments = parsed.segments;
        run.stats = parsed.headline.stats.clone();
        run.series = parsed.headline.series;
        run.series_bounds = parsed.headline.bounds;
        run.series_segment_index = 1;
        let original = run.stats.clone();
        retain_capture(temp.path(), "1", &source).unwrap();
        append(temp.path(), run, false).unwrap();
        include_in(
            temp.path(),
            "1",
            Exclusion {
                segment_index: 1,
                start_seconds: 2.0,
                end_seconds: 4.0,
                reason: ExclusionReason::IncludedRange,
            },
        )
        .unwrap();
        let kept = list_in(temp.path()).remove(0);
        assert!(
            kept.segments[0].stats.is_none(),
            "other settings segments must not count"
        );
        let stats = kept.stats.unwrap();
        assert_eq!(stats.segment_index, 1);
        assert_eq!(stats.frames, 100);
        assert_eq!(stats.measured_seconds, 2.0);
        assert_eq!(stats.avg_fps, 50.0);
        assert!(
            include_in(
                temp.path(),
                "1",
                Exclusion {
                    segment_index: 1,
                    start_seconds: 0.0,
                    end_seconds: 8.01,
                    reason: ExclusionReason::IncludedRange,
                }
            )
            .is_err()
        );
        include_in(
            temp.path(),
            "1",
            Exclusion {
                segment_index: 1,
                start_seconds: 0.0,
                end_seconds: 8.0,
                reason: ExclusionReason::IncludedRange,
            },
        )
        .unwrap();
        assert_eq!(list_in(temp.path())[0].stats.as_ref().unwrap().frames, 400);
        exclude_in(temp.path(), "1", vec![]).unwrap();
        assert_eq!(list_in(temp.path())[0].stats, original);
        assert_eq!(
            fs::read(source).unwrap(),
            fs::read(capture_path(temp.path(), "1").unwrap()).unwrap()
        );
    }

    #[cfg(windows)]
    #[test]
    fn included_selection_survives_locked_cleanup_and_restore_retries() {
        use std::os::windows::fs::OpenOptionsExt;
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("original.frames");
        fs::write(&source, "10000\n".repeat(200)).unwrap();
        let parsed = read_parsed(&source);
        let mut run = session(1, Outcome::Exited);
        run.stats = parsed.headline.stats;
        run.segments = parsed.segments;
        retain_capture(temp.path(), "1", &source).unwrap();
        append(temp.path(), run, false).unwrap();
        let orphan = capture_path(temp.path(), "2").unwrap();
        fs::write(&orphan, "10000\n").unwrap();
        let lock = fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&orphan)
            .unwrap();
        assert!(
            include_in(
                temp.path(),
                "1",
                Exclusion {
                    segment_index: 0,
                    start_seconds: 0.5,
                    end_seconds: 1.5,
                    reason: ExclusionReason::IncludedRange,
                }
            )
            .unwrap()
        );
        assert_eq!(list_in(temp.path())[0].stats.as_ref().unwrap().frames, 100);
        assert!(exclude_in(temp.path(), "1", vec![]).unwrap());
        assert_eq!(list_in(temp.path())[0].stats.as_ref().unwrap().frames, 200);
        drop(lock);
        exclude_in(temp.path(), "1", vec![]).unwrap();
        assert!(!orphan.exists());
    }

    #[test]
    fn manual_exclusions_reject_legacy_missing_and_invalid_ranges_without_editing() {
        let temp = tempfile::tempdir().unwrap();
        append(temp.path(), session(1, Outcome::Exited), false).unwrap();
        assert!(!list_in(temp.path())[0].editable);
        assert!(exclude_in(temp.path(), "1", vec![]).is_err());
        assert!(capture_path(temp.path(), "..").is_err());
        let source = temp.path().join("source.frames");
        fs::write(&source, "10000\n".repeat(200)).unwrap();
        retain_capture(temp.path(), "1", &source).unwrap();
        for (start, end) in [
            (f64::NAN, 1.0),
            (0.0, f64::INFINITY),
            (-1.0, 1.0),
            (1.0, 1.0),
            (0.0, 3.0),
        ] {
            assert!(
                exclude_in(
                    temp.path(),
                    "1",
                    vec![Exclusion {
                        segment_index: 0,
                        start_seconds: start,
                        end_seconds: end,
                        reason: ExclusionReason::Manual,
                    }]
                )
                .is_err()
            );
        }
        assert!(list_in(temp.path())[0].exclusions.is_empty());
    }

    #[test]
    fn failed_raw_retention_preserves_summary_and_cleanup_reconciles_orphans() {
        let temp = tempfile::tempdir().unwrap();
        append_recorded(
            temp.path(),
            session(1, Outcome::Exited),
            &temp.path().join("missing"),
            false,
        )
        .unwrap();
        assert_eq!(list_in(temp.path()).len(), 1);
        assert!(!list_in(temp.path())[0].editable);
        let orphan = capture_path(temp.path(), "2").unwrap();
        fs::create_dir_all(orphan.parent().unwrap()).unwrap();
        fs::write(&orphan, "10000\n").unwrap();
        delete_in(temp.path(), &["1".into()]).unwrap();
        assert!(!orphan.exists());
        fs::write(&orphan, "10000\n").unwrap();
        clear_in(temp.path(), false).unwrap();
        assert!(
            !orphan.exists(),
            "empty-history retries still remove orphan captures"
        );
    }
    #[test]
    fn retention_drops_the_oldest_sessions() {
        let temp = tempfile::tempdir().unwrap();
        for id in 0..MAX_SESSIONS as u64 + 5 {
            append(temp.path(), session(id, Outcome::Exited), false).unwrap();
        }
        let sessions = list_in(temp.path());
        assert_eq!(sessions.len(), MAX_SESSIONS);
        assert_eq!(
            sessions[0].id,
            (MAX_SESSIONS as u64 + 4).to_string(),
            "newest first"
        );
        assert_eq!(sessions.last().unwrap().id, "5");
    }

    #[cfg(windows)]
    #[test]
    fn locked_orphan_does_not_hide_saved_recording_and_cleanup_can_retry() {
        use std::os::windows::fs::OpenOptionsExt;
        let temp = tempfile::tempdir().unwrap();
        let orphan = capture_path(temp.path(), "2").unwrap();
        fs::create_dir_all(orphan.parent().unwrap()).unwrap();
        fs::write(&orphan, "10000\n").unwrap();
        let lock = fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&orphan)
            .unwrap();
        append(temp.path(), session(1, Outcome::Exited), false).unwrap();
        assert_eq!(list_in(temp.path()).len(), 1);
        assert!(orphan.exists());
        drop(lock);
        clear_in(temp.path(), false).unwrap();
        assert!(!orphan.exists());
    }

    #[test]
    fn short_runs_are_discarded_unless_they_crashed() {
        let mut quick = session(1, Outcome::Exited);
        quick.duration_seconds = 9;
        assert!(!keep(&quick));
        quick.outcome = Outcome::Crashed;
        assert!(keep(&quick));
        quick.outcome = Outcome::Stopped;
        quick.duration_seconds = 10;
        assert!(keep(&quick));
    }

    #[test]
    fn damaged_files_are_quarantined_only_on_request_and_newer_ones_never() {
        let temp = tempfile::tempdir().unwrap();
        let path = history_path(temp.path());
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"{").unwrap();
        assert!(load(&path, false).unwrap().is_none());
        assert!(list_in(temp.path()).is_empty());
        assert!(append(temp.path(), session(1, Outcome::Exited), false).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"{");
        append(temp.path(), session(1, Outcome::Exited), true).unwrap();
        assert_eq!(fs::read(path.with_extension("json.bad")).unwrap(), b"{");
        assert_eq!(list_in(temp.path()).len(), 1);

        let future = br#"{"version":3,"sessions":[{"different":true}]}"#;
        fs::write(&path, future).unwrap();
        assert!(load(&path, true).unwrap().is_none());
        assert!(append(temp.path(), session(2, Outcome::Exited), true).is_err());
        assert!(clear_in(temp.path(), true).is_err());
        assert!(delete_in(temp.path(), &["1".into()]).is_err());
        assert_eq!(fs::read(&path).unwrap(), future);
    }

    #[test]
    fn rename_delete_and_clear_edit_the_history() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        for id in 1..=3 {
            append(base, session(id, Outcome::Exited), false).unwrap();
        }
        assert!(rename_in(base, "2", Some("  Ultra, no RT  ".into())).unwrap());
        assert!(!rename_in(base, "2", Some("Ultra, no RT".into())).unwrap());
        let named = list_in(base).into_iter().find(|s| s.id == "2").unwrap();
        assert_eq!(named.name.as_deref(), Some("Ultra, no RT"));
        rename_in(base, "2", Some("x".repeat(200))).unwrap();
        let named = list_in(base).into_iter().find(|s| s.id == "2").unwrap();
        assert_eq!(named.name.unwrap().chars().count(), MAX_NAME_CHARS);
        rename_in(base, "2", Some("   ".into())).unwrap();
        assert!(
            list_in(base)
                .into_iter()
                .find(|s| s.id == "2")
                .unwrap()
                .name
                .is_none()
        );
        assert!(rename_in(base, "9", None).is_err());
        assert!(delete_in(base, &["1".into(), "9".into()]).unwrap());
        assert_eq!(list_in(base).len(), 2);
        assert!(clear_in(base, true).unwrap());
        assert!(list_in(base).is_empty());
    }

    #[test]
    fn csv_quotes_and_neutralizes_formulas() {
        assert_eq!(csv_cell("plain"), "plain");
        assert_eq!(csv_cell("a,b"), "\"a,b\"");
        assert_eq!(csv_cell("say \"hi\""), "\"say \"\"hi\"\"\"");
        assert_eq!(csv_cell("two\nlines"), "\"two\nlines\"");
        for formula in ["=1+1", "+1+1", "-1+cmd", "@SUM(A1)", "-"] {
            assert_eq!(csv_cell(formula), format!("'{formula}"));
        }
        for number in ["-1", "-0.5", "+2"] {
            assert_eq!(csv_cell(number), number);
        }
        assert_eq!(
            csv_cell("=HYPERLINK(\"x\",\"y\")"),
            "\"'=HYPERLINK(\"\"x\"\",\"\"y\"\")\""
        );
        assert_eq!(csv_cell(""), "");
    }

    fn frames(count: usize, us: u64) -> String {
        format!("{us}\n").repeat(count)
    }

    fn parsed(text: &str) -> Parsed {
        parse_file(text.as_bytes())
    }

    #[test]
    fn world_up_discards_the_loading_before_it() {
        let text = format!("{}# world-up\n{}", frames(100, 50_000), frames(600, 10_000));
        let parsed = parsed(&text);
        assert_eq!(parsed.segments.len(), 1);
        assert_eq!(parsed.segments[0].start_seconds, 5.0);
        assert_eq!(parsed.segments[0].end_seconds, 11.0);
        assert_eq!(parsed.world_up_seconds, Some(5.0));
        let stats = parsed.headline.stats.unwrap();
        assert_eq!((stats.frames, stats.avg_fps), (600, 100.0));
        // Without the mark the loading counts.
        let text = format!("{}{}", frames(100, 50_000), frames(600, 10_000));
        assert_eq!(parsed_stats(&text).frames, 700);
        // Only the first world-up counts.
        let text = format!(
            "# world-up\n{}# world-up\n{}",
            frames(100, 10_000),
            frames(100, 10_000)
        );
        assert_eq!(parsed_stats(&text).frames, 200);
    }

    fn parsed_stats(text: &str) -> Stats {
        parsed(text).headline.stats.unwrap()
    }

    #[test]
    fn lost_focus_and_the_frame_spanning_it_are_a_pause() {
        let text = format!(
            "# world-up\n{}# focus-lost\n{}# focus-gained\n20000000\n{}",
            frames(300, 10_000),
            frames(50, 10_000),
            frames(300, 10_000)
        );
        let stats = parsed_stats(&text);
        assert_eq!(stats.frames, 600);
        assert_eq!(stats.paused_seconds, 20.5);
        assert_eq!(stats.longest_frame_ms, 10.0);
        // Focus never came back: the rest is a pause.
        let text = format!(
            "{}# focus-lost\n{}",
            frames(100, 10_000),
            frames(100, 10_000)
        );
        let stats = parsed_stats(&text);
        assert_eq!((stats.frames, stats.paused_seconds), (100, 1.0));
        // A stray focus-gained is not a pause.
        let text = format!(
            "{}# focus-gained\n{}",
            frames(100, 10_000),
            frames(100, 10_000)
        );
        assert_eq!(parsed_stats(&text).frames, 200);
    }

    #[test]
    fn without_marks_long_frames_are_pauses_in_one_segment() {
        let text = format!(
            "{}5000000\n{}12000000\n",
            frames(300, 10_000),
            frames(300, 10_000)
        );
        let parsed = parsed(&text);
        assert_eq!(parsed.segments.len(), 1);
        assert_eq!(parsed.segments[0].reason, Reason::Start);
        assert_eq!(parsed.segments[0].start_seconds, 0.0);
        let stats = parsed.headline.stats.unwrap();
        assert_eq!((stats.frames, stats.paused_seconds), (600, 17.0));
        assert_eq!(stats.segment_index, 0);
        assert!(parsed.settings_marks.is_empty());
    }

    #[test]
    fn a_settings_mark_splits_the_run_and_the_longest_segment_is_the_headline() {
        let text = format!(
            "# world-up\n{}# settings\n{}# settings\n{}",
            frames(600, 10_000),
            frames(600, 20_000),
            frames(100, 10_000)
        );
        let parsed = parsed(&text);
        assert_eq!(parsed.settings_marks, vec![6.0, 18.0]);
        let segments = &parsed.segments;
        assert_eq!(segments.len(), 3);
        assert_eq!(
            segments.iter().map(|s| s.reason).collect::<Vec<_>>(),
            vec![
                Reason::Start,
                Reason::SettingsChange,
                Reason::SettingsChange
            ]
        );
        assert_eq!(
            segments
                .iter()
                .map(|s| (s.index, s.start_seconds, s.end_seconds))
                .collect::<Vec<_>>(),
            vec![(0, 0.0, 6.0), (1, 6.0, 18.0), (2, 18.0, 19.0)]
        );
        assert_eq!(segments[0].stats.as_ref().unwrap().avg_fps, 100.0);
        assert_eq!(segments[1].stats.as_ref().unwrap().avg_fps, 50.0);
        assert_eq!(segments[2].stats.as_ref().unwrap().segment_index, 2);
        let headline = parsed.headline.stats.unwrap();
        assert_eq!((headline.segment_index, headline.avg_fps), (1, 50.0));
        assert!(parsed.headline.series.iter().all(|&fps| fps == 50.0));
    }

    #[test]
    fn a_segment_under_sixty_frames_has_no_statistics_and_settings_before_world_up_do_not_split() {
        let text = format!(
            "{}# settings\n{}# world-up\n{}# settings\n{}",
            frames(100, 10_000),
            frames(100, 10_000),
            frames(600, 10_000),
            frames(30, 10_000)
        );
        let parsed = parsed(&text);
        assert_eq!(parsed.segments.len(), 2);
        assert!(parsed.segments[1].stats.is_none());
        assert_eq!(parsed.headline.stats.unwrap().segment_index, 0);
        // The mark before world-up still counts for matching changes to marks.
        assert_eq!(parsed.settings_marks.len(), 2);
        // No segment with enough frames: no headline at all.
        let parsed = super::parse_file(format!("# settings\n{}", frames(30, 10_000)).as_bytes());
        assert!(parsed.headline.stats.is_none() && parsed.headline.series.is_empty());
        assert_eq!(parsed.segments.len(), 2);
    }

    #[test]
    fn percentile_lows_differ_from_the_mean_of_the_slowest_frames() {
        let mut text = frames(1990, 10_000);
        text.push_str(&frames(10, 100_000));
        let s = parsed_stats(&text);
        // Mean of the slowest 20 frames (10 hitches, 10 normal): 55 ms.
        assert_eq!(s.low1_fps, Some(18.2));
        // The 99th percentile frame time is still a normal frame.
        assert_eq!(s.low1_percentile_fps, 100.0);
        assert_eq!(s.low01_fps, Some(10.0));
        assert_eq!(s.low01_percentile_fps, 10.0);
        assert!(s.low1_fps.unwrap() <= s.low1_percentile_fps);
        let flat = summarize(&[16_667; 600]).stats.unwrap();
        assert_eq!(
            (flat.low1_percentile_fps, flat.low01_percentile_fps),
            (60.0, 60.0)
        );
    }

    #[test]
    fn displayed_fps_comes_from_the_present_marks_and_ignores_pauses() {
        let mut text = String::from("# world-up\n");
        for i in 0..6 {
            text.push_str(&format!("# presents {}\n", i * 200));
            text.push_str(&frames(100, 10_000));
        }
        assert_eq!(parsed_stats(&text).displayed_fps, Some(200.0));
        // No marks, or too little between them: unknown.
        assert_eq!(parsed_stats(&frames(600, 10_000)).displayed_fps, None);
        let text = format!(
            "# presents 0\n{}# presents 50\n{}",
            frames(100, 10_000),
            frames(100, 10_000)
        );
        assert_eq!(parsed_stats(&text).displayed_fps, None);
        // A pause between two marks is not measured.
        let text = format!(
            "# presents 0\n{}# focus-lost\n{}# focus-gained\n9000000\n# presents 100000\n{}# presents 100400\n{}# presents 100800\n{}",
            frames(100, 10_000),
            frames(10, 10_000),
            frames(200, 10_000),
            frames(200, 10_000),
            frames(100, 10_000)
        );
        assert_eq!(parsed_stats(&text).displayed_fps, Some(200.0));
        // A counter that went backwards is skipped.
        let text = format!(
            "# presents 500\n{}# presents 10\n{}",
            frames(300, 10_000),
            frames(300, 10_000)
        );
        assert_eq!(parsed_stats(&text).displayed_fps, None);
    }

    #[test]
    fn changes_take_the_position_of_the_matching_settings_mark() {
        let change = |key: &str, at: f64| Change {
            at_seconds: at,
            key: key.into(),
            from: "a".into(),
            to: "b".into(),
        };
        let mut changes = vec![change("x", 3.0), change("y", 3.0), change("z", 9.0)];
        align_changes(&mut changes, &[2, 3], &[10.0, 20.0, 30.0]);
        let at: Vec<f64> = changes.iter().map(|c| c.at_seconds).collect();
        assert_eq!(at, vec![10.0, 10.0, 20.0]);
        // A look without a mark keeps its wall-clock time.
        let mut changes = vec![change("x", 3.0), change("z", 9.0)];
        align_changes(&mut changes, &[1, 2], &[10.0]);
        let at: Vec<f64> = changes.iter().map(|c| c.at_seconds).collect();
        assert_eq!(at, vec![10.0, 9.0]);
        align_changes(&mut changes, &[], &[1.0]);
        align_changes(&mut changes, &[9], &[]);
    }

    fn setting(key: &str, value: &str) -> Entry {
        Entry {
            key: key.into(),
            value: value.into(),
        }
    }

    fn set_file(path: &Path, text: &str, mtime_secs: u64) {
        fs::write(path, text).unwrap();
        File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(UNIX_EPOCH + Duration::from_secs(mtime_secs))
            .unwrap();
    }

    #[test]
    fn a_settings_change_is_read_once_the_file_is_stable_and_diffed() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("settings.ini");
        set_file(&path, "frame_generation = off\n", 1000);
        let start = [
            setting("frame_generation", "off"),
            setting("reflex", "default"),
            setting("launch.vsync", "on"),
        ];
        let mut watch = Watch::new(path.clone(), &start);
        assert_eq!(watch.keys, vec!["frame_generation", "reflex"]);
        let s = Duration::from_secs;
        assert!(watch.tick(s(1)).is_empty());
        // Too soon for another look.
        set_file(
            &path,
            "frame_generation = 3x\nreflex = on\nscreen_mode = x\n",
            2000,
        );
        assert!(watch.tick(s(1)).is_empty());
        // The first look only notes the new time; the next one reads.
        assert!(watch.tick(s(2)).is_empty());
        let found = watch.tick(s(3));
        assert_eq!(
            found,
            vec![
                Change {
                    at_seconds: 2.0,
                    key: "frame_generation".into(),
                    from: "off".into(),
                    to: "3x".into()
                },
                Change {
                    at_seconds: 2.0,
                    key: "reflex".into(),
                    from: "default".into(),
                    to: "on".into()
                },
            ]
        );
        assert!(watch.tick(s(4)).is_empty());
        assert!(watch.tick(s(5)).is_empty());
        // An empty file is a write in progress: retried, never logged.
        set_file(&path, "", 3000);
        assert!(watch.tick(s(6)).is_empty());
        assert!(watch.tick(s(7)).is_empty());
        assert!(watch.tick(s(8)).is_empty());
        set_file(&path, "frame_generation = 2x\nreflex = on\n", 3001);
        assert!(watch.tick(s(9)).is_empty());
        let found = watch.tick(s(10));
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].from.as_str(), found[0].to.as_str()), ("3x", "2x"));
        // Back to its default: the key reads as default.
        set_file(&path, "reflex = on\n", 3002);
        let last = watch.last(s(20));
        assert_eq!(last.len(), 1);
        assert_eq!((last[0].to.as_str(), last[0].at_seconds), ("default", 20.0));
        assert!(watch.last(s(21)).is_empty());
        let end = end_entries(&start, &watch.known);
        assert_eq!(
            end,
            vec![
                setting("frame_generation", "default"),
                setting("reflex", "on"),
                setting("launch.vsync", "on")
            ]
        );
        // A missing file is not a change.
        fs::remove_file(&path).unwrap();
        assert!(watch.tick(s(30)).is_empty() && watch.tick(s(32)).is_empty());
        assert!(watch.last(s(33)).is_empty());
    }

    fn pending_with_settings(base: &Path, settings: &Path) -> Pending {
        let mut p = pending(base);
        p.meta.start_settings = vec![
            setting("frame_generation", "off"),
            setting("launch.vsync", "on"),
        ];
        p.meta.end_settings = p.meta.start_settings.clone();
        p.settings_path = Some(settings.to_owned());
        p
    }

    #[test]
    fn a_recording_logs_changes_matches_them_to_marks_and_snapshots_the_end() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("base");
        let ini = temp.path().join("settings.ini");
        set_file(&ini, "frame_generation = off\n", 1000);
        let p = pending_with_settings(&base, &ini);
        let text = format!(
            "# world-up\n{}# settings\n{}",
            frames(600, 10_000),
            frames(900, 10_000)
        );
        fs::write(p.frames_path(), text).unwrap();
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut recording = Recording::start(p, false, start);
        for second in 1..=5 {
            recording.observe(at(second), &Ok(None), false);
        }
        set_file(&ini, "frame_generation = 2x\n", 2000);
        for second in 6..=9 {
            recording.observe(at(second), &Ok(None), false);
        }
        assert_eq!(recording.pending.meta.changes.len(), 1);
        assert_eq!(recording.pending.meta.end_settings[0].value, "2x");
        // A change right before the exit is caught by the last look.
        set_file(&ini, "frame_generation = 4x\n", 3000);
        assert!(recording.observe(at(10), &Ok(Some(ExitStatus::default())), false));
        let session = list_in(&base).remove(0);
        assert_eq!(session.start_settings[0].value, "off");
        assert_eq!(session.end_settings[0].value, "4x");
        assert_eq!(session.end_settings[1], setting("launch.vsync", "on"));
        assert!(session.changed_during_run);
        assert_eq!(session.changes.len(), 2);
        // The first look matches the mark at 6 s; the second has none left.
        assert_eq!(session.changes[0].at_seconds, 6.0);
        assert_eq!(session.changes[1].at_seconds, 10.0);
        assert_eq!(session.segments.len(), 2);
        assert_eq!(session.stats.as_ref().unwrap().segment_index, 1);
    }

    #[test]
    fn a_run_without_changes_or_marks_is_not_flagged() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        let ini = base.join("settings.ini");
        set_file(&ini, "frame_generation = off\n", 1000);
        let p = pending_with_settings(base, &ini);
        write_frames(&p, 6000);
        let start = Instant::now();
        let mut recording = Recording::start(p, false, start);
        for second in 1..=12 {
            recording.observe(start + Duration::from_secs(second), &Ok(None), false);
        }
        assert!(recording.observe(
            start + Duration::from_secs(13),
            &Ok(Some(ExitStatus::default())),
            false
        ));
        let session = list_in(base).remove(0);
        assert!(!session.changed_during_run && session.changes.is_empty());
        assert_eq!(session.segments.len(), 1);
        assert_eq!(session.end_settings, session.start_settings);
    }

    #[test]
    fn an_orphan_with_marks_and_logged_changes_is_recovered_whole() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("base");
        let ini = temp.path().join("settings.ini");
        set_file(&ini, "frame_generation = off\n", 1000);
        let mut p = pending_with_settings(&base, &ini);
        p.meta.queue_made_seconds = Some(30.0);
        let id = p.id.clone();
        let text = format!(
            "{}# world-up\n{}# settings\n{}",
            frames(1000, 10_000),
            frames(6000, 10_000),
            frames(6000, 10_000)
        );
        fs::write(p.frames_path(), text).unwrap();
        let start = Instant::now();
        let mut recording = Recording::start(p, false, start);
        set_file(&ini, "frame_generation = 3x\n", 2000);
        for second in 1..=4 {
            recording.observe(start + Duration::from_secs(second), &Ok(None), false);
        }
        drop(recording);
        backdate(&base, &id, 3600);
        assert!(recover(&base));
        let session = list_in(&base).remove(0);
        assert_eq!(session.outcome, Outcome::Interrupted);
        assert_eq!(session.changes.len(), 1);
        assert_eq!(session.changes[0].at_seconds, 70.0);
        assert_eq!(session.end_settings[0].value, "3x");
        assert_eq!(session.segments.len(), 2);
        assert!(session.changed_during_run);
        assert_eq!(session.duration_seconds, 130);
        // World-up at 10 s of 130: the startup queue was empty at 30 s, after it.
        assert_eq!(session.pipelines_compiling, Some(true));
        assert_eq!(session.stats.as_ref().unwrap().frames, 6000);
    }

    #[test]
    fn pipelines_compiling_needs_the_log_line_and_the_world_up_mark() {
        let temp = tempfile::tempdir().unwrap();
        let mut p = pending(temp.path());
        let up = parsed(&format!(
            "{}# world-up\n{}",
            frames(1000, 10_000),
            frames(6000, 10_000)
        ));
        assert_eq!(pipelines_compiling(&p.meta, &up, 80), None);
        // World-up was 60 s before the end of an 80 s run, at 20 s.
        p.meta.queue_made_seconds = Some(15.0);
        assert_eq!(pipelines_compiling(&p.meta, &up, 80), Some(false));
        p.meta.queue_made_seconds = Some(25.0);
        assert_eq!(pipelines_compiling(&p.meta, &up, 80), Some(true));
        let none = parsed(&frames(100, 10_000));
        assert_eq!(pipelines_compiling(&p.meta, &none, 80), None);
        let start = Instant::now();
        p.meta.queue_made_seconds = None;
        let mut recording = Recording::start(p, false, start);
        recording.log_line("info larp_gpu::pipeline: pipelines: every queued one is made, the title gets its input");
        assert_eq!(recording.pending.meta.queue_made_seconds, Some(0.0));
        recording.elapsed = Duration::from_secs(40);
        recording.log_line("pipelines: every queued one is made");
        assert_eq!(recording.pending.meta.queue_made_seconds, Some(0.0));
    }

    #[test]
    fn frame_generation_is_read_from_the_launch_settings() {
        let values = |pairs: &[(&str, &str)]| -> Values {
            pairs
                .iter()
                .map(|(k, v)| ((*k).into(), (*v).into()))
                .collect()
        };
        let fg = snapshot_fg(&values(&[
            ("frame_generation", "2x"),
            ("frame_generator", "mvfg"),
        ]));
        assert_eq!(
            (fg.backend.as_deref(), fg.multiplier),
            (Some("mvfg"), Some(2))
        );
        let fg = snapshot_fg(&values(&[
            ("frame_generation", "off"),
            ("frame_generator", "dlss"),
        ]));
        assert_eq!((fg.backend, fg.multiplier), (None, Some(1)));
        let fg = snapshot_fg(&values(&[("frame_generation", "6x")]));
        assert_eq!((fg.backend, fg.multiplier), (None, Some(6)));
        assert_eq!(snapshot_fg(&Values::new()), Fg::default());
        assert_eq!(
            snapshot_fg(&values(&[("frame_generation", "weird")])),
            Fg::default()
        );
    }

    #[test]
    fn only_the_users_larp_variables_are_stored_with_the_home_folder_hidden() {
        let homes = vec!["C:\\Users\\Alice".to_owned(), "C:/Users/Alice".to_owned()];
        let process = [
            ("PATH", "C:\\Windows"),
            ("larp_reflex", "1"),
            ("LARP_FRAMETIMES", "x"),
            ("LARP_SETTINGS_FILE", "y"),
            ("LARP_DUMP", "c:\\users\\eli\\Docs\\a b.txt"),
        ]
        .map(|(k, v)| (k.to_owned(), v.to_owned()));
        let mut custom = BTreeMap::new();
        custom.insert("SECRET".to_owned(), "hunter2".to_owned());
        custom.insert("LARP_LONG".to_owned(), "x".repeat(500));
        custom.insert(
            "LARP_OTHER".to_owned(),
            "D:/Users/Bob/stuff and C:/Users/Alice/z".to_owned(),
        );
        custom.insert("LARP_PATH".to_owned(), "D:/private/file.txt".to_owned());
        let env = user_env(process.into_iter(), &custom, &homes);
        let keys: Vec<&str> = env.iter().map(|e| e.key.as_str()).collect();
        assert_eq!(
            keys,
            vec![
                "LARP_DUMP",
                "LARP_LONG",
                "LARP_OTHER",
                "LARP_PATH",
                "LARP_REFLEX"
            ]
        );
        assert_eq!(env[0].value, "<path omitted>");
        assert_eq!(env[1].value.len(), MAX_ENV_VALUE_CHARS);
        assert_eq!(env[2].value, "<path omitted>");
        assert_eq!(env[3].value, "<path omitted>");
        assert_eq!(env[4].value, "1");
        let text = serde_json::to_string(&env).unwrap();
        assert!(
            !text.contains("Alice")
                && !text.contains("hunter2")
                && !text.contains("Bob")
                && !text.contains("D:/private/file.txt")
        );
        assert_eq!(
            hide_home("/home/anna/x --mods=/home/anna", &[]),
            "~/x --mods=~"
        );
        assert_eq!(hide_home("plain value", &homes), "plain value");
    }

    #[test]
    fn begin_snapshots_build_environment_and_the_settings_file() {
        let temp = tempfile::tempdir().unwrap();
        let hardware = crate::hardware::detect();
        let mut config = Config::default();
        config.paths.data_dir = temp.path().join("data");
        config.launch.console = "series-s".into();
        config
            .launch
            .custom_env
            .insert("LARP_TEST_BENCH".into(), "1".into());
        config
            .launch
            .custom_env
            .insert("NOT_LARP".into(), "1".into());
        let saved: Values = [("frame_generation".to_owned(), "2x".to_owned())].into();
        let pending = begin(temp.path(), &config, &hardware, &saved, false).unwrap();
        assert_eq!(pending.meta.build.launcher, env!("CARGO_PKG_VERSION"));
        assert_eq!(pending.meta.build.console, "series-s");
        assert_eq!(pending.meta.fg.multiplier, Some(2));
        assert!(pending.meta.env.iter().any(|e| e.key == "LARP_TEST_BENCH"));
        assert!(pending.meta.env.iter().all(|e| e.key.starts_with("LARP_")));
        assert_eq!(
            pending.settings_path,
            Some(settings::path(&config.paths.data_dir))
        );
        let meta =
            fs::read_to_string(pending_dir(temp.path()).join(format!("{}.json", pending.id)))
                .unwrap();
        assert!(meta.contains("LARP_TEST_BENCH") && !meta.contains("NOT_LARP"));
        config.session_settings = Some(temp.path().join("session.ini"));
        let other = begin(temp.path(), &config, &hardware, &saved, false).unwrap();
        assert_eq!(other.settings_path, config.session_settings);
    }

    #[test]
    fn history_entries_from_before_the_extension_still_load() {
        let temp = tempfile::tempdir().unwrap();
        let path = history_path(temp.path());
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            r#"{"version":1,"sessions":[{"id":"7","name":null,"startedAt":1700000000,
            "durationSeconds":600,"outcome":"exited","exitCode":0,"launcherVersion":"1.5.0",
            "hardware":{"gpu":"Radeon"},"settings":[{"key":"launch.vsync","value":"on"}],
            "stats":{"frames":600,"measuredSeconds":6.0,"pausedSeconds":0.0,"avgFps":100.0,
            "peakFps":100.0,"minFps":100.0,"low1Fps":100.0,"low01Fps":100.0,
            "frameTimeMedianMs":10.0,"frameTimeP99Ms":10.0,"longestFrameMs":10.0,"stutters":0},
            "series":[100.0],"seriesStepSeconds":1.0}]}"#,
        )
        .unwrap();
        let sessions = list_in(temp.path());
        assert_eq!(sessions.len(), 1);
        let session = &sessions[0];
        assert_eq!(session.start_settings, vec![setting("launch.vsync", "on")]);
        assert!(session.end_settings.is_empty() && session.changes.is_empty());
        assert!(!session.changed_during_run && session.segments.is_empty());
        assert_eq!(session.build, Build::default());
        assert_eq!(session.fg, Fg::default());
        assert_eq!(session.pipelines_compiling, None);
        let stats = session.stats.as_ref().unwrap();
        assert_eq!((stats.segment_index, stats.displayed_fps), (0, None));
        // Appending keeps working, and the old entry exports with empty new columns.
        append(temp.path(), session_with_stats(8), false).unwrap();
        let csv = to_csv(&list_in(temp.path()));
        assert_eq!(csv.lines().count(), 3);
    }

    fn session_with_stats(id: u64) -> Session {
        let mut full = session(id, Outcome::Exited);
        full.stats = summarize(&[10_000; 600]).stats;
        full
    }

    /// A minimal RFC 4180 reader for the exports.
    fn read_csv(text: &str) -> Vec<Vec<String>> {
        let mut rows = Vec::new();
        let (mut row, mut cell, mut quoted) = (Vec::new(), String::new(), false);
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            match (c, quoted) {
                ('"', true) if chars.peek() == Some(&'"') => {
                    cell.push('"');
                    chars.next();
                }
                ('"', _) => quoted = !quoted,
                (',', false) => row.push(std::mem::take(&mut cell)),
                ('\r', false) => {}
                ('\n', false) => {
                    row.push(std::mem::take(&mut cell));
                    rows.push(std::mem::take(&mut row));
                }
                (c, _) => cell.push(c),
            }
        }
        assert!(cell.is_empty() && row.is_empty(), "no trailing partial row");
        rows
    }

    #[test]
    fn csv_has_one_wide_row_per_run_with_start_and_end_setting_columns() {
        let mut first = session_with_stats(1);
        first.outcome = Outcome::Crashed;
        first.exit_code = Some(-1);
        first.name = Some("=evil, \"quoted\"".into());
        first.hardware.gpu = Some("Radeon, Pro".into());
        first.fg = Fg {
            backend: Some("mvfg".into()),
            multiplier: Some(2),
        };
        first.build = Build {
            launcher: "1.5.0".into(),
            larp: Some("abc".into()),
            commit: None,
            console: "series-x".into(),
        };
        first.pipelines_compiling = Some(false);
        first.changed_during_run = true;
        first.changes = vec![Change {
            at_seconds: 5.5,
            key: "reflex".into(),
            from: "off".into(),
            to: "on".into(),
        }];
        first.segments = vec![];
        first.start_settings = vec![setting("launch.vsync", "off"), setting("reflex", "off")];
        first.end_settings = vec![setting("launch.vsync", "off"), setting("reflex", "on")];
        let mut second = session(2, Outcome::Exited);
        second.start_settings = vec![setting("launch.vsync", "on"), setting("name", "x")];
        let csv = to_csv(&[first, second]);
        let rows = read_csv(&csv);
        assert_eq!(rows.len(), 3);
        let header = &rows[0];
        assert_eq!(&header[..CSV_COLUMNS.len()], CSV_COLUMNS);
        assert_eq!(
            &header[CSV_COLUMNS.len()..],
            [
                "start.launch.vsync",
                "start.name",
                "start.reflex",
                "end.launch.vsync",
                "end.reflex"
            ]
        );
        assert!(rows.iter().all(|row| row.len() == header.len()));
        assert!(!csv.contains("readme") && csv.ends_with("\r\n"));
        let col = |name: &str| header.iter().position(|h| h == name).unwrap();
        let (a, b) = (&rows[1], &rows[2]);
        assert_eq!(a[col("id")], "1");
        assert_eq!(a[col("startedAt")], "2023-11-14T22:13:21Z");
        assert_eq!(
            (a[col("outcome")].as_str(), a[col("exitCode")].as_str()),
            ("crashed", "-1")
        );
        assert_eq!(a[col("changedDuringRun")], "true");
        assert_eq!(
            (
                a[col("changeCount")].as_str(),
                a[col("segmentCount")].as_str()
            ),
            ("1", "0")
        );
        assert_eq!(a[col("avgFps")], "100");
        assert_eq!(a[col("low1PercentileFps")], "100");
        assert_eq!(a[col("displayedFps")], "");
        assert_eq!(
            (
                a[col("fgBackend")].as_str(),
                a[col("fgMultiplier")].as_str()
            ),
            ("mvfg", "2")
        );
        assert_eq!(a[col("gpu")], "Radeon, Pro");
        assert_eq!(
            (
                a[col("larp")].as_str(),
                a[col("commit")].as_str(),
                a[col("console")].as_str()
            ),
            ("abc", "", "series-x")
        );
        assert_eq!(a[col("pipelinesCompiling")], "false");
        assert_eq!(a[col("name")], "'=evil, \"quoted\"");
        assert_eq!(
            (
                a[col("start.reflex")].as_str(),
                a[col("end.reflex")].as_str()
            ),
            ("off", "on")
        );
        // A run without stats, end settings or a name leaves them empty.
        assert_eq!(b[col("avgFps")], "");
        assert_eq!(b[col("frames")], "");
        assert_eq!(b[col("pipelinesCompiling")], "");
        assert_eq!(
            (b[col("start.name")].as_str(), b[col("end.reflex")].as_str()),
            ("x", "")
        );
        assert_eq!(
            csv_cells(&session(3, Outcome::Exited)).len(),
            CSV_COLUMNS.len()
        );
    }

    #[test]
    fn the_changes_csv_has_one_row_per_change() {
        let mut one = session(1, Outcome::Exited);
        one.changes = vec![
            Change {
                at_seconds: 5.5,
                key: "reflex".into(),
                from: "off".into(),
                to: "on".into(),
            },
            Change {
                at_seconds: 9.0,
                key: "text, key".into(),
                from: "=1".into(),
                to: "a\nb".into(),
            },
        ];
        let rows = read_csv(&to_changes_csv(&[one, session(2, Outcome::Exited)]));
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], CHANGES_COLUMNS);
        assert_eq!(
            rows[1],
            ["1", "2023-11-14T22:13:21Z", "5.5", "reflex", "off", "on"]
        );
        assert_eq!(rows[2][3..], ["text, key", "'=1", "a\nb"]);
        assert_eq!(
            read_csv(&to_changes_csv(&[session(2, Outcome::Exited)])).len(),
            1
        );
    }

    fn json_paths(value: &serde_json::Value, prefix: &str, out: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(map) => {
                for (key, inner) in map {
                    let path = if prefix.is_empty() {
                        key.clone()
                    } else {
                        format!("{prefix}.{key}")
                    };
                    out.push(path.clone());
                    if path != "segments[].stats" {
                        json_paths(inner, &path, out);
                    }
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    json_paths(item, &format!("{prefix}[]"), out);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn the_json_readme_defines_every_exported_field_and_csv_column() {
        let mut full = session_with_stats(1);
        full.name = Some("n".into());
        full.exit_code = Some(0);
        full.end_settings = full.start_settings.clone();
        full.changes = vec![Change {
            at_seconds: 1.0,
            key: "k".into(),
            from: "a".into(),
            to: "b".into(),
        }];
        full.segments = vec![Segment {
            index: 0,
            start_seconds: 0.0,
            end_seconds: 1.0,
            reason: Reason::Start,
            stats: full.stats.clone(),
        }];
        full.env = vec![setting("LARP_X", "1")];
        full.mods = vec!["m.asi".into()];
        full.fg = Fg {
            backend: Some("dlss".into()),
            multiplier: Some(2),
        };
        full.build = Build {
            launcher: "1".into(),
            larp: Some("l".into()),
            commit: Some("c".into()),
            console: "series-x".into(),
        };
        full.pipelines_compiling = Some(true);
        full.exclusions = vec![Exclusion {
            segment_index: 0,
            start_seconds: 0.0,
            end_seconds: 0.5,
            reason: ExclusionReason::Manual,
        }];
        full.stats.as_mut().unwrap().displayed_fps = Some(1.0);
        let mut text = Vec::new();
        json_paths(&serde_json::to_value(&full).unwrap(), "", &mut text);
        let fields = readme()["fields"].as_object().unwrap().clone();
        for path in &text {
            let doc = fields
                .get(path)
                .unwrap_or_else(|| panic!("{path} is not in the readme"));
            assert!(doc.as_str().is_some_and(|d| d.len() > 10), "{path}");
        }
        for key in fields.keys() {
            assert!(
                text.contains(key),
                "readme describes {key}, which is not exported"
            );
        }
        let csv = readme()["csvColumns"].as_object().unwrap().clone();
        for column in CSV_COLUMNS {
            assert!(csv.contains_key(*column), "{column}");
        }
        assert!(csv.contains_key("start.<key>") && csv.contains_key("end.<key>"));
        assert_eq!(csv.len(), CSV_COLUMNS.len() + 2);
        let readme = readme();
        for section in [
            "about",
            "gameFps",
            "lows",
            "segmentsAndPauses",
            "mixedConfigurations",
            "outcomes",
            "privacy",
        ] {
            assert!(readme.get(section).is_some(), "{section}");
        }
        assert!(readme["lows"]["low1PercentileFps and low01PercentileFps"].is_string());
    }

    #[test]
    fn the_json_export_leads_with_its_readme() {
        let bytes = to_json(&[session_with_stats(1)]).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["format"], "vodka-benchmark");
        assert_eq!(value["version"], 3);
        assert!(value["exportedAt"].as_str().unwrap().ends_with('Z'));
        assert!(value["readme"]["fields"]["stats.low1Fps"].is_string());
        assert_eq!(
            value["sessions"][0]["startSettings"][0]["key"],
            "launch.vsync"
        );
        assert!(value["sessions"][0].get("settings").is_none());
    }

    #[test]
    fn json_uses_null_for_f9_lows_before_their_minimum_frame_counts() {
        let mut short = session(1, Outcome::Exited);
        short.stats = summarize(&[20_000; 84]).stats;
        let value: serde_json::Value =
            serde_json::from_slice(&to_json(&[short]).unwrap()).unwrap();
        assert!(value["sessions"][0]["stats"]["low1Fps"].is_null());
        assert!(value["sessions"][0]["stats"]["low01Fps"].is_null());
        assert_eq!(value["sessions"][0]["stats"]["low1PercentileFps"], 50.0);
    }

    #[test]
    fn legacy_zero_lows_export_as_missing_in_json_and_csv() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("base");
        append(&base, session_with_stats(1), false).unwrap();
        let path = history_path(&base);
        let mut history: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        history["sessions"][0]["stats"]["low1Fps"] = serde_json::json!(0.0);
        history["sessions"][0]["stats"]["low01Fps"] = serde_json::json!(0.0);
        fs::write(&path, serde_json::to_vec(&history).unwrap()).unwrap();

        let json_path = temp.path().join("out.json");
        export_in(&base, &json_path, &[], "json").unwrap();
        let exported: serde_json::Value =
            serde_json::from_slice(&fs::read(json_path).unwrap()).unwrap();
        assert!(exported["sessions"][0]["stats"]["low1Fps"].is_null());
        assert!(exported["sessions"][0]["stats"]["low01Fps"].is_null());

        let csv_path = temp.path().join("out.csv");
        export_in(&base, &csv_path, &[], "csv").unwrap();
        let rows = read_csv(&fs::read_to_string(csv_path).unwrap());
        let col = |name: &str| rows[0].iter().position(|header| header == name).unwrap();
        assert_eq!(rows[1][col("low1Fps")], "");
        assert_eq!(rows[1][col("low01Fps")], "");
    }

    #[test]
    fn dates_are_iso_8601_utc() {
        assert_eq!(iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso8601(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(iso8601(1_700_000_000), "2023-11-14T22:13:20Z");
    }

    #[test]
    fn export_writes_json_and_csv_for_the_selection() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("base");
        for id in 1..=3 {
            append(&base, session(id, Outcome::Exited), false).unwrap();
        }
        let out = temp.path().join("out.json");
        export_in(&base, &out, &["2".into()], "json").unwrap();
        let value: serde_json::Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
        assert_eq!(value["format"], "vodka-benchmark");
        assert_eq!(value["version"], 3);
        assert_eq!(value["sessions"].as_array().unwrap().len(), 1);
        assert_eq!(value["sessions"][0]["id"], "2");
        assert_eq!(value["sessions"][0]["outcome"], "exited");
        assert!(value["sessions"][0]["hardware"]["ramGb"].is_null());
        export_in(&base, &out, &[], "json").unwrap();
        let value: serde_json::Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
        assert_eq!(value["sessions"].as_array().unwrap().len(), 3);
        let csv = temp.path().join("out.csv");
        export_in(&base, &csv, &[], "csv").unwrap();
        assert_eq!(fs::read_to_string(&csv).unwrap().lines().count(), 4);
        assert!(export_in(&base, &csv, &["9".into()], "csv").is_err());
        let changes = temp.path().join("changes.csv");
        export_in(&base, &changes, &[], "changes-csv").unwrap();
        assert_eq!(fs::read_to_string(&changes).unwrap().lines().count(), 1);
        assert!(export_in(&base, &csv, &[], "xml").is_err());
        assert!(export_in(&base, Path::new("relative.csv"), &[], "csv").is_err());
    }

    fn pending(base: &Path) -> Pending {
        create(
            base,
            hardware(),
            vec![Entry {
                key: "launch.rt".into(),
                value: "hardware".into(),
            }],
        )
        .unwrap()
    }

    fn write_frames(pending: &Pending, count: usize) {
        let mut text = String::from("# start\n");
        for _ in 0..count {
            text.push_str("10000\n");
        }
        fs::write(pending.frames_path(), text).unwrap();
    }

    #[test]
    fn a_dropped_pending_session_leaves_nothing_behind() {
        let temp = tempfile::tempdir().unwrap();
        let pending = pending(temp.path());
        let dir = pending_dir(temp.path());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 3);
        drop(pending);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    }

    #[test]
    fn recording_summarizes_on_the_final_poll_and_deletes_the_raw_file() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        let p = pending(base);
        write_frames(&p, 6000);
        let frames = p.frames_path();
        let start = Instant::now();
        let mut recording = Recording::start(p, false, start);
        assert!(!recording.observe(start + Duration::from_secs(20), &Ok(None), false));
        assert!(!recording.observe(start + Duration::from_secs(45), &Ok(None), false));
        let done = Ok(Some(ExitStatus::default()));
        assert!(recording.observe(start + Duration::from_secs(70), &done, false));
        let sessions = list_in(base);
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].duration_seconds, 70);
        assert_eq!(sessions[0].outcome, Outcome::Exited);
        assert_eq!(sessions[0].stats.as_ref().unwrap().avg_fps, 100.0);
        assert!(!frames.exists());
        assert_eq!(fs::read_dir(pending_dir(base)).unwrap().count(), 0);
    }

    #[test]
    fn a_short_stopped_run_is_discarded_and_a_short_crash_is_kept() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        let start = Instant::now();
        let mut stopped = Recording::start(pending(base), false, start);
        let done = Ok(Some(ExitStatus::default()));
        assert!(!stopped.observe(start + Duration::from_secs(5), &done, true));
        assert!(list_in(base).is_empty());
        assert_eq!(fs::read_dir(pending_dir(base)).unwrap().count(), 0);
        let mut crashed = Recording::start(pending(base), false, start);
        let bad = Ok(Some(ExitStatus::from_raw(256)));
        assert!(crashed.observe(start + Duration::from_secs(3), &bad, false));
        let sessions = list_in(base);
        assert_eq!(sessions[0].outcome, Outcome::Crashed);
        assert!(sessions[0].stats.is_none());
    }

    #[test]
    fn wrapped_setup_and_sleep_are_excluded_and_an_unstarted_guest_records_nothing() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut recording = Recording::start(pending(base), true, start);
        recording.observe(at(20), &Ok(None), false);
        recording.guest_started(at(25));
        recording.observe(at(35), &Ok(None), false);
        recording.observe(at(7235), &Ok(None), false); // sleep
        assert!(recording.observe(at(7242), &Ok(Some(ExitStatus::default())), false));
        assert_eq!(list_in(base)[0].duration_seconds, 17);

        let mut never = Recording::start(pending(base), true, start);
        let bad = Ok(Some(ExitStatus::from_raw(256)));
        assert!(!never.observe(at(30), &bad, false));
        assert_eq!(list_in(base).len(), 1);
        assert_eq!(fs::read_dir(pending_dir(base)).unwrap().count(), 0);
    }

    fn backdate(base: &Path, id: &str, secs: u64) {
        let when = SystemTime::now() - Duration::from_secs(secs);
        for file in files(&pending_dir(base), id) {
            if let Ok(f) = File::options().write(true).open(&file) {
                let _ = f.set_modified(when);
            }
        }
    }

    #[test]
    fn an_orphaned_pending_file_is_recovered_as_interrupted() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        let p = pending(base);
        write_frames(&p, 12_000); // 120 s of frames
        let id = p.id.clone();
        // A running launcher holds the lock: nothing is recovered.
        assert!(!recover(base));
        let mut recording = Recording::start(p, false, Instant::now());
        recording.pending.meta.duration_seconds = 100;
        recording.pending.write_meta().unwrap();
        // The launcher dies: its lock is released, the files stay.
        drop(recording);
        // Written a moment ago: the game may still be running.
        assert!(!recover(base));
        assert!(list_in(base).is_empty());
        backdate(base, &id, 3600);
        assert!(recover(base));
        let sessions = list_in(base);
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].outcome, Outcome::Interrupted);
        assert_eq!(sessions[0].duration_seconds, 120);
        assert_eq!(sessions[0].stats.as_ref().unwrap().frames, 12_000);
        assert_eq!(fs::read_dir(pending_dir(base)).unwrap().count(), 0);
        assert!(!recover(base));
    }

    #[test]
    fn recovery_never_takes_a_session_a_live_launcher_holds() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        let p = pending(base);
        write_frames(&p, 12_000);
        backdate(base, &p.id, 3600);
        let live = Recording::start(p, false, Instant::now());
        assert!(!recover(base));
        assert_eq!(fs::read_dir(pending_dir(base)).unwrap().count(), 3);
        drop(live);
    }

    #[test]
    fn recovery_skips_short_orphans_and_leaves_an_unwritable_history_alone() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        let p = pending(base);
        write_frames(&p, 100); // one second
        let id = p.id.clone();
        drop(Recording::start(p, false, Instant::now()));
        backdate(base, &id, 3600);
        assert!(!recover(base));
        assert!(list_in(base).is_empty());
        assert_eq!(fs::read_dir(pending_dir(base)).unwrap().count(), 0);

        let p = pending(base);
        write_frames(&p, 12_000);
        let id = p.id.clone();
        drop(Recording::start(p, false, Instant::now()));
        backdate(base, &id, 3600);
        let history = history_path(base);
        let future = br#"{"version":9}"#;
        fs::write(&history, future).unwrap();
        assert!(!recover(base));
        assert_eq!(fs::read(&history).unwrap(), future);
        assert_eq!(fs::read_dir(pending_dir(base)).unwrap().count(), 3);
    }

    #[test]
    fn snapshot_has_effective_values_and_no_personal_data() {
        let mut config = Config::default();
        config.launch.vsync = true;
        config.launch.mip_bias = Some(-0.5);
        config
            .launch
            .custom_env
            .insert("SECRET".into(), "hunter2".into());
        config.launch.mfg_unlocker = PathBuf::from("C:/Users/someone/unlocker.dll");
        let saved: Values = settings::SETTINGS
            .iter()
            .filter(|d| !d.ini_only() && !d.at_launch())
            .take(1)
            .map(|d| (d.key.to_owned(), "high".to_owned()))
            .collect();
        let entries = snapshot_settings(&config, &saved);
        let get = |key: &str| {
            entries
                .iter()
                .find(|e| e.key == key)
                .map(|e| e.value.as_str())
        };
        assert_eq!(get("launch.vsync"), Some("on"));
        assert_eq!(get("launch.asyncCompute"), Some("on"));
        assert_eq!(get("launch.mipBias"), Some("-0.5"));
        assert_eq!(get("launch.streamBudget"), Some("default"));
        assert_eq!(get("launch.graphicsPreset"), Some("default"));
        assert_eq!(get("launch.resolution"), Some("default"));
        let first = settings::SETTINGS
            .iter()
            .find(|d| !d.ini_only() && !d.at_launch())
            .unwrap();
        assert_eq!(get(first.key), Some("high"));
        let text = serde_json::to_string(&entries).unwrap();
        for private in ["hunter2", "SECRET", "someone", "unlocker", "customEnv"] {
            assert!(!text.contains(private), "{private}");
        }
    }

    #[test]
    fn begin_respects_the_toggle_and_a_user_supplied_frame_time_file() {
        let temp = tempfile::tempdir().unwrap();
        let hardware = crate::hardware::detect();
        let mut config = Config::default();
        let saved = Values::new();
        assert!(begin(temp.path(), &config, &hardware, &saved, false).is_some());
        assert!(begin(temp.path(), &config, &hardware, &saved, true).is_none());
        config
            .launch
            .custom_env
            .insert("larp_frametimes".into(), "x".into());
        assert!(begin(temp.path(), &config, &hardware, &saved, false).is_none());
        config.launch.custom_env.clear();
        config.launch.record_performance = false;
        assert!(begin(temp.path(), &config, &hardware, &saved, false).is_none());
    }
}
