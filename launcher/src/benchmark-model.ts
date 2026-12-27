import type {
  BenchChange, BenchExportFormat, BenchSegment, BenchSession, BenchSetting, BenchStats,
} from './api/benchmark'

// Pure helpers for the Benchmark page: normalizing records, sorting, comparison,
// run-to-run diffs, text and chart geometry. Nothing here touches the DOM or the
// translation catalog.

export type BenchFilter = 'all' | 'crashed'
export type BenchSort = 'newest' | 'fps' | 'longest'

export const PAGE_SIZE = 30
export const MIN_COMPARE = 2
export const MAX_COMPARE = 4
/** Runs shorter than this are too brief to compare against a longer one. */
export const MIN_COMPARABLE_SECONDS = 300

const BRANDS: Record<string, string> = {
  fsr: 'FSR', dlss: 'DLSS', xess: 'XeSS', mvfg: 'MVFG', nis: 'NIS', cas: 'CAS', rcas: 'RCAS', taau: 'TAAU',
}

/** Brand names stay as they are in every language. Anything else goes to the caller's translator. */
export function valueText(value: string, translate: (value: string) => string = text => text): string {
  return BRANDS[value.toLowerCase()] ?? translate(value)
}

// ---------------------------------------------------------------------------
// Records from the backend. Builds that predate a field leave it out.

type Raw = Record<string, unknown>
const isObject = (value: unknown): value is Raw => !!value && typeof value === 'object' && !Array.isArray(value)
const text = (value: unknown): string | null => typeof value === 'string' ? value : null
const finite = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null
// A stored zero is a record from before the field existed: no real run has a 0 FPS percentile low.
const positive = (value: unknown): number | null => { const n = finite(value); return n != null && n > 0 ? n : null }
const list = (value: unknown): unknown[] => Array.isArray(value) ? value : []

function normalizeSettings(value: unknown): BenchSetting[] {
  return list(value).filter(isObject)
    .map(item => ({ key: text(item.key) ?? '', value: text(item.value) ?? '' }))
    .filter(item => item.key)
}

function normalizeStats(value: unknown): BenchStats | null {
  if (!isObject(value)) return null
  const n = (key: string) => finite(value[key]) ?? 0
  return {
    frames: n('frames'), measuredSeconds: n('measuredSeconds'), pausedSeconds: n('pausedSeconds'), excludedSeconds: n('excludedSeconds'),
    avgFps: n('avgFps'), peakFps: n('peakFps'), minFps: n('minFps'),
    low1Fps: positive(value.low1Fps), low01Fps: positive(value.low01Fps),
    low1PercentileFps: positive(value.low1PercentileFps), low01PercentileFps: positive(value.low01PercentileFps),
    frameTimeMedianMs: n('frameTimeMedianMs'), frameTimeP99Ms: n('frameTimeP99Ms'), longestFrameMs: n('longestFrameMs'),
    stutters: n('stutters'), segmentIndex: n('segmentIndex'), displayedFps: finite(value.displayedFps),
  }
}

/** Fills in whatever an older or partial record leaves out, so the rest of the page can rely on the shape. */
export function normalizeSession(value: unknown): BenchSession {
  const raw: Raw = isObject(value) ? value : {}
  const hardware = isObject(raw.hardware) ? raw.hardware : {}
  const build = isObject(raw.build) ? raw.build : {}
  const fg = isObject(raw.fg) ? raw.fg : {}
  const stats = normalizeStats(raw.stats)
  const changes: BenchChange[] = list(raw.changes).filter(isObject).map(item => ({
    atSeconds: finite(item.atSeconds) ?? 0, key: text(item.key) ?? '', from: text(item.from), to: text(item.to),
  }))
  const segments: BenchSegment[] = list(raw.segments).filter(isObject).map((item, index) => ({
    index: finite(item.index) ?? index,
    startSeconds: finite(item.startSeconds) ?? 0,
    endSeconds: finite(item.endSeconds) ?? 0,
    reason: item.reason === 'settings-change' ? 'settings-change' : 'start',
    stats: normalizeStats(item.stats),
  }))
  const outcome = raw.outcome
  return {
    id: text(raw.id) ?? '',
    name: text(raw.name),
    startedAt: finite(raw.startedAt) ?? 0,
    durationSeconds: finite(raw.durationSeconds) ?? 0,
    outcome: outcome === 'stopped' || outcome === 'crashed' || outcome === 'interrupted' ? outcome : 'exited',
    exitCode: finite(raw.exitCode),
    hardware: {
      gpu: text(hardware.gpu), driver: text(hardware.driver), cpu: text(hardware.cpu),
      ramGb: finite(hardware.ramGb), vramGb: finite(hardware.vramGb), os: text(hardware.os),
      displayResolution: text(hardware.displayResolution),
    },
    // Pass 1 stored the launch snapshot as "settings".
    startSettings: normalizeSettings(raw.startSettings ?? raw.settings),
    endSettings: normalizeSettings(raw.endSettings),
    changes,
    changedDuringRun: raw.changedDuringRun === true || changes.length > 0 || segments.length > 1,
    segments,
    build: {
      launcher: text(build.launcher) ?? text(raw.launcherVersion) ?? '',
      larp: text(build.larp), commit: text(build.commit), console: text(build.console) ?? '',
    },
    env: normalizeSettings(raw.env),
    mods: list(raw.mods).filter((item): item is string => typeof item === 'string'),
    pipelinesCompiling: typeof raw.pipelinesCompiling === 'boolean' ? raw.pipelinesCompiling : null,
    fg: { backend: text(fg.backend), multiplier: finite(fg.multiplier) },
    stats,
    series: list(raw.series).filter((item): item is number => typeof item === 'number'),
    seriesStepSeconds: finite(raw.seriesStepSeconds) ?? 1,
    seriesBounds: list(raw.seriesBounds).filter((item): item is number => typeof item === 'number' && Number.isFinite(item)),
    seriesSegmentIndex: finite(raw.seriesSegmentIndex) ?? stats?.segmentIndex ?? 0,
    exclusions: list(raw.exclusions).filter(isObject).map(item => ({
      segmentIndex: finite(item.segmentIndex) ?? 0,
      startSeconds: finite(item.startSeconds) ?? 0,
      endSeconds: finite(item.endSeconds) ?? 0,
      reason: item.reason === 'included-range' ? 'included-range' : 'manual',
    })),
    editable: raw.editable === true,
  }
}

// ---------------------------------------------------------------------------
// Lists

export function filterSessions(sessions: BenchSession[], filter: BenchFilter): BenchSession[] {
  return filter === 'crashed' ? sessions.filter(session => session.outcome === 'crashed') : sessions.slice()
}

const byNewest = (a: BenchSession, b: BenchSession) => b.startedAt - a.startedAt || (a.id < b.id ? 1 : a.id > b.id ? -1 : 0)

export function sortSessions(sessions: BenchSession[], sort: BenchSort): BenchSession[] {
  const items = sessions.slice()
  if (sort === 'fps') {
    // Sessions without frame data have nothing to rank and go last.
    return items.sort((a, b) => (b.stats?.avgFps ?? -1) - (a.stats?.avgFps ?? -1) || byNewest(a, b))
  }
  if (sort === 'longest') return items.sort((a, b) => b.durationSeconds - a.durationSeconds || byNewest(a, b))
  return items.sort(byNewest)
}

export interface BenchSummary {
  count: number
  totalSeconds: number
  best: BenchSession | null
  latest: BenchSession | null
}

export function summarize(sessions: BenchSession[]): BenchSummary {
  let best: BenchSession | null = null
  let latest: BenchSession | null = null
  let totalSeconds = 0
  for (const session of sessions) {
    totalSeconds += Math.max(0, session.durationSeconds)
    if (session.stats && (!best || session.stats.avgFps > best.stats!.avgFps)) best = session
    if (!latest || session.startedAt > latest.startedAt) latest = session
  }
  return { count: sessions.length, totalSeconds, best, latest }
}

// ---------------------------------------------------------------------------
// Number and time formatting

export function formatNumber(value: number, language: string, digits = 1): string {
  return new Intl.NumberFormat(language, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value)
}

/** Whole numbers for the figures that are read at a glance, one decimal for the averages. */
export function formatFps(value: number, language: string, digits = 1): string {
  return formatNumber(Number.isFinite(value) ? value : 0, language, digits)
}

export function formatMs(value: number, language: string): string {
  return formatNumber(Number.isFinite(value) ? value : 0, language, 1)
}

/** A fixed English form for copied text: 1h 02m 03s, 32m 10s, 45s. */
export function compactDuration(seconds: number): string {
  const total = Math.max(0, Math.round(seconds))
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const rest = total % 60
  if (hours) return `${hours}h ${String(minutes).padStart(2, '0')}m ${String(rest).padStart(2, '0')}s`
  return minutes ? `${minutes}m ${String(rest).padStart(2, '0')}s` : `${rest}s`
}

/** The localized form for the page: units follow the language. */
export function formatDuration(seconds: number, language: string): string {
  const total = Math.max(0, Math.round(seconds))
  const unit = (value: number, name: 'hour' | 'minute' | 'second') =>
    new Intl.NumberFormat(language, { style: 'unit', unit: name, unitDisplay: 'narrow' }).format(value)
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const rest = total % 60
  const parts: string[] = []
  if (hours) parts.push(unit(hours, 'hour'))
  if (hours || minutes) parts.push(unit(minutes, 'minute'))
  if (!hours) parts.push(unit(rest, 'second'))
  return parts.join(' ')
}

/** Crash codes are easier to search for as hex. */
export function exitCodeText(code: number): string {
  return code < 0 || code > 0xffff ? '0x' + (code >>> 0).toString(16).toUpperCase().padStart(8, '0') : String(code)
}

export function sessionName(session: BenchSession): string | null {
  const name = session.name?.trim()
  return name ? name : null
}

export function settingOf(session: BenchSession, key: string): string | undefined {
  return session.startSettings.find(setting => setting.key === key)?.value
}

// ---------------------------------------------------------------------------
// Frame generation

export interface FrameGeneration {
  on: boolean
  backend: string | null
  multiplier: number | null
}

const OFF = new Set(['off', 'none', 'false', '0', ''])
const isOff = (value: string | null | undefined) => value == null || OFF.has(value.toLowerCase())

/** What the run actually used. Records without the structured field fall back to the launch setting. */
export function frameGeneration(session: BenchSession): FrameGeneration {
  const setting = settingOf(session, 'frame_generation')
  const fromSetting = setting && /^(\d+(?:\.\d+)?)x$/i.test(setting) ? Number.parseFloat(setting) : null
  const multiplier = session.fg.multiplier ?? fromSetting
  const backend = session.fg.backend && !isOff(session.fg.backend) ? session.fg.backend : null
  let on: boolean
  if (session.fg.multiplier != null) on = session.fg.multiplier > 1
  else if (session.fg.backend != null) on = backend != null
  else on = !isOff(setting) && setting !== 'default' && (fromSetting == null || fromSetting > 1)
  return { on, backend: on ? backend : null, multiplier: on ? multiplier : null }
}

/** Backend and multiplier as one short label: "mvfg 2x", "2x", "on". */
export function frameGenerationLabel(info: FrameGeneration, setting?: string): string {
  const parts = [info.backend && valueText(info.backend), info.multiplier != null && `${Number(info.multiplier.toFixed(2))}x`].filter(Boolean)
  if (parts.length) return parts.join(' ')
  return setting && !isOff(setting) ? setting : 'on'
}

function fgSignature(session: BenchSession): string {
  const info = frameGeneration(session)
  return info.on ? `${(info.backend ?? '').toLowerCase()}|${info.multiplier ?? ''}` : 'off'
}

export type FrameGenerationNote = 'on' | 'differs' | null

/** Which note the Compare panel shows: frame generation differs between the runs, or is on in all of them. */
export function compareFrameGenerationNote(sessions: BenchSession[]): FrameGenerationNote {
  if (!sessions.length) return null
  const signatures = new Set(sessions.map(fgSignature))
  if (signatures.size > 1) return 'differs'
  return frameGeneration(sessions[0]).on ? 'on' : null
}

// ---------------------------------------------------------------------------
// Headline, segments and changes

export interface BenchHeadline {
  resolution: string | null
  upscaler: string | null
  mode: string | null
  preset: string | null
  frameGeneration: string | null
}

export function headline(session: BenchSession): BenchHeadline {
  const launched = settingOf(session, 'launch.resolution')
  const resolution = launched && /^\d+x\d+$/.test(launched) ? launched : session.hardware.displayResolution
  const upscaler = settingOf(session, 'upscaler') ?? null
  const info = frameGeneration(session)
  const scaled = upscaler != null && !isOff(upscaler)
  return {
    resolution: resolution || null,
    upscaler: scaled ? upscaler : null,
    mode: scaled ? settingOf(session, 'upscaler_mode') ?? null : null,
    preset: settingOf(session, 'launch.graphicsPreset') ?? null,
    frameGeneration: info.on ? frameGenerationLabel(info, settingOf(session, 'frame_generation')) : null,
  }
}

/** True when anything about the settings moved during the run, so its figures mix configurations. */
export function changedMidSession(session: BenchSession): boolean {
  return session.changedDuringRun || session.changes.length > 0 || session.segments.length > 1
}

/** The segment whose figures lead the card: the picked one, otherwise the longest (the stored headline). */
export function shownSegmentIndex(session: BenchSession, picked: number | undefined): number {
  if (picked != null && session.segments.some(segment => segment.index === picked)) return picked
  return session.stats?.segmentIndex ?? session.segments[0]?.index ?? 0
}

/** Figures for the card. A picked segment replaces the headline, and may have no stats of its own. */
export function statsFor(session: BenchSession, picked: number | undefined): BenchStats | null {
  if (session.segments.length < 2 || picked == null) return session.stats
  const segment = session.segments.find(item => item.index === picked)
  return segment ? segment.stats : session.stats
}

export function longestSegmentIndex(session: BenchSession): number | null {
  return session.segments.length > 1 ? shownSegmentIndex(session, undefined) : null
}

/** Settings changes that happened at the same moment arrive together: one overlay apply, one file edit. */
export function groupChanges(changes: BenchChange[]): BenchChange[][] {
  const groups: BenchChange[][] = []
  for (const change of changes) {
    const last = groups[groups.length - 1]
    if (last && last[0].atSeconds === change.atSeconds) last.push(change)
    else groups.push([change])
  }
  return groups
}

// ---------------------------------------------------------------------------
// Copyable text

/** The shareable line. Labels stay English so that other people and tools can read it. */
export function summaryText(session: BenchSession, language: string): string {
  const head = headline(session)
  const info = frameGeneration(session)
  const setup = [
    head.resolution,
    head.upscaler && valueText(head.upscaler),
    head.mode && head.mode.charAt(0).toUpperCase() + head.mode.slice(1),
  ].filter(Boolean).join(' ')
  const fg = `FG ${info.on ? frameGenerationLabel(info, settingOf(session, 'frame_generation')) : 'off'}`
  const ended = session.exitCode != null && session.outcome === 'crashed'
    ? `${session.outcome} (exit ${exitCodeText(session.exitCode)})` : session.outcome
  const stats = session.stats
  const figures = stats ? [
    `Game FPS avg ${formatFps(stats.avgFps, language)}`,
    `1% low ${stats.low1Fps == null ? '—' : formatFps(stats.low1Fps, language)}`,
    `0.1% low ${stats.low01Fps == null ? '—' : formatFps(stats.low01Fps, language)}`,
    `peak ${formatFps(stats.peakFps, language, 0)}`,
    `min ${formatFps(stats.minFps, language, 0)}`,
  ] : ['No frame data']
  const name = sessionName(session)
  const line = ['VODKA Benchmark', name, session.hardware.gpu, setup || null, fg, ...figures,
    `${compactDuration(session.durationSeconds)}, ${ended}`]
    .filter((part): part is string => !!part).join(' | ')
  const edited = session.exclusions.length ? `${line} | manually filtered timeline` : line
  return changedMidSession(session) ? `${edited} | settings changed mid-session` : edited
}

// ---------------------------------------------------------------------------
// Comparison

export function percentDelta(base: number | null | undefined, value: number | null | undefined): number | null {
  if (base == null || value == null || !Number.isFinite(base) || !Number.isFinite(value) || base <= 0) return null
  return (value - base) / base * 100
}

/** An explicit sign, so that the direction never depends on color. */
export function formatDelta(percent: number, language: string): string {
  return new Intl.NumberFormat(language, {
    style: 'percent', signDisplay: 'exceptZero', minimumFractionDigits: 1, maximumFractionDigits: 1,
  }).format(Math.round(percent * 10) / 1000)
}

export function togglePick(selected: string[], id: string, max = MAX_COMPARE): string[] {
  if (selected.includes(id)) return selected.filter(item => item !== id)
  return selected.length >= max ? selected : [...selected, id]
}

export type CompareMetric = 'avgFps' | 'low1Fps' | 'low01Fps'
export const COMPARE_METRICS: CompareMetric[] = ['avgFps', 'low1Fps', 'low01Fps']

export interface CompareRow {
  metric: CompareMetric
  values: (number | null)[]
  /** Percent change against the first session. Null for the first one and where a value is missing. */
  deltas: (number | null)[]
  max: number
}

export function compareMetrics(sessions: BenchSession[]): CompareRow[] {
  return COMPARE_METRICS.map(metric => {
    const values = sessions.map(session => session.stats ? session.stats[metric] : null)
    const base = values[0]
    return {
      metric,
      values,
      deltas: values.map((value, index) => index === 0 ? null : percentDelta(base, value)),
      max: Math.max(0, ...values.filter((value): value is number => value != null)),
    }
  })
}

export type DiffGroup = 'setting' | 'hardware' | 'build' | 'fg' | 'mods' | 'env' | 'compiling' | 'close'

export interface SnapshotEntry {
  group: DiffGroup
  key: string
  value: string | null
}

const HARDWARE_KEYS = ['gpu', 'driver', 'cpu', 'ramGb', 'vramGb', 'os', 'displayResolution'] as const
const BUILD_KEYS = ['launcher', 'larp', 'commit', 'console'] as const

/** Everything about a run that can differ from another run, flat, in display order. Close settings are separate. */
export function snapshotEntries(session: BenchSession): SnapshotEntry[] {
  const entries: SnapshotEntry[] = []
  for (const { key, value } of session.startSettings) entries.push({ group: 'setting', key, value })
  for (const key of HARDWARE_KEYS) {
    const value = session.hardware[key]
    entries.push({ group: 'hardware', key, value: value == null || value === '' ? null : String(value) })
  }
  for (const key of BUILD_KEYS) entries.push({ group: 'build', key, value: session.build[key] || null })
  entries.push({ group: 'fg', key: 'backend', value: session.fg.backend })
  entries.push({ group: 'fg', key: 'multiplier', value: session.fg.multiplier == null ? null : `${session.fg.multiplier}x` })
  for (const name of session.mods) entries.push({ group: 'mods', key: name, value: 'on' })
  for (const { key, value } of session.env) entries.push({ group: 'env', key, value })
  entries.push({ group: 'compiling', key: 'pipelinesCompiling',
    value: session.pipelinesCompiling == null ? null : session.pipelinesCompiling ? 'yes' : 'no' })
  return entries
}

export interface CompareDifference {
  group: DiffGroup
  key: string
  values: (string | null)[]
  /** True where the value differs from the first session's. */
  changed: boolean[]
}

/** Keys the close snapshot differs on, against the same run's launch snapshot. */
export interface SnapshotChange {
  key: string
  start: string
  end: string
}

/** Launch against close, for keys both snapshots hold. Empty when the close snapshot is unknown or nothing moved. */
export function snapshotChanges(session: BenchSession): SnapshotChange[] {
  const end = new Map(session.endSettings.map(item => [item.key, item.value]))
  return session.startSettings
    .filter(item => end.has(item.key) && end.get(item.key) !== item.value)
    .map(item => ({ key: item.key, start: item.value, end: end.get(item.key)! }))
}

/** Only what differs between the sessions: settings, hardware, build, frame generation, mods, environment, then the close snapshots. */
export function compareDifferences(sessions: BenchSession[]): CompareDifference[] {
  if (sessions.length < 2) return []
  const rows: CompareDifference[] = []
  const add = (group: DiffGroup, key: string, values: (string | null)[]) => {
    if (values.every(value => value === values[0])) return
    rows.push({ group, key, values, changed: values.map(value => value !== values[0]) })
  }
  const snapshots = sessions.map(session => snapshotEntries(session))
  const order: DiffGroup[] = ['setting', 'hardware', 'build', 'fg', 'mods', 'env', 'compiling']
  for (const group of order) {
    const keys: string[] = []
    for (const entries of snapshots) for (const entry of entries) {
      if (entry.group === group && !keys.includes(entry.key)) keys.push(entry.key)
    }
    for (const key of keys) {
      add(group, key, snapshots.map(entries => entries.find(entry => entry.group === group && entry.key === key)?.value ?? null))
    }
  }
  const closing: string[] = []
  for (const session of sessions) for (const { key } of snapshotChanges(session)) if (!closing.includes(key)) closing.push(key)
  for (const key of closing) {
    add('close', key, sessions.map(session => session.endSettings.length
      ? session.endSettings.find(item => item.key === key)?.value ?? null : null))
  }
  return rows
}

// ---------------------------------------------------------------------------
// Against the previous run

/** The run before this one in time order, across the whole history rather than the filtered list. */
export function previousRun(sessions: BenchSession[], session: BenchSession): BenchSession | null {
  let best: BenchSession | null = null
  for (const other of sessions) {
    if (other.id === session.id) continue
    if (other.startedAt > session.startedAt || (other.startedAt === session.startedAt && other.id >= session.id)) continue
    if (!best || other.startedAt > best.startedAt || (other.startedAt === best.startedAt && other.id > best.id)) best = other
  }
  return best
}

export interface DiffRow {
  group: DiffGroup
  key: string
  from: string | null
  to: string | null
}

/** What changed from one run to another, over launch settings, hardware, build, frame generation, mods and environment. */
export function runChanges(from: BenchSession, to: BenchSession): DiffRow[] {
  const rows: DiffRow[] = []
  const a = snapshotEntries(from)
  const b = snapshotEntries(to)
  const order: DiffGroup[] = ['setting', 'fg', 'hardware', 'build', 'mods', 'env']
  for (const group of order) {
    const keys: string[] = []
    for (const entry of [...a, ...b]) if (entry.group === group && !keys.includes(entry.key)) keys.push(entry.key)
    for (const key of keys) {
      const before = a.find(entry => entry.group === group && entry.key === key)?.value ?? null
      const after = b.find(entry => entry.group === group && entry.key === key)?.value ?? null
      if (before !== after) rows.push({ group, key, from: before, to: after })
    }
  }
  return rows
}

export type Caveat = 'no-data' | 'gpu' | 'driver' | 'build' | 'frame-generation' | 'changed-previous' | 'changed-current' | 'short' | 'exclusions'

const differs = (a: string | null, b: string | null) => a != null && b != null && a !== b

/** Reasons the two runs' figures should not be read against each other. Empty when they are comparable. */
export function caveats(previous: BenchSession, current: BenchSession): Caveat[] {
  const found: Caveat[] = []
  if (!previous.stats || !current.stats) found.push('no-data')
  if (differs(previous.hardware.gpu, current.hardware.gpu)) found.push('gpu')
  if (differs(previous.hardware.driver, current.hardware.driver)) found.push('driver')
  if (BUILD_KEYS.some(key => differs(previous.build[key] || null, current.build[key] || null))) found.push('build')
  if (fgSignature(previous) !== fgSignature(current)) found.push('frame-generation')
  if (changedMidSession(previous)) found.push('changed-previous')
  if (changedMidSession(current)) found.push('changed-current')
  if (previous.exclusions.length || current.exclusions.length) found.push('exclusions')
  if (previous.durationSeconds < MIN_COMPARABLE_SECONDS || current.durationSeconds < MIN_COMPARABLE_SECONDS) found.push('short')
  return found
}

export interface RunDiff {
  previous: BenchSession
  /** Percent change of this run against the previous one. Null where either side has no figure. */
  avg: number | null
  low1: number | null
  low01: number | null
  caveats: Caveat[]
  rows: DiffRow[]
}

export function diffAgainstPrevious(sessions: BenchSession[], session: BenchSession): RunDiff | null {
  const previous = previousRun(sessions, session)
  if (!previous) return null
  const before = previous.stats
  const now = session.stats
  return {
    previous,
    avg: percentDelta(before?.avgFps, now?.avgFps),
    low1: percentDelta(before?.low1Fps, now?.low1Fps),
    low01: percentDelta(before?.low01Fps, now?.low01Fps),
    caveats: caveats(previous, session),
    rows: runChanges(previous, session),
  }
}

// ---------------------------------------------------------------------------
// Exports

/** vodka-benchmark-2026-05-17.csv, vodka-benchmark-2026-05-17-changes.csv, vodka-benchmark-2026-05-17.json */
export function exportFileName(format: BenchExportFormat, now: Date): string {
  const pad = (value: number) => String(value).padStart(2, '0')
  const date = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`
  return `vodka-benchmark-${date}${format === 'changes-csv' ? '-changes.csv' : format === 'csv' ? '.csv' : '.json'}`
}

// ---------------------------------------------------------------------------
// Chart geometry

export interface TimelineSelection {
  start: number
  end: number
}

export function keptTimelineRange(session: BenchSession): TimelineSelection | null {
  const duration = session.seriesBounds.at(-1) ?? 0
  if (duration <= 0) return null
  const ranges = session.exclusions.filter(range => range.segmentIndex === session.seriesSegmentIndex)
    .sort((a, b) => a.startSeconds - b.startSeconds)
  const kept: TimelineSelection[] = []
  let start = 0
  for (const range of ranges) {
    const end = Math.min(duration, range.startSeconds)
    if (start < end) kept.push({ start, end })
    start = Math.max(start, range.endSeconds)
  }
  if (start < duration) kept.push({ start, end: duration })
  return kept.length === 1 ? kept[0] : null
}

export function moveTimelineEndpoint(range: TimelineSelection, duration: number, endpoint: 'start' | 'end', seconds: number): TimelineSelection {
  const gap = Math.min(0.001, duration)
  const value = Math.min(duration, Math.max(0, Math.round(seconds * 1000) / 1000))
  return endpoint === 'start'
    ? { start: Math.min(value, range.end - gap), end: range.end }
    : { start: range.start, end: Math.max(value, range.start + gap) }
}

export function croppedTimelineChart(session: BenchSession): BenchSession {
  const range = session.exclusions.length ? keptTimelineRange(session) : null
  if (!range || session.seriesBounds.length !== session.series.length + 1) return session
  const first = session.seriesBounds.findIndex((_, index) =>
    index < session.series.length && session.seriesBounds[index + 1] > range.start)
  const last = session.seriesBounds.findIndex(bound => bound >= range.end) - 1
  if (first < 0 || last < first) return session
  const bounds = session.seriesBounds.slice(first, last + 2)
  bounds[0] = range.start
  bounds[bounds.length - 1] = range.end
  return { ...session, series: session.series.slice(first, last + 1), seriesBounds: bounds }
}

export interface Sparkline {
  line: string
  area: string
  low: number
  high: number
}

/** The closest plotted bucket and its approximate midpoint on the counted-time axis. */
export function sparkPoint(series: number[], step: number, fraction: number): { index: number, fps: number, seconds: number } | null {
  const values = series.filter(Number.isFinite)
  if (values.length < 2 || !Number.isFinite(step) || step <= 0 || !Number.isFinite(fraction)) return null
  const index = Math.round(Math.max(0, Math.min(1, fraction)) * (values.length - 1))
  return { index, fps: values[index], seconds: (index + 0.5) * step }
}

export function chartFraction(session: BenchSession, index: number): number {
  const bounds = session.seriesBounds
  const start = bounds[0] ?? 0
  const duration = (bounds.at(-1) ?? 0) - start
  return bounds.length === session.series.length + 1 && duration > 0
    ? ((bounds[index] + bounds[index + 1]) / 2 - start) / duration
    : index / Math.max(1, session.series.length - 1)
}

export function chartPoint(session: BenchSession, fraction: number): ReturnType<typeof sparkPoint> {
  if (!Number.isFinite(fraction) || session.series.length === 0) return null
  if (session.seriesBounds.length !== session.series.length + 1) {
    return sparkPoint(session.series, session.seriesStepSeconds, fraction)
  }
  const start = session.seriesBounds[0]
  const seconds = start + Math.max(0, Math.min(1, fraction)) * (session.seriesBounds.at(-1)! - start)
  let index = 0
  for (let i = 1; i < session.series.length; i++) {
    const middle = (session.seriesBounds[i] + session.seriesBounds[i + 1]) / 2
    const best = (session.seriesBounds[index] + session.seriesBounds[index + 1]) / 2
    if (Math.abs(middle - seconds) < Math.abs(best - seconds)) index = i
  }
  return { index, fps: session.series[index], seconds: (session.seriesBounds[index] + session.seriesBounds[index + 1]) / 2 }
}

/** Fits the series into a width by height box. The vertical range hugs the data, padded so that a flat run stays mid-height. */
export function sparkline(series: number[], width: number, height: number, pad = 2, fractions?: number[]): Sparkline | null {
  const values = series.filter(value => Number.isFinite(value))
  if (values.length < 2) return null
  const low = Math.min(...values)
  const high = Math.max(...values)
  const span = Math.max(high - low, high * 0.2, 1)
  const floor = Math.max(0, low - span * 0.1)
  const ceiling = high + span * 0.1
  const x = (index: number) => pad + (fractions?.[index] ?? index / (values.length - 1)) * (width - 2 * pad)
  const y = (value: number) => pad + (ceiling - value) * (height - 2 * pad) / (ceiling - floor)
  const round = (value: number) => Math.round(value * 100) / 100
  const points = values.map((value, index) => `${round(x(index))} ${round(y(value))}`)
  const line = 'M' + points.join(' L')
  const base = round(height - pad)
  return { line, area: `${line} L${round(x(values.length - 1))} ${base} L${round(x(0))} ${base} Z`, low, high }
}

export interface SparkMarker {
  /** Position across the chart box, 0 to 100, in the chart's own left-to-right direction. */
  percent: number
  /** What changed here. Empty for a segment boundary the settings file did not explain. */
  changes: BenchChange[]
  /** The segment that ends at this marker and the one that starts there. Null where the backend gave none. */
  before: BenchSegment | null
  after: BenchSegment | null
}

/**
 * The stored series covers the headline (longest) segment only, in counted time: no loading, no pauses, no other
 * segment. Segment times are on the frame timeline, so they cannot be scaled onto it. A boundary is therefore drawn
 * only where it touches the headline segment, at the left edge (the segment starts there) or the right edge (it ends
 * there). Other boundaries are listed in the details instead. Changes with no boundary on the frame timeline (older
 * game builds write no marks) are placed by wall-clock time, which is only meaningful for a run with one segment.
 */
export function sparkMarkers(session: BenchSession, width = 200, pad = 2): SparkMarker[] {
  const points = session.series.length
  if (points < 2) return []
  const place = (fraction: number) => {
    const clamped = Math.min(1, Math.max(0, fraction))
    return Math.round((pad + clamped * (width - 2 * pad)) / width * 10000) / 100
  }
  const groups = groupChanges(session.changes)
  const markers: SparkMarker[] = []
  const boundaries = session.segments.slice(1)
  const headlineIndex = session.seriesSegmentIndex
  boundaries.forEach((segment, index) => {
    const before = session.segments[index] ?? null
    let fraction: number
    if (segment.index === headlineIndex) fraction = 0
    else if (before && before.index === headlineIndex) fraction = 1
    else return
    markers.push({ percent: place(fraction), changes: groups[index] ?? [], before, after: segment })
  })
  if (session.segments.length < 2) {
    for (const group of groups.slice(boundaries.length)) {
      markers.push({ percent: place(group[0].atSeconds / Math.max(session.durationSeconds, 1)), changes: group, before: null, after: null })
    }
  }
  return markers.sort((a, b) => a.percent - b.percent)
}
