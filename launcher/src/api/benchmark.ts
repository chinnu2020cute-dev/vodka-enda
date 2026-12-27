import { invoke } from '@tauri-apps/api/core'

// The wire contract of the backend's perf_* commands. The page is called
// Benchmark, but the backend module, commands (perf_*), event (perf-changed)
// and config key (launch.recordPerformance) keep their original "perf" names.
// Dates are Unix seconds, except for the id, which is the start time in Unix
// milliseconds as a string. Seconds inside a session are measured from its start.
export type BenchOutcome = 'exited' | 'stopped' | 'crashed' | 'interrupted'

export interface BenchHardware {
  gpu: string | null
  driver: string | null
  cpu: string | null
  ramGb: number | null
  vramGb: number | null
  os: string | null
  displayResolution: string | null
}

export interface BenchStats {
  frames: number
  measuredSeconds: number
  pausedSeconds: number
  excludedSeconds: number
  avgFps: number
  peakFps: number
  minFps: number
  /** FPS of the mean frame time of the slowest 1% / 0.1% of frames, as the F9 overlay reports it. */
  low1Fps: number | null
  low01Fps: number | null
  /** FPS of the 99th / 99.9th percentile frame time, as CapFrameX and test-route.ps1 report it. Null in old records. */
  low1PercentileFps: number | null
  low01PercentileFps: number | null
  frameTimeMedianMs: number
  frameTimeP99Ms: number
  longestFrameMs: number
  stutters: number
  /** The segment these figures describe. */
  segmentIndex: number
  /** Presented pictures per second, when the game exported its present count. */
  displayedFps?: number | null
}

export interface BenchSetting {
  key: string
  value: string
}

export interface BenchChange {
  atSeconds: number
  key: string
  from: string | null
  to: string | null
}

export interface BenchSegment {
  index: number
  startSeconds: number
  endSeconds: number
  reason: 'start' | 'settings-change'
  stats: BenchStats | null
}

export interface BenchBuild {
  launcher: string
  larp: string | null
  commit: string | null
  console: string
}

export interface BenchFg {
  backend: string | null
  multiplier: number | null
}

export interface BenchExclusion {
  segmentIndex: number
  startSeconds: number
  endSeconds: number
  reason?: 'manual' | 'included-range'
}

export interface BenchSession {
  id: string
  name: string | null
  startedAt: number
  durationSeconds: number
  outcome: BenchOutcome
  exitCode: number | null
  hardware: BenchHardware
  /** The launch snapshot. */
  startSettings: BenchSetting[]
  /** The same keys read again when the game exited. Empty when unknown. */
  endSettings: BenchSetting[]
  changes: BenchChange[]
  changedDuringRun: boolean
  segments: BenchSegment[]
  build: BenchBuild
  env: BenchSetting[]
  mods: string[]
  pipelinesCompiling: boolean | null
  fg: BenchFg
  /** The headline: the longest segment's figures. */
  stats: BenchStats | null
  series: number[]
  seriesStepSeconds: number
  seriesBounds: number[]
  seriesSegmentIndex: number
  exclusions: BenchExclusion[]
  editable: boolean
}

export type BenchExportFormat = 'csv' | 'changes-csv' | 'json'

/** Newest first. Pass the result through normalizeSession: records from older builds lack newer fields. */
export const benchList = () => invoke<unknown[]>('perf_list')

export const benchRename = (id: string, name: string | null) =>
  invoke<void>('perf_rename', { id, name })

export const benchExclude = (id: string, exclusions: BenchExclusion[]) =>
  invoke<void>('perf_exclude', { id, exclusions })

export const benchInclude = (id: string, selection: BenchExclusion) =>
  invoke<void>('perf_include', { id, selection })

export const benchDelete = (ids: string[]) => invoke<void>('perf_delete', { ids })

export const benchClear = () => invoke<void>('perf_clear')

/** An empty id list exports every session. */
export const benchExport = (path: string, ids: string[], format: BenchExportFormat) =>
  invoke<void>('perf_export', { path, ids, format })
