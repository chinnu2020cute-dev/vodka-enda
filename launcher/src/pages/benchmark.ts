import {
  benchClear, benchDelete, benchExclude, benchInclude, benchExport, benchList, benchRename,
  type BenchChange, type BenchExportFormat, type BenchSession,
} from '../api/benchmark'
import { launchFields, icons } from '../controls'
import { confirmAction } from '../confirm'
import { flashCopied, setNotice } from '../feedback'
import { getLanguage, t } from '../i18n'
import {
  MAX_COMPARE, MIN_COMPARE, MIN_COMPARABLE_SECONDS, PAGE_SIZE, changedMidSession, compareDifferences,
  chartFraction, chartPoint, croppedTimelineChart, compareFrameGenerationNote, compareMetrics, diffAgainstPrevious, exitCodeText, exportFileName, filterSessions,
  formatDelta, formatDuration, formatFps, formatMs, frameGeneration, headline, longestSegmentIndex, normalizeSession,
  keptTimelineRange, moveTimelineEndpoint, sessionName, shownSegmentIndex, snapshotChanges, sortSessions, sparkMarkers, sparkline, statsFor,
  summarize, summaryText, togglePick, valueText,
  type BenchFilter, type BenchSort, type Caveat, type DiffGroup, type SparkMarker, type TimelineSelection,
} from '../benchmark-model'
import { compactGpuName, el, formatChoiceLabel, tx } from '../render'
import { saveConfig } from '../persistence'
import { state } from '../state'
import { esc, renderSwitch } from '../ui'
import { type Page, views } from '../views'
import { save } from '@tauri-apps/plugin-dialog'
import { settingCopy } from './settings/copy'
import './benchmark.css'

// The page keeps its own view state. The history itself lives in the backend.
const ui = {
  sessions: null as BenchSession[] | null,
  error: '' as string,
  filter: 'all' as BenchFilter,
  sort: 'newest' as BenchSort,
  compare: false,
  selected: [] as string[],
  expanded: new Set<string>(),
  timeline: new Set<string>(),
  rangeDrafts: new Map<string, TimelineSelection>(),
  rangeEndpoint: new Map<string, 'start' | 'end'>(),
  savingRanges: new Set<string>(),
  /** The segment a card shows, where the player picked one. Otherwise the longest. */
  segment: new Map<string, number>(),
  renaming: null as string | null,
  shown: PAGE_SIZE,
  request: 0,
  stale: false,
}

const LETTERS = ['A', 'B', 'C', 'D']

function redraw(): void {
  if (state.tab === 'Benchmark') views.renderPane()
}

// Whether the running game was launched with recording on. The backend decides that once, at launch.
let launchRecording: boolean | null = null

/** Called on every process status change, before the pane is redrawn. */
export function noteProcessStatus(active: boolean, wasActive: boolean, kind: string | undefined): void {
  if (!active) launchRecording = null
  else if (!wasActive) launchRecording = kind === 'play' ? !!state.config.launch.recordPerformance : null
}

/** Redraw for outside events, without discarding a label the player is typing. */
export function redrawBenchmark(): void {
  if (ui.renaming) ui.stale = true
  else redraw()
}

export async function refreshBenchmark(): Promise<void> {
  if (state.tab !== 'Benchmark') return
  const request = ++ui.request
  try {
    const sessions = (await benchList()).map(normalizeSession)
    if (request !== ui.request) return
    ui.sessions = sessions
    ui.error = ''
    const known = new Set(sessions.map(session => session.id))
    ui.selected = ui.selected.filter(id => known.has(id))
    for (const id of [...ui.segment.keys()]) if (!known.has(id)) ui.segment.delete(id)
    if (ui.renaming && !known.has(ui.renaming)) ui.renaming = null
  } catch (error) {
    if (request !== ui.request) return
    ui.error = String(error)
  }
  // Redrawing would discard text the player is typing.
  if (ui.renaming) ui.stale = true
  else redraw()
}

export function setRecording(on: boolean): void {
  state.config.launch.recordPerformance = on
  void saveConfig(`${t('Record benchmark history')}: ${on ? t('On') : t('Off')}`).catch(() => undefined)
  redrawBenchmark()
}

function recordingNow(): boolean {
  if (!state.process?.active || state.process.kind !== 'play') return false
  return launchRecording ?? !!state.config.launch.recordPerformance
}

function localeDate(seconds: number): string {
  return new Date(seconds * 1000).toLocaleString(getLanguage(), { dateStyle: 'medium', timeStyle: 'short' })
}

function optionalFps(value: number | null, language: string): string {
  return value == null ? '—' : formatFps(value, language)
}

function settingLabel(key: string): string {
  if (key.startsWith('launch.')) {
    const name = key.slice(7)
    const field = launchFields.find(item => item.key === name)
    if (field) return t(field.label)
    const words = name.replace(/([A-Z])/g, ' $1').toLowerCase()
    return words.charAt(0).toUpperCase() + words.slice(1)
  }
  const label = settingCopy[key]?.label ?? state.definitions.get(key)?.label
  return label ? t(label) : key
}

function valueLabel(value: string): string {
  if (value === 'on') return t('On')
  if (value === 'off') return t('Off')
  return valueText(value, formatChoiceLabel)
}

function hardwareRows(session: BenchSession): [string, string][] {
  const hw = session.hardware
  const rows: [string, string | null][] = [
    [t('Graphics'), hw.gpu],
    [t('Driver'), hw.driver],
    [t('CPU'), hw.cpu],
    [t('RAM'), hw.ramGb == null ? null : t('{0} GB', hw.ramGb)],
    [t('VRAM'), hw.vramGb == null ? null : t('{0} GB', hw.vramGb)],
    [t('OS'), hw.os],
    [t('Display resolution'), hw.displayResolution],
  ]
  return rows.filter((row): row is [string, string] => !!row[1])
}

function hardwareLabel(key: string): string {
  return ({
    gpu: t('Graphics'), driver: t('Driver'), cpu: t('CPU'), ramGb: t('RAM'), vramGb: t('VRAM'),
    os: t('OS'), displayResolution: t('Display resolution'),
  } as Record<string, string>)[key] ?? key
}

function buildLabel(key: string): string {
  return ({
    launcher: t('Launcher version'), larp: t('VODKA core version'), commit: t('Commit'), console: t('Console profile'),
  } as Record<string, string>)[key] ?? key
}

/** The row label for a snapshot entry, whatever group it belongs to. */
function diffLabel(group: DiffGroup, key: string): string {
  switch (group) {
    case 'setting': return settingLabel(key)
    case 'close': return t('At close: {0}', settingLabel(key))
    case 'hardware': return hardwareLabel(key)
    case 'build': return buildLabel(key)
    case 'fg': return key === 'backend' ? t('Frame generation backend') : t('Frame generation multiplier')
    case 'mods': return t('Mod: {0}', key)
    case 'env': return t('Environment: {0}', key)
    case 'compiling': return t('Pipelines still compiling')
  }
}

function diffValue(group: DiffGroup, key: string, value: string | null): string {
  if (value == null) return group === 'mods' ? t('Off') : '—'
  switch (group) {
    case 'setting':
    case 'close': return valueLabel(value)
    case 'mods': return t('On')
    case 'compiling': return value === 'yes' ? t('Yes') : t('No')
    case 'fg': return key === 'backend' ? valueText(value, formatChoiceLabel) : value
    default: return value
  }
}

/** key: old → new, with the arrow part of the translated sentence so that right-to-left languages can turn it. */
function changeLine(label: string, from: string, to: string): string {
  return t('{0}: {1} → {2}', label, from, to)
}

function outcomePill(session: BenchSession): string {
  const text = session.outcome === 'exited' ? t('Exited')
    : session.outcome === 'stopped' ? t('Stopped')
    : session.outcome === 'interrupted' ? t('Interrupted')
    : session.exitCode == null ? t('Crashed') : t('Crashed, exit code {0}', exitCodeText(session.exitCode))
  return `<span class="bench-pill" data-outcome="${session.outcome}"><span class="dot" aria-hidden="true"></span>${esc(text)}</span>`
}

function changedBadge(session: BenchSession): string {
  if (!changedMidSession(session)) return ''
  return `<span class="bench-pill" data-outcome="changed">${icons.warn}${tx('Settings changed mid-session')}</span>`
}

function chips(session: BenchSession): string {
  const head = headline(session)
  const items: string[] = []
  if (session.hardware.gpu) items.push(compactGpuName(session.hardware.gpu))
  if (head.resolution) items.push(valueLabel(head.resolution))
  if (head.upscaler) items.push([valueText(head.upscaler, formatChoiceLabel), head.mode && formatChoiceLabel(head.mode)].filter(Boolean).join(' '))
  if (head.preset) items.push(t('Preset: {0}', formatChoiceLabel(head.preset)))
  if (head.frameGeneration) items.push(t('Frame generation {0}', head.frameGeneration === 'on' ? t('On') : head.frameGeneration))
  return items.length ? `<ul class="bench-chips">${items.map(item => `<li><bdi>${esc(item)}</bdi></li>`).join('')}</ul>` : ''
}

function multiplierText(value: number): string {
  return String(Number(value.toFixed(2)))
}

/** Said on the card and in Compare whenever frame generation was on. */
function frameGenerationNote(session: BenchSession): string {
  const info = frameGeneration(session)
  if (!info.on) return ''
  const text = info.multiplier != null
    ? t('Frame generation was {0}x: displayed FPS is higher than the game FPS shown', multiplierText(info.multiplier))
    : t('Frame generation was on: displayed FPS is higher than the game FPS shown')
  return `<p class="runtime-detail bench-note">${esc(text)}</p>`
}

function positionOf(session: BenchSession, index: number): number {
  return session.segments.findIndex(segment => segment.index === index) + 1
}

// ---- Sparkline and its markers ----

function markerTip(session: BenchSession, marker: SparkMarker): string {
  const lang = getLanguage()
  const named = (segment: NonNullable<SparkMarker['before']>): string => {
    const stats = segment.stats
    const number = positionOf(session, segment.index)
    return stats
      ? t('Segment {0}: average {1}, 1% low {2}, 0.1% low {3}', number, formatFps(stats.avgFps, lang), optionalFps(stats.low1Fps, lang), optionalFps(stats.low01Fps, lang))
      : t('Segment {0}: not enough frames to measure', number)
  }
  const lines = marker.changes.map((change: BenchChange) =>
    `<li>${esc(changeLine(settingLabel(change.key), change.from == null ? '—' : valueLabel(change.from), change.to == null ? '—' : valueLabel(change.to)))}</li>`)
  const when = marker.changes.length ? t('Settings changed {0} into the run', formatDuration(marker.changes[0].atSeconds, lang)) : t('A new segment starts here')
  const segments = [marker.before, marker.after].filter((segment): segment is NonNullable<SparkMarker['before']> => !!segment)
  return `<strong>${esc(when)}</strong>
    ${lines.length ? `<ul>${lines.join('')}</ul>` : ''}
    ${segments.length ? `<ul class="bench-mark-segments">${segments.map(segment => `<li>${esc(named(segment))}</li>`).join('')}</ul>` : ''}`
}

function markers(session: BenchSession): string {
  const dir = document.documentElement.dir === 'rtl' ? 'rtl' : 'ltr'
  return sparkMarkers(session).map((marker, index) => {
    const edge = marker.percent < 20 ? 'start' : marker.percent > 80 ? 'end' : 'mid'
    const id = `bench-mark-${esc(session.id)}-${index}`
    const label = marker.changes.length
      ? t('Settings changed {0} into the run', formatDuration(marker.changes[0].atSeconds, getLanguage())) : t('A new segment starts here')
    return `<span class="bench-mark" data-edge="${edge}" style="inset-inline-start:${marker.percent}%">
      <button type="button" class="bench-mark-btn" id="${id}" aria-label="${esc(label)}" aria-describedby="${id}-tip"></button>
      <span class="bench-mark-tip" id="${id}-tip" role="tooltip"><span class="bench-mark-body" dir="${dir}">${markerTip(session, marker)}</span></span>
    </span>`
  }).join('')
}

function sparkSvg(session: BenchSession, shown: number): string {
  const duration = session.seriesBounds.at(-1) ?? 0
  const editing = session.editable && ui.timeline.has(session.id) && duration > 0
  const chart = editing ? session : croppedTimelineChart(session)
  const single = chart.series.length === 1 && (session.editable || chart !== session)
  const fractions = single ? [0, 1] : chart.series.map((_, index) => chartFraction(chart, index))
  const line = sparkline(single ? [chart.series[0], chart.series[0]] : chart.series, 200, 48, 2, fractions)
  if (!line) return ''
  const label = t('FPS over time, from {0} to {1}', formatFps(line.low, getLanguage(), 0), formatFps(line.high, getLanguage(), 0))
  const count = chart.series.filter(Number.isFinite).length
  const source = session.seriesSegmentIndex
  const dir = document.documentElement.dir === 'rtl' ? 'rtl' : 'ltr'
  const segment = shown !== source || (editing && session.exclusions.length)
    ? `<span class="bench-spark-segment">${esc(t('Original chart: segment {0}', positionOf(session, source)))}</span>` : ''
  const draft = timelineDraft(session)
  const start = 2 + 196 * draft.start / duration
  const end = 2 + 196 * draft.end / duration
  const selection = editing ? `<rect class="bench-selection" x="${start}" y="0" width="${end - start}" height="48"/>
    <line class="bench-range-line" data-range-line="start" x1="${start}" x2="${start}" y1="0" y2="48"/>
    <line class="bench-range-line" data-range-line="end" x1="${end}" x2="${end}" y1="0" y2="48"/>` : ''
  const clipId = `bench-selection-clip-${esc(session.id)}`
  const paths = `<path class="bench-spark-area" d="${line.area}"/><path class="bench-spark-line" d="${line.line}"/>`
  const drawing = editing ? `<defs><clipPath id="${clipId}"><rect class="bench-selection-clip" x="${start}" y="0" width="${end - start}" height="48"/></clipPath></defs>
    <g class="bench-spark-context">${paths}</g>${selection}<g clip-path="url(#${clipId})">${paths}</g>` : paths
  const handles = editing ? (['start', 'end'] as const).map(endpoint => {
    const seconds = draft[endpoint]
    const percent = 1 + 98 * seconds / duration
    return `<button type="button" class="bench-range-handle" id="bench-range-handle-${esc(session.id)}-${endpoint}" data-range-handle="${endpoint}" role="slider"
      aria-label="${endpoint === 'start' ? tx('Included range start') : tx('Included range end')}" aria-orientation="horizontal"
      aria-valuemin="0" aria-valuemax="${duration}" aria-valuenow="${seconds}" style="inset-inline-start:${percent}%"></button>
      <span class="bench-range-readout" data-range-readout="${endpoint}" style="inset-inline-start:${percent}%"><span dir="${dir}">${esc(rangeReadout(session, endpoint, seconds))}</span></span>`
  }).join('') : ''
  return `<svg class="bench-spark" viewBox="0 0 200 48" preserveAspectRatio="none" role="slider" tabindex="0"
      aria-label="${esc(label)}" aria-valuemin="1" aria-valuemax="${count}" aria-valuenow="1">
    ${drawing}</svg>
    ${handles}<span class="bench-spark-tip" hidden aria-hidden="true"><span dir="${dir}"></span></span>${editing || chart === session ? markers(session) : ''}${segment}`
}

function timelineDraft(session: BenchSession): TimelineSelection {
  return ui.rangeDrafts.get(session.id) ?? keptTimelineRange(session) ?? { start: 0, end: session.seriesBounds.at(-1) ?? 0 }
}

function rangeReadout(session: BenchSession, endpoint: 'start' | 'end', seconds: number): string {
  const duration = session.seriesBounds.at(-1) ?? 0
  const point = chartPoint(session, seconds / duration)
  const time = seconds.toLocaleString(getLanguage(), { minimumFractionDigits: 2, maximumFractionDigits: 2 })
  return `${endpoint === 'start' ? t('Start') : t('End')}: ${t('{0} s', time)} · ${point ? t('≈{0} FPS', formatFps(point.fps, getLanguage())) : t('No frame data')}`
}

// ---- Card ----

function statRow(session: BenchSession): string {
  const shown = shownSegmentIndex(session, ui.segment.get(session.id))
  const stats = statsFor(session, shown)
  if (!session.stats && session.segments.every(segment => !segment.stats)) return `<p class="bench-nodata">${tx('No frame data')}</p>
    <div class="bench-spark-slot" dir="ltr">${sparkSvg(session, shown)}</div>`
  const lang = getLanguage()
  const longest = longestSegmentIndex(session)
  const where = longest == null ? '' : ` · ${esc(shown === longest
    ? t('Segment {0} of {1} (longest)', positionOf(session, shown), session.segments.length)
    : t('Segment {0} of {1}', positionOf(session, shown), session.segments.length))}`
  const basis = `<p class="bench-basis" title="${tx('Counted once per game frame, before frame generation. The same count as the FPS in the title bar.')}">${tx('Game FPS (before frame generation)')}${where}</p>`
  if (!stats) {
    return `${basis}<p class="bench-nodata">${tx('Not enough frames in this segment to measure.')}</p>
      <div class="bench-spark-slot" dir="ltr">${sparkSvg(session, shown)}</div>`
  }
  const stat = (label: string, value: string, hint?: string) =>
    `<div><dt${hint ? ` title="${esc(hint)}"` : ''}>${esc(label)}</dt><dd>${esc(value)}</dd></div>`
  const displayed = stats.displayedFps != null && frameGeneration(session).on
    ? stat(t('Displayed FPS'), formatFps(stats.displayedFps, lang, 0), t('Pictures shown per second, including generated frames.')) : ''
  return `${basis}<div class="bench-main">
    <div class="bench-avg"><span class="bench-avg-value">${esc(formatFps(stats.avgFps, lang))}</span><span class="bench-avg-label">${tx('Average game FPS')}</span></div>
    <dl class="bench-stats">
      ${stat(t('1% low'), optionalFps(stats.low1Fps, lang), t('FPS of the mean frame time of the slowest 1% of frames, as the F9 overlay shows it.'))}
      ${stat(t('0.1% low'), optionalFps(stats.low01Fps, lang), t('FPS of the mean frame time of the slowest 0.1% of frames, as the F9 overlay shows it.'))}
      ${stat(t('Peak'), formatFps(stats.peakFps, lang, 0))}
      ${stat(t('Min'), formatFps(stats.minFps, lang, 0))}
      ${displayed}
    </dl>
    <div class="bench-spark-slot" dir="ltr">${sparkSvg(session, shown)}</div>
  </div>`
}

function detailRows(pairs: [string, string][]): string {
  return pairs.map(([label, value]) => `<div><dt>${esc(label)}</dt><dd><bdi>${esc(value)}</bdi></dd></div>`).join('')
}

function segmentPicker(session: BenchSession): string {
  if (session.segments.length < 2) return ''
  const lang = getLanguage()
  const shown = shownSegmentIndex(session, ui.segment.get(session.id))
  const id = esc(session.id)
  const buttons = session.segments.map((segment, position) => `<button type="button" class="seg-btn" role="radio"
    id="bench-segment-${id}-${segment.index}" data-action="bench-segment" data-id="${id}" data-value="${segment.index}"
    aria-checked="${segment.index === shown}" tabindex="${segment.index === shown ? 0 : -1}">${esc(t('Segment {0}', position + 1))}</button>`).join('')
  const current = session.segments.find(segment => segment.index === shown)
  const info = current ? [
    t('From {0} to {1}', formatDuration(current.startSeconds, lang), formatDuration(current.endSeconds, lang)),
    current.reason === 'settings-change' ? t('After a settings change') : t('Start of the run'),
  ].join(' · ') : ''
  return `<section class="bench-segments"><h4>${tx('Segments')}</h4>
    <div class="segmented" role="radiogroup" aria-label="${tx('Segment')}">${buttons}</div>
    <p class="runtime-detail">${esc(info)}</p>
    <p class="runtime-detail bench-note">${tx('Each settings change starts a new segment. The headline figures come from the longest one.')}</p>
  </section>`
}

function changesLog(session: BenchSession): string {
  if (!session.changes.length) return ''
  const lang = getLanguage()
  const rows = session.changes.map(change => `<li><span class="bench-time">${esc(formatDuration(change.atSeconds, lang))}</span>
    <span>${esc(changeLine(settingLabel(change.key), change.from == null ? '—' : valueLabel(change.from), change.to == null ? '—' : valueLabel(change.to)))}</span></li>`)
  return `<section class="bench-wide"><h4>${tx('Settings changed during the run')}</h4><ul class="bench-changes">${rows.join('')}</ul></section>`
}

function snapshotTable(session: BenchSession): string {
  const rows = snapshotChanges(session)
  if (!rows.length) return ''
  return `<section class="bench-wide"><h4>${tx('Settings at start and at close')}</h4>
    <div class="bench-table-wrap"><table class="bench-diff">
      <caption class="bench-sr">${tx('Settings that differ between the start and the close of the run')}</caption>
      <thead><tr><th scope="col">${tx('Setting')}</th><th scope="col">${tx('At start')}</th><th scope="col">${tx('At close')}</th></tr></thead>
      <tbody>${rows.map(row => `<tr><th scope="row">${esc(settingLabel(row.key))}</th>
        <td><bdi>${esc(diffValue('setting', row.key, row.start))}</bdi></td><td class="is-diff"><bdi>${esc(diffValue('setting', row.key, row.end))}</bdi></td></tr>`).join('')}</tbody>
    </table></div></section>`
}

function caveatText(caveat: Caveat): string {
  switch (caveat) {
    case 'no-data': return t('One of the runs has no frame data.')
    case 'gpu': return t('Different graphics card.')
    case 'driver': return t('Different driver version.')
    case 'build': return t('Different build of the launcher or the game.')
    case 'frame-generation': return t('Different frame generation.')
    case 'changed-previous': return t('Settings changed mid-session in the previous run.')
    case 'changed-current': return t('Settings changed mid-session in this run.')
    case 'exclusions': return t('Manual exclusions were applied; compare similar gameplay ranges.')
    case 'short': return t('A run is shorter than {0} minutes.', MIN_COMPARABLE_SECONDS / 60)
  }
}

function deltaText(percent: number | null): string {
  if (percent == null) return '—'
  return formatDelta(percent, getLanguage())
}

function previousRunSection(session: BenchSession): string {
  const diff = diffAgainstPrevious(ui.sessions ?? [], session)
  const heading = `<h4>${tx('Changed since previous run')}</h4>`
  if (!diff) return `<section class="bench-wide">${heading}<p class="runtime-detail">${tx('This is the first recorded run.')}</p></section>`
  const previous = diff.previous
  const tone = (percent: number | null) => percent == null || Math.abs(percent) < 0.05 ? 'same' : percent > 0 ? 'up' : 'down'
  const delta = (label: string, percent: number | null) =>
    `<div><dt>${esc(label)}</dt><dd class="bench-delta" data-tone="${tone(percent)}">${esc(deltaText(percent))}</dd></div>`
  const warning = diff.caveats.length
    ? `<div class="bench-warn" role="note"><strong>${icons.warn}${tx('These runs may not be comparable.')}</strong>
        <ul>${diff.caveats.map(caveat => `<li>${esc(caveatText(caveat))}</li>`).join('')}</ul></div>` : ''
  const rows = diff.rows.map(row => `<li>${esc(changeLine(diffLabel(row.group, row.key),
    diffValue(row.group, row.key, row.from), diffValue(row.group, row.key, row.to)))}</li>`)
  return `<section class="bench-wide">${heading}
    <p class="runtime-detail">${esc(t('Compared with the run from {0}', sessionName(previous) ?? localeDate(previous.startedAt)))}</p>
    ${warning}
    <dl class="bench-deltas">
      ${delta(t('Average vs previous run'), diff.avg)}
      ${delta(t('1% low vs previous run'), diff.low1)}
      ${delta(t('0.1% low vs previous run'), diff.low01)}
    </dl>
    ${rows.length ? `<ul class="bench-changes">${rows.join('')}</ul>` : `<p class="runtime-detail">${tx('Settings, hardware, build, frame generation, mods and environment are the same.')}</p>`}
  </section>`
}

function details(session: BenchSession): string {
  const lang = getLanguage()
  const stats = statsFor(session, shownSegmentIndex(session, ui.segment.get(session.id)))
  const number = (value: number) => new Intl.NumberFormat(lang).format(value)
  const frames: [string, string][] = stats ? [
    [t('Frames'), number(stats.frames)],
    [t('Measured time'), formatDuration(stats.measuredSeconds, lang)],
    [t('Paused time'), formatDuration(stats.pausedSeconds, lang)],
    [t('Manually excluded time'), formatDuration(stats.excludedSeconds, lang)],
    [t('1% low (99th percentile)'), stats.low1PercentileFps == null ? '—' : formatFps(stats.low1PercentileFps, lang)],
    [t('0.1% low (99.9th percentile)'), stats.low01PercentileFps == null ? '—' : formatFps(stats.low01PercentileFps, lang)],
    [t('Median frame time'), t('{0} ms', formatMs(stats.frameTimeMedianMs, lang))],
    [t('99th percentile frame time'), t('{0} ms', formatMs(stats.frameTimeP99Ms, lang))],
    [t('Longest frame'), t('{0} ms', formatMs(stats.longestFrameMs, lang))],
    [t('Stutters'), number(stats.stutters)],
  ] : []
  const info = frameGeneration(session)
  const build: [string, string][] = [
    [buildLabel('launcher'), session.build.launcher],
    [buildLabel('larp'), session.build.larp ?? ''],
    [buildLabel('commit'), session.build.commit ?? ''],
    [buildLabel('console'), session.build.console],
    [t('Frame generation backend'), info.backend ? valueText(info.backend, formatChoiceLabel) : ''],
    [t('Frame generation multiplier'), info.multiplier != null ? `${multiplierText(info.multiplier)}x` : ''],
    [t('Pipelines still compiling'), session.pipelinesCompiling == null ? '' : session.pipelinesCompiling ? t('Yes') : t('No')],
  ].filter((row): row is [string, string] => !!row[1])
  const settings: [string, string][] = session.startSettings.map(item => [settingLabel(item.key), valueLabel(item.value)])
  return `<div class="bench-details" id="bench-details-${esc(session.id)}">
    ${segmentPicker(session)}
    ${frames.length ? `<section><h4>${tx('Frame times')}</h4><dl class="bench-kv">${detailRows(frames)}</dl>
      <p class="runtime-detail bench-note">${tx('1% low and 0.1% low are the FPS of the mean frame time of the slowest 1% and 0.1% of frames, as the F9 overlay shows them. The percentile figures are the FPS of the 99th and 99.9th percentile frame time, as CapFrameX and test-route.ps1 report them.')}</p></section>` : ''}
    <section><h4>${tx('Hardware')}</h4><dl class="bench-kv">${detailRows(hardwareRows(session))}</dl></section>
    ${build.length ? `<section><h4>${tx('Build')}</h4><dl class="bench-kv">${detailRows(build)}</dl></section>` : ''}
    ${previousRunSection(session)}
    ${changesLog(session)}
    ${snapshotTable(session)}
    ${session.mods.length ? `<section><h4>${tx('Mods')}</h4><ul class="bench-plain">${session.mods.map(name => `<li><bdi>${esc(name)}</bdi></li>`).join('')}</ul></section>` : ''}
    ${session.env.length ? `<section><h4>${tx('Environment variables')}</h4><dl class="bench-kv">${detailRows(session.env.map(item => [item.key, item.value]))}</dl></section>` : ''}
    ${settings.length ? `<section class="bench-settings"><h4>${tx('Settings used')}</h4><dl class="bench-kv">${detailRows(settings)}</dl></section>` : ''}
  </div>`
}

function sessionCard(session: BenchSession): string {
  const id = esc(session.id)
  const date = localeDate(session.startedAt)
  const name = sessionName(session)
  const open = ui.expanded.has(session.id)
  const picked = ui.selected.indexOf(session.id)
  const blocked = picked < 0 && ui.selected.length >= MAX_COMPARE
  const title = ui.renaming === session.id
    ? `<form class="bench-rename" data-bench-rename="${id}">
        <input class="input" id="bench-name-input" type="text" maxlength="80" value="${esc(name ?? '')}"
          aria-label="${tx('Session label')}" placeholder="${tx('Add a label')}" autocomplete="off" spellcheck="false">
        <button type="submit" class="btn sm primary">${tx('Save')}</button>
        <button type="button" class="btn sm ghost" id="bench-rename-cancel" data-action="bench-rename-cancel">${tx('Cancel')}</button>
      </form>`
    : `<h3 class="bench-title"><bdi>${esc(name ?? date)}</bdi></h3>`
  return `<article class="bench-card${picked >= 0 ? ' is-picked' : ''}${session.editable && ui.timeline.has(session.id) ? ' is-timeline-editing' : ''}" data-session="${id}">
    <header class="bench-card-head">
      <div class="bench-card-title">
        ${title}
        <p class="runtime-detail">${esc(name ? `${date} · ` : '')}${esc(formatDuration(session.durationSeconds, getLanguage()))}</p>
      </div>
      <div class="bench-card-side">
        ${changedBadge(session)}
        ${outcomePill(session)}
        <div class="runtime-actions" role="group" aria-label="${esc(date)}">
          ${ui.compare ? `<button type="button" class="btn sm bench-pick" id="bench-pick-${id}" data-action="bench-pick" data-id="${id}"
            aria-pressed="${picked >= 0}"${blocked ? ' disabled' : ''}>${picked >= 0 ? icons.check : ''}<span>${picked >= 0 ? tx('Session {0}', LETTERS[picked]) : tx('Select for comparison')}</span></button>` : ''}
          <button type="button" class="btn sm ghost icon-only" id="bench-copy-${id}" data-action="bench-copy" data-id="${id}" title="${tx('Copy summary')}" aria-label="${tx('Copy summary')}">${icons.copy}</button>
          <button type="button" class="btn sm ghost icon-only" id="bench-rename-${id}" data-action="bench-rename" data-id="${id}" title="${tx('Rename')}" aria-label="${tx('Rename')}">${icons.edit}</button>
          <button type="button" class="btn sm ghost icon-only" id="bench-delete-${id}" data-action="bench-delete" data-id="${id}" title="${tx('Delete')}" aria-label="${tx('Delete')}">${icons.trash}</button>
        </div>
      </div>
    </header>
    ${statRow(session)}
    ${timelineEditor(session)}
    ${chips(session)}
    ${frameGenerationNote(session)}
    <button type="button" class="bench-expand" id="bench-expand-${id}" data-action="bench-expand" data-id="${id}"
      aria-expanded="${open}" aria-controls="bench-details-${id}">${icons.chevron}<span>${open ? tx('Hide details') : tx('Show details')}</span></button>
    ${open ? details(session) : ''}
  </article>`
}

function timelineEditor(session: BenchSession): string {
  const id = esc(session.id)
  const kept = keptTimelineRange(session)
  const current = session.exclusions.length ? `<p class="bench-note">${kept
    ? esc(t('Chart range currently kept: {0}–{1} s',
      kept.start.toLocaleString(getLanguage(), { maximumFractionDigits: 2 }),
      kept.end.toLocaleString(getLanguage(), { maximumFractionDigits: 2 })))
    : tx('Previous filters contain multiple kept sections. Use a selected range to replace them.')}</p>` : ''
  const open = ui.timeline.has(session.id)
  const endpoint = ui.rangeEndpoint.get(session.id) ?? 'start'
  return `<div class="bench-timeline">
    ${current}
    ${session.editable ? `<button class="bench-expand" id="bench-timeline-${id}" data-action="bench-timeline" data-id="${id}" aria-expanded="${open}">${tx('Edit timeline')}</button>` :
      `<p class="bench-note runtime-detail">${tx('Timeline editing is unavailable: original frame times were not retained or have expired.')}</p>`}
    ${open && session.editable ? `<div class="bench-timeline-editor">
      <p class="bench-note">${tx('Select the gameplay to INCLUDE. Only frames between the handles count; everything outside and other settings segments are ignored. Drag the handles or choose Set start / Set end and click the graph. Arrow keys fine-tune; readouts show time and chart-sample FPS.')}</p>
      <button class="btn sm" id="bench-range-start-${id}" data-action="bench-range-start" data-id="${id}" aria-pressed="${endpoint === 'start'}">${tx('Set start')}</button>
      <button class="btn sm" id="bench-range-end-${id}" data-action="bench-range-end" data-id="${id}" aria-pressed="${endpoint === 'end'}">${tx('Set end')}</button>
      <output class="bench-range-summary" aria-live="polite" data-range-summary></output>
      <button class="btn sm primary" id="bench-include-range-${id}" data-action="bench-include-range" data-id="${id}">${tx('Use selected range')}</button>
      <button class="btn sm" id="bench-reset-ranges-${id}" data-action="bench-reset-ranges" data-id="${id}">${tx('Restore original recording')}</button>
    </div>` : ''}
  </div>`
}

// ---- Compare ----

function compareDelta(percent: number | null, base: string): string {
  if (percent == null) return '<span class="bench-delta"></span>'
  const tone = Math.abs(percent) < 0.05 ? 'same' : percent > 0 ? 'up' : 'down'
  return `<span class="bench-delta" data-tone="${tone}">${esc(t('{0} vs {1}', formatDelta(percent, getLanguage()), base))}</span>`
}

function comparePanel(sessions: BenchSession[]): string {
  const chosen = ui.selected.map(id => sessions.find(session => session.id === id)).filter((item): item is BenchSession => !!item)
  if (!ui.compare) return ''
  if (chosen.length < MIN_COMPARE) {
    return `<section class="bench-compare" aria-labelledby="bench-compare-heading">
      <h2 class="card-title" id="bench-compare-heading">${tx('Compare')}</h2>
      <p class="runtime-detail" role="status">${tx('Select 2 to 4 sessions to compare.')}</p></section>`
  }
  const lang = getLanguage()
  const legend = chosen.map((session, index) => `<li><span class="bench-letter" aria-hidden="true">${LETTERS[index]}</span>
    <span class="bench-col-name"><span class="bench-sr">${esc(t('Session {0}', LETTERS[index]))}: </span><bdi>${esc(sessionName(session) ?? localeDate(session.startedAt))}</bdi></span>
    ${changedMidSession(session) ? `<span class="bench-pill" data-outcome="changed">${icons.warn}${tx('Settings changed mid-session')}</span>` : ''}</li>`).join('')
  const metricNames: Record<string, string> = { avgFps: t('Average game FPS'), low1Fps: t('1% low'), low01Fps: t('0.1% low') }
  const bars = compareMetrics(chosen).map(row => `<div class="bench-metric" role="group" aria-label="${esc(metricNames[row.metric])}">
    <h3>${esc(metricNames[row.metric])}</h3>
    ${row.values.map((value, index) => `<div class="bench-bar-row">
      <span class="bench-letter" aria-hidden="true">${LETTERS[index]}</span>
      <span class="bench-bar" aria-hidden="true"><span class="bench-bar-fill" style="width:${value != null && row.max ? Math.max(1, value / row.max * 100).toFixed(1) : 0}%"></span></span>
      <span class="bench-bar-value"><span class="bench-sr">${esc(t('Session {0}', LETTERS[index]))}: </span>${value == null ? '—' : esc(formatFps(value, lang))}</span>
      ${compareDelta(row.deltas[index], LETTERS[0])}
    </div>`).join('')}
  </div>`).join('')
  const differences = compareDifferences(chosen)
  const table = differences.length ? `<div class="bench-table-wrap"><table class="bench-diff">
    <caption class="bench-sr">${tx('Differences')}</caption>
    <thead><tr><th scope="col">${tx('Setting')}</th>${chosen.map((_, index) => `<th scope="col">${esc(t('Session {0}', LETTERS[index]))}</th>`).join('')}</tr></thead>
    <tbody>${differences.map(row => `<tr><th scope="row">${esc(diffLabel(row.group, row.key))}</th>${row.values.map((value, index) =>
      `<td${row.changed[index] ? ' class="is-diff"' : ''}><bdi>${esc(diffValue(row.group, row.key, value))}</bdi></td>`).join('')}</tr>`).join('')}</tbody>
  </table></div>` : `<p class="runtime-detail">${tx('No differences in settings, hardware, build, mods or environment.')}</p>`
  const fgNote = compareFrameGenerationNote(chosen)
  const notes = [
    fgNote === 'differs' ? t('Frame generation differs between these runs: displayed FPS differs even where the game FPS shown is similar.')
      : fgNote === 'on' ? t('Frame generation was on: displayed FPS is higher than the game FPS shown') : '',
    chosen.some(changedMidSession) ? t('Some of these runs changed settings mid-session, so their figures mix configurations.') : '',
  ].filter(Boolean)
  return `<section class="bench-compare" aria-labelledby="bench-compare-heading">
    <div class="card-head">
      <h2 class="card-title" id="bench-compare-heading">${tx('Comparing {0} sessions', chosen.length)}</h2>
      <button type="button" class="btn sm ghost" id="bench-clear-selection" data-action="bench-clear-selection">${tx('Clear selection')}</button>
    </div>
    <ol class="bench-legend">${legend}</ol>
    ${notes.map(note => `<p class="runtime-detail bench-note">${esc(note)}</p>`).join('')}
    <p class="bench-basis">${tx('Game FPS (before frame generation)')}</p>
    <div class="bench-metrics">${bars}</div>
    <h3 class="bench-sub">${tx('Differences')}</h3>
    ${table}
  </section>`
}

// ---- Page ----

function segmented(label: string, action: string, current: string, options: [string, string][]): string {
  return `<div class="segmented" role="radiogroup" aria-label="${esc(label)}">${options.map(([value, text]) =>
    `<button type="button" class="seg-btn" role="radio" id="${action}-${value}" data-action="${action}" data-value="${value}"
      aria-checked="${value === current}" tabindex="${value === current ? 0 : -1}">${esc(text)}</button>`).join('')}</div>`
}

function recordCard(): string {
  const on = !!state.config.launch.recordPerformance
  return `<section class="bench-record" aria-labelledby="bench-record-heading">
    <div class="bench-record-text">
      <div class="runtime-title-line">
        <h2 class="runtime-title" id="bench-record-heading">${tx('Record benchmark history')}</h2>
        ${recordingNow() ? `<span class="bench-pill" data-outcome="live" role="status"><span class="dot live" aria-hidden="true"></span>${tx('Recording')}</span>` : ''}
      </div>
      <p class="runtime-detail">${tx('Saves each play session with its game FPS and the settings it ran with.')}</p>
      <p class="runtime-detail bench-note">${tx('Results come from ordinary play sessions, not a fixed test scene. Comparing similar play is what makes them meaningful.')}</p>
      <p class="runtime-detail bench-note">${tx('Game FPS (before frame generation) is counted once per game frame, the same as the FPS counter in the title bar. Frame generation can display more pictures than that.')}</p>
    </div>
    ${renderSwitch('bench', 'record', 'Record benchmark history', on)}
  </section>`
}

function summaryStrip(sessions: BenchSession[]): string {
  const sum = summarize(sessions)
  const lang = getLanguage()
  const facts: [string, string][] = [
    [t('Sessions recorded'), new Intl.NumberFormat(lang).format(sum.count)],
    [t('Total time'), sum.count ? formatDuration(sum.totalSeconds, lang) : '—'],
    [t('Best average game FPS'), sum.best?.stats ? formatFps(sum.best.stats.avgFps, lang) : '—'],
    [t('Most recent run'), sum.latest ? localeDate(sum.latest.startedAt) : '—'],
  ]
  return `<dl class="bench-summary">${facts.map(([label, value]) =>
    `<div><dt>${esc(label)}</dt><dd><bdi>${esc(value)}</bdi></dd></div>`).join('')}</dl>`
}

function toolbar(sessions: BenchSession[]): string {
  const crashed = sessions.filter(session => session.outcome === 'crashed').length
  const scope = ui.selected.length ? tx('Exports the selected sessions.') : tx('Exports every session.')
  return `<div class="bench-toolbar" role="toolbar" aria-label="${tx('Benchmark history')}">
    ${segmented(t('Show'), 'bench-filter', ui.filter, [['all', `${t('All')} ${sessions.length}`], ['crashed', `${t('Crashed')} ${crashed}`]])}
    ${segmented(t('Sort by'), 'bench-sort', ui.sort, [['newest', t('Newest')], ['fps', t('Highest FPS')], ['longest', t('Longest')]])}
    <button type="button" class="btn sm" id="bench-compare" data-action="bench-compare" aria-pressed="${ui.compare}">${tx('Compare')}</button>
    <span class="bench-spacer"></span>
    <button type="button" class="btn sm" id="bench-export" popovertarget="bench-export-menu" title="${scope}">${icons.download}<span>${tx('Export')}</span></button>
    <div class="action-menu bench-export-menu" popover id="bench-export-menu" role="group" aria-label="${tx('Export')}">
      <button type="button" id="bench-export-csv" data-action="bench-export-csv">${tx('CSV (one row per run)')}</button>
      <button type="button" id="bench-export-changes" data-action="bench-export-changes">${tx('CSV (setting changes)')}</button>
      <button type="button" id="bench-export-json" data-action="bench-export-json">${tx('JSON (full, with explanations)')}</button>
    </div>
    <button type="button" class="btn sm" id="bench-copy-all" data-action="bench-copy-all">${icons.copy}<span>${tx('Copy summary')}</span></button>
    <button type="button" class="btn sm ghost" id="bench-clear" data-action="bench-clear">${tx('Clear all')}</button>
  </div>`
}

function emptyState(): string {
  const on = !!state.config.launch.recordPerformance
  return `<section class="bench-empty" aria-labelledby="bench-empty-heading">
    <h2 class="runtime-title" id="bench-empty-heading">${tx('No sessions yet')}</h2>
    <p class="runtime-detail">${on ? tx('History appears after your next play session. Sessions shorter than 10 seconds are not kept.')
      : tx('Recording is off. Turn it on above, then play to start your history.')}</p>
  </section>`
}

function renderBenchmark(): string {
  const all = ui.sessions
  let body: string
  if (!all) {
    body = ui.error
      ? `<div class="runtime-actions bench-error"><p class="runtime-files-note" role="alert">${esc(ui.error)}</p>
          <button type="button" class="btn sm" id="bench-refresh" data-action="bench-refresh">${tx('Try again')}</button></div>`
      : `<p class="runtime-detail" role="status">${tx('Loading benchmark history…')}</p>`
  } else if (!all.length) {
    body = emptyState()
  } else {
    const list = sortSessions(filterSessions(all, ui.filter), ui.sort)
    const visible = list.slice(0, ui.shown)
    body = `${summaryStrip(all)}${toolbar(all)}${comparePanel(all)}
      ${ui.error ? `<p class="runtime-files-note" role="alert">${esc(ui.error)}</p>` : ''}
      <div class="bench-list">${visible.length ? visible.map(sessionCard).join('') : `<p class="runtime-detail bench-empty">${tx('No crashed sessions.')}</p>`}</div>
      ${list.length > visible.length ? `<div class="bench-more"><p class="runtime-detail" role="status">${tx('Showing {0} of {1}', visible.length, list.length)}</p>
        <button type="button" class="btn sm" id="bench-more" data-action="bench-more">${tx('Show more')}</button></div>` : ''}`
  }
  return `<div class="runtimes-stack benchmark-page">${recordCard()}${body}</div>`
}

export const benchmarkPage: Page = {
  render: renderBenchmark,
  restoreFocus: true,
  mounted() {
    wireExportMenu()
    wireMarkers()
    wireSparklines()
    const form = document.querySelector<HTMLFormElement>('.bench-rename')
    if (!form) return
    const input = form.querySelector<HTMLInputElement>('input')!
    if (document.activeElement !== input) {
      input.focus()
      input.select()
    }
    input.addEventListener('keydown', event => {
      if (event.key !== 'Escape') return
      event.preventDefault()
      event.stopPropagation()
      void finishRename(false)
    })
    form.addEventListener('submit', event => {
      event.preventDefault()
      void finishRename(true)
    })
  },
}

function wireSparklines(): void {
  for (const slot of document.querySelectorAll<HTMLElement>('.bench-spark-slot')) {
    const graph = slot.querySelector<SVGElement>('.bench-spark')
    const tip = slot.querySelector<HTMLElement>('.bench-spark-tip')
    const id = slot.closest<HTMLElement>('.bench-card')?.dataset.session
    const session = ui.sessions?.find(item => item.id === id)
    if (!graph || !tip || !session) continue
    const editing = session.editable && ui.timeline.has(session.id) && (session.seriesBounds.at(-1) ?? 0) > 0
    const chart = editing ? session : croppedTimelineChart(session)
    const count = chart.series.filter(Number.isFinite).length
    let index = 0
    const show = (fraction: number) => {
      const point = chartPoint(chart, fraction)
      if (!point) return
      index = point.index
      const sourceIndex = chart === session ? index
        : session.seriesBounds.findIndex(bound => bound > chart.seriesBounds[index]) - 1
      const number = (seconds: number) => seconds.toLocaleString(getLanguage(), { maximumFractionDigits: 3 })
      const time = chart === session
        ? t('{0}: {1}', t('Measured time'), `≈${formatDuration(point.seconds, getLanguage())}`)
        : t('{0}: {1}', t('Original sample interval'),
          `${number(session.seriesBounds[sourceIndex])}–${number(session.seriesBounds[sourceIndex + 1])} s`)
      const fps = t('{0}: {1}', chart !== session ? t('Original chart-sample FPS') : t('Average game FPS'), formatFps(point.fps, getLanguage()))
      const text = `${time} · ${fps}`
      if (tip.firstElementChild) tip.firstElementChild.textContent = text
      tip.hidden = false
      tip.style.insetInlineStart = `${1 + 98 * chartFraction(chart, index)}%`
      tip.dataset.edge = index / (count - 1) < 0.2 ? 'start' : index / (count - 1) > 0.8 ? 'end' : 'mid'
      graph.setAttribute('aria-valuenow', String(index + 1))
      graph.setAttribute('aria-valuetext', text)
    }
    slot.addEventListener('pointermove', event => {
      if ((event.target as Element).closest('.bench-range-handle') || slot.hasPointerCapture(event.pointerId)) { tip.hidden = true; return }
      if ((event.target as Element).closest('.bench-mark')) { tip.hidden = true; return }
      const rect = graph.getBoundingClientRect()
      if (rect.width > 0) show(((event.clientX - rect.left) / rect.width - 0.01) / 0.98)
    })
    slot.addEventListener('pointerleave', () => { if (document.activeElement !== graph) tip.hidden = true })
    graph.addEventListener('focus', () => show(chartFraction(chart, index)))
    graph.addEventListener('blur', () => { tip.hidden = true })
    graph.addEventListener('keydown', event => {
      if (event.key === 'Escape') { tip.hidden = true; return }
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? count - 1
        : event.key === 'ArrowRight' || event.key === 'ArrowUp' ? index + 1
        : event.key === 'ArrowLeft' || event.key === 'ArrowDown' ? index - 1 : null
      if (next == null) return
      event.preventDefault()
      show(chartFraction(chart, Math.max(0, Math.min(count - 1, next))))
    })
    if (session.editable && ui.timeline.has(session.id)) wireTimeline(slot, graph, session)
  }
}

function wireTimeline(slot: HTMLElement, graph: SVGElement, session: BenchSession): void {
  const duration = session.seriesBounds.at(-1) ?? 0
  if (duration <= 0) return
  const card = slot.closest<HTMLElement>('.bench-card')!
  let drag: { pointer: number, endpoint: 'start' | 'end', fromGraph: boolean } | undefined
  const paint = () => {
    const draft = timelineDraft(session)
    for (const endpoint of ['start', 'end'] as const) {
      const seconds = draft[endpoint]
      const percent = 1 + 98 * seconds / duration
      const handle = slot.querySelector<HTMLElement>(`[data-range-handle="${endpoint}"]`)!
      const readout = slot.querySelector<HTMLElement>(`[data-range-readout="${endpoint}"]`)!
      const line = slot.querySelector<SVGElement>(`[data-range-line="${endpoint}"]`)!
      handle.style.insetInlineStart = readout.style.insetInlineStart = `${percent}%`
      handle.setAttribute('aria-valuenow', String(seconds))
      const text = rangeReadout(session, endpoint, seconds)
      handle.setAttribute('aria-valuetext', text)
      readout.firstElementChild!.textContent = text
      readout.style.insetInlineStart = `clamp(0px, calc(${percent}% - 120px), max(0px, calc(100% - 240px)))`
      line.setAttribute('x1', String(2 + 196 * seconds / duration))
      line.setAttribute('x2', String(2 + 196 * seconds / duration))
    }
    for (const shade of slot.querySelectorAll<SVGElement>('.bench-selection, .bench-selection-clip')) {
      shade.setAttribute('x', String(2 + 196 * draft.start / duration))
      shade.setAttribute('width', String(196 * (draft.end - draft.start) / duration))
    }
    const summary = card.querySelector<HTMLOutputElement>('[data-range-summary]')!
    const number = (value: number) => value.toLocaleString(getLanguage(), { maximumFractionDigits: 2 })
    summary.textContent = t('Keep: {0}–{1} s ({2} s)', number(draft.start), number(draft.end), number(draft.end - draft.start))
    const armed = ui.rangeEndpoint.get(session.id) ?? 'start'
    for (const endpoint of ['start', 'end'] as const) {
      card.querySelector(`[data-action="bench-range-${endpoint}"]`)?.setAttribute('aria-pressed', String(endpoint === armed))
    }
  }
  const move = (endpoint: 'start' | 'end', seconds: number) => {
    ui.rangeDrafts.set(session.id, moveTimelineEndpoint(timelineDraft(session), duration, endpoint, seconds))
    paint()
  }
  const movePointer = (event: PointerEvent, endpoint: 'start' | 'end') => {
    const rect = graph.getBoundingClientRect()
    if (rect.width > 0) move(endpoint, ((event.clientX - rect.left) / rect.width - 0.01) / 0.98 * duration)
  }
  slot.addEventListener('pointerdown', event => {
    if (event.button !== 0) return
    const target = event.target as Element
    const handle = target.closest<HTMLElement>('[data-range-handle]')
    if (!handle && (!graph.contains(target) || target.closest('.bench-mark'))) return
    const endpoint = handle?.dataset.rangeHandle === 'end' ? 'end' : handle ? 'start' : ui.rangeEndpoint.get(session.id) ?? 'start'
    drag = { pointer: event.pointerId, endpoint, fromGraph: !handle }
    slot.setPointerCapture(event.pointerId)
    event.preventDefault()
    handle?.focus({ preventScroll: true })
    if (!handle) movePointer(event, endpoint)
  })
  slot.addEventListener('pointermove', event => {
    if (drag?.pointer === event.pointerId) movePointer(event, drag.endpoint)
  })
  slot.addEventListener('pointerup', event => {
    if (drag?.pointer !== event.pointerId) return
    if (drag.fromGraph) ui.rangeEndpoint.set(session.id, drag.endpoint === 'start' ? 'end' : 'start')
    drag = undefined
    slot.releasePointerCapture(event.pointerId)
    paint()
  })
  slot.addEventListener('lostpointercapture', () => { drag = undefined })
  slot.addEventListener('pointercancel', () => { drag = undefined })
  for (const endpoint of ['start', 'end'] as const) {
    const handle = slot.querySelector<HTMLElement>(`[data-range-handle="${endpoint}"]`)!
    handle.addEventListener('keydown', event => {
      const step = event.shiftKey ? 0.1 : 0.01
      const current = timelineDraft(session)[endpoint]
      const seconds = event.key === 'Home' ? 0 : event.key === 'End' ? duration
        : event.key === 'ArrowRight' || event.key === 'ArrowUp' ? current + step
        : event.key === 'ArrowLeft' || event.key === 'ArrowDown' ? current - step : null
      if (seconds == null) return
      event.preventDefault()
      move(endpoint, seconds)
    })
  }
  paint()
}

// A native popover gives Escape, focus order and outside clicks. Position it against the button.
function wireExportMenu(): void {
  const button = el<HTMLButtonElement>('bench-export')
  const menu = el('bench-export-menu')
  if (!button || !menu) return
  menu.addEventListener('toggle', () => {
    if (!menu.matches(':popover-open')) return
    const rect = button.getBoundingClientRect()
    const x = document.documentElement.dir === 'rtl' ? rect.left : rect.right - menu.offsetWidth
    menu.style.left = Math.max(4, Math.min(x, innerWidth - menu.offsetWidth - 4)) + 'px'
    menu.style.top = (rect.bottom + menu.offsetHeight + 4 <= innerHeight
      ? rect.bottom + 4 : Math.max(4, rect.top - menu.offsetHeight - 4)) + 'px'
  })
  menu.addEventListener('click', event => {
    if (!(event.target as Element).closest('button')) return
    menu.hidePopover()
    button.focus({ preventScroll: true })
  })
}

// Escape dismisses a marker's tooltip without moving focus. It returns when the pointer or focus comes back.
function wireMarkers(): void {
  for (const mark of document.querySelectorAll<HTMLElement>('.bench-mark')) {
    const reset = () => { delete mark.dataset.dismissed }
    mark.addEventListener('keydown', event => {
      if (event.key === 'Escape') mark.dataset.dismissed = ''
    })
    mark.addEventListener('pointerenter', reset)
    mark.addEventListener('focusin', reset)
    mark.addEventListener('focusout', reset)
  }
}

async function finishRename(commit: boolean): Promise<void> {
  const id = ui.renaming
  if (!id) return
  const input = el<HTMLInputElement>('bench-name-input')
  const value = input?.value.trim().slice(0, 80) ?? ''
  ui.renaming = null
  try {
    if (commit) {
      const current = ui.sessions?.find(session => session.id === id)
      if (current && (sessionName(current) ?? '') !== value) await benchRename(id, value || null)
    }
  } catch (error) {
    setNotice(error, true)
  }
  ui.stale = false
  if (commit) await refreshBenchmark()
  else redraw()
  el('bench-rename-' + id)?.focus({ preventScroll: true })
}

function find(id: string | undefined): BenchSession | undefined {
  return ui.sessions?.find(session => session.id === id)
}

async function copyText(text: string, button?: HTMLButtonElement): Promise<void> {
  await navigator.clipboard.writeText(text)
  if (button) flashCopied(button, 1600)
}

async function exportHistory(format: BenchExportFormat): Promise<void> {
  const ids = ui.selected.slice()
  const extension = format === 'json' ? 'json' : 'csv'
  const path = await save({
    title: t('Export benchmark history'),
    defaultPath: exportFileName(format, new Date()),
    filters: [{ name: format === 'json' ? 'JSON' : 'CSV', extensions: [extension] }],
  })
  if (!path) return
  await benchExport(path, ids, format)
  setNotice(t('Benchmark history exported.'))
}

/** Sessions the toolbar acts on: the comparison picks, otherwise what the list shows. */
function toolbarSessions(): BenchSession[] {
  const picked = ui.selected.map(find).filter((item): item is BenchSession => !!item)
  if (picked.length) return picked
  return sortSessions(filterSessions(ui.sessions ?? [], ui.filter), ui.sort).slice(0, ui.shown)
}

export async function runBenchmarkAction(name: string, button?: HTMLButtonElement): Promise<void> {
  const { id, value } = button?.dataset ?? {}
  try {
    switch (name) {
      case 'bench-refresh':
        ui.error = ''
        await refreshBenchmark()
        return
      case 'bench-filter':
        ui.filter = value === 'crashed' ? 'crashed' : 'all'
        ui.shown = PAGE_SIZE
        return redraw()
      case 'bench-sort':
        ui.sort = value === 'fps' || value === 'longest' ? value : 'newest'
        ui.shown = PAGE_SIZE
        return redraw()
      case 'bench-compare':
        ui.compare = !ui.compare
        if (!ui.compare) ui.selected = []
        return redraw()
      case 'bench-pick':
        if (id) ui.selected = togglePick(ui.selected, id)
        return redraw()
      case 'bench-clear-selection':
        ui.selected = []
        redraw()
        el('bench-compare')?.focus({ preventScroll: true })
        return
      case 'bench-expand':
        if (id) {
          if (!ui.expanded.delete(id)) ui.expanded.add(id)
        }
        return redraw()
      case 'bench-timeline':
        if (id && !ui.timeline.delete(id)) ui.timeline.add(id)
        redraw()
        if (id && ui.timeline.has(id)) el(`bench-range-handle-${id}-start`)?.focus({ preventScroll: true })
        return
      case 'bench-range-start':
      case 'bench-range-end': {
        const session = find(id)
        if (!session?.editable) throw new Error(t('Original frame times are unavailable.'))
        const endpoint = name === 'bench-range-start' ? 'start' : 'end'
        ui.rangeEndpoint.set(session.id, endpoint)
        redraw()
        el(`bench-range-handle-${session.id}-${endpoint}`)?.focus({ preventScroll: true })
        return
      }
      case 'bench-include-range':
      case 'bench-reset-ranges': {
        const session = find(id)
        if (!session?.editable) throw new Error(t('Original frame times are unavailable.'))
        if (ui.savingRanges.has(session.id)) return
        const { start, end } = timelineDraft(session)
        const duration = session.seriesBounds.at(-1) ?? 0
        if (name === 'bench-include-range' && (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start >= end || end > duration)) {
          throw new Error(t('Select a valid gameplay range within the original measured time.'))
        }
        ui.savingRanges.add(session.id)
        try {
          if (name === 'bench-include-range') {
            await benchInclude(session.id, { segmentIndex: session.seriesSegmentIndex, startSeconds: start, endSeconds: end })
          } else {
            await benchExclude(session.id, [])
            ui.rangeDrafts.delete(session.id)
          }
        } finally {
          ui.savingRanges.delete(session.id)
        }
        await refreshBenchmark()
        return
      }
      case 'bench-segment': {
        const index = Number(value)
        if (id && Number.isInteger(index)) ui.segment.set(id, index)
        redraw()
        if (id) el(`bench-segment-${id}-${index}`)?.focus({ preventScroll: true })
        return
      }
      case 'bench-more': {
        const before = ui.shown
        ui.shown += PAGE_SIZE
        redraw()
        const list = sortSessions(filterSessions(ui.sessions ?? [], ui.filter), ui.sort)
        const first = list[before]
        if (first) el('bench-expand-' + first.id)?.focus({ preventScroll: false })
        return
      }
      case 'bench-copy': {
        const session = find(id)
        if (session) await copyText(summaryText(session, getLanguage()), button)
        return
      }
      case 'bench-copy-all': {
        const sessions = toolbarSessions()
        if (sessions.length) await copyText(sessions.map(session => summaryText(session, getLanguage())).join('\n'), button)
        return
      }
      case 'bench-rename':
        if (!find(id)) return
        ui.renaming = id ?? null
        return redraw()
      case 'bench-rename-cancel':
        return await finishRename(false)
      case 'bench-delete': {
        const session = find(id)
        if (!session) return
        if (!await confirmAction(t('Delete this session?'),
          `<p><bdi>${esc(sessionName(session) ?? localeDate(session.startedAt))}</bdi></p><p>${tx('It is removed from your benchmark history. This cannot be undone.')}</p>`,
          t('Delete'))) return
        await benchDelete([session.id])
        ui.expanded.delete(session.id)
        await refreshBenchmark()
        return
      }
      case 'bench-clear': {
        const count = ui.sessions?.length ?? 0
        if (!count || !await confirmAction(t('Clear all benchmark history?'),
          `<p>${tx('All {0} recorded sessions are deleted. This cannot be undone.', count)}</p>`, t('Clear all'))) return
        await benchClear()
        ui.selected = []
        ui.expanded.clear()
        ui.segment.clear()
        await refreshBenchmark()
        return
      }
      case 'bench-export-csv':
        return await exportHistory('csv')
      case 'bench-export-changes':
        return await exportHistory('changes-csv')
      case 'bench-export-json':
        return await exportHistory('json')
    }
  } catch (error) {
    setNotice(error, true)
  }
}
