import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import ts from 'typescript'
import {
  PAGE_SIZE, caveats, changedMidSession, chartFraction, chartPoint, croppedTimelineChart, compareDifferences, compareFrameGenerationNote, compareMetrics, compactDuration,
  diffAgainstPrevious, exitCodeText, exportFileName, filterSessions, formatDelta, frameGeneration, groupChanges, headline,
  keptTimelineRange, moveTimelineEndpoint, normalizeSession, percentDelta, previousRun, runChanges, shownSegmentIndex, snapshotChanges, sortSessions,
  sparkMarkers, sparkPoint, sparkline, statsFor, summarize, summaryText, togglePick, valueText,
} from '../src/benchmark-model.ts'

const stats = (avg, extra = {}) => ({
  frames: 1000, measuredSeconds: 600, pausedSeconds: 0, avgFps: avg, peakFps: avg + 20.4, minFps: avg - 30,
  low1Fps: avg * 0.7, low01Fps: avg * 0.55, low1PercentileFps: avg * 0.75, low01PercentileFps: avg * 0.6,
  frameTimeMedianMs: 11, frameTimeP99Ms: 20, longestFrameMs: 80, stutters: 3, segmentIndex: 0, ...extra,
})
const session = (id, over = {}) => normalizeSession({
  id: String(id), name: null, startedAt: Number(id) / 1000, durationSeconds: 600, outcome: 'exited', exitCode: null,
  hardware: { gpu: 'Radeon RX 7900 GRE', driver: '24.1', cpu: 'Ryzen', ramGb: 32, vramGb: 16, os: 'Windows 11', displayResolution: '2560x1440' },
  startSettings: [
    { key: 'launch.resolution', value: '3840x2160' }, { key: 'upscaler', value: 'fsr' },
    { key: 'upscaler_mode', value: 'quality' }, { key: 'frame_generation', value: 'off' },
  ],
  stats: stats(87.4), series: [60, 62, 58, 64], seriesStepSeconds: 5, ...over,
})

test('the saved graph crops loading samples and hover stays on original included time', () => {
  const run = session(1, {
    series: [120, 20, 60, 65, 110], seriesBounds: [0, 2, 4, 6, 8, 10], seriesSegmentIndex: 0,
    exclusions: [
      { segmentIndex: 0, startSeconds: 0, endSeconds: 4 },
      { segmentIndex: 0, startSeconds: 8, endSeconds: 10 },
    ],
  })
  const chart = croppedTimelineChart(run)
  assert.deepEqual(chart.series, [60, 65])
  assert.deepEqual(chart.seriesBounds, [4, 6, 8])
  assert.equal(chartPoint(chart, 0).seconds, 5)
  assert.equal(chartPoint(chart, 1).seconds, 7)
  assert.equal(chartFraction(chart, 0), 0.25)
  assert.equal(chartFraction(chart, 1), 0.75)
  assert.deepEqual(run.series, [120, 20, 60, 65, 110])
  assert.deepEqual(run.seriesBounds, [0, 2, 4, 6, 8, 10])
})

test('cropping a narrow included range preserves its one sample and exact endpoints', () => {
  const run = session(1, {
    series: [120, 60, 110], seriesBounds: [0, 2, 4, 6], seriesSegmentIndex: 0,
    exclusions: [
      { segmentIndex: 0, startSeconds: 0, endSeconds: 2.4 },
      { segmentIndex: 0, startSeconds: 3.6, endSeconds: 6 },
    ],
  })
  const chart = croppedTimelineChart(run)
  assert.deepEqual(chart.series, [60])
  assert.deepEqual(chart.seriesBounds, [2.4, 3.6])
  assert.equal(chartPoint(chart, 0).seconds, 3)
  assert.equal(chartPoint(chart, 1).fps, 60)
  assert.equal(croppedTimelineChart({ ...run, exclusions: [] }).series, run.series)
})

test('records from older builds get every newer field defaulted', () => {
  const old = normalizeSession({
    id: '9', startedAt: 5, durationSeconds: 90, outcome: 'exited', launcherVersion: '1.4.0',
    hardware: { gpu: 'GPU' }, settings: [{ key: 'upscaler', value: 'fsr' }], stats: { avgFps: 50, low1Fps: 40 }, series: [1, 2],
  })
  assert.deepEqual(old.startSettings, [{ key: 'upscaler', value: 'fsr' }])
  assert.deepEqual(old.endSettings, [])
  assert.deepEqual(old.changes, [])
  assert.deepEqual(old.segments, [])
  assert.equal(old.changedDuringRun, false)
  assert.deepEqual(old.build, { launcher: '1.4.0', larp: null, commit: null, console: '' })
  assert.deepEqual(old.fg, { backend: null, multiplier: null })
  assert.equal(old.pipelinesCompiling, null)
  assert.equal(old.stats.low1PercentileFps, null)
  assert.equal(old.stats.segmentIndex, 0)
  assert.equal(old.stats.displayedFps, null)
  assert.equal(normalizeSession(null).outcome, 'exited')
  assert.equal(normalizeSession({ changes: [{ atSeconds: 4, key: 'upscaler', from: 'fsr', to: 'dlss' }] }).changedDuringRun, true)
})

test('summary text is a parseable English block with locale numbers', () => {
  const text = summaryText(session(1000, { durationSeconds: 1930 }), 'en')
  assert.equal(text, 'VODKA Benchmark | Radeon RX 7900 GRE | 3840x2160 FSR Quality | FG off | Game FPS avg 87.4 | 1% low 61.2 | 0.1% low 48.1 | peak 108 | min 57 | 32m 10s, exited')
  assert.match(summaryText(session(1000), 'de'), /avg 87,4 \|/)
})

test('summary text names frame generation, crashes, labels, missing data and mid-session changes', () => {
  const crashed = summaryText(session(1, { stats: null, outcome: 'crashed', exitCode: -1073741819, name: 'Night test', durationSeconds: 45 }), 'en')
  assert.equal(crashed, 'VODKA Benchmark | Night test | Radeon RX 7900 GRE | 3840x2160 FSR Quality | FG off | No frame data | 45s, crashed (exit 0xC0000005)')
  const fg = summaryText(session(2, { fg: { backend: 'mvfg', multiplier: 2 }, changedDuringRun: true }), 'en')
  assert.match(fg, / \| FG MVFG 2x \| Game FPS avg 87\.4 \|/)
  assert.ok(fg.endsWith(', exited | settings changed mid-session'))
  assert.equal(compactDuration(3723), '1h 02m 03s')
  assert.equal(exitCodeText(3), '3')
})

test('frame generation comes from the structured field and falls back to the launch setting', () => {
  assert.deepEqual(frameGeneration(session(1)), { on: false, backend: null, multiplier: null })
  assert.deepEqual(frameGeneration(session(1, { fg: { backend: 'mvfg', multiplier: 3 } })), { on: true, backend: 'mvfg', multiplier: 3 })
  assert.equal(frameGeneration(session(1, { fg: { backend: 'none', multiplier: 1 }, startSettings: [{ key: 'frame_generation', value: '2x' }] })).on, false)
  assert.deepEqual(frameGeneration(session(1, { startSettings: [{ key: 'frame_generation', value: '2x' }] })), { on: true, backend: null, multiplier: 2 })
  const notes = [session(1), session(2, { fg: { backend: 'mvfg', multiplier: 2 } })]
  assert.equal(compareFrameGenerationNote(notes), 'differs')
  assert.equal(compareFrameGenerationNote([notes[1], notes[1]]), 'on')
  assert.equal(compareFrameGenerationNote([notes[0], notes[0]]), null)
  assert.equal(compareFrameGenerationNote([notes[1], session(3, { fg: { backend: 'mvfg', multiplier: 3 } })]), 'differs')
})

test('headline falls back to the display and drops disabled upscaling and frame generation', () => {
  const plain = session(1, { startSettings: [{ key: 'upscaler', value: 'off' }, { key: 'upscaler_mode', value: 'quality' }, { key: 'frame_generation', value: '2x' }] })
  assert.deepEqual(headline(plain), { resolution: '2560x1440', upscaler: null, mode: null, preset: null, frameGeneration: '2x' })
  assert.equal(valueText('xess'), 'XeSS')
  assert.equal(valueText('quality', value => value.toUpperCase()), 'QUALITY')
})

test('sorting and filtering keep sessions without frame data last and never mutate the input', () => {
  const list = [session(1000, { stats: null }), session(2000, { stats: stats(50), outcome: 'crashed' }), session(3000, { stats: stats(90), durationSeconds: 60 })]
  const before = list.map(item => item.id)
  assert.deepEqual(sortSessions(list, 'newest').map(item => item.id), ['3000', '2000', '1000'])
  assert.deepEqual(sortSessions(list, 'fps').map(item => item.id), ['3000', '2000', '1000'])
  assert.deepEqual(sortSessions(list, 'longest').map(item => item.id), ['2000', '1000', '3000'])
  assert.deepEqual(filterSessions(list, 'crashed').map(item => item.id), ['2000'])
  assert.deepEqual(list.map(item => item.id), before)
  assert.equal(PAGE_SIZE, 30)
})

test('summary strip totals the time and finds the best average and the latest run', () => {
  const sum = summarize([session(1000), session(5000, { stats: stats(120) }), session(3000, { stats: null })])
  assert.equal(sum.count, 3)
  assert.equal(sum.totalSeconds, 1800)
  assert.equal(sum.best.id, '5000')
  assert.equal(sum.latest.id, '5000')
  assert.deepEqual(summarize([]), { count: 0, totalSeconds: 0, best: null, latest: null })
})

test('deltas are relative to the baseline, carry a sign and are empty for zero or missing baselines', () => {
  assert.equal(percentDelta(100, 112.5), 12.5)
  assert.equal(percentDelta(0, 5), null)
  assert.equal(percentDelta(null, 5), null)
  assert.equal(percentDelta(5, null), null)
  assert.equal(percentDelta(undefined, 5), null)
  assert.equal(percentDelta(80, 80), 0)
  assert.equal(formatDelta(12.34, 'en'), '+12.3%')
  assert.equal(formatDelta(-8, 'en'), '-8.0%')
  const rows = compareMetrics([session(1, { stats: stats(100) }), session(2, { stats: stats(80) }), session(3, { stats: null })])
  assert.deepEqual(rows[0].values, [100, 80, null])
  assert.deepEqual(rows[0].deltas, [null, -20, null])
  assert.equal(rows[0].max, 100)
})

test('only differing settings, hardware, build, mods, environment and frame generation are compared', () => {
  const a = session(1)
  const b = session(2, {
    startSettings: [{ key: 'launch.resolution', value: '3840x2160' }, { key: 'upscaler', value: 'dlss' }, { key: 'upscaler_mode', value: 'quality' }, { key: 'taa', value: 'on' }],
    hardware: { ...a.hardware, driver: '24.2' },
    build: { launcher: '1.5.0', larp: '0.9.2', commit: 'abc1234', console: 'series-x' },
    mods: ['Better Rain'], env: [{ key: 'LARP_FRAMETIMES', value: '1' }], pipelinesCompiling: true,
    fg: { backend: 'mvfg', multiplier: 2 },
  })
  const rows = compareDifferences([a, b])
  assert.deepEqual(rows.map(row => `${row.group}:${row.key}`), [
    'setting:upscaler', 'setting:frame_generation', 'setting:taa', 'hardware:driver',
    'build:launcher', 'build:larp', 'build:commit', 'build:console', 'fg:backend', 'fg:multiplier',
    'mods:Better Rain', 'env:LARP_FRAMETIMES', 'compiling:pipelinesCompiling',
  ])
  assert.deepEqual(rows[0].changed, [false, true])
  assert.deepEqual(rows[1].values, ['off', null])
  assert.deepEqual(rows.find(row => row.group === 'mods').values, [null, 'on'])
  assert.deepEqual(rows.find(row => row.group === 'compiling').values, [null, 'yes'])
  assert.deepEqual(rows.find(row => row.key === 'multiplier').values, [null, '2x'])
  assert.deepEqual(compareDifferences([a]), [])
  assert.deepEqual(compareDifferences([a, session(3)]), [])
})

test('compare lists a setting again at close only where the close value moved', () => {
  const closing = upscaler => [{ key: 'launch.resolution', value: '3840x2160' }, { key: 'upscaler', value: upscaler },
    { key: 'upscaler_mode', value: 'quality' }, { key: 'frame_generation', value: 'off' }]
  const steady = session(1, { endSettings: closing('fsr') })
  const moved = session(2, { endSettings: closing('dlss') })
  const rows = compareDifferences([steady, moved])
  assert.ok(rows.some(row => row.group === 'close' && row.key === 'upscaler'))
  assert.deepEqual(rows.find(row => row.group === 'close').values, ['fsr', 'dlss'])
  assert.ok(!rows.some(row => row.group === 'close' && row.key === 'frame_generation'))
  assert.deepEqual(compareDifferences([steady, session(3, { endSettings: closing('fsr') })]), [])
})

test('start and close snapshots differ only on keys that moved, and are empty without a close snapshot', () => {
  const run = session(1, { endSettings: [{ key: 'upscaler', value: 'dlss' }, { key: 'upscaler_mode', value: 'quality' }, { key: 'taa', value: 'on' }] })
  assert.deepEqual(snapshotChanges(run), [{ key: 'upscaler', start: 'fsr', end: 'dlss' }])
  assert.deepEqual(snapshotChanges(session(2)), [])
})

test('the previous run is the one before in time order across the whole history', () => {
  const list = [session(3000), session(1000), session(2000), session(2000.5)]
  assert.equal(previousRun(list, list[0]).id, '2000.5')
  assert.equal(previousRun(list, list[2]).id, '1000')
  assert.equal(previousRun(list, list[1]), null)
  const tie = [session(1000, { id: 'a', startedAt: 5 }), session(1000, { id: 'b', startedAt: 5 })]
  assert.equal(previousRun(tie, tie[1]).id, 'a')
  assert.equal(previousRun(tie, tie[0]), null)
})

test('run diffs list changed values as from and to, with signed deltas and null-safe baselines', () => {
  const before = session(1000, { stats: stats(100) })
  const after = session(2000, {
    stats: stats(110, { low01Fps: 0 }),
    startSettings: [{ key: 'launch.resolution', value: '3840x2160' }, { key: 'upscaler', value: 'dlss' }, { key: 'upscaler_mode', value: 'quality' }, { key: 'frame_generation', value: 'off' }],
    mods: ['Better Rain'], env: [{ key: 'LARP_FOO', value: '1' }], build: { launcher: '1.5.1', larp: null, commit: null, console: '' },
  })
  const diff = diffAgainstPrevious([before, after], after)
  assert.equal(diff.previous.id, '1000')
  assert.ok(Math.abs(diff.avg - 10) < 1e-9)
  assert.ok(Math.abs(diff.low1 - 10) < 1e-9)
  assert.equal(diff.low01, null)
  assert.deepEqual(diff.rows.map(row => [row.group, row.key, row.from, row.to]), [
    ['setting', 'upscaler', 'fsr', 'dlss'],
    ['build', 'launcher', null, '1.5.1'],
    ['mods', 'Better Rain', null, 'on'],
    ['env', 'LARP_FOO', null, '1'],
  ])
  assert.equal(diffAgainstPrevious([before, after], before), null)
  const zero = diffAgainstPrevious([session(1000, { stats: stats(0) }), after], after)
  assert.equal(zero.avg, null)
  const none = diffAgainstPrevious([session(1000, { stats: null }), after], after)
  assert.equal(none.avg, null)
  assert.ok(none.caveats.includes('no-data'))
  assert.deepEqual(runChanges(before, session(3000)), [])
})

test('runs are flagged as not comparable for hardware, build, frame generation, mid-session changes and short length', () => {
  const base = session(1000, { build: { launcher: '1.5.0', larp: null, commit: null, console: '' } })
  assert.deepEqual(caveats(base, session(2000)), [])
  const other = session(2000, {
    hardware: { ...base.hardware, gpu: 'Radeon RX 9070', driver: '25.1' }, build: { launcher: '1.6.0', larp: null, commit: null, console: '' },
    fg: { backend: 'mvfg', multiplier: 2 }, changedDuringRun: true, durationSeconds: 120,
  })
  assert.deepEqual(caveats(base, other), ['gpu', 'driver', 'build', 'frame-generation', 'changed-current', 'short'])
  assert.deepEqual(caveats(other, base), ['gpu', 'driver', 'build', 'frame-generation', 'changed-previous', 'short'])
  const known = session(1, { build: { launcher: '1.5.0', larp: '0.9.2', commit: null, console: 'series-x' } })
  const unknown = session(2, { build: { launcher: '1.5.0', larp: null, commit: null, console: '' } })
  assert.ok(!caveats(known, unknown).includes('build'))
  assert.equal(changedMidSession(session(1, { segments: [{ index: 0 }, { index: 1 }] })), true)
})

test('segments pick their own figures and the longest leads by default', () => {
  const longest = stats(90, { segmentIndex: 1 })
  const run = session(1, {
    stats: longest,
    segments: [
      { index: 0, startSeconds: 0, endSeconds: 100, reason: 'start', stats: stats(60) },
      { index: 1, startSeconds: 100, endSeconds: 500, reason: 'settings-change', stats: longest },
      { index: 2, startSeconds: 500, endSeconds: 530, reason: 'settings-change', stats: null },
    ],
  })
  assert.equal(shownSegmentIndex(run, undefined), 1)
  assert.equal(shownSegmentIndex(run, 0), 0)
  assert.equal(shownSegmentIndex(run, 9), 1)
  assert.equal(statsFor(run, undefined).avgFps, 90)
  assert.equal(statsFor(run, 0).avgFps, 60)
  assert.equal(statsFor(run, 2), null)
  assert.equal(statsFor(session(2), 0).avgFps, 87.4)
})

test('changes made at the same moment group together', () => {
  const groups = groupChanges([
    { atSeconds: 10, key: 'a', from: '1', to: '2' }, { atSeconds: 10, key: 'b', from: '1', to: '2' }, { atSeconds: 40, key: 'a', from: '2', to: '3' },
  ])
  assert.deepEqual(groups.map(group => group.length), [2, 1])
})

test('markers sit where a boundary touches the headline segment, which is all the stored series covers', () => {
  const series = Array.from({ length: 101 }, () => 60)
  const change = (atSeconds, key) => ({ atSeconds, key, from: 'a', to: 'b' })
  const seg = (index, startSeconds, endSeconds, avg) => ({ index, startSeconds, endSeconds, reason: index ? 'settings-change' : 'start', stats: stats(avg) })
  // Headline is the second segment: the series starts at the boundary, so the marker is at the left edge.
  const second = session(1, {
    series, seriesStepSeconds: 25, durationSeconds: 3600,
    changes: [change(600, 'upscaler'), change(600, 'taa')],
    stats: stats(70, { segmentIndex: 1 }),
    segments: [seg(0, 40, 600, 60), seg(1, 600, 3600, 70)],
  })
  const [marker, ...rest] = sparkMarkers(second)
  assert.equal(rest.length, 0)
  assert.equal(marker.changes.length, 2)
  assert.equal(marker.before.index, 0)
  assert.equal(marker.after.index, 1)
  assert.ok(marker.percent < 2, String(marker.percent))
  // Headline is the first segment: the marker is at the right edge.
  const first = session(2, { series, seriesStepSeconds: 5, segments: [seg(0, 40, 400, 60), seg(1, 400, 500, 70)] })
  assert.ok(sparkMarkers(first)[0].percent > 98)
  // A boundary that does not touch the headline segment is not drawn.
  const middle = session(6, {
    series, seriesStepSeconds: 5, stats: stats(70, { segmentIndex: 1 }),
    segments: [seg(0, 0, 100, 60), seg(1, 100, 300, 70), seg(2, 300, 400, 65)],
  })
  assert.equal(sparkMarkers(middle).length, 2)
  const far = session(7, { series, seriesStepSeconds: 5, segments: [seg(0, 0, 300, 60), seg(1, 300, 400, 70), seg(2, 400, 450, 65)] })
  assert.deepEqual(sparkMarkers(far).map(item => item.after.index), [1])
  const unmarked = session(3, { series, seriesStepSeconds: 5, durationSeconds: 400, changes: [change(100, 'upscaler')] })
  const [wall] = sparkMarkers(unmarked)
  assert.equal(wall.before, null)
  assert.ok(wall.percent > 24 && wall.percent < 26, String(wall.percent))
  assert.deepEqual(sparkMarkers(session(4, { series: [60] })), [])
  assert.deepEqual(sparkMarkers(session(5)), [])
})

test('unset frame generation counts as off, and a stored zero percentile low counts as missing', () => {
  assert.equal(frameGeneration(session(1, { startSettings: [{ key: 'frame_generation', value: 'default' }] })).on, false)
  const old = normalizeSession({ id: 'p', stats: stats(50, { low1PercentileFps: 0, low01PercentileFps: 0 }) })
  assert.equal(old.stats.low1PercentileFps, null)
  assert.equal(old.stats.low01PercentileFps, null)
})

test('short runs preserve unavailable F9 lows as missing in summaries and comparison data', () => {
  const short = session(1, { stats: stats(50, { low1Fps: null, low01Fps: null }) })
  assert.equal(short.stats.low1Fps, null)
  assert.equal(short.stats.low01Fps, null)
  assert.match(summaryText(short, 'en'), /1% low — \| 0\.1% low —/)
  assert.deepEqual(compareMetrics([short, session(2)])[1].values, [null, 61.18])
})

test('comparison picks stay between none and four', () => {
  let picks = []
  for (const id of ['a', 'b', 'c', 'd', 'e']) picks = togglePick(picks, id)
  assert.deepEqual(picks, ['a', 'b', 'c', 'd'])
  assert.deepEqual(togglePick(picks, 'b'), ['a', 'c', 'd'])
})

test('export files default to the dated benchmark names', () => {
  const day = new Date(2026, 4, 7, 13, 0)
  assert.equal(exportFileName('csv', day), 'vodka-benchmark-2026-05-07.csv')
  assert.equal(exportFileName('changes-csv', day), 'vodka-benchmark-2026-05-07-changes.csv')
  assert.equal(exportFileName('json', day), 'vodka-benchmark-2026-05-07.json')
})

test('sparkline fits its box, pads flat runs and refuses too little data', () => {
  assert.equal(sparkline([60], 200, 48), null)
  const spark = sparkline([60, 30, 60], 200, 48)
  assert.match(spark.line, /^M2 [\d.]+ L100 [\d.]+ L198 [\d.]+$/)
  assert.ok(spark.area.endsWith('Z'))
  const flat = sparkline([60, 60, 60], 200, 48)
  const ys = [...flat.line.matchAll(/ ([\d.]+)/g)].map(match => Number(match[1]))
  assert.ok(ys.every(y => y > 2 && y < 46 && y === ys[0]))
  const points = [...spark.line.matchAll(/ ([\d.]+)/g)].map(match => Number(match[1]))
  assert.ok(points[1] > points[0] && points[1] < 46)
})

test('spark point follows the plotted samples and reports approximate counted time', () => {
  const series = [60, 30, 90]
  assert.deepEqual(sparkPoint(series, 5, 0), { index: 0, fps: 60, seconds: 2.5 })
  assert.deepEqual(sparkPoint(series, 5, 0.5), { index: 1, fps: 30, seconds: 7.5 })
  assert.deepEqual(sparkPoint(series, 5, 1.2), { index: 2, fps: 90, seconds: 12.5 })
  assert.deepEqual(sparkPoint(series, 5, -1), { index: 0, fps: 60, seconds: 2.5 })
  assert.deepEqual(sparkPoint([60, NaN, 90], 5, 1), { index: 1, fps: 90, seconds: 7.5 })
  assert.equal(sparkPoint([60], 5, 0), null)
  assert.equal(sparkPoint(series, 0, 0), null)
  assert.equal(sparkPoint(series, 5, NaN), null)
})

test('editable charts use original bucket boundaries, not average steps or edited headline stats', () => {
  const run = session(1, {
    series: [60, 30, 90], seriesBounds: [0, 2, 5, 6], seriesSegmentIndex: 0, editable: true,
    exclusions: [{ segmentIndex: 0, startSeconds: 2, endSeconds: 5 }],
    stats: stats(100, { segmentIndex: 1, excludedSeconds: 3 }),
  })

  assert.equal(chartFraction(run, 1), 3.5 / 6)
  assert.deepEqual(chartPoint(run, 3.5 / 6), { index: 1, fps: 30, seconds: 3.5 })
  assert.deepEqual(chartPoint(run, 1), { index: 2, fps: 90, seconds: 5.5 })
  assert.ok(caveats(session(2), run).includes('exclusions'))
  assert.match(summaryText(run, 'en'), /manually filtered/)
  assert.equal(normalizeSession({}).editable, false)
})

test('timeline handles move continuously and stay ordered inside the original duration', () => {
  assert.deepEqual(moveTimelineEndpoint({ start: 0, end: 10 }, 10, 'start', 2.345), { start: 2.345, end: 10 })
  assert.deepEqual(moveTimelineEndpoint({ start: 2, end: 8 }, 10, 'end', 6.789), { start: 2, end: 6.789 })
  assert.deepEqual(moveTimelineEndpoint({ start: 2, end: 8 }, 10, 'start', -5), { start: 0, end: 8 })
  assert.deepEqual(moveTimelineEndpoint({ start: 2, end: 8 }, 10, 'end', 50), { start: 2, end: 10 })
  assert.deepEqual(moveTimelineEndpoint({ start: 2, end: 8 }, 10, 'start', 9), { start: 7.999, end: 8 })
  assert.deepEqual(moveTimelineEndpoint({ start: 2, end: 8 }, 10, 'end', 1), { start: 2, end: 2.001 })
  assert.deepEqual(moveTimelineEndpoint({ start: 0, end: 0.0005 }, 0.0005, 'end', 0), { start: 0, end: 0.0005 })
})

test('a single retained chart bucket still reports FPS at both timeline endpoints', () => {
  const run = session(1, { series: [100], seriesBounds: [0, 0.6], editable: true })
  assert.deepEqual(chartPoint(run, 0), { index: 0, fps: 100, seconds: 0.3 })
  assert.deepEqual(chartPoint(run, 1), { index: 0, fps: 100, seconds: 0.3 })
})

test('the kept range is restored from saved outside-range filters, not from edited duration', () => {
  const run = session(1, {
    seriesBounds: [0, 2, 4, 6, 10], stats: stats(60, { measuredSeconds: 6 }),
    exclusions: [
      { segmentIndex: 0, startSeconds: 8, endSeconds: 10 },
      { segmentIndex: 1, startSeconds: 0, endSeconds: 30 },
      { segmentIndex: 0, startSeconds: 0, endSeconds: 2 },
    ],
  })
  assert.deepEqual(keptTimelineRange(run), { start: 2, end: 8 })
  assert.deepEqual(keptTimelineRange({ ...run, exclusions: [] }), { start: 0, end: 10 })
  assert.equal(keptTimelineRange({ ...run, exclusions: [{ segmentIndex: 0, startSeconds: 0, endSeconds: 10 }] }), null)
  assert.equal(keptTimelineRange({ ...run, exclusions: [{ segmentIndex: 0, startSeconds: 4, endSeconds: 5 }] }), null)
})

test('the page is wired to the contract commands and stays on theme tokens', () => {
  const css = readFileSync(new URL('../src/pages/benchmark.css', import.meta.url), 'utf8')
  assert.doesNotMatch(css.replace(/\/\*[\s\S]*?\*\//g, ''), /#[0-9a-f]{3,8}\b|rgba?\(|margin-left|padding-left|text-align:\s*(left|right)|\b(left|right)\s*:/i)
  const api = readFileSync(new URL('../src/api/benchmark.ts', import.meta.url), 'utf8')
  for (const command of ['perf_list', 'perf_rename', 'perf_delete', 'perf_clear', 'perf_export']) assert.ok(api.includes(`'${command}'`), command)
  assert.match(api, /'csv' \| 'changes-csv' \| 'json'/)
})

test('the shell forwards timeline clicks and their trigger to the benchmark page', async () => {
  const source = readFileSync(new URL('../src/shell.ts', import.meta.url), 'utf8')
  const parsed = ts.createSourceFile('shell.ts', source, ts.ScriptTarget.Latest, true)
  const action = parsed.statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === 'runAction')
  assert.ok(action)
  const compiled = ts.transpileModule(action.getText(parsed), {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  }).outputText
  const calls = []
  const run = new Function('runBenchmarkAction', `${compiled}\nreturn runAction`)((...args) => calls.push(args))
  const button = { dataset: { id: '1' } }
  for (const name of ['bench-timeline', 'bench-range-start', 'bench-range-end', 'bench-include-range', 'bench-reset-ranges']) {
    await run(name, button)
    assert.deepEqual(calls.at(-1), [name, button], `${name} was not dispatched`)
  }
})

test('the recording chip follows the launch-time state and outside redraws spare a rename', () => {
  const page = readFileSync(new URL('../src/pages/benchmark.ts', import.meta.url), 'utf8')
  const main = readFileSync(new URL('../src/main.ts', import.meta.url), 'utf8')
  assert.match(page, /launchRecording \?\? /)
  assert.match(main, /noteProcessStatus\(/)
  assert.match(main, /redrawBenchmark\(\)/)
  assert.match(main, /listen\('perf-changed'/)
  assert.doesNotMatch(page, /Frame generation was on\. FPS counts rendered frames only/)
  assert.match(page, /Game FPS \(before frame generation\)/)
})

test('user-visible wording says Benchmark and never Performance for the tab', () => {
  const page = readFileSync(new URL('../src/pages/benchmark.ts', import.meta.url), 'utf8')
  const shell = readFileSync(new URL('../src/shell.ts', import.meta.url), 'utf8')
  const controls = readFileSync(new URL('../src/controls.ts', import.meta.url), 'utf8')
  assert.doesNotMatch(page, /(t|tx)\('[^']*[Pp]erformance/)
  assert.match(shell, /Benchmark: \{ label: 'Benchmark'/)
  assert.match(controls, /label: 'Record benchmark history'/)
  assert.match(page, /Results come from ordinary play sessions, not a fixed test scene\./)
})

test('the page root beats the runtimes-stack reset and labels never shrink', () => {
  const css = readFileSync(new URL('../src/pages/benchmark.css', import.meta.url), 'utf8')
  assert.match(css, /#canvas \.benchmark-page\s*\{[^}]*display:\s*grid;[^}]*gap:\s*14px/)
  assert.match(css, /\.bench-kv dt\s*\{[^}]*flex:\s*none;[^}]*overflow-wrap:\s*normal/)
})

test('markers are keyboard reachable buttons with a described tooltip, and the export menu has all three formats', () => {
  const page = readFileSync(new URL('../src/pages/benchmark.ts', import.meta.url), 'utf8')
  assert.match(page, /<button type="button" class="bench-mark-btn"[^`]*aria-describedby=/)
  assert.match(page, /role="tooltip"/)
  for (const format of ['bench-export-csv', 'bench-export-changes', 'bench-export-json']) assert.ok(page.includes(`data-action="${format}"`), format)
  assert.match(page, /CSV \(one row per run\)/)
  assert.match(page, /CSV \(setting changes\)/)
  assert.match(page, /JSON \(full, with explanations\)/)
})
