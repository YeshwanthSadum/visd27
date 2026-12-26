import type { Clip, GroundTruth, RunSummary } from '../../api'

export const err = (e: unknown) => String((e as Error)?.message ?? e)

export const fmtSec = (s: number | null | undefined, digits = 1) => (s == null ? '–' : `${s.toFixed(digits)} s`)

export function fmtClock(s: number | null | undefined) {
  if (s == null || !isFinite(s)) return '–:––'
  const m = Math.floor(s / 60)
  return `${m}:${String(Math.floor(s % 60)).padStart(2, '0')}`
}

export const GROUP_LABEL: Record<Clip['group'], string> = {
  upload: 'Uploaded · temporary',
  cctv: 'CCTV · VisiFire',
  web: 'Web clips',
}

/** "smoke at 6.0 s" / "no fire" / null when there is no ground truth. */
export function gtText(gt: GroundTruth | null, short = false): string | null {
  if (!gt) return null
  if (!gt.label) return 'no fire'
  const what = short ? 'fire' : 'fire/smoke'
  return gt.event_start_sec != null ? `${what} at ${gt.event_start_sec.toFixed(1)} s` : what
}

export type Verdict = 'caught' | 'early' | 'missed' | 'false' | 'quiet' | 'fired' | null

/** How a run compares with ground truth: drives badges and the Results scorebar. */
export function runVerdict(gt: GroundTruth | null, run: RunSummary | null): Verdict {
  if (!run || run.status === 'running' || run.status === 'queued') return null
  if (!gt) return run.relay_fired ? 'fired' : null
  if (!gt.label) return run.relay_fired ? 'false' : 'quiet'
  if (!run.relay_fired) return 'missed'
  if (gt.event_start_sec != null && run.relay_first_ts != null && run.relay_first_ts < gt.event_start_sec) return 'early'
  return 'caught'
}

/** Relay time relative to the ground-truth onset, e.g. "+0.4 s" or "7.0 s early". */
export function relayDelta(gt: GroundTruth | null, run: RunSummary | null): string | null {
  if (!gt?.label || gt.event_start_sec == null || run?.relay_first_ts == null) return null
  const d = run.relay_first_ts - gt.event_start_sec
  return d < 0 ? `${(-d).toFixed(1)} s early` : `+${d.toFixed(1)} s`
}

export const DECISION_LABEL: Record<string, string> = {
  RELAY_ALARM: 'Relay alarm',
  PRE_ALARM_VLM_CONFIRMED: 'Pre-alarm · VLM confirmed',
  PRE_ALARM_UNVERIFIED: 'Pre-alarm',
  NOTIFICATION_SUPPRESSED_HNM: 'Suppressed · known false alarm',
  NOTIFICATION_DEPRIORITIZED_VLM: 'Pre-alarm · VLM says not a fire',
}

export const VLM_STATUS_LABEL: Record<string, string> = {
  pending: 'not verified yet',
  timeout: 'timed out (can be verified again)',
  error: 'failed (can be verified again)',
  invalid_output: 'unreadable answer (can be verified again)',
  dropped_stale: 'skipped: this track already has a verdict',
  skipped_cooldown: 'skipped: this camera was checked a few seconds earlier',
}
