// Typed client for the FastAPI backend (ui/server.py).

export type Decision =
  | 'RELAY_ALARM'
  | 'PRE_ALARM_VLM_CONFIRMED'
  | 'PRE_ALARM_UNVERIFIED'
  | 'NOTIFICATION_SUPPRESSED_HNM'
  | 'NOTIFICATION_DEPRIORITIZED_VLM'

export interface VLMVerdict {
  is_hazardous: boolean
  hazard_type: string
  confidence: number
  reasoning: string
  operator_summary: string
}

export interface Alert {
  event_id: string
  track_id: number
  camera_id: string
  timestamp: number
  decision: Decision
  relay_fired: boolean
  relay_rule: string | null
  candidate: {
    track_score: number
    bbox: { x1: number; y1: number; x2: number; y2: number; confidence: number; label: string }
    sustained_sec: number
  }
  vlm_status: string
  vlm_verdict: VLMVerdict | null
  vlm_disagrees_with_relay: boolean
  hnm_matched_id: string | null
  hnm_similarity: number | null
  vlm_latency_ms: number | null
  has_evidence: boolean
  markable: boolean
  vlm_inputs?: boolean // saved VLM input frames: this event can be sent to the VLM
}

export interface RunSummary {
  video: string
  camera_id: string
  detector: Backend
  vlm_live: boolean
  status: 'queued' | 'running' | 'done' | 'stopped' | 'error'
  error: string | null
  video_ts: number
  duration_sec: number | null
  frames: number
  relay_fired: boolean
  relay_first_ts: number | null
  relay_ts: number[]
  n_events: number
  n_relay: number
  n_pre_alarms: number
  vlm: {
    verified: number
    hazardous: number
    disagrees_with_relay: number
    pending_live: number
    to_verify: number
    ms_mean: number | null
    verify_status: 'queued' | 'running' | 'done' | null
  }
  path_a_ms_mean: number | null
  path_a_ms_p95: number | null
  deadline_misses: number
  frame_seq: number
  started_at: number | null
  finished_at: number | null
}

export interface RunResult extends RunSummary {
  events: Alert[]
}

export interface Clip {
  id: string
  name: string
  group: 'cctv' | 'web' | 'upload'
  gt: GroundTruth | null
  camera_id: string
  duration_sec: number | null
  width: number | null
  height: number | null
  temporary: boolean
  queued: boolean
  run: RunSummary | null
}

export interface TryStatus {
  detecting: boolean
  current: string | null
  queue: string[]
  queue_total: number
  realtime: boolean
  frame_seq: number
  verify: { running: boolean; done: number; total: number; current: string | null; error: string | null; event_id?: string | null }
}

export interface Status {
  detector: { default: Backend; loaded: string[] }
  try: TryStatus
  site_context: { lines: string[]; version: number; author: string }
  vlm: { enabled: boolean; model: string }
  benchmark: BenchStatus
  gpu_busy: string | null
  hnm_enabled: boolean
}

export interface HNMEntry {
  id: string
  camera_id: string
  bbox: number[]
  label_reason: string
  author: string
  approver: string | null
  created_ts: number
  expires_ts: number
  active: boolean
  match_count: number
}

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method }
  if (body instanceof FormData) init.body = body
  else if (body !== undefined) {
    init.body = JSON.stringify(body)
    init.headers = { 'Content-Type': 'application/json' }
  }
  const res = await fetch(url, init)
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const j = await res.json()
      if (j?.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch {
      /* not JSON */
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

const q = (video: string) => `video=${encodeURIComponent(video)}`

export const api = {
  status: () => req<Status>('GET', '/api/status'),
  clips: () => req<Clip[]>('GET', '/api/clips'),
  upload: (items: { file: File; path: string }[]) => {
    const fd = new FormData()
    for (const it of items) {
      fd.append('files', it.file)
      fd.append('paths', it.path)
    }
    return req<{ ids: string[] }>('POST', '/api/uploads', fd)
  },
  removeUpload: (video: string) => req('DELETE', `/api/uploads?${q(video)}`),
  run: (videos: string[], detector: Backend, vlm: boolean, realtime: boolean) =>
    req('POST', '/api/try/run', { videos, detector, vlm, realtime }),
  stop: () => req('POST', '/api/try/stop'),
  result: (video: string) => req<RunResult>('GET', `/api/try/result?${q(video)}`),
  verify: (videos: string[], event_ids?: string[]) => req<{ events: number }>('POST', '/api/try/verify', { videos, event_ids }),
  saveSiteContext: (lines: string[], author: string) =>
    req<{ version: number }>('PUT', '/api/site-context', { lines, author }),
  feedback: (video: string, event_id: string, reason: string, author: string, approver: string) =>
    req<{ entry_id: string }>('POST', '/api/feedback', { video, event_id, reason, author, approver }),
  hnm: () => req<HNMEntry[]>('GET', '/api/hnm'),
  deactivate: (id: string) => req('POST', `/api/hnm/${encodeURIComponent(id)}/deactivate`),
}

export const media = {
  thumb: (video: string) => `/api/thumb?${q(video)}`,
  preview: (video: string) => `/api/preview?${q(video)}`,
  frame: (video: string, seq: number) => `/api/try/frame.jpg?${q(video)}&s=${seq}`,
  evidence: (video: string, eventId: string, bust: string | number) =>
    `/api/try/evidence?${q(video)}&event_id=${encodeURIComponent(eventId)}&v=${bust}`,
}

/** Seconds per VLM call, for time estimates in buttons. */
export const VLM_SEC_PER_EVENT = 15

export const benchApi = {
  results: () => req<BenchResult[]>('GET', '/api/benchmarks'),
  status: () => req<BenchStatus & { lines: string[] }>('GET', '/api/benchmarks/status'),
  run: (detector: Backend, vlm: boolean) => req('POST', '/api/benchmarks/run', { detector, vlm }),
  stop: () => req('POST', '/api/benchmarks/stop'),
}

export type Backend = 'yolo' | 'rtdetr'
export const BACKEND_LABEL: Record<Backend, string> = { yolo: 'YOLO11s', rtdetr: 'RT-DETR-L' }

export interface GroundTruth {
  label: number
  event_start_sec: number | null
  site_id: string
  split: string
  manifest: string
}

export interface Video {
  id: string
  name: string
  group: 'cctv' | 'web'
  gt: GroundTruth | null
}

export interface BenchStatus {
  running: boolean
  tag: string | null
  detector: Backend | null
  vlm: boolean | null
  done: number
  total: number
  returncode: number | null
  started_at: number | null
}

export interface StreamMetrics {
  tp: number
  fn: number
  false_alarms: number
  neg_hours: number
  fa_per_cam_hour: number | null
  recall: number | null
  precision: number | null
  ttd_median: number | null
  ttd_p90: number | null
}

export interface BenchClip {
  video: string
  site_id: string
  label: number
  event_start_sec: number | null
  duration_sec: number
  first_raw_alarm: number | null
  first_relay: number | null
  first_pathA_notif: number | null
  first_full_notif: number | null
  relay_ts: number[]
  n_pathA_notif: number
  n_full_notif: number
  n_suppressed: number
  vlm_statuses: Record<string, number>
}

export interface BenchResult {
  tag: string
  manifest: string
  detector: Backend
  weights: string
  vlm: boolean
  vlm_model: string
  calibrated: boolean
  finished_at: number
  streams: Record<string, StreamMetrics>
  missed_due_to_advisory: number
  path_a_ms: { mean: number | null; p95: number | null }
  vlm_ms: { mean: number | null; p95: number | null }
  vlm_statuses: Record<string, number>
  clips: BenchClip[]
}
