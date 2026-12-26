import { useEffect, useRef } from 'react'
import { BACKEND_LABEL, media, type Alert, type Clip, type RunResult } from '../../api'
import { fmtClock, fmtSec, gtText, relayDelta } from './helpers'

export type PlayerMode = 'original' | 'detector'

interface Props {
  clip: Clip
  result: RunResult | null
  mode: PlayerMode
  setMode: (m: PlayerMode) => void
  pickedEvent: string | null
  onPickEvent: (eventId: string) => void
}

export function Stage({ clip, result, mode, setMode, pickedEvent, onPickEvent }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const run = clip.run
  const running = run?.status === 'running'
  const gt = gtText(clip.gt)
  const kind = clip.group === 'cctv' ? 'CCTV' : clip.group === 'web' ? 'Web clip' : 'Uploaded · temporary'

  // Jump the original video to an event when one is picked from the timeline or the list.
  const seek = (t: number) => {
    if (videoRef.current) videoRef.current.currentTime = Math.max(0, t - 1)
  }
  useEffect(() => {
    const ev = result?.events.find((e) => e.event_id === pickedEvent)
    if (ev && mode === 'original') seek(ev.timestamp)
  }, [pickedEvent]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <>
      <div className="title">
        <h2 title={clip.name}>{clip.name}</h2>
        {gt && <span className={`badge ${clip.gt?.label ? 'b-fire' : 'b-neg'}`}>{gt}</span>}
        <span className="small muted">
          {kind} · camera <span className="mono">{clip.camera_id}</span> · {fmtSec(clip.duration_sec, 0)}
          {clip.width ? ` · ${clip.width}×${clip.height}` : ''}
        </span>
      </div>

      <div className="player">
        {mode === 'original' ? (
          <video
            ref={videoRef}
            key={clip.id}
            src={media.preview(clip.id)}
            poster={media.thumb(clip.id)}
            controls
            preload="metadata"
          />
        ) : run ? (
          <img src={media.frame(clip.id, run.frame_seq)} alt="detector view" />
        ) : (
          <div className="player-empty">Run detection to see the detector view</div>
        )}
        <div className="playtools">
          <div className="seg seg-dark">
            <button className={mode === 'original' ? 'active' : ''} onClick={() => setMode('original')}>
              Original
            </button>
            <button className={mode === 'detector' ? 'active' : ''} disabled={!run} onClick={() => setMode('detector')}>
              Detector view
            </button>
          </div>
        </div>
        {mode === 'detector' && run && (
          <div className="ovl">
            {running ? <span className="tag live">● LIVE</span> : <span className="tag">Last frame</span>}
            <span className="tag">t = {run.video_ts.toFixed(1)} s</span>
            {run.path_a_ms_mean != null && <span className="tag">{run.path_a_ms_mean.toFixed(0)} ms / frame</span>}
          </div>
        )}
      </div>

      <Timeline
        clip={clip}
        result={result}
        pickedEvent={pickedEvent}
        onPick={(e) => {
          onPickEvent(e.event_id)
          if (mode === 'original') seek(e.timestamp)
        }}
      />
      {run && !running && run.status !== 'queued' && <Summary clip={clip} result={result} />}
    </>
  )
}

function Timeline({ clip, result, pickedEvent, onPick }: {
  clip: Clip
  result: RunResult | null
  pickedEvent: string | null
  onPick: (e: Alert) => void
}) {
  const dur = clip.duration_sec || result?.duration_sec || 0
  if (!dur) return null
  const pct = (t: number) => `${Math.min(100, Math.max(0, (100 * t) / dur))}%`
  const run = clip.run
  const onset = clip.gt?.label ? clip.gt.event_start_sec : null
  return (
    <div>
      <div className="timeline">
        <div className="track" />
        {run?.status === 'running' && <div className="fill" style={{ width: pct(run.video_ts) }} />}
        {onset != null && (
          <>
            <div className="gt" style={{ left: pct(onset), right: 0 }} title={`Ground truth: fire/smoke from ${onset} s`} />
            <span className="lbl" style={{ left: pct(onset) }}>
              {onset.toFixed(1)} s
            </span>
          </>
        )}
        {(result?.events ?? [])
          .slice()
          .sort((a, b) => Number(a.relay_fired) - Number(b.relay_fired)) // relay markers on top
          .map((e) => (
            <button
              key={e.event_id}
              className={`mk ${e.relay_fired ? 'mk-relay' : e.decision === 'NOTIFICATION_SUPPRESSED_HNM' ? 'mk-muted' : 'mk-pre'} ${pickedEvent === e.event_id ? 'mk-on' : ''}`}
              style={{ left: pct(e.timestamp) }}
              title={`${e.relay_fired ? 'Relay alarm' : 'Pre-alarm'} at ${e.timestamp.toFixed(1)} s · click to jump`}
              onClick={() => onPick(e)}
            />
          ))}
        <span className="lbl lbl-end">{fmtClock(dur)}</span>
      </div>
      <div className="legend">
        {onset != null && (
          <span>
            <i className="lg-gt" />
            fire/smoke (ground truth)
          </span>
        )}
        <span>
          <i className="lg-relay" />
          relay alarm
        </span>
        <span>
          <i className="lg-pre" />
          pre-alarm
        </span>
        <span className="spacer" />
        <span>{result?.events.length ? 'Click a marker to jump to it' : run ? '' : 'Run detection to see events here'}</span>
      </div>
    </div>
  )
}

function Summary({ clip, result }: { clip: Clip; result: RunResult | null }) {
  const r = result ?? clip.run
  if (!r) return null
  const delta = relayDelta(clip.gt, r)
  const v = r.vlm
  return (
    <div className="summary">
      <div className={`stat ${r.relay_fired ? 'stat-red' : ''}`}>
        <span className="small muted">Relay</span>
        <b>{r.relay_fired ? `Fired at ${fmtSec(r.relay_first_ts)}` : 'Did not fire'}</b>
        <span className="small">
          {delta
            ? delta.includes('early')
              ? `${delta} before the labelled onset`
              : `${delta.slice(1)} after smoke appears`
            : r.relay_fired
              ? `${r.n_relay} relay events`
              : clip.gt?.label
                ? `missed: smoke from ${fmtSec(clip.gt.event_start_sec)}`
                : 'quiet: no fire in this clip'}
        </span>
      </div>
      <div className="stat">
        <span className="small muted">Events</span>
        <b>{r.n_events}</b>
        <span className="small">
          {r.n_relay} relay · {r.n_pre_alarms} pre-alarms
        </span>
      </div>
      <div className="stat">
        <span className="small muted">VLM (advisory)</span>
        <b>
          {v.verify_status === 'running' || v.verify_status === 'queued' || v.pending_live
            ? 'verifying…'
            : v.verified
              ? `${v.verified} verified`
              : 'not run'}
        </b>
        <span className="small">
          {v.verified
            ? `${v.hazardous} hazardous${v.disagrees_with_relay ? ` · ${v.disagrees_with_relay} disagree` : ''}${v.ms_mean ? ` · ${(v.ms_mean / 1000).toFixed(1)} s avg` : ''}`
            : v.to_verify
              ? `${v.to_verify} events can be verified`
              : 'nothing to verify'}
        </span>
      </div>
      <div className="stat">
        <span className="small muted">Detector</span>
        <b>{BACKEND_LABEL[r.detector]}</b>
        <span className="small">
          {r.path_a_ms_mean?.toFixed(0) ?? '–'} ms / frame · {r.deadline_misses} misses
        </span>
      </div>
    </div>
  )
}
