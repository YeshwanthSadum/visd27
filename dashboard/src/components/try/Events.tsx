import { useEffect, useRef, useState } from 'react'
import { api, media, type Alert, type Clip, type RunResult } from '../../api'
import { estimate } from './RunBar'
import { err, VLM_STATUS_LABEL } from './helpers'

interface Props {
  clip: Clip | null
  result: RunResult | null
  pickedEvent: string | null
  onPick: (id: string) => void
  canVerify: boolean
  busyReason: string | null
  verifyingEvent: string | null
  onVerify: () => void
  onVerifyEvent: (eventId: string) => void
  onError: (m: string) => void
  onInfo: (m: string) => void
  onTaught: () => void
}

export function Events(props: Props) {
  const { clip, result, pickedEvent, onPick, canVerify, onVerify, onError, onInfo, onTaught } = props
  const run = clip?.run
  const events = result?.events ?? []
  const toVerify = run?.vlm.to_verify ?? 0
  const verifying = run?.vlm.verify_status === 'running' || run?.vlm.verify_status === 'queued'
  return (
    <section className="panel events">
      <div className="panel-h">
        <h2>Events</h2>
        <span className="spacer" />
        {run && (
          <span className="small muted">
            {run.status === 'running' ? `${events.length} so far` : `${events.length} · relay first`}
          </span>
        )}
      </div>
      <div className="scroll">
        {!clip ? (
          <div className="empty">
            <div className="empty-icon">☝</div>Click a clip in the table to see its events and evidence.
          </div>
        ) : !run ? (
          <div className="empty">
            <div className="empty-icon">▶</div>Play the clip to check it, then press <b>Run detection</b>.<br />
            Alarms appear here as they happen.
          </div>
        ) : !events.length ? (
          <div className="empty">
            {run.status === 'running' ? (
              <>
                <span className="spinner" /> Watching… no events yet.
              </>
            ) : (
              <>No events: the detector stayed quiet on this clip.</>
            )}
          </div>
        ) : null}

        {run && toVerify > 0 && !verifying && run.status !== 'running' && (
          <div className="callout">
            <span>
              The VLM hasn't checked {toVerify} {toVerify === 1 ? 'event' : 'events'} of this clip yet.
            </span>
            <span className="spacer" />
            {canVerify && (
              <button className="link" onClick={onVerify}>
                Verify · {estimate(toVerify)}
              </button>
            )}
          </div>
        )}

        {clip &&
          events.map((e) => (
            <EventCard
              key={e.event_id}
              video={clip.id}
              e={e}
              open={pickedEvent === e.event_id}
              onPick={() => onPick(e.event_id)}
              canVerify={canVerify}
              busyReason={props.busyReason}
              verifying={props.verifyingEvent === e.event_id}
              onVerify={() => props.onVerifyEvent(e.event_id)}
              onError={onError}
              onInfo={onInfo}
              onTaught={onTaught}
            />
          ))}
      </div>
    </section>
  )
}

interface CardProps {
  video: string
  e: Alert
  open: boolean
  onPick: () => void
  canVerify: boolean
  busyReason: string | null
  verifying: boolean
  onVerify: () => void
  onError: (m: string) => void
  onInfo: (m: string) => void
  onTaught: () => void
}

function EventCard({ video, e, open, onPick, canVerify, busyReason, verifying, onVerify, onError, onInfo, onTaught }: CardProps) {
  const ref = useRef<HTMLDivElement>(null)
  const [teach, setTeach] = useState(false)
  useEffect(() => {
    if (open) ref.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [open])
  const v = e.vlm_verdict
  const suppressed = e.decision === 'NOTIFICATION_SUPPRESSED_HNM'
  const tag = e.relay_fired
    ? { cls: 'b-relay', text: `RELAY · ${(e.relay_rule ?? '').split('_')[0]}` }
    : suppressed
      ? { cls: 'b-neg', text: 'SUPPRESSED' }
      : { cls: 'b-warn', text: 'PRE-ALARM' }
  return (
    <div ref={ref} className={`ev ${e.relay_fired ? 'ev-relay' : ''} ${open ? 'open' : ''}`} onClick={onPick}>
      <div className="ev-h">
        <span className={`badge ${tag.cls}`}>{tag.text}</span>
        <span>
          track #{e.track_id} · {e.candidate.bbox.label} {e.candidate.bbox.confidence.toFixed(2)}
        </span>
        <span className="t small muted">{e.timestamp.toFixed(1)} s</span>
      </div>
      {e.has_evidence && (open || e.relay_fired) && (
        <img src={media.evidence(video, e.event_id, `${e.vlm_status}`)} alt="evidence" loading="lazy" />
      )}
      <div className="ev-b">
        {suppressed ? (
          <span className="muted">
            Matches a known false alarm ({e.hnm_matched_id}, similarity {e.hnm_similarity?.toFixed(2)}). Kept for the record.
          </span>
        ) : e.vlm_status === 'ok' && v ? (
          <div className="vlm">
            <span className="vlm-icon">VLM</span>
            <span>
              <b>
                {v.is_hazardous ? `${cap(v.hazard_type)}, hazardous` : `Not hazardous (${v.hazard_type})`}
              </b>{' '}
              · {v.confidence.toFixed(2)}
              {e.decision === 'PRE_ALARM_VLM_CONFIRMED' && <span className="badge b-done">confirmed</span>}
              <br />
              <span className="muted">{v.operator_summary}</span>
              {e.vlm_disagrees_with_relay && (
                <div className="t-warn small">The VLM disagrees; the relay alarm stands (the VLM is advisory).</div>
              )}
            </span>
          </div>
        ) : e.vlm_status === 'pending' && e.relay_fired ? (
          <span className="muted">VLM: not checked · the relay has already fired; the VLM can't change that</span>
        ) : (
          <span className="muted">VLM: {VLM_STATUS_LABEL[e.vlm_status] ?? e.vlm_status}</span>
        )}
        {verifying ? (
          <span className="small">
            <span className="spinner" /> VLM checking this event…
          </span>
        ) : (
          e.vlm_inputs && (
            <div className="ev-actions">
              <button
                className="btn small-btn"
                disabled={!canVerify}
                title={canVerify ? 'Send this event to the VLM (advisory, ~15 s)' : (busyReason ?? 'VLM unavailable')}
                onClick={(ev) => {
                  ev.stopPropagation()
                  onVerify()
                }}
              >
                {e.vlm_status === 'ok' ? '↻ Ask VLM again' : '▶ Run VLM on this event'}
              </button>
            </div>
          )
        )}
        {e.markable && !teach && (
          <div>
            <button
              className="link"
              onClick={(ev) => {
                ev.stopPropagation()
                setTeach(true)
              }}
            >
              Not a fire? Teach it this is a false alarm…
            </button>
          </div>
        )}
        {teach && (
          <TeachForm video={video} e={e} onClose={() => setTeach(false)} onError={onError} onInfo={onInfo} onDone={onTaught} />
        )}
      </div>
    </div>
  )
}

const cap = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s)

function TeachForm(p: { video: string; e: Alert; onClose: () => void; onError: (m: string) => void; onInfo: (m: string) => void; onDone: () => void }) {
  const [reason, setReason] = useState('')
  const [author, setAuthor] = useState('')
  const [approver, setApprover] = useState('')
  const save = async () => {
    try {
      const r = await api.feedback(p.video, p.e.event_id, reason.trim(), author.trim(), approver.trim())
      p.onInfo(`Saved as known false alarm ${r.entry_id} for camera ${p.e.camera_id}`)
      p.onDone()
      p.onClose()
    } catch (x) {
      p.onError(err(x))
    }
  }
  return (
    <div className="teach" onClick={(ev) => ev.stopPropagation()}>
      <div className="small muted">
        Similar pre-alarms on camera <span className="mono">{p.e.camera_id}</span> will stop notifying. The relay is never
        affected.
      </div>
      <input placeholder="What is it? e.g. steam from the boiler pipe" value={reason} onChange={(x) => setReason(x.target.value)} />
      <div className="row">
        <input placeholder="Your name" value={author} onChange={(x) => setAuthor(x.target.value)} />
        <input placeholder="Approved by" value={approver} onChange={(x) => setApprover(x.target.value)} />
      </div>
      <div className="row">
        <span className="spacer" />
        <button className="btn" onClick={p.onClose}>
          Cancel
        </button>
        <button className="btn primary" disabled={!reason.trim() || !author.trim() || !approver.trim()} onClick={save}>
          Save false alarm
        </button>
      </div>
    </div>
  )
}
