import { useState } from 'react'
import { BACKEND_LABEL, media, type Clip, type TryStatus } from '../../api'
import { RunBadge } from './ClipList'
import { estimate } from './RunBar'
import { fmtSec, gtText, relayDelta, runVerdict } from './helpers'

interface Props {
  clips: Clip[] // clips run (or queued) this session
  st: TryStatus | null
  gpuBusy: string | null
  vlmEnabled: boolean
  onOpen: (id: string) => void
  onVerify: (ids: string[]) => void
  onRunAgain: (ids: string[]) => void
  onStop: () => void
}

export function Results({ clips, st, gpuBusy, vlmEnabled, onOpen, onVerify, onRunAgain, onStop }: Props) {
  const [sel, setSel] = useState<Set<string>>(new Set())
  const picked = clips.filter((c) => sel.has(c.id))
  const events = picked.reduce((n, c) => n + (c.run?.vlm.to_verify ?? 0), 0)
  const verifiable = picked.filter((c) => (c.run?.vlm.to_verify ?? 0) > 0)
  const allTicked = clips.length > 0 && clips.every((c) => sel.has(c.id))
  const toggle = (id: string) =>
    setSel((s) => {
      const n = new Set(s)
      if (n.has(id)) n.delete(id)
      else n.add(id)
      return n
    })

  if (!clips.length)
    return (
      <div className="empty">
        <div className="empty-icon">▤</div>
        Nothing run yet. Open a clip and press <b>Run detection</b>, or tick several clips in the list and press{' '}
        <b>Detect</b>.
      </div>
    )

  return (
    <div className="results">
      <Scorebar clips={clips} />
      {st?.detecting && (
        <div className="callout">
          <span className="spinner" /> Running clip {Math.max(1, st.queue_total - st.queue.length)} of {st.queue_total}
          {st.current ? ` · ${st.current.split('/').pop()}` : ''}
          <span className="spacer" />
          <button className="btn stop" onClick={onStop}>
            ■ Stop queue
          </button>
        </div>
      )}
      {st?.verify.running && (
        <div className="callout">
          <span className="spinner" /> VLM verifying · {st.verify.done} / {st.verify.total} events
          {st.verify.current ? ` · ${st.verify.current}` : ''}
          <span className="spacer" />
          <button className="btn stop" onClick={onStop}>
            ■ Stop
          </button>
        </div>
      )}
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th style={{ width: 28 }}>
                <input
                  type="checkbox"
                  checked={allTicked}
                  onChange={() => setSel(allTicked ? new Set() : new Set(clips.map((c) => c.id)))}
                />
              </th>
              <th>Clip</th>
              <th>Ground truth</th>
              <th>Relay</th>
              <th>Events</th>
              <th>VLM</th>
              <th>Detector</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {clips.map((c) => (
              <ResultRow key={c.id} c={c} ticked={sel.has(c.id)} onTick={() => toggle(c.id)} onOpen={() => onOpen(c.id)} />
            ))}
          </tbody>
        </table>
      </div>
      <div className="runbar">
        <span className="small muted grow">
          Click a row to open the clip. The relay result comes from the detector only; the VLM adds advisory verdicts.
        </span>
        <button className="btn" disabled={!picked.length || !!gpuBusy} onClick={() => onRunAgain(picked.map((c) => c.id))}>
          Run ticked clips again
        </button>
        {vlmEnabled && (
          <button
            className="btn primary"
            disabled={!events || !!gpuBusy}
            title={gpuBusy ?? (events ? '' : 'Tick clips that have events to verify')}
            onClick={() => onVerify(verifiable.map((c) => c.id))}
          >
            Verify {verifiable.length} {verifiable.length === 1 ? 'clip' : 'clips'} with VLM
            {events ? ` · ${events} events · ${estimate(events)}` : ''}
          </button>
        )}
      </div>
    </div>
  )
}

function ResultRow({ c, ticked, onTick, onOpen }: { c: Clip; ticked: boolean; onTick: () => void; onOpen: () => void }) {
  const r = c.run
  const v = runVerdict(c.gt, r)
  const delta = relayDelta(c.gt, r)
  const gt = gtText(c.gt)
  return (
    <tr className={`res-row ${v === 'early' || v === 'false' ? 'row-warn' : r?.relay_fired ? 'row-hit' : ''}`} onClick={onOpen}>
      <td onClick={(e) => e.stopPropagation()}>
        <input type="checkbox" checked={ticked} onChange={onTick} />
      </td>
      <td className="td-clip">
        <div className="cell-clip">
          <img src={media.thumb(c.id)} alt="" loading="lazy" />
          <span className="cell-name" title={c.name}>
            {c.name}
          </span>
          {c.temporary && <span className="badge b-tmp">temporary</span>}
        </div>
      </td>
      <td>{gt ? <span className={`badge ${c.gt?.label ? 'b-fire' : 'b-neg'}`}>{gt}</span> : <span className="muted">none</span>}</td>
      <td>
        {!r || r.status === 'running' || c.queued ? (
          <RunBadge c={c} />
        ) : r.relay_fired ? (
          <>
            <b className="t-red">{fmtSec(r.relay_first_ts)}</b>{' '}
            {delta && <span className={`badge ${v === 'early' ? 'b-warn' : 'b-neg'}`}>{delta}</span>}
            {v === 'false' && <span className="badge b-warn">false alarm</span>}
          </>
        ) : v === 'missed' ? (
          <span className="t-red">missed</span>
        ) : (
          <span className="muted">–</span>
        )}
      </td>
      <td>
        {r ? (
          <>
            {r.n_events} {r.n_pre_alarms && !r.n_relay ? <span className="small muted">pre-alarms</span> : null}
          </>
        ) : (
          '–'
        )}
      </td>
      <td className="small">
        {!r ? (
          '–'
        ) : r.vlm.verify_status === 'running' || r.vlm.verify_status === 'queued' ? (
          <>
            <span className="spinner" /> {r.vlm.verify_status}
          </>
        ) : r.vlm.verified ? (
          <span className="badge b-done">
            ✓ {r.vlm.hazardous}/{r.vlm.verified} hazardous
          </span>
        ) : r.vlm.to_verify ? (
          <span className="muted">{r.vlm.to_verify} to verify</span>
        ) : (
          <span className="muted">nothing to verify</span>
        )}
      </td>
      <td className="small">{r ? BACKEND_LABEL[r.detector] : '–'}</td>
      <td className="muted">›</td>
    </tr>
  )
}

function Scorebar({ clips }: { clips: Clip[] }) {
  const done = clips.filter((c) => c.run && ['done', 'stopped'].includes(c.run.status))
  const fire = done.filter((c) => c.gt?.label)
  const caught = fire.filter((c) => ['caught', 'early'].includes(runVerdict(c.gt, c.run) ?? ''))
  const early = fire.filter((c) => runVerdict(c.gt, c.run) === 'early')
  const neg = done.filter((c) => c.gt && !c.gt.label)
  const falseRelay = neg.filter((c) => c.run?.relay_fired)
  const delays = caught
    .filter((c) => runVerdict(c.gt, c.run) === 'caught')
    .map((c) => (c.run!.relay_first_ts ?? 0) - (c.gt!.event_start_sec ?? 0))
    .sort((a, b) => a - b)
  const median = delays.length ? delays[Math.floor((delays.length - 1) / 2)] : null
  const verified = done.filter((c) => c.run!.vlm.verified > 0)
  return (
    <div className="summary">
      <div className="stat">
        <span className="small muted">Fire clips caught by relay</span>
        <b>{fire.length ? `${caught.length} of ${fire.length}` : '–'}</b>
        <span className="small">{median != null ? `median ${median.toFixed(1)} s after onset` : 'clips with ground truth only'}</span>
      </div>
      <div className={`stat ${early.length ? 'stat-red' : ''}`}>
        <span className="small muted">Relay before ground truth</span>
        <b>{early.length}</b>
        <span className="small">{early.length ? `${early.map((c) => c.name).join(', ')} · check the label` : 'none'}</span>
      </div>
      <div className={`stat ${falseRelay.length ? 'stat-red' : ''}`}>
        <span className="small muted">No-fire clips with relay</span>
        <b>{neg.length ? `${falseRelay.length} of ${neg.length}` : '–'}</b>
        <span className="small">false alarms</span>
      </div>
      <div className="stat">
        <span className="small muted">VLM verified</span>
        <b>
          {verified.length} of {done.length} clips
        </b>
        <span className="small">tick clips below to verify</span>
      </div>
    </div>
  )
}
