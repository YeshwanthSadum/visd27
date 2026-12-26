import { BACKEND_LABEL, VLM_SEC_PER_EVENT, type Backend, type Clip, type TryStatus } from '../../api'
import { fmtSec } from './helpers'

export interface RunOpts {
  detector: Backend
  vlm: boolean
  realtime: boolean
}

const HINT: Record<Backend, string> = { yolo: 'fast · fewer false alarms', rtdetr: 'catches more · slower' }

export const estimate = (events: number) => {
  const s = events * VLM_SEC_PER_EVENT
  return s < 90 ? `~${Math.max(10, Math.round(s / 10) * 10)} s` : `~${Math.round(s / 60)} min`
}

interface Props {
  clip: Clip
  opts: RunOpts
  setOpts: (o: RunOpts) => void
  st: TryStatus | null
  vlmEnabled: boolean
  gpuBusy: string | null
  onRun: () => void
  onStop: () => void
  onVerify: () => void
}

export function RunBar({ clip, opts, setOpts, st, vlmEnabled, gpuBusy, onRun, onStop, onVerify }: Props) {
  const run = clip.run
  const thisRunning = run?.status === 'running' || clip.queued
  const verifying = !!st?.verify.running
  const queueBusy = !!st?.detecting && !thisRunning
  const toVerify = run?.vlm.to_verify ?? 0
  const verifyingThis = run?.vlm.verify_status === 'running' || run?.vlm.verify_status === 'queued'

  return (
    <div className="runbar">
      <div>
        <div className="small muted label">Detector</div>
        <div className="seg">
          {(['yolo', 'rtdetr'] as Backend[]).map((b) => (
            <button
              key={b}
              className={(thisRunning && run ? run.detector : opts.detector) === b ? 'active' : ''}
              disabled={thisRunning}
              onClick={() => setOpts({ ...opts, detector: b })}
            >
              {BACKEND_LABEL[b]}
              <small>{HINT[b]}</small>
            </button>
          ))}
        </div>
      </div>
      <Switch
        on={opts.vlm && vlmEnabled}
        disabled={!vlmEnabled || thisRunning}
        onChange={(v) => setOpts({ ...opts, vlm: v })}
        label="Verify with VLM as events happen"
        hint={vlmEnabled ? 'off: verify later, only the clips you pick' : 'the VLM is off on this server'}
      />
      <Switch
        on={opts.realtime}
        disabled={thisRunning}
        onChange={(v) => setOpts({ ...opts, realtime: v })}
        label="Real-time pace"
        hint="off: as fast as the GPU allows"
      />
      <span className="spacer" />

      {thisRunning ? (
        <>
          <span className="progress-wrap">
            <span className="small muted">
              {clip.queued ? 'queued' : `${fmtSec(run?.video_ts, 0)} of ${fmtSec(run?.duration_sec, 0)}`}
            </span>
            <progress max={run?.duration_sec || 1} value={clip.queued ? 0 : (run?.video_ts ?? 0)} />
          </span>
          <button className="btn stop" onClick={onStop}>
            ■ Stop
          </button>
        </>
      ) : verifyingThis ? (
        <span className="small">
          <span className="spinner" /> VLM verifying · {st?.verify.done ?? 0} / {st?.verify.total ?? 0} events
        </span>
      ) : (
        <>
          {run && toVerify > 0 && vlmEnabled && (
            <button className="btn" disabled={!!gpuBusy} title={gpuBusy ?? ''} onClick={onVerify}>
              Verify {toVerify} {toVerify === 1 ? 'event' : 'events'} with VLM · {estimate(toVerify)}
            </button>
          )}
          <button
            className="btn primary"
            disabled={!!gpuBusy}
            title={gpuBusy ?? 'Enter'}
            onClick={onRun}
          >
            {run ? '↻ Run again' : '▶ Run detection'}
            <span className="kbd">Enter</span>
          </button>
        </>
      )}
      {(queueBusy || (verifying && !verifyingThis)) && !thisRunning && (
        <div className="busy-note small muted">{gpuBusy}</div>
      )}
    </div>
  )
}

function Switch(p: { on: boolean; disabled?: boolean; onChange: (v: boolean) => void; label: string; hint: string }) {
  return (
    <label className={`switch ${p.on ? 'on' : ''} ${p.disabled ? 'disabled' : ''}`}>
      <input type="checkbox" checked={p.on} disabled={p.disabled} onChange={(e) => p.onChange(e.target.checked)} />
      <i />
      <span>
        {p.label}
        <small>{p.hint}</small>
      </span>
    </label>
  )
}
