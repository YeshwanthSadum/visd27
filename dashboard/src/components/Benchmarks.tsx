import { useCallback, useEffect, useState } from 'react'
import { BACKEND_LABEL, benchApi, type Backend, type BenchResult, type BenchStatus, type StreamMetrics } from '../api'

const STREAMS: [string, string][] = [
  ['Mode 2: Path A relay alarms', 'Relay alarms (Path A)'],
  ['Mode 2: Path A operator notifications (no HNM/VLM)', 'Pre-alarm notifications (Path A)'],
  ['Mode 3: full system operator notifications', 'Notifications after HNM + VLM'],
  ['Mode 1: raw detector (conf >= R1)', 'Raw detector ≥ 0.80 (no tracking/gate)'],
]

const pct = (x: number | null | undefined) => (x == null ? '–' : `${Math.round(x * 100)}%`)
const sec = (x: number | null | undefined) => (x == null ? '–' : `${x.toFixed(1)} s`)
const runLabel = (r: BenchResult) => `${BACKEND_LABEL[r.detector] ?? r.detector}${r.vlm ? ' + VLM' : ''}`

function Metric({ m }: { m?: StreamMetrics }) {
  if (!m) return <td className="muted">–</td>
  return (
    <td>
      <b>
        {m.tp}/{m.tp + m.fn}
      </b>{' '}
      caught · <span className={m.false_alarms ? 'warn' : ''}>{m.false_alarms} false</span>
      <div className="small muted">
        recall {pct(m.recall)} · TTD {sec(m.ttd_median)} (P90 {sec(m.ttd_p90)})
      </div>
    </td>
  )
}

interface Props {
  onError: (m: string) => void
  onInfo: (m: string) => void
}

export function Benchmarks({ onError, onInfo }: Props) {
  const [results, setResults] = useState<BenchResult[]>([])
  const [status, setStatus] = useState<(BenchStatus & { lines: string[] }) | null>(null)
  const [selected, setSelected] = useState<string>('')
  const [detector, setDetector] = useState<Backend>('yolo')
  const [vlm, setVlm] = useState(false)

  const load = useCallback(() => {
    benchApi.results().then(setResults).catch(() => {})
    benchApi.status().then(setStatus).catch(() => {})
  }, [])
  useEffect(() => {
    load()
    const id = setInterval(load, 2000)
    return () => clearInterval(id)
  }, [load])
  useEffect(() => {
    if (!selected && results.length) setSelected(results[0].tag)
  }, [results, selected])

  const run = async () => {
    try {
      await benchApi.run(detector, vlm)
      onInfo(`Benchmark started: ${BACKEND_LABEL[detector]}${vlm ? ' + VLM' : ''}`)
      load()
    } catch (e) {
      onError(String((e as Error).message))
    }
  }
  const sel = results.find((r) => r.tag === selected)

  return (
    <>
      <section className="card">
        <h2>Benchmark results · CCTV test split</h2>
        <div className="small muted">
          Fixed-camera clips from Bilkent VisiFire (9 fire/smoke clips + 2 clean negatives). Small sample: treat as
          anecdotal. TTD = time from annotated onset to first alarm.
        </div>
        {results.length === 0 ? (
          <div className="muted">No results yet. Run a benchmark below.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Stream</th>
                  {results.map((r) => (
                    <th key={r.tag}>
                      {runLabel(r)}
                      <div className="small muted">{new Date(r.finished_at * 1000).toLocaleString()}</div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {STREAMS.map(([key, label]) => (
                  <tr key={key} className={key.includes('relay') ? 'row-relay-soft' : ''}>
                    <td>{label}</td>
                    {results.map((r) => (
                      <Metric key={r.tag} m={r.streams[key]} />
                    ))}
                  </tr>
                ))}
                <tr>
                  <td>Path A latency / frame</td>
                  {results.map((r) => (
                    <td key={r.tag}>
                      {r.path_a_ms.mean?.toFixed(0) ?? '–'} ms <span className="small muted">(P95 {r.path_a_ms.p95?.toFixed(0) ?? '–'})</span>
                    </td>
                  ))}
                </tr>
                <tr>
                  <td>VLM</td>
                  {results.map((r) => (
                    <td key={r.tag} className="small">
                      {r.vlm ? (
                        <>
                          {r.vlm_ms.mean ? `${(r.vlm_ms.mean / 1000).toFixed(1)} s/call · ` : ''}
                          {Object.entries(r.vlm_statuses)
                            .map(([k, v]) => `${k} ${v}`)
                            .join(' · ')}
                          <div>missed due to HNM/VLM: {r.missed_due_to_advisory}</div>
                        </>
                      ) : (
                        <span className="muted">off</span>
                      )}
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        )}
      </section>

      {sel && (
        <section className="card">
          <h2>
            Per clip ·{' '}
            <select value={selected} onChange={(e) => setSelected(e.target.value)} style={{ width: 'auto' }}>
              {results.map((r) => (
                <option key={r.tag} value={r.tag}>
                  {runLabel(r)}
                </option>
              ))}
            </select>
          </h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Clip</th>
                  <th>Camera</th>
                  <th>Ground truth</th>
                  <th>First relay</th>
                  <th>Relay alarms</th>
                  <th>First notification</th>
                  <th>Notifications (A / after HNM+VLM)</th>
                  <th>Outcome</th>
                </tr>
              </thead>
              <tbody>
                {sel.clips.map((c) => {
                  const lo = c.event_start_sec != null ? c.event_start_sec - 2 : null
                  const early = c.relay_ts.filter((t) => lo != null && t < lo).length
                  const hit = c.label === 1 && c.relay_ts.some((t) => lo != null && t >= lo)
                  const outcome =
                    c.label === 1
                      ? hit
                        ? `✅ relay +${((c.first_relay ?? 0) - (c.event_start_sec ?? 0)).toFixed(1)} s`
                        : c.first_pathA_notif != null
                          ? '🟠 notified, no relay'
                          : '❌ missed'
                      : c.relay_ts.length
                        ? `❌ ${c.relay_ts.length} false relay`
                        : '✅ quiet'
                  return (
                    <tr key={c.video} className={c.label === 1 ? '' : 'row-muted-neg'}>
                      <td className="mono">{c.video}</td>
                      <td>{c.site_id}</td>
                      <td>{c.label === 1 ? `fire/smoke from ${c.event_start_sec?.toFixed(1)} s` : 'negative'}</td>
                      <td>{sec(c.first_relay)}</td>
                      <td>
                        {c.relay_ts.length}
                        {early > 0 && <span className="warn"> ({early} before onset)</span>}
                      </td>
                      <td>{sec(c.first_pathA_notif)}</td>
                      <td>
                        {c.n_pathA_notif} / {c.n_full_notif}
                      </td>
                      <td>{outcome}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section className="card">
        <h2>Run benchmark</h2>
        <div className="row">
          <div className="seg">
            {(['yolo', 'rtdetr'] as Backend[]).map((b) => (
              <button key={b} className={detector === b ? 'active' : ''} onClick={() => setDetector(b)}>
                {BACKEND_LABEL[b]}
              </button>
            ))}
          </div>
          <label className="check">
            <input type="checkbox" checked={vlm} onChange={(e) => setVlm(e.target.checked)} /> include VLM
            <span className="muted small">(much slower: ~10–15 s per event)</span>
          </label>
          <span className="spacer" />
          <button className="primary" disabled={!!status?.running} onClick={run}>
            ▶ Run
          </button>
          <button disabled={!status?.running} onClick={() => benchApi.stop()}>
            ■ Stop
          </button>
        </div>
        {status?.tag && (
          <div className="small">
            {status.running ? '⏳ Running' : status.returncode === 0 ? '✅ Finished' : `⚠ Ended (code ${status.returncode})`}{' '}
            {status.tag} · {status.done}/{status.total} clips
            <progress max={status.total || 1} value={status.done} style={{ width: '100%' }} />
            <pre className="log">{status.lines.slice(-8).join('\n')}</pre>
          </div>
        )}
      </section>
    </>
  )
}
