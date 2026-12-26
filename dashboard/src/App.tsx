import { useCallback, useEffect, useState } from 'react'
import { api, type HNMEntry, type Status } from './api'
import { Benchmarks } from './components/Benchmarks'
import { HNMReview, SiteContext } from './components/HardNegatives'
import { Try } from './components/Try'

type Tab = 'try' | 'bench' | 'hnm'

export default function App() {
  const [status, setStatus] = useState<Status | null>(null)
  const [entries, setEntries] = useState<HNMEntry[]>([])
  const [tab, setTab] = useState<Tab>('try')
  const [toast, setToast] = useState<{ kind: 'err' | 'info'; msg: string } | null>(null)
  const [offline, setOffline] = useState(false)

  const onError = useCallback((msg: string) => setToast({ kind: 'err', msg }), [])
  const onInfo = useCallback((msg: string) => setToast({ kind: 'info', msg }), [])
  const refreshHNM = useCallback(() => {
    api.hnm().then(setEntries).catch(() => {})
  }, [])

  useEffect(() => {
    let alive = true
    const tick = () =>
      api
        .status()
        .then((s) => {
          if (!alive) return
          setStatus(s)
          setOffline(false)
        })
        .catch(() => alive && setOffline(true))
    tick()
    const id = setInterval(tick, 700)
    return () => {
      alive = false
      clearInterval(id)
    }
  }, [])

  useEffect(() => {
    refreshHNM()
    const id = setInterval(refreshHNM, 10000)
    return () => clearInterval(id)
  }, [refreshHNM])

  useEffect(() => {
    if (!toast) return
    const id = setTimeout(() => setToast(null), toast.kind === 'err' ? 7000 : 4000)
    return () => clearTimeout(id)
  }, [toast])

  const st = status?.try
  const gpu = st?.detecting
    ? 'GPU busy · detecting'
    : st?.verify.running
      ? 'GPU busy · VLM verifying'
      : status?.benchmark.running
        ? 'GPU busy · benchmark'
        : status?.vlm.enabled
          ? `GPU idle · ${status.vlm.model} ready`
          : 'GPU idle · VLM off'
  const active = entries.filter((e) => e.active).length

  return (
    <div className="app">
      <header>
        <span className="brand"><span className="brand-mark">V</span>VISD27</span>
        <h1 className="muted" style={{ fontWeight: 500 }}>Video smoke &amp; fire detection</h1>
        <nav className="tabs">
          {(
            [
              ['try', 'Try'],
              ['bench', 'Benchmarks'],
              ['hnm', `Hard negatives (${active})`],
            ] as [Tab, string][]
          ).map(([k, label]) => (
            <button key={k} className={tab === k ? 'active' : ''} onClick={() => setTab(k)}>
              {label}
            </button>
          ))}
        </nav>
        <span className="spacer" />
        {offline ? (
          <span className="t-red small">Backend unreachable · start it with: python ui/server.py</span>
        ) : (
          <span className="small muted">{gpu}</span>
        )}
      </header>

      {tab === 'try' && <Try status={status} onError={onError} onInfo={onInfo} onHnmChanged={refreshHNM} />}
      {tab === 'bench' && (
        <div className="page">
          <Benchmarks onError={onError} onInfo={onInfo} />
        </div>
      )}
      {tab === 'hnm' && (
        <div className="page">
          <HNMReview entries={entries} onError={onError} onDone={refreshHNM} />
          <SiteContext status={status} onError={onError} onInfo={onInfo} />
        </div>
      )}

      {toast && <div className={`toast ${toast.kind}`}>{toast.msg}</div>}
    </div>
  )
}
