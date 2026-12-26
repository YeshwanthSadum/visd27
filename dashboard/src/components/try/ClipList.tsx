import { useEffect, useMemo, useRef, useState } from 'react'
import { media, type Clip } from '../../api'
import { fmtSec, GROUP_LABEL, gtText, runVerdict } from './helpers'

type Filter = 'all' | 'fire' | 'nofire' | 'upload' | 'run'
const FILTERS: [Filter, string][] = [
  ['all', 'All'],
  ['fire', 'Fire'],
  ['nofire', 'No fire'],
  ['upload', 'Uploaded'],
  ['run', 'Run'],
]

interface Props {
  clips: Clip[]
  openId: string | null
  ticked: Set<string>
  busy: boolean
  onOpen: (id: string) => void
  onToggle: (id: string) => void
  onClearTicked: () => void
  onDetectTicked: () => void
  onUpload: (files: File[]) => void
  onRemove: (id: string) => void
}

export function ClipList(p: Props) {
  const [filter, setFilter] = useState<Filter>('all')
  const [search, setSearch] = useState('')
  const searchRef = useRef<HTMLInputElement>(null)
  const filesRef = useRef<HTMLInputElement>(null)
  const folderRef = useRef<HTMLInputElement>(null)

  // "/" focuses the search box (unless the user is typing somewhere)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (e.key === '/' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName)) {
        e.preventDefault()
        searchRef.current?.focus()
      }
    }
    addEventListener('keydown', onKey)
    return () => removeEventListener('keydown', onKey)
  }, [])

  const shown = useMemo(() => {
    const s = search.trim().toLowerCase()
    return p.clips.filter((c) => {
      if (s && !c.name.toLowerCase().includes(s) && !c.camera_id.toLowerCase().includes(s)) return false
      if (filter === 'fire') return !!c.gt?.label
      if (filter === 'nofire') return c.gt?.label === 0
      if (filter === 'upload') return c.group === 'upload'
      if (filter === 'run') return !!c.run || c.queued
      return true
    })
  }, [p.clips, filter, search])

  const pick = (list: FileList | null) => {
    if (list?.length) p.onUpload(Array.from(list))
  }
  const n = p.ticked.size

  return (
    <section className="panel cliplist">
      <div className="panel-h">
        <h2>Clips</h2>
        <span className="spacer" />
        <button className="link" onClick={() => filesRef.current?.click()}>
          + Add videos
        </button>
      </div>
      <input
        ref={searchRef}
        className="search"
        placeholder="Search clips or cameras…  ( / )"
        value={search}
        onChange={(e) => setSearch(e.target.value)}
      />
      <div className="chips">
        {FILTERS.map(([k, label]) => (
          <button key={k} className={`chip ${filter === k ? 'on' : ''}`} onClick={() => setFilter(k)}>
            {label}
          </button>
        ))}
      </div>
      <div className="scroll">
        {(['upload', 'cctv', 'web'] as const).map((g) => {
          const rows = shown.filter((c) => c.group === g)
          if (!rows.length) return null
          return (
            <div key={g}>
              <div className="group">
                {GROUP_LABEL[g]} <span className="spacer" />
                {rows.length}
              </div>
              {rows.map((c) => (
                <ClipRow key={c.id} c={c} {...p} />
              ))}
            </div>
          )
        })}
        {!shown.length && <div className="empty small">No clips match.</div>}
      </div>
      <div className="drop">
        <b>Drop videos or a folder</b> anywhere · or <button className="link" onClick={() => filesRef.current?.click()}>browse files</button>{' '}
        · <button className="link" onClick={() => folderRef.current?.click()}>choose folder</button>
        <div className="small muted">Uploads are temporary: deleted when the server stops</div>
      </div>
      <input ref={filesRef} type="file" accept="video/*,.avi,.mkv" multiple hidden onChange={(e) => pick(e.target.files)} />
      <input
        ref={folderRef}
        type="file"
        multiple
        hidden
        {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
        onChange={(e) => pick(e.target.files)}
      />
      {n > 0 && (
        <div className="selbar">
          <b>{n} selected</b>
          <button className="link" onClick={p.onClearTicked}>
            Clear
          </button>
          <span className="spacer" />
          <button className="btn primary" disabled={p.busy} onClick={p.onDetectTicked}>
            ▶ Detect {n === 1 ? '1 clip' : `${n} clips`}
          </button>
        </div>
      )}
    </section>
  )
}

function ClipRow({ c, openId, ticked, onOpen, onToggle, onRemove }: { c: Clip } & Props) {
  const gt = gtText(c.gt, true)
  return (
    <div className={`clip ${openId === c.id ? 'sel' : ''}`} onClick={() => onOpen(c.id)}>
      <input
        type="checkbox"
        checked={ticked.has(c.id)}
        onClick={(e) => e.stopPropagation()}
        onChange={() => onToggle(c.id)}
        title="Tick to run several clips"
      />
      <img src={media.thumb(c.id)} alt="" loading="lazy" />
      <div className="clip-body">
        <div className="name" title={c.name}>
          {c.name}
        </div>
        <div className="small muted">
          {fmtSec(c.duration_sec, 0)} ·{' '}
          {gt ? (
            <span className={`badge ${c.gt?.label ? 'b-fire' : 'b-neg'}`}>{gt}</span>
          ) : (
            <>
              camera <span className="mono">{c.camera_id}</span>
            </>
          )}
        </div>
        <div className="st">
          <RunBadge c={c} />
        </div>
      </div>
      {c.temporary && (
        <button
          className="remove"
          title="Remove this upload"
          onClick={(e) => {
            e.stopPropagation()
            onRemove(c.id)
          }}
        >
          ×
        </button>
      )}
    </div>
  )
}

export function RunBadge({ c }: { c: Clip }) {
  const r = c.run
  if (c.queued) return <span className="small muted">queued</span>
  if (!r) return <span className="badge b-neg">not run</span>
  if (r.status === 'running') {
    const pct = r.duration_sec ? Math.min(100, (100 * r.video_ts) / r.duration_sec) : 0
    return (
      <span className="small">
        <span className="ring" style={{ ['--p' as string]: `${pct}%` }} /> running {r.video_ts.toFixed(0)} /{' '}
        {fmtSec(r.duration_sec, 0)}
      </span>
    )
  }
  const v = runVerdict(c.gt, r)
  const vlm = r.vlm.verified > 0 ? <span className="badge b-done">VLM ✓</span> : null
  const stopped = r.status === 'stopped' ? <span className="badge b-neg">stopped</span> : null
  if (r.status === 'error') return <span className="badge b-fire">error</span>
  if (r.relay_fired)
    return (
      <>
        <span className={`badge ${v === 'false' ? 'b-warn' : 'b-fire'}`}>
          relay {fmtSec(r.relay_first_ts)}
          {v === 'early' ? ' · early' : v === 'false' ? ' · false alarm' : ''}
        </span>
        {vlm}
        {stopped}
      </>
    )
  return (
    <>
      {r.n_pre_alarms ? (
        <span className="badge b-warn">{r.n_pre_alarms} pre-alarms · no relay</span>
      ) : (
        <span className="badge b-done">no alarm</span>
      )}
      {vlm}
      {stopped}
    </>
  )
}
