import { useEffect, useState } from 'react'
import { api, type HNMEntry, type Status } from '../api'

interface SiteProps {
  status: Status | null
  onError: (msg: string) => void
  onInfo: (msg: string) => void
}

export function SiteContext({ status, onError, onInfo }: SiteProps) {
  const [text, setText] = useState('')
  const [author, setAuthor] = useState('')
  const [dirty, setDirty] = useState(false)
  const sc = status?.site_context
  useEffect(() => {
    if (sc && !dirty) setText(sc.lines.join('\n'))
  }, [sc, dirty])

  const save = async () => {
    if (!author.trim()) return onError('Enter an author to save the site context')
    try {
      const r = await api.saveSiteContext(text.split('\n'), author.trim())
      setDirty(false)
      onInfo(`Site context saved as v${r.version}`)
    } catch (e) {
      onError(String((e as Error).message))
    }
  }
  return (
    <section className="card">
      <h2>Site context</h2>
      <div className="small muted">
        v{sc?.version} by {sc?.author}. These describe the site to the VLM; they never affect the relay.
      </div>
      <textarea
        rows={5}
        value={text}
        onChange={(e) => {
          setText(e.target.value)
          setDirty(true)
        }}
      />
      <div className="row">
        <input placeholder="Author" value={author} onChange={(e) => setAuthor(e.target.value)} />
        <button disabled={!dirty} onClick={save}>
          Save
        </button>
      </div>
    </section>
  )
}

interface ReviewProps {
  entries: HNMEntry[]
  onError: (m: string) => void
  onDone: () => void
}

const fmt = (ts: number) => new Date(ts * 1000).toLocaleString()

export function HNMReview({ entries, onError, onDone }: ReviewProps) {
  const deactivate = async (id: string) => {
    try {
      await api.deactivate(id)
      onDone()
    } catch (e) {
      onError(String((e as Error).message))
    }
  }
  return (
    <section className="card">
      <h2>Hard-negative review</h2>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Camera</th>
              <th>Reason</th>
              <th>Author</th>
              <th>Approver</th>
              <th>Created</th>
              <th>Expires</th>
              <th>Matches</th>
              <th>State</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {entries.length === 0 && (
              <tr>
                <td colSpan={10} className="muted center">
                  No entries
                </td>
              </tr>
            )}
            {entries.map((e) => {
              const expired = Date.now() / 1000 >= e.expires_ts
              return (
                <tr key={e.id} className={!e.active || expired ? 'row-muted' : ''}>
                  <td className="mono">{e.id}</td>
                  <td>{e.camera_id}</td>
                  <td>{e.label_reason}</td>
                  <td>{e.author}</td>
                  <td>{e.approver}</td>
                  <td>{fmt(e.created_ts)}</td>
                  <td>{fmt(e.expires_ts)}</td>
                  <td>{e.match_count}</td>
                  <td>{!e.active ? 'inactive' : expired ? 'expired' : 'active'}</td>
                  <td>
                    {e.active && (
                      <button className="small-btn" onClick={() => deactivate(e.id)}>
                        Deactivate
                      </button>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}
