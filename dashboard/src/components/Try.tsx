import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type Clip, type RunResult, type Status } from '../api'
import { ClipList } from './try/ClipList'
import { collectDropped, fromInput, type Upload } from './try/drop'
import { Events } from './try/Events'
import { err } from './try/helpers'
import { Results } from './try/Results'
import { RunBar, type RunOpts } from './try/RunBar'
import { Stage, type PlayerMode } from './try/Stage'

interface Props {
  status: Status | null
  onError: (m: string) => void
  onInfo: (m: string) => void
  onHnmChanged: () => void
}

const OPTS_KEY = 'visd.try.opts'
const loadOpts = (): RunOpts => {
  try {
    return { detector: 'yolo', vlm: false, realtime: true, ...JSON.parse(localStorage.getItem(OPTS_KEY) || '{}') }
  } catch {
    return { detector: 'yolo', vlm: false, realtime: true }
  }
}

export function Try({ status, onError, onInfo, onHnmChanged }: Props) {
  const st = status?.try ?? null
  const gpuBusy = status?.gpu_busy ?? null
  const vlmEnabled = !!status?.vlm.enabled
  const [clips, setClips] = useState<Clip[]>([])
  // Deep link: ?clip=cctv/sEmptyR2.avi&view=results
  const params = new URLSearchParams(location.search)
  const [openId, setOpenId] = useState<string | null>(params.get('clip'))
  const [view, setView] = useState<'clip' | 'results'>(params.get('view') === 'results' ? 'results' : 'clip')
  const [fromResults, setFromResults] = useState(false)
  const [ticked, setTicked] = useState<Set<string>>(new Set())
  const [result, setResult] = useState<RunResult | null>(null)
  const [mode, setMode] = useState<PlayerMode>('original')
  const [picked, setPicked] = useState<string | null>(null)
  const [opts, setOptsState] = useState<RunOpts>(loadOpts)
  const [dragging, setDragging] = useState(false)

  const setOpts = (o: RunOpts) => {
    setOptsState(o)
    localStorage.setItem(OPTS_KEY, JSON.stringify(o))
  }

  // Clip list (with each clip's latest run): fast while something runs, slow otherwise.
  const active = !!(st?.detecting || st?.verify.running)
  const loadClips = useCallback(() => api.clips().then(setClips).catch(() => {}), [])
  useEffect(() => {
    loadClips()
    const t = setInterval(loadClips, active ? 1000 : 4000)
    return () => clearInterval(t)
  }, [active, loadClips])

  // Open a fire clip by default so the first screen is not empty.
  useEffect(() => {
    if (!openId && clips.length) setOpenId((clips.find((c) => c.group === 'cctv' && c.gt?.label) ?? clips[0]).id)
  }, [clips, openId])

  const clip = clips.find((c) => c.id === openId) ?? null
  const run = clip?.run ?? null

  // Keep the URL in sync so a clip or the Results view can be bookmarked or shared.
  useEffect(() => {
    const p = new URLSearchParams()
    if (openId) p.set('clip', openId)
    if (view === 'results') p.set('view', 'results')
    history.replaceState(null, '', p.toString() ? `?${p}` : location.pathname)
  }, [openId, view])

  // Full result of the open clip, refetched whenever its summary changes (events, verdicts, status).
  const resultKey = run
    ? [openId, run.status, run.n_events, run.frame_seq >> 3, run.vlm.verified, run.vlm.verify_status, run.vlm.pending_live,
       run.vlm.to_verify, run.finished_at].join('|')
    : null
  useEffect(() => {
    if (!openId || !resultKey) {
      setResult(null)
      return
    }
    let alive = true
    api.result(openId).then((r) => alive && setResult(r)).catch(() => alive && setResult(null))
    return () => {
      alive = false
    }
  }, [openId, resultKey])

  // Opening a clip: original video if it has not been run, else the detector view.
  // (decided once per opened clip, as soon as its data is loaded)
  const modeFor = useRef<string | null>(null)
  useEffect(() => {
    setPicked(null)
    setResult(null)
  }, [openId])
  useEffect(() => {
    if (clip && modeFor.current !== clip.id) {
      modeFor.current = clip.id
      setMode(clip.run ? 'detector' : 'original')
    }
  }, [clip])
  useEffect(() => {
    if (run?.status === 'running') setMode('detector')
  }, [run?.status])

  // ----------------------------- actions -----------------------------
  const open = (id: string, viaResults = false) => {
    setOpenId(id)
    setView('clip')
    setFromResults(viaResults)
  }

  const runClips = async (ids: string[]) => {
    if (!ids.length) return
    try {
      await api.run(ids, opts.detector, opts.vlm && vlmEnabled, ids.length > 1 ? false : opts.realtime)
      setTicked(new Set())
      open(ids[0], view === 'results')
      if (ids.length > 1) onInfo(`Running ${ids.length} clips one after another. Watch any of them, or see the queue in Results.`)
      loadClips()
    } catch (e) {
      onError(err(e))
    }
  }

  const verify = async (ids: string[]) => {
    try {
      const r = await api.verify(ids)
      onInfo(`VLM is verifying ${r.events} events`)
      loadClips()
    } catch (e) {
      onError(err(e))
    }
  }

  const verifyEvent = async (video: string, eventId: string) => {
    try {
      await api.verify([video], [eventId])
      loadClips()
    } catch (e) {
      onError(err(e))
    }
  }

  const stop = () => api.stop().catch((e) => onError(err(e)))

  const upload = async (items: Upload[]) => {
    if (!items.length) return onError('No video files (.mp4 .avi .mov .mkv) found')
    try {
      onInfo(`Uploading ${items.length} ${items.length === 1 ? 'video' : 'videos'}…`)
      const r = await api.upload(items)
      await loadClips()
      open(r.ids[0])
      onInfo(`Added ${r.ids.length} ${r.ids.length === 1 ? 'clip' : 'clips'} (temporary)`)
    } catch (e) {
      onError(err(e))
    }
  }

  const remove = async (id: string) => {
    try {
      await api.removeUpload(id)
      if (openId === id) setOpenId(null)
      setTicked((s) => {
        const n = new Set(s)
        n.delete(id)
        return n
      })
      loadClips()
    } catch (e) {
      onError(err(e))
    }
  }

  const toggle = (id: string) =>
    setTicked((s) => {
      const n = new Set(s)
      if (n.has(id)) n.delete(id)
      else n.add(id)
      return n
    })

  // Keyboard: Enter runs the open clip, Space plays/pauses the original video.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON', 'VIDEO'].includes(t.tagName) || view !== 'clip' || !clip) return
      if (e.key === 'Enter' && !gpuBusy && clip.run?.status !== 'running') {
        e.preventDefault()
        runClips([clip.id])
      } else if (e.key === ' ' && mode === 'original') {
        const v = document.querySelector<HTMLVideoElement>('.player video')
        if (v) {
          e.preventDefault()
          if (v.paused) v.play()
          else v.pause()
        }
      }
    }
    addEventListener('keydown', onKey)
    return () => removeEventListener('keydown', onKey)
  })

  // Drop videos or folders anywhere on the page (listeners registered once; latest upload via ref).
  const uploadRef = useRef(upload)
  uploadRef.current = upload
  useEffect(() => {
    let depth = 0
    const hasFiles = (e: DragEvent) => !!e.dataTransfer?.types.includes('Files')
    const enter = (e: DragEvent) => {
      if (!hasFiles(e)) return
      e.preventDefault()
      depth++
      setDragging(true)
    }
    const leave = () => {
      if (--depth <= 0) {
        depth = 0
        setDragging(false)
      }
    }
    const over = (e: DragEvent) => hasFiles(e) && e.preventDefault()
    const drop = async (e: DragEvent) => {
      if (!hasFiles(e)) return
      e.preventDefault()
      depth = 0
      setDragging(false)
      if (e.dataTransfer) uploadRef.current(await collectDropped(e.dataTransfer))
    }
    addEventListener('dragenter', enter)
    addEventListener('dragleave', leave)
    addEventListener('dragover', over)
    addEventListener('drop', drop)
    return () => {
      removeEventListener('dragenter', enter)
      removeEventListener('dragleave', leave)
      removeEventListener('dragover', over)
      removeEventListener('drop', drop)
    }
  }, [])

  // ----------------------------- render -----------------------------
  // Results in run order: finished/running by start time, then the queue in its order.
  const queuePos = (c: Clip) => st?.queue.indexOf(c.id) ?? -1
  const runClipsList = clips
    .filter((c) => c.run || c.queued)
    .sort((a, b) => {
      const qa = a.queued ? queuePos(a) : -1
      const qb = b.queued ? queuePos(b) : -1
      if (qa >= 0 || qb >= 0) return qa < 0 ? -1 : qb < 0 ? 1 : qa - qb
      return (a.run?.started_at ?? 0) - (b.run?.started_at ?? 0)
    })
  const queueRunning = !!st?.detecting && st.queue_total > 1
  const queueIndex = st ? Math.max(1, st.queue_total - st.queue.length) : 0

  return (
    <div className={`try ${view === 'results' ? 'wide' : ''}`}>
      {dragging && <div className="dropall">Drop videos or a folder to add them to the list</div>}
      <ClipList
        clips={clips}
        openId={view === 'clip' ? openId : null}
        ticked={ticked}
        busy={!!gpuBusy}
        onOpen={(id) => open(id)}
        onToggle={toggle}
        onClearTicked={() => setTicked(new Set())}
        onDetectTicked={() => runClips([...ticked])}
        onUpload={(files) => upload(fromInput(files))}
        onRemove={remove}
      />

      <section className="panel stage">
        <div className="viewnav">
          <div className="seg">
            <button className={view === 'clip' ? 'active' : ''} onClick={() => setView('clip')} disabled={!clip}>
              Clip
            </button>
            <button className={view === 'results' ? 'active' : ''} onClick={() => setView('results')}>
              Results <span className="count">{runClipsList.length}</span>
            </button>
          </div>
          {view === 'clip' && fromResults && (
            <button className="link" onClick={() => setView('results')}>
              ← Back to results
            </button>
          )}
          <span className="spacer" />
          {queueRunning && (
            <span className="small muted">
              <span className="spinner" /> Detecting clip {queueIndex} of {st!.queue_total} ·{' '}
              <button className="link" onClick={() => setView('results')}>
                see queue
              </button>
            </span>
          )}
        </div>

        {view === 'clip' && clip && (
          <>
            <Stage
              clip={clip}
              result={result}
              mode={mode}
              setMode={setMode}
              pickedEvent={picked}
              onPickEvent={setPicked}
            />
            <RunBar
              clip={clip}
              opts={opts}
              setOpts={setOpts}
              st={st}
              vlmEnabled={vlmEnabled}
              gpuBusy={gpuBusy}
              onRun={() => runClips([clip.id])}
              onStop={stop}
              onVerify={() => verify([clip.id])}
            />
          </>
        )}
        {view === 'clip' && !clip && <div className="empty">Pick a clip from the list, or drop videos here.</div>}
        {view === 'results' && (
          <Results
            clips={runClipsList}
            st={st}
            gpuBusy={gpuBusy}
            vlmEnabled={vlmEnabled}
            onOpen={(id) => open(id, true)}
            onVerify={verify}
            onRunAgain={runClips}
            onStop={stop}
          />
        )}
      </section>

      {view === 'clip' && (
        <Events
          clip={clip}
          result={result}
          pickedEvent={picked}
          onPick={setPicked}
          canVerify={vlmEnabled && !gpuBusy}
          busyReason={vlmEnabled ? gpuBusy : 'the VLM is off on this server'}
          verifyingEvent={st?.verify.running ? (st.verify.event_id ?? null) : null}
          onVerify={() => clip && verify([clip.id])}
          onVerifyEvent={(id) => clip && verifyEvent(clip.id, id)}
          onError={onError}
          onInfo={onInfo}
          onTaught={onHnmChanged}
        />
      )}
    </div>
  )
}
