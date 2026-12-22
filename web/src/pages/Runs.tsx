import { useCallback, useEffect, useMemo, useState } from 'react'
import { api, frameUrl } from '../api'
import { Replay } from '../components/Replay'
import { Icon } from '../components/ui'
import type { RunSummary } from '../types'

/* Saved runs, on the Inference page (as the Luggage page keeps its earlier runs): every run from this page or from
   `allyolo predict` is listed under the live view; opening one plays it back with its saved detections, with the list
   beside it, and the live sessions keep running underneath. */

const base = (p: string) => p.split(/[\\/]/).pop() || p

function when(s: string | null) {
  if (!s) return ''
  const d = new Date(s.replace(' ', 'T'))
  return isNaN(+d) ? s : d.toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}

function Thumb({ r }: { r: RunSummary }) {
  const [bad, setBad] = useState(false)
  if (!r.source || !r.source_exists || bad) return <div className="thumb none"><Icon name="video" size={20} /></div>
  return (
    <div className="thumb">
      <img src={r.thumb ? frameUrl(r.thumb, 0, 320) : frameUrl(r.source, Math.max(0, Math.floor(r.frames / 4)), 320)} alt="" loading="lazy" onError={() => setBad(true)} />
    </div>
  )
}

type Origin = 'all' | 'web' | 'cli' | 'failed'
const originOf = (r: RunSummary): Origin => (r.status === 'error' ? 'failed' : r.live ? 'web' : 'cli')

/** The saved runs, kept fresh while the page is open. `tick` changes when a live run ends, so it shows up at once. */
export function useSavedRuns(active: boolean, tick = 0) {
  const [runs, setRuns] = useState<RunSummary[] | null>(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState<string[]>([])         // runs a live session is still writing
  const load = useCallback(() => {
    api.runs().then(r => { setRuns(r); setErr('') }).catch(e => setErr((e as Error).message))
    api.sessions().then(ss => setBusy(ss.filter(s => !['stopped', 'finished', 'error'].includes(s.status) && s.run).map(s => s.run!))).catch(() => undefined)
  }, [])
  useEffect(() => {
    if (!active) return
    load()
    const t = window.setInterval(() => { if (!document.hidden) load() }, 15000)
    return () => window.clearInterval(t)
  }, [active, load, tick])
  return { runs, err, load, busy }
}

/** The list under the live view: filter, open, compare, delete. */
export function SavedRuns({ runs, err, load, busy, onOpen, onCompare }: {
  runs: RunSummary[] | null; err: string; load: () => void; busy: string[]
  onOpen: (id: string) => void; onCompare: (id: string) => void
}) {
  const [q, setQ] = useState('')
  const [origin, setOrigin] = useState<Origin>('all')
  const [sel, setSel] = useState<string[]>([])
  const [confirm, setConfirm] = useState(false)
  const [delErr, setDelErr] = useState('')
  const all = runs ?? []
  const shown = useMemo(() => {
    const s = q.trim().toLowerCase()
    return all.filter(r => (origin === 'all' || originOf(r) === origin) && (!s || `${r.model} ${r.source} ${r.id}`.toLowerCase().includes(s)))
  }, [all, q, origin])
  const deletable = shown.filter(r => !busy.includes(r.id))
  const n = (o: Origin) => all.filter(r => originOf(r) === o).length
  const remove = async (ids: string[]) => {
    setDelErr('')
    const failed: string[] = []
    for (const id of ids) {
      try { await api.runDelete(id) } catch (e) { failed.push(`${id}: ${(e as Error).message}`) }
    }
    if (failed.length) setDelErr(`Not deleted: ${failed.join('; ')}`)
    setSel([]); setConfirm(false); load()
  }
  return (
    <section className="inf-runs" id="saved-runs">
      <div className="inf-runs-head">
        <div>
          <h2>Saved runs</h2>
          <p className="hint">{runs ? `${all.length} on this computer.` : 'Loading…'} Every run from this page or from <code>allyolo predict</code> is saved here.
            Open one to play it back with its detections, without running the model again.</p>
        </div>
        <div className="inf-runs-tools">
          {all.length > 0 && (
            <label className="inf-selall"><input type="checkbox" checked={sel.length > 0 && sel.length === deletable.length}
              ref={el => { if (el) el.indeterminate = sel.length > 0 && sel.length < deletable.length }}
              onChange={e => { setSel(e.target.checked ? deletable.map(r => r.id) : []); setConfirm(false) }} /> Select all</label>
          )}
          {sel.length > 0 && !confirm && <button className="secondary sm" onClick={() => setConfirm(true)}><Icon name="trash" size={13} /> Delete {sel.length} selected</button>}
          {sel.length > 0 && confirm && (
            <>
              <span className="warn">Delete {sel.length} run{sel.length === 1 ? '' : 's'} with their detections and recordings? The videos they were made on stay.</span>
              <button className="danger sm" onClick={() => remove(sel)}>Yes, delete</button>
              <button className="ghost sm" onClick={() => setConfirm(false)}>No</button>
            </>
          )}
          <button className="ghost icon-btn" onClick={load} aria-label="Refresh the list" title="Refresh"><Icon name="refresh" size={16} /></button>
        </div>
      </div>
      {all.length > 0 && (
        <div className="inf-filter">
          <div className="lug-chips" role="group" aria-label="Filter by origin">
            {([['all', 'All', all.length], ['web', 'From this page', n('web')], ['cli', 'From allyolo predict', n('cli')], ['failed', 'Failed', n('failed')]] as const).map(([k, v, c]) => (
              <button key={k} className={origin === k ? 'on' : ''} aria-pressed={origin === k} onClick={() => { setOrigin(k); setSel([]); setConfirm(false) }}>{v} <i>{c}</i></button>
            ))}
          </div>
          <input className="search" type="search" placeholder="Filter by model or video" value={q} onChange={e => setQ(e.target.value)} />
        </div>
      )}
      {err && <p className="error">{err}</p>}
      {delErr && <p className="error">{delErr}</p>}
      {runs && !all.length && <p className="empty">Nothing yet. Start a run above: it is saved here when it stops or the video ends.</p>}
      {runs && all.length > 0 && !shown.length && <p className="empty">No run matches this filter.</p>}
      {shown.length > 0 && (
        <ul className="inf-runlist">
          {shown.map(r => {
            const running = busy.includes(r.id)
            return (
              <li key={r.id} className={running ? 'live' : ''}>
                <input type="checkbox" aria-label={`Select the run of ${r.model ?? r.id}`} disabled={running} checked={sel.includes(r.id)}
                  onChange={e => { setSel(e.target.checked ? [...sel, r.id] : sel.filter(x => x !== r.id)); setConfirm(false) }} />
                <button className="inf-open" onClick={() => onOpen(r.id)} title="Play it back">
                  <Thumb r={r} />
                  <span className="meta">
                    <b>{r.model ?? '?'}</b>
                    <span className="vid">{r.source ? base(r.source) : '–'}</span>
                    <span className="nums">{when(r.created)} · {r.frames.toLocaleString()} frames{r.avg_ms ? ` · ${r.avg_ms} ms` : ''}</span>
                  </span>
                </button>
                <span className={`lug-chip ${running ? 'running' : r.status === 'error' ? 'error' : 'done'}`}>
                  {running ? 'Running' : r.status === 'error' ? 'Failed' : r.live ? 'Web' : 'predict'}
                </span>
                <div className="act">
                  <button className="secondary sm" onClick={() => onOpen(r.id)}>Open</button>
                  <button className="secondary sm" onClick={() => onCompare(r.id)} title="Open the compare report with this run">Compare</button>
                  <button className="ghost sm" disabled={running} onClick={() => remove([r.id])} aria-label="Delete this run" title={running ? 'Still running' : 'Delete this run'}><Icon name="trash" size={13} /></button>
                </div>
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}

/** One saved run played back, with the list beside it to jump to another one and a way back to the live view. */
export function RunView({ id, active, runs, onSelect, onBack, onCompare }: {
  id: string; active: boolean; runs: RunSummary[] | null
  onSelect: (id: string) => void; onBack: () => void; onCompare: (id: string) => void
}) {
  const [q, setQ] = useState('')
  const shown = useMemo(() => {
    const s = q.trim().toLowerCase()
    return (runs ?? []).filter(r => !s || `${r.model} ${r.source} ${r.id}`.toLowerCase().includes(s))
  }, [runs, q])
  return (
    <div className="session runs">
      <aside className="rail">
        <div className="runbar">
          <button className="secondary sm inf-back" onClick={onBack}><Icon name="pulse" size={14} /> Back to live inference</button>
        </div>
        <div className="who inf-who"><b>Saved runs</b><span>{runs ? `${runs.length} on this computer` : 'loading'}</span></div>
        <input className="search" type="search" placeholder="Filter by model or video" value={q} onChange={e => setQ(e.target.value)} />
        <ul className="runlist">
          {shown.map(r => (
            <li key={r.id}>
              <button className={`run ${id === r.id ? 'on' : ''}`} onClick={() => onSelect(r.id)}>
                <Thumb r={r} />
                <div className="meta">
                  <b>{r.model}</b>
                  <span className="when">{when(r.created)}{r.live ? '  ·  web' : ''}</span>
                  <span className="vid">{r.source ? base(r.source) : '–'}</span>
                  <span className="nums">
                    {r.frames} frames{r.avg_ms ? `  ·  ${r.avg_ms} ms` : ''}
                    {r.status === 'error' && <em className="bad">  ·  failed</em>}
                  </span>
                </div>
              </button>
            </li>
          ))}
        </ul>
        {runs && !shown.length && <p className="hint">No run matches that filter.</p>}
      </aside>
      <Replay key={id} id={id} active={active} onCompare={() => onCompare(id)} />
    </div>
  )
}
