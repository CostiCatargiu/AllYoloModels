import { useEffect, useMemo, useState } from 'react'
import { api } from '../api'
import type { InstallInfo, JobItem, OpenImagesClass, OpenImagesState } from '../types'
import { Icon } from './ui'

/* Open Images V7: the classes you choose, saved as a YOLO dataset (what the OIDv4 ToolKit does, without the conversion step).
   Folders the OIDv4 ToolKit downloaded earlier can still be converted from the command line: allyolo import-oid <folder>. */

const SPLIT_WORD: Record<string, string> = { train: 'Train', validation: 'Validation', test: 'Test' }
const mbText = (mb: number) => (mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${mb} MB`)

export function OpenImagesSection({ jobs, live, onBench, onLook }: { jobs: JobItem[]; live: Record<string, InstallInfo>; onBench: (ref: string) => void; onLook: (ref?: string) => void }) {
  const [open, setOpen] = useState(false)
  const [st, setSt] = useState<OpenImagesState | null>(null)
  const [kind, setKind] = useState<'boxes' | 'labels'>('boxes')
  const [all, setAll] = useState<Record<string, OpenImagesClass[]>>({})
  const [listErr, setListErr] = useState('')
  const [q, setQ] = useState('')
  const [picked, setPicked] = useState<OpenImagesClass[]>([])
  const [splits, setSplits] = useState<string[]>(['train', 'validation'])
  const [limit, setLimit] = useState(500)
  const [groupOf, setGroupOf] = useState(true)
  const [depiction, setDepiction] = useState(true)
  const [name, setName] = useState('')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [del, setDel] = useState<string | null>(null)
  const [last, setLast] = useState<InstallInfo | null>(null)

  const load = () => api.openimages().then(setSt).catch(() => undefined)
  useEffect(() => { if (open) load() }, [open])
  useEffect(() => {
    if (!open || all[kind]) return
    setListErr('')
    api.openimagesClasses(kind).then(r => setAll(a => ({ ...a, [kind]: r.classes }))).catch(e => setListErr((e as Error).message))
  }, [open, kind])

  const job = [...jobs].reverse().find(j => j.kind === 'openimages' || j.kind === 'oid-import')
  const info = job ? live[job.id] : undefined
  const running = job?.state === 'running'
  useEffect(() => {
    if (!job) return
    if (job.state !== 'running') { api.installGet(job.id).then(setLast).catch(() => undefined); load() }
  }, [job?.id, job?.state])

  const classes = all[kind] ?? []
  const words = q.trim().toLowerCase()
  const matches = useMemo(() => {
    if (!words) return []
    const have = new Set(picked.map(p => p.id))
    const starts = classes.filter(c => !have.has(c.id) && c.name.toLowerCase().startsWith(words))
    const inside = classes.filter(c => !have.has(c.id) && !c.name.toLowerCase().startsWith(words) && c.name.toLowerCase().includes(words))
    return [...starts, ...inside].slice(0, 12)
  }, [words, classes, picked])
  const add = (c: OpenImagesClass) => { setPicked(p => [...p, c]); setQ('') }
  const switchKind = (k: 'boxes' | 'labels') => { setKind(k); setPicked([]); if (k === 'labels' && !splits.includes('train')) setSplits(s => ['train', ...s]) }
  const toggleSplit = (s: string) => setSplits(v => (v.includes(s) ? v.filter(x => x !== s) : [...v, s]))

  const kept = st?.index.lists[kind] ?? {}
  const firstRead = splits.filter(s => picked.some(c => !(kept[s] ?? []).includes(c.id)))
  const readMb = firstRead.reduce((n, s) => n + (st?.list_mb[kind]?.[s] ?? 0), 0)
  const ok = picked.length > 0 && splits.length > 0 && (kind === 'boxes' || splits.includes('train'))

  const go = async () => {
    setErr(''); setBusy(true)
    try {
      await api.job({ kind: 'openimages', classes: picked.map(c => c.id), splits, limit, name: name.trim() || undefined, ...(kind === 'labels' ? { kind: 'labels' } : {}), group_of: groupOf, depiction })
      setLast(null)
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }

  const step = (info ?? last)?.steps?.find(x => x.state === 'active') ?? (info ?? last)?.steps?.[0]
  const lines = (last?.log ?? []).filter(l => l.trim() && !l.startsWith('@@') && !l.startsWith('$'))
  const why = (lines[lines.length - 1] ?? last?.error ?? '').split('\n')[0]

  return (
    <section className="ds-group rf oi">
      <button className="rf-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
        <Icon name="chevron" size={16} />
        <h3>Open Images</h3>
        <span className="dim">{open ? 'Hide' : `Choose classes from Google's Open Images, saved ready to train${st?.items.length ? ` · ${st.items.length} downloaded` : ''}`}</span>
      </button>
      {open && <>
        <p className="ds-gnote">Open Images V7 has 600 classes with boxes (1.9 million pictures) and about 20,000 classes of picture labels.
          Pick a few: only their pictures are downloaded, with YOLO labels and a data.yaml (or one folder per class). Free, no account.
          Boxes and labels CC BY 4.0 (Google); the pictures are listed as CC BY 2.0. <a href="https://storage.googleapis.com/openimages/web/visualizer/index.html" target="_blank" rel="noreferrer">Browse the classes</a></p>

        <div className="oi-form">
          <fieldset className="rf-types oi-wide">
            <legend>What to train</legend>
            <label className={kind === 'boxes' ? 'on' : ''}><input type="radio" name="oi-kind" checked={kind === 'boxes'} onChange={() => switchKind('boxes')} /><b>Detection</b> <small>boxes, 600 classes</small></label>
            <label className={kind === 'labels' ? 'on' : ''}><input type="radio" name="oi-kind" checked={kind === 'labels'} onChange={() => switchKind('labels')} /><b>Classification</b> <small>picture labels, ~20,000 classes</small></label>
          </fieldset>

          <div className="oi-wide oi-classes">
            <label htmlFor="oi-q">Classes</label>
            <div className="oi-picked">
              {picked.map(c => (
                <span key={c.id} className="oi-chip">{c.name}<button aria-label={`Remove ${c.name}`} onClick={() => setPicked(p => p.filter(x => x.id !== c.id))}><Icon name="x" size={12} /></button></span>
              ))}
              <div className="oi-search">
                <input id="oi-q" value={q} onChange={e => setQ(e.target.value)} autoComplete="off" spellCheck={false}
                  placeholder={classes.length ? (picked.length ? 'Add another class' : `Type a class: cat, car, suitcase … (${classes.length.toLocaleString()} classes)`) : listErr ? 'The class list could not be read' : 'Reading the class list…'}
                  onKeyDown={e => { if (e.key === 'Enter' && matches[0]) { e.preventDefault(); add(matches[0]) } }} disabled={!classes.length} />
                {matches.length > 0 && (
                  <ul className="oi-menu" role="listbox">
                    {matches.map(c => <li key={c.id}><button onClick={() => add(c)}>{c.name}<small>{c.id}</small></button></li>)}
                  </ul>
                )}
                {words && !matches.length && classes.length > 0 && <p className="dim oi-none">No class with “{q}”.</p>}
              </div>
            </div>
            {listErr && <p className="notice err">{listErr}</p>}
          </div>

          <fieldset className="oi-splits">
            <legend>Splits</legend>
            {(['train', 'validation', 'test'] as const).map(s => (
              <label key={s}><input type="checkbox" checked={splits.includes(s)} onChange={() => toggleSplit(s)} disabled={kind === 'labels' && s === 'train'} /> {SPLIT_WORD[s]}
                <small className="dim">{st ? ` list ${mbText(st.list_mb[kind][s])}` : ''}</small></label>
            ))}
          </fieldset>
          <label className="oi-limit">At most, per class and split
            <input type="number" min={0} step={100} value={limit} onChange={e => setLimit(Math.max(0, Number(e.target.value) || 0))} />
            <small className="dim">{limit === 0 ? 'all the pictures' : 'pictures (0: all)'}</small>
          </label>

          {kind === 'boxes' && (
            <div className="oi-wide oi-opts">
              <label className="rf-check"><input type="checkbox" checked={!groupOf} onChange={e => setGroupOf(!e.target.checked)} /> Leave out pictures with a group-of box <small className="dim">(one box over a crowd or a pile)</small></label>
              <label className="rf-check"><input type="checkbox" checked={!depiction} onChange={e => setDepiction(!e.target.checked)} /> Leave out drawings, toys and statues</label>
            </div>
          )}
          <label className="oi-wide oi-name">Folder name <small className="dim">(blank: from the classes)</small>
            <input value={name} onChange={e => setName(e.target.value)} placeholder={picked.length ? picked.slice(0, 4).map(c => c.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')).join('-') + (kind === 'boxes' ? '-boxes' : '-labels') : 'cat-dog-boxes'} spellCheck={false} />
          </label>
        </div>

        {picked.length > 0 && firstRead.length > 0 && (
          <p className="dim oi-first">The first time, Google's list of {firstRead.join(', ')} is read (about {mbText(readMb)}, not saved: only the rows of these
            classes are kept, so asking again is quick).</p>
        )}
        {err && <p className="notice err">{err}</p>}
        <div className="rf-go">
          <button className="primary" disabled={!ok || busy || running} onClick={go}>{running ? 'Downloading…' : busy ? 'Starting…' : 'Download from Open Images'}</button>
          <span className="dim">Saved in <code>{st?.root ?? '…'}</code></span>
        </div>

        {job && (running || (last && job.state !== 'done')) && (
          <div className={`oi-job${job.state === 'error' ? ' err' : ''}`}>
            <b>{job.title}</b>
            {running ? <>
              <div className="ds-track"><i style={{ width: `${Math.round((step?.progress ?? 0) * 100)}%` }} /></div>
              <p className="dim">{step?.detail || 'Starting…'}</p>
              <button className="ghost sm" onClick={() => api.installCancel(job.id).catch(() => undefined)}>Stop</button>
            </> : <p>{why || 'It stopped.'} Press Download again to resume: the pictures already here are kept.</p>}
          </div>
        )}

        {!!st?.items.length && (
          <div className="rf-list">
            {st.items.map(it => (
              <article key={it.folder} className="rf-item">
                <div>
                  <b>{it.title}</b>
                  <span className="ds-task">{it.task === 'classify' ? 'Classification' : 'Detection'}</span>
                  <p className="dim">{it.images.toLocaleString()} pictures · {Object.entries(it.splits).map(([k, v]) => `${k} ${v.toLocaleString()}`).join(' · ')}
                    {it.source?.startsWith('OIDv4') ? ' · from an OIDv4 ToolKit folder' : it.limit ? ` · at most ${it.limit.toLocaleString()} per class` : ''}</p>
                  <code className="rf-path">{it.folder}</code>
                </div>
                <div className="rf-act">
                  <button className="secondary sm" onClick={() => onLook(it.ref)}>Look inside</button>
                  <button className="primary sm" onClick={() => onBench(it.ref)}>Benchmark</button>
                  <button className="ghost sm" onClick={() => setDel(it.name)}>Delete</button>
                </div>
              </article>
            ))}
          </div>
        )}
      </>}
      {del && (
        <div className="modal-back" role="dialog" aria-modal="true" onClick={() => setDel(null)}>
          <div className="tr-confirm" onClick={e => e.stopPropagation()}>
            <h3>Delete this dataset?</h3>
            <p>The folder <code>{st?.root}/{del}</code> is deleted from the disk. You can download it again; the class lists already read are kept.</p>
            <div className="row"><span className="spacer" /><button className="ghost" onClick={() => setDel(null)}>Keep it</button>
              <button className="danger" onClick={async () => { const n = del; setDel(null); try { await api.openimagesDelete(n); load() } catch (e) { setErr((e as Error).message) } }}>Delete</button></div>
          </div>
        </div>
      )}
    </section>
  )
}
