import { useEffect, useState, type ReactNode } from 'react'
import { api } from '../api'
import { RunModel } from './LabelSuggest'
import type { Discovered, ExportResult, Family, FoundFile, LabelProject, QueueMeta, ServerInfo, SuggestionSet, WeightFile } from '../types'

/* ------------------------------------------------------------------ icons (the stroke style of the label tool) */
const PATHS: Record<string, ReactNode> = {
  logo: <rect x="4" y="4" width="16" height="16" rx="3" strokeDasharray="5 3.4" />,
  search: <><circle cx="11" cy="11" r="7" /><path d="M20 20l-3.5-3.5" /></>,
  check: <path d="M5 12l5 5L20 7" />,
  pen: <path d="M4 20h4L19 9l-4-4L4 16v4z" />,
  trash: <path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3" />,
  copy: <><rect x="9" y="9" width="11" height="11" rx="2" /><path d="M5 15V5a2 2 0 0 1 2-2h8" /></>,
  prev: <path d="M15 18l-6-6 6-6" />,
  next: <path d="M9 18l6-6-6-6" />,
  minus: <path d="M5 12h14" />,
  plus: <path d="M12 5v14M5 12h14" />,
  fit: <path d="M4 9V5a1 1 0 0 1 1-1h4M15 4h4a1 1 0 0 1 1 1v4M20 15v4a1 1 0 0 1-1 1h-4M9 20H5a1 1 0 0 1-1-1v-4" />,
  sugg: <rect x="4" y="4" width="16" height="16" rx="2" strokeDasharray="3.5 3" />,
  layers: <><path d="M12 3l9 5-9 5-9-5 9-5z" /><path d="M3 13l9 5 9-5" /></>,
  cross: <path d="M12 2v6M12 16v6M2 12h6M16 12h6" />,
  download: <><path d="M12 3v12M7 10l5 5 5-5" /><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" /></>,
  keys: <><rect x="2" y="6" width="20" height="13" rx="2" /><path d="M6 10h.01M10 10h.01M14 10h.01M18 10h.01M7 15h10" /></>,
  gear: <><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" /></>,
  folder: <path d="M3 7a1 1 0 011-1h5l2 2h8a1 1 0 011 1v8a1 1 0 01-1 1H4a1 1 0 01-1-1V7z" />,
  wand: <path d="M5 19L15 9M14 4l1 2 2 1-2 1-1 2-1-2-2-1 2-1 1-2zM19 12l.7 1.3 1.3.7-1.3.7L19 16l-.7-1.3L17 14l1.3-.7L19 12z" />,
  x: <path d="M6 6l12 12M18 6L6 18" />,
  undo: <path d="M9 14L4 9l5-5M4 9h10a6 6 0 010 12h-3" />,
}

export function Ic({ n, s = 15, w = 2 }: { n: string; s?: number; w?: number }) {
  return <svg width={s} height={s} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={w} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{PATHS[n]}</svg>
}
export const Kbd = ({ children, lt }: { children: ReactNode; lt?: boolean }) => <span className={`lb-kbd ${lt ? 'lt' : ''}`}>{children}</span>

export function CopyBtn({ text, onCopied }: { text: string; onCopied: () => void }) {
  return (
    <button className="lb-cp" title="Copy" aria-label="Copy" onClick={e => {
      e.stopPropagation()
      const done = () => onCopied()
      navigator.clipboard?.writeText(text).then(done, () => {
        const a = document.createElement('textarea'); a.value = text; document.body.appendChild(a); a.select(); document.execCommand('copy'); a.remove(); done()
      })
    }}><Ic n="copy" s={13} /></button>
  )
}

/** "name.rf.<hash>.jpg": the hash is dimmed so the part that tells pictures apart stands out. */
export function Fname({ name, short }: { name: string; short?: boolean }) {
  const base = name.split('/').pop() ?? name
  const m = base.match(/^(.*?)(\.rf\.[0-9a-f]+)?(\.[A-Za-z0-9]+)$/)
  if (!m) return <>{base}</>
  let hash = m[2] ?? ''
  if (short && hash.length > 12) hash = '.rf.' + hash.slice(4, 8) + '…'
  return <>{m[1]}<span className="lb-hash">{hash}{m[3]}</span></>
}

export const REASON_COLORS: Record<string, string> = {
  add: '#3fb950', relabel: '#f0a73a', remove: '#f2665b', label_unsupported: '#f2665b', degenerate_label: '#f2665b', ambiguous_relabel: '#f0a73a',
  partial_overlap: '#f0a73a', other_model_only: '#b48cff', model_only_mid: '#3fb950', empty_image_detection: '#3fb950', model_only_class_not_auto: '#3fb950',
  too_many_adds: '#3fb950', shifted_box: '#8b95a7', label_low_conf: '#8b95a7',
}
export const reasonColor = (r: string) => REASON_COLORS[r] ?? '#5b9cf6'
export function hexA(h: string, a: number) {
  const n = parseInt(h.slice(1), 16)
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`
}
export function ReasonChip({ r }: { r: string }) {
  const c = reasonColor(r)
  return <span className="lb-chip" style={{ color: c, background: hexA(c, 0.12), borderColor: hexA(c, 0.32) }}>{r.replace(/_/g, ' ')}</span>
}

function Modal(p: { title: string; onClose: () => void; width?: number; children: ReactNode }) {
  useEffect(() => {
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); p.onClose() } }
    window.addEventListener('keydown', esc, true)
    return () => window.removeEventListener('keydown', esc, true)
  }, [p])
  return (
    <div className="lb-modal" role="dialog" aria-modal="true" aria-label={p.title} onMouseDown={e => e.target === e.currentTarget && p.onClose()}>
      <div className="lb-card" style={p.width ? { width: p.width } : undefined}>
        <div className="lb-mh"><h2>{p.title}</h2><span className="lb-grow" /><button className="lb-link" onClick={p.onClose}>Close <Kbd>Esc</Kbd></button></div>
        {p.children}
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------ keyboard help */
export function HelpDialog({ onClose }: { onClose: () => void }) {
  const R = (t: string, k: ReactNode) => <div className="lb-hrow"><span>{t}</span><span>{k}</span></div>
  return (
    <Modal title="Keyboard & mouse" onClose={onClose}>
      <div className="lb-hgrid">
        <div><h4>Review flow</h4>
          {R('Save, mark reviewed, next', <><Kbd>Enter</Kbd><Kbd>Space</Kbd></>)}
          {R('Previous / next (saves first)', <><Kbd>←</Kbd><Kbd>→</Kbd></>)}
          {R('Next image not reviewed', <Kbd>N</Kbd>)}
          {R('Save without moving', <><Kbd>Ctrl</Kbd><Kbd>S</Kbd></>)}
        </div>
        <div><h4>Suggestions</h4>
          {R('Accept selected (or the only one)', <Kbd>A</Kbd>)}
          {R('Accept all visible', <><Kbd>Shift</Kbd><Kbd>A</Kbd></>)}
          {R('Accept with another class', <><Kbd>1</Kbd>–<Kbd>9</Kbd></>)}
          {R('Accept by double click', <Kbd>dbl-click</Kbd>)}
        </div>
        <div><h4>Boxes</h4>
          {R('Draw a box', <Kbd>drag</Kbd>)}
          {R('Draw inside another box', <><Kbd>Shift</Kbd><Kbd>drag</Kbd></>)}
          {R('Set class of selected / new box', <><Kbd>1</Kbd>–<Kbd>9</Kbd></>)}
          {R('Delete box / dismiss suggestion', <Kbd>Del</Kbd>)}
          {R('Cycle selection', <Kbd>Tab</Kbd>)}
          {R('Undo / redo', <><Kbd>Ctrl Z</Kbd><Kbd>Ctrl Shift Z</Kbd></>)}
          {R('Put the picture back as it was originally', <Kbd>R</Kbd>)}
        </div>
        <div><h4>View</h4>
          {R('Zoom', <Kbd>wheel</Kbd>)}
          {R('Pan', <><Kbd>right-drag</Kbd><Kbd>Alt</Kbd></>)}
          {R('Fit to screen', <Kbd>F</Kbd>)}
          {R('Suggestions on / off', <Kbd>H</Kbd>)}
          {R('Original labels overlay', <Kbd>O</Kbd>)}
          {R('Deselect / close', <Kbd>Esc</Kbd>)}
        </div>
      </div>
    </Modal>
  )
}

/* ------------------------------------------------------------------ export */
export function ExportDialog(p: { project: LabelProject; total: number; edited: number; flush: () => Promise<void>; onClose: () => void; onCopied: () => void }) {
  const [mode, setMode] = useState<'full' | 'edited'>('full')
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState<ExportResult | null>(null)
  const [err, setErr] = useState('')
  const root = p.project.workspace.export
  const run = async () => {
    setBusy(true); setErr(''); setRes(null)
    try { await p.flush(); setRes(await api.label.exportDataset(p.project.ref, mode)) } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  const Opt = (m: 'full' | 'edited', title: string, d: string) => (
    <button className={`lb-opt ${mode === m ? 'on' : ''}`} onClick={() => setMode(m)} role="radio" aria-checked={mode === m}>
      <span className="lb-radio" /><span><b>{title}</b><span className="d">{d}</span></span>
    </button>
  )
  return (
    <Modal title="Export an upload-ready dataset" onClose={p.onClose} width={640}>
      <div role="radiogroup" aria-label="What to export">
        {Opt('full', 'Full dataset', `All ${p.total.toLocaleString()} pictures with their current labels (edited and untouched).`)}
        {Opt('edited', 'Only edited pictures', `${p.edited.toLocaleString()} picture${p.edited === 1 ? '' : 's'} you changed, for a partial upload.`)}
      </div>
      <div className="lb-note">The usual layout: <code>train/images</code> + <code>train/labels</code> + <code>data.yaml</code>, with the same file names as the dataset you opened. Pictures are hard-linked, so the export takes no extra disk space. Your dataset is not touched.</div>
      <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
        <span className="lb-hint" style={{ flex: 1, fontFamily: 'ui-monospace, monospace', wordBreak: 'break-all' }}>{root}/export_{mode}</span>
        <button className="lb-primary" onClick={run} disabled={busy || (mode === 'edited' && p.edited === 0)}>{busy ? 'Exporting…' : 'Export'}</button>
      </div>
      {err && <p className="lb-err" role="alert">{err}</p>}
      {res && (
        <div className="lb-result" role="status">
          <b style={{ color: '#7ee28f' }}>Done.</b> {res.images.toLocaleString()} {res.images === 1 ? 'picture' : 'pictures'} with label files{res.mode === 'full' ? `, ${res.edited.toLocaleString()} of them edited` : ''}.
          <div className="lb-frow" style={{ marginTop: 6 }}><span className="lb-fv">{res.path}</span><CopyBtn text={res.path} onCopied={p.onCopied} /></div>
        </div>
      )}
    </Modal>
  )
}

/* ------------------------------------------------------------------ project settings: where edits go, queues, suggestions */
export function SetupDialog(p: {
  project: LabelProject
  split: string
  sort: 'file' | 'priority'
  all: boolean
  queueId: string
  onClose: () => void
  onOpenOther: () => void
  onWorkspace: (out: string | null) => Promise<string | void>
  onPick: (kind: 'out' | 'queue' | 'preds' | 'txt') => void
  onUseQueue: (id: string, sort: 'file' | 'priority', all: boolean) => void
  onDeleteQueue: (q: QueueMeta) => void
  onDeleteSet: (s: SuggestionSet) => void
  onImport: (kind: 'queue' | 'preds', path: string) => Promise<void>
  families: Family[]
  weights: WeightFile[]
  info: ServerInfo | null
  runOpen: boolean
  onRefresh: () => void
  onRunDone: (setId: string) => void
  onCopied: () => void
  pickedOut: string
}) {
  const ws = p.project.workspace
  const [mode, setMode] = useState<'separate' | 'inplace'>(ws.mode)
  const [out, setOut] = useState(ws.out ?? `${p.project.home}/.allyolo/edits`)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => { setOut(ws.out ?? `${p.project.home}/.allyolo/edits`); setMode(ws.mode) }, [ws.out, ws.mode, p.project.home])
  useEffect(() => { if (p.pickedOut) { setOut(p.pickedOut); setMode('separate') } }, [p.pickedOut])
  const dirty = mode !== ws.mode || (mode === 'separate' && out !== ws.out)
  const apply = async () => {
    setBusy(true); setErr('')
    try { const e = await p.onWorkspace(mode === 'separate' ? out : null); if (e) setErr(e) } finally { setBusy(false) }
  }
  const queues = p.project.queues.filter(q => q.split === p.split)
  const [found, setFound] = useState<Discovered | null>(null)
  const [looking, setLooking] = useState(false)
  const [added, setAdded] = useState<string[]>([])
  const [adding, setAdding] = useState('')
  const look = async () => {
    setLooking(true)
    try { setFound(await api.label.discover(p.project.ref, p.split)) } catch (e) { setErr((e as Error).message) } finally { setLooking(false) }
  }
  useEffect(() => { if (!queues.length && !p.project.suggestions.length) look() }, [])        // first time here: search straight away
  const use = async (f: FoundFile) => {
    setAdding(f.path); setErr('')
    try { await p.onImport(f.kind, f.path); setAdded(a => [...a, f.path]) } catch (e) { setErr((e as Error).message) } finally { setAdding('') }
  }
  const total = found?.total
  const [runOpen, setRunOpen] = useState(p.runOpen)
  const [running, setRunning] = useState(false)
  const sets = p.project.suggestions
  const rest = found ? found.found.filter(f => !added.includes(f.path)) : []
  return (
    <Modal title="Review files" onClose={() => { if (!running) p.onClose() }} width={720}>
      <p className="lb-hint" style={{ margin: '0 0 12px' }}>
        Everything here is optional. Without it you simply label every picture in the folder. If you have a <b>review list</b> (which pictures to look at first) or <b>model predictions</b> for this dataset, AllYolo can find them for you.
      </p>

      {(queues.length > 0 || sets.length > 0) && (
        <div className="lb-sect" style={{ marginTop: 0 }}>
          <h3>In use</h3>
          {queues.map(q => (
            <div className="lb-item" key={q.id}>
              <div className="t"><b>{q.title}</b><small>Review list · {q.images.toLocaleString()} pictures{q.has_priority ? ', can be sorted strongest first' : ''}{q.missing ? ` · ${q.missing} rows name pictures that are not in ${q.split}` : ''}</small></div>
              <button className={`lb-btn fit ${p.queueId === q.id ? 'ok' : ''}`} onClick={() => p.onUseQueue(p.queueId === q.id ? '' : q.id, p.sort, p.all)}>{p.queueId === q.id ? 'Showing' : 'Show'}</button>
              <button className="lb-ib" style={{ opacity: 1 }} title="Remove this review list" aria-label="Remove this review list" onClick={() => p.onDeleteQueue(q)}><Ic n="trash" s={15} /></button>
            </div>
          ))}
          {p.queueId && (
            <div style={{ margin: '8px 0' }}>
              <label className="lb-switch"><input type="checkbox" checked={p.sort === 'priority'} onChange={e => p.onUseQueue(p.queueId, e.target.checked ? 'priority' : 'file', p.all)} /><span className="tr" />Strongest first</label>
              <label className="lb-switch"><input type="checkbox" checked={p.all} onChange={e => p.onUseQueue(p.queueId, p.sort, e.target.checked)} /><span className="tr" />Also list the other pictures after it</label>
            </div>
          )}
          {sets.map(s => (
            <div className="lb-item" key={s.id}>
              <div className="t"><b>{s.title}</b><small>Predictions · {s.boxes.toLocaleString()} boxes on {s.images.toLocaleString()} pictures{s.dir ? ` · saved in ${s.dir}` : ''}</small></div>
              <button className="lb-ib" style={{ opacity: 1 }} title="Remove these predictions" aria-label="Remove these predictions" onClick={() => p.onDeleteSet(s)}><Ic n="trash" s={15} /></button>
            </div>
          ))}
        </div>
      )}

      <div className="lb-sect" style={{ marginTop: queues.length || sets.length ? undefined : 0 }}>
        <h3>Found on this computer</h3>
        {looking && <p className="lb-hint">Looking through your folders…</p>}
        {!looking && found && rest.length === 0 && (
          <p className="lb-hint">{found.found.length ? 'That is everything found.' : `Nothing found that names pictures of “${p.split}”.`} Searched for CSV files with an <code>image</code> column and <code>.jsonl</code> prediction files in {found.searched.join(', ')}{found.complete ? '' : ' (stopped early, the folders are large)'}. If yours is somewhere else, use “More options”.</p>
        )}
        {!looking && rest.map(f => (
          <div className="lb-item" key={f.path}>
            <div className="t">
              <b>{f.name} <span className="lb-badge rw" style={{ marginLeft: 6 }}>{f.kind === 'queue' ? 'review list' : 'predictions'}</span></b>
              <small>{f.folder} · {f.matches.toLocaleString()}{total ? ` of ${total.toLocaleString()}` : ''} pictures match</small>
            </div>
            <button className="lb-btn fit" onClick={() => use(f)} disabled={!!adding}>{adding === f.path ? 'Adding…' : 'Use'}</button>
          </div>
        ))}
        <div className="lb-acts">
          <button className="lb-btn fit" onClick={look} disabled={looking}>{looking ? 'Looking…' : found ? 'Look again' : 'Find my review files'}</button>
        </div>
        {err && <p className="lb-err" role="alert">{err}</p>}
      </div>

      <div className="lb-sect">
        <h3>No files? Let a model make the suggestions</h3>
        {!runOpen ? (
          <>
            <p className="lb-hint" style={{ marginBottom: 8 }}>Pick one of your trained models. It looks at the pictures of “{p.split}”, and its boxes appear dashed next to your labels. Nothing changes until you accept a box.</p>
            <div className="lb-acts"><button className="lb-primary" style={{ height: 34 }} onClick={() => setRunOpen(true)}><Ic n="wand" s={14} /> Run a model on this dataset</button></div>
          </>
        ) : (
          <RunModel project={p.project} split={p.split} families={p.families} weights={p.weights} info={p.info} onBusy={setRunning} onFinished={p.onRefresh} onDone={p.onRunDone} onCopied={p.onCopied} />
        )}
      </div>

      <details className="lb-adv">
        <summary>More options</summary>

        <div className="lb-sect">
          <h3>Choose a file or folder yourself</h3>
          <div className="lb-acts">
            <button className="lb-btn fit" onClick={() => p.onPick('queue')}><Ic n="plus" s={14} /> Review list (.csv)…</button>
            <button className="lb-btn fit" onClick={() => p.onPick('preds')}>Predictions file (.jsonl)…</button>
            <button className="lb-btn fit" onClick={() => p.onPick('txt')}>Folder of .txt predictions…</button>
          </div>
        </div>

        <div className="lb-sect">
          <h3>Where your edits are saved</h3>
          <div role="radiogroup" aria-label="Where your edits are saved">
            <button className={`lb-opt ${mode === 'separate' ? 'on' : ''}`} role="radio" aria-checked={mode === 'separate'} onClick={() => setMode('separate')}>
              <span className="lb-radio" /><span><b>Keep the dataset untouched <span className="lb-badge rw" style={{ marginLeft: 6 }}>recommended</span></b>
                <span className="d">Edited labels go to a folder of their own, every change is logged in edits.jsonl and your progress is kept next to it. Pictures you did not change are read from the dataset. Export builds an upload-ready copy.</span></span>
            </button>
            {mode === 'separate' && (
              <div className="lb-field" style={{ margin: '-2px 0 10px' }}>
                <input value={out} onChange={e => setOut(e.target.value)} aria-label="Folder for the edited labels" spellCheck={false} />
                <button className="lb-btn fit" onClick={() => p.onPick('out')}>Browse</button>
              </div>
            )}
            <button className={`lb-opt ${mode === 'inplace' ? 'on' : ''}`} role="radio" aria-checked={mode === 'inplace'} onClick={() => setMode('inplace')}>
              <span className="lb-radio" /><span><b>Change the label files where they are</b>
                <span className="d">Simplest for a folder of pictures with no labels yet. The original of each file is copied once to <code>.allyolo/label-backups</code> before the first change, so “put it back” always works.</span></span>
            </button>
          </div>
          {p.project.workspace.flat && mode === 'separate' && <p className="lb-hint">The label files already in that folder belong to “{p.project.workspace.flat}” and will be continued as they are.</p>}
          <div className="lb-acts"><button className="lb-primary" style={{ height: 32 }} onClick={apply} disabled={!dirty || busy}>{busy ? 'Applying…' : 'Apply'}</button></div>
        </div>

        <div className="lb-sect">
          <h3>Dataset</h3>
          <div className="lb-item">
            <div className="t"><b>{p.project.name}</b><small className="lb-fv">{p.project.ref}</small></div>
            <button className="lb-btn fit" onClick={p.onOpenOther}><Ic n="folder" s={14} /> Open another folder</button>
          </div>
      {(p.project.notes.length > 0 || p.project.splits.some(s => s.layout === 'plain')) && (
        <div className="lb-note">
          {p.project.notes.map((n, i) => <div key={i}>{n}</div>)}
          {p.project.splits.filter(s => s.layout === 'plain').map(s => <div key={s.id}>These pictures are not in an <code>images</code> folder, so their labels go to <code>{s.labels}</code>. To train on them, put the pictures in an <code>images</code> folder next to a <code>labels</code> folder.</div>)}
        </div>
      )}
        </div>
      </details>
    </Modal>
  )
}
