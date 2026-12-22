import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { OpenImagesSection } from '../components/OpenImagesSection'
import { WebSection } from '../components/WebSection'
import { FileBrowser } from '../components/FileBrowser'
import { Icon } from '../components/ui'
import { MyDatasets } from './MyDatasets'
import type { RoboflowMine, RoboflowState, BenchData, BenchDataset, BenchListItem, ModelBenchRow, BenchSummary, Family, InstallInfo, JobItem, ServerInfo, Task, TrainDataset } from '../types'

/* The Datasets page: download the well-known benchmark datasets (COCO, ImageNet, VOC ...) and measure several models on one
   of them, in one table next to the numbers their authors published. */

const TASK: Record<Task, { word: string; color: string; metric: string }> = {
  detect: { word: 'boxes', color: '#2F5BEA', metric: 'mAP50-95' },
  segment: { word: 'masks', color: '#1A9334', metric: 'mask mAP50-95' },
  pose: { word: 'keypoints', color: '#C2611F', metric: 'pose mAP50-95' },
  classify: { word: 'classes', color: '#8438FF', metric: 'top-1' },
}
const GROUP_NOTE: Record<string, string> = {
  'COCO': 'Common Objects in Context: 80 everyday classes. The published mAP of almost every detector is measured on val2017.',
  'Pascal VOC': 'PASCAL Visual Object Classes: 20 classes (person, car, dog, chair …). Free to download, no registration. The published VOC mAP is mAP@0.5 on the 2007 test pictures.',
  'ImageNet': 'ImageNet-1k: 1000 classes. The published top-1 / top-5 of the classifiers are measured on its 50,000 val pictures.',
  'Other detection': 'Other public detection benchmarks, downloaded and converted to the YOLO layout by Ultralytics’ own recipes.',
  'Small classification': 'Small, quick classification sets: good for trying a training or comparing classifiers in minutes.',
}
const gb = (v: number) => (v >= 1 ? `${v >= 10 ? v.toFixed(0) : v.toFixed(1)} GB` : `${Math.max(1, Math.round(v * 1000))} MB`)
const pct = (v?: number | null) => (v == null ? '–' : (v * 100).toFixed(1))

function useJobs(active: boolean) {
  const [jobs, setJobs] = useState<JobItem[]>([])
  const [live, setLive] = useState<Record<string, InstallInfo>>({})
  useEffect(() => {
    if (!active) return
    let dead = false
    const tick = async () => {
      try {
        const all = await api.installs()
        if (dead) return
        setJobs(all)
        const run = all.filter(j => j.state === 'running' && (j.kind === 'dataset' || j.kind === 'benchmark' || j.kind === 'roboflow' || j.kind === 'openimages' || j.kind === 'oid-import'))
        const got = await Promise.all(run.map(j => api.installGet(j.id).catch(() => null)))
        if (!dead) setLive(Object.fromEntries(got.filter(Boolean).map(i => [i!.id, i!])))
      } catch { /* the server restarts */ }
    }
    tick()
    const t = setInterval(tick, 1500)
    return () => { dead = true; clearInterval(t) }
  }, [active])
  return { jobs, live }
}

function Bar({ v, tone }: { v: number | null; tone?: string }) {
  return <span className="ds-bar"><i style={{ width: `${Math.round((v ?? 0) * 100)}%`, background: tone }} /></span>
}

/* ---------------------------------------------------------------- Download */
function DatasetCard({ d, job, onGet, onBench, onInfo }: { d: BenchDataset; job?: InstallInfo; onGet: (d: BenchDataset) => void; onBench: (d: BenchDataset) => void; onInfo: (d: BenchDataset) => void }) {
  const t = TASK[d.task]
  const step = job?.steps?.[0]
  const huge = d.gb >= 50
  return (
    <article className={`ds-card${d.ready ? ' ready' : ''}`} style={{ ['--tc' as string]: t.color }}>
      <header>
        <h4><button className="ds-title" onClick={() => onInfo(d)} title="Details">{d.title}</button></h4>
        <span className="ds-task">{t.word}</span>
      </header>
      <p className="ds-facts"><b>{d.images}</b> pictures · <b>{d.classes.toLocaleString()}</b> {d.classes === 1 ? 'class' : 'classes'} · {gb(d.gb)}{d.how === 'import' ? ' (you download it)' : ''}</p>
      <p className="ds-note">{d.note}</p>
      <footer>
        {job && job.state === 'running' ? (
          <div className="ds-prog">
            <div className="ds-track"><i style={{ width: `${Math.round((step?.progress ?? 0) * 100)}%` }} /></div>
            <small>{step?.detail || 'Starting…'}</small>
          </div>
        ) : d.ready ? (
          <>
            <span className="ds-ok" title={d.info?.date ? `Downloaded ${d.info.date.slice(0, 16).replace('T', ' ')}` : undefined}><Icon name="check" size={14} /> Ready</span>
            <button className="ghost sm" onClick={() => onInfo(d)}>Details</button>
            <span className="spacer" />
            <button className="primary sm" onClick={() => onBench(d)}>Benchmark</button>
          </>
        ) : (
          <>
            {job?.state === 'error' && <span className="ds-err" title={job.error ?? ''}>Stopped: {(job.error ?? '').split('\n')[0].slice(0, 80)}</span>}
            <button className="ghost sm" onClick={() => onInfo(d)}>Details</button>
            {huge && <span className="ds-warn">Large</span>}
            <span className="spacer" />
            <button className={d.how === 'import' ? 'secondary sm' : 'primary sm'} onClick={() => onGet(d)}>
              {d.how === 'import' ? 'Prepare my download…' : d.partial || job?.state === 'error' ? 'Resume download' : 'Download'}
            </button>
          </>
        )}
      </footer>
    </article>
  )
}

/** Everything known about one set: who made it, its splits, what is reported on it, its classes, terms and where it is saved. */
function DatasetInfo({ d, job, onClose, onGet, onBench, onDelete }: { d: BenchDataset; job?: InstallInfo; onClose: () => void; onGet: (d: BenchDataset) => void; onBench: (d: BenchDataset) => void; onDelete: (d: BenchDataset) => void }) {
  const t = TASK[d.task]
  const m = d.more ?? {}
  const [copied, setCopied] = useState('')
  const [all, setAll] = useState(false)
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])
  const copy = (s: string) => { navigator.clipboard?.writeText(s).then(() => { setCopied(s); setTimeout(() => setCopied(''), 1400) }).catch(() => undefined) }
  const names = m.names ?? []
  const shown = all ? names : names.slice(0, 40)
  const running = job?.state === 'running'
  const disk = d.info
  const onDisk = disk?.splits ? Object.entries(disk.splits).map(([k, v]) => `${k} ${v.toLocaleString()}`).join(' · ')
    : disk?.images ? `${disk.images.toLocaleString()} pictures`
    : [disk?.train_images && `train ${disk.train_images.toLocaleString()}`, disk?.val_images && `val ${disk.val_images.toLocaleString()}`].filter(Boolean).join(' · ')
  const sfx = d.task === 'detect' ? '' : `-${d.task === 'classify' ? 'cls' : d.task === 'segment' ? 'seg' : 'pose'}`
  const cmds = [`allyolo get-data ${d.id}`, `allyolo bench-models yolo11n${sfx} yolo11s${sfx} --data ${d.id}`]
  const rows: [string, React.ReactNode][] = [
    ['Pictures', <><b>{d.images}</b>{m.size && <span className="dim"> · {m.size}</span>}</>],
    ['Splits', m.splits ?? 'As in the source'],
    ['Classes', <><b>{d.classes.toLocaleString()}</b>{m.classes_note && <span className="dim"> · {m.classes_note}</span>}</>],
    ['Reported', m.metric ?? '—'],
    ['Download', <>{gb(d.gb)}{d.how === 'import' ? ' (you download it)' : ''}{d.gb >= 10 && <span className="dim"> · keep about twice that free while it unpacks</span>}</>],
    ['From', m.source ?? '—'],
    ['Made by', <>{m.by ?? '—'}{m.year ? `, ${m.year}` : ''}</>],
    ['Terms', m.terms ?? (m.site ? 'See the website' : '—')],
  ]
  return (
    <div className="modal-back" role="dialog" aria-modal="true" aria-label={`${d.title}: details`} onClick={onClose}>
      <div className="ds-info" style={{ ['--tc' as string]: t.color }} onClick={e => e.stopPropagation()}>
        <header>
          <div><small>{d.group}</small><h3>{d.title}</h3></div>
          <span className="ds-task">{t.word}</span>
          <button className="ghost sm icon" onClick={onClose} aria-label="Close"><Icon name="x" size={16} /></button>
        </header>
        <p className="ds-info-note">{d.note}</p>
        <dl className="ds-info-dl">
          {rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
          {m.site && <div><dt>Website</dt><dd><a href={m.site} target="_blank" rel="noreferrer">{m.site.replace(/^https?:\/\//, '').replace(/\/$/, '')}</a></dd></div>}
        </dl>
        {names.length > 0 && (
          <section className="ds-info-names">
            <h4>Class names <span className="dim">({names.length})</span></h4>
            <div>{shown.map((n, i) => <span key={n}><i>{i}</i>{n}</span>)}</div>
            {names.length > shown.length && <button className="link" onClick={() => setAll(true)}>Show all {names.length}</button>}
          </section>
        )}
        <section className={`ds-info-disk${d.ready ? ' ok' : ''}`}>
          <h4>On this computer</h4>
          {d.ready ? (
            <>
              <p><Icon name="check" size={14} /> Downloaded{disk?.date ? ` ${disk.date.slice(0, 16).replace('T', ' ')}` : ''}{onDisk ? `: ${onDisk}` : ''}.</p>
              <p className="ds-info-path"><span>Folder</span><code>{d.folder}</code><button className="ghost sm icon" onClick={() => copy(d.folder)} title="Copy">{copied === d.folder ? <Icon name="check" size={14} /> : <Icon name="copy" size={14} />}</button></p>
              <p className="ds-info-path"><span>--data</span><code>{d.ref}</code><button className="ghost sm icon" onClick={() => copy(d.ref)} title="Copy">{copied === d.ref ? <Icon name="check" size={14} /> : <Icon name="copy" size={14} />}</button></p>
            </>
          ) : running ? <p>Downloading: {job?.steps?.[0]?.detail || 'starting…'}</p>
            : <p className="dim">{d.partial ? 'Partly downloaded: Resume picks up where it stopped.' : 'Not downloaded.'} It will be saved in <code>{d.folder}</code>.</p>}
        </section>
        <section className="ds-info-cli">
          <h4>From the command line</h4>
          {cmds.map(c => <p key={c}><code>{c}</code><button className="ghost sm icon" onClick={() => copy(c)} title="Copy">{copied === c ? <Icon name="check" size={14} /> : <Icon name="copy" size={14} />}</button></p>)}
        </section>
        <footer>
          {d.ready && <button className="ghost" onClick={() => onDelete(d)} title={`Delete ${d.folder}`}><Icon name="trash" size={14} /> Delete</button>}
          <span className="spacer" />
          <button className="ghost" onClick={onClose}>Close</button>
          {d.ready ? <button className="primary" onClick={() => onBench(d)}>Benchmark models on it</button>
            : !running && <button className="primary" onClick={() => onGet(d)}>{d.how === 'import' ? 'Prepare my download…' : d.partial || job?.state === 'error' ? 'Resume download' : `Download (${gb(d.gb)})`}</button>}
        </footer>
      </div>
    </div>
  )
}

function DownloadTab({ data, jobs, live, reload, onBench, onStarted, onRfStarted, onBenchRef, onLook, webReq, onAutoLabel }: { data: BenchData | null; jobs: JobItem[]; live: Record<string, InstallInfo>; reload: () => void; onBench: (d: BenchDataset) => void; onStarted: (d: BenchDataset) => void; onRfStarted: (title: string, id: string) => void; onBenchRef: (ref: string) => void; onLook: (ref?: string) => void; webReq?: number; onAutoLabel: (ref: string, classes: string[], words?: Record<string, string>) => void }) {
  const [pick, setPick] = useState<BenchDataset | null>(null)
  const [err, setErr] = useState('')
  const [confirm, setConfirm] = useState<BenchDataset | null>(null)
  const [info, setInfo] = useState<string | null>(null)
  const [q, setQ] = useState('')
  const [only, setOnly] = useState<Task | 'ready' | 'all'>('all')
  if (!data) return <p className="dim">Loading…</p>
  const jobOf = (id: string) => {
    const j = [...jobs].reverse().find(x => x.kind === 'dataset' && x.result?.id === id)
    return j ? (live[j.id] ?? ({ ...j, steps: [], log: [], log_n: 0, seconds: 0, warnings: [], error: null } as unknown as InstallInfo)) : undefined
  }
  const get = async (d: BenchDataset, file?: string) => {
    setErr('')
    if (d.how === 'import' && !file) { setPick(d); return }
    if (d.gb >= 50 && !window.confirm(`${d.title} is about ${gb(d.gb)}. Download it?`)) return
    try { await api.job({ kind: 'dataset', id: d.id, file }); onStarted(d); reload() } catch (e) { setErr((e as Error).message) }
  }
  const words = q.trim().toLowerCase().split(/\s+/).filter(Boolean)
  const match = (d: BenchDataset) => (only === 'all' || (only === 'ready' ? d.ready : d.task === only))
    && words.every(w => [d.id, d.title, d.group, d.note, d.more?.by ?? '', d.more?.classes_note ?? '', ...(d.more?.names ?? [])].some(x => x.toLowerCase().includes(w)))
  const del = async (d: BenchDataset) => {
    setConfirm(null)
    try { await api.benchdataDelete(d.id); reload() } catch (e) { setErr((e as Error).message) }
  }
  return (
    <>
      <p className="ds-where">Saved in <code>{data.root}</code>{data.free_gb != null && <> · <b>{gb(data.free_gb)}</b> free</>}. Downloaded sets also appear on the Train page.</p>
      {err && <p className="notice err">{err}</p>}
      <RoboflowSection onStarted={onRfStarted} onBench={r => onBenchRef(r)} onLook={onLook} />
      <OpenImagesSection jobs={jobs} live={live} onBench={r => onBenchRef(r)} onLook={onLook} />
      <WebSection openReq={webReq} onLook={onLook} onAutoLabel={onAutoLabel} />
      <div className="ds-filter" role="search">
        <input type="search" value={q} onChange={e => setQ(e.target.value)} placeholder="Find a dataset or a class (dog, drone, wheat …)" aria-label="Find a dataset" />
        <div className="ds-chips" role="group" aria-label="Show">
          {([['all', 'All'], ['detect', 'Boxes'], ['segment', 'Masks'], ['pose', 'Keypoints'], ['classify', 'Classes'], ['ready', 'Downloaded']] as const).map(([k, l]) => (
            <button key={k} className={only === k ? 'on' : ''} aria-pressed={only === k} onClick={() => setOnly(k)}>{l}
              <small>{data.datasets.filter(d => k === 'all' || (k === 'ready' ? d.ready : d.task === k)).length}</small></button>
          ))}
        </div>
      </div>
      {!data.datasets.some(match) && <p className="dim ds-none">No dataset matches{q ? <> “{q}”</> : null}. <button className="link" onClick={() => { setQ(''); setOnly('all') }}>Show all</button></p>}
      {data.groups.filter(g => data.datasets.some(d => d.group === g && match(d))).map(g => (
        <section key={g} className="ds-group">
          <h3>{g}</h3>
          <p className="ds-gnote">{GROUP_NOTE[g]}</p>
          <div className="ds-grid">
            {data.datasets.filter(d => d.group === g && match(d)).map(d => (
              <DatasetCard key={d.id} d={d} job={jobOf(d.id)} onGet={x => get(x)} onBench={onBench} onInfo={x => setInfo(x.id)} />
            ))}
          </div>
        </section>
      ))}
      {info && (() => {
        const d = data.datasets.find(x => x.id === info)
        return d ? <DatasetInfo d={d} job={jobOf(d.id)} onClose={() => setInfo(null)} onGet={x => { setInfo(null); get(x) }} onBench={x => { setInfo(null); onBench(x) }} onDelete={x => { setInfo(null); setConfirm(x) }} /> : null
      })()}
      {pick && (
        <FileBrowser fileExts=".tar" title={`${pick.title}: the archive you downloaded (ILSVRC2012_img_${pick.id === 'imagenet' ? 'train' : 'val'}.tar), or a folder with val/ and train/`}
          folderLabel="Use this folder" onPick={f => { const d = pick; setPick(null); get(d, f) }} onClose={() => setPick(null)} />
      )}
      {confirm && (
        <div className="modal-back" role="dialog" aria-modal="true" onClick={() => setConfirm(null)}>
          <div className="tr-confirm" onClick={e => e.stopPropagation()}>
            <h3>Delete {confirm.title}?</h3>
            <p>The folder <code>{confirm.folder}</code> is deleted from the disk. You can download it again later.</p>
            <div className="row"><span className="spacer" /><button className="ghost" onClick={() => setConfirm(null)}>Keep it</button><button className="danger" onClick={() => del(confirm)}>Delete</button></div>
          </div>
        </div>
      )}
    </>
  )
}


/* ---------------------------------------------------------------- Roboflow */
const RF_TASKS: { id: string; label: string; hint: string }[] = [
  { id: 'auto', label: 'Auto', hint: "the project's own type" },
  { id: 'detect', label: 'Detection', hint: 'boxes' },
  { id: 'segment', label: 'Segmentation', hint: 'outlines' },
  { id: 'classify', label: 'Classification', hint: 'one class per picture' },
]

function RoboflowSection({ onStarted, onBench, onLook }: { onStarted: (title: string, id: string) => void; onBench: (ref: string) => void; onLook: (ref?: string) => void }) {
  const [st, setSt] = useState<RoboflowState | null>(null)
  const [ref, setRef] = useState('')
  const [task, setTask] = useState('auto')
  const [version, setVersion] = useState('')
  const [key, setKey] = useState('')
  const [remember, setRemember] = useState(true)
  const [newKey, setNewKey] = useState(false)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [del, setDel] = useState<string | null>(null)
  const [open, setOpen] = useState(false)
  const [ask, setAsk] = useState<RoboflowMine | null>(null)
  const [askKey, setAskKey] = useState('')
  const [askRemember, setAskRemember] = useState(true)
  const [adding, setAdding] = useState(false)
  const [add, setAdd] = useState({ title: '', ref: '', version: '', task: 'auto' })
  const load = () => api.roboflow().then(setSt).catch(() => undefined)
  useEffect(() => { load(); const t = setInterval(load, 5000); return () => clearInterval(t) }, [])
  const hasKey = !!st?.key.saved && !newKey
  const startMine = async (m: RoboflowMine, key?: string, remember?: boolean) => {
    setErr(''); setBusy(true)
    try {
      const r = await api.job({ kind: 'roboflow', ref: `${m.workspace}/${m.project}${m.version ? `/${m.version}` : ''}`, task: m.task, key: key || undefined, remember: !!key && !!remember })
      onStarted(m.title, (r.result as { id?: string } | null)?.id ?? '')
      setAsk(null); setAskKey(''); load()
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  const saveAdd = async () => {
    setErr('')
    try { await api.roboflowMineAdd({ title: add.title, ref: add.ref, version: add.version || undefined, task: add.task }); setAdding(false); setAdd({ title: '', ref: '', version: '', task: 'auto' }); load() }
    catch (e) { setErr((e as Error).message) }
  }
  const go = async () => {
    setErr(''); setBusy(true)
    try {
      const r = await api.job({ kind: 'roboflow', ref, task, version: version || undefined, key: hasKey ? undefined : key, remember: !hasKey && remember })
      onStarted(r.title, (r.result as { id?: string } | null)?.id ?? '')
      setKey(''); setNewKey(false); load()
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  const ok = ref.trim().length > 3 && (hasKey || key.trim().length >= 6)
  const word = (t: string) => ({ detect: 'Detection', segment: 'Segmentation', classify: 'Classification' } as Record<string, string>)[t] ?? t
  return (
    <>
    <section className="ds-group rf-mine">
      <h3>Datasets created by me</h3>
      <p className="ds-gnote">Your own datasets on Roboflow. Download one with a click; add the others with “Add a dataset”.</p>
      {err && <p className="notice err">{err}</p>}
      <div className="ds-grid">
        {(st?.mine ?? []).map(m => {
          const t = TASK[(m.task === 'auto' ? 'detect' : m.task) as Task]
          return (
            <article key={m.id} className={`ds-card${m.ready ? ' ready' : ''}`} style={{ ['--tc' as string]: t.color }}>
              <header><h4>{m.title}</h4><span className="ds-task">{t.word}</span></header>
              <p className="ds-facts">{m.images ? <><b>{m.images.toLocaleString()}</b> pictures · </> : null}{m.workspace}/{m.project}{m.version ? ` · version ${m.version}` : ' · latest version'}</p>
              <p className="ds-note">{m.note || 'From Roboflow.'}</p>
              <footer>
                {m.ready ? (
                  <>
                    <span className="ds-ok"><Icon name="check" size={14} /> Ready</span>
                    <span className="spacer" />
                    <button className="primary sm" onClick={() => m.ref && onBench(m.ref)}>Benchmark</button>
                    <button className="ghost sm" onClick={() => onLook(m.ref ?? undefined)}>Look inside</button>
                  </>
                ) : (
                  <>
                    {m.user && <button className="ghost sm" onClick={async () => { try { await api.roboflowMineDelete(m.id); load() } catch (e) { setErr((e as Error).message) } }}>Remove</button>}
                    <span className="spacer" />
                    <button className="primary sm" disabled={busy} onClick={() => (st?.key.saved ? startMine(m) : setAsk(m))}>Download</button>
                  </>
                )}
              </footer>
            </article>
          )
        })}
        <button className="ds-card ds-add" onClick={() => setAdding(true)}><b>+ Add a dataset</b><span className="dim">Fire and smoke, or any other of yours: paste its Roboflow link once.</span></button>
      </div>
      {ask && (
        <div className="modal-back" role="dialog" aria-modal="true" onClick={() => setAsk(null)}>
          <div className="tr-confirm" onClick={e => e.stopPropagation()}>
            <h3>Roboflow API key</h3>
            <p>To download {ask.title}, Roboflow needs your API key (Roboflow: Settings, then API keys).</p>
            <label className="rf-ask">API key
              <input type="password" autoFocus value={askKey} onChange={e => setAskKey(e.target.value)} placeholder="paste your Roboflow API key" autoComplete="off" spellCheck={false} />
            </label>
            <label className="rf-check"><input type="checkbox" checked={askRemember} onChange={e => setAskRemember(e.target.checked)} /> Keep the key on this computer (readable only by you)</label>
            <div className="row"><span className="spacer" /><button className="ghost" onClick={() => setAsk(null)}>Cancel</button>
              <button className="primary" disabled={askKey.trim().length < 6 || busy} onClick={() => startMine(ask, askKey, askRemember)}>Download</button></div>
          </div>
        </div>
      )}
      {adding && (
        <div className="modal-back" role="dialog" aria-modal="true" onClick={() => setAdding(false)}>
          <div className="tr-confirm rf-addbox" onClick={e => e.stopPropagation()}>
            <h3>Add a dataset to the list</h3>
            <label>Name<input value={add.title} onChange={e => setAdd({ ...add, title: e.target.value })} placeholder="Fire and smoke" /></label>
            <label>Roboflow link, or workspace/project<input value={add.ref} onChange={e => setAdd({ ...add, ref: e.target.value })} placeholder="https://universe.roboflow.com/workspace/project/2" spellCheck={false} /></label>
            <label>Version <small className="dim">(blank: the one in the link, else the latest)</small><input value={add.version} onChange={e => setAdd({ ...add, version: e.target.value.replace(/\D/g, '') })} inputMode="numeric" /></label>
            <fieldset className="rf-types"><legend>What to train</legend>
              {RF_TASKS.map(t => (
                <label key={t.id} className={add.task === t.id ? 'on' : ''}>
                  <input type="radio" name="rf-add-task" checked={add.task === t.id} onChange={() => setAdd({ ...add, task: t.id })} /><b>{t.label}</b> <small>{t.hint}</small>
                </label>
              ))}
            </fieldset>
            {err && <p className="notice err">{err}</p>}
            <div className="row"><span className="spacer" /><button className="ghost" onClick={() => setAdding(false)}>Cancel</button>
              <button className="primary" disabled={add.ref.trim().length < 4} onClick={saveAdd}>Add to the list</button></div>
          </div>
        </div>
      )}
    </section>
    <section className="ds-group rf">
      <button className="rf-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
        <Icon name="chevron" size={16} />
        <h3>Roboflow</h3>
        <span className="dim">{open ? 'Hide' : `Any dataset from Roboflow Universe or your account${st?.items.length ? ` · ${st.items.length} downloaded` : ''}`}</span>
      </button>
      {open && <>
      <p className="ds-gnote">Any dataset from Roboflow Universe, or one of your own projects. You need a Roboflow account and its API key (Roboflow: Settings, then API keys).</p>
      <div className="rf-form">
        <label className="rf-wide">Link, or workspace/project
          <input value={ref} onChange={e => setRef(e.target.value)} placeholder="https://universe.roboflow.com/workspace/project/3" spellCheck={false} />
        </label>
        <label>Version <small className="dim">(blank: the one in the link, else the latest)</small>
          <input value={version} onChange={e => setVersion(e.target.value.replace(/\D/g, ''))} placeholder="latest" inputMode="numeric" />
        </label>
        <fieldset className="rf-wide rf-types">
          <legend>What to train</legend>
          {RF_TASKS.map(t => (
            <label key={t.id} className={task === t.id ? 'on' : ''}>
              <input type="radio" name="rf-task" checked={task === t.id} onChange={() => setTask(t.id)} />
              <b>{t.label}</b> <small>{t.hint}</small>
            </label>
          ))}
        </fieldset>
        <div className="rf-wide rf-key">
          {hasKey ? (
            <p className="dim">API key saved on this computer (ends …{st?.key.hint}).{' '}
              <button className="link" onClick={() => setNewKey(true)}>Use another key</button>{' · '}
              <button className="link" onClick={async () => { await api.roboflowForgetKey(); load() }}>Forget it</button></p>
          ) : (
            <>
              <label>API key
                <input type="password" value={key} onChange={e => setKey(e.target.value)} placeholder="paste your Roboflow API key" autoComplete="off" spellCheck={false} />
              </label>
              <label className="rf-check"><input type="checkbox" checked={remember} onChange={e => setRemember(e.target.checked)} /> Keep the key on this computer (in your AllYolo folder, readable only by you)</label>
            </>
          )}
        </div>
      </div>
      {err && <p className="notice err">{err}</p>}
      <div className="rf-go"><button className="primary" disabled={!ok || busy} onClick={go}>{busy ? 'Starting…' : 'Download from Roboflow'}</button>
        <span className="dim">Saved in <code>{st?.root ?? '…'}</code></span></div>
      {!!st?.items.length && (
        <div className="rf-list">
          {st.items.map(it => (
            <article key={it.folder} className="rf-item">
              <div>
                <b>{it.title} <span className="dim">v{it.version}</span></b>
                <span className="ds-task">{word(it.task)}</span>
                <p className="dim">{it.images.toLocaleString()} pictures · {it.workspace}/{it.project}</p>
                <code className="rf-path">{it.folder}</code>
              </div>
              <div className="rf-act">
                <button className="secondary sm" onClick={() => onLook(it.ref)}>Look inside</button>
                {it.task !== 'classify' || true ? <button className="primary sm" onClick={() => onBench(it.ref)}>Benchmark</button> : null}
                <button className="ghost sm" onClick={() => setDel(it.folder)}>Delete</button>
              </div>
            </article>
          ))}
        </div>
      )}
      {del && (
        <div className="modal-back" role="dialog" aria-modal="true" onClick={() => setDel(null)}>
          <div className="tr-confirm" onClick={e => e.stopPropagation()}>
            <h3>Delete this dataset?</h3>
            <p>The folder <code>{del}</code> is deleted from the disk. You can download it again from Roboflow.</p>
            <div className="row"><span className="spacer" /><button className="ghost" onClick={() => setDel(null)}>Keep it</button>
              <button className="danger" onClick={async () => { const n = del.split('/').pop() ?? ''; setDel(null); try { await api.roboflowDelete(n); load() } catch (e) { setErr((e as Error).message) } }}>Delete</button></div>
          </div>
        </div>
      )}
      </>}
    </section>
    </>
  )
}

/* ---------------------------------------------------------------- Benchmark */
interface BForm { data: string; models: string[]; device: string; split: string; ownSize: boolean; imgsz: number; batch: number }

function ModelPicker({ families, task, value, onChange }: { families: Family[]; task: Task; value: string[]; onChange: (v: string[]) => void }) {
  const fams = families.filter(f => (f.task ?? 'detect') === task && !f.planned && f.backend !== 'darknet' && f.backend !== 'transformers')
  const set = new Set(value)
  const toggle = (m: string) => onChange(set.has(m) ? value.filter(x => x !== m) : [...value, m])
  const groups = [...new Set(fams.map(f => f.group ?? 'Other'))]
  if (!fams.length) return <p className="dim">No model of this kind.</p>
  return (
    <div className="ds-picker">
      {groups.map(g => (
        <div key={g} className="ds-pg">
          <h5>{g}</h5>
          {fams.filter(f => (f.group ?? 'Other') === g).map(f => {
            const all = f.models.every(m => set.has(m))
            return (
              <div key={f.family} className="ds-pf">
                <button type="button" className={`ds-fam${all ? ' on' : ''}`} title={all ? 'Remove every size' : 'Add every size'}
                  onClick={() => onChange(all ? value.filter(m => !f.models.includes(m)) : [...new Set([...value, ...f.models])])}>
                  {f.title}{!f.ready && <i className="mm-dot" title="Not installed yet" />}
                </button>
                <span className="ds-chips">
                  {f.models.map(m => {
                    const pub = f.stats?.[m]?.[task === 'classify' ? 'top1' : task === 'segment' ? 'mask' : task === 'pose' ? 'pose' : 'map']
                    return (
                      <button key={m} type="button" className={set.has(m) ? 'on' : ''} aria-pressed={set.has(m)} onClick={() => toggle(m)}
                        title={pub != null ? `published: ${pub}` : undefined}>{m}</button>
                    )
                  })}
                </span>
              </div>
            )
          })}
        </div>
      ))}
    </div>
  )
}

const MAIN = (r: ModelBenchRow, task: Task) => task === 'classify' ? r.metrics?.top1 : task === 'segment' ? r.mask?.mAP50_95 : task === 'pose' ? r.pose?.mAP50_95 : r.metrics?.mAP50_95
type SortKey = 'main' | 'pub' | 'diff' | 'speed' | 'params' | 'model'

function Results({ id, onClose, onDelete }: { id: string; onClose: () => void; onDelete: (id: string) => void }) {
  const [s, setS] = useState<BenchSummary | null>(null)
  const [sort, setSort] = useState<{ k: SortKey; up: boolean }>({ k: 'main', up: false })
  useEffect(() => {
    let dead = false
    const load = () => api.benchmark(id).then(x => !dead && setS(x)).catch(() => undefined)
    load()
    const t = setInterval(() => { if (s?.state !== 'done') load() }, 3000)
    return () => { dead = true; clearInterval(t) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, s?.state])
  const rows = useMemo(() => {
    if (!s) return []
    const val = (r: ModelBenchRow): number | string => {
      const m = MAIN(r, s.task)
      const pub = r.published != null ? (r.published / 100) : null
      switch (sort.k) {
        case 'model': return r.model
        case 'pub': return pub ?? -1
        case 'diff': return s.comparable !== false && m != null && pub != null ? m - pub : -9
        case 'speed': return r.speed_ms?.inference ?? 1e9
        case 'params': return r.params ?? r.params_measured ?? 1e9
        default: return m ?? -1
      }
    }
    return [...s.rows].sort((a, b) => {
      const x = val(a), y = val(b)
      const c = typeof x === 'string' ? x.localeCompare(String(y)) : (x as number) - (y as number)
      return sort.up ? c : -c
    })
  }, [s, sort])
  if (!s) return <p className="dim">Loading…</p>
  const t = TASK[s.task]
  const best = Math.max(0, ...s.rows.map(r => MAIN(r, s.task) ?? 0))
  const th = (k: SortKey, label: string, hint?: string) => (
    <th className={sort.k === k ? 'on' : ''} title={hint} onClick={() => setSort(o => ({ k, up: o.k === k ? !o.up : k === 'model' || k === 'speed' || k === 'params' }))}>
      {label}{sort.k === k ? (sort.up ? ' ↑' : ' ↓') : ''}
    </th>
  )
  const csv = () => {
    const head = ['model', 'family', 'status', t.metric, 'published', 'mAP50 or top-5', 'precision', 'recall', 'ms per picture', 'params M', 'image size']
    const lines = s.rows.map(r => [r.model, r.title ?? r.family ?? '', r.status, MAIN(r, s.task) ?? '', r.published ?? '',
      (s.task === 'classify' ? r.metrics?.top5 : (s.task === 'segment' ? r.mask : s.task === 'pose' ? r.pose : r.metrics)?.mAP50) ?? '',
      r.metrics?.precision ?? '', r.metrics?.recall ?? '', r.speed_ms?.inference ?? '', r.params ?? r.params_measured ?? '', r.imgsz ?? ''].join(','))
    const blob = new Blob([[head.join(','), ...lines].join('\n')], { type: 'text/csv' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `${s.id}.csv`
    a.click()
  }
  // COCO128 is 128 pictures of train2017: the models were trained on them, so the scores say nothing about the published ones
  const trainedOn = /coco128/i.test(`${s.dataset} ${s.data}`)
  // the published figures are COCO val2017 / ImageNet val ones: on another set they are shown, not compared
  const comparable = (s.comparable ?? true) && !trainedOn
  return (
    <section className="ds-res">
      <header>
        <div>
          <h3>{s.dataset} <span className="dim">· {s.split} · {s.rows.length} of {s.models.length} models</span>
            <span className="tr-dot" data-s={s.state === 'done' ? 'ok' : s.state === 'running' ? 'run' : 'off'}>{s.state === 'done' ? 'finished' : s.state}</span></h3>
          <p className="dim">{s.created}{s.device ? ` · device ${s.device}` : ''} · {s.own_size !== false ? 'each model at the size its numbers were published for' : `every model at ${s.imgsz ?? 'the default'} px`}</p>
        </div>
        <span className="spacer" />
        <button className="secondary sm" onClick={csv} disabled={!s.rows.length}>Download CSV</button>
        {s.state !== 'running' && <button className="ghost sm" onClick={() => onDelete(s.id)}>Delete</button>}
        <button className="ghost sm" onClick={onClose}>Close</button>
      </header>
      {s.classes?.note && <p className={`notice${s.classes.mode === 'different' ? '' : ' info'} ds-cls-note`}>{s.classes.note}</p>}
      <div className="tr-table-wrap">
        <table className="ds-table">
          <thead>
            <tr>
              {th('model', 'Model')}
              {th('main', `Measured ${t.metric}`, 'Measured here, on this dataset')}
              {th('pub', 'Published', s.task === 'classify' ? 'ImageNet-1k top-1 the authors report' : 'COCO val2017 figure the authors report')}
              {th('diff', 'Difference', 'Measured minus published, in points. Only meaningful on the dataset the figure was published for')}
              <th>{s.task === 'classify' ? 'Top-5' : 'mAP50'}</th>
              {s.task !== 'classify' && <><th>Precision</th><th>Recall</th></>}
              {th('speed', 'ms / picture', 'Model time per picture, as the backend measured it')}
              {th('params', 'Params M')}
              <th>px</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(r => {
              const m = MAIN(r, s.task)
              const pub = r.published != null ? r.published / 100 : null
              const diff = comparable && m != null && pub != null ? (m - pub) * 100 : null
              const sec = s.task === 'classify' ? r.metrics?.top5 : (s.task === 'segment' ? r.mask : s.task === 'pose' ? r.pose : r.metrics)?.mAP50
              return r.status === 'ok' ? (
                <tr key={r.model} className={m != null && m === best ? 'best' : ''}>
                  <td><b>{r.model}</b><span className="dim"> {r.title}</span></td>
                  <td className="ds-main"><Bar v={m != null && best ? m / best : 0} tone={t.color} /><b>{pct(m)}</b></td>
                  <td className={comparable ? '' : 'dim'} title={comparable ? undefined : 'Measured by the authors on another dataset'}>{pub != null ? (pub * 100).toFixed(1) : '–'}</td>
                  <td className={diff == null ? 'dim' : diff >= -0.5 ? 'ds-up' : 'ds-down'}>{diff == null ? '–' : `${diff >= 0 ? '+' : ''}${diff.toFixed(1)}`}</td>
                  <td>{pct(sec)}</td>
                  {s.task !== 'classify' && <><td>{pct(r.metrics?.precision)}</td><td>{pct(r.metrics?.recall)}</td></>}
                  <td>{r.speed_ms?.inference != null ? r.speed_ms.inference.toFixed(1) : '–'}</td>
                  <td>{r.params ?? r.params_measured ?? '–'}</td>
                  <td className="dim">{r.imgsz ?? ''}</td>
                </tr>
              ) : (
                <tr key={r.model} className="ds-failed">
                  <td><b>{r.model}</b></td>
                  <td colSpan={s.task === 'classify' ? 7 : 9}><span className="ds-err">Failed:</span> <code>{(r.error ?? '').split('\n').slice(-1)[0].slice(0, 220)}</code></td>
                </tr>
              )
            })}
            {s.state === 'running' && s.rows.length < s.models.length && (
              <tr className="ds-wait"><td colSpan={10}>Measuring {s.models[s.rows.length]} ({s.rows.length + 1} of {s.models.length})…</td></tr>
            )}
          </tbody>
        </table>
      </div>
      {trainedOn && <p className="ds-fine" style={{ color: 'var(--warn, #f0b429)' }}>These pictures are part of COCO train2017, so every model has seen them in training: the scores are too high and are not compared with the published ones. Use COCO val2017 (Download page) for a fair comparison; this small set is for a quick check and for speed.</p>}
      <p className="dim ds-fine">Values in %. Published figures: COCO val2017 / ImageNet-1k val, from the authors (model_stats.yaml); the difference is
        shown only on that same dataset{comparable ? '' : ', so not here'}. {/voc/i.test(`${s.dataset} ${s.data}`) ? 'Pascal VOC papers report mAP50. ' : ''}Speed is the model alone, at the batch size of the validation.</p>
    </section>
  )
}

function BenchmarkTab({ families, info, preset, jobs, live, onUseDataset }: { families: Family[]; info: ServerInfo | null; preset: string | null; jobs: JobItem[]; live: Record<string, InstallInfo>; onUseDataset: () => void }) {
  const [sets, setSets] = useState<TrainDataset[]>([])
  const [form, setForm] = useState<BForm>(() => ({ data: '', models: [], device: info?.gpus?.length ? '0' : 'cpu', split: 'val', ownSize: true, imgsz: 640, batch: 0 }))
  const [list, setList] = useState<BenchListItem[]>([])
  const [open, setOpen] = useState<string | null>(null)
  const [err, setErr] = useState('')
  const [warn, setWarn] = useState<string[]>([])
  const loadList = () => api.benchmarks().then(setList).catch(() => undefined)
  useEffect(() => { api.train.datasets().then(x => setSets(x.filter(d => !d.error))).catch(() => undefined); loadList() }, [])
  useEffect(() => { if (preset) setForm(f => ({ ...f, data: preset, models: [] })) }, [preset])
  const running = jobs.find(j => j.kind === 'benchmark' && j.state === 'running')
  useEffect(() => { const t = setInterval(loadList, 4000); return () => clearInterval(t) }, [])
  const ds = sets.find(s => s.ref === form.data)
  const task: Task = (ds?.task as Task) ?? 'detect'
  const upd = (k: Partial<BForm>) => setForm(f => ({ ...f, ...k }))
  const start = async () => {
    setErr(''); setWarn([])
    try {
      const r = await api.job({ kind: 'benchmark', data: form.data, models: form.models, device: form.device, split: form.split,
        same_size: !form.ownSize, imgsz: form.ownSize ? undefined : form.imgsz, batch: form.batch || undefined })
      setWarn(r.warnings ?? [])
      if (r.result && 'bench' in r.result) setOpen(String((r.result as { bench: string }).bench))
      loadList()
    } catch (e) { setErr((e as Error).message) }
  }
  const remove = async (id: string) => { await api.benchmarksDelete([id]); setOpen(null); loadList() }
  const bench = benchOf(running, live)
  const bsets = sets.filter(s => (s as TrainDataset & { benchmark?: boolean }).benchmark)
  const own = sets.filter(s => !(s as TrainDataset & { benchmark?: boolean }).benchmark && !s.example)
  return (
    <div className="ds-bench">
      <aside className="ds-form">
        <h3>New benchmark</h3>
        <label className="ds-lbl">Dataset</label>
        <select value={form.data} onChange={e => upd({ data: e.target.value, models: [] })}>
          <option value="">Choose a dataset…</option>
          {bsets.length > 0 && <optgroup label="Benchmark datasets">{bsets.map(s => <option key={s.ref} value={s.ref}>{s.title} ({TASK[s.task as Task]?.word})</option>)}</optgroup>}
          {own.length > 0 && <optgroup label="Your datasets">{own.map(s => <option key={s.ref} value={s.ref}>{s.title} ({TASK[s.task as Task]?.word})</option>)}</optgroup>}
        </select>
        {!bsets.length && <p className="dim ds-hint">No benchmark dataset yet. <button className="link" onClick={onUseDataset}>Download one</button> (COCO val2017 is the usual start).</p>}
        {form.data && (
          <>
            <label className="ds-lbl">Models <span className="dim">({form.models.length} chosen; a family name adds every size)</span></label>
            <ModelPicker families={families} task={task} value={form.models} onChange={m => upd({ models: m })} />
            <div className="ds-row">
              <div><label className="ds-lbl">Device</label>
                <select value={form.device} onChange={e => upd({ device: e.target.value })}>
                  {(info?.gpus ?? []).map(g => <option key={g.index} value={String(g.index)}>GPU {g.index} · {g.name}</option>)}
                  <option value="cpu">CPU</option>
                </select></div>
              <div><label className="ds-lbl">Split</label>
                <select value={form.split} onChange={e => upd({ split: e.target.value })}>{['val', 'test', 'train'].map(x => <option key={x}>{x}</option>)}</select></div>
            </div>
            {task !== 'classify' && (
              <label className="ds-check"><input type="checkbox" checked={form.ownSize} onChange={e => upd({ ownSize: e.target.checked })} />
                Each model at the size its numbers were published for (640 for most YOLOs, 1280 for the P6 ones, 800 for R-CNN)</label>
            )}
            {task !== 'classify' && !form.ownSize && (
              <div className="ds-row"><div><label className="ds-lbl">Image size, every model</label>
                <select value={form.imgsz} onChange={e => upd({ imgsz: Number(e.target.value) })}>{[320, 416, 512, 640, 800, 960, 1024, 1280].map(v => <option key={v}>{v}</option>)}</select></div></div>
            )}
            {err && <p className="notice err">{err}</p>}
            {warn.map(w => <p key={w} className="notice">{w}</p>)}
            <button className="primary" disabled={!form.models.length || !!running} onClick={start}>
              {running ? 'A benchmark is running…' : `Measure ${form.models.length || ''} model${form.models.length === 1 ? '' : 's'}`}
            </button>
            <p className="dim ds-hint">Each model is validated in turn ({TASK[task].metric}, speed), as <code>allyolo val</code> does; every one
              keeps its own run under Saved runs on the Inference page. COCO val2017 takes about 1–3 minutes per model on a GPU.</p>
          </>
        )}
      </aside>
      <div className="ds-out">
        {running && bench && (
          <div className="ds-running">
            <b>{running.title}</b>
            <div className="ds-track"><i style={{ width: `${Math.round((bench.progress ?? 0) * 100)}%` }} /></div>
            <small>{bench.detail}</small>
            {open !== running.result?.bench && <button className="link" onClick={() => setOpen(running.result?.bench ?? null)}>Show the table</button>}
          </div>
        )}
        {open ? <Results id={open} onClose={() => setOpen(null)} onDelete={remove} /> : (
          <>
            <h3 className="ds-h3">Benchmarks</h3>
            {list.length === 0 ? <p className="dim">None yet. Choose a dataset and some models on the left.</p> : (
              <ul className="ds-list">
                {list.map(b => (
                  <li key={b.id}>
                    <button onClick={() => setOpen(b.id)}>
                      <span className="tr-dot" data-s={b.state === 'done' ? 'ok' : b.state === 'running' ? 'run' : 'off'} />
                      <b>{b.dataset}</b><span className="ds-task" style={{ ['--tc' as string]: TASK[b.task]?.color }}>{TASK[b.task]?.word}</span>
                      <span className="dim">{b.ok} of {b.models.length} models · {b.created}</span>
                      <span className="ds-ml">{b.models.slice(0, 6).join(', ')}{b.models.length > 6 ? ` +${b.models.length - 6}` : ''}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
      </div>
    </div>
  )
}

function benchOf(j: JobItem | undefined, live: Record<string, InstallInfo>) {
  if (!j) return null
  const s = live[j.id]?.steps?.[0]
  return s ? { progress: s.progress, detail: s.detail } : { progress: 0, detail: 'Starting…' }
}

function DownloadPopup({ watch, data, jobs, live, onClose, onLook, onBench }: {
  watch: { id: string; title: string; rf?: boolean }; data: BenchData | null; jobs: JobItem[]; live: Record<string, InstallInfo>
  onClose: () => void; onLook: () => void; onBench: (d: BenchDataset) => void
}) {
  const d = data?.datasets.find(x => x.id === watch.id)
  const job = [...jobs].reverse().find(x => x.kind === (watch.rf ? 'roboflow' : 'dataset') && x.result?.id === watch.id)
  const [rf, setRf] = useState<RoboflowState | null>(null)
  useEffect(() => { if (watch.rf) api.roboflow().then(setRf).catch(() => undefined) }, [watch.rf, job?.state])
  const rfItem = watch.rf ? (rf?.items ?? []).find(i => `rf:${i.workspace}/${i.project}` === watch.id) : undefined
  const info = job ? live[job.id] : undefined
  const state = job?.state ?? 'running'          // the job shows up in the list a moment after the click
  const [last, setLast] = useState<InstallInfo | null>(null)
  useEffect(() => { if (info) setLast(info) }, [info])
  useEffect(() => { // the final state (error text, seconds) is read once the job has ended
    if (job && job.state !== 'running') api.installGet(job.id).then(setLast).catch(() => undefined)
  }, [job?.state])
  const step = (info ?? last)?.steps?.find(x => x.state === 'active') ?? (info ?? last)?.steps?.[0]
  const frac = state === 'done' ? 1 : step?.progress ?? 0
  // the reason: the last plain line the job printed (the error of the job itself only says the command stopped)
  const lines = (last?.log ?? []).filter(l => l.trim() && !l.startsWith('@@') && !l.startsWith('$'))
  const why = (lines[lines.length - 1] ?? last?.error ?? 'The download stopped.').split('\n')[0]
  const ready = state === 'done' && (!!d || !!rfItem)
  const folder = d?.folder ?? rfItem?.folder
  const pics = d?.info?.images ?? rfItem?.images
  const secs = last?.seconds
  const took = secs ? (secs >= 90 ? `${Math.round(secs / 60)} min` : `${Math.round(secs)} s`) : ''
  const cancel = async () => { if (job) { await api.installCancel(job.id).catch(() => undefined); onClose() } }
  return (
    <div className="modal-back" role="dialog" aria-modal="true" onClick={onClose}>
      <div className="tr-confirm ds-done" onClick={e => e.stopPropagation()}>
        <h3>{state === 'running' ? `Downloading ${watch.title}` : state === 'done' ? `${watch.title} is downloaded` : `${watch.title} could not be downloaded`}</h3>
        {state === 'running' && (
          <>
            <div className="ds-track big"><i style={{ width: `${Math.round(frac * 100)}%` }} /></div>
            <p className="ds-pdetail">{step?.detail || step?.title || 'Starting…'}</p>
            {d ? <p className="dim">{d.images} pictures, about {gb(d.gb)}. Saved in:</p> : <p className="dim">Saved in:</p>}
            {(d || watch.rf) && <code className="ds-path">{d?.folder ?? rf?.root ?? ''}</code>}
            <p className="dim">You can close this: the download goes on in the background and the card shows its progress. A popup opens again when it ends.</p>
          </>
        )}
        {state === 'done' && (
          <>
            <p>{pics ? `${pics.toLocaleString()} pictures` : 'Ready'}{took ? `, took ${took}` : ''}. It is in:</p>
            {folder && <code className="ds-path">{folder}</code>}
          </>
        )}
        {state !== 'running' && state !== 'done' && <p>{why} {watch.rf ? 'Fix it and press Download again.' : 'Press Download again to resume where it stopped.'}</p>}
        <div className="row">
          {state === 'running' && <button className="ghost" onClick={cancel}>Stop download</button>}
          <span className="spacer" />
          <button className="ghost" onClick={onClose}>{state === 'running' ? 'Hide' : 'Close'}</button>
          {ready && <button className="secondary" onClick={onLook}>Look inside</button>}
          {ready && d && <button onClick={() => onBench(d)}>Benchmark models on it</button>}
        </div>
      </div>
    </div>
  )
}

export function Datasets({ active, families, info, onTrain, webReq, onAutoLabel }: { active: boolean; families: Family[]; info: ServerInfo | null; onTrain?: () => void; webReq?: number; onAutoLabel?: (ref: string, classes: string[], words?: Record<string, string>) => void }) {
  const [tab, setTab] = useState<'mine' | 'download' | 'bench'>('mine')
  useEffect(() => { if (webReq) setTab('download') }, [webReq])        // Auto-label sends people to "Pictures from the web"
  const [data, setData] = useState<BenchData | null>(null)
  const [preset, setPreset] = useState<string | null>(null)
  const [pick, setPick] = useState<{ ref: string; n: number } | undefined>()
  const look = (ref?: string) => { if (ref) setPick(p => ({ ref, n: (p?.n ?? 0) + 1 })); setTab('mine') }
  const { jobs, live } = useJobs(active)
  const load = () => api.benchdata().then(setData).catch(() => undefined)
  const prevRunning = useRef(0)
  const prevState = useRef<Record<string, string>>({})
  const [watch, setWatch] = useState<{ id: string; title: string; rf?: boolean } | null>(null)
  useEffect(() => { if (active) load() }, [active])
  // a download that ends while no popup is open opens one
  useEffect(() => {
    const seen = prevState.current
    for (const j of jobs) {
      if (j.kind !== 'dataset' && j.kind !== 'roboflow') continue
      const was = seen[j.id]
      seen[j.id] = j.state
      if (was === 'running' && j.state !== 'running' && j.state !== 'cancelled') setWatch(w => w ?? { id: j.result?.id ?? '', title: j.title, rf: j.kind === 'roboflow' })
    }
  }, [jobs])
  // refresh the cards when a download finishes
  useEffect(() => {
    const n = jobs.filter(j => j.kind === 'dataset' && j.state === 'running').length
    if (n < prevRunning.current) load()
    prevRunning.current = n
  }, [jobs])
  return (
    <main className="ds">
      <header className="ds-head">
        <div>
          <h1>Datasets</h1>
          <p>{tab === 'mine' ? 'What is in your datasets, their pictures with the labels, what is wrong with them, and cleaned or regrouped copies.'
            : tab === 'download' ? 'The datasets the published numbers come from: download them, then measure your models on them.'
              : 'Several models on one dataset, side by side with the numbers their authors published.'}</p>
        </div>
        <div className="ds-tabs" role="tablist">
          <button role="tab" aria-selected={tab === 'mine'} className={tab === 'mine' ? 'on' : ''} onClick={() => setTab('mine')}><Icon name="data" size={15} /> My datasets</button>
          <button role="tab" aria-selected={tab === 'download'} className={tab === 'download' ? 'on' : ''} onClick={() => setTab('download')}><Icon name="download" size={15} /> Download</button>
          <button role="tab" aria-selected={tab === 'bench'} className={tab === 'bench' ? 'on' : ''} onClick={() => setTab('bench')}><Icon name="kdet" size={15} /> Benchmark</button>
        </div>
      </header>
      {tab === 'mine' && <MyDatasets active={active && tab === 'mine'} onBenchmark={r => { setPreset(r); setTab('bench') }} onTrain={() => onTrain?.()}
        pick={pick} onAutoLabel={onAutoLabel} />}
      {tab === 'download'
        ? <DownloadTab data={data} jobs={jobs} live={live} reload={load} onBench={d => { setPreset(d.ref); setTab('bench') }} onStarted={d => setWatch({ id: d.id, title: d.title })}
          onRfStarted={(title, id) => setWatch({ id, title, rf: true })} onBenchRef={r => { setPreset(r); setTab('bench') }} onLook={look}
          webReq={webReq} onAutoLabel={(ref, classes, words) => onAutoLabel?.(ref, classes, words)} />
        : tab === 'bench' && <BenchmarkTab families={families} info={info} preset={preset} jobs={jobs} live={live} onUseDataset={() => setTab('download')} />}
      {watch && <DownloadPopup watch={watch} data={data} jobs={jobs} live={live} onClose={() => setWatch(null)}
        onLook={() => { setWatch(null); setTab('mine') }}
        onBench={d => { setWatch(null); setPreset(d.ref); setTab('bench') }} />}
    </main>
  )
}
