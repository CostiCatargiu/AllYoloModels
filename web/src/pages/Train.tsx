import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { LineChart } from '../components/Charts'
import { FileBrowser } from '../components/FileBrowser'
import { LogView } from '../components/LogView'
import { ModelMenu } from '../components/ModelMenu'
import { Field, Icon, Section } from '../components/ui'
import { loadForm, saveForm } from '../display'
import { niceLeft, parseTrainLog, type Stat } from '../trainlog'
import type { Family, InstallInfo, ServerInfo, Task, TrainDataset, TrainDetail, TrainFile, TrainHeadline, TrainImportItem, TrainRun, WeightFile } from '../types'

const WORD: Record<Task, string> = { detect: 'boxes', segment: 'masks', pose: 'keypoints', classify: 'classes' }

interface TrainForm { model: string; start: string; data: string; epochs: number; imgsz: number; batch: number; device: string; holdout: number }
const DEFAULT: TrainForm = { model: 'yolo11n', start: '', data: '', epochs: 1, imgsz: 640, batch: 16, device: '0', holdout: 10 }

const fmt = (v: number | null | undefined, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? '–' : v.toFixed(d))
function when(s: string | null) {
  if (!s) return ''
  const d = new Date(s.replace(' ', 'T'))
  return isNaN(+d) ? s : d.toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}
const dur = (s: number | null) => (s == null ? '' : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`)
const quality = (h: TrainHeadline) => h.top1 ?? h.mask_mAP50_95 ?? h.pose_mAP50_95 ?? h.mAP50_95
const qualityTag = (h: TrainHeadline) => (h.top1 != null ? 'top-1' : h.mask_mAP50_95 != null ? 'masks' : h.pose_mAP50_95 != null ? 'pose' : '')

/* ---------------------------------------------------------------- a training that is running (or just ended) on the server */
function Stats({ title, items, empty, bars }: { title: string; items: Stat[]; empty: string; bars?: boolean }) {
  return (
    <section className="tj-group">
      <h4>{title}</h4>
      {items.length ? (
        <dl>
          {items.map(s => (
            <div key={s.key} title={s.hint || undefined} className={/mAP50-95$|^Top-1/.test(s.label) ? 'main' : ''}>
              <dt>{s.label}{s.hint && <i aria-hidden>?</i>}</dt>
              <dd>{s.value}</dd>
              {bars && Number(s.value) >= 0 && Number(s.value) <= 1 && <span className="tj-meter"><i style={{ width: `${Number(s.value) * 100}%` }} /></span>}
            </div>
          ))}
        </dl>
      ) : <p className="dim">{empty}</p>}
    </section>
  )
}

function JobCard({ id, onEnd }: { id: string; onEnd: (tag: string | null) => void }) {
  const [info, setInfo] = useState<InstallInfo | null>(null)
  const log = useRef<string[]>([])
  const cursor = useRef(0)
  const ended = useRef(false)
  useEffect(() => {
    let dead = false
    const tick = async () => {
      try {
        const d = await api.installGet(id, cursor.current)
        if (dead) return
        cursor.current = d.log_n
        log.current = [...log.current, ...d.log].slice(-6000)
        setInfo(d)
        if (d.state !== 'running' && !ended.current) { ended.current = true; onEnd(((d.result ?? {}) as { tag?: string }).tag ?? null) }
      } catch { /* the server may be busy; the next poll tries again */ }
    }
    tick()
    const t = window.setInterval(() => { if (!ended.current) tick() }, 1500)
    return () => { dead = true; window.clearInterval(t) }
  }, [id, onEnd])
  const asked = info ? Number(info.title.match(/, (\d+) epochs?$/)?.[1] ?? 0) || null : null
  const live = useMemo(() => parseTrainLog(log.current, asked), [info?.log_n, asked])   // eslint-disable-line react-hooks/exhaustive-deps
  if (!info) return null
  const running = info.state === 'running'
  const failed = info.state === 'error'
  const res = (info.result ?? {}) as { model?: string; data?: string; tag?: string }
  const state = running ? 'run' : info.state === 'done' ? 'ok' : 'err'
  const word = running ? 'Training' : info.state === 'done' ? 'Finished' : info.state === 'cancelled' ? 'Stopped' : 'Failed'
  const pct = running ? live.progress : info.state === 'done' ? 1 : live.progress
  const warns = log.current.filter(l => l.includes('[allyolo] WARNING')).slice(0, 3)
  return (
    <article className={`tj ${state}`} aria-live="polite" id={`job-${res.tag ?? id}`}>
      <header className="tj-head">
        <div className="tj-title">
          <b>{res.model ?? info.title}</b>{res.data && <span> on {String(res.data).split('/').slice(-2).join('/').replace(/\.ya?ml$/, '')}</span>}
        </div>
        <span className="tr-dot" data-s={state}>{word}</span>
        <span className="tj-time">{dur(info.seconds)}</span>
        <span className="spacer" />
        {running && <button className="secondary sm" onClick={async () => setInfo(await api.installCancel(id).catch(() => info))}>Stop</button>}
      </header>
      <div className="tj-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct * 100)}><i style={{ width: `${Math.round(pct * 100)}%` }} /></div>
      <p className="tj-sub">
        {live.epoch ? <>Epoch <b>{live.epoch}</b> of {live.epochs ?? '?'}</> : running ? 'Preparing the dataset and the model…' : null}
        {live.batch && live.batches ? <> · batch {live.batch.toLocaleString()} of {live.batches.toLocaleString()}</> : null}
        {running && live.rate ? <> · {live.rate}</> : null}
        {running && live.left ? <> · about {niceLeft(live.left)} left in this epoch</> : null}
        {!running && info.state === 'done' ? <> · {Math.round(pct * 100)} %</> : null}
      </p>
      {(live.train.length > 0 || live.val.length > 0) && (
        <div className="tj-stats">
          <Stats title={running ? 'Current batch' : 'Last batch'} items={live.train} empty="Waiting for the first batch…" />
          <Stats title={live.valEpoch ? `Validation after epoch ${live.valEpoch}` : 'Validation'} items={live.val} empty="Measured at the end of each epoch." />
        </div>
      )}
      {warns.map((w, i) => <p key={i} className="notice">{w.replace(/^.*\[allyolo\] WARNING:\s*/, '')}</p>)}
      {info.error && <pre className="boot-error">{info.error}</pre>}
      <details open={failed}>
        <summary>Output <span className="dim">({live.lines.length} lines; progress updates folded into one line per epoch)</span></summary>
        <LogView lines={live.lines} version={info.log_n} maxHeight={320} />
      </details>
    </article>
  )
}

/* ---------------------------------------------------------------- the files a training wrote */
const size = (n: number) => (n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(0)} KB` : `${(n / 1048576).toFixed(1)} MB`)

function parseCsv(text: string) {
  const rows = text.split(/\r?\n/).filter(l => l.trim()).slice(0, 400).map(l => l.split(',').map(c => c.trim()))
  return { head: rows[0] ?? [], body: rows.slice(1) }
}

function FileView({ id, f, onClose }: { id: string; f: TrainFile; onClose: () => void }) {
  const [text, setText] = useState<string | null>(null)
  useEffect(() => {
    if (f.kind === 'csv' || f.kind === 'text') fetch(api.train.fileUrl(id, f.path)).then(r => r.text()).then(setText).catch(() => setText('Could not read this file.'))
  }, [id, f])
  const csv = f.kind === 'csv' && text != null ? parseCsv(text) : null
  return (
    <div className="tf-view">
      <div className="tf-view-head">
        <b>{f.path}</b><span className="dim">{size(f.size)}</span><span className="spacer" />
        <a className="secondary sm btn-link" href={api.train.fileUrl(id, f.path, true)}>Download</a>
        <button className="ghost sm" onClick={onClose}>Close</button>
      </div>
      {text == null && <p className="dim">Loading…</p>}
      {csv && (
        <div className="tr-table-wrap">
          <table className="tr-table">
            <thead><tr>{csv.head.map((h, i) => <th key={i}>{h}</th>)}</tr></thead>
            <tbody>{csv.body.map((r, i) => <tr key={i}>{r.map((c, k) => <td key={k}>{/^-?\d*\.\d{5,}$/.test(c) ? Number(c).toFixed(5) : c}</td>)}</tr>)}</tbody>
          </table>
        </div>
      )}
      {f.kind === 'text' && text != null && <pre className="tf-text">{text.slice(0, 200000)}</pre>}
    </div>
  )
}

function Lightbox({ id, images, at, onAt, onClose }: { id: string; images: TrainFile[]; at: number; onAt: (i: number) => void; onClose: () => void }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
      if (e.key === 'ArrowRight') onAt((at + 1) % images.length)
      if (e.key === 'ArrowLeft') onAt((at - 1 + images.length) % images.length)
    }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [at, images.length, onAt, onClose])
  const f = images[at]
  return (
    <div className="tf-lightbox" role="dialog" aria-label={f.name} onClick={onClose}>
      <figure onClick={e => e.stopPropagation()}>
        <img src={api.train.fileUrl(id, f.path)} alt={f.name} />
        <figcaption>
          <button className="ghost sm" onClick={() => onAt((at - 1 + images.length) % images.length)} aria-label="Previous picture">‹</button>
          <span><b>{f.name}</b> <span className="dim">{at + 1} / {images.length} · {f.path}</span></span>
          <button className="ghost sm" onClick={() => onAt((at + 1) % images.length)} aria-label="Next picture">›</button>
          <span className="spacer" />
          <a className="secondary sm btn-link" href={api.train.fileUrl(id, f.path, true)}>Download</a>
          <button className="ghost sm" onClick={onClose}>Close</button>
        </figcaption>
      </figure>
    </div>
  )
}

const ORDER = ['results.png', 'confusion_matrix_normalized.png', 'confusion_matrix.png', 'BoxPR_curve.png', 'MaskPR_curve.png', 'PosePR_curve.png', 'BoxF1_curve.png', 'labels.jpg']
function Files({ id, model, onUse }: { id: string; model: string; onUse: (model: string, path: string) => void }) {
  const [files, setFiles] = useState<TrainFile[] | null>(null)
  const [open, setOpen] = useState<TrainFile | null>(null)
  const [img, setImg] = useState<number | null>(null)
  useEffect(() => { api.train.files(id).then(setFiles).catch(() => setFiles([])) }, [id])
  if (!files) return <p className="dim">Loading…</p>
  if (!files.length) return <p className="dim">No files yet.</p>
  const rank = (f: TrainFile) => { const i = ORDER.indexOf(f.name); return i < 0 ? 100 + (f.name.includes('batch') ? 50 : 0) : i }
  const images = files.filter(f => f.kind === 'image').sort((a, b) => rank(a) - rank(b) || a.path.localeCompare(b.path))
  const tables = files.filter(f => f.kind === 'csv')
  const weights = files.filter(f => f.kind === 'weights')
  const texts = files.filter(f => f.kind === 'text' || f.kind === 'other' || f.kind === 'video')
  return (
    <div className="tf">
      {open && <FileView id={id} f={open} onClose={() => setOpen(null)} />}
      {images.length > 0 && (
        <section>
          <h4>Charts and pictures <span className="dim">{images.length}</span></h4>
          <div className="tf-grid">
            {images.map((f, i) => (
              <button key={f.path} className="tf-thumb" onClick={() => setImg(i)} title={f.path}>
                <img src={api.train.fileUrl(id, f.path)} alt="" loading="lazy" />
                <span>{f.name.replace(/\.(png|jpe?g|webp|svg)$/i, '').replace(/_/g, ' ')}</span>
              </button>
            ))}
          </div>
        </section>
      )}
      <div className="tf-cols">
        {tables.length > 0 && (
          <section>
            <h4>Tables</h4>
            {tables.map(f => <FileRow key={f.path} id={id} f={f} onOpen={() => setOpen(f)} />)}
          </section>
        )}
        {weights.length > 0 && (
          <section>
            <h4>Weights</h4>
            {weights.map(f => (
              <FileRow key={f.path} id={id} f={f} extra={f.name.endsWith('.pt') ? <button className="ghost sm" onClick={() => onUse(model, f.path)}>Open in Inference</button> : undefined} />
            ))}
          </section>
        )}
        {texts.length > 0 && (
          <section>
            <h4>Settings and logs</h4>
            {texts.map(f => <FileRow key={f.path} id={id} f={f} onOpen={f.kind === 'text' ? () => setOpen(f) : undefined} />)}
          </section>
        )}
      </div>
      {img !== null && <Lightbox id={id} images={images} at={img} onAt={setImg} onClose={() => setImg(null)} />}
    </div>
  )
}

function FileRow({ id, f, onOpen, extra }: { id: string; f: TrainFile; onOpen?: () => void; extra?: React.ReactNode }) {
  return (
    <div className="tf-row">
      {onOpen ? <button className="link" onClick={onOpen} title={f.path}>{f.kind === 'weights' ? f.name : f.path}</button> : <span title={f.path}>{f.kind === 'weights' ? f.name : f.path}</span>}
      <span className="dim">{size(f.size)}</span>
      <span className="spacer" />
      {extra}
      <a className="ghost sm btn-link" href={api.train.fileUrl(id, f.path, true)} aria-label={`Download ${f.name}`}>Download</a>
    </div>
  )
}

/* a number with a faint bar behind it, so a column reads as a trend */
function Cell({ v, max, strong }: { v: number; max: number; strong?: boolean }) {
  if (v === undefined || Number.isNaN(v)) return <>–</>
  return <span className={`tr-cell ${strong ? 'strong' : ''}`}><i style={{ width: `${Math.min(100, (v / max) * 100)}%` }} /><span>{fmt(v)}</span></span>
}

/* ---------------------------------------------------------------- one training: results, files, output */
function DetailHead({ d, bestAt, onUse, onClose, onDelete, tab, setTab }: { d: TrainDetail; bestAt: number; onUse: (model: string, path: string) => void; onClose: () => void; onDelete: (r: TrainRun) => void; tab: string; setTab: (t: 'results' | 'files' | 'output') => void }) {
  return (
    <>
      <header>
        <div>
          <h3>{d.imported && d.title ? <>{d.title} <span className="dim">· {d.model}</span></> : d.model} <span className="dim">on {d.dataset ?? '–'}</span>{d.imported && <em className="tr-tag">imported</em>} <span className="tr-dot" data-s={d.status === 'ok' ? 'ok' : d.status === 'running' ? 'run' : d.status === 'error' ? 'err' : 'off'}>{d.status === 'ok' ? 'finished' : d.status}</span></h3>
          <div className="tr-chips">
            <span>{when(d.created)}</span>
            <span><b>{d.done}</b> / {d.epochs ?? '?'} epochs</span>
            <span><b>{d.imgsz}</b> px</span>
            <span>batch <b>{d.batch}</b></span>
            {d.seconds ? <span><b>{dur(d.seconds)}</b></span> : null}
            {bestAt >= 0 && <span>best at epoch <b>{bestAt + 1}</b></span>}
          </div>
          {d.imported && <p className="tr-from">Imported from <code>{d.imported}</code>. The files stay there: AllYolo keeps a copy of the results and links to the weights.</p>}
        </div>
        <span className="spacer" />
        {d.best && d.family && <button className="primary sm" onClick={() => onUse(d.model, d.best!)}>Open in Inference</button>}
        {d.status !== 'running' && <button className="ghost sm tr-del" onClick={() => onDelete(d)} title="Delete this training">Delete</button>}
        <button className="ghost sm" onClick={onClose}>Close</button>
      </header>
      <div className="tr-tabs" role="tablist">
        {(['results', 'files', 'output'] as const).map(t => (
          <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? 'on' : ''} onClick={() => setTab(t)}>
            {t === 'results' ? 'Results' : t === 'files' ? 'Files' : 'Output'}
          </button>
        ))}
      </div>
    </>
  )
}

/** A classifier's training: top-1 / top-5 accuracy and the training and validation loss per epoch. */
function ClsDetail({ d, tab, setTab, log, top1, top5, tl, vl, onUse, onClose, onDelete }: { d: TrainDetail; tab: string; setTab: (t: 'results' | 'files' | 'output') => void; log: string[]; top1: number[]; top5: number[]; tl: number[]; vl: number[]; onUse: (model: string, path: string) => void; onClose: () => void; onDelete: (r: TrainRun) => void }) {
  const fit = top1.map((v, i) => (v + (top5[i] ?? v)) / 2)
  const bestAt = fit.length ? fit.reduce((bi, v, i, a) => (v > (a[bi] ?? -1) ? i : bi), 0) : -1
  const best: Stat[] = d.metrics ? [
    { key: 't1', label: 'Top-1 accuracy', value: fmt(d.metrics.top1), hint: 'Share of pictures whose most likely class is the right one: the main score' },
    { key: 't5', label: 'Top-5 accuracy', value: fmt(d.metrics.top5), hint: 'Share of pictures whose right class is among the 5 most likely' },
  ] : []
  return (
    <section className="tr-detail">
      <DetailHead d={d} bestAt={bestAt} onUse={onUse} onClose={onClose} onDelete={onDelete} tab={tab} setTab={setTab} />
      {tab === 'results' && (
        <>
          {d.error && <pre className="boot-error">{d.error}</pre>}
          {best.length > 0 && <div className="tj-stats one"><Stats title="Best validation" items={best} empty="" bars /></div>}
          {d.rows.length > 1 && (
            <div className="tr-charts">
              <LineChart title="Accuracy" window={Math.max(2, d.epochs ?? d.rows.length)} min={0} max={1} digits={3}
                series={[{ name: 'top-1', color: '#2447E8', values: top1 }, { name: 'top-5', color: '#7C8CF8', values: top5 }]} />
              <LineChart title="Loss" window={Math.max(2, d.epochs ?? d.rows.length)} min={0} digits={3}
                series={[{ name: 'training', color: '#2447E8', values: tl }, ...(vl.length ? [{ name: 'validation', color: '#B3541E', values: vl }] : [])]} />
            </div>
          )}
          {d.rows.length > 0 ? (
            <div className="tr-table-wrap">
              <table className="tr-table">
                <thead><tr><th>Epoch</th><th title="Cross-entropy on the training pictures">Training loss</th>{vl.length > 0 && <th>Validation loss</th>}<th title="The main score">Top-1</th><th>Top-5</th></tr></thead>
                <tbody>
                  {d.rows.map((_, i) => (
                    <tr key={i} className={i === bestAt ? 'best' : ''}>
                      <td>{i + 1}{i === bestAt && <em className="tr-tag">best</em>}</td><td>{fmt(tl[i])}</td>{vl.length > 0 && <td>{fmt(vl[i])}</td>}
                      <td><Cell v={top1[i]} max={1} strong /></td><td><Cell v={top5[i]} max={1} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <p className="dim">No epoch has finished yet.</p>}
          <p className="dim tr-path">Folder: <code>{d.path}</code></p>
        </>
      )}
      {tab === 'files' && <Files id={d.id} model={d.model} onUse={(m, rel) => onUse(m, `${d.path}/${rel}`)} />}
      {tab === 'output' && (log.length ? <LogView lines={log} maxHeight={460} /> : <p className="dim">No output yet.</p>)}
    </section>
  )
}

function RunDetail({ id, onUse, onClose, onDelete }: { id: string; onUse: (model: string, path: string) => void; onClose: () => void; onDelete: (r: TrainRun) => void }) {
  const [d, setD] = useState<TrainDetail | null>(null)
  const [err, setErr] = useState('')
  const [tab, setTab] = useState<'results' | 'files' | 'output'>('results')
  useEffect(() => {
    let dead = false
    const load = () => api.train.run(id).then(x => { if (!dead) { setD(x); setErr('') } }).catch(e => !dead && setErr((e as Error).message))
    load()
    const t = window.setInterval(() => { if (d?.status === 'running' || !d) load() }, 4000)
    return () => { dead = true; window.clearInterval(t) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, d?.status])
  useEffect(() => { setTab('results') }, [id])
  if (err) return <p className="error">{err}</p>
  if (!d) return <p className="dim">Loading…</p>
  const col = (re: RegExp) => { const k = Object.keys(d.rows[0] ?? {}).find(c => re.test(c)); return k ? d.rows.map(r => r[k] ?? NaN) : [] }
  const box = col(/mAP50-95\(B\)$|mAP_0\.5:0\.95$/)
  const mask = col(/mAP50-95\(M\)$/)
  const pose = col(/mAP50-95\(P\)$/)
  const loss = col(/^train\/box_loss$/)
  const cls = col(/^train\/cls_loss$/)
  const map50 = col(/mAP50\(B\)$|mAP_0\.5$/)
  const log = parseTrainLog(d.log, d.epochs)
  const top1 = col(/accuracy_top1$/)
  if (top1.length) return <ClsDetail d={d} tab={tab} setTab={setTab} log={log.lines} top1={top1} top5={col(/accuracy_top5$/)} tl={col(/^train\/loss$/)} vl={col(/^val\/loss$/)} onUse={onUse} onClose={onClose} onDelete={onDelete} />
  const main = mask.length ? mask : pose.length ? pose : box
  const bestAt = main.length ? main.reduce((bi, v, i, a) => (v > (a[bi] ?? -1) ? i : bi), 0) : -1
  const top = Math.max(0.05, ...[...box, ...map50, ...mask, ...pose].filter(v => !Number.isNaN(v)))
  const yMax = Math.min(1, Math.ceil(top * 1.15 * 20) / 20)
  const best: Stat[] = d.metrics ? [
    { key: 'p', label: 'Precision', value: fmt(d.metrics.precision), hint: 'Of the boxes it found, the share that are right' },
    { key: 'r', label: 'Recall', value: fmt(d.metrics.recall), hint: 'Of the labelled objects, the share it found' },
    { key: 'm50', label: 'mAP50', value: fmt(d.metrics.mAP50), hint: 'Average precision with a 50 % overlap rule' },
    { key: 'm', label: 'mAP50-95', value: fmt(d.metrics.mAP50_95), hint: 'Average precision over overlap rules 50–95 %: the main score' },
  ] : []
  return (
    <section className="tr-detail">
      <DetailHead d={d} bestAt={bestAt} onUse={onUse} onClose={onClose} onDelete={onDelete} tab={tab} setTab={setTab} />
      {tab === 'results' && (
        <>
          {d.error && <pre className="boot-error">{d.error}</pre>}
          {best.length > 0 && <div className="tj-stats one"><Stats title="Best validation" items={best} empty="" bars /></div>}
          {d.rows.length > 1 && (
            <div className="tr-charts">
              <LineChart title="Accuracy" window={Math.max(2, d.epochs ?? d.rows.length)} min={0} max={yMax} digits={3}
                series={[{ name: 'mAP50', color: '#7C8CF8', values: map50 }, { name: 'mAP50-95', color: '#2447E8', values: box }, ...(mask.length ? [{ name: 'masks', color: '#1A9334', values: mask }] : []), ...(pose.length ? [{ name: 'keypoints', color: '#B3541E', values: pose }] : [])]} />
              <LineChart title="Training loss" window={Math.max(2, d.epochs ?? d.rows.length)} min={0} digits={3}
                series={[{ name: 'box', color: '#2447E8', values: loss }, { name: 'class', color: '#B3541E', values: cls }]} />
            </div>
          )}
          {d.rows.length > 0 ? (
            <div className="tr-table-wrap">
              <table className="tr-table">
                <thead><tr><th>Epoch</th><th title="How far the predicted boxes are from the labelled ones">Box loss</th><th title="How wrong the predicted classes are">Class loss</th><th>mAP50</th><th title="The main score">mAP50-95</th>{mask.length > 0 && <th>Masks mAP50-95</th>}{pose.length > 0 && <th>Keypoints mAP50-95</th>}</tr></thead>
                <tbody>
                  {d.rows.map((_, i) => (
                    <tr key={i} className={i === bestAt ? 'best' : ''}>
                      <td>{i + 1}{i === bestAt && <em className="tr-tag">best</em>}</td><td>{fmt(loss[i])}</td><td>{fmt(cls[i])}</td>
                      <td><Cell v={map50[i]} max={yMax} /></td><td><Cell v={box[i]} max={yMax} strong /></td>
                      {mask.length > 0 && <td><Cell v={mask[i]} max={yMax} /></td>}{pose.length > 0 && <td><Cell v={pose[i]} max={yMax} /></td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <p className="dim">No epoch has finished yet.</p>}
          <p className="dim tr-path">Folder: <code>{d.path}</code></p>
        </>
      )}
      {tab === 'files' && <Files id={id} model={d.model} onUse={(m, rel) => onUse(m, `${d.path}/${rel}`)} />}
      {tab === 'output' && (log.lines.length ? <LogView lines={log.lines} maxHeight={460} /> : <p className="dim">No output yet.</p>)}
    </section>
  )
}

/* ---------------------------------------------------------------- deleting trainings */
function ConfirmDelete({ runs, onCancel, onDone }: { runs: TrainRun[]; onCancel: () => void; onDone: (deleted: string[], note: string) => void }) {
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const n = runs.length
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape' && !busy) onCancel() }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [busy, onCancel])
  const go = async () => {
    setBusy(true); setErr('')
    try {
      const r = await api.train.remove(runs.map(x => x.id))
      onDone(r.deleted, r.skipped.length ? `${r.skipped.length} not deleted: ${r.skipped.map(x => x.reason).join('; ')}` : '')
    } catch (e) { setErr((e as Error).message); setBusy(false) }
  }
  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label="Delete trainings" onMouseDown={e => e.target === e.currentTarget && !busy && onCancel()}>
      <div className="sheet tr-confirm">
        <header><h2>Delete {n === 1 ? 'this training' : `${n} trainings`}?</h2></header>
        <div className="tr-confirm-body">
          {runs.some(r => !r.imported) && <p>{runs.every(r => !r.imported) ? 'Their' : 'The trainings made here have their'} folders in runs/train removed for good: weights, results, charts and logs.</p>}
          {runs.some(r => r.imported) && <p>{runs.every(r => r.imported) ? 'Imported, so only' : 'For the imported ones, only'} AllYolo’s copy of the results is removed: the .pt files and the folders they came from stay where they are.</p>}
          <ul>
            {runs.slice(0, 8).map(r => <li key={r.id}><b>{r.title ?? r.model}</b> on {r.dataset ?? '–'} <span className="dim">· {when(r.created)} · {r.status === 'ok' ? 'finished' : r.status}</span></li>)}
            {n > 8 && <li className="dim">and {n - 8} more</li>}
          </ul>
          {err && <p className="error" role="alert">{err}</p>}
        </div>
        <footer className="tr-confirm-foot">
          <button className="ghost" onClick={onCancel} disabled={busy}>Cancel</button>
          <button className="danger" onClick={go} disabled={busy} autoFocus>{busy ? 'Deleting…' : n === 1 ? 'Delete training' : `Delete ${n} trainings`}</button>
        </footer>
      </div>
    </div>
  )
}

/* ---------------------------------------------------------------- importing trainings made elsewhere */
const kb = (n: number) => (n > 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.round(n / 1e6)} MB`)
const pct = (v?: number) => (v == null ? '' : `${(v * 100).toFixed(1)}`)

function ImportDialog({ families, onCancel, onDone }: { families: Family[]; onCancel: () => void; onDone: (ids: string[], note: string) => void }) {
  const [path, setPath] = useState(() => { try { return localStorage.getItem('ay.train.importdir') ?? '' } catch { return '' } })
  const [browse, setBrowse] = useState(false)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [items, setItems] = useState<(TrainImportItem & { on: boolean; title: string; pick: string })[] | null>(null)
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape' && !busy && !browse) onCancel() }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [busy, browse, onCancel])
  const look = async (p: string) => {
    const v = p.trim()
    if (!v) return
    setPath(v); setBusy(true); setErr(''); setItems(null)
    try {
      const r = await api.train.importLook(v)
      try { localStorage.setItem('ay.train.importdir', r.path) } catch { /* */ }
      setItems(r.items.map(x => ({ ...x, on: !x.already, title: x.name, pick: x.model ?? '' })))
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  const set = (i: number, v: Partial<{ on: boolean; title: string; pick: string }>) => setItems(xs => xs && xs.map((x, k) => (k === i ? { ...x, ...v } : x)))
  const chosen = (items ?? []).filter(x => x.on)
  const go = async () => {
    setBusy(true); setErr('')
    try {
      const r = await api.train.importRuns(chosen.map(x => ({ weights: x.weights, folder: x.folder, model: x.pick, title: x.title })))
      onDone(r.imported, r.skipped.length ? `${r.skipped.length} not imported: ${r.skipped.map(x => `${x.weights.split('/').pop()} (${x.reason})`).join('; ')}` : '')
    } catch (e) { setErr((e as Error).message); setBusy(false) }
  }
  const fams = families.filter(f => f.backend !== 'darknet' && f.backend !== 'transformers' && f.models.length)
  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label="Import trained models" onMouseDown={e => e.target === e.currentTarget && !busy && onCancel()}>
      <div className="sheet tr-import">
        <header><h2>Import trained models</h2><button className="ghost sm" onClick={onCancel} disabled={busy}>Close</button></header>
        <div className="tr-import-body">
          <p className="dim">A model trained outside AllYolo, to look at its numbers and charts here, open it in Inference or fine-tune it. Choose a <b>.pt</b> file, the
            folder a training wrote (with <code>weights/</code>, <code>results.csv</code>, <code>args.yaml</code>), or a folder of several of them. Nothing is copied or changed: the weights stay where they are.</p>
          <div className="tr-import-path">
            <input value={path} onChange={e => setPath(e.target.value)} placeholder="/home/…/TrainedWeights or …/weights/best.pt" aria-label="File or folder"
              onKeyDown={e => { if (e.key === 'Enter') look(path) }} />
            <button className="secondary" onClick={() => setBrowse(true)} disabled={busy}><Icon name="folder" size={14} /> Browse…</button>
            <button className="primary" onClick={() => look(path)} disabled={busy || !path.trim()}>{busy && !items ? 'Reading…' : 'Look'}</button>
          </div>
          {err && <p className="error" role="alert">{err}</p>}
          {items && (
            <>
              <p className="tr-sub">{items.length === 1 ? 'Found one model.' : `Found ${items.length} models.`} Check the architecture: it is guessed from the training settings or the file name, and Open in Inference needs it.</p>
              <ul className="tr-import-list">
                {items.map((x, i) => (
                  <li key={x.weights} className={x.on ? 'on' : ''}>
                    <label className="tr-import-ck"><input type="checkbox" checked={x.on} disabled={!!x.already} onChange={e => set(i, { on: e.target.checked })} aria-label={`Import ${x.name}`} /></label>
                    <div className="tr-import-main">
                      <div className="tr-import-row">
                        <input className="tr-import-title" value={x.title} onChange={e => set(i, { title: e.target.value })} aria-label="Name in the list" disabled={!x.on} />
                        <select value={x.pick} onChange={e => set(i, { pick: e.target.value })} aria-label="Architecture" disabled={!x.on}>
                          <option value="">Not in AllYolo’s list{x.arch ? ` (${x.arch.split('/').pop()})` : ''}</option>
                          {fams.map(f => <optgroup key={f.family} label={f.title}>{f.models.map(m => <option key={m} value={m}>{m}</option>)}</optgroup>)}
                        </select>
                      </div>
                      <p className="tr-import-facts">
                        <code title={x.weights}>{x.weights.split('/').slice(-3).join('/')}</code> · {kb(x.size)}
                        {x.task ? ` · ${WORD[x.task as Task] ?? x.task}` : ''}{x.names.length ? ` · ${x.names.length} class${x.names.length === 1 ? '' : 'es'} (${x.names.slice(0, 4).join(', ')}${x.names.length > 4 ? ', …' : ''})` : ''}
                        {x.dataset ? ` · trained on ${x.dataset}` : ''}{x.epochs ? ` · ${x.done ?? '?'} / ${x.epochs} epochs` : ''}{x.imgsz ? ` · ${x.imgsz} px` : ''}{x.date ? ` · ${x.date.slice(0, 10)}` : ''}
                      </p>
                      <p className="tr-import-facts">
                        {x.metrics.mAP50_95 != null && <span>mAP50-95 <b>{pct(x.metrics.mAP50_95)}</b> · mAP50 <b>{pct(x.metrics.mAP50)}</b> · P <b>{pct(x.metrics.precision)}</b> · R <b>{pct(x.metrics.recall)}</b> · </span>}
                        {x.metrics.top1 != null && <span>top-1 <b>{pct(x.metrics.top1)}</b> · </span>}
                        {x.table ? `epoch table from ${x.table}` : 'no epoch table'}{x.plots ? ` · ${x.plots} charts` : ''}
                        {x.note && <span className="tr-import-note"> · {x.note}</span>}
                        {x.already && <span className="tr-import-note"> · imported already</span>}
                      </p>
                    </div>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
        <footer className="tr-confirm-foot">
          <button className="ghost" onClick={onCancel} disabled={busy}>Cancel</button>
          <button className="primary" onClick={go} disabled={busy || !chosen.length}>{busy && items ? 'Importing…' : chosen.length > 1 ? `Import ${chosen.length} models` : 'Import'}</button>
        </footer>
      </div>
      {browse && <FileBrowser start={path || undefined} fileExts=".pt" title="A .pt file, a training folder, or a folder of them" folderLabel="Use this folder"
        onPick={f => { setBrowse(false); look(f) }} onClose={() => setBrowse(false)} />}
    </div>
  )
}

/* ---------------------------------------------------------------- the page */
export function Train(p: { active: boolean; families: Family[]; weights: WeightFile[]; info: ServerInfo | null; onUse: (model: string, path: string) => void; onInstall: (family: string, model: string) => void }) {
  const [form, setForm] = useState<TrainForm>(() => loadForm('train', { ...DEFAULT, device: p.info?.gpus?.length ? '0' : 'cpu' }))
  const upd = (k: Partial<TrainForm>) => setForm(f => { const n = { ...f, ...k }; saveForm('train', n); return n })
  const [sets, setSets] = useState<TrainDataset[]>([])
  const [runs, setRuns] = useState<TrainRun[]>([])
  const [jobs, setJobs] = useState<string[]>([])
  const [open, setOpen] = useState<string | null>(null)
  const [browse, setBrowse] = useState(false)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const dismissed = useRef(new Set<string>())

  const refresh = useCallback(() => {
    api.train.runs().then(setRuns).catch(() => undefined)
    api.installs().then(list => setJobs(js => {
      const live = list.filter(j => j.kind === 'train' && j.state === 'running' && !dismissed.current.has(j.id)).map(j => j.id)
      return [...new Set([...js, ...live])]
    })).catch(() => undefined)
  }, [])
  useEffect(() => {
    if (!p.active) return
    api.train.datasets().then(setSets).catch(e => setErr((e as Error).message))
    refresh()
    const t = window.setInterval(refresh, 5000)
    return () => window.clearInterval(t)
  }, [p.active, refresh])

  const family = p.families.find(f => f.models.includes(form.model))
  const mtask: Task = (family?.task ?? 'detect') as Task
  // classifiers work at about 224 px, detectors at 640: the image size follows the kind of model
  const pickModel = (m: string) => {
    const f = p.families.find(x => x.models.includes(m))
    const was = (family?.task ?? 'detect') === 'classify'
    const now = (f?.task ?? 'detect') === 'classify'
    const size = now ? (f?.stats?.[m]?.size ?? f?.imgsz ?? 224) : was ? 640 : form.imgsz
    upd({ model: m, start: '', imgsz: size, ...(was !== now && form.data && sets.find(s => s.ref === form.data)?.task !== (f?.task ?? 'detect') ? { data: '' } : {}) })
  }
  const ds = sets.find(s => s.ref === form.data)
  const custom = form.data && !ds
  const mine = p.weights.filter(w => w.kind === 'trained' && (!w.model || w.model === form.model))
  const gpus = p.info?.gpus ?? []
  const cantTrain = family && (family.backend === 'darknet' ? 'The original Darknet models cannot be trained here. Use YOLOv3u or a newer family.' : family.backend === 'transformers' ? 'The Hugging Face detection transformers run on the Inference page; AllYolo does not train them.' : null)
  const mismatch = ds && ds.task !== mtask
    ? `${form.model} draws ${WORD[mtask]}, and this dataset has ${WORD[ds.task]}. Pick a ${WORD[ds.task]} model or a ${WORD[mtask]} dataset.`
    : null
  const noVal = !!ds && !ds.example && !ds.error && !(ds.splits.val > 0)
  const [useHold, setUseHold] = useState(true)
  const hold = form.holdout ?? 10
  const examples = sets.filter(s => s.example && s.task === mtask)
  const own = sets.filter(s => !s.example)

  const start = async () => {
    setBusy(true); setErr('')
    try {
      const j = await api.job({ kind: 'train', model: form.model, data: form.data, epochs: form.epochs, imgsz: form.imgsz, batch: form.batch, device: form.device,
        weights: form.start || undefined, holdout: noVal && useHold ? hold / 100 : undefined })
      setJobs(js => [j.id, ...js.filter(x => x !== j.id)])
      window.setTimeout(refresh, 1500)
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  // a training that ends hands over to its details (results, files, output): one place per training, never two logs
  const finished = (jid: string, tag: string | null) => {
    dismissed.current.add(jid)
    setJobs(js => js.filter(x => x !== jid))
    api.train.runs().then(rs => { setRuns(rs); const r = tag ? rs.find(x => x.tag === tag) : null; if (r) setOpen(r.id) }).catch(() => undefined)
  }
  const [jobTags, setJobTags] = useState<Record<string, string>>({})
  useEffect(() => {
    let dead = false
    Promise.all(jobs.map(j => api.installGet(j, 1e9).then(d => [j, ((d.result ?? {}) as { tag?: string }).tag ?? ''] as const).catch(() => [j, ''] as const)))
      .then(xs => { if (!dead) setJobTags(Object.fromEntries(xs)) })
    return () => { dead = true }
  }, [jobs])
  const pick = (r: TrainRun) => {
    if (r.status === 'running' && r.tag && Object.values(jobTags).includes(r.tag)) {
      document.getElementById(`job-${r.tag}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
      setOpen(null)
      return
    }
    setOpen(open === r.id ? null : r.id)
  }
  const [sel, setSel] = useState<Set<string>>(new Set())
  const [show, setShow] = useState<'all' | 'ok' | 'error'>('all')
  const [del, setDel] = useState<TrainRun[] | null>(null)
  const [importing, setImporting] = useState(false)
  const [note, setNote] = useState('')
  const imported = (ids: string[], msg: string) => {
    setImporting(false)
    setNote(`${ids.length ? `${ids.length} model${ids.length === 1 ? '' : 's'} imported.` : 'Nothing imported.'}${msg ? ' ' + msg : ''}`)
    window.setTimeout(() => setNote(''), 9000)
    refresh()
    if (ids.length === 1) setOpen(ids[0])
  }
  const toggle = (rid: string) => setSel(x => { const n = new Set(x); if (n.has(rid)) n.delete(rid); else n.add(rid); return n })
  const deleted = (ids: string[], msg: string) => {
    setDel(null)
    setSel(x => new Set([...x].filter(i => !ids.includes(i))))
    if (open && ids.includes(open)) setOpen(null)
    setRuns(rs => rs.filter(r => !ids.includes(r.id)))
    setNote(`${ids.length} training${ids.length === 1 ? '' : 's'} deleted.${msg ? ' ' + msg : ''}`)
    window.setTimeout(() => setNote(''), 6000)
    refresh()
  }
  const [making, setMaking] = useState(false)
  const [made, setMade] = useState('')
  const makeMini = async () => {
    if (!ds) return
    setMaking(true); setErr(''); setMade('')
    try {
      const m = await api.train.mini(ds.ref, 200)
      setSets(await api.train.datasets())
      upd({ data: m.ref })
      setMade(`${m.title}: ${m.train} training and ${m.val} validation pictures, picked from ${ds.title}. Nothing was copied: the lists point to the original files.`)
    } catch (e) { setErr((e as Error).message) } finally { setMaking(false) }
  }
  const pickExample = (t: Task) => { const e = examples.find(x => x.task === t); if (e) upd({ data: e.ref }) }

  const failed = (r: TrainRun) => r.status === 'error' || r.status === 'stopped'
  const sorted = useMemo(() => runs.filter(r => show === 'all' || (show === 'ok' ? r.status === 'ok' : failed(r))), [runs, show])
  const selectable = sorted.filter(r => r.status !== 'running')
  const allOn = selectable.length > 0 && selectable.every(r => sel.has(r.id))
  return (
    <div className="session train">
      <aside className="rail">
        <Section title="Model" icon="model">
          <Field label="Architecture">
            <ModelMenu families={p.families.filter(f => f.backend !== 'darknet' && f.backend !== 'transformers')} value={form.model} onChange={pickModel} />
          </Field>
          {family && !family.ready && !family.planned && (
            <p className="notice">{family.title} is not installed yet. <button className="link" onClick={() => p.onInstall(family.family, form.model)}>Install it</button></p>
          )}
          {cantTrain && <p className="notice">{cantTrain}</p>}
          <Field label="Start from">
            <select value={form.start} onChange={e => upd({ start: e.target.value })}>
              <option value="">{family?.family === 'fast-rcnn' ? 'ImageNet VGG16, as in the paper' : mtask === 'classify' ? 'Official ImageNet weights' : family?.backend === 'torchvision' ? 'Official COCO weights (torchvision)' : 'Official pretrained weights'}</option>
              <option value="scratch">From scratch (random weights)</option>
              {mine.length > 0 && <optgroup label="My trained models (fine-tune)">{mine.map(w => <option key={w.path} value={w.path}>{w.label}</option>)}</optgroup>}
            </select>
          </Field>
          {family?.family === 'fast-rcnn' && (
            <p className="tr-hint">Fast R-CNN looks only at the regions Selective Search proposes (up to 2000 per picture). The first
              epoch computes them, about a second per picture on the CPU, and keeps them for later epochs and trainings.</p>
          )}
        </Section>
        <Section title="Dataset" icon="folder">
          <div className="tr-sets" role="radiogroup" aria-label="Dataset">
            {own.map(s => (
              <button key={s.ref} role="radio" aria-checked={form.data === s.ref} className={`tr-set ${form.data === s.ref ? 'on' : ''}`} onClick={() => upd({ data: s.ref })} disabled={!!s.error} title={s.source ?? s.error}>
                <b>{s.title}{s.mini && <em className="tr-tag">small version</em>}</b>
                <span>{s.error ? 'cannot be read' : `${WORD[s.task]} · ${s.nc} classes · ${(s.splits.train ?? 0).toLocaleString()} train / ${(s.splits.val ?? 0).toLocaleString()} val`}</span>
              </button>
            ))}
            {custom && (
              <button role="radio" aria-checked className="tr-set on" onClick={() => setBrowse(true)}><b>{form.data.split('/').slice(-2).join('/')}</b><span>{mtask === 'classify' ? 'dataset folder chosen by hand' : 'data.yaml chosen by hand'}</span></button>
            )}
            <button className="link tr-other" onClick={() => setBrowse(true)}><Icon name="folder" size={14} /> {mtask === 'classify' ? 'A dataset folder…' : 'Another data.yaml…'}</button>
            {mtask === 'classify' && <p className="tr-hint">A classification dataset is a folder with train/ and val/ (or test/), one sub-folder of pictures per class, as Ultralytics uses.</p>}
            {ds && !ds.example && !ds.mini && !ds.error && (ds.splits.train ?? 0) > 250 && (
              <button className="link tr-other" onClick={makeMini} disabled={making} title="A quick-check dataset: 200 pictures picked from this one. Nothing is copied.">
                {making ? 'Making it…' : `Make a 200-picture version of ${ds.title}`}
              </button>
            )}
            {made && <p className="notice ok">{made}</p>}
          </div>
          <p className="tr-sub">Quick check, a few MB each</p>
          <div className="tr-sets">
            {examples.map(s => (
              <button key={s.ref} role="radio" aria-checked={form.data === s.ref} className={`tr-set ${form.data === s.ref ? 'on' : ''}`} onClick={() => upd({ data: s.ref })} title={s.note}>
                <b>{s.title}</b><span>{s.note}</span>
              </button>
            ))}
          </div>
          {noVal && (
            <div className="tr-hold">
              <p className="notice">This dataset has no validation pictures{ds.splits.val === 0 ? ' (its val folder is missing or empty)' : ''}, and training needs some to measure accuracy.</p>
              <label className="check">
                <input type="checkbox" checked={useHold} onChange={e => setUseHold(e.target.checked)} />
                Set aside
                <input type="number" min={1} max={50} value={hold} onChange={e => upd({ holdout: Math.min(50, Math.max(1, Number(e.target.value) || 10)) })} aria-label="Percent of training pictures for validation" />
                % of the {(ds.splits.train ?? 0).toLocaleString()} training pictures ({Math.round((ds.splits.train ?? 0) * hold / 100).toLocaleString()}) for validation
              </label>
              <p className="tr-sub" style={{ marginTop: 4 }}>The same fixed pick every time, as picture lists in the run folder. The dataset is not changed.</p>
            </div>
          )}
          {mismatch && <p className="notice">{mismatch} <button className="link" onClick={() => pickExample(mtask)}>Use the {mtask === 'classify' ? 'MNIST160' : `COCO8 ${WORD[mtask]}`} example</button></p>}
        </Section>
        <Section title="Training" icon="sliders">
          <div className="tr-grid">
            <Field label="Epochs"><input type="number" min={1} max={2000} value={form.epochs} onChange={e => upd({ epochs: Math.max(1, Number(e.target.value) || 1) })} /></Field>
            <Field label="Image size">
              <select value={form.imgsz} onChange={e => upd({ imgsz: Number(e.target.value) })}>{[...new Set([...(mtask === 'classify' ? [64, 96, 128, 160, 224, 256, 288, 299, 320, 384, 480, 518] : [320, 416, 512, 640, 768, 960, 1024, 1280]), form.imgsz])].sort((a, b) => a - b).map(v => <option key={v} value={v}>{v}</option>)}</select>
            </Field>
            <Field label="Batch"><input type="number" min={1} max={512} value={form.batch} onChange={e => upd({ batch: Math.max(1, Number(e.target.value) || 1) })} /></Field>
            <Field label="Device">
              <select value={form.device} onChange={e => upd({ device: e.target.value })}>
                {gpus.map(g => <option key={g.index} value={String(g.index)}>GPU {g.index}</option>)}
                <option value="cpu">CPU</option>
              </select>
            </Field>
          </div>
          <p className="tr-sub">Each training is saved in runs/train with its settings, the weights and a results table per epoch.</p>
          {err && <p className="error" role="alert">{err}</p>}
          <button className="primary wide" onClick={start} disabled={busy || !form.data || !!cantTrain || !!mismatch || (noVal && !useHold) || (family ? !family.ready : true)}>
            {busy ? 'Starting…' : `Train ${form.epochs} epoch${form.epochs === 1 ? '' : 's'}`}
          </button>
        </Section>
      </aside>
      <main className="work">
        {jobs.length > 0 && (
          <div className="tr-jobs">
            {jobs.map(id => <JobCard key={id} id={id} onEnd={tag => finished(id, tag)} />)}
          </div>
        )}
        {open && <RunDetail id={open} onUse={p.onUse} onClose={() => setOpen(null)} onDelete={r => setDel([r])} />}
        <section className="tr-runs">
          <div className="tr-runs-head">
            <h2>Trainings</h2>
            <div className="tr-seg" role="radiogroup" aria-label="Show">
              {([['all', `All ${runs.length}`], ['ok', `Finished ${runs.filter(r => r.status === 'ok').length}`], ['error', `Failed ${runs.filter(failed).length}`]] as const).map(([k, label]) => (
                <button key={k} role="radio" aria-checked={show === k} className={show === k ? 'on' : ''} onClick={() => setShow(k)}>{label}</button>
              ))}
            </div>
            <span className="spacer" />
            {sel.size > 0 && (
              <>
                <span className="dim">{sel.size} selected</span>
                <button className="ghost sm" onClick={() => setSel(new Set())}>Clear</button>
                <button className="danger sm" onClick={() => setDel(runs.filter(r => sel.has(r.id)))}>Delete {sel.size}</button>
              </>
            )}
            <button className="secondary sm" onClick={() => setImporting(true)} title="A model trained outside AllYolo: a .pt file or the folder of its training"><Icon name="download" size={13} /> Import trained models…</button>
            <button className="ghost icon-btn" onClick={refresh} aria-label="Refresh" title="Refresh"><Icon name="refresh" size={16} /></button>
          </div>
          {runs.length > 1 && sel.size === 0 && <p className="tr-sub tr-selhint">Tick trainings to delete several at once.</p>}
          {note && <p className="notice ok">{note}</p>}
          {runs.length === 0 && <p className="dim">None yet: pick a model and a dataset, then press Train.</p>}
          {sorted.length > 0 && (
            <div className="tr-table-wrap">
              <table className="tr-table tr-list">
                <thead>
                  <tr>
                    <th className="tr-ck"><input type="checkbox" checked={allOn} aria-label="Select all"
                      onChange={e => setSel(e.target.checked ? new Set(selectable.map(r => r.id)) : new Set())} /></th>
                    <th>Started</th><th>Model</th><th>Dataset</th><th>State</th><th>Epochs</th><th title="mAP50-95 for detectors (masks / keypoints when the model draws them), top-1 accuracy for classifiers">Score</th><th>Time</th><th className="tr-rowdel" aria-label="Delete" />
                  </tr>
                </thead>
                <tbody>
                  {sorted.map(r => (
                    <tr key={r.id} className={`${open === r.id ? 'on' : ''} ${sel.has(r.id) ? 'sel' : ''}`} onClick={() => pick(r)} tabIndex={0}
                      onKeyDown={e => { if (e.key === 'Enter') pick(r) }}>
                      <td className="tr-ck" onClick={e => e.stopPropagation()}>
                        <input type="checkbox" checked={sel.has(r.id)} disabled={r.status === 'running'} aria-label={`Select ${r.model} from ${when(r.created)}`} onChange={() => toggle(r.id)} />
                      </td>
                      <td>{when(r.created)}</td>
                      <td>{r.imported && r.title ? <><b>{r.title}</b> <span className="dim">{r.model}</span></> : <b>{r.model}</b>}{r.imported && <em className="tr-tag">imported</em>}</td>
                      <td>{r.dataset ?? '–'}</td>
                      <td><span className="tr-dot" data-s={r.status === 'ok' ? 'ok' : r.status === 'running' ? 'run' : r.status === 'error' ? 'err' : 'off'}>{r.status === 'ok' ? 'finished' : r.status}</span></td>
                      <td>{r.done} / {r.epochs ?? '?'}</td>
                      <td>{quality(r.last) != null ? <Cell v={quality(r.last)!} max={1} strong /> : (r.metrics?.top1 ?? r.metrics?.mAP50_95) != null ? <Cell v={(r.metrics!.top1 ?? r.metrics!.mAP50_95)!} max={1} strong /> : '–'}{qualityTag(r.last) && <span className="dim"> {qualityTag(r.last)}</span>}</td>
                      <td>{dur(r.seconds)}</td>
                      <td className="tr-rowdel" onClick={e => e.stopPropagation()}>
                        {r.status !== 'running' && <button className="ghost icon-btn" onClick={() => setDel([r])} aria-label={`Delete ${r.title ?? r.model} from ${when(r.created)}`} title={r.imported ? 'Remove from the list (the files stay where they are)' : 'Delete this training'}><Icon name="trash" size={14} /></button>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {runs.length > 0 && sorted.length === 0 && <p className="dim">No trainings in this group.</p>}
        </section>
      </main>
      {del && <ConfirmDelete runs={del} onCancel={() => setDel(null)} onDone={deleted} />}
      {importing && <ImportDialog families={p.families} onCancel={() => setImporting(false)} onDone={imported} />}
      {browse && (mtask === 'classify'
        ? <FileBrowser folderOnly title="Classification dataset (the folder with train/ and val/)" folderLabel="Use this folder" onPick={f => { setBrowse(false); upd({ data: f }) }} onClose={() => setBrowse(false)} />
        : <FileBrowser fileExts=".yaml,.yml" title="Dataset (data.yaml)" folderLabel="Use this file" onPick={f => { setBrowse(false); upd({ data: f }) }} onClose={() => setBrowse(false)} />)}
    </div>
  )
}
