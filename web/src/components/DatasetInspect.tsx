import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { Health, KIND_TITLE, Overview, PER_PICTURE, Pictures, TASK_COLOR, TASK_WORD, spColor, type PicFilter } from '../pages/MyDatasets'
import type { DsDetailClass, DsDetails, DsScan, DsSummary, MyDataItem } from '../types'
import { FileBrowser } from './FileBrowser'
import { Icon } from './ui'

/* Utilities > Inspect a dataset. Opens any dataset and shows it in detail. The scan, the charts, the picture browser and the
   health check are the ones of the Datasets page; the Details tab (allyolo/dsdetails.py) is only here. */

const n0 = (v: number) => v.toLocaleString()
const px = (v: number | null | undefined) => (v == null ? '–' : v < 10 ? v.toFixed(1) : String(Math.round(v)))
const pct = (a: number, b: number) => { if (!b || !a) return '0%'; const v = (100 * a) / b; return v < 0.1 ? '<0.1%' : v < 10 ? `${v.toFixed(1)}%` : `${Math.round(v)}%` }
const bytes = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB` : `${Math.max(1, Math.round(n / 1e3))} kB`)
const KEY = 'ay.ut.dataset'
const SIZES = [320, 416, 512, 640, 800, 960, 1280, 1600]
type Tab = 'details' | 'charts' | 'pictures' | 'health'
const NO_FILTER: PicFilter = { split: '', cls: '', issue: '', sort: 'name', q: '' }

export function DatasetInspect() {
  const [known, setKnown] = useState<MyDataItem[]>([])
  const [ref, setRef] = useState(() => { try { return localStorage.getItem(KEY) ?? '' } catch { return '' } })
  const [txt, setTxt] = useState(ref)
  const [browse, setBrowse] = useState(false)
  useEffect(() => { api.mydata().then(setKnown).catch(() => undefined) }, [])
  const open = (r: string) => {
    const v = r.trim()
    setTxt(v); setRef(v)
    try { localStorage.setItem(KEY, v) } catch { /* private mode */ }
  }
  const groups = (['own', 'web', 'export', 'mini', 'benchmark', 'roboflow'] as const).map(k => ({ k, list: known.filter(x => x.kind === k) })).filter(g => g.list.length)
  return (
    <>
      <div className="di-open">
        {known.length > 0 && (
          <div className="xf">
            <label htmlFor="di-known">Your datasets</label>
            <select id="di-known" value={known.some(x => x.ref === ref) ? ref : ''} onChange={e => e.target.value && open(e.target.value)}>
              <option value="">Choose a dataset</option>
              {groups.map(g => <optgroup key={g.k} label={KIND_TITLE[g.k]}>{g.list.map(x => <option key={x.ref} value={x.ref}>{x.title}</option>)}</optgroup>)}
            </select>
          </div>
        )}
        <div className="xf">
          <label htmlFor="di-path">{known.length ? 'Or any other: its folder or data.yaml' : 'Dataset: its folder or data.yaml'}</label>
          <div className="ut-pick">
            <input id="di-path" value={txt} spellCheck={false} placeholder="Choose a dataset, or paste its path and press Enter" onChange={e => setTxt(e.target.value)}
              onKeyDown={e => { if (e.key === 'Enter') open(txt) }} onBlur={() => { if (txt.trim() && txt.trim() !== ref) open(txt) }} />
            <button className="secondary" onClick={() => setBrowse(true)}><Icon name="folder" size={14} /> Browse…</button>
          </div>
        </div>
      </div>
      {ref ? <Inspect key={ref} refId={ref} /> : <p className="hint">Works with YOLO datasets (boxes, outlines or keypoints) and with classification folders (train/ with one folder per class).</p>}
      {browse && (
        <FileBrowser title="A dataset: its folder, or its data.yaml" fileExts=".yaml,.yml" folderLabel="Open this dataset" start={ref.startsWith('/') ? ref : undefined}
          onPick={p => { setBrowse(false); open(p) }} onClose={() => setBrowse(false)} />
      )}
    </>
  )
}

/** Runs the scan of a dataset (or picks up the stored one) and follows it. */
function useScan(ref: string) {
  const [scan, setScan] = useState<DsScan | null>(null)
  const [err, setErr] = useState('')
  const timer = useRef<number>()
  const dead = useRef(false)
  const follow = useCallback(async (start: boolean, force: boolean) => {
    window.clearTimeout(timer.current)
    try {
      let s = start ? await api.mydataScanStart(ref, force) : await api.mydataScan(ref)
      if (!start && s.state === 'idle') s = await api.mydataScanStart(ref)
      if (dead.current) return
      setErr(''); setScan(s)
      if (s.state === 'running') timer.current = window.setTimeout(() => follow(false, false), 600)
    } catch (e) { if (!dead.current) setErr((e as Error).message) }
  }, [ref])
  useEffect(() => {
    dead.current = false
    follow(false, false)
    return () => { dead.current = true; window.clearTimeout(timer.current) }
  }, [follow])
  return { scan, err, again: () => follow(true, true) }
}

function Inspect({ refId }: { refId: string }) {
  const { scan, err, again } = useScan(refId)
  const [tab, setTab] = useState<Tab>('details')
  const [filter, setFilter] = useState<PicFilter>(NO_FILTER)
  const [imgsz, setImgsz] = useState(640)
  const [d, setD] = useState<DsDetails | null>(null)
  const [derr, setDerr] = useState('')
  const s = scan?.state === 'done' ? scan.summary : undefined
  useEffect(() => {
    if (!s) return
    let off = false
    setDerr('')
    api.mydataDetails(refId, imgsz).then(x => { if (!off) setD(x) }).catch(e => { if (!off) setDerr((e as Error).message) })
    return () => { off = true }
  }, [s, refId, imgsz])
  const show = (f: Partial<PicFilter>) => { setFilter({ ...NO_FILTER, ...f }); setTab('pictures') }
  const nErr = s?.issues.filter(i => i.severity === 'error').reduce((a, i) => a + i.count, 0) ?? 0
  const nWarn = s?.issues.filter(i => i.severity === 'warning' && PER_PICTURE.has(i.code)).reduce((a, i) => a + i.count, 0) ?? 0
  return (
    <div className="di">
      {err && <p className="error">{err}</p>}
      {!scan && !err && <p className="hint">Opening…</p>}
      {scan?.state === 'running' && (
        <div className="md-scan" role="status">
          <b>Reading the dataset</b>
          <div className="ds-track"><i style={{ width: `${Math.round((scan.progress ?? 0) * 100)}%` }} /></div>
          <small>{scan.text}</small>
        </div>
      )}
      {scan?.state === 'error' && <p className="error">Could not read it: {scan.error}</p>}
      {s && (
        <>
          <header className="md-head">
            <div className="md-title">
              <h2>{s.name}</h2>
              <p><code>{s.path}</code></p>
              <p className="md-facts">
                <span className="ds-task" style={{ ['--tc' as string]: TASK_COLOR[s.task] }}>{TASK_WORD[s.task]}</span>
                <span className="dim">checked {s.scanned}</span>
              </p>
            </div>
            <div className="md-actions">
              <button className="ghost sm" onClick={again} title="Read every picture and label file again">Check again</button>
              {d && <CopyReport s={s} d={d} />}
              {d && <button className="secondary sm" onClick={() => save(`${s.name}-classes.csv`, toCsv(d))}><Icon name="download" size={12} /> Class table (CSV)</button>}
            </div>
          </header>
          {s.notes.map(n => <p key={n} className="notice">{n}</p>)}
          <nav className="md-sub" role="tablist">
            {([['details', 'Details'], ['charts', 'Charts'], ['pictures', 'Pictures'], ['health', 'Health check']] as [Tab, string][]).map(([k, t]) => (
              <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>
                {t}
                {k === 'health' && (nErr ? <span className="md-badge err">{n0(nErr)}</span> : nWarn ? <span className="md-badge warn">{n0(nWarn)}</span> : null)}
              </button>
            ))}
          </nav>
          {tab === 'details' && derr && <p className="error">Could not work out the details: {derr}</p>}
          {tab === 'details' && !d && !derr && <p className="hint">Working out the details…</p>}
          {tab === 'details' && d && <Details s={s} d={d} imgsz={imgsz} setImgsz={setImgsz} show={show} />}
          {tab === 'charts' && <Overview s={s} onClass={c => show({ cls: s.task === 'classify' ? c.name : String(c.id) })} onSplit={sp => show({ split: sp })} />}
          {tab === 'pictures' && <Pictures s={s} refId={refId} filter={filter} setFilter={setFilter} />}
          {tab === 'health' && <Health s={s} onShow={code => show({ issue: code })} />}
        </>
      )}
    </div>
  )
}

/* ================================================================== details */
const LEVEL: Record<string, { icon: string; word: string }> = {
  error: { icon: 'x', word: 'Problem' }, warning: { icon: 'info', word: 'Check' }, info: { icon: 'info', word: 'Note' }, ok: { icon: 'check', word: 'Good' },
}

function Details({ s, d, imgsz, setImgsz, show }: { s: DsSummary; d: DsDetails; imgsz: number; setImgsz: (n: number) => void; show: (f: Partial<PicFilter>) => void }) {
  const cls = s.task === 'classify'
  const used = d.classes.filter(c => c.known && c.objects).length
  const facts: [string, string, string?][] = [
    ['Pictures', n0(s.images), s.splits.map(x => `${x.id} ${n0(x.images)}`).join(' · ')],
    ...(cls ? [] : [['Objects', n0(d.objects), d.per_picture ? `${d.per_picture.mean.toFixed(1)} per picture with objects` : undefined]] as [string, string, string?][]),
    ['Classes', String(s.nc), used < s.nc ? `${used} of them used` : 'all of them used'],
    ...(cls ? [] : [['Background', pct(d.background, s.images), `${n0(d.background)} pictures without an object`]] as [string, string, string?][]),
    ...(d.fit ? [['Typical object', `${px(d.fit.median)} px`, `at ${d.imgsz} px training size`]] as [string, string, string?][] : []),
    ['On disk', bytes(d.files.bytes), d.files.formats.slice(0, 3).map(f => `${n0(f.n)} ${f.ext}`).join(' · ')],
  ]
  return (
    <div className="di-details">
      <dl className="di-facts">
        {facts.map(([k, v, sub]) => <div key={k}><dt>{k}</dt><dd>{v}</dd>{sub && <small>{sub}</small>}</div>)}
      </dl>

      <section className="md-card">
        <header><h3>What stands out</h3></header>
        {d.findings.length ? (
          <ul className="di-find">
            {d.findings.map(f => (
              <li key={f.text} className={`lv-${f.level}`}>
                <span className="di-lv"><Icon name={LEVEL[f.level].icon} size={12} /> {LEVEL[f.level].word}</span>
                <span>{f.text}</span>
                {f.issue && PER_PICTURE.has(f.issue) && <button className="secondary sm" onClick={() => show({ issue: f.issue })}>Show the pictures</button>}
              </li>
            ))}
          </ul>
        ) : <p className="md-hint">Nothing unusual.</p>}
      </section>

      <ClassTable d={d} cls={cls} imgsz={imgsz} setImgsz={setImgsz} onClass={c => show({ cls: cls ? c.name : String(c.id) })} />

      <div className="di-two">
        {d.heat && <Heat d={d} />}
        <Files s={s} d={d} show={show} />
      </div>
      {d.pairs && <Pairs d={d} />}
    </div>
  )
}

type Col = { k: string; t: string; title?: string; v: (c: DsDetailClass) => number | string; num?: boolean }

function ClassTable({ d, cls, imgsz, setImgsz, onClass }: { d: DsDetails; cls: boolean; imgsz: number; setImgsz: (n: number) => void; onClass: (c: DsDetailClass) => void }) {
  const [sort, setSort] = useState<{ k: string; dir: 1 | -1 }>({ k: 'objects', dir: -1 })
  const cols: Col[] = [
    { k: 'id', t: '#', v: c => c.id, num: true },
    { k: 'name', t: 'Class', v: c => c.name.toLowerCase() },
    { k: 'objects', t: cls ? 'Pictures' : 'Objects', v: c => c.objects, num: true },
    { k: 'share', t: 'Share', v: c => c.share, num: true },
    { k: 'split', t: 'By split', v: c => c.objects, title: 'How the class is spread over the splits' },
    ...(cls ? [] : [
      { k: 'images', t: 'Pictures', v: c => c.images, num: true, title: 'Pictures that show the class' },
      { k: 'per', t: 'Per picture', v: c => c.per_picture ?? 0, num: true, title: 'Average in the pictures that show it (most in one picture)' },
      { k: 'side', t: 'Size in the picture', v: c => c.side?.[1] ?? 0, num: true, title: 'Side of the box in pixels (square root of its area): the middle object, and the range of the middle 80%' },
      { k: 'fit', t: `Size at ${imgsz}`, v: c => c.fit ?? 0, num: true, title: `Side of the middle object once the picture is scaled to ${imgsz} px` },
      { k: 'tiny', t: 'Under 16 px', v: c => (c.fit_n ? (c.fit_small?.[1] ?? 0) / c.fit_n : 0), num: true, title: `Share of its objects under 16 px at ${imgsz} px` },
      { k: 'edge', t: 'At the border', v: c => c.edge ?? 0, num: true, title: 'Share of its boxes that touch the edge of the picture: these objects are often cut off' },
    ] as Col[]),
  ]
  const col = cols.find(c => c.k === sort.k) ?? cols[0]
  const rows = useMemo(() => [...d.classes].sort((a, b) => { const x = col.v(a), y = col.v(b); return (x < y ? -1 : x > y ? 1 : 0) * sort.dir }), [d, sort, col.k]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <section className="md-card">
      <header>
        <h3>Classes</h3>
        <span className="md-legend">{d.splits.map(sp => <span key={sp}><i style={{ background: spColor(sp) }} />{sp}</span>)}</span>
        <span className="spacer" />
        {!cls && (
          <label className="di-size">Training size
            <select value={imgsz} onChange={e => setImgsz(+e.target.value)}>{SIZES.map(v => <option key={v} value={v}>{v} px</option>)}</select>
          </label>
        )}
      </header>
      <div className="di-scroll">
        <table className="md-table di-table">
          <thead><tr>{cols.map(c => (
            <th key={c.k} className={c.num ? 'num' : ''} title={c.title} aria-sort={sort.k === c.k ? (sort.dir > 0 ? 'ascending' : 'descending') : 'none'}>
              <button onClick={() => setSort(o => ({ k: c.k, dir: o.k === c.k ? (-o.dir as 1 | -1) : c.k === 'name' || c.k === 'id' ? 1 : -1 }))}>{c.t}{sort.k === c.k ? (sort.dir > 0 ? ' ↑' : ' ↓') : ''}</button>
            </th>
          ))}</tr></thead>
          <tbody>
            {rows.map(c => (
              <tr key={`${c.id}-${c.name}`} className={c.objects ? '' : 'none'}>
                <td className="num">{c.id >= 0 ? c.id : ''}</td>
                <td>{c.objects ? <button className="link" onClick={() => onClass(c)} title="Show its pictures">{c.name}</button> : c.name}{!c.known && <span className="md-err"> not in the class list</span>}</td>
                <td className="num"><b>{n0(c.objects)}</b></td>
                <td className="num">{pct(c.objects, d.objects)}</td>
                <td>
                  <span className="di-split" title={d.splits.map(sp => `${sp} ${n0(c.by_split[sp] ?? 0)} (${pct(c.by_split[sp] ?? 0, c.objects)})`).join('\n')}>
                    {d.splits.map(sp => (c.by_split[sp] ?? 0) > 0 && <i key={sp} style={{ flexGrow: c.by_split[sp], background: spColor(sp) }} />)}
                  </span>
                </td>
                {!cls && <>
                  <td className="num">{n0(c.images)}</td>
                  <td className="num">{c.per_picture ? <>{c.per_picture.toFixed(1)} <small>(max {c.most})</small></> : '–'}</td>
                  <td className="num">{c.side?.[1] != null ? <>{px(c.side[1])} px <small>({px(c.side[0])}–{px(c.side[2])})</small></> : '–'}</td>
                  <td className="num">{c.fit != null ? `${px(c.fit)} px` : '–'}</td>
                  <td className="num">{c.fit_n ? pct(c.fit_small?.[1] ?? 0, c.fit_n) : '–'}</td>
                  <td className="num">{c.objects && c.edge != null ? pct(c.edge, 1) : '–'}</td>
                </>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!cls && <p className="md-hint di-note">Sizes are the side of the box (square root of its area). In brackets: the range that holds the middle 80% of the objects. Training scales the long side of each picture to the training size.</p>}
    </section>
  )
}

function Heat({ d }: { d: DsDetails }) {
  const [c, setC] = useState('')
  const h = d.heat!
  const cells = c ? h.classes[c] ?? h.all : h.all
  const max = Math.max(1, ...cells)
  const tot = cells.reduce((a, b) => a + b, 0) || 1
  const S = 100 / h.n
  return (
    <section className="md-card">
      <header>
        <h3>Where the objects are</h3>
        <span className="spacer" />
        <select className="di-auto" value={c} onChange={e => setC(e.target.value)} aria-label="Class shown on the map">
          <option value="">All classes</option>
          {d.classes.filter(x => h.classes[String(x.id)]).map(x => <option key={x.id} value={x.id}>{x.name}</option>)}
        </select>
      </header>
      <p className="md-hint">Centres of the boxes, with every picture stretched to the same square. Empty edges mean a model trained on it rarely sees objects near the border.</p>
      <svg className="di-heat" viewBox="0 0 100 100" role="img" aria-label="Map of where the box centres lie in the picture">
        <rect width="100" height="100" className="bg" />
        {cells.map((v, i) => v > 0 && (
          <rect key={i} x={(i % h.n) * S} y={Math.floor(i / h.n) * S} width={S - 0.3} height={S - 0.3} rx="0.5" fillOpacity={0.16 + 0.84 * (v / max)}>
            <title>{`${n0(v)} objects (${pct(v, tot)})`}</title>
          </rect>
        ))}
      </svg>
      <p className="di-scale"><span>1</span><i /><span>{n0(max)} objects in a cell</span></p>
    </section>
  )
}

function Files({ s, d, show }: { s: DsSummary; d: DsDetails; show: (f: Partial<PicFilter>) => void }) {
  const r = d.resolution
  const o = r?.orientation
  const size = (v: number[]) => `${n0(v[0])} × ${n0(v[1])}`
  const rows: [string, React.ReactNode][] = [
    ['Formats', d.files.formats.map(f => `${f.ext} ${n0(f.n)} (${bytes(f.bytes)})`).join(', ') || '–'],
    ['Typical file', d.files.median ? bytes(d.files.median) : '–'],
    ['Largest file', d.files.largest ? <>{bytes(d.files.largest.bytes)} <button className="link" onClick={() => show({ split: d.files.largest!.s, q: d.files.largest!.n })}>{d.files.largest.n}</button></> : '–'],
    ...(r && o ? [
      ['Typical picture', `${size(r.median)} px`], ['Smallest picture', `${size(r.min)} px`], ['Largest picture', `${size(r.max)} px`],
      ['Different sizes', n0(s.n_resolutions)],
      ['Orientation', (['landscape', 'portrait', 'square'] as const).filter(k => o[k]).map(k => `${k} ${pct(o[k], o.landscape + o.portrait + o.square)}`).join(', ')],
    ] as [string, React.ReactNode][] : []),
    ['Repeated pictures', d.duplicates ? <button className="link" onClick={() => show({ issue: 'dup-image' })}>{n0(d.duplicates)} in the same split</button> : 'none in the same split'],
    ...(d.per_picture?.most ? [['Fullest picture', <>{d.per_picture.most.count} objects <button className="link" onClick={() => show({ split: d.per_picture!.most!.s, q: d.per_picture!.most!.n })}>{d.per_picture.most.n}</button></>]] as [string, React.ReactNode][] : []),
  ]
  return (
    <section className="md-card">
      <header><h3>Files and pictures</h3></header>
      <dl className="di-list">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    </section>
  )
}

function Pairs({ d }: { d: DsDetails }) {
  const p = d.pairs!
  const name = (id: number) => d.classes.find(c => c.id === id)?.name ?? `#${id}`
  return (
    <section className="md-card">
      <header><h3>Classes that appear together</h3></header>
      <p className="md-hint">Read along a row: of the pictures that show this class, how many also show the other one.{p.cut ? ` The ${p.ids.length} most frequent classes.` : ''}</p>
      <div className="di-scroll">
        <table className="di-pairs">
          <thead><tr><th>Pictures with…</th>{p.ids.map(b => <th key={b}><span title={name(b)}>{name(b)}</span></th>)}</tr></thead>
          <tbody>
            {p.ids.map((a, i) => (
              <tr key={a}>
                <th scope="row"><span title={name(a)}>{name(a)}</span> <small>{n0(p.counts[i][i])}</small></th>
                {p.ids.map((b, k) => {
                  if (i === k) return <td key={b} className="self" aria-label="same class" />
                  const v = p.counts[i][i] ? p.counts[i][k] / p.counts[i][i] : 0
                  return <td key={b} className={v > 0.55 ? 'hi' : ''} style={{ ['--v' as string]: `${Math.round(v * 100)}%` }} title={`${n0(p.counts[i][k])} of the ${n0(p.counts[i][i])} pictures with ${name(a)} also show ${name(b)}`}>{p.counts[i][k] ? pct(p.counts[i][k], p.counts[i][i]) : '·'}</td>
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

/* ================================================================== taking it away */
function save(name: string, text: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv;charset=utf-8' }))
  a.download = name.replace(/[^\w.-]+/g, '-')
  a.click()
  window.setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

function toCsv(d: DsDetails) {
  const cls = d.task === 'classify'
  const q = (v: unknown) => { const t = v == null ? '' : String(v); return /[",\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t }
  const head = ['id', 'class', cls ? 'pictures' : 'objects', 'share', ...d.splits, ...(cls ? [] : ['pictures', 'per_picture', 'max_in_picture', 'side_p10_px', 'side_median_px', 'side_p90_px',
    'small', 'medium', 'large', `side_median_at_${d.imgsz}`, `under_8px_at_${d.imgsz}`, `under_16px_at_${d.imgsz}`, `under_32px_at_${d.imgsz}`, 'touching_border'])]
  const rows = d.classes.map(c => [c.id, c.name, c.objects, c.share, ...d.splits.map(s => c.by_split[s] ?? 0), ...(cls ? [] : [c.images, c.per_picture, c.most, ...(c.side ?? ['', '', '']),
    ...(c.coco ?? ['', '', '']), c.fit, ...(c.fit_small ?? ['', '', '']), c.edge])])
  return [head, ...rows].map(r => r.map(q).join(',')).join('\n') + '\n'
}

function toMarkdown(s: DsSummary, d: DsDetails) {
  const cls = d.task === 'classify'
  const cell = (v: string) => v.replace(/\|/g, '\\|')
  const out = [`# ${s.name}`, '', `${n0(s.images)} pictures${cls ? '' : `, ${n0(d.objects)} objects`}, ${s.nc} classes, ${bytes(d.files.bytes)}. Checked ${s.scanned}.`, '',
    `| Split | Pictures |${cls ? '' : ' With objects | Background | Objects |'}`, `|---|---:|${cls ? '' : '---:|---:|---:|'}`,
    ...s.splits.map(x => `| ${x.id} | ${n0(x.images)} |${cls ? '' : ` ${n0(x.labeled)} | ${n0(x.empty + x.nolabel)} | ${n0(x.boxes)} |`}`), '',
    `| Class | ${cls ? 'Pictures' : 'Objects'} | Share | ${d.splits.join(' | ')} |${cls ? '' : ` Median side (px) | At ${d.imgsz} px | Under 16 px |`}`,
    `|---|---:|---:|${d.splits.map(() => '---:|').join('')}${cls ? '' : '---:|---:|---:|'}`,
    ...d.classes.map(c => `| ${cell(c.name)} | ${n0(c.objects)} | ${pct(c.objects, d.objects)} | ${d.splits.map(x => n0(c.by_split[x] ?? 0)).join(' | ')} |${cls ? '' : ` ${px(c.side?.[1])} | ${px(c.fit)} | ${c.fit_n ? pct(c.fit_small?.[1] ?? 0, c.fit_n) : '–'} |`}`),
    '', '## What stands out', '', ...(d.findings.length ? d.findings.map(f => `- ${LEVEL[f.level].word}: ${f.text}`) : ['- Nothing unusual.']), '']
  return out.join('\n')
}

function CopyReport({ s, d }: { s: DsSummary; d: DsDetails }) {
  const [state, setState] = useState<'' | 'ok' | 'no'>('')
  const copy = () => {
    const done = (v: 'ok' | 'no') => { setState(v); window.setTimeout(() => setState(''), 2000) }
    if (!navigator.clipboard) { done('no'); return }
    navigator.clipboard.writeText(toMarkdown(s, d)).then(() => done('ok'), () => done('no'))
  }
  return <button className="secondary sm" onClick={copy}><Icon name={state === 'ok' ? 'check' : 'copy'} size={12} /> {state === 'ok' ? 'Copied' : state === 'no' ? 'Could not copy' : 'Copy report (Markdown)'}</button>
}
