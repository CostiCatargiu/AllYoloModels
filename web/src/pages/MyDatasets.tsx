import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { api } from '../api'
import { DetailsTab } from '../components/DatasetDetails'
import { FileBrowser } from '../components/FileBrowser'
import { Icon } from '../components/ui'
import type { DsClass, DsIssue, DsLeak, DsPic, DsPicDetail, DsScan, DsSummary, InstallInfo, MyDataItem, Task } from '../types'

/* My datasets: what is in a dataset (counts, classes, object sizes), the details of its classes and files, its pictures with
   their labels, what is wrong with it (with a check for near-identical pictures across the splits), and a new copy with the
   classes renamed, merged or dropped, a random part of it, and new splits that keep near-identical pictures together.
   The dataset itself is never changed. */

export const TASK_WORD: Record<Task, string> = { detect: 'boxes', segment: 'masks', pose: 'keypoints', classify: 'classes' }
export const TASK_COLOR: Record<Task, string> = { detect: '#2F5BEA', segment: '#1A9334', pose: '#C2611F', classify: '#8438FF' }
export const KIND_TITLE: Record<MyDataItem['kind'], string> = { own: 'Your datasets', web: 'Pictures from the web', export: 'Copies you made', mini: 'Small copies', benchmark: 'Downloaded benchmarks', roboflow: 'From Roboflow', openimages: 'From Open Images' }
const SPLIT_TITLE: Record<string, string> = { train: 'train', val: 'val', test: 'test', all: 'all' }
export const spColor = (s: string) => `var(--sp-${['train', 'val', 'test'].includes(s) ? s : 'other'})`
const n0 = (v: number) => v.toLocaleString()
const pctTxt = (a: number, b: number) => (b ? `${Math.round((100 * a) / b)}%` : '–')
const sum = (o: Record<string, number> | undefined) => Object.values(o ?? {}).reduce((a, b) => a + b, 0)
const FIX: Record<string, string> = {
  unreadable: 'The export always leaves these out.',
  'bad-line': 'The export can drop just the broken lines, or leave the picture out.',
  'bad-class': 'The export can drop just those lines, or leave the picture out.',
  outside: 'The export can clip the boxes to the picture.',
  'dup-box': 'The export can keep one box of each pair.',
  leak: 'The export can leave out the copies in val / test.',
  'dup-image': 'The export can keep one copy.',
  'no-class': 'Making new splits spreads the classes over train, val and test.',
}
export const PER_PICTURE = new Set(['unreadable', 'bad-line', 'bad-class', 'outside', 'tiny', 'dup-box', 'leak', 'dup-image', 'no-label', 'empty'])

function loadList(key: string): string[] {
  try { return JSON.parse(localStorage.getItem(key) ?? '[]') } catch { return [] }
}
function saveList(key: string, v: string[]) {
  try { localStorage.setItem(key, JSON.stringify(v)) } catch { /* private mode */ }
}

/* ================================================================== the page */
const KIND_ORDER = ['own', 'web', 'export', 'mini', 'benchmark', 'roboflow', 'openimages'] as const

/** does a dataset match what was typed in the search box: its name, folder or one of its classes */
function matches(x: MyDataItem, q: string) {
  const words = q.toLowerCase().split(/\s+/).filter(Boolean)
  const hay = [x.title, x.path ?? x.ref, KIND_TITLE[x.kind], ...(x.names ?? [])].join(' ').toLowerCase()
  return words.every(w => hay.includes(w))
}

export function MyDatasets({ active, onBenchmark, onTrain, pick, onAutoLabel }: {
  active: boolean; onBenchmark: (ref: string) => void; onTrain: () => void
  pick?: { ref: string; n: number }                           // another tab asks to show this dataset
  onAutoLabel?: (ref: string, classes: string[], words?: Record<string, string>) => void
}) {
  const [items, setItems] = useState<MyDataItem[] | null>(null)
  const [q, setQ] = useState('')
  const [opened, setOpened] = useState<string[]>(() => loadList('ay.mydata.opened'))
  const [sel, setSel] = useState<string>(() => { try { return localStorage.getItem('ay.mydata.sel') ?? '' } catch { return '' } })
  const [browse, setBrowse] = useState(false)
  const loaded = useRef(0)
  const reload = useCallback(() => { loaded.current = Date.now(); return api.mydata().then(setItems).catch(() => setItems([])) }, [])
  useEffect(() => { if (active) reload() }, [active, reload])
  // back from another window (a download that ran meanwhile, files changed on the disk): read the list again
  useEffect(() => {
    if (!active) return
    const f = () => { if (Date.now() - loaded.current > 20000) reload() }
    window.addEventListener('focus', f)
    return () => window.removeEventListener('focus', f)
  }, [active, reload])
  useEffect(() => { try { localStorage.setItem('ay.mydata.sel', sel) } catch { /* */ } }, [sel])
  const all = useMemo(() => {
    const list = [...(items ?? [])]
    for (const r of opened) {
      if (!list.some(x => x.ref === r || x.path === r)) list.push({ ref: r, title: r.split('/').filter(Boolean).slice(-2).join('/'), task: null, kind: 'own', splits: {}, path: r })
    }
    return list
  }, [items, opened])
  useEffect(() => {
    if (items && all.length && !all.some(x => x.ref === sel)) setSel(all[0].ref)
  }, [items, all, sel])
  const cur = all.find(x => x.ref === sel)
  const open = (p: string) => {
    if (items?.some(x => x.ref === p || x.path === p)) { setSel(items.find(x => x.ref === p || x.path === p)!.ref); reload(); return }
    const v = [p, ...opened.filter(x => x !== p)].slice(0, 12)
    setOpened(v); saveList('ay.mydata.opened', v); setSel(p)
  }
  const forget = (p: string) => { const v = opened.filter(x => x !== p); setOpened(v); saveList('ay.mydata.opened', v) }
  // another tab's "Look inside": select that dataset (by its data.yaml or its folder)
  useEffect(() => {
    if (!pick?.ref || !items) return
    const r = pick.ref.replace(/\/data\.ya?ml$/, '')
    const hit = items.find(x => [x.ref, x.path ?? ''].some(v => v === pick.ref || v.replace(/\/data\.ya?ml$/, '') === r))
    if (hit) { setSel(hit.ref); setQ('') }
  }, [pick, items])
  const shown = q.trim() ? all.filter(x => matches(x, q)) : all
  const groups = KIND_ORDER.map(k => ({ k, list: shown.filter(x => x.kind === k) })).filter(g => g.list.length)
  return (
    <div className="md">
      <aside className="md-rail">
        {all.length > 4 && (
          <div className="md-find">
            <Icon name="search" size={13} />
            <input value={q} onChange={e => setQ(e.target.value)} placeholder="Find a dataset or a class" aria-label="Find a dataset or a class"
              onKeyDown={e => { if (e.key === 'Escape') setQ('') ; if (e.key === 'Enter' && groups[0]) setSel(groups[0].list[0].ref) }} />
            {q && <button className="md-findx" onClick={() => setQ('')} title="Show all" aria-label="Clear the search">×</button>}
          </div>
        )}
        {items === null && <p className="dim">Loading…</p>}
        {items !== null && !all.length && <p className="dim md-empty">No dataset yet. Add one to <code>datasets:</code> in allyolo.yaml, or open a folder.</p>}
        {q.trim() && !shown.length && <p className="dim md-empty">No dataset is called “{q.trim()}” or has a class with that name.</p>}
        {groups.map(g => (
          <section key={g.k}>
            <h4>{KIND_TITLE[g.k]}{q.trim() || g.list.length > 3 ? <span className="md-gn">{g.list.length}</span> : null}</h4>
            {g.list.map(x => (
              <button key={x.ref} className={`md-item${x.ref === sel ? ' on' : ''}`} onClick={() => setSel(x.ref)} title={x.path ?? x.ref}>
                <span className="md-iname">{x.title}</span>
                <span className="md-isub">
                  {x.nolabels ? <i className="md-nolab" /> : x.task && <i style={{ background: TASK_COLOR[x.task] }} />}
                  {x.nolabels ? 'no labels yet' : x.task ? TASK_WORD[x.task] : 'folder'}{sum(x.splits) ? ` · ${n0(sum(x.splits))} pictures` : ''}
                </span>
                {x.error ? <span className="md-badge err" title={x.error}>!</span>
                  : x.nolabels ? null : x.last ? (x.last.errors ? <span className="md-badge err" title="problems that break training">{x.last.errors}</span>
                    : x.last.warnings ? <span className="md-badge warn" title="things to check">{x.last.warnings}</span>
                      : <span className="md-badge ok" title={`checked ${x.last.scanned}`}><Icon name="check" size={11} /></span>) : null}
              </button>
            ))}
          </section>
        ))}
        <button className="secondary sm md-open" onClick={() => setBrowse(true)}><Icon name="folder" size={14} /> Open a dataset folder…</button>
      </aside>
      <div className="md-main">
        {cur && <DatasetView key={cur.ref} item={cur} onBenchmark={onBenchmark} onTrain={onTrain} reloadList={reload} onOpen={open} onAutoLabel={onAutoLabel}
          onForget={opened.includes(cur.ref) && !items?.some(x => x.ref === cur.ref) ? () => forget(cur.ref) : undefined} />}
      </div>
      {browse && (
        <FileBrowser title="A dataset: its folder (train/ valid/ test/ or images/ + labels/, or class folders) or its data.yaml" fileExts=".yaml,.yml"
          folderLabel="Open this folder" onPick={p => { setBrowse(false); open(p) }} onClose={() => setBrowse(false)} />
      )}
    </div>
  )
}

/* ================================================================== one dataset */
type Sub = 'overview' | 'details' | 'pictures' | 'health' | 'export'
export interface PicFilter { split: string; cls: string; issue: string; sort: string; q: string }

function DatasetView({ item, onBenchmark, onTrain, reloadList, onOpen, onForget, onAutoLabel }: { item: MyDataItem; onBenchmark: (ref: string) => void; onTrain: () => void; reloadList: () => void; onOpen: (ref: string) => void; onForget?: () => void; onAutoLabel?: (ref: string, classes: string[], words?: Record<string, string>) => void }) {
  const [scan, setScan] = useState<DsScan | null>(null)
  const [err, setErr] = useState('')
  const [sub, setSub] = useState<Sub>('overview')
  const [filter, setFilter] = useState<PicFilter>({ split: '', cls: '', issue: '', sort: 'name', q: '' })
  const started = useRef(false)
  const ref = item.ref
  const leak = useLeak(ref)
  useEffect(() => {
    let dead = false
    let t: number | undefined
    const poll = async () => {
      try {
        const s = await api.mydataScan(ref)
        if (dead) return
        if (s.state === 'idle' && !started.current) {
          started.current = true
          const r = await api.mydataScanStart(ref)
          if (!dead) setScan(r)
          t = window.setTimeout(poll, 500)
          return
        }
        setScan(s)
        if (s.state === 'running') t = window.setTimeout(poll, 700)
        else if (s.state === 'done') reloadList()
      } catch (e) { if (!dead) setErr((e as Error).message) }
    }
    poll()
    return () => { dead = true; window.clearTimeout(t) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ref])
  const again = async () => {
    setErr('')
    try {
      setScan(await api.mydataScanStart(ref, true))
      const poll = async () => {
        const s = await api.mydataScan(ref)
        setScan(s)
        if (s.state === 'running') window.setTimeout(poll, 700)
        else reloadList()
      }
      window.setTimeout(poll, 500)
    } catch (e) { setErr((e as Error).message) }
  }
  const s = scan?.summary
  const showPictures = (f: Partial<PicFilter>) => { setFilter({ split: '', cls: '', issue: '', sort: 'name', q: '', ...f }); setSub('pictures') }
  const nErr = s?.issues.filter(i => i.severity === 'error').reduce((a, i) => a + i.count, 0) ?? 0
  const nWarn = s?.issues.filter(i => i.severity === 'warning' && PER_PICTURE.has(i.code)).reduce((a, i) => a + i.count, 0) ?? 0
  const del = async () => {
    const parts = item.ref.split('/').filter(Boolean)
    const name = item.ref.endsWith('.yaml') ? parts[parts.length - 2] : parts[parts.length - 1]
    if (!window.confirm(item.kind === 'web' ? `Delete ${item.title}? Its pictures and their credits are deleted from the disk.`
      : `Delete the copy ${item.title}? Its folder is deleted from the disk; the dataset it was made from is not touched.`)) return
    try { await api.mydataExportDelete(name); reloadList() } catch (e) { setErr((e as Error).message) }
  }
  return (
    <>
      <header className="md-head">
        <div className="md-title">
          <h2>{s?.name ?? item.title}</h2>
          <p><code>{s?.path ?? item.path ?? item.ref}</code></p>
          {s && (
            <p className="md-facts">
              {item.nolabels ? <span className="ds-task md-nolabtag">no labels yet</span>
                : <span className="ds-task" style={{ ['--tc' as string]: TASK_COLOR[s.task] }}>{TASK_WORD[s.task]}</span>}
              <span><b>{n0(s.images)}</b> pictures</span>
              {s.task !== 'classify' && <span><b>{n0(s.boxes)}</b> {s.task === 'segment' ? 'outlines' : 'objects'}</span>}
              <span><b>{s.nc}</b> {s.nc === 1 ? 'class' : 'classes'}</span>
              <span className="dim">checked {s.scanned}{s.seconds >= 1 ? ` in ${s.seconds.toFixed(0)} s` : ''}</span>
              {item.kind === 'export' && item.from && <span className="dim">· a copy of {item.from}</span>}
              {item.kind === 'web' && <span className="dim">· pictures from the web</span>}
            </p>
          )}
        </div>
        <div className="md-actions">
          <button className="ghost sm" onClick={again} disabled={scan?.state === 'running'} title="Read every picture and label file again">Check again</button>
          {item.kind === 'web' && onAutoLabel && <button className="primary sm" onClick={() => onAutoLabel(item.ref, s?.names ?? item.names ?? [], item.words)}><Icon name="spark" size={12} /> Label with Auto-label</button>}
          {s && !item.nolabels && <button className="secondary sm" onClick={() => onBenchmark(item.ref)}>Benchmark models on it</button>}
          {s && !item.nolabels && <button className="secondary sm" onClick={onTrain}>Train</button>}
          {(item.kind === 'export' || item.kind === 'web') && <button className="ghost sm" onClick={del}>{item.kind === 'web' ? 'Delete' : 'Delete this copy'}</button>}
          {onForget && <button className="ghost sm" onClick={onForget} title="Remove it from this list (nothing is deleted)">Remove from list</button>}
        </div>
      </header>
      {err && <p className="notice err">{err}</p>}
      {scan?.state === 'running' && (
        <div className="md-scan">
          <b>Reading the dataset</b>
          <div className="ds-track"><i style={{ width: `${Math.round((scan.progress ?? 0) * 100)}%` }} /></div>
          <small>{scan.text}</small>
        </div>
      )}
      {scan?.state === 'error' && <p className="notice err">Could not read it: {scan.error}</p>}
      {s && (
        <>
          {s.notes.map(n => <p key={n} className="notice">{n}</p>)}
          <nav className="md-sub" role="tablist">
            {([['overview', 'Overview'], ['details', 'Details'], ['pictures', 'Pictures'], ['health', 'Health check'], ['export', 'Edit and export']] as [Sub, string][]).map(([k, t]) => (
              <button key={k} role="tab" aria-selected={sub === k} className={sub === k ? 'on' : ''} onClick={() => setSub(k)}>
                {t}
                {k === 'health' && (nErr ? <span className="md-badge err">{nErr}</span> : nWarn ? <span className="md-badge warn">{nWarn}</span> : s.issues.some(i => i.severity === 'warning') || (leak.state.report?.crossing ?? 0) > 0 ? <span className="md-badge warn">!</span> : <span className="md-badge ok"><Icon name="check" size={11} /></span>)}
              </button>
            ))}
          </nav>
          {sub === 'overview' && <Overview s={s} onClass={c => showPictures({ cls: s.task === 'classify' ? c.name : String(c.id) })} onSplit={sp => showPictures({ split: sp })} />}
          {sub === 'details' && <DetailsTab s={s} refId={ref} show={showPictures} />}
          {sub === 'pictures' && <Pictures s={s} refId={ref} filter={filter} setFilter={setFilter} nearCount={leak.state.state === 'done' ? leakingIn(leak.state.report) : null} />}
          {sub === 'health' && <Health s={s} onShow={code => showPictures({ issue: code, sort: 'name' })} onExport={() => setSub('export')}
            leakCard={<LeakCheck s={s} refId={ref} leak={leak} onExport={() => setSub('export')} onShow={() => showPictures({ issue: 'near-leak', sort: 'name' })} />} />}
          {sub === 'export' && <Export s={s} refId={ref} leak={leak.state} onOpen={r => { reloadList(); onOpen(r) }} reloadList={reloadList} />}
        </>
      )}
    </>
  )
}

/* ================================================================== overview */
function Legend({ splits }: { splits: string[] }) {
  return <span className="md-legend">{splits.map(sp => <span key={sp}><i style={{ background: spColor(sp) }} />{SPLIT_TITLE[sp] ?? sp}</span>)}</span>
}

export function Overview({ s, onClass, onSplit }: { s: DsSummary; onClass: (c: DsClass) => void; onSplit: (sp: string) => void }) {
  const sids = s.splits.map(x => x.id)
  const cls = s.task === 'classify'
  const [metric, setMetric] = useState<'boxes' | 'images'>(cls ? 'images' : 'boxes')
  const [order, setOrder] = useState<'count' | 'id'>('count')
  const rows = useMemo(() => {
    const r = [...s.classes]
    if (order === 'count') r.sort((a, b) => sum(b[metric]) - sum(a[metric]))
    return r
  }, [s, metric, order])
  const max = Math.max(1, ...rows.map(c => sum(c[metric])))
  const counts = rows.filter(c => c.known).map(c => sum(c[metric])).filter(v => v > 0)
  const imbalance = counts.length > 1 ? Math.max(...counts) / Math.min(...counts) : 1
  return (
    <div className="md-ov">
      <section className="md-card md-wide">
        <header><h3>Splits</h3><Legend splits={sids} /></header>
        <div className="md-splitbar">
          {s.splits.map(sp => sp.images > 0 && (
            <button key={sp.id} style={{ flexGrow: sp.images, background: spColor(sp.id) }} onClick={() => onSplit(sp.id)} title={`${sp.id}: ${n0(sp.images)} pictures`}>
              <span>{sp.id} {pctTxt(sp.images, s.images)}</span>
            </button>
          ))}
        </div>
        <table className="md-table">
          <thead><tr><th>Split</th><th>Pictures</th>{!cls && <><th>With objects</th><th>Background</th><th>No label file</th><th>Objects</th><th>Per picture</th></>}<th>Folder</th></tr></thead>
          <tbody>
            {s.splits.map(sp => (
              <tr key={sp.id}>
                <td><i className="md-sw" style={{ background: spColor(sp.id) }} /><b>{sp.id}</b></td>
                <td>{n0(sp.images)}{sp.unreadable ? <span className="md-err"> ({sp.unreadable} unreadable)</span> : null}</td>
                {!cls && <><td>{n0(sp.labeled)}</td><td>{n0(sp.empty)}</td><td className={sp.nolabel ? 'md-warnc' : ''}>{n0(sp.nolabel)}</td>
                  <td>{n0(sp.boxes)}</td><td>{sp.labeled ? (sp.boxes / Math.max(1, sp.labeled)).toFixed(1) : '–'}</td></>}
                <td className="md-path" title={sp.path}>{sp.path.split('/').map((seg, i) => <span key={i}>{i > 0 && <>/<wbr /></>}{seg}</span>)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="md-card md-wide">
        <header>
          <h3>{cls ? 'Pictures per class' : metric === 'boxes' ? 'Objects per class' : 'Pictures per class'}</h3>
          <Legend splits={sids} />
          <span className="spacer" />
          {!cls && (
            <span className="md-seg">
              <button className={metric === 'boxes' ? 'on' : ''} onClick={() => setMetric('boxes')}>Objects</button>
              <button className={metric === 'images' ? 'on' : ''} onClick={() => setMetric('images')}>Pictures</button>
            </span>
          )}
          <span className="md-seg">
            <button className={order === 'count' ? 'on' : ''} onClick={() => setOrder('count')}>Most first</button>
            <button className={order === 'id' ? 'on' : ''} onClick={() => setOrder('id')}>Class order</button>
          </span>
        </header>
        {imbalance >= 10 && <p className="md-hint">The largest class has {Math.round(imbalance)}× the examples of the smallest.</p>}
        <div className="md-bars" style={{ maxHeight: rows.length > 24 ? 560 : undefined }}>
          {rows.map(c => {
            const tot = sum(c[metric])
            return (
              <button key={`${c.id}-${c.name}`} className={`md-bar${c.known ? '' : ' unknown'}`} onClick={() => onClass(c)}
                title={`${c.name}: ` + sids.map(sp => `${sp} ${n0(c[metric][sp] ?? 0)}`).join(', ') + ' · show the pictures'}>
                <span className="md-bname">{!cls && <em>{c.id >= 0 ? c.id : ''}</em>}{c.name}</span>
                <span className="md-btrack">
                  {sids.map(sp => (c[metric][sp] ?? 0) > 0 && <i key={sp} style={{ width: `${(100 * (c[metric][sp] ?? 0)) / max}%`, background: spColor(sp) }} />)}
                </span>
                <span className="md-bval">{n0(tot)}</span>
              </button>
            )
          })}
        </div>
      </section>

      {!cls && s.boxes > 0 && (
        <>
          <section className="md-card">
            <header><h3>Object sizes</h3><Legend splits={sids} /></header>
            <p className="md-hint">Side of the box in pixels (square root of its area), share of each split’s objects.</p>
            <Hist edges={s.sizes.edges} counts={s.sizes.counts} sids={sids} fmt={(a, b) => (b == null ? `${a}+` : `${a}–${b}`)} />
            <div className="md-coco">
              {sids.map(sp => {
                const c = s.coco[sp] ?? [0, 0, 0]
                const t = c[0] + c[1] + c[2]
                return t > 0 && (
                  <span key={sp}><i className="md-sw" style={{ background: spColor(sp) }} />{sp}: small {pctTxt(c[0], t)} · medium {pctTxt(c[1], t)} · large {pctTxt(c[2], t)}</span>
                )
              })}
              <small className="dim">COCO’s limits: small under 32×32 px, large over 96×96 px.</small>
            </div>
          </section>
          <section className="md-card">
            <header><h3>Objects per picture</h3><Legend splits={sids} /></header>
            <p className="md-hint">Share of each split’s pictures.</p>
            <Hist edges={s.per_image.edges} counts={s.per_image.counts} sids={sids}
              fmt={(a, b) => (b == null ? `${a}+` : b - a === 1 ? `${a}` : `${a}–${b - 1}`)} />
          </section>
          <section className="md-card">
            <header><h3>Box shapes</h3></header>
            <p className="md-hint">Width and height of {n0(s.wh.length)}{s.wh.length < s.boxes ? ' randomly chosen' : ''} boxes, as a share of the picture.</p>
            <Scatter wh={s.wh} />
          </section>
        </>
      )}
      <section className="md-card">
        <header><h3>Picture sizes</h3></header>
        <p className="md-hint">{s.n_resolutions === 1 ? 'Every picture has the same size.' : `${n0(s.n_resolutions)} different sizes; the most common:`}</p>
        <div className="md-res">
          {s.resolutions.map(r => (
            <div key={`${r.w}x${r.h}`}>
              <span>{r.w} × {r.h}</span>
              <span className="md-btrack"><i style={{ width: `${(100 * r.n) / Math.max(1, s.resolutions[0].n)}%`, background: 'var(--sp-train)' }} /></span>
              <span className="md-bval">{n0(r.n)}</span>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}

function Hist({ edges, counts, sids, fmt }: { edges: number[]; counts: Record<string, number[]>; sids: string[]; fmt: (a: number, b: number | null) => string }) {
  const share = sids.map(sp => { const c = counts[sp] ?? []; const t = c.reduce((a, b) => a + b, 0) || 1; return c.map(v => v / t) })
  const max = Math.max(0.01, ...share.flat())
  const used = sids.filter((_, k) => (counts[sids[k]] ?? []).some(v => v > 0))
  const H = 130
  return (
    <div className="md-hist">
      {edges.map((e, i) => (
        <div key={e} className="md-hcol" title={`${fmt(e, edges[i + 1] ?? null)}: ` + used.map(sp => `${sp} ${Math.round(100 * (share[sids.indexOf(sp)][i] ?? 0))}% (${n0(counts[sp]?.[i] ?? 0)})`).join(', ')}>
          <div className="md-hbars" style={{ height: H }}>
            {used.map(sp => {
              const v = share[sids.indexOf(sp)][i] ?? 0
              return <i key={sp} style={{ height: `${(100 * v) / max}%`, background: spColor(sp) }} />
            })}
          </div>
          <small>{fmt(e, edges[i + 1] ?? null)}</small>
        </div>
      ))}
    </div>
  )
}

function Scatter({ wh }: { wh: [number, number, number][] }) {
  const S = 260
  return (
    <svg className="md-scatter" viewBox={`-34 -8 ${S + 44} ${S + 40}`} role="img" aria-label="Box width against height">
      {[0, 0.25, 0.5, 0.75, 1].map(v => (
        <g key={v}>
          <line x1={v * S} x2={v * S} y1={0} y2={S} className="md-grid" />
          <line y1={S - v * S} y2={S - v * S} x1={0} x2={S} className="md-grid" />
          <text x={v * S} y={S + 14} textAnchor="middle">{v}</text>
          <text x={-6} y={S - v * S + 3} textAnchor="end">{v}</text>
        </g>
      ))}
      {wh.map(([w, h], i) => <circle key={i} cx={w * S} cy={S - h * S} r={1.6} className="md-dot" />)}
      <text x={S / 2} y={S + 30} textAnchor="middle" className="md-axis">width</text>
      <text x={-26} y={S / 2} textAnchor="middle" className="md-axis" transform={`rotate(-90 -26 ${S / 2})`}>height</text>
    </svg>
  )
}

/* ================================================================== pictures */
function Boxes({ boxes, names, hi, labels, polys, kpts, kshape }: { boxes: number[][]; names: string[]; hi?: string; labels?: boolean; polys?: Record<string, number[]>; kpts?: Record<string, number[]>; kshape?: number[] | null }) {
  return (
    <svg className="md-ov-svg" viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">
      {boxes.map((b, i) => {
        const [c, x, y, w, h] = b
        const on = hi === undefined || hi === '' || String(c) === hi
        const poly = polys?.[String(i)]
        const kp = kpts?.[String(i)]
        const d = kshape?.[1] ?? 2
        return (
          <g key={i} className={on ? 'on' : 'off'}>
            {poly ? <polygon points={poly.reduce<string[]>((acc, v, k) => (k % 2 ? acc : [...acc, `${v * 1000},${poly[k + 1] * 1000}`]), []).join(' ')} />
              : <rect x={(x - w / 2) * 1000} y={(y - h / 2) * 1000} width={w * 1000} height={h * 1000} />}
            {kp && Array.from({ length: Math.floor(kp.length / d) }, (_, k) => (d === 3 && kp[k * 3 + 2] === 0 ? null :
              <circle key={k} cx={kp[k * d] * 1000} cy={kp[k * d + 1] * 1000} r={6} className="kp" />))}
            {labels && <text x={(x - w / 2) * 1000 + 4} y={Math.max(0, (y - h / 2) * 1000) + 22}>{names[c] ?? `#${c}`}</text>}
          </g>
        )
      })}
    </svg>
  )
}

const ROW_H = { s: 120, m: 170, l: 240 }

export function Pictures({ s, refId, filter, setFilter, nearCount }: { s: DsSummary; refId: string; filter: PicFilter; setFilter: (f: PicFilter) => void; nearCount?: number | null }) {
  const [items, setItems] = useState<DsPic[]>([])
  const [total, setTotal] = useState(0)
  const [busy, setBusy] = useState(false)
  const [size, setSize] = useState<'s' | 'm' | 'l'>('m')
  const [labels, setLabels] = useState(false)
  const [showBoxes, setShowBoxes] = useState(true)
  const [open, setOpen] = useState<number | null>(null)
  const [q, setQ] = useState(filter.q)
  const cls = s.task === 'classify'
  const load = useCallback(async (offset: number) => {
    setBusy(true)
    try {
      const r = await api.mydataPictures({ ref: refId, split: filter.split, cls: filter.cls, issue: filter.issue, sort: filter.sort, q: filter.q, offset, limit: 80 })
      setTotal(r.total)
      setItems(old => (offset ? [...old, ...r.items] : r.items))
    } finally { setBusy(false) }
  }, [refId, filter])
  useEffect(() => { load(0) }, [load])
  useEffect(() => { const t = setTimeout(() => { if (q !== filter.q) setFilter({ ...filter, q }) }, 350); return () => clearTimeout(t) }, [q]) // eslint-disable-line react-hooks/exhaustive-deps
  const upd = (k: Partial<PicFilter>) => setFilter({ ...filter, ...k })
  const H = ROW_H[size]
  const issuesHere = s.issues.filter(i => PER_PICTURE.has(i.code))
  return (
    <div className="md-pics">
      <div className="md-filters">
        <label>Split<select value={filter.split} onChange={e => upd({ split: e.target.value })}>
          <option value="">All</option>{s.splits.map(sp => <option key={sp.id} value={sp.id}>{sp.id} ({n0(sp.images)})</option>)}</select></label>
        <label>Class<select value={filter.cls} onChange={e => upd({ cls: e.target.value })}>
          <option value="">All</option>
          {s.classes.map(c => <option key={`${c.id}-${c.name}`} value={cls ? c.name : String(c.id)}>{cls ? '' : `${c.id} · `}{c.name} ({n0(sum(c.images))})</option>)}
        </select></label>
        <label>Problem<select value={filter.issue} onChange={e => upd({ issue: e.target.value })}>
          <option value="">Any picture</option>{issuesHere.map(i => <option key={i.code} value={i.code}>{i.title} ({n0(i.count)})</option>)}
          {(nearCount || filter.issue === 'near-leak') ? <option value="near-leak">Near-copy of a picture in an earlier split{nearCount != null ? ` (${n0(nearCount)})` : ''}</option> : null}</select></label>
        <label>Order<select value={filter.sort} onChange={e => upd({ sort: e.target.value })}>
          <option value="name">By name</option>
          {!cls && <><option value="boxes">Most objects first</option><option value="few">Fewest objects first</option><option value="small">Smallest object first</option></>}
          <option value="issues">Problems first</option><option value="random">Shuffled</option>
        </select></label>
        <label className="md-q">Name<input value={q} onChange={e => setQ(e.target.value)} placeholder="part of the file name" /></label>
        <span className="spacer" />
        {!cls && <label className="md-tog"><input type="checkbox" checked={showBoxes} onChange={e => setShowBoxes(e.target.checked)} /> Boxes</label>}
        {!cls && <label className="md-tog"><input type="checkbox" checked={labels} onChange={e => setLabels(e.target.checked)} /> Class names</label>}
        <span className="md-seg">{(['s', 'm', 'l'] as const).map(k => <button key={k} className={size === k ? 'on' : ''} onClick={() => setSize(k)}>{k.toUpperCase()}</button>)}</span>
      </div>
      <p className="md-count">{busy && !items.length ? 'Loading…' : `${n0(total)} picture${total === 1 ? '' : 's'}`}{filter.issue && (filter.issue === 'near-leak' ? ' with a near-copy in an earlier split' : ` with “${s.issues.find(i => i.code === filter.issue)?.title.toLowerCase() ?? filter.issue}”`)}
        {(filter.split || filter.cls || filter.issue || filter.q) && <button className="link" onClick={() => { setQ(''); setFilter({ split: '', cls: '', issue: '', sort: filter.sort, q: '' }) }}>Show all</button>}</p>
      <div className="md-grid">
        {items.map((p, i) => {
          const ar = p.w && p.h ? Math.min(2.6, Math.max(0.45, p.w / p.h)) : 1
          const W = Math.round(H * ar)
          const tw = [160, 320, 480, 640].find(v => v >= W * (window.devicePixelRatio || 1)) ?? 640
          return (
            <button key={`${p.s}/${p.n}`} className="md-pic" style={{ width: W }} onClick={() => setOpen(i)}>
              <span className="md-thumb" style={{ height: H }}>
                {p.w ? <img loading="lazy" src={api.mydataImage(refId, p.s, p.n, tw)} alt="" /> : <span className="md-broken">cannot be opened</span>}
                {showBoxes && p.b && p.w && <Boxes boxes={p.b} names={s.names} hi={filter.cls} labels={labels && H >= 160} />}
              </span>
              <span className="md-cap">
                <i className="md-sw" style={{ background: spColor(p.s) }} title={p.s} />
                <span className="md-cname" title={p.n}>{p.n}</span>
                <span className="md-cn">{cls ? p.c : `${p.b?.length ?? 0}`}</span>
                {p.i.filter(c => c !== 'empty').length > 0 && <span className={`md-dotflag ${sevOf(s, p.i)}`} title={p.i.map(c => s.issues.find(x => x.code === c)?.title ?? c).join('\n')} />}
              </span>
            </button>
          )
        })}
      </div>
      {items.length < total && <div className="md-more"><button className="secondary" disabled={busy} onClick={() => load(items.length)}>{busy ? 'Loading…' : `Show more (${n0(total - items.length)} left)`}</button></div>}
      {open != null && items[open] && <PictureView s={s} refId={refId} pic={items[open]} onClose={() => setOpen(null)} hi={filter.cls}
        onPrev={open > 0 ? () => setOpen(open - 1) : undefined} onNext={open < items.length - 1 ? () => setOpen(open + 1) : (items.length < total ? () => { load(items.length).then(() => setOpen(open + 1)) } : undefined)} />}
    </div>
  )
}

function sevOf(s: DsSummary, codes: string[]) {
  const sev = codes.map(c => s.issues.find(x => x.code === c)?.severity ?? 'info')
  return sev.includes('error') ? 'err' : sev.includes('warning') ? 'warn' : 'info'
}

function PictureView({ s, refId, pic, onClose, onPrev, onNext, hi }: { s: DsSummary; refId: string; pic: DsPic; onClose: () => void; onPrev?: () => void; onNext?: () => void; hi?: string }) {
  const [d, setD] = useState<DsPicDetail | null>(null)
  const [labels, setLabels] = useState(true)
  useEffect(() => {
    setD(null)
    api.mydataPicture(refId, pic.s, pic.n).then(setD).catch(() => setD(null))
  }, [refId, pic.s, pic.n])
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
      else if (e.key === 'ArrowLeft' && onPrev) onPrev()
      else if (e.key === 'ArrowRight' && onNext) onNext()
    }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose, onPrev, onNext])
  const ar = pic.w && pic.h ? pic.w / pic.h : 1
  const counts: Record<string, number> = {}
  for (const b of d?.boxes ?? pic.b ?? []) counts[s.names[b[0]] ?? `#${b[0]}`] = (counts[s.names[b[0]] ?? `#${b[0]}`] ?? 0) + 1
  return (
    <div className="modal-back md-viewer" role="dialog" aria-modal="true" onClick={onClose}>
      <div className="md-vbox" onClick={e => e.stopPropagation()}>
        <div className="md-vimg">
          {pic.w ? (
            <span className="md-vframe" style={{ aspectRatio: `${ar}`, width: `min(100cqw, ${ar.toFixed(4)} * 100cqh)` }}>
              <img src={api.mydataImage(refId, pic.s, pic.n, 1600)} alt={pic.n} />
              {(d?.boxes ?? pic.b) && <Boxes boxes={(d?.boxes ?? pic.b)!} names={s.names} labels={labels} hi={hi} polys={d?.polys} kpts={d?.kpts} kshape={s.kpt} />}
            </span>
          ) : <span className="md-broken">This picture cannot be opened.</span>}
          {onPrev && <button className="md-nav prev" onClick={onPrev} aria-label="Previous picture">‹</button>}
          {onNext && <button className="md-nav next" onClick={onNext} aria-label="Next picture">›</button>}
        </div>
        <aside className="md-vside">
          <header><h3 title={pic.n}>{pic.n}</h3><button className="ghost sm" onClick={onClose}>Close</button></header>
          <p className="md-facts"><span><i className="md-sw" style={{ background: spColor(pic.s) }} />{pic.s}</span>{pic.w && <span>{pic.w} × {pic.h} px</span>}{d && <span>{(d.bytes / 1024).toFixed(0)} KB</span>}</p>
          {s.task === 'classify' ? <p>Class: <b>{pic.c}</b></p> : (
            <>
              <label className="md-tog"><input type="checkbox" checked={labels} onChange={e => setLabels(e.target.checked)} /> Class names on the picture</label>
              <h4>{(d?.boxes ?? pic.b ?? []).length} objects</h4>
              <ul className="md-clist">{Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([k, v]) => <li key={k}><span>{k}</span><b>{v}</b></li>)}</ul>
            </>
          )}
          {pic.i.length > 0 && (
            <>
              <h4>Found</h4>
              <ul className="md-ilist">
                {pic.i.map(c => { const x = s.issues.find(y => y.code === c); return <li key={c} className={`sev-${x?.severity ?? 'info'}`}><b>{x?.title ?? c}</b><span>{x?.hint}</span></li> })}
              </ul>
              {pic.d && pic.d.length > 0 && <p className="md-small">Same picture: {pic.d.join(', ')}</p>}
            </>
          )}
          <h4>Files</h4>
          <p className="md-small"><code>{d?.path ?? '…'}</code></p>
          {d?.label_file && <p className="md-small"><code>{d.label_file}</code></p>}
          {d?.lines && (
            <details className="md-lines">
              <summary>Label file ({d.lines.length} lines{d.bad ? `, ${d.bad} unreadable` : ''})</summary>
              <pre>{d.lines.join('\n') || '(empty)'}</pre>
            </details>
          )}
          {d && d.lines === null && s.task !== 'classify' && <p className="md-small dim">No label file.</p>}
        </aside>
      </div>
    </div>
  )
}

/* ================================================================== health */
/* ================================================================== near-identical pictures across the splits */
interface LeakHook { state: DsLeak; threshold: number; setThreshold: (n: number) => void; start: () => void }

/** The leakage check of one dataset: its last result (kept by the server while it runs), and a way to run it again. */
function useLeak(ref: string): LeakHook {
  const [state, setState] = useState<DsLeak>({ state: 'idle' })
  const [threshold, setThreshold] = useState(5)
  const timer = useRef<number>()
  const follow = useCallback((first: DsLeak) => {
    window.clearTimeout(timer.current)
    setState(first)
    if (first.threshold != null) setThreshold(first.threshold)
    if (first.state !== 'running') return
    const poll = () => api.mydataLeak(ref).then(st => {
      setState(st)
      if (st.state === 'running') timer.current = window.setTimeout(poll, 700)
    }).catch(() => undefined)
    timer.current = window.setTimeout(poll, 500)
  }, [ref])
  useEffect(() => {
    api.mydataLeak(ref).then(follow).catch(() => undefined)
    return () => window.clearTimeout(timer.current)
  }, [ref, follow])
  const start = () => { api.mydataLeakStart(ref, threshold).then(follow).catch(e => setState({ state: 'error', error: (e as Error).message })) }
  return { state, threshold, setThreshold, start }
}

const leakingIn = (r: DsLeak['report']) => Object.values(r?.leaking ?? {}).reduce((a, b) => a + b, 0)

function LeakCheck({ s, refId, leak, onExport, onShow }: { s: DsSummary; refId: string; leak: LeakHook; onExport: () => void; onShow: () => void }) {
  const [more, setMore] = useState(false)
  const st = leak.state
  const r = st.state === 'done' ? st.report : null
  const changed = r && r.threshold !== leak.threshold
  const exact = s.issues.find(i => i.code === 'leak')?.count ?? 0
  return (
    <section className={`md-card md-leak${r ? (r.crossing ? ' warn' : ' ok') : ''}`}>
      <header>
        <h3>Near-identical pictures across the splits</h3>
        <span className="md-hint">Leakage check</span>
      </header>
      <p className="md-small">The health check finds byte-identical files only{exact ? ` (${n0(exact)} here)` : ''}. Frames of one video, re-encoded or slightly
        shifted copies are found here: each picture is reduced to a 64-bit difference hash, and pictures whose hashes differ in at most the
        chosen number of bits form one group. A group with pictures in two splits is a leak — the model is scored on what it has practically seen.</p>
      <div className="md-leakrow">
        <label>At most
          <select value={leak.threshold} onChange={e => leak.setThreshold(+e.target.value)} disabled={st.state === 'running'}>
            {Array.from({ length: 13 }, (_, i) => i).map(v => <option key={v} value={v}>{v}</option>)}
          </select>
          bits different <span className="dim">(0: identical only · 5: frames of one clip, as in the LuggageDataset v6i paper · 10+: also similar scenes)</span>
        </label>
        <button className={r && !changed ? 'secondary sm' : 'primary sm'} disabled={st.state === 'running'} onClick={leak.start}>
          <Icon name="search" size={13} /> {st.state === 'running' ? 'Checking…' : r ? (changed ? `Check with ${leak.threshold} bits` : 'Check again') : 'Check for near-identical pictures'}
        </button>
      </div>
      {st.state === 'idle' && !r && <p className="md-small dim">The first check reads every picture once ({n0(s.images)} pictures); later checks, also with another number of bits, use the stored results.</p>}
      {st.state === 'running' && <div className="md-job"><div className="ds-track"><i style={{ width: `${Math.round((st.progress ?? 0) * 100)}%` }} /></div><small>{st.text}</small></div>}
      {st.state === 'error' && <p className="notice err">{st.error}</p>}
      {r && (
        <>
          <p className="md-leakverdict">
            {r.crossing
              ? <><b>{n0(r.crossing)}</b> {r.crossing === 1 ? 'group crosses' : 'groups cross'} a split: {Object.entries(r.leaking).map(([k, v]) => <span key={k} className="md-sp"><i className="md-sw" style={{ background: spColor(k) }} />{n0(v)} in {k}</span>)} have a near-copy in an earlier split.</>
              : <><Icon name="check" size={14} /> No group of near-identical pictures crosses a split{r.threshold ? ` (up to ${r.threshold} bits)` : ''}.</>}
          </p>
          <p className="md-small">
            {n0(r.pictures)} pictures in <b>{n0(r.groups)}</b> groups: {n0(r.singletons)} pictures alone, the largest group {n0(r.largest)}, on average {r.mean}.
            {Object.keys(r.pairs).length > 0 && <> Shared: {Object.entries(r.pairs).map(([k, v]) => `${k} ${n0(v)}`).join(' · ')}.</>}
            {Object.values(r.within).some(v => v > 0) && <> Inside a split, near-copies add {Object.entries(r.within).filter(([, v]) => v).map(([k, v]) => `${n0(v)} in ${k}`).join(', ')} pictures that say little new.</>}
            {r.unhashed > 0 && <> {n0(r.unhashed)} pictures could not be read.</>}
          </p>
          {r.crossing > 0 && (
            <>
              <p className="md-small"><button className="link" onClick={onShow}>Show the {n0(leakingIn(r))} pictures</button> with a near-copy in an earlier split.
                Fix it in <button className="link" onClick={onExport}>Edit and export</button>: keep the splits and leave these pictures out, or split
                again with every group kept in one split. The dataset itself is not changed.</p>
              <div className="md-leakgroups">
                {r.examples.slice(0, more ? 40 : 6).map((g, gi) => (
                  <figure key={gi} className="md-leakgroup">
                    <div>{g.pictures.map(p => (
                      <span key={`${p.s}/${p.n}`} className="md-leakpic" title={`${p.s}/${p.n}`}>
                        <img src={api.mydataImage(refId, p.s, p.n, 160)} alt={`${p.s} ${p.n}`} loading="lazy" />
                        <i style={{ background: spColor(p.s === 'valid' ? 'val' : p.s) }}>{p.s}</i>
                      </span>
                    ))}</div>
                    <figcaption>{n0(g.size)} pictures{g.splits ? `: ${Object.entries(g.splits).map(([k, v]) => `${n0(v)} ${k}`).join(', ')}` : ''}</figcaption>
                  </figure>
                ))}
              </div>
              {r.examples.length > 6 && <button className="link" onClick={() => setMore(!more)}>{more ? 'Show fewer groups' : `Show ${Math.min(40, r.examples.length) - 6} more groups`}</button>}
            </>
          )}
        </>
      )}
    </section>
  )
}

export function Health({ s, onShow, onExport, leakCard }: { s: DsSummary; onShow: (code: string) => void; onExport?: () => void; leakCard?: ReactNode }) {
  const by = (sev: DsIssue['severity']) => s.issues.filter(i => i.severity === sev)
  const sections: [DsIssue['severity'], string, string][] = [
    ['error', 'Breaks training', 'Ultralytics drops these pictures or their labels.'],
    ['warning', 'Worth checking', 'Training runs, but the results can suffer.'],
    ['info', 'Good to know', ''],
  ]
  if (!s.issues.length) return <div className="md-health"><div className="md-allgood"><Icon name="check" size={20} /> Nothing wrong found in {n0(s.images)} pictures.</div>{leakCard}</div>
  return (
    <div className="md-health">
      {leakCard}
      <p className="md-hint">Read from every picture and label file. The dataset is not changed: fix it in its own tool or on the Manual label page, or write a cleaned
        copy in {onExport ? <button className="link" onClick={onExport}>Edit and export</button> : <>Edit and export on the Datasets page</>}.</p>
      {sections.map(([sev, title, sub]) => by(sev).length > 0 && (
        <section key={sev} className={`md-hsec sev-${sev}`}>
          <h3>{title} <span className="dim">{sub}</span></h3>
          {by(sev).map(i => (
            <article key={i.code} className="md-issue">
              <div className="md-icount">{n0(i.count)}</div>
              <div className="md-ibody">
                <h4>{i.title}</h4>
                <p>{i.hint}{FIX[i.code] ? ` ${FIX[i.code]}` : ''}</p>
                {i.by_split && <p className="md-small">{Object.entries(i.by_split).filter(([, v]) => v).map(([k, v]) => <span key={k} className="md-sp"><i className="md-sw" style={{ background: spColor(k) }} />{k} {n0(v)}</span>)}</p>}
                {i.examples && <p className="md-small md-ex">{i.examples.slice(0, 16).join(' · ')}{i.count > 16 ? ` … and ${i.count - 16} more` : ''}</p>}
              </div>
              {PER_PICTURE.has(i.code) && <button className="secondary sm" onClick={() => onShow(i.code)}>Show the pictures</button>}
            </article>
          ))}
        </section>
      ))}
    </div>
  )
}

/* ================================================================== edit and export */
interface ExportForm {
  out: string; names: Record<string, string>; drop: Record<string, boolean>; mode: 'keep' | 'resplit'; train: number; val: number; test: number; seed: number
  sample: boolean; sampleBy: 'n' | 'percent'; sampleN: number; samplePct: number; balanced: boolean; minPer: number; stratify: boolean
  badMode: 'lines' | 'picture'; clip: boolean; dedupe: boolean; dupImage: boolean; leak: boolean; backgrounds: boolean; link: 'hardlink' | 'copy' | 'symlink'
  group: boolean; nearLeak: boolean; thr: number
}

function Export({ s, refId, leak, onOpen, reloadList }: { s: DsSummary; refId: string; leak: DsLeak; onOpen: (ref: string) => void; reloadList: () => void }) {
  const cls = s.task === 'classify'
  const known = s.classes.filter(c => c.known)
  const [f, setF] = useState<ExportForm>(() => ({
    out: `${s.name}-edit`.replace(/[^\w.-]+/g, '-'), names: {}, drop: {}, mode: 'keep', train: 80, val: 10, test: 10, seed: 0,
    sample: false, sampleBy: 'n', sampleN: Math.max(1, Math.min(1000, Math.round(s.images / 10))), samplePct: 10, balanced: true, minPer: 10, stratify: true,
    badMode: 'lines', clip: true, dedupe: true, dupImage: true, leak: true, backgrounds: true, link: 'hardlink',
    group: true, nearLeak: (leak.report?.crossing ?? 0) > 0, thr: leak.report?.threshold ?? 5,
  }))
  const lr = leak.state === 'done' ? leak.report : null
  const nearOut = lr && lr.threshold === f.thr ? leakingIn(lr) : null
  const [job, setJob] = useState<InstallInfo | null>(null)
  const [err, setErr] = useState('')
  const [warn, setWarn] = useState<string[]>([])
  const upd = (k: Partial<ExportForm>) => setF(o => ({ ...o, ...k }))
  const keyOf = (c: DsClass) => (cls ? c.name : String(c.id))
  const target = (c: DsClass) => (f.drop[keyOf(c)] ? '' : (f.names[keyOf(c)] ?? c.name).trim())
  const newNames = useMemo(() => { const out: string[] = []; for (const c of known) { const t = target(c); if (t && !out.includes(t)) out.push(t) } return out }, [f, s]) // eslint-disable-line react-hooks/exhaustive-deps
  const issue = (code: string) => s.issues.find(i => i.code === code)?.count ?? 0
  const metric = cls ? 'images' : 'boxes'
  const leakOut = Object.entries(s.issues.find(i => i.code === 'leak')?.by_split ?? {}).filter(([k]) => k !== 'train').reduce((a, [, v]) => a + v, 0)
  useEffect(() => {
    if (!job || job.state !== 'running') return
    const t = setInterval(() => api.installGet(job.id).then(j => { setJob(j); if (j.state !== 'running') reloadList() }).catch(() => undefined), 800)
    return () => clearInterval(t)
  }, [job, reloadList])
  const start = async () => {
    setErr(''); setWarn([])
    const classes: Record<string, string> = {}
    s.classes.forEach(c => { if (c.known) classes[keyOf(c)] = target(c) })
    const skip = ['unreadable']
    if (f.badMode === 'picture') skip.push('bad-line', 'bad-class')
    if (f.dupImage) skip.push('dup-image')
    if (f.leak) skip.push('leak')
    try {
      const r = await api.job({
        kind: 'dsexport', ref: refId, out: f.out, classes, skip, clip: f.clip, dedupe: f.dedupe, drop_bad: f.badMode === 'lines',
        backgrounds: f.backgrounds, link: f.link,
        sample: f.sample ? { ...(f.sampleBy === 'n' ? { n: f.sampleN } : { percent: f.samplePct }), seed: f.seed, balanced: f.balanced, min_per_class: f.minPer, per_split: f.mode === 'keep' } : undefined,
        split: f.mode === 'keep' ? { mode: 'keep' } : { mode: 'resplit', train: f.train / 100, val: f.val / 100, test: f.test / 100, seed: f.seed, stratify: f.stratify },
        near: { threshold: f.thr, group: f.mode === 'resplit' && f.group, skip_leak: f.mode === 'keep' && f.nearLeak, audit: !!lr || (f.mode === 'resplit' ? f.group : f.nearLeak) },
      })
      setWarn(r.warnings ?? [])
      setJob(r)
    } catch (e) { setErr((e as Error).message) }
  }
  const step = job?.steps?.[0]
  const result = job?.result as { ref?: string } | null | undefined
  const merged = (c: DsClass) => { const t = target(c); return t && known.some(o => o !== c && target(o) === t) }
  const sampleBad = f.sample && (f.sampleBy === 'n' ? !(f.sampleN >= 1) : !(f.samplePct > 0 && f.samplePct <= 100))
  const sampleCount = !f.sample ? s.images : Math.min(s.images, f.sampleBy === 'n' ? f.sampleN : Math.round(s.images * f.samplePct / 100))
  const resplitBad = f.mode === 'resplit' && (f.train <= 0 || f.train + f.val + f.test !== 100)
  return (
    <div className="md-export">
      <section className="md-card md-wide">
        <header><h3>Classes</h3><span className="md-hint">Type a new name to rename a class; give two classes the same name to merge them; untick to drop a class.</span></header>
        <div className="md-ctable">
          <div className="md-crow head"><span>Keep</span><span>#</span><span>Class</span><span>{cls ? 'Pictures' : 'Objects'}</span><span>New name</span><span /></div>
          {known.map(c => (
            <div key={keyOf(c)} className={`md-crow${f.drop[keyOf(c)] ? ' dropped' : ''}`}>
              <span><input type="checkbox" checked={!f.drop[keyOf(c)]} onChange={e => upd({ drop: { ...f.drop, [keyOf(c)]: !e.target.checked } })} aria-label={`keep ${c.name}`} /></span>
              <span className="dim">{c.id}</span>
              <span>{c.name}</span>
              <span>{n0(sum(c[metric]))}</span>
              <span><input value={f.names[keyOf(c)] ?? c.name} disabled={!!f.drop[keyOf(c)]} onChange={e => upd({ names: { ...f.names, [keyOf(c)]: e.target.value } })} /></span>
              <span className="md-note">{f.drop[keyOf(c)] ? (cls ? 'its pictures are left out' : 'its objects are removed') : merged(c) ? `merged into “${target(c)}”` : target(c) !== c.name ? 'renamed' : ''}</span>
            </div>
          ))}
        </div>
        <p className="md-small">{known.length} classes → <b>{newNames.length}</b>: {newNames.slice(0, 20).join(', ')}{newNames.length > 20 ? ' …' : ''}</p>
        <p className="md-small"><button className="link" onClick={() => upd({ names: {}, drop: {} })}>Reset the classes</button> · <button className="link" onClick={() => upd({ drop: Object.fromEntries(known.map(c => [keyOf(c), true])) })}>Untick all</button></p>
      </section>

      <section className="md-card">
        <header><h3>Random subsample</h3></header>
        <label className="md-check"><input type="checkbox" checked={f.sample} onChange={e => upd({ sample: e.target.checked })} /> Take only a random part of the pictures <span className="dim">({n0(s.images)} now)</span></label>
        {f.sample && (
          <div className="md-sample">
            <label className="md-opt"><input type="radio" checked={f.sampleBy === 'n'} onChange={() => upd({ sampleBy: 'n' })} /> A number of pictures:
              <input type="number" min={1} max={s.images} value={f.sampleN} disabled={f.sampleBy !== 'n'} onChange={e => upd({ sampleN: Math.max(1, Math.min(s.images, Number(e.target.value))) })} /></label>
            <label className="md-opt"><input type="radio" checked={f.sampleBy === 'percent'} onChange={() => upd({ sampleBy: 'percent' })} /> A share of them:
              <input type="number" min={1} max={100} value={f.samplePct} disabled={f.sampleBy !== 'percent'} onChange={e => upd({ samplePct: Math.max(1, Math.min(100, Number(e.target.value))) })} /> %</label>
            <label className="md-opt"><input type="checkbox" checked={f.balanced} onChange={e => upd({ balanced: e.target.checked })} /> Make sure every class is in it, at least
              <input type="number" min={1} max={1000} value={f.minPer} disabled={!f.balanced} onChange={e => upd({ minPer: Math.max(1, Number(e.target.value)) })} /> pictures each</label>
            <label className="md-opt">Seed <input type="number" value={f.seed} onChange={e => upd({ seed: Number(e.target.value) })} /></label>
            {sampleBad && <p className="md-err">Give a number of pictures, or a share between 1 and 100.</p>}
            <p className="md-small"><b>{n0(sampleCount)}</b> of {n0(s.images)} pictures. {f.mode === 'keep'
              ? <>The same share is taken from every split ({s.splits.map(x => `${x.id} ≈ ${n0(Math.max(1, Math.round(x.images * sampleCount / Math.max(1, s.images))))}`).join(', ')}), so the splits keep their proportions.</>
              : <>They are picked from all the splits together and then split again as set under Splits.</>} The same seed picks the same pictures again. Without the class guarantee, rare classes may be missing.</p>
          </div>
        )}
      </section>

      <section className="md-card">
        <header><h3>Splits</h3></header>
        <label className="md-radio"><input type="radio" checked={f.mode === 'keep'} onChange={() => upd({ mode: 'keep' })} /> Keep the splits as they are ({s.splits.map(x => `${x.id} ${n0(x.images)}`).join(', ')})</label>
        <label className="md-radio"><input type="radio" checked={f.mode === 'resplit'} onChange={() => upd({ mode: 'resplit' })} /> Mix all the pictures and split them again</label>
        {f.mode === 'resplit' && (
          <div className="md-ratio">
            {(['train', 'val', 'test'] as const).map(k => (
              <label key={k}><i className="md-sw" style={{ background: spColor(k) }} />{k}<input type="number" min={0} max={100} value={f[k]} onChange={e => upd({ [k]: Math.max(0, Math.min(100, Number(e.target.value))) } as Partial<ExportForm>)} />%</label>
            ))}
            <div className="md-presets">
              {([[80, 10, 10], [70, 20, 10], [70, 15, 15], [90, 5, 5], [80, 20, 0]] as const).map(([a, b, c]) => (
                <button key={`${a}${b}${c}`} className={f.train === a && f.val === b && f.test === c ? 'on' : ''} onClick={() => upd({ train: a, val: b, test: c })}>{a} / {b} / {c}</button>
              ))}
            </div>
            <label>seed<input type="number" value={f.seed} onChange={e => upd({ seed: Number(e.target.value) })} /></label>
            <label className="md-opt"><input type="checkbox" checked={f.stratify} onChange={e => upd({ stratify: e.target.checked })} /> Every class in each part, in proportion <span className="dim">(otherwise a plain random split)</span></label>
            <label className="md-opt"><input type="checkbox" checked={f.group} onChange={e => upd({ group: e.target.checked })} /> Keep near-identical pictures together: a leakage-free split</label>
            {f.group && (
              <p className="md-small">Pictures whose 64-bit difference hashes differ in at most
                <select className="md-inline" value={f.thr} onChange={e => upd({ thr: +e.target.value })}>{Array.from({ length: 13 }, (_, i) => i).map(v => <option key={v} value={v}>{v}</option>)}</select>
                bits form a group, and every group goes into one split, so frames of one video never land in both train and test. The groups are placed largest
                first, each into the part furthest below its share{f.stratify ? ' of pictures and of each class' : ' of pictures'}. The new dataset is checked afterwards: the job log says how many groups still cross a split (0 = leakage-free).
                {lr && lr.threshold === f.thr && <> The check found {n0(lr.groups)} groups here, the largest of {n0(lr.largest)} pictures.</>}</p>
            )}
            {resplitBad && <p className="md-err">The three parts must add up to 100, with some training.</p>}
            <p className="md-small">A fixed random pick: the same seed gives the same split again.</p>
          </div>
        )}
      </section>

      <section className="md-card">
        <header><h3>Clean up</h3></header>
        {issue('unreadable') > 0 && <p className="md-small">{issue('unreadable')} pictures that cannot be opened are always left out.</p>}
        {!cls && (
          <>
            <label className="md-radio"><input type="radio" checked={f.badMode === 'lines'} onChange={() => upd({ badMode: 'lines' })} /> Broken lines and unknown class numbers: drop just those lines <span className="dim">({issue('bad-line') + issue('bad-class')} pictures)</span></label>
            <label className="md-radio"><input type="radio" checked={f.badMode === 'picture'} onChange={() => upd({ badMode: 'picture' })} /> … leave those pictures out</label>
            <label className="md-check"><input type="checkbox" checked={f.clip} onChange={e => upd({ clip: e.target.checked })} /> Clip boxes to the picture <span className="dim">({issue('outside')})</span></label>
            <label className="md-check"><input type="checkbox" checked={f.dedupe} onChange={e => upd({ dedupe: e.target.checked })} /> Keep one box of each double label <span className="dim">({issue('dup-box')})</span></label>
            <label className="md-check"><input type="checkbox" checked={f.backgrounds} onChange={e => upd({ backgrounds: e.target.checked })} /> Keep pictures with no object (background)</label>
          </>
        )}
        <label className="md-check"><input type="checkbox" checked={f.dupImage} onChange={e => upd({ dupImage: e.target.checked })} /> Keep one copy of identical pictures <span className="dim">({issue('dup-image')})</span></label>
        <label className="md-check"><input type="checkbox" checked={f.leak} onChange={e => upd({ leak: e.target.checked })} /> Leave out the val / test copies of training pictures <span className="dim">({leakOut})</span></label>
        {f.mode === 'keep' && (
          <>
            <label className="md-check"><input type="checkbox" checked={f.nearLeak} onChange={e => upd({ nearLeak: e.target.checked })} /> Also leave out val / test pictures that are near-identical to a picture of an earlier split
              <span className="dim"> ({nearOut != null ? n0(nearOut) : 'run the check in Health check to see how many'})</span></label>
            {f.nearLeak && (
              <p className="md-small md-indent">Up to
                <select className="md-inline" value={f.thr} onChange={e => upd({ thr: +e.target.value })}>{Array.from({ length: 13 }, (_, i) => i).map(v => <option key={v} value={v}>{v}</option>)}</select>
                bits different. A group keeps its pictures in the first split it appears in (train, then val, then test).</p>
            )}
          </>
        )}
        {f.mode === 'resplit' && f.group && <p className="md-small dim">New splits keep near-identical pictures together (see Splits), so there is nothing to leave out here.</p>}
      </section>

      <section className="md-card md-wide">
        <header><h3>Write the new dataset</h3></header>
        <div className="md-outrow">
          <label>Name<input value={f.out} onChange={e => upd({ out: e.target.value.replace(/[^\w.-]+/g, '-') })} /></label>
          <label>Pictures<select value={f.link} onChange={e => upd({ link: e.target.value as ExportForm['link'] })}>
            <option value="hardlink">Hard links: no extra space (copies when on another disk)</option>
            <option value="copy">Copies</option>
            <option value="symlink">Links to the originals</option>
          </select></label>
          <button className="primary" disabled={!f.out || !newNames.length || resplitBad || sampleBad || job?.state === 'running'} onClick={start}>Write {f.out || 'it'}</button>
        </div>
        <p className="md-small">Into <code>datasets/exports/{f.out}/</code> with its own data.yaml. {s.name} itself is not changed. The new dataset appears in this list and on the Train page.</p>
        {err && <p className="notice err">{err}</p>}
        {warn.map(w => <p key={w} className="notice">{w}</p>)}
        {job && (
          <div className="md-job">
            {job.state === 'running' && <><div className="ds-track"><i style={{ width: `${Math.round((step?.progress ?? 0) * 100)}%` }} /></div><small>{step?.detail || 'Starting…'}</small></>}
            {job.state === 'done' && <p className="md-ok"><Icon name="check" size={14} /> Written. {result?.ref && <button className="link" onClick={() => onOpen(result.ref!)}>Open {f.out}</button>}</p>}
            {job.state === 'error' && <p className="notice err">{(job.error ?? 'It stopped.').split('\n').slice(-3).join(' ')}</p>}
            {job.log && job.log.length > 0 && job.state !== 'running' && <pre className="md-log">{job.log.filter(l => !String(l).startsWith('@@')).slice(-6).join('\n')}</pre>}
          </div>
        )}
      </section>
    </div>
  )
}
