import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { Family, ModelStats, Task } from '../types'
import { Icon } from './ui'

/** Families from the oldest release to the newest. */
export function byRelease(families: Family[]): Family[] {
  const key = (f: Family) => f.released ?? `${f.year ?? 9999}-01`
  return families.map((f, i) => ({ f, i })).sort((a, b) => key(a.f).localeCompare(key(b.f)) || a.i - b.i).map(x => x.f)
}

const KINDS: { k: Task; label: string; icon: string; groups: string[] }[] = [
  { k: 'detect', label: 'Object detection', icon: 'kdet', groups: ['YOLO', 'Detection transformers', 'Two-stage (R-CNN)', 'One-stage'] },
  { k: 'segment', label: 'Segmentation', icon: 'kseg', groups: ['YOLO', 'Two-stage (R-CNN)'] },
  { k: 'pose', label: 'Pose', icon: 'kpose', groups: ['YOLO', 'Two-stage (R-CNN)'] },
  { k: 'classify', label: 'Image classification', icon: 'kcls', groups: ['YOLO', 'Classic CNNs', 'Efficient CNNs', 'Vision transformers'] },
]
// words that find every model of a kind in the search ("mask" finds YOLOv8n-seg too)
const KEYWORDS: Record<Task, string> = { detect: 'boxes detection detect', segment: 'masks segmentation segment seg', pose: 'pose keypoints', classify: 'classify classification classes cls imagenet image classification' }
const KIND_WORD: Record<Task, string> = { detect: 'detection', segment: 'segmentation', pose: 'pose', classify: 'classification' }
const SOON = 'Not available yet'

/** The published numbers shown for each kind of model; the first one is the main score. */
const COLS: Record<Task, { key: keyof ModelStats; label: string; unit: string; hint: string }[]> = {
  detect: [{ key: 'map', label: 'mAP', unit: 'mAP', hint: 'COCO val mAP50-95 (boxes), as published' }],
  segment: [{ key: 'mask', label: 'Mask mAP', unit: 'mask mAP', hint: 'COCO val mAP50-95 of the masks, as published' }, { key: 'map', label: 'Box mAP', unit: 'box mAP', hint: 'COCO val mAP50-95 of the boxes' }],
  pose: [{ key: 'pose', label: 'Pose mAP', unit: 'pose mAP', hint: 'COCO val keypoint mAP50-95, as published' }],
  classify: [{ key: 'top1', label: 'Top-1', unit: '% top-1', hint: 'ImageNet-1k top-1 accuracy (%), as published' }, { key: 'top5', label: 'Top-5', unit: '% top-5', hint: 'ImageNet-1k top-5 accuracy (%)' }],
}

interface Line { id: string; title: string; year?: number; group: string; fams: Family[]; planned: boolean; ready: boolean; note?: string | null }
interface Row { m: string; f: Family }

const famTask = (f: Family): Task => (f.task ?? 'detect') as Task
const metric = (r: Row, k: Task) => r.f.stats?.[r.m]?.[COLS[k][0].key] as number | undefined

/** One row per architecture: YOLOv8 holds its box, mask, pose and class models (catalog `line`). */
function linesFor(all: Family[], kind: Task): Line[] {
  const byLine = new Map<string, Family[]>()
  for (const f of all) {
    const id = f.line ?? f.family
    byLine.set(id, [...(byLine.get(id) ?? []), f])
  }
  const out: Line[] = []
  for (const [id, fams] of byLine) {
    const mine = fams.filter(f => famTask(f) === kind)
    if (!mine.length) continue
    const head = fams.find(f => f.family === id) ?? mine[0]
    const planned = mine.every(f => f.planned)
    out.push({ id, title: head.title, year: head.year ?? mine[0].year, group: planned ? SOON : mine[0].group ?? 'Other', fams: mine,
      planned, ready: mine.some(f => f.ready), note: mine[0].note })
  }
  return out
}

const num = (v: number | undefined, d = 1) => (v == null ? '' : v >= 100 ? v.toFixed(0) : v.toFixed(d))
/** The part of each name that tells the sizes apart: yolo11n -> n, efficientnet-b3 -> b3, vgg16-bn -> 16-bn. */
function shortNames(models: string[]): Record<string, string> {
  const core = models.map(m => m.replace(/-(seg|pose|cls)$/, ''))
  if (core.length < 2) return Object.fromEntries(models.map(m => [m, m]))
  let n = 0
  while (core.every(c => c[n] !== undefined && c[n] === core[0][n])) n++
  let pre = core[0].slice(0, n)
  while (/\d$/.test(pre) && core.some(c => /\d/.test(c[pre.length] ?? ''))) pre = pre.slice(0, -1)   // vgg1|1, vgg1|6 -> vgg|11
  if (/[a-z0-9]$/i.test(pre) && pre.includes('-') && core.some(c => c.length === pre.length || /[a-z0-9]/i.test(c[pre.length] ?? ''))) pre = pre.slice(0, pre.lastIndexOf('-') + 1)
  return Object.fromEntries(models.map((m, i) => [m, core[i].slice(pre.length).replace(/^-/, '') || m]))
}

/** Accuracy against compute, the way papers draw it: every model of this kind as a faint dot, the chosen architecture
 *  joined and labelled. Click a point to pick the model. */
function TradeOff({ all, act, kind, value, hover, onHover, onPick }: { all: Row[]; act: Row[]; kind: Task; value: string; hover: string | null; onHover: (m: string | null) => void; onPick: (m: string) => void }) {
  const pts = (rows: Row[]) => rows.map(r => ({ r, x: r.f.stats?.[r.m]?.gflops, y: metric(r, kind) })).filter((p): p is { r: Row; x: number; y: number } => p.x != null && p.x > 0 && p.y != null)
  const bg = pts(all)
  const fg = pts(act).sort((a, b) => a.x - b.x)
  if (fg.length < 1 || bg.length < 2) return null
  const W = 560, H = 150, L = 34, R = 12, T = 12, B = 24
  const lx = bg.map(p => Math.log10(p.x)), ys = bg.map(p => p.y)
  const x0 = Math.floor(Math.min(...lx) * 2) / 2, x1 = Math.ceil(Math.max(...lx) * 2) / 2
  const y0 = Math.floor((Math.min(...ys) - 2) / 5) * 5, y1 = Math.ceil((Math.max(...ys) + 2) / 5) * 5
  const X = (v: number) => L + ((Math.log10(v) - x0) / Math.max(0.01, x1 - x0)) * (W - L - R)
  const Y = (v: number) => T + (1 - (v - y0) / Math.max(1, y1 - y0)) * (H - T - B)
  const xt: number[] = []
  for (let e = Math.ceil(x0); e <= Math.floor(x1); e++) xt.push(10 ** e)
  const yt: number[] = []
  const step = y1 - y0 > 30 ? 10 : 5
  for (let v = y0; v <= y1; v += step) yt.push(v)
  const unit = COLS[kind][0].unit
  const label = shortNames(fg.map(p => p.r.m))
  return (
    <figure className="mm-plot">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${unit} against GFLOPs`}>
        {yt.map(v => <g key={`y${v}`}><line x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} className="g" /><text x={L - 6} y={Y(v) + 3} className="t" textAnchor="end">{v}</text></g>)}
        {xt.map(v => <g key={`x${v}`}><line x1={X(v)} x2={X(v)} y1={T} y2={H - B} className="g" /><text x={X(v)} y={H - 8} className="t" textAnchor="middle">{v >= 1 ? v : v.toFixed(1)}</text></g>)}
        {bg.map(p => <circle key={p.r.m} cx={X(p.x)} cy={Y(p.y)} r={2.4} className="bg"><title>{`${p.r.m}: ${num(p.y)} ${unit}, ${num(p.x)} GFLOPs`}</title></circle>)}
        {fg.length > 1 && <polyline points={fg.map(p => `${X(p.x)},${Y(p.y)}`).join(' ')} className="ln" />}
        {fg.map((p, i) => {
          const on = p.r.m === hover, cur = p.r.m === value
          const below = i % 2 === 1 && fg.length > 3        // alternate labels above and below so neighbours do not collide
          return (
            <g key={p.r.m} className={`pt${on ? ' on' : ''}${cur ? ' cur' : ''}`} onMouseEnter={() => onHover(p.r.m)} onMouseLeave={() => onHover(null)} onClick={() => onPick(p.r.m)}>
              <circle cx={X(p.x)} cy={Y(p.y)} r={9} className="hit" />
              <circle cx={X(p.x)} cy={Y(p.y)} r={on || cur ? 5 : 3.8} className="dot" />
              <text x={X(p.x)} y={below ? Y(p.y) + 16 : Y(p.y) - 8} textAnchor="middle" className="lb">{label[p.r.m]}</text>
              <title>{`${p.r.m}: ${num(p.y)} ${unit}, ${num(p.x)} GFLOPs`}</title>
            </g>
          )
        })}
      </svg>
      <figcaption>
        <span><i className="k on" />this architecture</span>
        <span><i className="k" />other {KIND_WORD[kind]} models</span>
        <span className="ax">{unit} ↑ · GFLOPs per picture → (log)</span>
      </figcaption>
    </figure>
  )
}

export function ModelMenu(p: { families: Family[]; value: string; onChange: (model: string) => void }) {
  const all = useMemo(() => byRelease(p.families), [p.families])
  const current = all.find(f => f.models.includes(p.value))
  const kinds = KINDS.filter(k => all.some(f => famTask(f) === k.k))
  const [kind, setKind] = useState<Task>(current ? famTask(current) : 'detect')
  const [q, setQ] = useState('')
  const [open, setOpen] = useState(false)
  const [hover, setHover] = useState<string | null>(null)
  const lines = useMemo(() => linesFor(all, kind), [all, kind])
  const curLine = current ? (current.line ?? current.family) : undefined
  const [active, setActive] = useState<string | undefined>(curLine)
  const [box, setBox] = useState<{ left: number; top: number; width: number; maxH: number } | null>(null)
  const btn = useRef<HTMLButtonElement>(null)
  const panel = useRef<HTMLDivElement>(null)
  const search = useRef<HTMLInputElement>(null)

  const groups = useMemo(() => {
    const order = [...(KINDS.find(k => k.k === kind)?.groups ?? [])]
    const names = [...order, ...[...new Set(lines.map(l => l.group))].filter(g => !order.includes(g) && g !== SOON), SOON]
    return names.map(g => ({ g, lines: lines.filter(l => l.group === g) })).filter(x => x.lines.length)
  }, [lines, kind])
  const act = lines.find(l => l.id === active) ?? groups[0]?.lines[0]
  const kindRows = useMemo(() => all.filter(f => famTask(f) === kind && !f.planned).flatMap(f => f.models.map(m => ({ m, f }))), [all, kind])

  // search: every model of every kind whose name or family matches
  const hits = useMemo(() => {
    const t = q.trim().toLowerCase()
    if (!t) return null
    const out: Row[] = []
    for (const f of all) {
      if (f.planned) continue
      const famHit = f.title.toLowerCase().includes(t) || (f.group ?? '').toLowerCase().includes(t) || (t.length >= 3 && KEYWORDS[famTask(f)].includes(t))
      for (const m of f.models) if (famHit || m.toLowerCase().includes(t)) out.push({ m, f })
    }
    return out.slice(0, 80)
  }, [q, all])

  const place = () => {
    const r = btn.current?.getBoundingClientRect()
    if (!r) return
    const width = Math.min(Math.max(r.width, 820), window.innerWidth - 16)
    const left = Math.max(8, Math.min(r.left, window.innerWidth - width - 8))
    const top = r.bottom + 6
    setBox({ left, top, width, maxH: Math.max(320, window.innerHeight - top - 12) })
  }
  useLayoutEffect(() => { if (open) place() }, [open])
  useEffect(() => {
    if (!open) return
    const down = (e: MouseEvent) => {
      const t = e.target as Node
      if (!panel.current?.contains(t) && !btn.current?.contains(t)) setOpen(false)
    }
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { setOpen(false); btn.current?.focus() } }
    window.addEventListener('mousedown', down)
    window.addEventListener('keydown', key)
    window.addEventListener('resize', place)
    return () => { window.removeEventListener('mousedown', down); window.removeEventListener('keydown', key); window.removeEventListener('resize', place) }
  }, [open])
  useEffect(() => { if (open && box) search.current?.focus() }, [open, box !== null])
  // the chosen architecture in view whenever the list changes (opening, another tab)
  useLayoutEffect(() => {
    if (!open || !box) return
    const l = panel.current?.querySelector<HTMLElement>('.mm-lines')
    const sel = l?.querySelector<HTMLElement>('.mm-line.sel')
    if (l && sel) l.scrollTop = Math.max(0, sel.offsetTop - l.clientHeight / 2 + sel.offsetHeight / 2)
    else if (l) l.scrollTop = 0
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, box !== null, kind])

  const toggle = () => {
    if (!open) { setQ(''); if (current) { setKind(famTask(current)); setActive(curLine) } }
    setOpen(o => !o)
  }
  const choose = (m: string) => { p.onChange(m); setOpen(false); btn.current?.focus() }
  const pickKind = (k: Task) => {
    setKind(k)
    const ls = linesFor(all, k)
    setActive(ls.find(l => l.id === curLine)?.id ?? ls.find(l => !l.planned)?.id)
  }

  // arrow keys: up/down in a list, right = into the models, left = back to the architectures
  const onKey = (e: React.KeyboardEvent) => {
    const el = document.activeElement as HTMLElement | null
    if (!el || !panel.current) return
    if (el === search.current) {
      if (e.key === 'ArrowDown') { panel.current.querySelector<HTMLElement>(hits ? '.mm-row' : '.mm-line.sel, .mm-line')?.focus(); e.preventDefault() }
      if (e.key === 'Enter' && hits?.length) choose(hits[0].m)
      return
    }
    const list = el.closest('.mm-lines') ? '.mm-line' : el.closest('.mm-table') ? '.mm-row' : null
    if (!list) return
    const items = Array.from(panel.current.querySelectorAll<HTMLElement>(list))
    const i = items.indexOf(el)
    if (e.key === 'ArrowDown') { items[Math.min(items.length - 1, i + 1)]?.focus(); e.preventDefault() }
    else if (e.key === 'ArrowUp') { if (i <= 0) search.current?.focus(); else items[i - 1]?.focus(); e.preventDefault() }
    else if (e.key === 'ArrowRight' && list === '.mm-line') { panel.current.querySelector<HTMLElement>('.mm-row')?.focus(); e.preventDefault() }
    else if (e.key === 'ArrowLeft' && list === '.mm-row') { panel.current.querySelector<HTMLElement>('.mm-line.sel')?.focus(); e.preventDefault() }
  }

  const table = (list: Row[], showFam: boolean, k: Task) => {
    const cols = COLS[k]
    const vals = list.map(r => metric(r, k)).filter((v): v is number => v != null)
    const hi = vals.length ? Math.max(...vals) : 1
    const lo = vals.length ? Math.min(...vals) : 0
    // the weakest model of the list gets a quarter bar, the best a full one: the differences stay visible
    const frac = (v: number) => (hi > lo ? 0.25 + 0.75 * (v - lo) / (hi - lo) : 1)
    return (
      <table className="mm-table">
        <thead>
          <tr>
            <th>Model</th>
            {cols.map((c, j) => <th key={c.key} className={j === 0 ? 'main' : 'n'} title={c.hint}>{c.label}</th>)}
            <th className="n" title="Parameters, millions">Params M</th>
            <th className="n" title="Billions of operations per picture at the size on the right">GFLOPs</th>
            <th className="n" title="Picture size the numbers were measured at">px</th>
          </tr>
        </thead>
        <tbody>
          {list.map(r => {
            const s = r.f.stats?.[r.m] ?? {}
            const main = metric(r, k)
            const best = main != null && main === hi && list.length > 1
            return (
              <tr key={r.m} className={`mm-row${r.m === p.value ? ' cur' : ''}${r.m === hover ? ' hov' : ''}`} tabIndex={0} role="option" aria-selected={r.m === p.value}
                onMouseEnter={() => setHover(r.m)} onMouseLeave={() => setHover(null)}
                onClick={() => choose(r.m)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); choose(r.m) } }}>
                <td className="mm-mname">
                  <b>{r.m}</b>
                  {showFam && <span className="mm-sub">{r.f.title}</span>}
                  {!r.f.ready && <span className="mm-badge warn" title="Start offers to install it">not installed</span>}
                  {r.m === p.value && <span className="mm-badge">in use</span>}
                </td>
                {cols.map((c, j) => (
                  <td key={c.key} className={j === 0 ? 'main' : 'n'}>
                    {j === 0
                      ? (main != null
                        ? <span className={`mm-meter${best ? ' best' : ''}`}><span className="tr"><i style={{ width: `${frac(main) * 100}%` }} /></span><em>{num(main)}</em></span>
                        : <span className="dim">–</span>)
                      : num(s[c.key] as number | undefined)}
                  </td>
                ))}
                <td className="n">{num(s.params)}</td>
                <td className="n">{num(s.gflops)}</td>
                <td className="n dim">{s.size ?? ''}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    )
  }

  const actRows: Row[] = act ? act.fams.flatMap(f => f.models.map(m => ({ m, f }))) : []
  const actNote = act?.fams[0]?.notes ?? null
  const summary = (l: Line) => {
    if (l.planned) return 'not released'
    const rows = l.fams.flatMap(f => f.models.map(m => ({ m, f })))
    const best = Math.max(...rows.map(r => metric(r, kind) ?? -1))
    return `${rows.length} model${rows.length === 1 ? '' : 's'}${best > 0 ? ` · up to ${num(best)}${kind === 'classify' ? ' %' : ''}` : ''}`
  }
  return (
    <>
      <button ref={btn} type="button" className="mm-btn" aria-haspopup="dialog" aria-expanded={open} onClick={toggle}>
        <span className="mm-cur">
          <b>{p.value}</b>
          {current && <span>{current.title}{current.year ? `, ${current.year}` : ''}</span>}
        </span>
        {current && <em className={`mm-kind k-${famTask(current)}`}>{KIND_WORD[famTask(current)]}</em>}
        <Icon name="chevron" size={16} />
      </button>
      {open && box && (
        <div ref={panel} className="mm-panel" role="dialog" aria-label="Choose a model" onKeyDown={onKey}
          style={{ left: box.left, top: box.top, width: box.width, maxHeight: box.maxH }}>
          <div className="mm-kinds" role="tablist" aria-label="What the model does">
            {kinds.map(k => (
              <button key={k.k} type="button" role="tab" aria-selected={!hits && kind === k.k} className={`k-${k.k}${!hits && kind === k.k ? ' on' : ''}`}
                onClick={() => { setQ(''); pickKind(k.k) }}>
                <span className="mm-kic"><Icon name={k.icon} size={18} /></span>
                <span className="mm-ktx">
                  <b>{k.label}</b>
                  <small>{all.filter(f => famTask(f) === k.k && !f.planned).reduce((n, f) => n + f.models.length, 0)} models</small>
                </span>
              </button>
            ))}
          </div>
          <div className="mm-top">
            <label className="mm-search">
              <Icon name="search" size={15} />
              <input ref={search} value={q} onChange={e => setQ(e.target.value)} placeholder="Search all models: yolo11, resnet, vgg, mask…" aria-label="Search models" />
              {q ? <button type="button" className="mm-clear" aria-label="Clear the search" onClick={() => { setQ(''); search.current?.focus() }}>×</button>
                : <kbd>↑↓ Enter</kbd>}
            </label>
          </div>
          {hits ? (
            <div className="mm-body one">
              <div className="mm-right">
                {hits.length
                  ? kinds.filter(k => hits.some(h => famTask(h.f) === k.k)).map(k => (
                    <section key={k.k} className="mm-hitgroup">
                      <h4 className="mm-h"><Icon name={k.icon} size={13} /> {k.label}</h4>
                      {table(hits.filter(h => famTask(h.f) === k.k), true, k.k)}
                    </section>
                  ))
                  : <p className="mm-empty">No model matches “{q}”.</p>}
              </div>
            </div>
          ) : (
            <div className="mm-body">
              <div className="mm-lines" role="listbox" aria-label="Architectures">
                {groups.map(g => (
                  <div key={g.g} className={`mm-group${g.g === SOON ? ' soon' : ''}`}>
                    <h4 className="mm-h">{g.g}</h4>
                    {g.lines.map(l => (
                      <button key={l.id} type="button" role="option" aria-selected={l.id === curLine}
                        className={`mm-line${l.id === act?.id ? ' sel' : ''}${l.id === curLine ? ' cur' : ''}${l.planned ? ' soon' : ''}`}
                        onMouseEnter={() => setActive(l.id)} onFocus={() => setActive(l.id)} onClick={() => setActive(l.id)}>
                        <span className="mm-ln">
                          <span className="mm-name">{l.title}</span>
                          <small>{summary(l)}</small>
                        </span>
                        {!l.planned && !l.ready && <i className="mm-dot" title="Not installed yet" />}
                        <span className="mm-year">{l.year ?? ''}</span>
                      </button>
                    ))}
                  </div>
                ))}
              </div>
              <div className="mm-right">
                {act && (
                  <>
                    <div className="mm-head">
                      <div>
                        <h3>{act.title}</h3>
                        <div className="mm-chips">
                          {act.year && <span>{act.year}</span>}
                          <span>{act.group === SOON ? 'announced' : act.group}</span>
                          {act.planned ? <span className="warn">not available yet</span>
                            : act.ready ? <span className="ok">installed</span>
                              : <span className="warn">not installed: Start offers to install it</span>}
                        </div>
                      </div>
                    </div>
                    {act.planned
                      ? <p className="mm-note">{act.note || 'This model family is not available yet.'}</p>
                      : (
                        <>
                          {actNote && <p className="mm-note">{actNote}</p>}
                          <TradeOff all={kindRows} act={actRows} kind={kind} value={p.value} hover={hover} onHover={setHover} onPick={choose} />
                          {table(actRows, false, kind)}
                        </>
                      )}
                  </>
                )}
              </div>
            </div>
          )}
          <p className="mm-foot">Published numbers ({kind === 'classify' && !hits ? 'ImageNet-1k top-1 / top-5 %' : 'COCO val2017 mAP50-95; ImageNet-1k top-1 % for classifiers'}), not measured on this computer. Bars compare the models in the list.</p>
        </div>
      )}
    </>
  )
}
