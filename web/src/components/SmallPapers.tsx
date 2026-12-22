import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { DOMAINS, FAMILIES, PAPERS, REVIEWS, type Dom, type Fam, type Paper } from '../smallLit'
import { FamilyArt, SizeScale } from './SmallArt'

/* The Small objects page, "What papers tried": 30 small-object papers drawn as charts (where in the detector each change
   goes, how often each was tried and what it gained, the datasets, VisDrone, domains), then the papers themselves. */

const FAM_SHORT: Record<Fam, string> = {
  input: 'Slicing / super-res.', down: 'Detail downsampling', light: 'Light blocks', rf: 'Receptive field', att: 'Attention',
  fuse: 'Shallow-feature fusion', up: 'CARAFE upsampling', p2: 'P2 head', head: 'Decoupled / shared head', loss: 'Box loss / NMS',
}
const doiUrl = (d: string) => `https://doi.org/${d}`
const byFam = (f: Fam) => PAPERS.filter(p => p.fams.includes(f))
const median = (v: number[]) => { const s = [...v].sort((a, b) => a - b); const m = s.length >> 1; return s.length ? (s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2) : NaN }

function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [w, setW] = useState(900)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(() => setW(Math.max(320, Math.floor(el.clientWidth))))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, w] as const
}

/* one tooltip per chart: marks call show(event, content) */
function useTip() {
  const [tip, setTip] = useState<{ x: number; y: number; body: ReactNode } | null>(null)
  const box = useRef<HTMLDivElement>(null)
  const show = (e: React.MouseEvent, body: ReactNode) => {
    const r = box.current?.getBoundingClientRect()
    if (r) setTip({ x: e.clientX - r.left, y: e.clientY - r.top, body })
  }
  const hide = () => setTip(null)
  const el = tip ? <div className="vz-tip" style={{ left: tip.x, top: tip.y }}>{tip.body}</div> : null
  return { box, show, hide, el }
}

function Figure({ title, note, children }: { title: string; note?: ReactNode; children: ReactNode }) {
  return (
    <figure className="vz-fig">
      <figcaption><h3>{title}</h3>{note && <p>{note}</p>}</figcaption>
      {children}
    </figure>
  )
}

/* ---------------------------------------------------------------- where in the detector */
const STAGES: { name: string; fams: Fam[] }[] = [
  { name: 'Input', fams: ['input'] },
  { name: 'Backbone', fams: ['down', 'light', 'rf'] },
  { name: 'Neck', fams: ['fuse', 'up'] },
  { name: 'Head', fams: ['p2', 'head'] },
  { name: 'Loss and NMS', fams: ['loss'] },
]

function Pipeline({ fam, setFam }: { fam: Fam | null; setFam: (f: Fam | null) => void }) {
  const [ref, w] = useWidth<HTMLDivElement>()
  const t = useTip()
  const n = STAGES.length, gap = 26, bw = (w - gap * (n - 1)) / n
  const rowH = 30, top = 34, boxH = top + 3 * rowH + 10, attY = boxH + 16, h = attY + 40
  const most = Math.max(...FAMILIES.map(f => byFam(f.id).length))
  const item = (f: Fam, x: number, y: number, width: number) => {
    const c = byFam(f).length, on = fam === f
    return (
      <g key={f} className={`vz-hit${on ? ' on' : ''}`} onClick={() => setFam(on ? null : f)} onMouseMove={e => t.show(e, <><b>{FAMILIES.find(x => x.id === f)!.name}</b><br />{c} of {PAPERS.length} papers · click to see them</>)} onMouseLeave={t.hide}>
        <rect x={x} y={y} width={width} height={rowH - 4} rx={6} className="vz-cell-bg" />
        <text x={x + 8} y={y + 12} className="vz-t">{FAM_SHORT[f]}</text>
        <rect x={x + 8} y={y + 17} width={Math.max(4, (width - 44) * c / most)} height={4} rx={2} className="vz-bar" />
        <text x={x + width - 8} y={y + 21} textAnchor="end" className="vz-n">{c}</text>
      </g>
    )
  }
  return (
    <div ref={t.box} className="vz-wrap"><div ref={ref}>
      <svg width={w} height={h} role="img" aria-label="Where in the detector the changes go">
        {STAGES.map((s, i) => {
          const x = i * (bw + gap)
          return (
            <g key={s.name}>
              <rect x={x} y={0} width={bw} height={boxH} rx={10} className="vz-stage" />
              <text x={x + 12} y={22} className="vz-stage-t">{s.name}</text>
              {s.fams.map((f, k) => item(f, x + 6, top + k * rowH, bw - 12))}
              {i < n - 1 && <path d={`M${x + bw + 5} ${boxH / 2} h${gap - 10}`} className="vz-arrow" markerEnd="url(#vz-ah)" />}
            </g>
          )
        })}
        {item('att', bw + gap + 6, attY, 3 * bw + 2 * gap - 12)}
        <text x={bw + gap + 6} y={attY + 38} className="vz-sub">Attention is added in the backbone, the neck or the head</text>
        <defs><marker id="vz-ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" className="vz-ah" /></marker></defs>
      </svg>
    </div>{t.el}</div>
  )
}

/* ---------------------------------------------------------------- how often tried, and what it gained */
function Ranking({ fam, setFam }: { fam: Fam | null; setFam: (f: Fam | null) => void }) {
  const [ref, w] = useWidth<HTMLDivElement>()
  const t = useTip()
  const rows = [...FAMILIES].map(f => ({ f, ps: byFam(f.id) })).sort((a, b) => b.ps.length - a.ps.length)
  const nameW = Math.min(200, w * 0.24), barW = Math.min(220, w * 0.24), gx = nameW + barW + 36, gw = w - gx - 120
  const rowH = 34, top = 26, h = top + rows.length * rowH + 30
  const maxG = 12, X = (g: number) => gx + (g / maxG) * gw
  return (
    <div ref={t.box} className="vz-wrap"><div ref={ref}>
      <svg width={w} height={h} role="img" aria-label="Families of changes by number of papers, with each paper's gain">
        <text x={nameW + 8} y={14} className="vz-h">Papers that use it</text>
        <text x={gx} y={14} className="vz-h">Gain each paper reports over its own baseline (points)</text>
        {[0, 2, 4, 6, 8, 10, 12].map(g => (
          <g key={g}><line x1={X(g)} x2={X(g)} y1={top - 4} y2={h - 26} className="vz-grid" /><text x={X(g)} y={h - 10} textAnchor="middle" className="vz-ax">{g === 0 ? '0' : `+${g}`}</text></g>
        ))}
        {rows.map(({ f, ps }, i) => {
          const y = top + i * rowH, cy = y + rowH / 2, on = fam === f.id
          const gs = ps.filter(p => p.gain != null)
          const best = gs.reduce<Paper | null>((b, p) => (!b || p.gain! > b.gain! ? p : b), null)
          const med = median(gs.map(p => p.gain!))
          return (
            <g key={f.id}>
              <rect x={0} y={y + 2} width={w} height={rowH - 4} rx={6} className={`vz-row${on ? ' on' : ''}`} onClick={() => setFam(on ? null : f.id)} />
              <text x={0 + 8} y={cy + 4} className="vz-t vz-click" onClick={() => setFam(on ? null : f.id)}>{FAM_SHORT[f.id]}</text>
              <rect x={nameW + 8} y={cy - 5} width={Math.max(4, barW * ps.length / PAPERS.length * 1.5)} height={10} rx={4} className="vz-bar"
                onMouseMove={e => t.show(e, <><b>{f.name}</b>: {ps.length} papers<br />{ps.map(p => p.name).join(', ')}</>)} onMouseLeave={t.hide} />
              <text x={nameW + 14 + Math.max(4, barW * ps.length / PAPERS.length * 1.5)} y={cy + 4} className="vz-n">{ps.length}</text>
              <line x1={X(0)} x2={X(maxG)} y1={cy} y2={cy} className="vz-track" />
              {!isNaN(med) && <line x1={X(med)} x2={X(med)} y1={cy - 9} y2={cy + 9} className="vz-med"><title>median</title></line>}
              {gs.map(p => (
                <circle key={p.name} cx={X(p.gain!)} cy={cy} r={p === best ? 6 : 4.5} className={`vz-dot${p === best ? ' best' : ''}`}
                  onMouseMove={e => t.show(e, <><b>{p.name}</b> ({p.base})<br />+{p.gain} {p.on}<br /><span className="dim">{p.changes}</span></>)} onMouseLeave={t.hide} />
              ))}
              {best && <text x={X(best.gain!) + 10} y={cy + 4} className="vz-lbl">{best.name} +{best.gain}</text>}
            </g>
          )
        })}
      </svg>
    </div>
      <div className="vz-legend"><span><i className="vz-k-dot" /> one paper</span><span><i className="vz-k-best" /> best reported</span><span><i className="vz-k-med" /> median</span>
        <span className="dim">Papers combine several changes, so a gain counts for every family it uses; metrics and datasets differ (hover a dot).</span></div>
      {t.el}</div>
  )
}

/* ---------------------------------------------------------------- the datasets */
function Datasets() {
  const [ref, w] = useWidth<HTMLDivElement>()
  const t = useTip()
  const counts = new Map<string, Paper[]>()
  for (const p of PAPERS) for (const s of new Set(p.sets)) counts.set(s, [...(counts.get(s) ?? []), p])
  let rows = [...counts.entries()].sort((a, b) => b[1].length - a[1].length || a[0].localeCompare(b[0]))
  const ones = rows.filter(r => r[1].length === 1 && r[0] !== 'Own')
  rows = [...rows.filter(r => r[1].length > 1 || r[0] === 'Own'), [`${ones.length} sets used once`, ones.flatMap(r => r[1])] as [string, Paper[]]]
  const nameW = 150, rowH = 26, h = rows.length * rowH + 8, bw = w - nameW - 40, most = Math.max(...rows.map(r => r[1].length))
  return (
    <div ref={t.box} className="vz-wrap"><div ref={ref}>
      <svg width={w} height={h} role="img" aria-label="Datasets by number of papers">
        {rows.map(([name, ps], i) => {
          const y = i * rowH + 4, once = name.includes('used once'), own = name === 'Own'
          const len = once ? bw * 0.18 : Math.max(4, bw * ps.length / most)
          return (
            <g key={name} onMouseMove={e => t.show(e, <><b>{own ? 'A dataset of their own' : name}</b><br />{once ? ones.map(o => `${o[0]} (${o[1][0].name})`).join(', ') : ps.map(p => p.name).join(', ')}</>)} onMouseLeave={t.hide}>
              <text x={nameW - 8} y={y + 13} textAnchor="end" className="vz-t">{own ? 'Their own dataset' : name === 'Other public' ? 'Public, not named' : name === 'SODA' ? 'SODA (D, A, 10M)' : name}</text>
              <rect x={nameW} y={y + 4} width={len} height={12} rx={4} className={once ? 'vz-muted' : own ? 'vz-bar own' : 'vz-bar'} />
              {!once && <text x={nameW + len + 6} y={y + 14} className="vz-n">{ps.length}</text>}
            </g>
          )
        })}
      </svg>
    </div>{t.el}</div>
  )
}

/* ---------------------------------------------------------------- VisDrone2019 */
function VisDrone() {
  const [ref, w] = useWidth<HTMLDivElement>()
  const t = useTip()
  const rows = PAPERS.filter(p => p.vis != null).sort((a, b) => b.vis! - a.vis!)
  const nameW = 150, rowH = 30, h = rows.length * rowH + 30, bw = w - nameW - 60, maxV = 10, X = (v: number) => nameW + (v / maxV) * bw
  return (
    <div ref={t.box} className="vz-wrap"><div ref={ref}>
      <svg width={w} height={h} role="img" aria-label="mAP50 gain on VisDrone2019 by paper">
        {[0, 2, 4, 6, 8, 10].map(g => <g key={g}><line x1={X(g)} x2={X(g)} y1={0} y2={h - 22} className="vz-grid" /><text x={X(g)} y={h - 6} textAnchor="middle" className="vz-ax">{g ? `+${g}` : '0'}</text></g>)}
        {rows.map((p, i) => {
          const y = i * rowH + 4, p2 = p.fams.includes('p2')
          return (
            <g key={p.name} onMouseMove={e => t.show(e, <><b>{p.name}</b> on {p.base}<br />{p.result}<br /><span className="dim">{p.changes}</span></>)} onMouseLeave={t.hide}>
              <text x={nameW - 8} y={y + 12} textAnchor="end" className="vz-t">{p.name}</text>
              <text x={nameW - 8} y={y + 24} textAnchor="end" className="vz-sub">{p.base}</text>
              <rect x={nameW} y={y + 5} width={X(p.vis!) - nameW} height={14} rx={4} className={p2 ? 'vz-bar' : 'vz-muted'} />
              <text x={X(p.vis!) + 6} y={y + 16} className="vz-n">+{p.vis}</text>
            </g>
          )
        })}
      </svg>
    </div>
      <div className="vz-legend"><span><i className="vz-k-bar" /> adds a P2 head</span><span><i className="vz-k-muted" /> no P2 head</span><span className="dim">mAP50 points over each paper's own baseline (SliNet: over TPH-YOLOv5).</span></div>
      {t.el}</div>
  )
}

/* ---------------------------------------------------------------- the articles checked */
const DOM_COLOR: Record<Dom, string> = { uav: 'var(--m1)', rs: 'var(--m3)', ir: 'var(--m4)', road: 'var(--m5)', other: 'var(--m7)' }
const DOM_ORDER: Dom[] = ['uav', 'rs', 'ir', 'road', 'other']

function Overview() {
  const t = useTip()
  const years = [2020, 2021, 2022, 2023, 2024, 2025]
  const perYear = years.map(y => ({ y, ps: PAPERS.filter(p => p.year === y), rv: REVIEWS.filter(r => r.year === y).length }))
  const most = Math.max(...perYear.map(x => x.ps.length + x.rv))
  const sets = new Set(PAPERS.flatMap(p => p.sets).filter(s => s !== 'Own' && s !== 'Other public'))
  const bases = new Set(PAPERS.map(p => /CenterNet/.test(p.base) ? 'CenterNet' : (p.base.match(/YOLO(v?\d+)/)?.[0] ?? p.base)))
  const total = PAPERS.length + REVIEWS.length
  return (
    <div ref={t.box} className="sp-hero vz-wrap">
      <div className="sp-big">
        <b>{total}</b>
        <span>articles checked</span>
        <small>{PAPERS.length} method papers and {REVIEWS.length} reviews, {years[0]}–{years[years.length - 1]}</small>
      </div>
      <div className="sp-mix">
        <h4>The method papers by domain</h4>
        <div className="sp-seg">
          {DOM_ORDER.map(d => {
            const ps = PAPERS.filter(p => p.dom === d)
            return <i key={d} style={{ flexGrow: ps.length, background: DOM_COLOR[d] }}
              onMouseMove={e => t.show(e, <><b>{DOMAINS[d]}</b>: {ps.length} papers<br />{ps.map(p => p.name).join(', ')}</>)} onMouseLeave={t.hide} />
          })}
        </div>
        <ul className="sp-seg-key">
          {DOM_ORDER.map(d => <li key={d}><i style={{ background: DOM_COLOR[d] }} />{DOMAINS[d]} <b>{PAPERS.filter(p => p.dom === d).length}</b></li>)}
        </ul>
        <p className="sp-facts"><span><b>{PAPERS.filter(p => p.gain != null).length}</b> report a gain over their baseline</span>
          <span><b>{sets.size}</b> public datasets</span><span><b>{PAPERS.filter(p => p.sets.includes('Own')).length}</b> build their own</span>
          <span><b>{bases.size}</b> base detectors, YOLOv3 to YOLO11</span></p>
      </div>
      <div className="sp-years">
        <h4>Published per year</h4>
        <div className="sp-cols">
          {perYear.map(({ y, ps, rv }) => (
            <div key={y} className="sp-col" onMouseMove={e => t.show(e, <><b>{y}</b>: {ps.length} papers{rv ? ` and ${rv} review${rv > 1 ? 's' : ''}` : ''}{ps.length ? <><br />{ps.map(p => p.name).join(', ')}</> : null}</>)} onMouseLeave={t.hide}>
              <span className="n">{ps.length + rv || ''}</span>
              <div className="stack" style={{ height: `${((ps.length + rv) / most) * 100}%` }}>
                {rv > 0 && <i style={{ flexGrow: rv }} className="rv" />}
                {[...DOM_ORDER].reverse().map(d => { const n = ps.filter(p => p.dom === d).length; return n ? <i key={d} style={{ flexGrow: n, background: DOM_COLOR[d] }} /> : null })}
              </div>
              <span className="y">{y}</span>
            </div>
          ))}
        </div>
        <p className="sp-rv-key"><i /> review</p>
      </div>
      {t.el}
    </div>
  )
}

/* ---------------------------------------------------------------- every paper × every family */
function Matrix({ fam, setFam, onPaper }: { fam: Fam | null; setFam: (f: Fam | null) => void; onPaper: (p: Paper) => void }) {
  const [ref, w] = useWidth<HTMLDivElement>()
  const t = useTip()
  const cols = [...FAMILIES].sort((a, b) => byFam(b.id).length - byFam(a.id).length)
  const groups = DOM_ORDER.map(d => ({ d, ps: PAPERS.filter(p => p.dom === d).sort((a, b) => (b.gain ?? -1) - (a.gain ?? -1)) }))
  const nameW = 214, gainW = Math.min(300, w * 0.26), headH = 150, rowH = 24, groupH = 28
  const cw = Math.min(46, (w - nameW - gainW - 24) / cols.length), mx = nameW, gx = mx + cw * cols.length + 24
  const maxG = 11
  let y = headH
  const rows: JSX.Element[] = []
  for (const g of groups) {
    rows.push(<g key={`h${g.d}`}><rect x={0} y={y + 8} width={10} height={10} rx={3} style={{ fill: DOM_COLOR[g.d] }} /><text x={16} y={y + 17} className="vz-gh">{DOMAINS[g.d]}</text><line x1={0} x2={w} y1={y + groupH - 2} y2={y + groupH - 2} className="vz-grid" /></g>)
    y += groupH
    for (const p of g.ps) {
      const yy = y, cy = yy + rowH / 2
      rows.push(
        <g key={p.doi} className="vz-prow" onClick={() => onPaper(p)}
          onMouseMove={e => t.show(e, <><b>{p.name}</b> · {p.authors}, {p.venue} {p.year}<br />{p.changes}<br /><span className="dim">{p.result}</span></>)} onMouseLeave={t.hide}>
          <rect x={0} y={yy} width={w} height={rowH} className="vz-prow-bg" />
          <text x={8} y={cy + 4} className="vz-t">{p.name}</text>
          <text x={nameW - 10} y={cy + 4} textAnchor="end" className="vz-sub">{p.base}</text>
          {cols.map((c, j) => {
            const used = p.fams.includes(c.id), x = mx + j * cw + cw / 2
            return used
              ? <circle key={c.id} cx={x} cy={cy} r={6} style={{ fill: DOM_COLOR[p.dom] }} className={fam && fam !== c.id ? 'vz-faded' : ''} />
              : <circle key={c.id} cx={x} cy={cy} r={1.6} className="vz-empty" />
          })}
          {p.gain != null ? <>
            <rect x={gx} y={cy - 5} width={Math.max(3, (gainW - 60) * Math.min(p.gain, maxG) / maxG)} height={10} rx={4} style={{ fill: DOM_COLOR[p.dom] }} />
            <text x={gx + Math.max(3, (gainW - 60) * Math.min(p.gain, maxG) / maxG) + 6} y={cy + 4} className="vz-n">+{p.gain}</text>
          </> : <text x={gx} y={cy + 4} className="vz-sub">no single gain reported</text>}
        </g>,
      )
      y += rowH
    }
  }
  const h = y + 8
  return (
    <div ref={t.box} className="vz-wrap"><div ref={ref}>
      <svg width={w} height={h} role="img" aria-label="Every paper and the families of changes it uses">
        {cols.map((c, j) => {
          const x = mx + j * cw + cw / 2, n = byFam(c.id).length, on = fam === c.id
          return (
            <g key={c.id} className="vz-click" onClick={() => setFam(on ? null : c.id)} onMouseMove={e => t.show(e, <><b>{c.name}</b><br />{n} papers · click to filter</>)} onMouseLeave={t.hide}>
              {on && <rect x={mx + j * cw + 2} y={headH - 4} width={cw - 4} height={h - headH} rx={6} className="vz-colsel" />}
              <rect x={x - 7} y={headH - 8 - n * 1.6} width={14} height={n * 1.6} rx={3} className="vz-bar" />
              <text x={x} y={headH - 12 - n * 1.6} textAnchor="middle" className="vz-n">{n}</text>
              <text x={x - 2} y={headH - 58} transform={`rotate(-40 ${x - 2} ${headH - 58})`} className={`vz-t${on ? ' vz-on' : ''}`}>{FAM_SHORT[c.id]}</text>
            </g>
          )
        })}
        <text x={gx} y={headH - 12} className="vz-h">Reported gain (points)</text>
        {rows}
      </svg>
    </div>{t.el}</div>
  )
}

/* ---------------------------------------------------------------- one card per family, with a drawing of how it works */
function Gallery({ fam, setFam }: { fam: Fam | null; setFam: (f: Fam | null) => void }) {
  return (
    <div className="sp-gallery">
      {FAMILIES.map(f => {
        const ps = byFam(f.id), gs = ps.filter(p => p.gain != null)
        const best = gs.reduce<Paper | null>((b, p) => (!b || p.gain! > b.gain! ? p : b), null)
        const med = median(gs.map(p => p.gain!))
        return (
          <article key={f.id} className={`sp-card${fam === f.id ? ' on' : ''}`}>
            <div className="sp-art"><FamilyArt id={f.id} /></div>
            <div className="sp-card-body">
              <span className="sp-stage">{f.stage}</span>
              <h3>{f.name}</h3>
              <p>{f.what}</p>
              <div className="sp-stats">
                <span><b>{ps.length}</b> papers</span>
                {best && <span>best <b>+{best.gain}</b> <small>{best.name}</small></span>}
                {!isNaN(med) && <span>median <b>+{Math.round(med * 10) / 10}</b></span>}
              </div>
              <div className="sp-ex">{f.examples.map(e => <span key={e}>{e}</span>)}</div>
              <p className="sp-shown">{f.shows}</p>
              <button className="link" onClick={() => setFam(fam === f.id ? null : f.id)}>{fam === f.id ? 'Show all papers' : `See the ${ps.length} papers`}</button>
            </div>
          </article>
        )
      })}
    </div>
  )
}

/* ---------------------------------------------------------------- the page */
export function SmallPapers({ tabs }: { tabs: ReactNode }) {
  const [fam, setFam] = useState<Fam | null>(null)
  const [dom, setDom] = useState<Dom | 'all'>('all')
  const [q, setQ] = useState('')
  const words = q.trim().toLowerCase().split(/\s+/).filter(Boolean)
  const rows = useMemo(() => PAPERS.filter(p => (dom === 'all' || p.dom === dom) && (!fam || p.fams.includes(fam))
    && words.every(w => [p.name, p.authors, p.base, p.changes, p.data, p.result, p.venue].some(x => x.toLowerCase().includes(w))))
    .sort((a, b) => b.year - a.year || a.name.localeCompare(b.name)), [dom, fam, q])
  const toTable = () => requestAnimationFrame(() => document.getElementById('sp-papers')?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
  const pickFam = (f: Fam | null) => { setFam(f); if (f) toTable() }
  const onPaper = (p: Paper) => { setQ(p.name); setDom('all'); setFam(null); toTable() }
  const withGain = PAPERS.filter(p => p.gain != null)

  return (
    <div className="work sp">
      <header className="run-head">
        <div>
          <h1>Small objects</h1>
          <p>What 30 recent papers (2020–2025) changed to find small objects, and what they report.</p>
        </div>
        <span className="spacer" />
        {tabs}
      </header>

      <Overview />

      <p className="sp-lead">Most papers take a YOLO model and change three or four things at once: attention, a neck that keeps shallow features, a
        larger receptive field and, in the papers with the largest gains, a high-resolution <b>P2 head</b>. Gains are each paper's own, against its own
        baseline, so read them as what tends to help, not as a ranking of models. Tiling, the cheapest lever, is the <b>Small objects (SAHI)</b> setting on
        the Inference page. Click any family to see its papers.</p>

      <Figure title="Every paper at a glance" note={<>One row per paper, grouped by domain; a dot marks each family of changes it uses, the bar its headline gain over its own baseline. Columns are ordered by how often the family is used. Click a column to highlight it, a row to find the paper.</>}>
        <Matrix fam={fam} setFam={setFam} onPaper={onPaper} />
      </Figure>

      <Figure title="What counts as small" note="Boxes drawn to scale on the picture a YOLO model actually sees.">
        <SizeScale />
      </Figure>

      <Figure title="Where in the detector the changes go" note="Each box is a stage a picture passes through; the bar and number are the papers that change it.">
        <Pipeline fam={fam} setFam={pickFam} />
      </Figure>

      <section className="sp-block">
        <h2>The ten families, drawn</h2>
        <p className="dim">How each change works, how often it was tried, its best and median reported gain, and the modules the papers used. Orange is the small object.</p>
        <Gallery fam={fam} setFam={pickFam} />
      </section>

      <Figure title="Most tried methods, and what each gained" note={<>Families ordered by how many of the 30 papers use them. On the right, each dot is one paper's headline gain ({withGain.length} papers report one).</>}>
        <Ranking fam={fam} setFam={pickFam} />
      </Figure>

      <div className="sp-two">
        <Figure title="Datasets the papers test on" note="VisDrone2019 is the only benchmark most of them share; nearly a third test on a set of their own.">
          <Datasets />
        </Figure>
        <Figure title="Gain on VisDrone2019" note="The three largest gains all add a P2 head, but a P2 head alone does not guarantee them.">
          <VisDrone />
        </Figure>
      </div>



      <section className="sp-block" id="sp-papers">
        <h2>The papers</h2>
        <div className="sp-filter">
          <input type="search" value={q} onChange={e => setQ(e.target.value)} placeholder="Find a paper, module or dataset (VisDrone, BiFPN, SPD …)" aria-label="Find a paper" />
          <div className="ds-chips" role="group" aria-label="Domain">
            {(['all', ...Object.keys(DOMAINS)] as (Dom | 'all')[]).map(d => (
              <button key={d} className={dom === d ? 'on' : ''} aria-pressed={dom === d} onClick={() => setDom(d)}>
                {d === 'all' ? 'All' : DOMAINS[d]}<small>{d === 'all' ? PAPERS.length : PAPERS.filter(p => p.dom === d).length}</small>
              </button>
            ))}
          </div>
          {fam && <button className="sp-clear" onClick={() => setFam(null)}>{FAMILIES.find(f => f.id === fam)!.name} ×</button>}
        </div>
        {rows.length ? (
          <div className="tr-table-wrap">
            <table className="sp-table">
              <thead><tr><th>Paper</th><th>Base</th><th>What they changed</th><th>Datasets</th><th>Reported result</th></tr></thead>
              <tbody>
                {rows.map(p => (
                  <tr key={p.doi}>
                    <td><a href={doiUrl(p.doi)} target="_blank" rel="noreferrer"><b>{p.name}</b></a><small>{p.authors}, {p.venue} {p.year}</small></td>
                    <td>{p.base}</td>
                    <td>{p.changes}<span className="sp-tags">{p.fams.map(f => <button key={f} className={fam === f ? 'on' : ''} onClick={() => setFam(fam === f ? null : f)}>{FAM_SHORT[f]}</button>)}</span></td>
                    <td>{p.data}</td>
                    <td className="sp-res">{p.result}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <p className="dim">No paper matches. <button className="link" onClick={() => { setQ(''); setDom('all'); setFam(null) }}>Show all</button></p>}
      </section>

      <div className="sp-two">
        <section className="sp-block">
          <h2>Before citing these numbers</h2>
          <ul className="sp-list">
            <li>Each gain is against the authors' own baseline, often a nano or small model trained once; few papers report several seeds.</li>
            <li>Nine of the 30 papers test on a dataset of their own, and several report only mAP50, which is lenient with loose boxes on tiny objects.</li>
            <li>On VisDrone2019 the absolute mAP50 runs from 31.0 to 67.1: the model and input size set the level more than the modules do.</li>
            <li>Speed is measured on different GPUs, or not at all.</li>
          </ul>
        </section>
        <section className="sp-block">
          <h2>Reviews</h2>
          <ul className="sp-list">
            {REVIEWS.map(r => (
              <li key={r.doi}><a href={doiUrl(r.doi)} target="_blank" rel="noreferrer">{r.name}</a> <span className="dim">({r.authors}, {r.venue} {r.year})</span>. {r.note}</li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  )
}
