import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { api } from '../../api'
import type { AutoCmpModel, AutoCmpPic, AutoCompare, AutoGroup } from '../../types'
import { Icon } from '../ui'
import { Bar, classColor, download, Marks, n0, pct, plural, secs } from './common'

/* Several results on the same pictures: a summary in words, the scoreboard, the curves, how each was run, per class, how far they agree,
   and the pictures side by side. The results come from one comparison run, or the user picks them (adhoc). */
export const mColor = (k: number) => `var(--m${(k % 8) + 1})`

export function Compare({ g, adhoc, onOpen, onDelete, onEdit, onCombined }: {
  g: AutoGroup; adhoc?: boolean; onOpen: (rid: string, threshold?: number) => void; onDelete?: () => void; onEdit?: (ids: string[]) => void; onCombined?: (rid: string, from: string[]) => void
}) {
  const ok = g.runs.filter(r => r.status !== 'failed' && r.done > 0)
  const failed = g.runs.filter(r => !ok.includes(r))
  const ids = ok.map(r => r.id)
  const [thr, setThr] = useState<Record<string, number | null>>({})
  const [c, setC] = useState<AutoCompare | null>(null)
  const [err, setErr] = useState('')
  const key = JSON.stringify(thr)
  useEffect(() => { setC(null); setErr('') }, [g.id])
  useEffect(() => {
    if (ids.length < 2) return
    let off = false
    const t = window.setTimeout(() => api.auto.compare(ids, thr).then(x => { if (!off) { setC(x); setErr('') } }).catch(e => { if (!off) setErr((e as Error).message) }), 180)
    return () => { off = true; window.clearTimeout(t) }
  }, [g.id, key]) // eslint-disable-line react-hooks/exhaustive-deps
  const useBest = () => c && setThr(Object.fromEntries(c.models.map(m => [m.id, m.eval?.best ? Math.max(m.floor, m.eval.best.t) : m.threshold])))
  const word = adhoc ? 'results' : 'models'
  return (
    <>
      <section className="xc al-rhead">
        <div className="al-rtitle">
          <h2>{plural(g.runs.length, adhoc ? 'result' : 'model')} <span className="dim">on {g.name}</span></h2>
          <p className="dim">{adhoc ? 'Your choice of results' : g.created} · {c ? `the ${plural(c.pictures, 'picture')} they share` : `the same ${plural(g.images, 'picture')}`}{!adhoc && g.trial ? ` of ${n0(g.total)}` : ''} · {g.classes.join(', ')}</p>
        </div>
        <div className="al-ractions">
          {c && <Downloads c={c} />}
          {onEdit && <button className="ghost sm" onClick={() => onEdit(g.runs.map(r => r.id))} title="Choose which results are compared, also results run on other days"><Icon name="compare" size={12} /> {adhoc ? 'Add or remove results' : 'Add other results'}</button>}
          {onDelete && <button className="ghost sm" onClick={onDelete} aria-label="Delete this comparison" title="Delete this comparison and its results"><Icon name="trash" size={13} /></button>}
        </div>
      </section>
      {failed.map(r => <p key={r.id} className="notice"><b>{r.title}</b> did not run{r.error ? `: ${r.error}` : '.'}</p>)}
      {err && <p className="error">{err}</p>}
      {ids.length < 2 ? <section className="xc al-alone"><p className="hint">At least two {word} need to have run to compare them.{ok.length === 1 ? ` ${ok[0].title} did: its result is still useful on its own.` : ''}</p>
          {ok.length === 1 && <button className="secondary" onClick={() => onOpen(ok[0].id)}>Open the result of {ok[0].title}</button>}</section> : !c ? <p className="hint">Comparing…</p> : (
        <>
          <p className={`al-evalbanner${c.evaluated ? ' ok' : ''}`}>
            <Icon name={c.evaluated ? 'check' : 'info'} size={14} />
            {c.evaluated
              ? <span>Checked against the dataset’s own labels: {plural(c.evaluated.objects, 'labelled object')} of {c.evaluated.classes.map(i => c.classes[i]).join(', ')} in {plural(c.evaluated.pictures, 'picture')}.</span>
              : <span>These pictures have no labels for these classes, so there is no right answer to compare with. The {word} are compared with each other: a box that another one also found is more likely right.</span>}
          </p>
          <InShort c={c} onBest={useBest} />
          <Scores c={c} thr={thr} setThr={setThr} onOpen={onOpen} onBest={useBest} />
          {onCombined && <Combine c={c} ids={ids} thr={thr} onDone={rid => onCombined(rid, ids)} />}
          {c.models.some(m => m.eval?.curve?.length) && <Curves c={c} />}
          <PerClass c={c} />
          <Settings c={c} />
          {c.models.length > 2 && <Agreement c={c} />}
          <Side ids={ids} c={c} thr={thr} />
        </>
      )}
    </>
  )
}

function best(models: AutoCmpModel[], v: (m: AutoCmpModel) => number | null | undefined, low = false) {
  const vals = models.map(v).filter((x): x is number => x != null)
  if (vals.length < 2) return null
  return low ? Math.min(...vals) : Math.max(...vals)
}
const rank = (ms: AutoCmpModel[], v: (m: AutoCmpModel) => number | null | undefined, low = false) =>
  ms.filter(m => v(m) != null).sort((a, b) => (low ? v(a)! - v(b)! : v(b)! - v(a)!))

/* ------------------------------------------------------------------ the summary in words */
function InShort({ c, onBest }: { c: AutoCompare; onBest: () => void }) {
  const ms = c.models
  const Name = ({ m }: { m: AutoCmpModel }) => <b><i className="al-mdot" style={{ background: mColor(ms.indexOf(m)) }} />{m.title}</b>
  const say: ReactNode[] = []
  const byMap = rank(ms, m => m.eval?.total.map50)
  if (byMap.length >= 2) {
    const [a, b2] = byMap, d = (a.eval!.total.map50! - b2.eval!.total.map50!) * 100
    say.push(d < 1
      ? <>For finding the objects, <Name m={a} /> and <Name m={b2} /> are about as good (mAP50 {pct(a.eval!.total.map50, 1)} and {pct(b2.eval!.total.map50, 1)}).</>
      : <><Name m={a} /> finds the objects best: mAP50 {pct(a.eval!.total.map50, 1)}, {d.toFixed(1)} points above {byMap.length > 2 ? 'the next, ' : ''}<Name m={b2} />.</>)
  }
  const byF1 = rank(ms, m => m.eval?.total.f1)
  if (byF1.length >= 2) {
    const a = byF1[0], e = a.eval!.total
    say.push(<>With the confidences set now, <Name m={a} /> makes the fewest mistakes: F1 {pct(e.f1)}, with {plural(e.fp, 'wrong box', 'wrong boxes')} and {plural(e.fn, 'missed object')}.</>)
    const gain = ms.filter(m => m.eval?.best && m.eval.total.f1 != null && m.eval.best.f1 - m.eval.total.f1 > 0.02)
    if (gain.length) say.push(<span className="al-gain">At its own best confidence {gain.map((m, k) => <span key={m.id}>{k ? ', ' : ''}<Name m={m} /> would reach F1 {pct(m.eval!.best!.f1)} (at {Math.round(m.eval!.best!.t * 100)}%)</span>)}.
      <button className="secondary sm" onClick={onBest}><Icon name="spark" size={12} /> Use the best confidences</button></span>)
  }
  if (!c.evaluated) {
    const byC = rank(ms, m => m.confirmed)
    if (byC.length >= 2) say.push(<><Name m={byC[0]} /> agrees most with the others: {pct(byC[0].confirmed)} of its boxes were found by another one too, against {pct(byC[byC.length - 1].confirmed)} for <Name m={byC[byC.length - 1]} />.</>)
    const byN = [...ms].sort((a, b) => b.objects - a.objects)
    if (byN[0].objects !== byN[byN.length - 1].objects) say.push(<><Name m={byN[0]} /> finds the most objects ({n0(byN[0].objects)}), <Name m={byN[byN.length - 1]} /> the fewest ({n0(byN[byN.length - 1].objects)}). More is not better by itself: look at the pictures below.</>)
  }
  const bySpeed = rank(ms, m => m.per_image_s, true)
  if (bySpeed.length >= 2) {
    const a = bySpeed[0], z = bySpeed[bySpeed.length - 1], x = z.per_image_s! / a.per_image_s!
    say.push(x < 1.15 ? <>They run at about the same speed ({secs(a.per_image_s)} per picture).</>
      : <><Name m={a} /> is the fastest ({secs(a.per_image_s)} per picture), {x.toFixed(1)}× faster than <Name m={z} />{new Set(ms.filter(m => m.device).map(m => m.device)).size > 1 ? ' (they did not all run on the same device)' : ''}.</>)
  }
  // results that found almost the same boxes, gathered (A, B and C), so four similar results do not make six sentences
  const top = ms.map((_, i) => i)
  const find = (i: number): number => (top[i] === i ? i : (top[i] = find(top[i])))
  for (let i = 0; i < ms.length; i++) for (let j = i + 1; j < ms.length; j++) if ((c.agreement[i][j] ?? 0) >= 0.97) top[find(j)] = find(i)
  const alike = [...new Set(ms.map((_, i) => find(i)))].map(r => ms.filter((_, i) => find(i) === r)).filter(g => g.length > 1)
  for (const g2 of alike) {
    const words = new Set(g2.map(m => JSON.stringify(Object.fromEntries(Object.entries(m.settings.words).map(([k, w]) => [k.toLowerCase(), w])))))
    say.push(<>{g2.map((m, k) => <span key={m.id}>{k ? (k === g2.length - 1 ? ' and ' : ', ') : ''}<Name m={m} /></span>)} found almost exactly the same boxes{words.size > 1 && !g2.some(m => m.model === 'combined') ? ': their different words changed very little' : ''}.</>)
  }
  const own = ms.filter(m => m.eval).map(m => m.eval!.own.join())
  if (new Set(own).size > 1) say.push(<span className="dim">They were not all asked for the same classes, so mAP50 is over different classes: compare them class by class below.</span>)
  const more = ms.filter(m => m.settings.pictures > c.pictures)
  if (more.length) say.push(<span className="dim">Only the {plural(c.pictures, 'picture')} they all have are compared ({more.map(m => `${m.title}: ${n0(m.settings.pictures)}`).join(', ')}).</span>)
  if (!say.length) return null
  return (
    <section className="md-card al-short">
      <header><h3>In short</h3></header>
      <ul>{say.map((x, i) => <li key={i}>{x}</li>)}</ul>
    </section>
  )
}

/* ------------------------------------------------------------------ the scoreboard */
const EXPLAIN: [string, string][] = [
  ['mAP50', 'How well the model ranks right boxes above wrong ones, over all confidences, averaged over the classes (a box is right when it overlaps a labelled object of its class by at least half). It does not depend on the slider: the fairest single number to compare models.'],
  ['Precision', 'Of the boxes kept at this confidence, the share that is right. Low precision: many wrong boxes to delete.'],
  ['Recall', 'Of the labelled objects, the share that was found. Low recall: many objects to draw by hand.'],
  ['F1', 'Precision and recall in one number (their harmonic mean): the fewer mistakes of both kinds, the higher.'],
  ['Best', 'The confidence where F1 is highest for this model: a good place for its slider.'],
  ['Confirmed', 'The share of its boxes that another model also found (same class, overlapping by half). Useful when there are no labels.'],
  ['Speed', 'Time per picture, without loading the model. On the device shown under the name.'],
]

function Scores({ c, thr, setThr, onOpen, onBest }: { c: AutoCompare; thr: Record<string, number | null>; setThr: (t: Record<string, number | null>) => void; onOpen: (rid: string, threshold?: number) => void; onBest: () => void }) {
  const ms = c.models
  const ev = !!c.evaluated
  const mx = { obj: Math.max(1, ...ms.map(m => m.objects)), speed: Math.max(1e-9, ...ms.map(m => m.per_image_s ?? 0)) }
  const b = {
    map: best(ms, m => m.eval?.total.map50), f1: best(ms, m => m.eval?.total.f1), p: best(ms, m => m.eval?.total.p), r: best(ms, m => m.eval?.total.r),
    speed: best(ms, m => m.per_image_s, true), conf: best(ms, m => m.confirmed),
  }
  const is = (v: number | null | undefined, x: number | null) => v != null && x != null && Math.abs(v - x) < 1e-9
  const anyBest = ms.some(m => m.eval?.best)
  return (
    <section className="md-card">
      <header><h3>Scoreboard</h3><span className="md-hint">Each one keeps its own confidence: move a slider and the numbers change at once (nothing runs again).</span>
        <span className="spacer" />
        {anyBest && <button className="secondary sm" onClick={onBest} title="Set each slider to the confidence with that model's best F1"><Icon name="spark" size={12} /> Best confidence for each</button>}
        <button className="ghost sm" onClick={() => setThr({})} title="Back to each model's starting confidence">Reset</button>
      </header>
      <div className="di-scroll">
        <table className="md-table al-score">
          <thead><tr>
            <th>Model</th><th>Confidence</th>
            {ev && <><th title={EXPLAIN[0][1]}>mAP50</th><th title={EXPLAIN[3][1]}>F1</th><th title={EXPLAIN[1][1]}>Precision</th><th title={EXPLAIN[2][1]}>Recall</th></>}
            <th title={EXPLAIN[5][1]}>Confirmed</th><th>Objects</th><th title={EXPLAIN[6][1]}>Speed</th><th />
          </tr></thead>
          <tbody>{ms.map((m, k) => {
            const e = m.eval?.total, bt = m.eval?.best
            const here = bt && Math.abs(bt.t - m.threshold) < 0.005
            return (
              <tr key={m.id}>
                <td><b><i className="al-mdot" style={{ background: mColor(k) }} />{m.title}</b>{m.device && <small className="al-sub">{m.device}</small>}</td>
                <td>
                  <div className="al-cslider">
                    <input type="range" min={m.floor} max={0.95} step={0.01} value={m.threshold} aria-label={`Confidence for ${m.title}`} onChange={ev2 => setThr({ ...thr, [m.id]: +ev2.target.value })} />
                    <output>{Math.round(m.threshold * 100)}%</output>
                  </div>
                  {bt && <button className={`al-sug${here ? ' on' : ''}`} disabled={!!here} onClick={() => setThr({ ...thr, [m.id]: Math.max(m.floor, bt.t) })} title={`Precision ${pct(bt.p)}, recall ${pct(bt.r)} there`}>
                    {here ? 'at its best F1' : `best F1 ${pct(bt.f1)} at ${Math.round(bt.t * 100)}%`}</button>}
                </td>
                {ev && <>
                  <td><Bar v={e?.map50} max={1} best={is(e?.map50, b.map)}>{pct(e?.map50, 1)}</Bar></td>
                  <td><Bar v={e?.f1} max={1} best={is(e?.f1, b.f1)}>{pct(e?.f1)}</Bar></td>
                  <td><Bar v={e?.p} max={1} best={is(e?.p, b.p)}>{pct(e?.p)}{e && <small className="al-sub">{n0(e.fp)} wrong</small>}</Bar></td>
                  <td><Bar v={e?.r} max={1} best={is(e?.r, b.r)}>{pct(e?.r)}{e && <small className="al-sub">{n0(e.fn)} missed</small>}</Bar></td>
                </>}
                <td><Bar v={m.confirmed} max={1} best={!ev && is(m.confirmed, b.conf)}>{pct(m.confirmed)}</Bar></td>
                <td><Bar v={m.objects} max={mx.obj}>{n0(m.objects)}<small className="al-sub">in {n0(m.with_objects)} pictures</small></Bar></td>
                <td><Bar v={m.per_image_s} max={mx.speed} best={is(m.per_image_s, b.speed)}>{m.per_image_s == null ? '–' : `${secs(m.per_image_s)}`}{m.per_image_s != null && <small className="al-sub">per picture</small>}</Bar></td>
                <td><button className="ghost sm" onClick={() => onOpen(m.id, m.threshold)} title="Open this result at this confidence: its pictures, its own numbers, saving its labels">Open <Icon name="next" size={11} /></button></td>
              </tr>
            )
          })}</tbody>
        </table>
      </div>
      <details className="al-explain">
        <summary>What do these numbers mean?</summary>
        <dl>{EXPLAIN.filter(([k]) => ev || !['mAP50', 'Precision', 'Recall', 'F1', 'Best'].includes(k)).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      </details>
    </section>
  )
}

/* ------------------------------------------------------------------ combining */
function Combine({ c, ids, thr, onDone }: { c: AutoCompare; ids: string[]; thr: Record<string, number | null>; onDone: (rid: string) => void }) {
  const n = c.models.length
  const [votes, setVotes] = useState(Math.max(2, Math.ceil(n / 2)))
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const go = () => {
    setBusy(true); setErr('')
    api.auto.combine(ids, Object.fromEntries(c.models.map(m => [m.id, thr[m.id] ?? m.threshold])), votes)
      .then(r => onDone(r.run)).catch(e => setErr((e as Error).message)).finally(() => setBusy(false))
  }
  const v = Math.min(votes, n)
  return (
    <section className="md-card al-combine">
      <header><h3>Combine them into one result</h3><span className="md-hint">A box that several models found is more likely right: combining usually gives fewer wrong boxes than any one model.</span></header>
      <div className="al-combrow">
        <label>Keep a box when
          <select value={v} onChange={e => setVotes(+e.target.value)} aria-label="How many results must agree">
            {Array.from({ length: n }, (_, k) => k + 1).map(k => <option key={k} value={k}>{k === n ? `all ${n}` : `${k} of ${n}`}</option>)}
          </select>
          {v === 1 ? 'found it (all boxes, overlapping ones merged)' : 'found it'}
        </label>
        <button className="primary" disabled={busy} onClick={go}><Icon name="spark" size={14} /> {busy ? 'Combining…' : 'Make the combined result'}</button>
      </div>
      <p className="hint">Each model counts at the confidence of its slider above. The boxes that agree are averaged; their confidence is the sum of the models' confidences divided by {n}, so its slider asks for stronger agreement. The new result is added to this comparison: check it against the others, then save its labels like any result.{c.models.some(m => m.eval && m.eval.own.length < (c.evaluated?.classes.length ?? 0)) ? ' A class only some of them looked for needs that many of those.' : ''}</p>
      {err && <p className="error">{err}</p>}
    </section>
  )
}

/* ------------------------------------------------------------------ downloads */
function Downloads({ c }: { c: AutoCompare }) {
  const [open, setOpen] = useState(false)
  const base = `autolabel-${c.name.replace(/[^\w.-]+/g, '-')}-${c.models.length}-models`
  const ev = !!c.evaluated
  const f = (v: number | null | undefined, d = 4) => (v == null ? '' : v.toFixed(d))
  const csv = () => {
    const q = (x: string) => (/[",\n]/.test(x) ? `"${x.replace(/"/g, '""')}"` : x)
    const rows: string[][] = [['model', 'made', 'device', 'confidence', 'mAP50', 'F1', 'precision', 'recall', 'TP', 'FP', 'FN', 'best F1 confidence', 'best F1', 'confirmed', 'objects', 'pictures with objects', 'ms per picture', 'pictures compared']]
    for (const m of c.models) {
      const e = m.eval?.total
      rows.push([m.title, m.settings.created ?? '', m.device ?? '', f(m.threshold, 2), f(e?.map50), f(e?.f1), f(e?.p), f(e?.r), e ? String(e.tp) : '', e ? String(e.fp) : '', e ? String(e.fn) : '',
        f(m.eval?.best?.t, 3), f(m.eval?.best?.f1), f(m.confirmed), String(m.objects), String(m.with_objects), m.per_image_s == null ? '' : (m.per_image_s * 1000).toFixed(1), String(c.pictures)])
    }
    rows.push([], ['class', 'model', 'words', 'labelled', 'found', 'AP50', 'precision', 'recall', 'F1'])
    c.classes.forEach((name, i) => c.models.forEach(m => {
      const e = m.eval?.classes[String(i)]
      const w = Object.entries(m.settings.words).find(([k]) => k.toLowerCase() === name.toLowerCase())?.[1]
      rows.push([name, m.title, w ?? 'not asked', e ? String(e.gt) : '', String(m.counts[i] ?? 0), f(e?.ap50), f(e?.p), f(e?.r), f(e?.f1)])
    }))
    download(`${base}.csv`, rows.map(r => r.map(q).join(',')).join('\n') + '\n', 'text/csv')
  }
  const tex = () => {
    const esc = (x: string) => x.replace(/([&%$#_{}])/g, '\\$1').replace(/~/g, '\\textasciitilde{}')
    const col = (v: (m: AutoCmpModel) => number | null | undefined, low = false) => {
      const vals = c.models.map(v)
      const b = best(c.models, v, low)
      return vals.map(x => (x == null ? '--' : b != null && Math.abs(x - b) < 1e-9 ? `\\textbf{${(x * (low ? 1000 : 100)).toFixed(1)}}` : (x * (low ? 1000 : 100)).toFixed(1)))
    }
    const cols: [string, string[]][] = [
      ...(ev ? [['mAP50', col(m => m.eval?.total.map50)], ['P', col(m => m.eval?.total.p)], ['R', col(m => m.eval?.total.r)], ['F1', col(m => m.eval?.total.f1)]] as [string, string[]][] : [['Confirmed', col(m => m.confirmed)]] as [string, string[]][]),
      ['ms/img', col(m => m.per_image_s, true)],
    ]
    const lines = [
      '% made by AllYolo, Auto-label comparison; needs \\usepackage{booktabs}',
      '\\begin{table}[t]', '\\centering',
      `\\caption{Zero-shot detectors on ${esc(c.name)} (${c.pictures} pictures${ev ? ', IoU 0.5' : ''}; ${esc(c.classes.join(', '))}). Best in bold.}`,
      `\\begin{tabular}{l${'r'.repeat(cols.length + 1)}}`, '\\toprule',
      `Model & Conf. & ${cols.map(x => x[0]).join(' & ')} \\\\`, '\\midrule',
      ...c.models.map((m, k) => `${esc(m.title)} & ${m.threshold.toFixed(2)} & ${cols.map(x => x[1][k]).join(' & ')} \\\\`),
      '\\bottomrule', '\\end{tabular}', '\\end{table}',
    ]
    download(`${base}.tex`, lines.join('\n') + '\n', 'application/x-tex')
  }
  return (
    <div className="al-presets">
      <button className="ghost sm" aria-expanded={open} onClick={() => setOpen(o => !o)} onBlur={() => window.setTimeout(() => setOpen(false), 150)}><Icon name="download" size={12} /> Download</button>
      {open && (
        <div className="al-menu al-menu-r" role="menu">
          <button role="menuitem" onMouseDown={e => e.preventDefault()} onClick={() => { csv(); setOpen(false) }}><b>Table (CSV)</b><small>Every number of the scoreboard and per class, for Excel or Python</small></button>
          <button role="menuitem" onMouseDown={e => e.preventDefault()} onClick={() => { tex(); setOpen(false) }}><b>LaTeX table</b><small>The scoreboard for a paper (booktabs), best values in bold, at the current sliders</small></button>
        </div>
      )}
    </div>
  )
}

/* ------------------------------------------------------------------ the curves */
const W = 360, H = 230, L = 40, R = 12, T = 12, B = 34
function Curves({ c }: { c: AutoCompare }) {
  const ms = c.models.map((m, k) => ({ m, k })).filter(x => x.m.eval?.curve?.length)
  const lo = Math.min(...ms.map(x => x.m.floor))
  const [hover, setHover] = useState<number | null>(null)
  const sx = (v: number, a: number, b: number) => L + ((v - a) / (b - a || 1)) * (W - L - R)
  const sy = (v: number) => T + (1 - v) * (H - T - B)
  const at = (m: AutoCmpModel, t: number) => {
    const cv = m.eval!.curve!
    return cv.reduce((a, p) => (Math.abs(p[0] - t) < Math.abs(a[0] - t) ? p : a), cv[0])
  }
  const grid = [0, 0.25, 0.5, 0.75, 1]
  const Axes = ({ xa, xb, xl, yl, xt }: { xa: number; xb: number; xl: string; yl: string; xt: number[] }) => (
    <g className="al-axes">
      {grid.map(v => <g key={v}><line x1={L} x2={W - R} y1={sy(v)} y2={sy(v)} /><text x={L - 6} y={sy(v) + 3.5} textAnchor="end">{v * 100}%</text></g>)}
      {xt.map(v => <text key={v} x={sx(v, xa, xb)} y={H - B + 15} textAnchor="middle">{Math.round(v * 100)}%</text>)}
      <text className="al-axt" x={(L + W - R) / 2} y={H - 4} textAnchor="middle">{xl}</text>
      <text className="al-axt" x={10} y={(T + H - B) / 2} textAnchor="middle" transform={`rotate(-90 10 ${(T + H - B) / 2})`}>{yl}</text>
    </g>
  )
  const move = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    const x = ((e.clientX - r.left) / r.width) * W
    const t = lo + ((x - L) / (W - L - R)) * (0.95 - lo)
    setHover(t < lo - 0.02 || t > 0.97 ? null : Math.min(0.95, Math.max(lo, t)))
  }
  const ft = [lo, ...[0.25, 0.5, 0.75].filter(v => v > lo + 0.08), 0.95]
  return (
    <section className="md-card">
      <header><h3>How the confidence changes the result</h3><span className="md-hint">Each line is one model over all confidences. The dot is where its slider is now, the ring its best F1.</span></header>
      <p className="al-legend al-mlegend">{ms.map(({ m, k }) => <span key={m.id}><i style={{ background: mColor(k) }} />{m.title}</span>)}</p>
      <div className="al-two al-curves">
        <figure>
          <figcaption><b>F1 by confidence</b> <span className="dim">higher is better; the top of a line is the confidence to choose</span></figcaption>
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="F1 by confidence for each model" onPointerMove={move} onPointerLeave={() => setHover(null)}>
            <Axes xa={lo} xb={0.95} xl="Confidence" yl="F1" xt={ft} />
            {ms.map(({ m, k }) => {
              const cv = m.eval!.curve!, bt = m.eval!.best, now = at(m, m.threshold)
              return (
                <g key={m.id} style={{ color: mColor(k) }}>
                  <polyline fill="none" stroke="currentColor" strokeWidth={2} strokeLinejoin="round" points={cv.map(p => `${sx(p[0], lo, 0.95)},${sy(p[3])}`).join(' ')} />
                  {bt && <circle cx={sx(bt.t, lo, 0.95)} cy={sy(bt.f1)} r={6} fill="none" stroke="currentColor" strokeWidth={1.5} />}
                  <circle cx={sx(m.threshold, lo, 0.95)} cy={sy(now[3])} r={4} fill="currentColor" stroke="var(--card)" strokeWidth={2} />
                </g>
              )
            })}
            {hover != null && <line className="al-cross" x1={sx(hover, lo, 0.95)} x2={sx(hover, lo, 0.95)} y1={T} y2={H - B} />}
          </svg>
          {hover != null && (
            <div className="al-tip" style={{ left: `${(sx(hover, lo, 0.95) / W) * 100}%` }}>
              <b>At {Math.round(hover * 100)}%</b>
              {ms.map(({ m, k }) => { const p = at(m, hover); return <span key={m.id}><i style={{ background: mColor(k) }} />{m.title}: F1 {pct(p[3])} · P {pct(p[1])} · R {pct(p[2])}</span> })}
            </div>
          )}
        </figure>
        <figure>
          <figcaption><b>Precision against recall</b> <span className="dim">towards the top right is better</span></figcaption>
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Precision against recall for each model">
            <Axes xa={0} xb={1} xl="Recall: objects found" yl="Precision" xt={[0, 0.25, 0.5, 0.75, 1]} />
            {ms.map(({ m, k }) => {
              const cv = m.eval!.curve!.filter(p => p[1] != null), now = at(m, m.threshold)
              return (
                <g key={m.id} style={{ color: mColor(k) }}>
                  <polyline fill="none" stroke="currentColor" strokeWidth={2} strokeLinejoin="round" points={cv.map(p => `${sx(p[2], 0, 1)},${sy(p[1]!)}`).join(' ')} />
                  {now[1] != null && <circle cx={sx(now[2], 0, 1)} cy={sy(now[1])} r={4} fill="currentColor" stroke="var(--card)" strokeWidth={2}><title>{`${m.title} at ${Math.round(m.threshold * 100)}%: precision ${pct(now[1])}, recall ${pct(now[2])}`}</title></circle>}
                </g>
              )
            })}
          </svg>
        </figure>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ per class */
function PerClass({ c }: { c: AutoCompare }) {
  const ev = c.evaluated
  return (
    <section className="md-card">
      <header><h3>Per class</h3><span className="md-hint">{ev ? 'Objects found; for labelled classes also AP50, precision and recall at the sliders' : 'Objects found by each model'}</span></header>
      <div className="di-scroll">
        <table className="md-table al-ctable">
          <thead><tr><th>Class</th>{ev && <th className="num">Labelled</th>}{c.models.map((m, k) => <th key={m.id} className="num"><i className="al-mdot" style={{ background: mColor(k) }} />{m.title}</th>)}</tr></thead>
          <tbody>{c.classes.map((name, i) => {
            const graded = !!ev?.classes.includes(i)
            const apv = c.models.map(m => m.eval?.classes[String(i)]?.ap50 ?? null)
            const top = graded ? best(c.models, m => m.eval?.classes[String(i)]?.ap50) : null
            const cnt = Math.max(1, ...c.models.map(m => m.counts[i] ?? 0))
            const gt = c.models.map(m => m.eval?.classes[String(i)]?.gt).find(x => x != null)
            return (
              <tr key={name}>
                <td><i className="al-dot" style={{ background: classColor(i) }} />{name}</td>
                {ev && <td className="num">{graded && gt != null ? n0(gt) : <span className="dim">–</span>}</td>}
                {c.models.map((m, k) => {
                  const asked = Object.keys(m.settings.words).some(w => w.toLowerCase() === name.toLowerCase())
                  const e = m.eval?.classes[String(i)]
                  if (!asked) return <td key={m.id} className="num dim" title="This result did not look for this class">not asked</td>
                  return (
                    <td key={m.id} className="num">
                      <span className="al-cell"><span className="al-mini"><i style={{ width: `${(100 * (m.counts[i] ?? 0)) / cnt}%` }} /></span>{n0(m.counts[i] ?? 0)}</span>
                      {graded && e && <><small className={`al-sub${top != null && apv[k] === top ? ' win' : ''}`}>AP50 {pct(apv[k], 1)}</small><small className="al-sub">P {pct(e.p)} · R {pct(e.r)}</small></>}
                    </td>
                  )
                })}
              </tr>
            )
          })}</tbody>
        </table>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ how each was run */
function Settings({ c }: { c: AutoCompare }) {
  const ms = c.models
  const rows: [string, (m: AutoCmpModel) => string][] = [
    ...c.classes.map((n): [string, (m: AutoCmpModel) => string] => [`Words for “${n}”`, m => Object.entries(m.settings.words).find(([w]) => w.toLowerCase() === n.toLowerCase())?.[1] ?? 'not asked']),
    ['Image size', m => (m.model === 'combined' ? 'as its results' : m.settings.imgsz ? `${m.settings.imgsz} px` : 'the model’s own')],
    ['Small objects (tiles)', m => (m.model === 'combined' ? 'as its results' : m.settings.slice ? `tiles of ${m.settings.slice} px` : 'no')],
    ['One class per object', m => (m.model === 'combined' ? 'as its results' : m.settings.exclusive == null ? '–' : m.settings.exclusive ? 'yes' : 'no')],
    ['Pictures in the result', m => `${n0(m.settings.pictures)}${m.settings.trial ? ' (a trial)' : ''}`],
    ['Run on', m => m.device ?? '–'],
    ['Made', m => m.settings.created ?? '–'],
  ]
  const diff = rows.filter(([, f]) => new Set(ms.map(f)).size > 1).length
  return (
    <section className="md-card">
      <header><h3>How each was run</h3><span className="md-hint">{diff ? `Marked: what differs (${plural(diff, 'setting')}). Results of the same model with other words show what the words change.` : 'All were run with the same words and settings.'}</span></header>
      <div className="di-scroll">
        <table className="md-table al-set">
          <thead><tr><th />{ms.map((m, k) => <th key={m.id}><i className="al-mdot" style={{ background: mColor(k) }} />{m.title}</th>)}</tr></thead>
          <tbody>{rows.map(([label, f]) => {
            const vals = ms.map(f), differs = new Set(vals).size > 1
            return <tr key={label} className={differs ? 'diff' : ''}><th scope="row">{differs && <i className="al-diff" aria-label="differs" />}{label}</th>{vals.map((v, k) => <td key={ms[k].id} className={v === 'not asked' ? 'dim' : ''}>{v}</td>)}</tr>
          })}</tbody>
        </table>
      </div>
    </section>
  )
}

function Agreement({ c }: { c: AutoCompare }) {
  return (
    <section className="md-card">
      <header><h3>How far the models agree</h3><span className="md-hint">Share of boxes the two found alike: same class, overlapping by at least half (F1 of one against the other).</span></header>
      <div className="di-scroll">
        <table className="di-pairs">
          <thead><tr><th />{c.models.map((m, k) => <th key={m.id}><span title={m.title}><i className="al-mdot" style={{ background: mColor(k) }} />{m.title}</span></th>)}</tr></thead>
          <tbody>{c.models.map((m, i) => (
            <tr key={m.id}><th scope="row"><span title={m.title}>{m.title}</span></th>
              {c.agreement[i].map((v, j) => i === j ? <td key={j} className="self" /> : <td key={j} className={v != null && v > 0.55 ? 'hi' : ''} style={{ ['--v' as string]: `${Math.round((v ?? 0) * 100)}%` }}>{pct(v)}</td>)}
            </tr>
          ))}</tbody>
        </table>
      </div>
    </section>
  )
}

function Side({ ids, c, thr }: { ids: string[]; c: AutoCompare; thr: Record<string, number | null> }) {
  const [sort, setSort] = useState(c.evaluated ? 'missed' : 'disagree')
  const [pics, setPics] = useState<{ total: number; items: AutoCmpPic[] } | null>(null)
  const [err, setErr] = useState('')
  const seq = useRef(0)
  const key = JSON.stringify(thr)
  const more = useCallback(async (offset: number) => {
    const s = ++seq.current
    try {
      const p = await api.auto.comparePictures({ runs: ids, thresholds: thr, sort, offset, limit: 8 })
      if (s === seq.current) setPics(o => (offset && o ? { total: p.total, items: [...o.items, ...p.items] } : p))
    } catch (e) { setErr((e as Error).message) }
  }, [ids.join(), key, sort]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { const t = window.setTimeout(() => more(0), 250); return () => window.clearTimeout(t) }, [more])
  const cols = useMemo(() => [...(c.evaluated ? [{ id: 'gt', title: 'Labels' }] : []), ...c.models.map(m => ({ id: m.id, title: m.title }))], [c])
  const [big, setBig] = useState<number | null>(null)
  return (
    <section className="md-card al-side">
      <header>
        <h3>Side by side</h3>
        <span className="spacer" />
        <label className="di-size">Order
          <select value={sort} onChange={e => setSort(e.target.value)}>
            {c.evaluated && <option value="missed">Most mistakes first</option>}
            <option value="disagree">Where they disagree most</option><option value="name">By name</option>
          </select>
        </label>
      </header>
      {err && <p className="error">{err}</p>}
      <div className="al-sgrid" style={{ gridTemplateColumns: `repeat(${cols.length}, minmax(150px, 1fr))` }}>
        {cols.map((x, k) => <b key={x.id} className="al-shead">{x.id !== 'gt' && <i className="al-mdot" style={{ background: mColor(k - (c.evaluated ? 1 : 0)) }} />}{x.title}</b>)}
        {pics?.items.map(p => cols.map(x => {
          const boxes = (x.id === 'gt' ? p.gt ?? [] : p.m[x.id] ?? []).map((d, k) => ({ d, k }))
          return (
            <figure key={`${p.i}-${x.id}`} className="al-scell" onClick={() => setBig(pics.items.indexOf(p))} title="Open larger, with class names">
              <span className="md-thumb" style={{ aspectRatio: `${p.w / p.h}` }}><img loading="lazy" src={api.auto.image(ids[0], p.i, 480)} alt="" /><Marks boxes={boxes} dashed={x.id === 'gt'} /></span>
              <figcaption>{x.id === cols[0].id && <span className="md-cname" title={p.i}>{p.i.split('/').slice(1).join('/')}</span>}<span className="dim">{boxes.length}</span></figcaption>
            </figure>
          )
        }))}
      </div>
      {pics && pics.items.length < pics.total && <div className="md-more"><button className="secondary" onClick={() => more(pics.items.length)}>Show more ({n0(pics.total - pics.items.length)} left)</button></div>}
      {big != null && pics?.items[big] && <Zoom p={pics.items[big]} c={c} cols={cols} src={api.auto.image(ids[0], pics.items[big].i, 1280)} onClose={() => setBig(null)}
        onPrev={big > 0 ? () => setBig(big - 1) : undefined} onNext={big < pics.items.length - 1 ? () => setBig(big + 1) : undefined} />}
      <p className="md-hint al-legend">{c.classes.map((n, i) => <span key={n}><i style={{ background: classColor(i) }} />{n}</span>)}{c.evaluated && <span className="dim">Labels: dashed</span>}</p>
    </section>
  )
}

/* One picture larger: the labels and every model next to each other, with class names and confidences. */
function Zoom({ p, c, cols, src, onClose, onPrev, onNext }: {
  p: AutoCmpPic; c: AutoCompare; cols: { id: string; title: string }[]; src: string; onClose: () => void; onPrev?: () => void; onNext?: () => void
}) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); else if (e.key === 'ArrowLeft' && onPrev) onPrev(); else if (e.key === 'ArrowRight' && onNext) onNext() }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose, onPrev, onNext])
  const n = cols.length
  const per = n <= 2 ? n : n <= 4 ? 2 : 3
  return (
    <div className="modal-back md-viewer" role="dialog" aria-modal="true" aria-label={p.i} onClick={onClose}>
      <div className="al-zoom" onClick={e => e.stopPropagation()}>
        <header>
          <b title={p.i}>{p.i}</b>
          <span className="dim">{p.gt ? `${plural(p.gt.length, 'labelled object')} · ` : ''}{p.disagree ? `${plural(p.disagree, 'box', 'boxes')} the models disagree on` : 'the models agree'}</span>
          <span className="spacer" />
          <button className="ghost sm" disabled={!onPrev} onClick={onPrev} aria-label="Previous picture">‹ Previous</button>
          <button className="ghost sm" disabled={!onNext} onClick={onNext} aria-label="Next picture">Next ›</button>
          <button className="ghost sm" onClick={onClose} aria-label="Close"><Icon name="x" size={13} /></button>
        </header>
        <div className="al-zgrid" style={{ gridTemplateColumns: `repeat(${per}, minmax(0, 1fr))` }}>
          {cols.map((x, k) => {
            const boxes = (x.id === 'gt' ? p.gt ?? [] : p.m[x.id] ?? []).map((d, j) => ({ d, k: j }))
            return (
              <figure key={x.id}>
                <figcaption>{x.id !== 'gt' && <i className="al-mdot" style={{ background: mColor(k - (c.evaluated ? 1 : 0)) }} />}<b>{x.title}</b> <span className="dim">{plural(boxes.length, 'box', 'boxes')}</span></figcaption>
                <span className="al-zpic" style={{ aspectRatio: `${p.w / p.h}` }}><img src={src} alt="" /><Marks boxes={boxes} names={c.classes} dashed={x.id === 'gt'} /></span>
              </figure>
            )
          })}
        </div>
      </div>
    </div>
  )
}
