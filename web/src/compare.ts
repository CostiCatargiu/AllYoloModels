import type { Parsed } from './replay'
import type { Det } from './types'

export interface Side {
  label: string
  model: string
  data: Parsed
  names: Record<number, string>
}

export interface PerFrame { a: number; b: number; both: number }

export interface ClassRow {
  id: number
  a: number
  b: number
  both: number
  confA: number          // sum of confidences
  confB: number
}

export interface Analysis {
  compared: number[]                 // frames processed by both runs
  perFrame: (PerFrame | undefined)[]
  diff: number[]                     // boxes only one model found, per frame (-1 = not compared)
  classes: ClassRow[]
  totals: { a: number; b: number; both: number; onlyA: number; onlyB: number }
  agreement: number                  // 2 * both / (a + b)
  ms: { a: Stats; b: Stats }
  conf: { a: number; b: number; matchedA: number; matchedB: number }
  hist: { a: number[]; b: number[] }
  hotspots: number[]
}

export interface Stats { mean: number; median: number; p95: number; max: number }

const iou = (p: Det, q: Det) => {
  const w = Math.min(p[4], q[4]) - Math.max(p[2], q[2])
  const h = Math.min(p[5], q[5]) - Math.max(p[3], q[3])
  if (w <= 0 || h <= 0) return 0
  const i = w * h
  return i / ((p[4] - p[2]) * (p[5] - p[3]) + (q[4] - q[2]) * (q[5] - q[3]) - i)
}

/** Greedy matching of boxes of the same class, best overlap first. Returns, for each box, the index of its partner or -1. */
export function matchFrame(A: Det[], B: Det[], thr: number): { ma: number[]; mb: number[] } {
  const ma = new Array<number>(A.length).fill(-1)
  const mb = new Array<number>(B.length).fill(-1)
  const cand: [number, number, number][] = []
  for (let i = 0; i < A.length; i++)
    for (let j = 0; j < B.length; j++) {
      if (A[i][0] !== B[j][0]) continue
      const v = iou(A[i], B[j])
      if (v >= thr) cand.push([v, i, j])
    }
  cand.sort((x, y) => y[0] - x[0])
  for (const [, i, j] of cand) {
    if (ma[i] === -1 && mb[j] === -1) { ma[i] = j; mb[j] = i }
  }
  return { ma, mb }
}

function stats(v: number[]): Stats {
  if (!v.length) return { mean: 0, median: 0, p95: 0, max: 0 }
  const s = [...v].sort((x, y) => x - y)
  const q = (p: number) => s[Math.min(s.length - 1, Math.floor(p * s.length))]
  return { mean: v.reduce((x, y) => x + y, 0) / v.length, median: q(0.5), p95: q(0.95), max: s[s.length - 1] }
}

export function analyse(fa: Det[][], fb: Det[][], A: Side, B: Side, thr: number): Analysis {
  const n = Math.max(fa.length, fb.length)
  const compared: number[] = []
  const perFrame: (PerFrame | undefined)[] = new Array(n).fill(undefined)
  const diff = new Array<number>(n).fill(-1)
  const cls = new Map<number, ClassRow>()
  const row = (id: number) => {
    let r = cls.get(id)
    if (!r) { r = { id, a: 0, b: 0, both: 0, confA: 0, confB: 0 }; cls.set(id, r) }
    return r
  }
  const t = { a: 0, b: 0, both: 0, onlyA: 0, onlyB: 0 }
  const hist = { a: new Array<number>(10).fill(0), b: new Array<number>(10).fill(0) }
  let cA = 0, cB = 0, mA = 0, mB = 0, nM = 0
  const msA: number[] = [], msB: number[] = []
  for (let f = 0; f < n; f++) {
    if (!A.data.seen[f] || !B.data.seen[f]) continue
    compared.push(f)
    const a = fa[f] ?? [], b = fb[f] ?? []
    const { ma } = matchFrame(a, b, thr)
    const both = ma.filter(x => x >= 0).length
    perFrame[f] = { a: a.length, b: b.length, both }
    diff[f] = a.length - both + (b.length - both)
    t.a += a.length; t.b += b.length; t.both += both
    a.forEach((d, i) => {
      row(d[0]).a++; row(d[0]).confA += d[1]; cA += d[1]
      hist.a[Math.min(9, Math.floor(d[1] * 10))]++
      if (ma[i] >= 0) { row(d[0]).both++; mA += d[1]; mB += b[ma[i]][1]; nM++ }
    })
    b.forEach(d => { row(d[0]).b++; row(d[0]).confB += d[1]; cB += d[1]; hist.b[Math.min(9, Math.floor(d[1] * 10))]++ })
    if (A.data.ms[f] > 0) msA.push(A.data.ms[f])
    if (B.data.ms[f] > 0) msB.push(B.data.ms[f])
  }
  t.onlyA = t.a - t.both
  t.onlyB = t.b - t.both
  // the frames where the two disagree most, at least 15 frames apart so they are different moments
  const order = compared.filter(f => diff[f] > 0).sort((x, y) => diff[y] - diff[x])
  const hotspots: number[] = []
  for (const f of order) {
    if (hotspots.every(h => Math.abs(h - f) >= 15)) hotspots.push(f)
    if (hotspots.length >= 8) break
  }
  return {
    compared, perFrame, diff,
    classes: [...cls.values()].sort((x, y) => (y.a + y.b) - (x.a + x.b)),
    totals: t,
    agreement: t.a + t.b ? (2 * t.both) / (t.a + t.b) : 1,
    ms: { a: stats(msA), b: stats(msB) },
    conf: { a: t.a ? cA / t.a : 0, b: t.b ? cB / t.b : 0, matchedA: nM ? mA / nM : 0, matchedB: nM ? mB / nM : 0 },
    hist, hotspots,
  }
}

const pct = (x: number) => `${Math.round(x * 100)}%`
const f1 = (x: number) => x.toFixed(1)

/** Plain-language findings. They describe how the models differ; without ground truth they cannot say who is right. */
export function conclusions(r: Analysis, A: Side, B: Side, thr: number, overlap: boolean, names: Record<number, string>): string[] {
  const out: string[] = []
  if (!r.compared.length) return ['The two runs have no frame in common, so there is nothing to compare yet.']
  const fast = r.ms.a.mean && r.ms.b.mean ? (r.ms.a.mean < r.ms.b.mean ? A : B) : null
  if (fast) {
    const slow = fast === A ? B : A
    const [mf, ms] = fast === A ? [r.ms.a.mean, r.ms.b.mean] : [r.ms.b.mean, r.ms.a.mean]
    out.push(`${fast.label} is ${f1(ms / mf)}× faster: ${f1(mf)} ms per frame against ${f1(ms)} ms for ${slow.label}.` +
      (overlap ? ' Both ran at the same time on the same machine, so each slowed the other. For a fair speed number, run them one after the other.' : ''))
  }
  const { a, b, both, onlyA, onlyB } = r.totals
  if (a || b) {
    const more = a === b ? null : a > b ? A : B
    out.push(more
      ? `${more.label} reports more objects: ${a} for ${A.label} and ${b} for ${B.label} (${pct(Math.abs(a - b) / Math.max(a, b))} difference).`
      : `Both report ${a} objects in total.`)
  }
  out.push(`${pct(r.agreement)} of the boxes agree (same class, overlap of ${thr.toFixed(2)} or more): ${both} shared, ${onlyA} only from ${A.label}, ${onlyB} only from ${B.label}.`)
  const rows = r.classes.filter(c => Math.abs(c.a - c.b) >= Math.max(5, 0.1 * Math.max(c.a, c.b))).sort((x, y) => Math.abs(y.a - y.b) - Math.abs(x.a - x.b)).slice(0, 3)
  if (rows.length) {
    out.push('Biggest differences by class: ' + rows.map(c => `${names[c.id] ?? c.id} (${A.label} ${c.a}, ${B.label} ${c.b})`).join('; ') + '.')
  }
  if (r.totals.both > 20 && Math.abs(r.conf.matchedA - r.conf.matchedB) >= 0.05) {
    const hi = r.conf.matchedA > r.conf.matchedB ? A : B
    out.push(`On the objects both find, ${hi.label} is more confident (${r.conf.matchedA.toFixed(2)} for ${A.label}, ${r.conf.matchedB.toFixed(2)} for ${B.label}). Confidence is not calibrated the same way in every model, so compare it with care.`)
  }
  if (r.hotspots.length) out.push(`They disagree most around frames ${r.hotspots.slice(0, 4).map(f => f + 1).join(', ')}. Look at those frames below to see which model is right.`)
  out.push('This shows how the models differ, not which one is more accurate: there is no ground truth here. To rank them, validate both on your labelled set with `allyolo val`.')
  return out
}

export function markdown(r: Analysis, A: Side, B: Side, info: { video: string; conf: number; thr: number }, found: string[], names: Record<number, string>): string {
  const L: string[] = []
  L.push(`# ${A.label} vs ${B.label}`, '', `Video: ${info.video}`, `Frames compared: ${r.compared.length}. Confidence from ${info.conf.toFixed(2)}, boxes match at overlap ${info.thr.toFixed(2)}.`, '', '## Conclusions', '')
  found.forEach(x => L.push(`- ${x}`))
  L.push('', '## Speed', '', `| | ${A.label} | ${B.label} |`, '|---|---|---|')
  L.push(`| mean ms per frame | ${f1(r.ms.a.mean)} | ${f1(r.ms.b.mean)} |`, `| median ms | ${f1(r.ms.a.median)} | ${f1(r.ms.b.median)} |`, `| 95th percentile ms | ${f1(r.ms.a.p95)} | ${f1(r.ms.b.p95)} |`)
  L.push(`| model-only fps | ${r.ms.a.mean ? f1(1000 / r.ms.a.mean) : '-'} | ${r.ms.b.mean ? f1(1000 / r.ms.b.mean) : '-'} |`)
  L.push('', '## Detections', '', `| class | ${A.label} | ${B.label} | shared | only ${A.label} | only ${B.label} | mean conf ${A.label} | mean conf ${B.label} |`, '|---|---|---|---|---|---|---|---|')
  r.classes.forEach(c => L.push(`| ${names[c.id] ?? c.id} | ${c.a} | ${c.b} | ${c.both} | ${c.a - c.both} | ${c.b - c.both} | ${c.a ? (c.confA / c.a).toFixed(2) : '-'} | ${c.b ? (c.confB / c.b).toFixed(2) : '-'} |`))
  L.push(`| **total** | ${r.totals.a} | ${r.totals.b} | ${r.totals.both} | ${r.totals.onlyA} | ${r.totals.onlyB} | ${r.conf.a.toFixed(2)} | ${r.conf.b.toFixed(2)} |`)
  L.push('', `Agreement: ${pct(r.agreement)}. Frames with the most disagreement: ${r.hotspots.map(f => f + 1).join(', ') || 'none'}.`, '')
  return L.join('\n')
}
