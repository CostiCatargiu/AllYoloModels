import { matchFrame } from './compare'
import type { Det } from './types'

/** One real-world object as the two models saw it: found by both, or by one of them only. */
export interface Obj {
  f: number            // frame
  cls: number
  size: number         // square root of the box area, in pixels of the original frame
  ia: number           // index of the box in model A's list for this frame, -1 = A did not find it
  ib: number
  box: Det             // the box to show (A's if A found it)
  confA: number
  confB: number
}

export const EDGES = [8, 12, 16, 24, 32, 48, 64, 96, 128]

export const sizeOf = (d: Det, w: number, h: number) => Math.sqrt(Math.max(0, (d[4] - d[2]) * w) * Math.max(0, (d[5] - d[3]) * h))

/** Line the two models' boxes up frame by frame. A pair of matching boxes is one object whose size is the mean of both. */
export function objects(fa: Det[][], fb: Det[][], seenBoth: (f: number) => boolean, w: number, h: number, thr: number): Obj[] {
  const out: Obj[] = []
  const n = Math.max(fa.length, fb.length)
  for (let f = 0; f < n; f++) {
    if (!seenBoth(f)) continue
    const a = fa[f] ?? [], b = fb[f] ?? []
    const { ma, mb } = matchFrame(a, b, thr)
    a.forEach((d, i) => {
      const j = ma[i]
      const size = j >= 0 ? (sizeOf(d, w, h) + sizeOf(b[j], w, h)) / 2 : sizeOf(d, w, h)
      out.push({ f, cls: d[0], size, ia: i, ib: j, box: d, confA: d[1], confB: j >= 0 ? b[j][1] : 0 })
    })
    b.forEach((d, j) => {
      if (mb[j] < 0) out.push({ f, cls: d[0], size: sizeOf(d, w, h), ia: -1, ib: j, box: d, confA: 0, confB: d[1] })
    })
  }
  return out
}

export interface Count { all: number; both: number; onlyA: number; onlyB: number }

export function count(objs: Obj[], lo: number, hi: number): Count {
  const c = { all: 0, both: 0, onlyA: 0, onlyB: 0 }
  for (const o of objs) {
    if (o.size <= lo || o.size > hi) continue
    c.all++
    if (o.ia >= 0 && o.ib >= 0) c.both++
    else if (o.ia >= 0) c.onlyA++
    else c.onlyB++
  }
  return c
}

export const foundA = (c: Count) => (c.all ? (c.both + c.onlyA) / c.all : 0)
export const foundB = (c: Count) => (c.all ? (c.both + c.onlyB) / c.all : 0)

export interface Band { lo: number; hi: number; label: string }
export const bands = (): Band[] => {
  const e = [0, ...EDGES, Infinity]
  return e.slice(0, -1).map((lo, i) => ({ lo, hi: e[i + 1], label: e[i + 1] === Infinity ? `over ${lo}` : `${lo}–${e[i + 1]}` }))
}

/** Seeded shuffle, so the same pair of runs always gives the same sample order. */
export function shuffled<T>(items: T[], seed: string): T[] {
  let h = 2166136261
  for (let i = 0; i < seed.length; i++) h = Math.imul(h ^ seed.charCodeAt(i), 16777619)
  const rnd = () => {
    h = (h + 0x6d2b79f5) | 0
    let t = Math.imul(h ^ (h >>> 15), 1 | h)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const a = [...items]
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1))
    ;[a[i], a[j]] = [a[j], a[i]]
  }
  return a
}

export const objKey = (o: Obj, side: 'a' | 'b') => `${side}:${o.f}:${o.cls}:${Math.round(o.box[2] * 4000)}:${Math.round(o.box[3] * 4000)}`

export interface Verdicts { [key: string]: 0 | 1 }       // 1 = real object, 0 = not an object

export interface Rate { n: number; real: number; p: number; lo: number; hi: number }

/** Share of real objects among judged boxes, with a 95% Wilson interval. */
export function rate(n: number, real: number): Rate {
  if (!n) return { n, real, p: NaN, lo: 0, hi: 1 }
  const z = 1.96, p = real / n
  const d = 1 + (z * z) / n
  const c = (p + (z * z) / (2 * n)) / d
  const m = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d
  return { n, real, p, lo: Math.max(0, c - m), hi: Math.min(1, c + m) }
}

export interface Estimate {
  realA: number; realB: number                 // real small objects each model found, estimated
  realALo: number; realAHi: number
  realBLo: number; realBHi: number
  truth: number                                // real objects found by at least one model
  recallA: number; recallB: number
  precA: number; precB: number
  verdict: 'A' | 'B' | 'tie' | 'unknown'
}

/** Turn a sample of judged one-model-only boxes into estimates for the whole small-object set. */
export function estimate(c: Count, ra: Rate, rb: Rate): Estimate {
  const pa = Number.isNaN(ra.p) ? 0 : ra.p, pb = Number.isNaN(rb.p) ? 0 : rb.p
  const realA = c.both + c.onlyA * pa, realB = c.both + c.onlyB * pb
  const truth = c.both + c.onlyA * pa + c.onlyB * pb
  const aLo = c.both + c.onlyA * ra.lo, aHi = c.both + c.onlyA * ra.hi
  const bLo = c.both + c.onlyB * rb.lo, bHi = c.both + c.onlyB * rb.hi
  let verdict: Estimate['verdict'] = 'unknown'
  if (ra.n >= 8 && rb.n >= 8) verdict = aLo > bHi ? 'A' : bLo > aHi ? 'B' : 'tie'
  return {
    realA, realB, realALo: aLo, realAHi: aHi, realBLo: bLo, realBHi: bHi, truth,
    recallA: truth ? realA / truth : 0, recallB: truth ? realB / truth : 0,
    precA: c.both + c.onlyA ? realA / (c.both + c.onlyA) : 0, precB: c.both + c.onlyB ? realB / (c.both + c.onlyB) : 0,
    verdict,
  }
}
