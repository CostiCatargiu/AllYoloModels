import { api } from './api'
import { parsePreds, type Parsed } from './replay'
import type { RunDetail } from './types'

export const base = (p: string) => p.split(/[\\/]/).pop() || p

export function when(s: string | null) {
  if (!s) return ''
  const d = new Date(s.replace(' ', 'T'))
  return isNaN(+d) ? s : d.toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}

export type Loaded = { detail: RunDetail; data: Parsed }
const cache = new Map<string, Promise<Loaded>>()
/** A run's manifest and parsed detections, loaded once per run and kept for the session. */
export function loadRun(id: string): Promise<Loaded> {
  let p = cache.get(id)
  if (!p) {
    p = Promise.all([api.run(id), api.preds(id)]).then(([detail, text]) => ({ detail, data: parsePreds(text) }))
    p.catch(() => cache.delete(id))
    cache.set(id, p)
  }
  return p
}

export function classNames(l: Loaded): Record<number, string> {
  const out: Record<number, string> = {}
  for (const [k, v] of Object.entries(l.detail.names ?? {})) out[Number(k)] = String(v)
  for (const c of l.data.classes) out[c] ??= `class ${c}`
  return out
}

/** Name for one run in a pair. Two runs of the same model get told apart by weights or time. */
export function runLabel(l: Loaded, other: Loaded) {
  const m = l.detail.model ?? 'model'
  if (m !== (other.detail.model ?? 'model')) return m
  const w = l.detail.weights ? base(l.detail.weights) : ''
  const ow = other.detail.weights ? base(other.detail.weights) : ''
  return w && w !== ow ? `${m} (${w})` : `${m} (${when(l.detail.created).split(', ').pop()})`
}

/**
 * True when the two runs may have used the GPU at the same time, which makes their speeds unfair to compare.
 * Runs made with "Compare two models" always run side by side, so a missing time stamp counts as overlap for them.
 */
export function ranTogether(a: Loaded, b: Loaded): boolean {
  const span = (d: RunDetail): [number, number] | null => {
    const s = +new Date((d.created ?? '').replace(' ', 'T'))
    return isNaN(s) || !d.seconds ? null : [s - 2000, s + d.seconds * 1000 + 2000]
  }
  const x = span(a.detail), y = span(b.detail)
  if (x && y) return x[0] < y[1] && y[0] < x[1]
  return !!a.detail.live && !!b.detail.live
}
