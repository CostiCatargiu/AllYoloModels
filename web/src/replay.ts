import type { Det, Shape } from './types'

export interface Parsed {
  n: number                  // frames covered by the file
  frames: Det[][]            // detections per frame, boxes as fractions of the frame
  ms: number[]               // model time per frame
  seen: boolean[]            // false = this frame was never processed (skipped or not reached)
  classes: number[]
  w: number                  // frame size in pixels, as the model saw the video
  h: number
}

/** preds.jsonl -> per-frame arrays. A looped live run writes some frames more than once: the last one wins. */
export function parsePreds(text: string): Parsed {
  const frames: Det[][] = []
  const ms: number[] = []
  const seen: boolean[] = []
  const cls = new Set<number>()
  let i = 0
  let W = 0
  let H = 0
  for (const line of text.split('\n')) {
    if (!line) continue
    let r: { frame?: number; w: number; h: number; ms?: number; preds: (number | Shape)[][] }
    try {
      r = JSON.parse(line)
    } catch {
      continue
    }
    const f = typeof r.frame === 'number' ? r.frame : i
    i++
    if (f < 0 || !r.w || !r.h) continue
    W ||= r.w
    H ||= r.h
    frames[f] = r.preds.map(q => {
      const p = q as number[]
      cls.add(p[0])
      const box: Det = [p[0], p[1], p[2] / r.w, p[3] / r.h, p[4] / r.w, p[5] / r.h]
      const x = q[6] as Shape | undefined                     // outline / keypoints of segmentation and pose models, in pixels
      if (x && typeof x === 'object' && (x.s || x.k)) {
        const e: Shape = {}
        if (x.s) e.s = x.s.map((v, i) => v / (i % 2 ? r.h : r.w))
        if (x.k) e.k = x.k.map((v, i) => i % 3 === 0 ? v / r.w : i % 3 === 1 ? v / r.h : v)
        return [...box, e] as Det
      }
      return box
    })
    ms[f] = r.ms ?? 0
    seen[f] = true
  }
  const n = frames.length
  for (let k = 0; k < n; k++) {
    frames[k] ??= []
    ms[k] ??= 0
    seen[k] ??= false
  }
  return { n, frames, ms, seen, classes: [...cls].sort((a, b) => a - b), w: W, h: H }
}
