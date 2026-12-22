import { useEffect, useMemo, useRef, useState } from 'react'
import { frameUrl } from '../api'
import { classColor } from '../draw'
import { objKey, type Obj, type Verdicts } from '../small'
import { COLOR_A, COLOR_B } from './DiffViewer'

const images = new Map<string, Promise<HTMLImageElement>>()
function frameImage(src: string, n: number): Promise<HTMLImageElement> {
  const k = `${src}#${n}`
  let p = images.get(k)
  if (!p) {
    p = new Promise((res, rej) => {
      const im = new Image()
      im.onload = () => res(im)
      im.onerror = () => rej(new Error('frame'))
      im.src = frameUrl(src, n)
    })
    p.catch(() => images.delete(k))
    images.set(k, p)
    if (images.size > 60) images.delete(images.keys().next().value as string)
  }
  return p
}

const TILE = 176

function Tile({ src, o, side, names, label, verdict, onVerdict }: {
  src: string; o: Obj; side: 'a' | 'b'; names: Record<number, string>; label: string; verdict: 0 | 1 | undefined; onVerdict: (v: 0 | 1 | undefined) => void
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [bad, setBad] = useState(false)
  useEffect(() => {
    let dead = false
    frameImage(src, o.f).then(im => {
      const c = ref.current
      if (dead || !c) return
      const W = im.naturalWidth, H = im.naturalHeight
      const [x1, y1, x2, y2] = [o.box[2] * W, o.box[3] * H, o.box[4] * W, o.box[5] * H]
      const side_ = Math.max(72, Math.max(x2 - x1, y2 - y1) * 4)
      const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2
      const sx = Math.min(Math.max(0, cx - side_ / 2), Math.max(0, W - side_)), sy = Math.min(Math.max(0, cy - side_ / 2), Math.max(0, H - side_))
      const dpr = Math.min(2, window.devicePixelRatio || 1)
      c.width = c.height = TILE * dpr
      const g = c.getContext('2d')!
      g.imageSmoothingEnabled = true
      g.drawImage(im, sx, sy, side_, side_, 0, 0, c.width, c.height)
      const k = c.width / side_
      g.lineWidth = 2 * dpr
      g.strokeStyle = side === 'a' ? COLOR_A : COLOR_B
      g.strokeRect((x1 - sx) * k, (y1 - sy) * k, (x2 - x1) * k, (y2 - y1) * k)
    }).catch(() => !dead && setBad(true))
    return () => { dead = true }
  }, [src, o, side])
  return (
    <figure className={`tile ${verdict === 1 ? 'yes' : verdict === 0 ? 'no' : ''}`}>
      <canvas ref={ref} width={TILE} height={TILE} aria-label={`${names[o.cls] ?? o.cls}, frame ${o.f + 1}`} />
      {bad && <span className="tile-bad">frame not available</span>}
      <figcaption>
        <b><i style={{ background: classColor(o.cls) }} />{names[o.cls] ?? o.cls}</b>
        <span>{label} {(side === 'a' ? o.confA : o.confB).toFixed(2)} · {Math.round(o.size)} px · frame {o.f + 1}</span>
      </figcaption>
      <div className="tile-btns">
        <button className={verdict === 1 ? 'on yes' : ''} onClick={() => onVerdict(verdict === 1 ? undefined : 1)}>Real</button>
        <button className={verdict === 0 ? 'on no' : ''} onClick={() => onVerdict(verdict === 0 ? undefined : 0)}>Not real</button>
      </div>
    </figure>
  )
}

const PAGE = 6

/**
 * Boxes that only one model found, in a fixed random order. The person marks each one as a real object or not,
 * which is the only way to learn whether a model's extra boxes are finds or false alarms.
 */
export function SpotCheck(p: {
  src: string
  onlyA: Obj[]; onlyB: Obj[]                      // already in random order
  labelA: string; labelB: string
  names: Record<number, string>
  verdicts: Verdicts
  setVerdict: (key: string, v: 0 | 1 | undefined) => void
}) {
  const [pages, setPages] = useState(1)
  const shown = useMemo(() => ({ a: p.onlyA.slice(0, pages * PAGE), b: p.onlyB.slice(0, pages * PAGE) }), [p.onlyA, p.onlyB, pages])
  const judged = (list: Obj[], side: 'a' | 'b') => list.filter(o => p.verdicts[objKey(o, side)] !== undefined).length
  useEffect(() => setPages(1), [p.onlyA.length, p.onlyB.length])
  const col = (list: Obj[], side: 'a' | 'b', label: string, color: string, total: number) => (
    <div className="spot-col">
      <h3 style={{ color }}>Only {label} found these <small>{judged(list, side)} of {Math.min(total, list.length)} marked · {total} in all</small></h3>
      {list.length === 0 && <p className="empty">Nothing at this size.</p>}
      <div className="tiles">
        {list.map(o => {
          const k = objKey(o, side)
          return <Tile key={k} src={p.src} o={o} side={side} names={p.names} label={label} verdict={p.verdicts[k]} onVerdict={v => p.setVerdict(k, v)} />
        })}
      </div>
    </div>
  )
  const more = pages * PAGE < Math.max(p.onlyA.length, p.onlyB.length)
  return (
    <div className="spot">
      <div className="spot-cols">
        {col(shown.a, 'a', p.labelA, COLOR_A, p.onlyA.length)}
        {col(shown.b, 'b', p.labelB, COLOR_B, p.onlyB.length)}
      </div>
      {more && <button className="secondary" onClick={() => setPages(x => x + 1)}>Show {PAGE} more of each</button>}
    </div>
  )
}
