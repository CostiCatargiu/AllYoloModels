import { useEffect, useRef, useState } from 'react'

/**
 * One bar per frame, height = detections in that frame (-1 = frame not processed). The red line is the playhead.
 * Used by the live view and by the replay.
 */
export function Scrubber(p: {
  values: number[]
  version: number                 // changes whenever `values` was mutated in place
  current: number | null
  total: number | null            // frames in the video, when known
  onSeek?: (frame: number) => void
  drag?: boolean
  idle: string
  unit?: string
  color?: string
  fmt?: (v: number, frame: number) => string     // the hover text for a processed frame
}) {
  const cv = useRef<HTMLCanvasElement>(null)
  const [hover, setHover] = useState<number | null>(null)
  const [width, setWidth] = useState(0)
  const down = useRef(false)

  useEffect(() => {
    const c = cv.current
    if (!c) return
    const ro = new ResizeObserver(() => setWidth(c.clientWidth))
    ro.observe(c)
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    const c = cv.current
    if (!c || !width) return
    const dpr = window.devicePixelRatio || 1
    const W = Math.round(width * dpr), H = Math.round(54 * dpr)
    if (c.width !== W || c.height !== H) {
      c.width = W
      c.height = H
    }
    const g = c.getContext('2d')
    if (!g) return
    g.clearRect(0, 0, W, H)
    const pf = p.values
    const n = pf.length
    if (!n) return
    const maxN = Math.max(3, ...pf)
    const paint = (v: number, x: number, w: number) => {
      if (v < 0) {
        g.fillStyle = 'rgba(255,255,255,.10)'
        g.fillRect(x, H - 2 * dpr, w, 2 * dpr)
      } else if (v === 0) {
        g.fillStyle = 'rgba(255,255,255,.30)'
        g.fillRect(x, H - 2 * dpr, w, 2 * dpr)
      } else {
        const h = Math.max(3 * dpr, (v / maxN) * (H - 6 * dpr))
        g.fillStyle = p.color ?? '#7E96FF'
        g.fillRect(x, H - h, w, h)
      }
    }
    const fw = W / n
    if (fw >= 4 * dpr) {
      for (let i = 0; i < n; i++) paint(pf[i], i * fw, fw - 1.5 * dpr)
    } else {
      const per = n / W
      for (let x = 0; x < W; x++) {
        const a = Math.floor(x * per), b = Math.max(a + 1, Math.floor((x + 1) * per))
        let v = -1
        for (let i = a; i < b && i < n; i++) v = Math.max(v, pf[i])
        paint(v, x, 1)
      }
    }
    if (p.current !== null && p.total) {
      g.fillStyle = '#FF6A52'
      g.fillRect(Math.round(((p.current + 0.5) / n) * W) - dpr, 0, 2 * dpr, H)
    }
  }, [p.values, p.version, p.current, p.total, width, p.color])

  const at = (e: React.PointerEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect()
    const n = p.values.length
    return Math.min(n - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * n)))
  }
  const seekable = !!p.onSeek
  return (
    <div className="scrub">
      <canvas
        ref={cv}
        className={seekable ? 'seek' : ''}
        onPointerDown={e => {
          if (!seekable || !p.values.length) return
          down.current = true
          ;(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId)
          p.onSeek!(at(e))
        }}
        onPointerMove={e => {
          if (!p.values.length) return
          const f = at(e)
          setHover(f)
          if (down.current && p.drag) p.onSeek!(f)
        }}
        onPointerUp={() => { down.current = false }}
        onPointerLeave={() => setHover(null)}
        aria-label="Detections per frame. Click to jump."
      />
      <p className="scrub-note">
        {hover !== null && p.values.length
          ? (p.values[hover] >= 0 && p.fmt ? p.fmt(p.values[hover], hover)
            : `Frame ${hover + 1}: ${p.values[hover] < 0 ? 'not processed' : `${p.values[hover]} ${p.unit ?? 'detection'}${p.values[hover] === 1 ? '' : 's'}`}`)
          : p.idle}
      </p>
    </div>
  )
}
