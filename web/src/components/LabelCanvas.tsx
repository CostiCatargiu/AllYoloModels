import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react'
import { classColor } from '../draw'
import type { LabelBox, Suggestion } from '../types'

export interface CanvasHandle { fit: () => void; zoomBy: (f: number) => void }
export type Hover = { kind: 'label' | 'sug'; i: number } | null

interface Props {
  url: string
  boxes: LabelBox[]
  changed: boolean[]
  orig: LabelBox[]
  showOrig: boolean
  polys: { c: number; pts: number[] }[]
  sugs: Suggestion[]
  showSugs: boolean
  names: string[]
  active: number
  canDraw: boolean
  cross: boolean
  sel: number | null
  sugSel: number | null
  hover: Hover
  onSelect: (i: number | null) => void
  onSelectSug: (i: number | null) => void
  onHover: (h: Hover) => void
  onBoxes: (next: LabelBox[], commit: boolean, select?: number | null) => void
  onAccept: (s: Suggestion) => void
  onSize: (w: number, h: number) => void
  onZoom: (percent: number) => void
}

type Drag =
  | { t: 'pan'; sx: number; sy: number; ox: number; oy: number }
  | { t: 'draw'; x0: number; y0: number; x1: number; y1: number; sx: number; sy: number }
  | { t: 'move'; i: number; px: number; py: number; orig: LabelBox; sx: number; sy: number; moved: boolean }
  | { t: 'resize'; i: number; h: number; orig: LabelBox }

const FONT = '"Schibsted Grotesk Variable", Inter, system-ui, sans-serif'
const CURSORS = ['nwse-resize', 'ns-resize', 'nesw-resize', 'ew-resize', 'nwse-resize', 'ns-resize', 'nesw-resize', 'ew-resize']
const MARGIN = { t: 72, b: 84, l: 28, r: 28 }                      // room for the floating bars
const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v))

function hexA(h: string, a: number) {
  const n = parseInt(h.slice(1), 16)
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`
}

export const LabelCanvas = forwardRef<CanvasHandle, Props>(function LabelCanvas(p, ref) {
  const box = useRef<HTMLDivElement>(null)
  const cv = useRef<HTMLCanvasElement>(null)
  const props = useRef(p)
  props.current = p
  const img = useRef<HTMLImageElement | null>(null)
  const view = useRef({ s: 1, ox: 0, oy: 0, user: false })
  const size = useRef({ w: 300, h: 150 })
  const mouse = useRef<{ x: number; y: number } | null>(null)
  const drag = useRef<Drag | null>(null)
  const dash = useRef(0)
  const raf = useRef(0)
  const lastZoom = useRef(-1)
  const [state, setState] = useState<'loading' | 'ready' | 'error'>('loading')

  const nat = () => ({ W: img.current?.naturalWidth || 1, H: img.current?.naturalHeight || 1 })
  const toNorm = (x: number, y: number) => { const { W, H } = nat(); const v = view.current; return [(x - v.ox) / (W * v.s), (y - v.oy) / (H * v.s)] as const }
  const rectOf = (b: { x: number; y: number; w: number; h: number }) => {
    const { W, H } = nat(); const v = view.current
    const x1 = v.ox + (b.x - b.w / 2) * W * v.s, y1 = v.oy + (b.y - b.h / 2) * H * v.s
    return { x1, y1, x2: x1 + b.w * W * v.s, y2: y1 + b.h * H * v.s }
  }
  const schedule = () => {
    if (raf.current) return
    raf.current = requestAnimationFrame(() => { raf.current = 0; draw() })
  }
  const fitScale = () => {
    const { W, H } = nat(); const { w, h } = size.current
    const aw = Math.max(60, w - MARGIN.l - MARGIN.r), ah = Math.max(60, h - MARGIN.t - MARGIN.b)
    return { s: Math.min(aw / W, ah / H), aw, ah }
  }
  const fit = () => {
    const { W, H } = nat(); const { w, h } = size.current
    const { s, aw, ah } = fitScale()
    view.current = { s, ox: MARGIN.l + (aw - W * s) / 2, oy: MARGIN.t + (ah - H * s) / 2, user: false }
    void w; void h
    schedule()
  }
  const zoomAt = (f: number, cx: number, cy: number) => {
    const v = view.current
    const s = Math.min(Math.max(v.s * f, fitScale().s * 0.4), 40)
    view.current = { s, ox: cx - (cx - v.ox) * (s / v.s), oy: cy - (cy - v.oy) * (s / v.s), user: true }
    schedule()
  }
  useImperativeHandle(ref, () => ({ fit, zoomBy: f => zoomAt(f, size.current.w / 2, size.current.h / 2) }))

  // ------------------------------------------------------------------ the picture
  useEffect(() => {
    setState('loading')
    const im = new Image()
    im.onload = () => { img.current = im; props.current.onSize(im.naturalWidth, im.naturalHeight); setState('ready'); fit() }
    im.onerror = () => { img.current = null; setState('error'); schedule() }
    im.src = p.url
    return () => { im.onload = null; im.onerror = null }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.url])

  useEffect(() => {
    const el = box.current!
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect()
      const dpr = window.devicePixelRatio || 1
      size.current = { w: Math.max(50, r.width), h: Math.max(50, r.height) }
      const c = cv.current!
      c.width = Math.round(size.current.w * dpr); c.height = Math.round(size.current.h * dpr)
      c.style.width = size.current.w + 'px'; c.style.height = size.current.h + 'px'
      if (img.current && !view.current.user) fit(); else schedule()
    })
    ro.observe(el)
    return () => ro.disconnect()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    const el = cv.current!
    const wheel = (e: WheelEvent) => {
      e.preventDefault()
      const r = el.getBoundingClientRect()
      zoomAt(Math.exp(-e.deltaY * (e.deltaMode === 1 ? 33 : 1) * 0.0015), e.clientX - r.left, e.clientY - r.top)
    }
    el.addEventListener('wheel', wheel, { passive: false })
    const ants = window.setInterval(() => {
      const q = props.current
      if (q.showSugs && q.sugs.length && !document.hidden) { dash.current = (dash.current + 0.7) % 28; schedule() }
    }, 50)
    return () => { el.removeEventListener('wheel', wheel); window.clearInterval(ants) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(schedule, [p.boxes, p.sugs, p.sel, p.sugSel, p.hover, p.showSugs, p.showOrig, p.cross, p.active, p.names, p.polys, p.orig, p.changed])

  // ------------------------------------------------------------------ drawing
  function rrect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
    ctx.beginPath()
    if (ctx.roundRect) ctx.roundRect(x, y, w, h, r)
    else { ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath() }
  }

  function tag(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, col: string, o: { below?: boolean; outline?: boolean; dot?: boolean } = {}) {
    ctx.font = `600 11.5px ${FONT}`
    ctx.textBaseline = 'alphabetic'
    const pad = 7, h = 20, w = ctx.measureText(text).width + pad * 2 + (o.dot ? 11 : 0)
    let ty = o.below ? y + 4 : y - h - 4
    if (!o.below && ty < 2) ty = y + 4
    ctx.save()
    ctx.shadowColor = 'rgba(0,0,0,.5)'; ctx.shadowBlur = 8; ctx.shadowOffsetY = 2
    rrect(ctx, x, ty, w, h, 6)
    if (o.outline) {
      ctx.fillStyle = 'rgba(11,14,19,.86)'; ctx.fill()
      ctx.shadowColor = 'transparent'; ctx.strokeStyle = hexA(col, 0.9); ctx.lineWidth = 1.2; ctx.stroke(); ctx.fillStyle = col
    } else {
      ctx.fillStyle = col; ctx.fill(); ctx.shadowColor = 'transparent'; ctx.fillStyle = '#fff'
    }
    ctx.fillText(text, x + pad, ty + 14)
    if (o.dot) { ctx.beginPath(); ctx.arc(x + w - pad - 3, ty + h / 2, 3.2, 0, 7); ctx.fillStyle = '#ffd166'; ctx.fill() }
    ctx.restore()
  }

  function draw() {
    const c = cv.current
    const ctx = c?.getContext('2d')
    if (!c || !ctx) return
    const dpr = window.devicePixelRatio || 1
    const { w, h } = size.current
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, w, h)
    const im = img.current
    if (!im) return
    const { W, H } = nat(); const v = view.current; const q = props.current
    const pct = Math.round(v.s * 100)
    if (pct !== lastZoom.current) { lastZoom.current = pct; window.setTimeout(() => props.current.onZoom(pct), 0) }
    const nm = (k: number) => q.names[k] ?? `class ${k}`
    const ix = v.ox, iy = v.oy, iw = W * v.s, ih = H * v.s
    ctx.save(); ctx.shadowColor = 'rgba(0,0,0,.6)'; ctx.shadowBlur = 36; ctx.shadowOffsetY = 10; rrect(ctx, ix, iy, iw, ih, 8); ctx.fillStyle = '#000'; ctx.fill(); ctx.restore()
    ctx.save(); rrect(ctx, ix, iy, iw, ih, 8); ctx.clip()
    ctx.imageSmoothingEnabled = v.s < 3
    ctx.drawImage(im, ix, iy, iw, ih)
    const d0 = drag.current
    const sb = !d0 ? (q.sel != null ? q.boxes[q.sel] : q.sugSel != null ? q.sugs.find(s => s.i === q.sugSel) : null) : null
    if (sb) {
      const r = rectOf(sb)
      ctx.beginPath(); ctx.rect(ix, iy, iw, ih); ctx.rect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1)
      ctx.fillStyle = 'rgba(4,7,11,.42)'; ctx.fill('evenodd')
    }
    ctx.restore()

    if (q.showOrig) {
      for (const b of q.orig) {
        const r = rectOf(b)
        ctx.save(); ctx.setLineDash([3, 3]); ctx.lineWidth = 1.5; ctx.strokeStyle = 'rgba(255,255,255,.9)'; ctx.strokeRect(r.x1 + 0.5, r.y1 + 0.5, r.x2 - r.x1, r.y2 - r.y1); ctx.restore()
        tag(ctx, 'original · ' + nm(b.c), r.x1, r.y2, '#c9d1dd', { below: true, outline: true })
      }
    }
    for (const pl of q.polys) {
      ctx.strokeStyle = classColor(pl.c); ctx.globalAlpha = 0.75; ctx.lineWidth = 1.5
      ctx.beginPath()
      for (let k = 0; k + 1 < pl.pts.length; k += 2) {
        const x = v.ox + pl.pts[k] * W * v.s, y = v.oy + pl.pts[k + 1] * H * v.s
        if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y)
      }
      ctx.closePath(); ctx.stroke(); ctx.globalAlpha = 1
    }
    q.boxes.forEach((b, i) => {
      const r = rectOf(b); const col = classColor(b.c)
      const sel = q.sel === i, hv = q.hover?.kind === 'label' && q.hover.i === i
      ctx.fillStyle = hexA(col, hv ? 0.18 : sel ? 0.1 : 0.07)
      ctx.fillRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1)
      ctx.save()
      if (sel || hv) { ctx.shadowColor = hexA(col, 0.8); ctx.shadowBlur = 12 }
      ctx.lineWidth = sel || hv ? 2.6 : 2; ctx.strokeStyle = col
      ctx.strokeRect(r.x1 + 0.5, r.y1 + 0.5, r.x2 - r.x1, r.y2 - r.y1)
      ctx.restore()
      tag(ctx, nm(b.c), r.x1, r.y1, col, { dot: q.changed[i] })
    })
    if (q.showSugs) {
      for (const s of q.sugs) {
        const r = rectOf(s); const col = classColor(s.c)
        const sel = q.sugSel === s.i, hv = q.hover?.kind === 'sug' && q.hover.i === s.i
        if (sel || hv) { ctx.fillStyle = hexA(col, 0.12); ctx.fillRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1) }
        ctx.save(); ctx.setLineDash([8, 6]); ctx.lineDashOffset = -dash.current; ctx.lineWidth = sel || hv ? 2.6 : 1.9; ctx.strokeStyle = col
        if (sel || hv) { ctx.shadowColor = hexA(col, 0.8); ctx.shadowBlur = 10 }
        ctx.strokeRect(r.x1 + 0.5, r.y1 + 0.5, r.x2 - r.x1, r.y2 - r.y1); ctx.restore()
        tag(ctx, `suggested ${nm(s.c)} · ${Math.round(s.conf * 100)}%`, r.x1, r.y2, col, { below: true, outline: true })
      }
    }
    const sbox = q.sel != null ? q.boxes[q.sel] : null
    if (sbox && !(d0 && d0.t === 'draw')) {
      const col = classColor(sbox.c)
      for (const [hx, hy] of handles(rectOf(sbox))) {
        ctx.beginPath(); ctx.arc(hx, hy, 5, 0, 7); ctx.fillStyle = '#fff'; ctx.shadowColor = 'rgba(0,0,0,.5)'; ctx.shadowBlur = 4; ctx.fill(); ctx.shadowBlur = 0
        ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.stroke()
      }
    }
    if (d0?.t === 'draw') {
      const col = classColor(q.active)
      const r = rectOf({ x: (d0.x0 + d0.x1) / 2, y: (d0.y0 + d0.y1) / 2, w: Math.abs(d0.x1 - d0.x0), h: Math.abs(d0.y1 - d0.y0) })
      ctx.fillStyle = hexA(col, 0.16); ctx.fillRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1)
      ctx.save(); ctx.setLineDash([6, 4]); ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.strokeRect(r.x1 + 0.5, r.y1 + 0.5, r.x2 - r.x1, r.y2 - r.y1); ctx.restore()
      tag(ctx, nm(q.active), r.x1, r.y1, col)
      tag(ctx, `${Math.round(Math.abs(d0.x1 - d0.x0) * W)} × ${Math.round(Math.abs(d0.y1 - d0.y0) * H)}`, Math.max(r.x1, r.x2 - 70), r.y2, '#c9d1dd', { below: true, outline: true })
    }
    const m = mouse.current
    if (!d0 && q.cross && m && m.x >= ix && m.x <= ix + iw && m.y >= iy && m.y <= iy + ih) {
      ctx.save(); ctx.strokeStyle = 'rgba(255,255,255,.4)'; ctx.setLineDash([4, 4]); ctx.lineWidth = 1; ctx.beginPath()
      ctx.moveTo(Math.round(m.x) + 0.5, iy); ctx.lineTo(Math.round(m.x) + 0.5, iy + ih); ctx.moveTo(ix, Math.round(m.y) + 0.5); ctx.lineTo(ix + iw, Math.round(m.y) + 0.5); ctx.stroke(); ctx.restore()
      const [nx, ny] = toNorm(m.x, m.y)
      ctx.font = `500 11px ${FONT}`; ctx.textBaseline = 'alphabetic'
      const t = `${Math.round(nx * W)}, ${Math.round(ny * H)}`
      ctx.fillStyle = 'rgba(11,14,19,.8)'
      const tw = ctx.measureText(t).width + 10
      rrect(ctx, m.x + 12, m.y + 12, tw, 18, 5); ctx.fill()
      ctx.fillStyle = '#c9d1dd'; ctx.fillText(t, m.x + 17, m.y + 25)
    }
  }

  function handles(r: { x1: number; y1: number; x2: number; y2: number }) {
    const mx = (r.x1 + r.x2) / 2, my = (r.y1 + r.y2) / 2
    return [[r.x1, r.y1], [mx, r.y1], [r.x2, r.y1], [r.x2, my], [r.x2, r.y2], [mx, r.y2], [r.x1, r.y2], [r.x1, my]]
  }

  // ------------------------------------------------------------------ pointer
  const local = (e: { clientX: number; clientY: number }) => { const r = cv.current!.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top } }

  function handleAt(x: number, y: number) {
    const q = props.current
    const sb = q.sel != null ? q.boxes[q.sel] : null
    if (!sb) return -1
    const hs = handles(rectOf(sb))
    for (let k = 0; k < 8; k++) if (Math.abs(hs[k][0] - x) <= 8 && Math.abs(hs[k][1] - y) <= 8) return k
    return -1
  }
  /** the smallest box under the pointer; a suggestion wins only when it is smaller than the label it lies on */
  function hit(x: number, y: number): { kind: 'label' | 'sug'; i: number } | null {
    const q = props.current
    const t = 4
    let best: { kind: 'label' | 'sug'; i: number } | null = null, area = Infinity
    q.boxes.forEach((b, i) => {
      const r = rectOf(b)
      if (x >= r.x1 - t && x <= r.x2 + t && y >= r.y1 - t && y <= r.y2 + t) {
        const a = Math.max(r.x2 - r.x1, 2) * Math.max(r.y2 - r.y1, 2)
        if (a < area) { area = a; best = { kind: 'label', i } }
      }
    })
    if (q.showSugs) {
      for (const s of q.sugs) {
        const r = rectOf(s)
        if (x >= r.x1 - t && x <= r.x2 + t && y >= r.y1 - t && y <= r.y2 + t) {
          const a = Math.max(r.x2 - r.x1, 2) * Math.max(r.y2 - r.y1, 2)
          if (a < area * 0.98) { area = a; best = { kind: 'sug', i: s.i } }
        }
      }
    }
    return best
  }
  const same = (a: Hover, b: Hover) => a === b || (!!a && !!b && a.kind === b.kind && a.i === b.i)

  function down(e: React.PointerEvent<HTMLCanvasElement>) {
    if (!img.current) return
    const { x, y } = local(e)
    cv.current!.setPointerCapture(e.pointerId)
    const q = props.current
    if (e.button === 1 || e.button === 2 || e.altKey) {
      drag.current = { t: 'pan', sx: x, sy: y, ox: view.current.ox, oy: view.current.oy }
      cv.current!.style.cursor = 'grabbing'
      return
    }
    if (e.button !== 0) return
    const [nx, ny] = toNorm(x, y)
    const hk = e.shiftKey ? -1 : handleAt(x, y)
    if (hk >= 0 && q.sel != null) { drag.current = { t: 'resize', i: q.sel, h: hk, orig: q.boxes[q.sel] }; return }
    const h = e.shiftKey ? null : hit(x, y)
    if (h?.kind === 'label') {
      q.onSelect(h.i); q.onSelectSug(null)
      drag.current = { t: 'move', i: h.i, px: nx, py: ny, orig: q.boxes[h.i], sx: x, sy: y, moved: false }
      return
    }
    if (h?.kind === 'sug') { q.onSelectSug(h.i); q.onSelect(null); return }
    q.onSelect(null); q.onSelectSug(null)
    if (q.canDraw && nx >= -0.02 && nx <= 1.02 && ny >= -0.02 && ny <= 1.02) {
      drag.current = { t: 'draw', x0: clamp(nx), y0: clamp(ny), x1: clamp(nx), y1: clamp(ny), sx: x, sy: y }
    }
  }

  function move(e: React.PointerEvent<HTMLCanvasElement>) {
    const { x, y } = local(e)
    mouse.current = { x, y }
    const d = drag.current; const q = props.current
    if (!d) {
      const hk = handleAt(x, y)
      const h = hit(x, y)
      cv.current!.style.cursor = hk >= 0 ? CURSORS[hk] : h ? (h.kind === 'label' ? 'move' : 'pointer') : q.canDraw ? 'crosshair' : 'default'
      const nh: Hover = h
      if (!same(nh, q.hover)) q.onHover(nh)
      schedule()
      return
    }
    const [nx, ny] = toNorm(x, y)
    if (d.t === 'pan') {
      view.current = { ...view.current, ox: d.ox + (x - d.sx), oy: d.oy + (y - d.sy), user: true }
    } else if (d.t === 'draw') {
      d.x1 = clamp(nx); d.y1 = clamp(ny)
    } else if (d.t === 'move') {
      if (!d.moved && Math.hypot(x - d.sx, y - d.sy) < 3) return
      d.moved = true
      const o = d.orig
      const cx = clamp(o.x + (nx - d.px), o.w / 2, 1 - o.w / 2), cy = clamp(o.y + (ny - d.py), o.h / 2, 1 - o.h / 2)
      q.onBoxes(q.boxes.map((b, i) => (i === d.i ? { ...o, x: cx, y: cy } : b)), false)
    } else if (d.t === 'resize') {
      const o = d.orig
      let l = o.x - o.w / 2, r = o.x + o.w / 2, t = o.y - o.h / 2, b = o.y + o.h / 2
      const px = clamp(nx), py = clamp(ny)
      if ([0, 6, 7].includes(d.h)) l = px
      if ([2, 3, 4].includes(d.h)) r = px
      if ([0, 1, 2].includes(d.h)) t = py
      if ([4, 5, 6].includes(d.h)) b = py
      const nb = { c: o.c, x: (l + r) / 2, y: (t + b) / 2, w: Math.max(0.002, Math.abs(r - l)), h: Math.max(0.002, Math.abs(b - t)) }
      q.onBoxes(q.boxes.map((bx, i) => (i === d.i ? nb : bx)), false)
    }
    schedule()
  }

  function up(e: React.PointerEvent<HTMLCanvasElement>) {
    const d = drag.current; const q = props.current
    drag.current = null
    if (cv.current!.hasPointerCapture(e.pointerId)) cv.current!.releasePointerCapture(e.pointerId)
    cv.current!.style.cursor = q.canDraw ? 'crosshair' : ''
    if (!d) return
    if (d.t === 'draw') {
      const { x, y } = local(e)
      if (Math.hypot(x - d.sx, y - d.sy) >= 4) {
        const { W, H } = nat()
        const w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0)
        if (w * W * view.current.s >= 5 && h * H * view.current.s >= 5) {
          q.onBoxes([...q.boxes, { c: q.active, x: (d.x0 + d.x1) / 2, y: (d.y0 + d.y1) / 2, w, h }], true, q.boxes.length)
        }
      }
    } else if (d.t === 'move') {
      if (d.moved) q.onBoxes(q.boxes, true)
    } else if (d.t === 'resize') {
      q.onBoxes(q.boxes, true)
    }
    schedule()
  }

  function dbl(e: React.MouseEvent<HTMLCanvasElement>) {
    const { x, y } = local(e)
    const h = hit(x, y)
    if (h?.kind === 'sug') { const s = props.current.sugs.find(z => z.i === h.i); if (s) props.current.onAccept(s) }
  }

  return (
    <div className="lb-cv" ref={box}>
      <canvas
        ref={cv}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={up}
        onDoubleClick={dbl}
        onPointerLeave={() => { mouse.current = null; if (props.current.hover) props.current.onHover(null); schedule() }}
        onContextMenu={e => e.preventDefault()}
        aria-label="Picture being labeled. Drag to draw a box, click a box to select it."
      />
      {state === 'loading' && <div className="lb-msg">Loading the picture…</div>}
      {state === 'error' && <div className="lb-msg err">This picture could not be loaded. It may be damaged, or the file is gone.</div>}
    </div>
  )
})
