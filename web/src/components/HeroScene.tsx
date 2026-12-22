import { useEffect, useRef } from 'react'

/* The picture on the Inference page before a run: a street camera at dusk, drawn and animated on a canvas, with what a run
   adds on top — boxes with class, confidence and track number, the tracks' trails, a tile sweep that finds the small
   people far away (SAHI), and the readouts of a live run. Everything is drawn here: no picture or video is downloaded.
   Reduced motion: it starts paused (Play starts it). Paused: the picture stands still. Off screen or in a hidden tab: nothing is drawn. */

type Box = { cls: string; conf: number; id?: number; x1: number; y1: number; x2: number; y2: number; small?: boolean; trail?: string }

const COLORS: Record<string, string> = {
  person: '#ff6a52', car: '#6f9bff', bus: '#b38cff', bicycle: '#3ddc97', suitcase: '#f0b429', backpack: '#4fd1e8', handbag: '#ff9ed2',
}
const COATS = ['#3d5f80', '#80503d', '#4d6e47', '#6b5a80', '#8c7d52', '#2f3b48', '#7a3e4e', '#556b78']
const SKIN = ['#d9a98a', '#b98566', '#8d5f45', '#e8c1a5']
const HAIR = ['#1c1a19', '#3b2a20', '#5b4632', '#8c8c8c']

// seeded random, so the skyline and the people are the same at every visit
function rng(seed: number) {
  let s = seed >>> 0
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296 }
}

interface Walker { x0: number; v: number; foot: number; h: number; coat: string; pants: string; skin: string; hair: string; carry?: 'backpack' | 'suitcase' | 'handbag'; conf: number; ph: number; id0: number }

function people(): { near: Walker[]; far: Walker[] } {
  const r = rng(7)
  const near: Walker[] = [
    { x0: 0.05, v: 0.036, foot: 0.955, h: 0.43, carry: 'suitcase', conf: 0.94 },
    { x0: 0.42, v: -0.03, foot: 0.905, h: 0.39, carry: 'backpack', conf: 0.91 },
    { x0: 0.66, v: 0.042, foot: 0.93, h: 0.41, conf: 0.89 },
    { x0: 0.88, v: -0.038, foot: 0.97, h: 0.45, carry: 'handbag', conf: 0.93 },
    { x0: 0.25, v: -0.026, foot: 0.87, h: 0.36, conf: 0.86 },
  ].map((p, i) => ({ ...p, coat: COATS[i % COATS.length], pants: '#1f2731', skin: SKIN[i % SKIN.length], hair: HAIR[i % HAIR.length], ph: r() * 6, id0: 3 + i * 2 })) as Walker[]
  const far: Walker[] = Array.from({ length: 9 }, (_, i) => ({
    x0: (i + r() * 0.6) / 9, v: (r() < 0.5 ? -1 : 1) * (0.008 + r() * 0.01), foot: 0.508 + r() * 0.012, h: 0.07 + r() * 0.012,
    coat: COATS[(i + 3) % COATS.length], pants: '#1a2129', skin: SKIN[i % SKIN.length], hair: HAIR[i % HAIR.length], conf: 0.38 + r() * 0.2, ph: r() * 6, id0: 40 + i,
  }))
  return { near, far }
}

/** x of something moving at speed v (fraction of the width per second) that leaves on one side and comes back on the other. */
function wrapX(x0: number, v: number, t: number, w: number, len: number) {
  const span = w + 2 * len + 40
  const raw = x0 * w + v * w * t
  const lap = Math.floor((raw + len + 20) / span)
  return { x: raw - lap * span, lap }
}

function rr(c: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  c.beginPath()
  c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r); c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r)
  c.closePath()
}

/* ------------------------------------------------------------------ the street, drawn once per size */
function background(W: number, H: number, dpr: number) {
  const cv = document.createElement('canvas')
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr)
  const c = cv.getContext('2d')!
  c.scale(dpr, dpr)
  const hz = 0.46 * H
  const sky = c.createLinearGradient(0, 0, 0, hz)
  sky.addColorStop(0, '#0b1422'); sky.addColorStop(0.55, '#1b2d48'); sky.addColorStop(1, '#5a4a5c')
  c.fillStyle = sky; c.fillRect(0, 0, W, hz)
  const glow = c.createRadialGradient(W * 0.7, hz, 0, W * 0.7, hz, W * 0.5)
  glow.addColorStop(0, 'rgba(255,150,90,0.35)'); glow.addColorStop(1, 'rgba(255,150,90,0)')
  c.fillStyle = glow; c.fillRect(0, 0, W, hz)
  // skyline: two rows of buildings with lit windows
  const r = rng(11)
  for (const [shade, hMin, hMax, win] of [['#16202e', 0.12, 0.3, 0.35], ['#0f1722', 0.18, 0.42, 0.6]] as const) {
    let x = -10
    while (x < W + 10) {
      const bw = 30 + r() * 70, bh = H * (hMin + r() * (hMax - hMin))
      c.fillStyle = shade; c.fillRect(x, hz - bh, bw, bh + 2)
      for (let wy = hz - bh + 8; wy < hz - 8; wy += 9) {
        for (let wx = x + 5; wx < x + bw - 6; wx += 8) {
          if (r() < win * 0.5) { c.fillStyle = `rgba(255, ${190 + Math.floor(r() * 40)}, 120, ${0.25 + r() * 0.55})`; c.fillRect(wx, wy, 3.5, 4.5) }
        }
      }
      x += bw + r() * 8
    }
  }
  // far pavement, road, near pavement
  c.fillStyle = '#2b3542'; c.fillRect(0, hz, W, 0.06 * H)
  c.fillStyle = '#4a5562'; c.fillRect(0, 0.518 * H, W, 2)
  const road = c.createLinearGradient(0, 0.52 * H, 0, 0.75 * H)
  road.addColorStop(0, '#181f28'); road.addColorStop(1, '#202833')
  c.fillStyle = road; c.fillRect(0, 0.52 * H, W, 0.23 * H)
  c.setLineDash([26, 22]); c.strokeStyle = 'rgba(230,236,242,0.45)'; c.lineWidth = 2
  c.beginPath(); c.moveTo(0, 0.633 * H); c.lineTo(W, 0.633 * H); c.stroke(); c.setLineDash([])
  // zebra crossing
  const zx = W * 0.6
  for (let i = 0; i < 7; i++) {
    const y0 = 0.53 * H + i * 0.031 * H, y1 = y0 + 0.017 * H
    c.fillStyle = 'rgba(225,230,236,0.16)'
    c.beginPath(); c.moveTo(zx - i * 3, y0); c.lineTo(zx + 0.1 * W + i * 3, y0); c.lineTo(zx + 0.1 * W + i * 3 + 2, y1); c.lineTo(zx - i * 3 - 2, y1); c.fill()
  }
  c.fillStyle = '#5a6572'; c.fillRect(0, 0.75 * H - 3, W, 4)
  const pave = c.createLinearGradient(0, 0.75 * H, 0, H)
  pave.addColorStop(0, '#3a4450'); pave.addColorStop(1, '#2c343e')
  c.fillStyle = pave; c.fillRect(0, 0.75 * H, W, 0.25 * H)
  c.strokeStyle = 'rgba(255,255,255,0.05)'; c.lineWidth = 1
  for (let y = 0.8 * H; y < H; y += 0.06 * H) { c.beginPath(); c.moveTo(0, y); c.lineTo(W, y); c.stroke() }
  for (let x = 0; x < W; x += 60) { c.beginPath(); c.moveTo(x, 0.75 * H); c.lineTo(x - 30, H); c.stroke() }
  // street lamps with their light on the pavement
  for (const lx of [0.14, 0.46, 0.8]) {
    const x = lx * W
    const pool = c.createRadialGradient(x, 0.86 * H, 0, x, 0.86 * H, 0.32 * H)
    pool.addColorStop(0, 'rgba(255,205,140,0.16)'); pool.addColorStop(1, 'rgba(255,205,140,0)')
    c.fillStyle = pool; c.fillRect(x - 0.4 * H, 0.6 * H, 0.8 * H, 0.4 * H)
    c.fillStyle = '#11171e'; c.fillRect(x - 2, 0.16 * H, 4, 0.6 * H)
    c.fillRect(x - 2, 0.16 * H, 22, 3)
    const bulb = c.createRadialGradient(x + 18, 0.175 * H, 0, x + 18, 0.175 * H, 26)
    bulb.addColorStop(0, 'rgba(255,220,160,0.95)'); bulb.addColorStop(0.25, 'rgba(255,200,130,0.5)'); bulb.addColorStop(1, 'rgba(255,200,130,0)')
    c.fillStyle = bulb; c.fillRect(x - 10, 0.175 * H - 26, 56, 52)
  }
  // a bus shelter on the near pavement
  const sx = W * 0.3
  c.fillStyle = 'rgba(150,190,220,0.08)'; c.fillRect(sx, 0.5 * H, 0.32 * H, 0.27 * H)
  c.strokeStyle = 'rgba(180,200,215,0.35)'; c.lineWidth = 2; c.strokeRect(sx, 0.5 * H, 0.32 * H, 0.27 * H)
  c.fillStyle = '#e8b04a'; c.fillRect(sx + 0.32 * H - 22, 0.52 * H, 18, 12)
  // vignette
  const v = c.createRadialGradient(W / 2, H * 0.55, H * 0.3, W / 2, H * 0.55, W * 0.75)
  v.addColorStop(0, 'rgba(0,0,0,0)'); v.addColorStop(1, 'rgba(0,0,0,0.5)')
  c.fillStyle = v; c.fillRect(0, 0, W, H)
  return cv
}

/* ------------------------------------------------------------------ the things in the street */
function walker(c: CanvasRenderingContext2D, x: number, foot: number, s: number, dir: number, ph: number, p: Walker, out: Box[], id: number | undefined, conf: number) {
  const swing = Math.sin(ph) * 0.34
  const headR = 0.075 * s, headY = foot - s + headR
  const sh = headY + headR + 0.03 * s, hip = foot - 0.47 * s, L = 0.47 * s
  // the far leg and arm first, darker
  c.lineCap = 'round'
  c.strokeStyle = '#141a21'; c.lineWidth = 0.085 * s
  c.beginPath(); c.moveTo(x, hip); c.lineTo(x + Math.sin(-swing) * L, hip + Math.cos(swing) * L); c.stroke()
  c.strokeStyle = shade(p.coat, -0.35); c.lineWidth = 0.065 * s
  c.beginPath(); c.moveTo(x, sh + 0.03 * s); c.lineTo(x + Math.sin(swing * 0.8) * 0.36 * s, sh + 0.03 * s + Math.cos(swing) * 0.36 * s); c.stroke()
  let carry: Box | null = null
  if (p.carry === 'suitcase') {
    const cw = 0.17 * s, chh = 0.27 * s, cx = x - dir * (0.36 * s) - cw / 2, cy = foot - chh - 0.03 * s
    c.strokeStyle = '#8b939c'; c.lineWidth = Math.max(1, 0.018 * s)
    c.beginPath(); c.moveTo(cx + cw / 2, cy); c.lineTo(x - dir * 0.13 * s, hip - 0.02 * s); c.stroke()
    c.fillStyle = '#5b2f2a'; rr(c, cx, cy, cw, chh, 0.02 * s); c.fill()
    c.fillStyle = 'rgba(255,255,255,0.12)'; c.fillRect(cx + cw * 0.3, cy + 0.02 * s, 0.012 * s, chh - 0.04 * s); c.fillRect(cx + cw * 0.62, cy + 0.02 * s, 0.012 * s, chh - 0.04 * s)
    c.fillStyle = '#0c0f13'; c.beginPath(); c.arc(cx + 0.03 * s, foot - 0.02 * s, 0.022 * s, 0, 7); c.arc(cx + cw - 0.03 * s, foot - 0.02 * s, 0.022 * s, 0, 7); c.fill()
    carry = { cls: 'suitcase', conf: 0.88, x1: cx - 2, y1: cy - 2, x2: cx + cw + 2, y2: foot + 1 }
  }
  // body
  c.fillStyle = p.coat; rr(c, x - 0.11 * s, sh, 0.22 * s, hip - sh + 0.05 * s, 0.05 * s); c.fill()
  if (p.carry === 'backpack') {
    const bx = x - dir * 0.11 * s - (dir > 0 ? 0.1 * s : 0)
    c.fillStyle = '#2d6f6a'; rr(c, bx, sh + 0.02 * s, 0.1 * s, 0.22 * s, 0.03 * s); c.fill()
    carry = { cls: 'backpack', conf: 0.81, x1: bx - 2, y1: sh, x2: bx + 0.1 * s + 2, y2: sh + 0.26 * s }
  }
  c.strokeStyle = p.pants; c.lineWidth = 0.09 * s
  c.beginPath(); c.moveTo(x, hip); c.lineTo(x + Math.sin(swing) * L, hip + Math.cos(swing) * L); c.stroke()
  c.strokeStyle = shade(p.coat, -0.15); c.lineWidth = 0.07 * s
  const ax = x + Math.sin(-swing * 0.8) * 0.36 * s, ay = sh + 0.03 * s + Math.cos(swing) * 0.36 * s
  c.beginPath(); c.moveTo(x, sh + 0.03 * s); c.lineTo(ax, ay); c.stroke()
  if (p.carry === 'handbag') {
    c.fillStyle = '#a3425f'; rr(c, ax - 0.06 * s, ay - 0.02 * s, 0.12 * s, 0.1 * s, 0.02 * s); c.fill()
    carry = { cls: 'handbag', conf: 0.72, x1: ax - 0.07 * s, y1: ay - 0.03 * s, x2: ax + 0.07 * s, y2: ay + 0.09 * s }
  }
  c.fillStyle = p.skin; c.beginPath(); c.arc(x, headY, headR, 0, 7); c.fill()
  c.fillStyle = p.hair; c.beginPath(); c.arc(x, headY - headR * 0.15, headR * 1.02, Math.PI * 1.05, Math.PI * 1.95); c.fill()
  const reach = Math.max(0.16 * s, Math.abs(Math.sin(swing)) * L + 0.05 * s)
  out.push({ cls: 'person', conf, id, x1: x - reach, y1: foot - s - 0.01 * s, x2: x + reach, y2: foot + 0.02 * s, small: s < 40, trail: id != null ? `p${id}` : undefined })
  if (carry && id != null) out.push(carry)
}

function shade(hex: string, k: number) {
  const n = parseInt(hex.slice(1), 16)
  const f = (v: number) => Math.max(0, Math.min(255, Math.round(k < 0 ? v * (1 + k) : v + (255 - v) * k)))
  return `rgb(${f(n >> 16)},${f((n >> 8) & 255)},${f(n & 255)})`
}

function car(c: CanvasRenderingContext2D, x: number, wheel: number, h: number, dir: number, color: string) {
  const l = h * 2.7
  const body = c.createLinearGradient(0, wheel - h, 0, wheel)
  body.addColorStop(0, shade(color, 0.15)); body.addColorStop(1, shade(color, -0.35))
  // cabin
  c.fillStyle = shade(color, -0.1)
  c.beginPath(); c.moveTo(x + l * 0.22, wheel - h * 0.55); c.lineTo(x + l * 0.33, wheel - h); c.lineTo(x + l * 0.7, wheel - h); c.lineTo(x + l * 0.82, wheel - h * 0.55); c.fill()
  c.fillStyle = 'rgba(150,190,225,0.45)'
  c.beginPath(); c.moveTo(x + l * 0.27, wheel - h * 0.57); c.lineTo(x + l * 0.35, wheel - h * 0.92); c.lineTo(x + l * 0.5, wheel - h * 0.92); c.lineTo(x + l * 0.5, wheel - h * 0.57); c.fill()
  c.beginPath(); c.moveTo(x + l * 0.53, wheel - h * 0.57); c.lineTo(x + l * 0.53, wheel - h * 0.92); c.lineTo(x + l * 0.68, wheel - h * 0.92); c.lineTo(x + l * 0.77, wheel - h * 0.57); c.fill()
  c.fillStyle = body; rr(c, x, wheel - h * 0.6, l, h * 0.46, h * 0.12); c.fill()
  // lights: white in front, red behind, and the beam on the road
  const front = dir > 0 ? x + l : x, back = dir > 0 ? x : x + l
  const beam = c.createLinearGradient(front, 0, front + dir * l * 0.9, 0)
  beam.addColorStop(0, 'rgba(255,240,200,0.3)'); beam.addColorStop(1, 'rgba(255,240,200,0)')
  c.fillStyle = beam; c.beginPath(); c.moveTo(front, wheel - h * 0.45); c.lineTo(front + dir * l * 0.9, wheel - h * 0.1); c.lineTo(front + dir * l * 0.9, wheel + h * 0.15); c.lineTo(front, wheel - h * 0.3); c.fill()
  c.fillStyle = '#fff3d6'; c.fillRect(front - (dir > 0 ? 5 : 0), wheel - h * 0.48, 5, h * 0.1)
  c.fillStyle = '#ff3b30'; c.fillRect(back - (dir > 0 ? 0 : 4), wheel - h * 0.5, 4, h * 0.1)
  c.fillStyle = '#0a0d11'
  for (const k of [0.2, 0.8]) { c.beginPath(); c.arc(x + l * k, wheel - h * 0.12, h * 0.17, 0, 7); c.fill() }
  c.fillStyle = '#59616b'
  for (const k of [0.2, 0.8]) { c.beginPath(); c.arc(x + l * k, wheel - h * 0.12, h * 0.07, 0, 7); c.fill() }
  return { x1: x - 2, y1: wheel - h - 2, x2: x + l + 2, y2: wheel + h * 0.06 }
}

function bus(c: CanvasRenderingContext2D, x: number, wheel: number, h: number) {
  const l = h * 4.2
  c.fillStyle = '#c9573c'; rr(c, x, wheel - h, l, h * 0.9, h * 0.1); c.fill()
  c.fillStyle = '#e8e2d6'; c.fillRect(x, wheel - h * 0.42, l, h * 0.08)
  for (let wx = x + h * 0.25; wx < x + l - h * 0.3; wx += h * 0.5) {
    c.fillStyle = 'rgba(255,214,150,0.75)'; c.fillRect(wx, wheel - h * 0.88, h * 0.4, h * 0.36)
  }
  c.fillStyle = '#ffd36a'; c.fillRect(x + 4, wheel - h * 0.97, h * 0.6, h * 0.08)
  c.fillStyle = '#0a0d11'
  for (const k of [0.17, 0.82]) { c.beginPath(); c.arc(x + l * k, wheel - h * 0.08, h * 0.13, 0, 7); c.fill() }
  return { x1: x - 2, y1: wheel - h - 2, x2: x + l + 2, y2: wheel + h * 0.05 }
}

function cyclist(c: CanvasRenderingContext2D, x: number, ground: number, s: number, t: number, out: Box[], id: number) {
  const r = 0.17 * s, wy = ground - r, w1 = x, w2 = x + 0.62 * s
  c.lineCap = 'round'
  c.strokeStyle = '#0d1116'; c.lineWidth = 0.035 * s
  c.beginPath(); c.arc(w1, wy, r, 0, 7); c.stroke(); c.beginPath(); c.arc(w2, wy, r, 0, 7); c.stroke()
  const crank = { x: x + 0.3 * s, y: wy }, seat = { x: x + 0.24 * s, y: wy - 0.36 * s }, bar = { x: x + 0.56 * s, y: wy - 0.4 * s }
  c.strokeStyle = '#2fb37a'; c.lineWidth = 0.03 * s
  c.beginPath(); c.moveTo(w1, wy); c.lineTo(crank.x, crank.y); c.lineTo(seat.x, seat.y); c.lineTo(w1, wy)
  c.moveTo(crank.x, crank.y); c.lineTo(bar.x, bar.y); c.lineTo(seat.x, seat.y); c.moveTo(bar.x, bar.y); c.lineTo(w2, wy); c.stroke()
  // rider: pedalling legs, leaning body, head
  const a = t * 5
  const pedal = (k: number) => ({ x: crank.x + Math.cos(a + k) * 0.08 * s, y: crank.y + Math.sin(a + k) * 0.08 * s })
  const hip = { x: seat.x, y: seat.y - 0.02 * s }, shoulder = { x: x + 0.44 * s, y: wy - 0.72 * s }
  c.strokeStyle = '#1c232b'; c.lineWidth = 0.075 * s
  for (const k of [0, Math.PI]) { const p = pedal(k); const knee = { x: (hip.x + p.x) / 2 + 0.07 * s, y: (hip.y + p.y) / 2 - 0.05 * s }; c.beginPath(); c.moveTo(hip.x, hip.y); c.lineTo(knee.x, knee.y); c.lineTo(p.x, p.y); c.stroke() }
  c.strokeStyle = '#d0763a'; c.lineWidth = 0.13 * s
  c.beginPath(); c.moveTo(hip.x, hip.y); c.lineTo(shoulder.x, shoulder.y); c.stroke()
  c.strokeStyle = '#b8652f'; c.lineWidth = 0.06 * s
  c.beginPath(); c.moveTo(shoulder.x, shoulder.y); c.lineTo(bar.x, bar.y); c.stroke()
  c.fillStyle = '#c99573'; c.beginPath(); c.arc(shoulder.x + 0.05 * s, shoulder.y - 0.1 * s, 0.065 * s, 0, 7); c.fill()
  c.fillStyle = '#e04b3a'; c.beginPath(); c.arc(shoulder.x + 0.05 * s, shoulder.y - 0.12 * s, 0.07 * s, Math.PI, 0); c.fill()
  out.push({ cls: 'person', conf: 0.9, id, x1: x + 0.12 * s, y1: shoulder.y - 0.2 * s, x2: x + 0.66 * s, y2: ground, trail: `p${id}` })
  out.push({ cls: 'bicycle', conf: 0.87, id: id + 1, x1: w1 - r - 2, y1: wy - 0.44 * s, x2: w2 + r + 2, y2: ground + 1 })
}

/* ------------------------------------------------------------------ boxes, trails and readouts */
function drawBox(c: CanvasRenderingContext2D, b: Box, alpha = 1) {
  const col = COLORS[b.cls] ?? '#fff'
  c.globalAlpha = alpha
  c.strokeStyle = col; c.lineWidth = b.small ? 1.4 : 2
  if (b.small) c.setLineDash([4, 3])
  c.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1)
  c.setLineDash([])
  c.fillStyle = col + '14'; c.fillRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1)
  const txt = `${b.cls} ${b.conf.toFixed(2)}${b.id != null && !b.small ? `  #${b.id}` : ''}`
  c.font = `600 ${b.small ? 10 : 11.5}px Schibsted Grotesk, system-ui, sans-serif`
  const tw = c.measureText(txt).width + 10, th = b.small ? 14 : 17
  const ty = b.y1 - th < 2 ? b.y1 : b.y1 - th
  c.fillStyle = col; rr(c, b.x1 - 1, ty, tw, th, 3); c.fill()
  c.fillStyle = '#06090c'; c.fillText(txt, b.x1 + 4, ty + th - (b.small ? 4 : 5))
  c.globalAlpha = 1
}

function pill(c: CanvasRenderingContext2D, x: number, y: number, txt: string, right = false, dot?: string) {
  c.font = '600 11.5px Schibsted Grotesk, system-ui, sans-serif'
  const w = c.measureText(txt).width + (dot ? 26 : 16)
  const x0 = right ? x - w : x
  c.fillStyle = 'rgba(8,12,17,0.62)'; rr(c, x0, y, w, 24, 12); c.fill()
  c.strokeStyle = 'rgba(255,255,255,0.12)'; c.lineWidth = 1; rr(c, x0 + 0.5, y + 0.5, w - 1, 23, 11.5); c.stroke()
  if (dot) { c.fillStyle = dot; c.beginPath(); c.arc(x0 + 12, y + 12, 3.5, 0, 7); c.fill() }
  c.fillStyle = '#e6edf3'; c.fillText(txt, x0 + (dot ? 20 : 8), y + 16)
}

export function HeroScene({ paused = false }: { paused?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const hold = useRef(paused)
  hold.current = paused
  useEffect(() => {
    const cv = ref.current
    if (!cv) return
    const ctx = cv.getContext('2d')
    if (!ctx) return
    const still = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    const { near, far } = people()
    const trails = new Map<string, { x: number; y: number }[]>()
    let W = 0, H = 0, dpr = 1, bg: HTMLCanvasElement | null = null
    let raf = 0, inView = true, prev = performance.now(), last = 0
    let clock = still || hold.current ? 6.2 : 0                         // seconds of the scene; stands still while paused
    const size = () => {
      const r = cv.getBoundingClientRect()
      dpr = Math.min(2, window.devicePixelRatio || 1)
      W = Math.max(320, r.width); H = Math.max(200, r.height)
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr)
      bg = background(W, H, dpr)
      trails.clear()
    }
    const frame = (t: number) => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      if (bg) ctx.drawImage(bg, 0, 0, W, H)
      const boxes: Box[] = []
      const smalls: Box[] = []
      // far pavement: small people, found only by the tiles
      for (const p of far) {
        const { x } = wrapX(p.x0, p.v, t, W, 20)
        const s = p.h * H
        const before = boxes.length
        walker(ctx, x, p.foot * H, s, Math.sign(p.v), t * 6 + p.ph, p, boxes, undefined, p.conf)
        smalls.push(...boxes.splice(before).map(b => ({ ...b, small: true })))
      }
      // the bus on the far lane, then the car and the cyclist on the near one
      const bh = 0.27 * H, bl = bh * 4.2
      const bp = wrapX(1.1, -0.05, t, W, bl)
      boxes.push({ cls: 'bus', conf: 0.93, id: 21 + bp.lap * 7, ...bus(ctx, bp.x, 0.615 * H, bh) })
      const ch = 0.24 * H, cl = ch * 2.7
      const cp = wrapX(-0.2, 0.11, t, W, cl)
      boxes.push({ cls: 'car', conf: 0.95, id: 17 + Math.abs(cp.lap) * 7, ...car(ctx, cp.x, 0.725 * H, ch, 1, '#3f6fb3') })
      const kp = wrapX(0.3, 0.07, t, W, 0.9 * 0.34 * H)
      cyclist(ctx, kp.x, 0.7 * H, 0.34 * H, t, boxes, 12 + Math.abs(kp.lap) * 7)
      // near pavement: people walking, nearest last
      for (const p of [...near].sort((a, b) => a.foot - b.foot)) {
        const { x, lap } = wrapX(p.x0, p.v, t, W, 0.3 * H)
        const id = p.id0 + Math.abs(lap) * 11
        const conf = Math.min(0.98, p.conf + 0.025 * Math.sin(t * 2.3 + p.ph))
        walker(ctx, x, p.foot * H, p.h * H, Math.sign(p.v), t * (Math.abs(p.v) * 210) + p.ph, p, boxes, id, conf)
      }
      // trails of the tracked people
      const seen = new Set<string>()
      for (const b of boxes) {
        if (!b.trail) continue
        seen.add(b.trail)
        const pts = trails.get(b.trail) ?? []
        const pt = { x: (b.x1 + b.x2) / 2, y: b.y2 }
        if (!pts.length || Math.hypot(pts[pts.length - 1].x - pt.x, pts[pts.length - 1].y - pt.y) > 60) pts.length = 0
        if (!pts.length || Math.abs(pts[pts.length - 1].x - pt.x) > 3) pts.push(pt)
        if (pts.length > 34) pts.shift()
        trails.set(b.trail, pts)
        for (let i = 1; i < pts.length; i++) {
          ctx.globalAlpha = (i / pts.length) * 0.55
          ctx.fillStyle = COLORS[b.cls]
          ctx.beginPath(); ctx.arc(pts[i].x, pts[i].y, 1.8, 0, 7); ctx.fill()
        }
        ctx.globalAlpha = 1
      }
      for (const k of trails.keys()) if (!seen.has(k)) trails.delete(k)
      for (const b of boxes) if (b.x2 > 0 && b.x1 < W) drawBox(ctx, b)
      // small people hidden behind a vehicle are not found
      const vehicles = boxes.filter(b => b.cls === 'bus' || b.cls === 'car')
      const visibleSmall = smalls.filter(b => b.x2 > 0 && b.x1 < W && !vehicles.some(v => (b.x1 + b.x2) / 2 > v.x1 && (b.x1 + b.x2) / 2 < v.x2 && b.y2 > v.y1))
      // the tile sweep (small objects): every 10 s, four tiles over the far pavement, one after the other
      const cyc = t % 10, sweep = cyc > 4 && cyc < 8.6
      const tiles = 4, tw = W / tiles, ty0 = 0.3 * H, ty1 = 0.58 * H
      if (sweep) {
        const k = Math.min(tiles - 1, Math.floor((cyc - 4) / 0.9))
        ctx.setLineDash([6, 5]); ctx.lineWidth = 1.5
        for (let i = 0; i <= k; i++) {
          ctx.strokeStyle = i === k ? 'rgba(120,165,255,0.95)' : 'rgba(120,165,255,0.35)'
          ctx.strokeRect(i * tw + 3, ty0, tw - 6, ty1 - ty0)
        }
        ctx.setLineDash([])
        ctx.fillStyle = 'rgba(111,155,255,0.07)'; ctx.fillRect(k * tw + 3, ty0, tw - 6, ty1 - ty0)
        pill(ctx, k * tw + 10, ty0 + 6, `Small objects: tile ${k + 1} of ${tiles}`)
        for (const b of visibleSmall) {
          const cx = (b.x1 + b.x2) / 2
          const ti = Math.floor(cx / tw)
          if (ti <= k) drawBox(ctx, b, ti === k ? 1 : 0.85)
        }
      } else if (cyc >= 8.6 && cyc < 9.6) {
        for (const b of visibleSmall) drawBox(ctx, b, 1 - (cyc - 8.6))
      }
      // readouts of a live run
      const fps = 29.6 + Math.sin(t * 1.7) * 0.9
      pill(ctx, 46, 18, 'YOLO12s  ·  detect + ByteTrack', false, '#3ddc97')
      pill(ctx, W - 46, 18, `${fps.toFixed(1)} FPS  ·  model ${(14.2 + Math.sin(t * 2.9) * 0.8).toFixed(1)} ms`, true)
      const counts: Record<string, number> = {}
      for (const b of boxes) if (b.x2 > 0 && b.x1 < W) counts[b.cls] = (counts[b.cls] ?? 0) + 1
      if (sweep) counts.person = (counts.person ?? 0) + visibleSmall.length
      const line = ['person', 'car', 'bus', 'bicycle', 'suitcase', 'backpack', 'handbag'].filter(k => counts[k]).map(k => `${k} ${counts[k]}`).join('   ')
      pill(ctx, W - 46, 48, line, true)
    }
    const loop = (now: number) => {
      raf = requestAnimationFrame(loop)
      const dt = Math.min(0.1, (now - prev) / 1000)
      prev = now
      if (hold.current || !inView || document.hidden) return
      clock += dt
      if (now - last < 1000 / 40) return      // 40 fps is plenty for this
      last = now
      frame(clock)
    }
    size()
    frame(clock)
    raf = requestAnimationFrame(loop)
    const ro = new ResizeObserver(() => { size(); frame(clock) })
    ro.observe(cv)
    const io = new IntersectionObserver(es => { inView = es[0]?.isIntersecting ?? true })
    io.observe(cv)
    return () => { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect() }
  }, [])
  return <canvas ref={ref} className="hero-canvas" aria-hidden />
}
