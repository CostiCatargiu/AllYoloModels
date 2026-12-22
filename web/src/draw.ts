import type { Display, FrameHeader } from './types'

const HEX = ['FF3838', 'FF9D97', 'FF701F', 'FFB21D', 'CFD231', '48F90A', '92CC17', '3DDB86', '1A9334', '00D4BB',
  '2C99A8', '00C2FF', '344593', '6473FF', '0018EC', '8438FF', '520085', 'CB38FF', 'FF95C8', 'FF37C7']
export const PALETTE = HEX.map(h => '#' + h)
export const classColor = (i: number) => PALETTE[Math.abs(i) % PALETTE.length]

function textOn(hex: string) {
  const r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16), b = parseInt(hex.slice(5, 7), 16)
  return 0.299 * r + 0.587 * g + 0.114 * b > 150 ? '#000' : '#fff'
}

// darker shade of a class colour so it reads on the white panel labels
function onWhite(hex: string) {
  const f = (s: string) => Math.round(parseInt(s, 16) * 0.72).toString(16).padStart(2, '0')
  return '#' + f(hex.slice(1, 3)) + f(hex.slice(3, 5)) + f(hex.slice(5, 7))
}

export interface DrawInfo {
  model: string
  device: string
  names: Record<number, string>
  countClasses: number[]          // classes to count in the panel
  skeleton?: number[][] | null    // keypoint pairs to join (pose models); 17 keypoints default to the COCO body
  task?: string | null            // 'classify': the detections are the picture's top classes, drawn as a list
  minProb?: number                // classifiers: the classes after the first are drawn from this probability
}

// the 17 COCO body keypoints, joined like Ultralytics and YOLOv7 do
export const COCO_SKELETON = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10],
  [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]]
const KPT_MIN = 0.5               // keypoints the model is less sure of are left out, as Ultralytics does

/** Masks (filled outlines) and keypoints with their skeleton, under the boxes. */
function drawShapes(ctx: CanvasRenderingContext2D, h: FrameHeader, d: Display, info: DrawInfo, w: number, ht: number) {
  const M = Math.max(w, ht)
  if (d.showMasks) {
    ctx.save()
    ctx.lineJoin = 'round'
    ctx.lineWidth = Math.max(1, M / 900)
    for (const det of h.dets) {
      const s = det[6]?.s
      if (!s || s.length < 6) continue
      const col = classColor(det[0])
      ctx.beginPath()
      ctx.moveTo(s[0] * w, s[1] * ht)
      for (let i = 2; i < s.length; i += 2) ctx.lineTo(s[i] * w, s[i + 1] * ht)
      ctx.closePath()
      ctx.globalAlpha = 0.4
      ctx.fillStyle = col
      ctx.fill()
      ctx.globalAlpha = 0.95
      ctx.strokeStyle = col
      ctx.stroke()
    }
    ctx.restore()
  }
  if (d.showKeypoints) {
    const r = Math.max(2.5, M / 380)
    const lw = d.boxThickness || Math.max(2, Math.round(M / 640))
    ctx.save()
    ctx.lineCap = 'round'
    for (const det of h.dets) {
      const k = det[6]?.k
      if (!k || k.length < 3) continue
      const n = Math.floor(k.length / 3)
      const col = classColor(det[0])
      const sk = info.skeleton ?? (n === 17 ? COCO_SKELETON : [])
      ctx.strokeStyle = col
      ctx.lineWidth = lw
      for (const [a, b] of sk) {
        if (a >= n || b >= n || k[a * 3 + 2] < KPT_MIN || k[b * 3 + 2] < KPT_MIN) continue
        ctx.beginPath()
        ctx.moveTo(k[a * 3] * w, k[a * 3 + 1] * ht)
        ctx.lineTo(k[b * 3] * w, k[b * 3 + 1] * ht)
        ctx.stroke()
      }
      for (let i = 0; i < n; i++) {
        if (k[i * 3 + 2] < KPT_MIN) continue
        ctx.beginPath()
        ctx.arc(k[i * 3] * w, k[i * 3 + 1] * ht, r, 0, Math.PI * 2)
        ctx.fillStyle = '#fff'
        ctx.fill()
        ctx.lineWidth = Math.max(1.5, r / 2)
        ctx.stroke()
        ctx.lineWidth = lw
      }
    }
    ctx.restore()
  }
}

const FONT = '"Schibsted Grotesk Variable", system-ui, sans-serif'

/** Classifiers: the picture's most likely classes in a card at the top right: the first large, each with its probability
    as a bar; the others from `info.minProb`. */
function drawTopClasses(ctx: CanvasRenderingContext2D, h: FrameHeader, d: Display, info: DrawInfo, w: number, ht: number) {
  const min = info.minProb ?? 0
  const rows = h.dets.filter((x, i) => i === 0 || x[1] >= min)
  if (!rows.length) return
  const M = Math.max(w, ht)
  const k = d.labelSize ? d.labelSize / 0.6 : 1
  const px = Math.max(11, Math.round(0.018 * M * k))
  const big = Math.round(px * 1.4)
  const pad = Math.round(px * 0.75)
  const gap = Math.round(px * 0.5)
  const bar = Math.max(3, Math.round(px * 0.3))
  const name = (c: number) => (d.hideLabels ? '' : (info.names[c] ?? String(c)).replace(/_/g, ' '))
  const pct = (p: number) => (d.hideConf ? '' : `${(p * 100).toFixed(1)}%`)
  const font = (i: number) => `${i === 0 ? 700 : 500} ${i === 0 ? big : px}px ${FONT}`
  let need = 0
  rows.forEach(([c, p], i) => {
    ctx.font = font(i)
    need = Math.max(need, ctx.measureText(name(c)).width + ctx.measureText(`   ${pct(p)}`).width)
  })
  const cw = Math.round(Math.min(w * 0.62, Math.max(need + pad * 2, M * 0.2)))
  const rowH = (i: number) => (i === 0 ? big : px) + gap * 0.6 + bar
  const H = pad * 2 + rows.reduce((a, _, i) => a + rowH(i), 0) + gap * (rows.length - 1)
  const x0 = w - cw - pad
  let y = pad
  ctx.fillStyle = 'rgba(10, 14, 20, 0.78)'
  ctx.beginPath()
  if (ctx.roundRect) ctx.roundRect(x0, y, cw, H, Math.round(px * 0.6))
  else ctx.rect(x0, y, cw, H)
  ctx.fill()
  y += pad
  ctx.textBaseline = 'alphabetic'
  rows.forEach(([c, p], i) => {
    const fs = i === 0 ? big : px
    ctx.font = font(i)
    const right = pct(p)
    const rw = right ? ctx.measureText(right).width : 0
    let t = name(c)
    const room = cw - pad * 2 - rw - px * 0.8
    if (ctx.measureText(t).width > room) {
      while (t.length > 1 && ctx.measureText(t + '…').width > room) t = t.slice(0, -1)
      t += '…'
    }
    ctx.fillStyle = i === 0 ? '#FFFFFF' : 'rgba(255,255,255,0.86)'
    ctx.fillText(t, x0 + pad, y + fs * 0.82)
    ctx.fillStyle = i === 0 ? '#FFFFFF' : 'rgba(255,255,255,0.7)'
    ctx.textAlign = 'right'
    ctx.fillText(right, x0 + cw - pad, y + fs * 0.82)
    ctx.textAlign = 'left'
    const by = y + fs + gap * 0.6
    ctx.fillStyle = 'rgba(255,255,255,0.14)'
    ctx.fillRect(x0 + pad, by, cw - pad * 2, bar)
    ctx.fillStyle = classColor(c)
    ctx.fillRect(x0 + pad, by, (cw - pad * 2) * Math.max(0, Math.min(1, p)), bar)
    y += rowH(i) + gap
  })
}

/** The tiles of sliced inference, as thin dashed outlines under the boxes. */
function drawTiles(ctx: CanvasRenderingContext2D, grid: number[][], w: number, ht: number) {
  const M = Math.max(w, ht)
  ctx.save()
  ctx.lineWidth = Math.max(1, M / 1100)
  ctx.setLineDash([M / 120, M / 160])
  ctx.strokeStyle = 'rgba(255,255,255,0.75)'
  ctx.shadowColor = 'rgba(0,0,0,0.6)'
  ctx.shadowBlur = 2
  for (const [a, b, c, e] of grid) ctx.strokeRect(a * w, b * ht, (c - a) * w, (e - b) * ht)
  ctx.restore()
}

export function render(canvas: HTMLCanvasElement, bm: CanvasImageSource, h: FrameHeader, d: Display, info: DrawInfo) {
  if (canvas.width !== h.pw || canvas.height !== h.ph) {
    canvas.width = h.pw
    canvas.height = h.ph
  }
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const w = h.pw, ht = h.ph
  ctx.drawImage(bm, 0, 0, w, ht)
  if (info.task === 'classify') drawTopClasses(ctx, h, d, info, w, ht)
  else drawShapes(ctx, h, d, info, w, ht)
  if (d.showTiles && h.grid && h.grid.length > 1) drawTiles(ctx, h.grid, w, ht)

  if (d.showBoxes && info.task !== 'classify') {
    const M = Math.max(w, ht)
    const lw = d.boxThickness || Math.max(2, Math.round(M / 640))
    const px = Math.max(10, Math.round(0.0165 * M * (d.labelSize ? d.labelSize / 0.6 : 1)))
    ctx.font = `600 ${px}px ${FONT}`
    ctx.textBaseline = 'middle'
    for (const dd of h.dets) {
      const [c, conf, x1n, y1n, x2n, y2n] = dd
      const tid = (dd as [number, number, number, number, number, number, { id?: number }])[6]?.id
      const col = classColor(c)
      const x1 = x1n * w, y1 = y1n * ht, x2 = x2n * w, y2 = y2n * ht
      ctx.strokeStyle = col
      ctx.lineWidth = lw
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
      let txt = (tid !== undefined ? `#${tid} ` : '') + (d.hideLabels ? '' : (info.names[c] ?? String(c)))
      if (!d.hideConf) txt = (txt ? txt + ' ' : '') + conf.toFixed(2)
      if (!txt) continue
      const tw = ctx.measureText(txt).width
      const bh = px + 6
      const y0 = y1 - bh >= 0 ? y1 - bh : y1
      ctx.fillStyle = col
      ctx.fillRect(x1 - lw / 2, y0, tw + 10, bh)
      ctx.fillStyle = textOn(col)
      ctx.fillText(txt, x1 + 4, y0 + bh / 2 + 1)
    }
  }

  if (d.showPanel) {
    const px = Math.max(11, Math.round(0.022 * Math.max(w, ht) * d.fontSize))
    const weight = d.fontThickness ? 300 + d.fontThickness * 100 : 600
    ctx.font = `${weight} ${px}px ${FONT}`
    ctx.textBaseline = 'middle'
    const pad = px * 0.3
    const bh = px + pad * 2
    const step = d.lineSpacing || bh * 1.12
    const x = d.top
    let y = d.top
    const line = (text: string, fg: string) => {
      ctx.fillStyle = '#fff'
      ctx.fillRect(x, y, ctx.measureText(text).width + pad * 2, bh)
      ctx.fillStyle = fg
      ctx.fillText(text, x + pad, y + bh / 2 + 1)
      y += step
    }
    line(info.device ? `${info.device} | Model: ${info.model}` : `Model: ${info.model}`, '#1F3FD6')
    const fr = h.total ? `${h.frame + 1}/${h.total}` : `${h.frame + 1}`
    line(`Frames: ${fr}${h.fps > 0 ? ` | FPS: ${h.fps.toFixed(1)}` : ''} | Time: ${h.t.total.toFixed(1)} ms/frame`, '#B3541E')
    if (d.showCounts && info.countClasses.length) {
      const counts: Record<number, number> = {}
      for (const det of h.dets) counts[det[0]] = (counts[det[0]] ?? 0) + 1
      let total = 0
      for (const c of info.countClasses) {
        const n = counts[c] ?? 0
        total += n
        line(`${info.names[c] ?? c}: ${n}`, onWhite(classColor(c)))
      }
      line(`total: ${total}`, '#15202B')
    }
  }
}
