import { useEffect, useMemo, useRef, useState } from 'react'
import { frameUrl } from '../api'
import { matchFrame } from '../compare'
import type { Det } from '../types'
import { Scrubber } from './Scrubber'
import { Icon, Toggle } from './ui'

export const COLOR_A = '#3D63FF'
export const COLOR_B = '#F08A24'

/** One frame of the video with the boxes of both models on it. Boxes both find are thin; boxes only one model finds are thick and named. */
export function DiffViewer(p: {
  src: string
  total: number
  frame: number
  setFrame: (f: number) => void
  fa: Det[]
  fb: Det[]
  thr: number
  labelA: string
  labelB: string
  names: Record<number, string>
  diff: number[]
  hotspots: number[]
}) {
  const cv = useRef<HTMLCanvasElement>(null)
  const [bm, setBm] = useState<ImageBitmap | null>(null)
  const [showA, setShowA] = useState(true)
  const [showB, setShowB] = useState(true)
  const [onlyDiff, setOnlyDiff] = useState(false)
  const [err, setErr] = useState('')
  const token = useRef(0)

  useEffect(() => {
    const my = ++token.current
    const t = window.setTimeout(async () => {
      try {
        const r = await fetch(frameUrl(p.src, p.frame, 1280))
        if (!r.ok) throw new Error(r.status === 501 ? 'OpenCV is missing in the server environment, so frames cannot be shown.' : 'frame not available')
        const b = await createImageBitmap(await r.blob())
        if (my === token.current) { setBm(old => { old?.close(); return b }); setErr('') }
        else b.close()
      } catch (e) {
        if (my === token.current) setErr((e as Error).message)
      }
    }, 60)
    return () => window.clearTimeout(t)
  }, [p.src, p.frame])

  const m = useMemo(() => matchFrame(p.fa, p.fb, p.thr), [p.fa, p.fb, p.thr])

  useEffect(() => {
    const c = cv.current
    if (!c || !bm) return
    c.width = bm.width
    c.height = bm.height
    const g = c.getContext('2d')
    if (!g) return
    g.drawImage(bm, 0, 0)
    const W = bm.width, H = bm.height
    const px = Math.max(11, Math.round(Math.max(W, H) * 0.015))
    g.font = `600 ${px}px "Schibsted Grotesk Variable", system-ui, sans-serif`
    g.textBaseline = 'middle'
    const draw = (dets: Det[], mt: number[], color: string, tag: string, dash: boolean) => {
      dets.forEach((d, i) => {
        const matched = mt[i] >= 0
        if (onlyDiff && matched) return
        const x = d[2] * W, y = d[3] * H, w = (d[4] - d[2]) * W, h = (d[5] - d[3]) * H
        g.lineWidth = matched ? Math.max(1.5, W / 900) : Math.max(3, W / 360)
        g.strokeStyle = color
        g.setLineDash(matched && dash ? [6, 4] : [])
        g.globalAlpha = matched ? 0.85 : 1
        g.strokeRect(x, y, w, h)
        g.globalAlpha = 1
        g.setLineDash([])
        if (!matched) {
          const txt = `${tag} ${p.names[d[0]] ?? d[0]} ${d[1].toFixed(2)}`
          const tw = g.measureText(txt).width
          const by = y - px - 6 >= 0 ? y - px - 6 : y
          g.fillStyle = color
          g.fillRect(x - 1, by, tw + 10, px + 6)
          g.fillStyle = '#fff'
          g.fillText(txt, x + 4, by + (px + 6) / 2 + 1)
        }
      })
    }
    if (showA) draw(p.fa, m.ma, COLOR_A, 'A only', false)
    if (showB) draw(p.fb, m.mb, COLOR_B, 'B only', true)
  }, [bm, p.fa, p.fb, m, showA, showB, onlyDiff, p.names])

  const nA = m.ma.filter(x => x < 0).length
  const nB = m.mb.filter(x => x < 0).length
  const go = (f: number) => p.setFrame(Math.max(0, Math.min(p.total - 1, f)))
  const hs = [...p.hotspots].sort((a, b) => a - b)
  const nextHot = hs.find(f => f > p.frame)
  const prevHot = [...hs].reverse().find(f => f < p.frame)

  return (
    <div className="player">
      <div className="player-top">
        <b>Frame {p.frame + 1}</b>
        <span className="src">of {p.total}</span>
        <span className="spacer" />
        <span className="key"><i style={{ background: COLOR_A }} />{p.labelA}</span>
        <span className="key"><i style={{ background: COLOR_B }} />{p.labelB}</span>
      </div>
      <div className="screen">
        <canvas ref={cv} />
        {!bm && <p className="wait">{err || 'Loading the frame…'}</p>}
      </div>
      {err && bm && <p className="deck-foot">{err}</p>}
      <div className="deck">
        <button className="deck-btn icon" onClick={() => go(p.frame - 1)} aria-label="Previous frame"><Icon name="step" size={15} /></button>
        <button className="deck-btn icon" onClick={() => go(p.frame + 1)} aria-label="Next frame"><Icon name="stepf" size={15} /></button>
        <button className="deck-btn" disabled={prevHot === undefined} onClick={() => prevHot !== undefined && go(prevHot)}>Previous disagreement</button>
        <button className="deck-btn" disabled={nextHot === undefined} onClick={() => nextHot !== undefined && go(nextHot)}>Next disagreement</button>
        <span className="deck-note">{nA} only {p.labelA}, {nB} only {p.labelB}</span>
        <span className="spacer" />
        <div className="deck-toggles">
          <Toggle label={p.labelA} checked={showA} onChange={setShowA} />
          <Toggle label={p.labelB} checked={showB} onChange={setShowB} />
          <Toggle label="Only differences" checked={onlyDiff} onChange={setOnlyDiff} />
        </div>
      </div>
      <Scrubber values={p.diff} version={0} current={p.frame} total={p.total} onSeek={go} drag unit="box not shared" color="#FF9A6C"
        idle="Taller means the two models disagree more in that frame. Click or drag to jump." />
    </div>
  )
}
