import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { api, frameUrl, mediaUrl } from '../api'
import type { SourceInfoProbe } from '../types'
import { Icon } from './ui'

export interface Section { a: number; b: number }

const PLAYABLE = /\.(mp4|webm|m4v|mov)$/i
export const tc = (t: number, frac = true) => {
  const s = Math.max(0, t)
  const m = Math.floor(s / 60)
  const r = s - m * 60
  return `${m}:${frac ? r.toFixed(1).padStart(4, '0') : String(Math.floor(r)).padStart(2, '0')}`
}
/** "75", "1:15", "1:15.5" → seconds */
export const parseTc = (s: string) => {
  const p = s.trim().split(':').map(Number)
  if (!s.trim() || p.some(isNaN)) return NaN
  return p.reduce((x, y) => x * 60 + y, 0)
}
const STEPS = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600]

/** Time field that accepts m:ss.s and commits on Enter/blur. */
function TimeBox({ value, onChange, label }: { value: number; onChange: (t: number) => void; label: string }) {
  const [txt, setTxt] = useState(tc(value))
  useEffect(() => setTxt(tc(value)), [value])
  const commit = () => { const t = parseTc(txt); if (!isNaN(t)) onChange(t); else setTxt(tc(value)) }
  return <input className="ce-tbox" aria-label={label} value={txt} onChange={e => setTxt(e.target.value)} onBlur={commit} onKeyDown={e => { if (e.key === 'Enter') { commit(); (e.target as HTMLInputElement).blur() } e.stopPropagation() }} />
}

/**
 * A small editor for cutting: player, thumbnail timeline with draggable start/end handles, frame stepping,
 * keyboard shortcuts and a list of sections. Works on the frames of the file itself until a playable copy exists.
 */
export function CutEditor({ path, copy, copying, onMakeCopy, sections, setSections, onSelection }: {
  path: string; copy: string | null; copying: boolean; onMakeCopy: () => void
  sections: Section[]; setSections: (s: Section[]) => void; onSelection?: (s: Section | null) => void
}) {
  const [info, setInfo] = useState<SourceInfoProbe | null>(null)
  const [err, setErr] = useState('')
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [mIn, setIn] = useState<number | null>(null)
  const [mOut, setOut] = useState<number | null>(null)
  const [hover, setHover] = useState<number | null>(null)
  const [width, setWidth] = useState(800)
  const vref = useRef<HTMLVideoElement>(null)
  const tl = useRef<HTMLDivElement>(null)
  const stopAt = useRef<number | null>(null)
  const drag = useRef<'head' | 'in' | 'out' | null>(null)

  const src = PLAYABLE.test(path) ? path : copy
  const fps = info?.fps || 25
  const dur = info?.duration || (info?.total ? info.total / fps : 0)
  const frame = Math.min(Math.max(0, Math.round(t * fps)), Math.max(0, (info?.total ?? 1) - 1))

  useEffect(() => {
    setInfo(null); setErr(''); setT(0); setIn(null); setOut(null); setPlaying(false)
    api.probe(path).then(setInfo).catch(e => setErr((e as Error).message))
  }, [path])
  // formats the browser cannot play: make the playable copy straight away
  useEffect(() => { if (!PLAYABLE.test(path) && !copy && !copying) onMakeCopy() }, [path, copy, copying, onMakeCopy])

  useLayoutEffect(() => {
    const el = tl.current
    if (!el) return
    const ro = new ResizeObserver(() => setWidth(el.clientWidth))
    ro.observe(el)
    setWidth(el.clientWidth)
    return () => ro.disconnect()
  }, [info])

  // smooth playhead while playing, and stop at the end of a section being previewed
  useEffect(() => {
    if (!playing) return
    let id = 0
    const tick = () => {
      const v = vref.current
      if (v) {
        setT(v.currentTime)
        if (stopAt.current != null && v.currentTime >= stopAt.current) { v.pause(); stopAt.current = null }
      }
      id = requestAnimationFrame(tick)
    }
    id = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(id)
  }, [playing])

  const seek = useCallback((x: number) => {
    const nt = Math.min(Math.max(0, x), dur || x)
    setT(nt)
    const v = vref.current
    if (v && src) v.currentTime = nt
  }, [dur, src])
  const toggle = useCallback(() => {
    const v = vref.current
    if (!v || !src) return
    stopAt.current = null
    if (v.paused) v.play().catch(() => undefined); else v.pause()
  }, [src])
  const playRange = (a: number, b: number) => {
    const v = vref.current
    if (!v || !src) { seek(a); return }
    v.currentTime = a; setT(a); stopAt.current = b
    v.play().catch(() => undefined)
  }
  const step = useCallback((d: number) => { vref.current?.pause(); seek(t + d) }, [seek, t])
  const setStart = useCallback(() => { setIn(t); if (mOut != null && mOut <= t) setOut(null) }, [t, mOut])
  const setEnd = useCallback(() => { setOut(t); if (mIn != null && mIn >= t) setIn(null) }, [t, mIn])
  const selA = mIn ?? 0
  const selB = mOut ?? dur
  const hasSel = mIn != null || mOut != null
  useEffect(() => { onSelection?.(hasSel && selB - selA >= 0.04 ? { a: selA, b: selB } : null) }, [hasSel, selA, selB, onSelection])
  const addSel = useCallback(() => {
    if (!hasSel || selB - selA < 0.04) return
    setSections([...sections, { a: selA, b: selB }].sort((x, y) => x.a - y.a))
    setIn(null); setOut(null)
  }, [hasSel, selA, selB, sections, setSections])

  // keyboard: only when the page is the one in use and the focus is not in a field
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement
      if (el && (el.tagName === 'INPUT' || el.tagName === 'SELECT' || el.tagName === 'TEXTAREA')) return
      if (!tl.current || tl.current.offsetParent === null) return
      const big = e.shiftKey ? 1 : 1 / fps
      if (e.key === ' ') { e.preventDefault(); toggle() }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-big) }
      else if (e.key === 'ArrowRight') { e.preventDefault(); step(big) }
      else if (e.key === 'i' || e.key === 'I') setStart()
      else if (e.key === 'o' || e.key === 'O') setEnd()
      else if (e.key === 'Enter') addSel()
      else if (e.key === 'Home') seek(0)
      else if (e.key === 'End') seek(dur)
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [fps, toggle, step, setStart, setEnd, addSel, seek, dur])

  // timeline geometry
  const X = (time: number) => (dur ? (time / dur) * width : 0)
  const T = (clientX: number) => {
    const r = tl.current!.getBoundingClientRect()
    return Math.min(Math.max(0, (clientX - r.left) / r.width), 1) * dur
  }
  const down = (e: React.PointerEvent, what: 'head' | 'in' | 'out') => {
    e.stopPropagation(); e.preventDefault()
    ;(document.activeElement as HTMLElement | null)?.blur?.()
    drag.current = what
    vref.current?.pause()
    ;(e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId)
    if (what === 'head') seek(T(e.clientX))
  }
  const move = (e: React.PointerEvent) => {
    const x = T(e.clientX)
    setHover(x)
    if (!drag.current) return
    if (drag.current === 'head') seek(x)
    else if (drag.current === 'in') { const v = Math.min(x, (mOut ?? dur) - 0.05); setIn(Math.max(0, v)); seek(Math.max(0, v)) }
    else { const v = Math.max(x, (mIn ?? 0) + 0.05); setOut(Math.min(dur, v)); seek(Math.min(dur, v)) }
  }
  const up = () => { drag.current = null }

  if (err) return <p className="error">{err}</p>
  if (!info) return <div className="preview loading" />
  if (info.kind !== 'video') return <p className="hint">This is not a video.</p>

  const thumbs = Math.max(4, Math.min(24, Math.floor(width / 96)))
  const stepS = STEPS.find(s => dur / s <= 12) ?? 600
  const ticks = dur ? Array.from({ length: Math.floor(dur / stepS) + 1 }, (_, i) => i * stepS) : []
  const total = sections.reduce((s, x) => s + (x.b - x.a), 0)

  return (
    <div className="ce">
      <div className="ce-screen" onClick={() => { (document.activeElement as HTMLElement | null)?.blur?.(); toggle() }}>
        {src ? (
          <video ref={vref} key={src} src={mediaUrl(src)} muted playsInline preload="auto"
            onPlay={() => setPlaying(true)} onPause={() => { setPlaying(false); if (vref.current) setT(vref.current.currentTime) }}
            onLoadedMetadata={e => { (e.target as HTMLVideoElement).currentTime = t }}
            onSeeked={e => !playing && setT((e.target as HTMLVideoElement).currentTime)} />
        ) : (
          <img alt={`Frame ${frame}`} src={frameUrl(path, frame, 960)} />
        )}
        {!src && <span className="ce-badge">{copying ? 'Making a playable copy… you can already scrub and mark times' : 'Frames only'}</span>}
      </div>

      <div className="ce-bar">
        <div className="ce-btns">
          <button className="ghost sm" title="Back 1 second (Shift+←)" onClick={() => step(-1)}>−1 s</button>
          <button className="ghost sm" title="Back 1 frame (←)" onClick={() => step(-1 / fps)}><Icon name="prev" size={14} /></button>
          <button className="primary sm ce-play" title="Play / pause (Space)" disabled={!src} onClick={toggle}><Icon name={playing ? 'pause' : 'play'} size={15} /></button>
          <button className="ghost sm" title="Forward 1 frame (→)" onClick={() => step(1 / fps)}><Icon name="next" size={14} /></button>
          <button className="ghost sm" title="Forward 1 second (Shift+→)" onClick={() => step(1)}>+1 s</button>
        </div>
        <div className="ce-time"><b>{tc(t)}</b><span> / {tc(dur)}</span><small>frame {frame}</small></div>
        <span className="spacer" />
        <button className="secondary sm" title="Mark the start here (I)" onClick={setStart}><span className="ce-k">I</span> Start here</button>
        <button className="secondary sm" title="Mark the end here (O)" onClick={setEnd}>End here <span className="ce-k">O</span></button>
      </div>

      <div className="ce-tl" ref={tl} onPointerDown={e => down(e, 'head')} onPointerMove={move} onPointerUp={up} onPointerLeave={() => { setHover(null) }}>
        <div className="ce-thumbs">
          {Array.from({ length: thumbs }, (_, i) => {
            const n = Math.floor(((i + 0.5) / thumbs) * (info.total || dur * fps))
            return <img key={`${i}-${thumbs}`} alt="" draggable={false} src={frameUrl(path, n, 160)} />
          })}
        </div>
        {sections.map((s, i) => (
          <div key={i} className="ce-sec" style={{ left: X(s.a), width: Math.max(2, X(s.b) - X(s.a)) }} title={`Section ${i + 1}: ${tc(s.a)}–${tc(s.b)}`}><span>{i + 1}</span></div>
        ))}
        {hasSel && (
          <div className="ce-sel" style={{ left: X(selA), width: Math.max(2, X(selB) - X(selA)) }}>
            <i className="ce-h in" onPointerDown={e => down(e, 'in')} title="Drag the start" />
            <i className="ce-h out" onPointerDown={e => down(e, 'out')} title="Drag the end" />
          </div>
        )}
        <div className="ce-head" style={{ left: X(t) }}><i /></div>
        {hover != null && !drag.current && <div className="ce-hover" style={{ left: X(hover) }}>{tc(hover)}</div>}
      </div>
      <div className="ce-ruler">
        {ticks.map(x => <span key={x} style={{ left: X(x) }}>{tc(x, false)}</span>)}
      </div>

      <div className="ce-selrow">
        {hasSel ? <>
          <span>Selection</span>
          <TimeBox label="Selection start" value={selA} onChange={v => setIn(Math.min(Math.max(0, v), selB - 0.05))} />
          <span>to</span>
          <TimeBox label="Selection end" value={selB} onChange={v => setOut(Math.max(Math.min(dur, v), selA + 0.05))} />
          <b>{(selB - selA).toFixed(1)} s</b>
          <button className="ghost sm" onClick={() => playRange(selA, selB)} disabled={!src}><Icon name="play" size={12} /> Play it</button>
          <span className="spacer" />
          <button className="ghost sm" onClick={() => { setIn(null); setOut(null) }}>Clear</button>
          <button className="primary sm" onClick={addSel}><Icon name="plus" size={12} /> Add as section <span className="ce-k">Enter</span></button>
        </> : <span className="hint">Mark a start (I) and an end (O), or drag on the timeline handles once a mark is set. Space plays, ← → step one frame, Shift + ← → one second.</span>}
      </div>

      {sections.length > 0 && (
        <div className="ce-secs">
          <div className="ce-secs-head"><b>{sections.length} section{sections.length > 1 ? 's' : ''}</b><span>{total.toFixed(1)} s in total</span><span className="spacer" /><button className="ghost sm" onClick={() => setSections([])}>Remove all</button></div>
          <ol>
            {sections.map((s, i) => (
              <li key={i}>
                <span className="ce-n">{i + 1}</span>
                <TimeBox label={`Section ${i + 1} start`} value={s.a} onChange={v => setSections(sections.map((x, j) => (j === i ? { ...x, a: Math.min(Math.max(0, v), x.b - 0.05) } : x)))} />
                <span>–</span>
                <TimeBox label={`Section ${i + 1} end`} value={s.b} onChange={v => setSections(sections.map((x, j) => (j === i ? { ...x, b: Math.max(Math.min(dur, v), x.a + 0.05) } : x)))} />
                <small>{(s.b - s.a).toFixed(1)} s</small>
                <span className="spacer" />
                <button className="ghost sm" disabled={!src} onClick={() => playRange(s.a, s.b)} aria-label={`Play section ${i + 1}`}><Icon name="play" size={12} /></button>
                <button className="ghost sm" onClick={() => { setIn(s.a); setOut(s.b); seek(s.a); setSections(sections.filter((_, j) => j !== i)) }} title="Move back to the selection to change it">Edit</button>
                <button className="ghost sm" onClick={() => setSections(sections.filter((_, j) => j !== i))} aria-label={`Remove section ${i + 1}`}><Icon name="x" size={12} /></button>
              </li>
            ))}
          </ol>
        </div>
      )}
    </div>
  )
}
