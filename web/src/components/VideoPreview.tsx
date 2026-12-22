import { useEffect, useState } from 'react'
import { api, frameUrl, mediaUrl } from '../api'
import type { SourceInfoProbe } from '../types'
import { Icon } from './ui'

const bytes = (n?: number) => (n === undefined ? '' : n > 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n > 1e6 ? `${(n / 1e6).toFixed(0)} MB` : `${Math.max(1, Math.round(n / 1e3))} kB`)
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`

export function describe(i: SourceInfoProbe) {
  if (i.kind === 'folder') return `${i.count} image${i.count === 1 ? '' : 's'}`
  const bits: string[] = []
  if (i.w && i.h) bits.push(`${i.w}×${i.h}`)
  if (i.fps) bits.push(`${Math.round(i.fps * 10) / 10} fps`)
  if (i.duration) bits.push(clock(i.duration))
  if (i.total) bits.push(`${i.total} frames`)
  if (i.size) bits.push(bytes(i.size))
  return bits.join(' · ')
}

/** A look at the source before it is used: the video itself (muted, with controls), or a frame picker when the browser cannot play it. */
export function VideoPreview({ path, big, onEnlarge }: { path: string; big?: boolean; onEnlarge?: () => void }) {
  const [info, setInfo] = useState<SourceInfoProbe | null>(null)
  const [err, setErr] = useState('')
  const [frames, setFrames] = useState(false)
  const [n, setN] = useState(0)
  const p = path.trim()
  const special = !p || /^\d+$/.test(p) || p.includes('://')

  useEffect(() => {
    setInfo(null); setErr(''); setFrames(false); setN(0)
    if (special) return
    let dead = false
    const t = window.setTimeout(() => {
      api.probe(p).then(i => !dead && setInfo(i)).catch(e => !dead && setErr((e as Error).message))
    }, 350)
    return () => { dead = true; window.clearTimeout(t) }
  }, [p, special])

  if (!p) return null
  if (special) {
    return <p className="hint">{/^\d+$/.test(p) ? `Webcam ${p} cannot be previewed here. It opens when you press Start.` : 'A stream cannot be previewed here. It opens when you press Start.'}</p>
  }
  if (err) return <p className="hint">{err === 'not found' ? 'No file at this path.' : err}</p>
  if (!info) return <div className="preview loading" />

  const total = info.total ?? 0
  const still = info.kind === 'folder' ? info.first : info.kind === 'image' ? info.path : null
  return (
    <figure className={`preview ${big ? 'big' : ''}`}>
      <div className="pv-screen">
        {info.kind === 'video' && !frames && (
          <video
            key={info.path}
            src={mediaUrl(info.path)}
            poster={frameUrl(info.path, Math.floor(total / 5), big ? 1280 : 480)}
            controls
            muted
            playsInline
            preload="metadata"
            onError={() => setFrames(true)}
          />
        )}
        {info.kind === 'video' && frames && <img src={frameUrl(info.path, n, big ? 1280 : 480)} alt="" />}
        {still && <img src={frameUrl(still, 0, big ? 1280 : 480)} alt="" />}
        {!still && info.kind !== 'video' && <div className="none">No images in this folder.</div>}
        {onEnlarge && info.kind !== 'folder' && (
          <button className="pv-big" onClick={onEnlarge} aria-label="Open a larger preview" title="Larger preview"><Icon name="expand" size={15} /></button>
        )}
      </div>
      {info.kind === 'video' && frames && total > 1 && (
        <div className="pv-scrub">
          <input type="range" min={0} max={total - 1} value={n} onChange={e => setN(Number(e.target.value))} aria-label="Frame" />
          <p className="hint">This browser cannot play this video's codec, so pick a frame instead. The model reads the file itself, so this does not affect the run.</p>
        </div>
      )}
      <figcaption>
        <b title={info.path}>{info.name}</b>
        <span>{describe(info)}</span>
      </figcaption>
    </figure>
  )
}

export function PreviewDialog({ path, onClose }: { path: string; onClose: () => void }) {
  useEffect(() => {
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', esc)
    return () => window.removeEventListener('keydown', esc)
  }, [onClose])
  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label="Video preview" onMouseDown={e => e.target === e.currentTarget && onClose()}>
      <div className="sheet pv-dialog">
        <header>
          <h2>Preview</h2>
          <button className="ghost" onClick={onClose}>Close</button>
        </header>
        <div className="pv-body"><VideoPreview path={path} big /></div>
      </div>
    </div>
  )
}
