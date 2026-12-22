import { useReducer, useState } from 'react'
import type { LiveSession } from '../live'
import { DEFAULT_SLICE, type Display, type SliceParams } from '../types'
import { ClassChips, OverlayControls } from './OverlayControls'
import { Section, Slider, Toggle } from './ui'
import { SahiInfo, SahiInfoButton } from './SahiInfo'

export function LiveControls({ live, display, setDisplay }: { live: LiveSession; display: Display; setDisplay: (d: Display) => void }) {
  const [, bump] = useReducer((x: number) => x + 1, 0)
  const P = live.params
  const set = (k: Parameters<LiveSession['set']>[0]) => {
    live.set(k)
    bump()
  }
  if (!P) return <p className="hint">Loading the model…</p>
  const ids = Object.keys(live.names).map(Number)

  return (
    <>
      {live.task === 'classify' ? (
        <Section title="Classification" icon="sliders" aside={<span className="live-dot" title="Changes apply on the next frame">live</span>}>
          <Slider label="Show classes from" value={P.conf} min={0.01} max={1} step={0.01} format={v => `${Math.round(v * 100)} %`} onChange={v => set({ conf: v })} />
          <p className="hint">The most likely class is always shown; the next four when their probability reaches this value. The
            picture is resized to the size the model was made for.</p>
          {ids.length <= 60 && <ClassChips ids={ids} names={live.names} selected={P.classes} onChange={c => set({ classes: c })} />}
        </Section>
      ) : (
        <Section title="Detection" icon="sliders" aside={<span className="live-dot" title="Changes apply on the next frame">live</span>}>
          <Slider label="Confidence" value={P.conf} min={0.01} max={1} step={0.01} format={v => v.toFixed(2)} onChange={v => set({ conf: v })} />
          <Slider label="Overlap (IoU)" value={P.iou} min={0.05} max={1} step={0.01} format={v => v.toFixed(2)} onChange={v => set({ iou: v })} />
          <div className="field">
            <label>Image size</label>
            <select value={P.imgsz} onChange={e => set({ imgsz: Number(e.target.value) })}>
              {[320, 416, 512, 640, 800, 960, 1280, 1536].map(s => <option key={s}>{s}</option>)}
            </select>
          </div>
          <ClassChips ids={ids} names={live.names} selected={P.classes} onChange={c => set({ classes: c })} />
        </Section>
      )}

      {live.task !== 'classify' && <TrackSection live={live} set={set} />}
      {live.task !== 'classify' && <SliceSection live={live} display={display} setDisplay={setDisplay} set={set} />}

      <OverlayControls display={display} setDisplay={setDisplay} task={live.task} />

      <Section title="Playback and stream" icon="stream" open={false}>
        <Toggle label="Loop the video" checked={P.loop} onChange={v => set({ loop: v })} />
        <Toggle label="Play at the video's own speed" checked={P.realtime} onChange={v => set({ realtime: v })} />
        <div className="gap" />
        <div className="two">
          <div className="field">
            <label>Preview width</label>
            <select value={P.preview_width} onChange={e => set({ preview_width: Number(e.target.value) })}>
              {[480, 640, 960, 1280, 1920].map(s => <option key={s} value={s}>{s} px</option>)}
            </select>
          </div>
          <div className="field">
            <label>JPEG quality</label>
            <select value={P.jpeg_quality} onChange={e => set({ jpeg_quality: Number(e.target.value) })}>
              {[50, 65, 80, 90, 95].map(s => <option key={s}>{s}</option>)}
            </select>
          </div>
        </div>
        <p className="hint">The model always sees the full frame. These two only set how much is sent to the browser.</p>
      </Section>
    </>
  )
}


/** SORT / ByteTrack: the boxes are followed from frame to frame and numbered. */
function TrackSection({ live, set }: { live: LiveSession; set: (k: Parameters<LiveSession['set']>[0]) => void }) {
  const t = live.params?.track ?? 'off'
  return (
    <Section title="Tracking" icon="sliders" open={t !== 'off'} aside={<span className="live-dot" title="Changes apply on the next frame">live</span>}>
      <div className="field">
        <label>Follow the objects with</label>
        <select value={t} onChange={e => set({ track: e.target.value as 'off' | 'sort' | 'bytetrack' })}>
          <option value="off">Nothing (every frame on its own)</option>
          <option value="bytetrack">ByteTrack</option>
          <option value="sort">SORT</option>
        </select>
      </div>
      {t !== 'off' && <p className="hint">Each object gets a number that stays with it from frame to frame, kept per class.{' '}
        {t === 'bytetrack' ? 'ByteTrack also looks at detections below the confidence value, to keep an object it is already following when it is half hidden.' : 'SORT follows with the detections above the confidence value only.'}{' '}
        The numbers start again when the video jumps or loops.</p>}
    </Section>
  )
}

const MERGES: [SliceParams['merge'], string][] = [
  ['greedy_nmm', 'Join boxes of the same object (recommended)'],
  ['nmm', 'Join all boxes that match the best one'],
  ['nms', 'Keep the best box, drop the others'],
]

/** Sliced inference (SAHI): the picture is cut into overlapping tiles, each is shown to the model, the boxes are merged back. */
function SliceSection({ live, display, setDisplay, set }: { live: LiveSession; display: Display; setDisplay: (d: Display) => void; set: (k: Parameters<LiveSession['set']>[0]) => void }) {
  const S = live.params?.slice ?? null
  const on = !!S?.on
  const up = (k: Partial<SliceParams>) => set({ slice: { ...(S ?? DEFAULT_SLICE), ...k, on: true } })
  const cur = S ?? DEFAULT_SLICE
  const hdr = live.last?.hdr
  const tiles = on ? hdr?.grid?.length : undefined
  const [info, setInfo] = useState(false)
  return (
    <Section title="Small objects (SAHI)" icon="sliders" open={on} aside={<><SahiInfoButton onClick={() => setInfo(true)} /><span className="live-dot" title="Changes apply on the next frame">live</span></>}>
      {info && <SahiInfo onClose={() => setInfo(false)} />}
      <Toggle label="Cut the picture into tiles" checked={on} onChange={v => set({ slice: v ? { ...cur, on: true } : null })}
        title="Every tile is shown to the model at full resolution, so small objects get more pixels." />
      {on && (
        <>
          <div className="two">
            <div className="field">
              <label>Tile size</label>
              <select value={cur.size} onChange={e => up({ size: Number(e.target.value) })}>
                {[...new Set([256, 320, 416, 512, 640, 800, 960, 1280, cur.size])].sort((a, b) => a - b).map(s => <option key={s} value={s}>{s} px</option>)}
              </select>
            </div>
            <div className="field">
              <label>Tiles overlap</label>
              <select value={cur.overlap} onChange={e => up({ overlap: Number(e.target.value) })}>
                {[...new Set([0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, cur.overlap])].sort((a, b) => a - b).map(s => <option key={s} value={s}>{Math.round(s * 100)} %</option>)}
              </select>
            </div>
          </div>
          <Toggle label="Also look at the whole picture" checked={cur.full} onChange={v => up({ full: v })}
            title="Large objects can be cut by the tile borders; the whole-picture pass finds them in one piece." />
          <div className="field">
            <label>Joining boxes from different tiles</label>
            <select value={cur.merge} onChange={e => up({ merge: e.target.value as SliceParams['merge'] })}>
              {MERGES.map(([v, t]) => <option key={v} value={v}>{t}</option>)}
            </select>
          </div>
          <div className="field">
            <label>Two boxes are the same object when they overlap by</label>
            <select value={cur.metric} onChange={e => up({ metric: e.target.value as SliceParams['metric'] })}>
              <option value="ios">more than this share of the smaller box</option>
              <option value="iou">more than this share of both together (IoU)</option>
            </select>
          </div>
          <Slider label="Share" value={cur.thr} min={0.1} max={0.95} step={0.05} format={v => `${Math.round(v * 100)} %`} onChange={v => up({ thr: v })} />
          <Toggle label="Show the tiles on the picture" checked={display.showTiles} onChange={v => setDisplay({ ...display, showTiles: v })} />
          <p className="hint">
            {tiles && tiles > 1 ? `${tiles} tiles${cur.full ? ' + the whole picture' : ''} per frame, so about ${tiles + (cur.full ? 1 : 0)} times the time of one pass. ` :
              hdr && on ? 'The picture is no bigger than one tile, so nothing is cut. Choose a smaller tile size. ' : ''}
            The model still resizes every tile to the image size above. Tiles of about that size give small objects the most detail.
          </p>
        </>
      )}
    </Section>
  )
}
