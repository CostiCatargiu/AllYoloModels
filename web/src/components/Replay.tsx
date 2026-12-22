import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, frameUrl, mediaUrl } from '../api'
import { loadDisplay, saveDisplay } from '../display'
import { classColor, render } from '../draw'
import { parsePreds, type Parsed } from '../replay'
import type { Det, Display, RunDetail } from '../types'
import { ClassTable, RunChart } from './Charts'
import { ClassifyRun } from './ClassifyViews'
import { ClassChips, OverlayControls } from './OverlayControls'
import { R } from './Readouts'
import { Scrubber } from './Scrubber'
import { Block, Icon, Pill, Section, Slider, Toggle } from './ui'

const base = (p: string) => p.split(/[\\/]/).pop() || p
const SPEEDS = [0.25, 0.5, 1, 1.5, 2, 4]

function when(s: string | null) {
  if (!s) return ''
  const d = new Date(s.replace(' ', 'T'))
  return isNaN(+d) ? s : d.toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}

export function Replay({ id, active, onCompare }: { id: string; active: boolean; onCompare: () => void }) {
  const [detail, setDetail] = useState<RunDetail | null>(null)
  const [data, setData] = useState<Parsed | null>(null)
  const [err, setErr] = useState('')
  const [display, setDisplay] = useState<Display>(loadDisplay)
  const [minConf, setMinConf] = useState(0)
  const [classes, setClasses] = useState<number[] | null>(null)
  const [speed, setSpeed] = useState(1)
  const [loop, setLoop] = useState(true)
  const [frame, setFrame] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [mode, setMode] = useState<'video' | 'frames'>('video')
  const [ready, setReady] = useState(false)

  const cv = useRef<HTMLCanvasElement>(null)
  const vid = useRef<HTMLVideoElement>(null)
  const bm = useRef<ImageBitmap | null>(null)
  const frameRef = useRef(0)
  const lastPub = useRef(0)

  useEffect(() => saveDisplay(display), [display])

  // ---------------------------------------------------------------- load the run
  useEffect(() => {
    let dead = false
    setDetail(null); setData(null); setErr(''); setReady(false); setFrame(0); frameRef.current = 0; setMode('video')
    Promise.all([api.run(id), api.preds(id)])
      .then(([d, text]) => {
        if (dead) return
        const parsed = parsePreds(text)
        setDetail(d)
        setData(parsed)
        if (d.images?.length) { setMode('frames'); setReady(true) }
        setMinConf(Math.max(0.01, Math.min(1, Number(d.params?.conf ?? 0.25))))
        setClasses(null)
      })
      .catch(e => !dead && setErr((e as Error).message))
    return () => { dead = true }
  }, [id])

  const imgs = detail?.images?.length ? detail.images : null
  const isCls = detail?.task === 'classify'
  const total = Math.max(data?.n ?? 0, detail?.media?.total ?? 0, imgs?.length ?? 0)
  const fps = imgs ? 2 : detail?.media?.fps || 30
  const runConf = isCls ? 0 : Math.max(0.01, Math.min(1, Number(detail?.params?.conf ?? 0.25)))
  const canPlay = !!detail && ((detail.is_video && detail.source_exists) || !!imgs)
  const unit = imgs ? 'picture' : 'frame'
  const names = useMemo(() => {
    const out: Record<number, string> = {}
    for (const [k, v] of Object.entries(detail?.names ?? {})) out[Number(k)] = String(v)
    for (const c of data?.classes ?? []) out[c] ??= `class ${c}`
    return out
  }, [detail, data])
  const ids = useMemo(() => Object.keys(names).map(Number).sort((a, b) => a - b), [names])

  // detections after the filters; recomputed only when a filter changes
  const classKey = classes ? classes.join(',') : ''
  const filtered = useMemo<Det[][]>(() => {
    if (!data) return []
    if (isCls) return data.frames                // a classifier's classes are all kept; the slider only decides which are drawn
    const set = classes ? new Set(classes) : null
    return data.frames.map(f => f.filter(d => d[1] >= minConf && (!set || set.has(d[0]))))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, minConf, classKey, isCls])
  const perFrame = useMemo(() => Array.from({ length: total }, (_, i) => (data?.seen[i] ? (isCls ? Math.round((filtered[i]?.[0]?.[1] ?? 0) * 100) : filtered[i].length) : -1)), [data, filtered, total, isCls])
  const stats = useMemo(() => {
    const totals: Record<number, { count: number; conf: number }> = {}
    let sum = 0, peak = 0, peakAt = 0, ms = 0, msN = 0
    filtered.forEach((f, i) => {
      sum += f.length
      if (f.length > peak) { peak = f.length; peakAt = i }
      if (data?.seen[i] && data.ms[i] > 0) { ms += data.ms[i]; msN++ }
      for (const d of f) {
        const t = (totals[d[0]] ??= { count: 0, conf: 0 })
        t.count++
        t.conf += d[1]
      }
    })
    const top = Object.entries(totals).sort((a, b) => b[1].count - a[1].count).slice(0, 5).map(([k]) => Number(k))
    return { totals, sum, peak, peakAt, avgMs: msN ? ms / msN : 0, top, seen: data?.seen.filter(Boolean).length ?? 0 }
  }, [filtered, data])

  // ---------------------------------------------------------------- drawing
  const live = useRef({ filtered, names, display, classes, ids, total, model: '', minConf })
  live.current = { filtered, names, display, classes, ids, total, model: detail?.model ?? '', minConf }

  const redraw = useCallback(() => {
    const c = cv.current
    if (!c) return
    const L = live.current
    let src: CanvasImageSource | null = null
    let sw = 0, sh = 0
    if (mode === 'video') {
      const v = vid.current
      if (v && v.videoWidth && !v.seeking && v.readyState >= 2) { src = v; sw = v.videoWidth; sh = v.videoHeight }
    } else if (bm.current) {
      src = bm.current; sw = bm.current.width; sh = bm.current.height
    }
    if (!src) return
    const k = Math.min(1, 1280 / sw)
    const pw = Math.round(sw * k), ph = Math.round(sh * k)
    const f = frameRef.current
    const ms = data?.ms[f] ?? 0
    render(c, src, {
      frame: f, total: L.total, w: sw, h: sh, pw, ph, dets: L.filtered[f] ?? [],
      t: { pre: 0, inf: ms, post: 0, total: ms }, fps: 0, loop: 0, ts: 0,
    }, L.display, { model: L.model, device: '', names: L.names, countClasses: L.classes ?? L.ids, skeleton: detail?.skeleton ?? null, task: detail?.task ?? null, minProb: L.minConf })
  }, [mode, data, detail])
  useEffect(redraw, [redraw, filtered, display, names, frame, minConf])

  const publish = useCallback((f: number, force = false) => {
    frameRef.current = f
    const now = performance.now()
    if (force || now - lastPub.current > 90) {
      lastPub.current = now
      setFrame(f)
    }
  }, [])

  // ---------------------------------------------------------------- the browser's own video player
  useEffect(() => {
    const v = vid.current
    if (mode !== 'video' || !v || !canPlay) return
    let h = 0
    let stopped = false
    const rv = 'requestVideoFrameCallback' in v
    const tick = (_t?: number, meta?: { mediaTime: number }) => {
      if (stopped) return
      const t = meta ? meta.mediaTime : v.currentTime
      publish(Math.max(0, Math.min(Math.max(0, live.current.total - 1), Math.floor(t * fps + 0.02))))
      redraw()
      schedule()
    }
    const schedule = () => {
      h = rv ? (v as any).requestVideoFrameCallback(tick) : requestAnimationFrame(tick)
    }
    const once = () => {
      publish(Math.floor(v.currentTime * fps + 0.02), true)
      redraw()
    }
    const onPlay = () => setPlaying(true)
    const onPause = () => { setPlaying(false); once() }
    schedule()
    v.addEventListener('seeked', once)
    v.addEventListener('loadeddata', once)
    v.addEventListener('play', onPlay)
    v.addEventListener('pause', onPause)
    v.addEventListener('ended', onPause)
    return () => {
      stopped = true
      if (rv) (v as any).cancelVideoFrameCallback(h)
      else cancelAnimationFrame(h)
      v.removeEventListener('seeked', once)
      v.removeEventListener('loadeddata', once)
      v.removeEventListener('play', onPlay)
      v.removeEventListener('pause', onPause)
      v.removeEventListener('ended', onPause)
    }
  }, [mode, canPlay, fps, redraw, publish, detail])
  useEffect(() => {
    const v = vid.current
    if (v) { v.playbackRate = speed; v.loop = loop }
  }, [speed, loop, mode, detail])

  // ---------------------------------------------------------------- fallback: frames fetched one by one
  const busy = useRef(false)
  const want = useRef<number | null>(null)
  const loadFrame = useCallback(async (f: number) => {
    if (!detail?.source) return
    if (busy.current) { want.current = f; return }
    busy.current = true
    try {
      const pics = detail.images?.length ? detail.images : null
      const r = await fetch(pics ? frameUrl(`${detail.image_root}/${pics[Math.min(f, pics.length - 1)]}`, 0, 1280) : frameUrl(detail.source, f, 1280))
      if (r.ok) {
        const b = await createImageBitmap(await r.blob())
        bm.current?.close()
        bm.current = b
        publish(f, true)
        redraw()
      }
    } catch { /* keep the old frame */ }
    busy.current = false
    if (want.current !== null) { const w = want.current; want.current = null; if (w !== f) void loadFrame(w) }
  }, [detail, publish, redraw])

  useEffect(() => {
    if (mode !== 'frames' || !playing) return
    let t = 0
    let off = false
    const step = async () => {
      if (off) return
      const t0 = performance.now()
      let n = frameRef.current + 1
      if (n >= live.current.total) {
        if (!loop) { setPlaying(false); return }
        n = 0
      }
      await loadFrame(n)
      t = window.setTimeout(step, Math.max(0, 1000 / (fps * speed) - (performance.now() - t0)))
    }
    step()
    return () => { off = true; clearTimeout(t) }
  }, [mode, playing, loop, speed, fps, loadFrame])
  useEffect(() => {
    if (mode === 'frames' && canPlay && !bm.current) void loadFrame(0)
  }, [mode, canPlay, loadFrame])

  // ---------------------------------------------------------------- controls
  const seek = useCallback((f: number) => {
    f = Math.max(0, Math.min(Math.max(0, total - 1), f))
    publish(f, true)
    if (mode === 'video' && vid.current) vid.current.currentTime = (f + 0.5) / fps
    else void loadFrame(f)
  }, [mode, total, fps, publish, loadFrame])
  const toggle = useCallback(() => {
    if (mode === 'video') {
      const v = vid.current
      if (!v) return
      if (v.paused) {
        if (v.ended) v.currentTime = 0
        void v.play()
      } else v.pause()
    } else setPlaying(p => !p)
  }, [mode])

  useEffect(() => {
    if (!active) {
      vid.current?.pause()
      setPlaying(false)
    }
  }, [active])
  useEffect(() => {
    if (!active) return
    const key = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (t && /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName) && (t as HTMLInputElement).type !== 'range') return
      if (e.key === ' ') { e.preventDefault(); toggle() }
      else if (e.key === 'ArrowRight') { e.preventDefault(); seek(frameRef.current + (e.shiftKey ? 10 : 1)) }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); seek(frameRef.current - (e.shiftKey ? 10 : 1)) }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [active, toggle, seek])

  const saveFrame = () => {
    cv.current?.toBlob(b => {
      if (!b) return
      const a = document.createElement('a')
      a.href = URL.createObjectURL(b)
      a.download = `${detail?.model ?? 'run'}_frame${frameRef.current + 1}.png`
      a.click()
      URL.revokeObjectURL(a.href)
    })
  }

  if (err) return <div className="work"><p className="error">{err}</p></div>
  if (!detail || !data) return <div className="work"><p className="empty">Loading the run…</p></div>

  const now: Record<number, number> = {}
  for (const d of filtered[frame] ?? []) now[d[0]] = (now[d[0]] ?? 0) + 1
  const series = stats.top.map(i => ({ name: names[i], color: classColor(i), values: filtered.map(f => f.filter(d => d[0] === i).length) }))
  const allDets = { name: 'detections', color: '#2447E8', values: filtered.map(f => f.length) }
  const msSeries = { name: 'ms', color: '#B3541E', values: data.ms.slice(0, data.n) }
  const meta = [when(detail.created), `${data.n} ${unit}s`, isCls ? 'image classification' : '', detail.source ? base(detail.source) : ''].filter(Boolean).join('  ·  ')

  return (
    <div className="work replay">
      <header className="run-head">
        <div>
          <h1>{detail.model}</h1>
          <p>{meta}</p>
        </div>
        <span className="spacer" />
        <button className="secondary" onClick={onCompare}><Icon name="compare" size={15} /> Compare with another run</button>
        {detail.output && <a className="secondary linkbtn" href={mediaUrl(detail.output)} target="_blank" rel="noreferrer"><Icon name="link" size={15} /> Annotated video file</a>}
      </header>

      <div className="replay-grid">
        <div className="col">
          {canPlay ? (
            <div className="player">
              <div className="player-top">
                <b>{detail.model}</b>
                <span className="src" title={detail.source ?? ''}>{detail.source ? base(detail.source) : ''}</span>
                <span className="spacer" />
                <Pill kind={playing ? 'running' : 'ended'}>{playing ? 'Playing' : 'Paused'}</Pill>
              </div>
              <div className="screen">
                <canvas ref={cv} />
                {!ready && <p className="wait">Opening the video…</p>}
              </div>
              {detail.is_video && <video
                ref={vid}
                src={mediaUrl(detail.source!)}
                muted
                playsInline
                preload="auto"
                className="hidden-video"
                onLoadedData={() => setReady(true)}
                onError={() => { setMode('frames'); setReady(true) }}
              />}
              <div className="deck">
                <button className="round" onClick={toggle} aria-label={playing ? 'Pause' : 'Play'}>
                  <Icon name={playing ? 'pause' : 'play'} size={18} />
                </button>
                <button className="deck-btn icon" onClick={() => seek(frame - 1)} aria-label="Previous frame"><Icon name="step" size={15} /></button>
                <button className="deck-btn icon" onClick={() => seek(frame + 1)} aria-label="Next frame"><Icon name="stepf" size={15} /></button>
                <span className="frameno"><b>{frame + 1}</b><i>/ {total}</i></span>
                <span className="deck-note">
                  {imgs ? imgs[frame] : `${(frame / fps).toFixed(1)} s`}
                  {isCls ? (filtered[frame]?.[0] ? ` · ${(names[filtered[frame][0][0]] ?? String(filtered[frame][0][0])).replace(/_/g, ' ')} ${(filtered[frame][0][1] * 100).toFixed(1)} %` : '') : ` · ${filtered[frame]?.length ?? 0} detections`}
                </span>
                <span className="spacer" />
                <label className="deck-sel">
                  <span>Speed</span>
                  <select value={speed} onChange={e => setSpeed(Number(e.target.value))}>
                    {SPEEDS.map(s => <option key={s} value={s}>{s}×</option>)}
                  </select>
                </label>
                <button className="deck-btn" onClick={saveFrame}><Icon name="save" size={14} /> Save frame</button>
              </div>
              <Scrubber values={perFrame} version={0} current={frame} total={total} onSeek={seek} drag
                idle={isCls ? 'Each bar is a picture, taller means the model is surer of its answer. Click or drag to jump; arrow keys step.'
                  : `Each bar is a ${unit}, taller means more detections. Click or drag to jump. Space plays, arrow keys step.`}
                fmt={isCls ? (v, f) => `Picture ${f + 1}: ${(names[filtered[f]?.[0]?.[0]] ?? '').replace(/_/g, ' ')} ${v} %` : undefined} />
              {mode === 'frames' && !imgs && <p className="deck-foot">This browser cannot play the video's codec, so frames are fetched one at a time. Playback is slower.</p>}
            </div>
          ) : (
            <div className="notice">
              {!detail.is_video
                ? 'This run was made on images, not a video, so there is nothing to play. Its numbers are below.'
                : `The source video is not at ${detail.source} any more, so there is nothing to play. Its numbers are below.`}
            </div>
          )}

          {isCls ? <ClassifyRun data={data} names={names} frame={frame} onSeek={seek} images={imgs} root={detail.image_root ?? null} /> : (<>
          <Block title="Summary" note="Counted with the filters on the right, so move the confidence slider and the numbers follow.">
            <div className="readouts">
              <R n={String(stats.sum)} label="Detections" sub={`${stats.seen ? (stats.sum / stats.seen).toFixed(1) : '0'} per frame on average`} />
              <R n={stats.avgMs ? stats.avgMs.toFixed(1) : '–'} unit="ms" label="Time per frame" sub={stats.avgMs ? `model alone: ${(1000 / stats.avgMs).toFixed(0)} fps` : 'not recorded'} />
              <R n={String(stats.peak)} label="Most in one frame" sub={stats.peak ? <button className="link" onClick={() => seek(stats.peakAt)}>go to frame {stats.peakAt + 1}</button> : 'none'} />
              <R n={String(Object.keys(stats.totals).length)} label="Classes found" sub={`${stats.seen} of ${total} frames processed`} />
            </div>
          </Block>

          <Block title="Over time" note="Click a chart to jump to that moment. The red line is the playhead.">
            <div className="charts">
              <RunChart title="Detections per frame" series={[allDets]} frame={frame} agg="max" digits={0} onSeek={seek} />
              <RunChart title="Time per frame (ms)" series={[msSeries]} frame={frame} agg="mean" onSeek={seek} />
            </div>
            {series.length > 0 && (
              <div className="charts one">
                <RunChart title="Top classes" series={series} frame={frame} agg="max" digits={0} onSeek={seek} />
              </div>
            )}
          </Block>

          <Block title="Classes" note="Totals over the whole run.">
            <ClassTable names={names} totals={stats.totals} now={now} />
          </Block>
          </>)}
        </div>

        <aside className="col side">
          <Section title="Filters" icon="filter" aside={<span className="live-dot" title="Applied to the saved detections, no model is run">instant</span>}>
            {isCls ? (
              <>
                <Slider label="Show classes from" value={minConf} min={0} max={1} step={0.01} format={v => `${Math.round(v * 100)} %`} onChange={setMinConf} />
                <p className="hint">On the picture: the answer always, the next four classes from this probability.</p>
              </>
            ) : (
              <>
                <Slider label="Confidence" value={Math.max(minConf, runConf)} min={runConf} max={1} step={0.01} format={v => v.toFixed(2)} onChange={setMinConf} />
                <p className="hint">The run saved detections from {runConf.toFixed(2)} up. Lower values need a new run.</p>
                <ClassChips ids={ids} names={names} selected={classes} onChange={setClasses} />
              </>
            )}
          </Section>
          <OverlayControls display={display} setDisplay={setDisplay} task={detail?.task} />
          <Section title="Playback" icon="play" open={false}>
            <Toggle label="Loop the video" checked={loop} onChange={setLoop} />
          </Section>
          <Section title="Run details" icon="folder" open={false}>
            <dl className="facts">
              <dt>Model</dt><dd>{detail.model}</dd>
              <dt>Weights</dt><dd title={detail.weights ?? ''}>{detail.weights ? base(detail.weights) : 'pretrained'}</dd>
              <dt>{imgs ? 'Pictures' : 'Video'}</dt><dd title={detail.source ?? ''}>{detail.source ? base(detail.source) : ''}</dd>
              <dt>Settings</dt><dd>{isCls ? `size ${String(detail.params?.imgsz ?? '–')}` : `conf ${String(detail.params?.conf ?? '–')} · IoU ${String(detail.params?.iou ?? '–')} · size ${String(detail.params?.imgsz ?? '–')}`}</dd>
              <dt>Run folder</dt><dd title={detail.id}>{detail.id}</dd>
            </dl>
          </Section>
        </aside>
      </div>
    </div>
  )
}
