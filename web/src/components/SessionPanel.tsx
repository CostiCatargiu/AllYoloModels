import { StartHero } from './StartHero'
import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { loadDisplay, loadForm, saveDisplay, saveForm } from '../display'
import { classColor } from '../draw'
import { LiveSession } from '../live'
import { DEFAULT_SLICE, type Display, type Family, type ServerInfo, type WeightFile } from '../types'
import { ClassTable, LineChart } from './Charts'
import { ClassifyReadouts, LiveClassify } from './ClassifyViews'
import { LiveControls } from './LiveControls'
import { GpuReadouts, Readouts } from './Readouts'
import { DEFAULT_FORM, SetupForm, type Form } from './SetupForm'
import { Stage } from './Stage'
import { StartupDialog } from './StartupDialog'
import { Block, Icon } from './ui'

const STATUS: Record<string, string> = {
  connecting: 'Connecting',
  starting: 'Starting',
  loading: 'Loading the model',
  running: 'Running',
  ended: 'End of video',
  finished: 'Finished',
  stopped: 'Stopped',
  error: 'Error',
}

export function SessionPanel(p: { slot: string; attachId?: string; onOpenRun: (id: string) => void; onRunId: (id: string | null) => void; pick: { model: string; path?: string; n: number } | null; onInstall: (family: string, model: string) => void; families: Family[]; weights: WeightFile[]; info: ServerInfo | null; compact: boolean; onGo: (page: 'luggage' | 'train' | 'guide' | 'models') => void; onTitle: (t: string) => void }) {
  const [form, setForm] = useState<Form>(() => ({ ...DEFAULT_FORM, ...loadForm(p.slot, {}) }))
  const [display, setDisplay] = useState<Display>(loadDisplay)
  const [live, setLive] = useState<LiveSession | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [tick, setTick] = useState(0)
  const rid = live?.runId ?? null
  useEffect(() => p.onRunId(rid), [rid])  // eslint-disable-line react-hooks/exhaustive-deps
  const [hidden, setHidden] = useState(false)
  const [late, setLate] = useState(false)
  const idRef = useRef<string | null>(null)

  useEffect(() => {
    if (p.attachId && !idRef.current) {
      idRef.current = p.attachId
      setLive(new LiveSession(p.attachId))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  useEffect(() => saveForm(p.slot, form), [form, p.slot])
  useEffect(() => {
    // "Use" on the Models page fills in the model (and the downloaded weights) for the first session
    if (p.pick && p.slot === 'a' && !live) setForm(f => ({ ...f, model: p.pick!.model, weights: p.pick!.path ?? '' }))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.pick?.n])
  useEffect(() => saveDisplay(display), [display])
  useEffect(() => {
    if (!form.device && p.info) setForm(f => ({ ...f, device: p.info!.gpus.length ? '0' : 'cpu' }))
    if (p.info && !p.info.gpus.length && form.device !== 'cpu' && form.device !== '') setForm(f => ({ ...f, device: 'cpu' }))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.info])

  // charts and numbers refresh a few times a second; the video itself is drawn per frame
  useEffect(() => {
    if (!live) return
    const t = window.setInterval(() => setTick(x => x + 1), 250)
    return () => window.clearInterval(t)
  }, [live])
  useEffect(() => () => live?.close(), [live])
  // the start-up pop-up only appears when the start takes more than a moment, so a model that is already
  // downloaded does not flash it
  useEffect(() => {
    setHidden(false)
    setLate(false)
    if (!live) return
    const t = window.setTimeout(() => setLate(true), 450)
    return () => window.clearTimeout(t)
  }, [live])
  useEffect(() => { p.onTitle(live ? live.model || form.model : form.model) }, [live, live?.model, form.model, p])

  const start = async () => {
    setBusy(true)
    setError('')
    try {
      const weights = form.weights === '__custom__' ? form.customPath.trim() : form.weights
      const body = {
        model: form.model,
        weights: weights || undefined,
        source: form.source.trim(),
        device: form.device,
        imgsz: form.imgsz,
        loop: form.loop,
        realtime: form.realtime,
        record: form.record,
        slice: form.slice ? { ...DEFAULT_SLICE, size: form.sliceSize, overlap: form.sliceOverlap } : undefined,
        overlay: {
          info: display.showPanel, count: display.showCounts ? ['all'] : null, font_size: display.fontSize,
          font_thickness: display.fontThickness, line_spacing: display.lineSpacing, top: display.top,
          box_thickness: display.boxThickness, label_size: display.labelSize, hide_labels: display.hideLabels, hide_conf: display.hideConf,
        },
      }
      const { id } = await api.start(body)
      idRef.current = id
      setLive(new LiveSession(id))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const stop = async () => {
    if (idRef.current) await api.stop(idRef.current).catch(() => undefined)
  }
  const reset = () => {
    live?.close()
    setLive(null)
  }

  const starting = !!live && !live.last && live.status !== 'ended' && live.status !== 'finished' && !(live.status === 'stopped' && !live.phases.some(p => p.state === 'error'))
  const showBoot = starting && !hidden && (late || live.status === 'error')
  const active = live && !['stopped', 'finished', 'error'].includes(live.status)
  const status = live ? (live.params?.paused && live.status === 'running' ? 'Paused' : STATUS[live.status] ?? live.status) : ''

  const rail = live ? (
    <>
      <div className="runbar">
        <div className="who">
          <b>{live.model || form.model}</b>
          <span>{live.device || 'starting'}</span>
        </div>
        {active ? <button className="danger" onClick={stop}>Stop</button> : <button className="primary" onClick={reset}>New run</button>}
      </div>
      <LiveControls live={live} display={display} setDisplay={setDisplay} />
    </>
  ) : (
    <SetupForm families={p.families} weights={p.weights} info={p.info} form={form} setForm={setForm} onStart={start} busy={busy} error={error} onInstall={p.onInstall} />
  )

  const samples = live?.samples ?? []
  const ids = useMemo(
    () => Object.entries(live?.classTotals ?? {}).sort((a, b) => b[1].count - a[1].count).slice(0, 6).map(([k]) => Number(k)),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [live, Math.floor(tick / 4)],
  )

  return (
    <div className={`session ${p.compact ? 'compact' : ''}`}>
      {showBoot && live && (
        <StartupDialog live={live} title={live.model || form.model} onCancel={stop} onHide={() => setHidden(true)} onBack={reset} />
      )}
      {p.compact ? (
        <details className="rail" open={!live}>
          <summary>{live ? `${live.model || form.model} · settings` : 'Settings'}</summary>
          {rail}
        </details>
      ) : (
        <aside className="rail">{rail}</aside>
      )}
      <main className="work">
        {!live && (
          <StartHero model={form.model} source={form.source} device={form.device} onGo={p.onGo} />
        )}
        {live && (
          <>
            <Stage live={live} display={display} tick={tick} statusKey={live.params?.paused && live.status === 'running' ? 'paused' : live.status} statusLabel={status} active={!!active} onStop={stop} onDetails={starting && hidden ? () => setHidden(false) : undefined} />
            {live.error && (
              <div className="failure" role="alert">
                <b>The run stopped with an error.</b>
                <pre>{live.error}</pre>
              </div>
            )}
            {live.summary && !active && !live.error && (
              <div className="finished">
                <p>
                  Finished: {live.summary.frames} frames, {live.summary.avg_ms} ms per frame on average
                  {live.summary.avg_fps ? ` (${live.summary.avg_fps} fps for the model alone)` : ''}.
                  {live.summary.output ? ` Video saved to ${live.summary.output}.` : ''}
                </p>
                {live.runId && <button className="secondary" onClick={() => p.onOpenRun(live.runId!)}><Icon name="video" size={15} /> Replay this run</button>}
              </div>
            )}
            {live.task === 'classify' && <LiveClassify live={live} tick={tick} />}
            <Block title="Performance" note={`Speed of the whole pipeline and where the time goes for each ${live.task === 'classify' ? 'picture' : 'frame'}.`}>
              {live.task === 'classify' ? <ClassifyReadouts live={live} /> : <Readouts live={live} tick={tick} />}
              <div className="charts">
                <LineChart title="Speed" unit="" series={[{ name: 'fps', color: '#2447E8', values: samples.map(s => s.fps).filter(v => v > 0) }]} />
                <LineChart
                  title={live.task === 'classify' ? 'Time per picture (ms)' : 'Time per frame (ms)'}
                  series={[
                    { name: 'model', color: '#2447E8', values: samples.map(s => s.inf) },
                    { name: 'prep', color: '#B3541E', values: samples.map(s => s.pre) },
                    { name: live.task === 'classify' ? 'after' : 'NMS', color: '#1B7F5C', values: samples.map(s => s.post) },
                  ]}
                />
              </div>
            </Block>
            {live.task !== 'classify' && <Block title="Detections" note="What the model finds, per class, as the video plays.">
              <div className="charts one">
                <LineChart
                  title="Detections per class"
                  digits={0}
                  series={ids.map(i => ({ name: live.names[i] ?? String(i), color: classColor(i), values: samples.map(s => s.counts[i] ?? 0) }))}
                />
              </div>
              <ClassTable names={live.names} totals={live.classTotals} now={samples[samples.length - 1]?.counts ?? {}} />
            </Block>}
            <Block title="GPU" note="Read from nvidia-smi once a second.">
              <GpuReadouts live={live} />
              <div className="charts one">
                <LineChart
                  title="Load and memory (%)"
                  digits={0}
                  min={0}
                  max={100}
                  window={180}
                  series={[
                    { name: 'load', color: '#E5391F', values: live.gpuHist.map(g => g.util) },
                    { name: 'memory', color: '#344593', values: live.gpuHist.map(g => g.mem) },
                  ]}
                />
              </div>
            </Block>
          </>
        )}
      </main>
    </div>
  )
}
