import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { api } from '../api'
import { FileBrowser } from '../components/FileBrowser'
import { Progress, useJob } from '../components/Job'
import { ModelMenu } from '../components/ModelMenu'
import { Icon } from '../components/ui'
import type { BenchRow, Family, ServerInfo, WeightFile } from '../types'

const mb = (n?: number) => (n ? (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`) : '')
const SIZES = [320, 416, 512, 640, 800, 960, 1280]
const FORMAT_NAME: Record<string, string> = { onnx: 'ONNX', engine: 'TensorRT', pt: 'PyTorch' }

/* ------------------------------------------------------------------ small controls */
function Seg<T extends string>({ label, value, options, onChange, disabled }: { label: string; value: T; options: { v: T; text: string }[]; onChange: (v: T) => void; disabled?: boolean }) {
  return (
    <div className="seg" role="radiogroup" aria-label={label}>
      {options.map(o => (
        <button key={o.v} type="button" role="radio" aria-checked={value === o.v} className={value === o.v ? 'on' : ''} disabled={disabled} onClick={() => onChange(o.v)}>{o.text}</button>
      ))}
    </div>
  )
}

function Tile({ on, onChange, title, text, disabled }: { on: boolean; onChange: (v: boolean) => void; title: string; text: string; disabled?: boolean }) {
  return (
    <label className={`tile ${on ? 'on' : ''} ${disabled ? 'off' : ''}`}>
      <input type="checkbox" checked={on} disabled={disabled} onChange={e => onChange(e.target.checked)} />
      <span className="tile-box" aria-hidden>{on && <Icon name="check" size={12} />}</span>
      <span className="tile-text"><b>{title}</b><small>{text}</small></span>
    </label>
  )
}

function Card({ n, title, aside, children, className = '' }: { n?: number; title: string; aside?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`xc ${className}`}>
      <header>
        {n != null && <span className="step-n" aria-hidden>{n}</span>}
        <h2>{title}</h2>
        <span className="spacer" />
        {aside}
      </header>
      {children}
    </section>
  )
}

const L = ({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) => (
  <div className="xf"><label>{label}</label>{children}{hint && <p className="hint">{hint}</p>}</div>
)

/* ------------------------------------------------------------------ the result */
const fx = (x?: number, d = 1) => (x == null ? '–' : x.toFixed(d))

function Tip({ r, base }: { r: BenchRow; base?: BenchRow }) {
  return (
    <div className="tip" role="tooltip">
      <b>{r.label}</b>
      <dl>
        <dt>Speed</dt><dd>{fx(r.fps)} FPS{base && r !== base && base.fps ? `, ${fx(r.fps! / base.fps, 2)}× ${base.label.split(' ·')[0]}` : ''}</dd>
        <dt>Per frame</dt><dd>{fx(r.ms_mean)} ms on average, {fx(r.ms_median)} median, {fx(r.ms_p95)} for the slowest 5&nbsp;%</dd>
        <dt>Split</dt><dd>prepare {fx(r.pre_ms)} · network {fx(r.inf_ms)} · boxes {fx(r.post_ms)} ms</dd>
        <dt>Loading</dt><dd>{fx(r.load_s)} s</dd>
        {r.baseline ? null : <><dt>Same boxes</dt><dd>{r.f1 != null ? `${Math.round(r.f1 * 100)} %` : '–'}{r.precision != null ? ` (precision ${Math.round(r.precision * 100)} %, recall ${Math.round((r.recall ?? 0) * 100)} %)` : ''}</dd></>}
        {r.device_name ? <><dt>Ran on</dt><dd>{r.device_name}</dd></> : null}
      </dl>
    </div>
  )
}

function Result({ rows, device, frames, model }: { rows: BenchRow[]; device?: string; frames?: number; model: string }) {
  const ok = rows.filter(r => !r.error && r.fps)
  const base = ok.find(r => r.baseline) ?? ok[0]
  const top = Math.max(1, ...ok.map(r => r.fps ?? 0))
  const fast = ok.filter(r => r !== base && !r.fallback).sort((a, b) => (b.fps ?? 0) - (a.fps ?? 0))[0]
  const ratio = fast && base?.fps ? fast.fps! / base.fps : null
  const fell = ok.filter(r => r.fallback)
  const ranked = [...rows].sort((a, b) => (b.fps ?? -1) - (a.fps ?? -1))
  return (
    <div className="result">
      {ratio != null && fast && base ? (
        <div className="hero">
          <div className="hero-n" aria-hidden>{ratio.toFixed(ratio >= 10 ? 0 : 2)}<i>×</i></div>
          <p>
            <b>{fast.label.replace(/ · \d+$/, '')}</b> {ratio >= 1 ? 'is' : 'is only'} {ratio >= 1 ? `${ratio.toFixed(2)} times as fast as` : `${ratio.toFixed(2)} times the speed of`} {base.label.replace(/ · \d+$/, '')}.
            <span>{fx(fast.fps)} against {fx(base.fps)} frames per second · {fx(fast.ms_mean)} ms against {fx(base.ms_mean)} ms a frame{device ? ` · ${device}` : ''}</span>
          </p>
        </div>
      ) : null}
      {fell.length > 0 && (
        <p className="notice" role="alert">
          <b>{fell.map(r => r.label).join(', ')}</b> ran on the CPU, not on the GPU, so that number says nothing about the format. ONNX Runtime could not use CUDA. Run the speed test again: AllYolo first installs the ONNX Runtime that fits this PyTorch.
        </p>
      )}
      <ol className="bars" aria-label={`Frames per second for ${model}, ${frames ?? ''} frames each`}>
        <li className="bars-head" aria-hidden><span>Format</span><span>Frames per second</span><span className="num">Per frame</span><span className="num">Same boxes</span></li>
        {ranked.map(r => r.error ? (
          <li key={r.label} className="bar-row bad"><span className="bl"><b>{r.label}</b></span><span className="err">{r.error}</span></li>
        ) : (
          <li key={r.label} className={`bar-row ${r.baseline ? 'ref' : ''} ${r.fallback ? 'cpu' : ''}`} tabIndex={0}>
            <span className="bl"><b>{r.label}</b>{r.baseline && <em>reference</em>}{r.fallback && <em className="warn">on the CPU</em>}</span>
            <span className="bt">
              <span className="bar"><i style={{ width: `${Math.max(1.5, ((r.fps ?? 0) / top) * 100)}%` }} /></span>
              <b className="bv">{fx(r.fps)}</b>
              {base && r !== base && base.fps && !r.fallback ? <span className="up">{fx(r.fps! / base.fps, 2)}×</span> : null}
            </span>
            <span className="num">{fx(r.ms_mean)} ms</span>
            <span className="num">{r.baseline ? '–' : r.f1 != null ? `${Math.round(r.f1 * 100)} %` : ''}</span>
            <Tip r={r} base={base} />
          </li>
        ))}
      </ol>
      <details className="tview">
        <summary>Show as a table</summary>
        <table>
          <thead><tr><th scope="col">Format</th><th scope="col" className="num">FPS</th><th scope="col" className="num">ms per frame</th><th scope="col" className="num">p95 ms</th><th scope="col" className="num">Network ms</th><th scope="col" className="num">Load s</th><th scope="col" className="num">Same boxes</th></tr></thead>
          <tbody>
            {rows.map(r => r.error ? <tr key={r.label}><th scope="row">{r.label}</th><td colSpan={6}>{r.error}</td></tr> : (
              <tr key={r.label}><th scope="row">{r.label}</th><td className="num">{fx(r.fps)}</td><td className="num">{fx(r.ms_mean)}</td><td className="num">{fx(r.ms_p95)}</td><td className="num">{fx(r.inf_ms)}</td><td className="num">{fx(r.load_s)}</td><td className="num">{r.baseline ? '–' : r.f1 != null ? `${Math.round(r.f1 * 100)} %` : ''}</td></tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  )
}

/* ------------------------------------------------------------------ the page */
export function Export(p: { active: boolean; families: Family[]; weights: WeightFile[]; info: ServerInfo | null; onReload: () => void; onUse: (model: string, path?: string) => void }) {
  const gpus = p.info?.gpus ?? []
  const exportable = useMemo(() => p.families.filter(f => f.exportable), [p.families])
  const [model, setModel] = useState('yolov8n')
  const [wsel, setWsel] = useState('')                                  // '' = the official pretrained weights
  const [onnx, setOnnx] = useState(true)
  const [trt, setTrt] = useState(true)
  const [half, setHalf] = useState(true)
  const [imgsz, setImgsz] = useState(640)
  const [device, setDevice] = useState(gpus.length ? '0' : 'cpu')
  const [source, setSource] = useState('')
  const [browse, setBrowse] = useState(false)
  const [frames, setFrames] = useState(200)
  const [skip, setSkip] = useState<Record<string, boolean>>({})        // formats left out of the speed test
  const [files, setFiles] = useState<WeightFile[]>([])
  const [last, setLast] = useState<{ rows: BenchRow[]; device?: string; frames?: number; model: string } | null>(null)
  useEffect(() => { if (!gpus.length) setDevice('cpu') }, [gpus.length])

  const loadFiles = useCallback(() => api.weights().then(w => setFiles(w.filter(x => x.kind === 'exported'))).catch(() => undefined), [])
  const refresh = useCallback(() => { loadFiles(); p.onReload() }, [loadFiles, p])
  useEffect(() => { if (p.active) loadFiles() }, [p.active, loadFiles])

  const conv = useJob(refresh)
  const bench = useJob(refresh)
  useEffect(() => {
    const r = bench.info?.result
    if (r?.rows?.length) setLast({ rows: r.rows, device: r.device, frames: r.frames, model: r.model ?? model })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bench.info?.result])

  const family = p.families.find(f => f.models.includes(model))
  const sources = p.weights.filter(w => w.kind === 'trained' && (!w.model || w.model === model))
  const trainedPaths = useMemo(() => new Set(p.weights.filter(w => w.kind === 'trained').map(w => w.path)), [p.weights])
  const mine = files.filter(f => f.model === model && (wsel ? f.source === wsel : !trainedPaths.has(f.source ?? '')))
  const cpu = device === 'cpu'
  const formats = [onnx && 'onnx', trt && !cpu && 'engine'].filter(Boolean) as string[]
  const ready = family?.ready ?? true
  const speedOf = useMemo(() => Object.fromEntries((last?.rows ?? []).filter(r => r.fps && r.weights).map(r => [r.weights!, r])), [last])

  const convert = () => conv.start({ kind: 'export', model, formats, half: half && !cpu, imgsz, device, weights: wsel || undefined })
  const test = () => bench.start({
    kind: 'bench', model, source, frames, imgsz, device, weights: wsel || undefined,
    variants: [...(skip.pt ? [] : ['pt']), ...mine.filter(f => !skip[f.path]).map(f => f.path)],
  })
  const nVariants = (skip.pt ? 0 : 1) + mine.filter(f => !skip[f.path]).length
  const converting = conv.busy || conv.info?.state === 'running'
  const testing = bench.busy || bench.info?.state === 'running'

  return (
    <div className="work export">
      <header className="run-head">
        <div>
          <h1>Convert</h1>
          <p>Turn a model into ONNX or a TensorRT engine, run it on the Inference page like any other model, and measure what it gains.</p>
        </div>
      </header>

      <div className="xgrid">
        <div className="xrail">
          <Card n={1} title="Model">
            <L label="Architecture"><ModelMenu families={exportable} value={model} onChange={m => { setModel(m); setWsel('') }} /></L>
            <L label="Weights">
              <select value={wsel} onChange={e => setWsel(e.target.value)}>
                <option value="">Official pretrained</option>
                {sources.length > 0 && <optgroup label="My trained models">{sources.map(w => <option key={w.path} value={w.path}>{w.label}</option>)}</optgroup>}
              </select>
            </L>
            {family && !family.ready && <p className="notice">{family.title} is not installed yet. Install it from the Models page first.</p>}
            <details className="which">
              <summary>Which models can be converted?</summary>
              <p>The Ultralytics models (YOLOv3u, v8, v10, 11, 12, 26, RT-DETR), YOLOv5, YOLOv9 and GELAN. YOLOv2, v3, v4, v6 and v7 run from their own files and cannot be converted yet.</p>
            </details>
          </Card>

          <Card n={2} title="Convert">
            <div className="tiles">
              <Tile on={onnx} onChange={setOnnx} title="ONNX" text="Portable. Runs with ONNX Runtime on the GPU or the CPU." />
              <Tile on={trt && !cpu} onChange={setTrt} disabled={cpu} title="TensorRT" text={cpu ? 'Needs an NVIDIA GPU.' : 'Fastest on NVIDIA GPUs. Built for this GPU only.'} />
            </div>
            <div className="xrow">
              <L label="Precision" hint={cpu ? 'The CPU always uses FP32.' : half ? 'About twice as fast, nearly the same boxes.' : 'The exact numbers of the original.'}>
                <Seg label="Precision" value={cpu || !half ? 'fp32' : 'fp16'} disabled={cpu} onChange={v => setHalf(v === 'fp16')} options={[{ v: 'fp16', text: 'FP16' }, { v: 'fp32', text: 'FP32' }]} />
              </L>
              <L label="Image size" hint="Built into the file.">
                <select value={imgsz} onChange={e => setImgsz(Number(e.target.value))}>{SIZES.map(s => <option key={s}>{s}</option>)}</select>
              </L>
            </div>
            <L label="Device">
              <select value={device} onChange={e => setDevice(e.target.value)}>
                {gpus.map(g => <option key={g.index} value={String(g.index)}>GPU {g.index} · {g.name}</option>)}
                <option value="cpu">CPU</option>
              </select>
            </L>
            {conv.err && <p className="error" role="alert">{conv.err}</p>}
            <button className="primary wide" disabled={converting || !formats.length || !ready} onClick={convert}>
              {conv.busy ? 'Starting…' : `Convert to ${formats.map(f => FORMAT_NAME[f]).join(' and ') || '…'}`}
            </button>
            <Progress job={conv} title="Conversion" />
          </Card>
        </div>

        <div className="xmain">
          <Card n={3} title="Speed test" className="xspeed">
            <div className="xline">
              <L label="Video">
                <div className="inline">
                  <input value={source} placeholder="/path/to/video.mp4" onChange={e => setSource(e.target.value)} />
                  <button className="secondary" onClick={() => setBrowse(true)}>Browse</button>
                </div>
              </L>
              <L label="Frames"><input type="number" min={20} max={5000} value={frames} onChange={e => setFrames(Number(e.target.value))} /></L>
            </div>
            <div className="xf">
              <label id="vlabel">Formats to compare</label>
              <div className="vchips" role="group" aria-labelledby="vlabel">
                <button type="button" className="vchip" aria-pressed={!skip.pt} onClick={() => setSkip(s => ({ ...s, pt: !s.pt }))}><Icon name={skip.pt ? 'x' : 'check'} size={12} /> PyTorch <small>the original</small></button>
                {mine.map(f => (
                  <button type="button" key={f.path} className="vchip" aria-pressed={!skip[f.path]} onClick={() => setSkip(s => ({ ...s, [f.path]: !s[f.path] }))}>
                    <Icon name={skip[f.path] ? 'x' : 'check'} size={12} /> {FORMAT_NAME[f.format ?? ''] ?? f.format} <small>{f.half ? 'FP16' : 'FP32'} · {f.imgsz}</small>
                  </button>
                ))}
              </div>
              {mine.length === 0 && <p className="hint">Nothing converted for {model} yet. Convert it in step 2 and it appears here.</p>}
            </div>
            {bench.err && <p className="error" role="alert">{bench.err}</p>}
            <div className="xact">
              <button className="primary" disabled={testing || !source || nVariants < 1 || !ready} onClick={test}>
                {bench.busy ? 'Starting…' : `Test ${nVariants} format${nVariants === 1 ? '' : 's'}`}
              </button>
              <span className="hint">{cpu ? 'On the CPU' : `On GPU ${device}`} · 30 warm-up frames, then {frames} timed</span>
            </div>
            <Progress job={bench} title="Speed test" />
          </Card>

          <Card title="Result" aside={last ? <span className="chip-note">{last.model}{last.frames ? ` · ${last.frames} frames each` : ''}</span> : null} className="xresult">
            {last ? <Result rows={last.rows} device={last.device} frames={last.frames} model={last.model} /> : (
              <div className="empty-result">
                <div className="ghostbars" aria-hidden><i style={{ width: '46%' }} /><i style={{ width: '82%' }} /><i style={{ width: '64%' }} /></div>
                <p>Run the speed test to see how many frames per second each format reaches, and how closely it finds the same boxes as PyTorch.</p>
              </div>
            )}
          </Card>

          <Card title="Converted files" aside={<button className="secondary sm" onClick={refresh}><Icon name="refresh" size={14} /> Refresh</button>} className="xfiles">
            {files.length === 0 ? <p className="empty">Nothing converted yet. Files appear here and in the Weights list on the Inference page.</p> : (
              <ul className="flist">
                {files.map(f => {
                  const s = speedOf[f.path]
                  return (
                    <li key={f.path}>
                      <span className={`fmt ${f.format}`}>{FORMAT_NAME[f.format ?? ''] ?? f.format}</span>
                      <div className="fname">
                        <b>{f.model}</b>
                        <span className="facts">{f.half ? 'FP16' : 'FP32'} · {f.imgsz} · {mb(f.size)}{s ? ` · ${fx(s.fps)} FPS${s.fallback ? ' (on the CPU)' : ''}` : ''}</span>
                        <span className="mono path" title={f.path}>{f.path}</span>
                      </div>
                      <span className="spacer" />
                      {f.model && <button className="secondary sm" onClick={() => p.onUse(f.model!, f.path)}><Icon name="play" size={13} /> Open in Inference</button>}
                      <button className="secondary sm" aria-label={`Delete ${f.label}`} onClick={() => { if (confirm(`Delete ${f.label}? The original weights are not touched.`)) api.exportsDelete(f.path).then(refresh).catch(() => undefined) }}>Delete</button>
                    </li>
                  )
                })}
              </ul>
            )}
          </Card>
        </div>
      </div>
      {browse && <FileBrowser start={source} onPick={path => { setSource(path); setBrowse(false) }} onClose={() => setBrowse(false)} />}
    </div>
  )
}
