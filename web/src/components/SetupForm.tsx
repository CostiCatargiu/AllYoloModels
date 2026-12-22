import { useState } from 'react'
import type { Family, ServerInfo, WeightFile } from '../types'
import { Field, Section, Toggle } from './ui'
import { FileBrowser } from './FileBrowser'
import { PreviewDialog, VideoPreview } from './VideoPreview'
import { ModelMenu } from './ModelMenu'
import { SahiInfo, SahiInfoButton } from './SahiInfo'

export interface Form {
  model: string
  weights: string           // '' = pretrained, '__custom__' = typed path, otherwise a path from the list
  customPath: string
  source: string
  device: string
  imgsz: number
  loop: boolean
  realtime: boolean
  record: boolean
  slice: boolean            // sliced inference (SAHI)
  sliceSize: number
  sliceOverlap: number
}

export const DEFAULT_FORM: Form = {
  model: 'yolov8n',
  weights: '',
  customPath: '',
  source: '',
  device: '0',
  imgsz: 640,
  loop: true,
  realtime: true,
  record: false,
  slice: false,
  sliceSize: 640,
  sliceOverlap: 0.2,
}

const gpusFirst = (info: ServerInfo | null) => (info?.gpus?.length ? String(info.gpus[0].index) : 'cpu')

export function SetupForm(p: {
  families: Family[]
  weights: WeightFile[]
  info: ServerInfo | null
  form: Form
  setForm: (f: Form) => void
  onStart: () => void
  onInstall: (family: string, model: string) => void
  busy: boolean
  error: string
}) {
  const { form, setForm } = p
  const [browse, setBrowse] = useState(false)
  const [big, setBig] = useState(false)
  const [sahiInfo, setSahiInfo] = useState(false)
  const upd = (k: Partial<Form>) => setForm({ ...form, ...k })
  const family = p.families.find(f => f.models.includes(form.model))
  const trained = p.weights.filter(w => w.kind === 'trained')
  const cached = p.weights.filter(w => w.kind === 'pretrained')
  const ours = p.weights.filter(w => w.kind === 'ours')
  const converted = p.weights.filter(w => w.kind === 'exported')
  const gpus = p.info?.gpus ?? []
  const chosen = p.weights.find(w => w.path === form.weights)
  const fixedSize = chosen?.kind === 'exported' ? chosen.imgsz ?? null : null      // a converted network has its size built in

  const pickWeights = (v: string) => {
    const w = p.weights.find(x => x.path === v)
    upd({ weights: v, ...(w?.model ? { model: w.model } : {}), ...(w?.kind === 'exported' && w.imgsz ? { imgsz: w.imgsz } : {}),
      ...(w?.format === 'engine' && form.device === 'cpu' ? { device: gpusFirst(p.info) } : {}) })
  }

  return (
    <>
      <Section title="Model" icon="model">
        <Field label="Architecture">
          <ModelMenu families={p.families} value={form.model} onChange={m => upd({ model: m })} />
        </Field>
        {family && !family.ready && (
          <div className="notice install-note">
            <span>{family.title} is not installed yet. The app can download the code, set up its own Python environment and fetch the weights.</span>
            <button className="primary" onClick={() => p.onInstall(family.family, form.model)}>Install {family.title}</button>
          </div>
        )}
        <Field label="Weights" hint={form.weights === '' ? 'Official pretrained weights, downloaded on first use.' : undefined}>
          <select value={form.weights} onChange={e => (e.target.value === '__custom__' ? upd({ weights: '__custom__' }) : pickWeights(e.target.value))}>
            <option value="">Pretrained (default)</option>
            {ours.length > 0 && (
              <optgroup label="Our models (paper)">
                {ours.map(w => <option key={w.path} value={w.path}>{w.label}{w.model ? ` · ${w.model}` : ''}</option>)}
              </optgroup>
            )}
            {trained.length > 0 && (
              <optgroup label="My trained models">
                {trained.map(w => <option key={w.path} value={w.path}>{w.label}{w.model ? ` · ${w.model}` : ''}</option>)}
              </optgroup>
            )}
            {converted.length > 0 && (
              <optgroup label="Converted (ONNX, TensorRT)">
                {converted.map(w => <option key={w.path} value={w.path}>{w.label}</option>)}
              </optgroup>
            )}
            {cached.length > 0 && (
              <optgroup label="Downloaded">
                {cached.map(w => <option key={w.path} value={w.path}>{w.label}</option>)}
              </optgroup>
            )}
            <option value="__custom__">A .pt file at a path…</option>
          </select>
        </Field>
        {form.weights === '__custom__' && (
          <Field label="Path to the weights file" hint="Pick the architecture above that matches it.">
            <input value={form.customPath} placeholder="/home/you/runs/best.pt" onChange={e => upd({ customPath: e.target.value })} />
          </Field>
        )}
      </Section>

      <Section title="Source" icon="video">
        <Field label="Video, image folder, webcam or stream">
          <div className="inline">
            <input value={form.source} placeholder="/path/to/video.mp4" onChange={e => upd({ source: e.target.value })} />
            <button className="secondary" onClick={() => setBrowse(true)}>Browse</button>
          </div>
        </Field>
        <div className="chips">
          <button className="chip" onClick={() => upd({ source: '0' })}>Webcam 0</button>
        </div>
        <VideoPreview path={form.source} onEnlarge={() => setBig(true)} />
        <Toggle label="Loop the video" checked={form.loop} onChange={v => upd({ loop: v })} />
        <Toggle label="Play at the video's own speed" checked={form.realtime} onChange={v => upd({ realtime: v })} title="Off = as fast as the model can go" />
      </Section>

      <Section title="Run" icon="play">
        <div className="two">
          <Field label="Device">
            <select value={form.device} onChange={e => upd({ device: e.target.value })}>
              {gpus.map(g => <option key={g.index} value={String(g.index)}>GPU {g.index} · {g.name}</option>)}
              <option value="cpu">CPU</option>
            </select>
          </Field>
          <Field label="Image size" hint={fixedSize ? 'Set when the model was converted.' : undefined}>
            <select value={form.imgsz} disabled={!!fixedSize} onChange={e => upd({ imgsz: Number(e.target.value) })}>
              {[...new Set([320, 416, 512, 640, 800, 960, 1280, form.imgsz])].sort((a, b) => a - b).map(s => <option key={s}>{s}</option>)}
            </select>
          </Field>
        </div>
        <div className="info-row">
          <Toggle label="Small objects: cut the picture into tiles (SAHI)" checked={form.slice} onChange={v => upd({ slice: v })}
            title="Every tile is shown to the model at full resolution. Slower, finds smaller objects. Can also be switched on and off while it runs." />
          <SahiInfoButton onClick={() => setSahiInfo(true)} />
        </div>
        {sahiInfo && <SahiInfo onClose={() => setSahiInfo(false)} />}
        {form.slice && (
          <div className="two">
            <Field label="Tile size">
              <select value={form.sliceSize} onChange={e => upd({ sliceSize: Number(e.target.value) })}>
                {[256, 320, 416, 512, 640, 800, 960, 1280].map(s => <option key={s} value={s}>{s} px</option>)}
              </select>
            </Field>
            <Field label="Tiles overlap">
              <select value={form.sliceOverlap} onChange={e => upd({ sliceOverlap: Number(e.target.value) })}>
                {[0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5].map(s => <option key={s} value={s}>{Math.round(s * 100)} %</option>)}
              </select>
            </Field>
          </div>
        )}
        <Toggle label="Save the annotated video" checked={form.record} onChange={v => upd({ record: v })} title="Written to the run folder with the display settings you have when you press Start" />
        {p.error && <p className="error" role="alert">{p.error}</p>}
        <button className="primary wide" disabled={p.busy || !form.source || (family ? !family.ready : false)} onClick={p.onStart}>
          {p.busy ? 'Starting…' : 'Start'}
        </button>
      </Section>

      {big && <PreviewDialog path={form.source} onClose={() => setBig(false)} />}
      {browse && <FileBrowser start={form.source} onPick={path => { upd({ source: path }); setBrowse(false) }} onClose={() => setBrowse(false)} />}
    </>
  )
}
