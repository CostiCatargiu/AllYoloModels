import { useEffect, useMemo, useState } from 'react'
import { Progress, useJob } from './Job'
import type { Family, LabelProject, ServerInfo, WeightFile } from '../types'

/* ------------------------------------------------------------------ run a model over the dataset, right inside the review-files window */
export function RunModel(p: {
  project: LabelProject; split: string; families: Family[]; weights: WeightFile[]; info: ServerInfo | null
  onBusy: (b: boolean) => void; onFinished: () => void; onDone: (setId: string) => void; onCopied: () => void
}) {
  const gpus = p.info?.gpus ?? []
  const ready = useMemo(() => p.families.filter(f => f.ready && !f.planned && f.task !== 'classify'), [p.families])
  const mine = useMemo(() => p.weights.filter(x => (x.kind === 'trained' || x.kind === 'exported') && x.model), [p.weights])
  // one choice: "w:<path>" is one of the user's own trained models, "m:<name>" an official pretrained one
  const first = mine[0] ? `w:${mine[0].path}` : `m:${ready.find(f => f.models.includes('yolov8n'))?.models[0] ?? ready[0]?.models[0] ?? ''}`
  const [pick, setPick] = useState(first)
  const [scope, setScope] = useState('all')
  const [conf, setConf] = useState(0.1)
  const [device, setDevice] = useState(gpus.length ? '0' : 'cpu')
  const [adopt, setAdopt] = useState(true)
  const [more, setMore] = useState(false)
  const job = useJob(p.onFinished)
  const running = job.busy || job.info?.state === 'running'
  useEffect(() => { p.onBusy(running) }, [running])             // eslint-disable-line react-hooks/exhaustive-deps
  const done = job.info?.state === 'done' ? job.info.result?.set : null
  const noClasses = p.project.classes.length === 0
  const [kind, val] = [pick.slice(0, 1), pick.slice(2)]
  const w = kind === 'w' ? mine.find(x => x.path === val) : undefined
  const model = kind === 'w' ? (w?.model ?? '') : val
  const dir = done ? p.project.suggestions.find(s => s.id === done)?.dir : undefined
  return (
    <div className="lb-run">
      <div className="xf">
        <label>Which model?</label>
        <select value={pick} onChange={e => setPick(e.target.value)} disabled={running} aria-label="Model">
          {mine.length > 0 && <optgroup label="My trained models">{mine.map(x => <option key={x.path} value={`w:${x.path}`}>{x.label}</option>)}</optgroup>}
          {ready.map(f => <optgroup key={f.family} label={`${f.title} (official, pretrained)`}>{f.models.map(m => <option key={m} value={`m:${m}`}>{m}</option>)}</optgroup>)}
        </select>
      </div>
      <div className="xf">
        <label>Which pictures?</label>
        <select value={scope} onChange={e => setScope(e.target.value)} disabled={running} aria-label="Pictures">
          <option value="all">All pictures of “{p.split}” (best for finding disagreements with your labels)</option>
          <option value="unlabeled">Only those without boxes</option>
          <option value="unreviewed">Only those not reviewed yet</option>
        </select>
      </div>
      <details className="lb-adv" style={{ marginTop: 6, paddingTop: 6 }} open={more} onToggle={e => setMore((e.target as HTMLDetailsElement).open)}>
        <summary>Speed and cut-off</summary>
        <div className="xrow" style={{ marginTop: 8 }}>
          <div className="xf">
            <label>Device</label>
            <select value={device} onChange={e => setDevice(e.target.value)} disabled={running}>
              {gpus.map(g => <option key={g.index} value={String(g.index)}>GPU {g.index} · {g.name}</option>)}
              <option value="cpu">CPU (slow)</option>
            </select>
          </div>
          <div className="xf">
            <label>Lowest confidence kept: {Math.round(conf * 100)} %</label>
            <input type="range" min={0.02} max={0.9} step={0.01} value={conf} onChange={e => setConf(Number(e.target.value))} disabled={running} />
          </div>
        </div>
        <p className="lb-hint">Keep the cut-off low. The Manual label page lets you raise it afterwards without running the model again.</p>
      </details>
      {noClasses && <label className="check" style={{ marginTop: 8 }}><input type="checkbox" checked={adopt} onChange={e => setAdopt(e.target.checked)} /> This folder has no classes yet: use the model's class names</label>}
      {job.err && <p className="lb-err" role="alert">{job.err}</p>}
      <Progress job={job} title="Running the model" />
      {done && (
        <div className="lb-note" style={{ borderColor: 'rgba(63,185,80,0.4)' }}>
          <div><b style={{ color: '#7ee28f' }}>Done.</b> {Number(job.info?.result?.boxes).toLocaleString()} suggested boxes on {Number(job.info?.result?.images).toLocaleString()} pictures. They are added to this dataset's suggestions.</div>
          {dir && <div className="lb-frow" style={{ marginTop: 6 }}><span className="lb-fv">{dir}/preds.jsonl</span><button className="lb-link" onClick={() => { navigator.clipboard?.writeText(`${dir}/preds.jsonl`).then(p.onCopied, () => undefined) }}>Copy</button></div>}
        </div>
      )}
      <div className="lb-acts">
        {done ? (
          <button className="lb-primary" style={{ height: 34 }} onClick={() => p.onDone(done)}>Start reviewing the suggestions</button>
        ) : (
          <button className="lb-primary" style={{ height: 34 }} disabled={running || !model}
            onClick={() => job.start({ kind: 'propose', project: p.project.ref, split: p.split, model, weights: w?.path, scope, conf, device, adopt: noClasses && adopt })}>
            {running ? 'Running… keep this window open' : 'Run the model'}
          </button>
        )}
      </div>
    </div>
  )
}
