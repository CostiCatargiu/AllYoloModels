import { useCallback, useEffect, useState } from 'react'
import { api } from '../api'
import { Icon } from '../components/ui'
import { OurModels } from '../components/OurModels'
import type { Family, InstallRequest, LibFamily, WeightItem } from '../types'

const size = (n: number | null) => (n ? (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`) : '')

function Chip({ ok, children, warn }: { ok: boolean | null; children: React.ReactNode; warn?: boolean }) {
  return <span className={`pipe ${ok === null ? 'wait' : ok ? 'ok' : warn ? 'warn' : 'no'}`}>{ok === null ? <i className="spin" /> : <Icon name={ok ? 'check' : 'x'} size={12} />}{children}</span>
}

function Card({ f, probed, onInstall, onUse }: { f: LibFamily; probed: boolean; onInstall: (r: InstallRequest, title: string) => void; onUse: (model: string, path?: string) => void }) {
  const [link, setLink] = useState('')
  const [open, setOpen] = useState(false)
  const w = (f.weights ?? []).filter(x => x.kind !== 'support')   // .cfg and class-name files are fetched along, not listed
  const inf = w.filter(x => x.kind === 'inference')
  const have = inf.filter(x => x.exists).length
  const e = f.env
  const repoOk = f.repo ? f.repo.ok : null
  const envOk = e ? (e.exists && e.own && (!e.probed || (!!e.torch && (f.backend === 'repo' || !!e.ultralytics)))) : false
  const envWait = !!e && e.exists && e.own && !e.probed && !probed
  const need = !!f.needs_install
  const first = inf.find(x => !x.exists)?.model ?? f.models[0]
  const rows = open ? w : w.slice(0, 5)
  const hub = f.backend === 'transformers'

  const envText = !e ? 'No environment'
    : !e.exists ? 'No environment yet'
    : !e.own ? 'Not set up (uses the server’s Python)'
    : e.probed ? (e.torch ? `PyTorch ${e.torch} · ${e.gpu ?? (e.cuda ? 'CUDA' : 'CPU only')}` : 'PyTorch missing')
    : 'Environment found'

  const wrow = (x: WeightItem) => (
    <tr key={x.path + x.kind}>
      <td><b>{x.model}</b>{x.kind === 'training' && <span className="tag">for training</span>}</td>
      <td className="mono">{x.file}</td>
      <td>{x.exists ? <span className="have"><Icon name="check" size={12} /> {size(x.size)}</span> : <span className="miss">not downloaded</span>}</td>
      <td className="act">
        {!x.exists && <button className="secondary sm" onClick={() => onInstall({ family: f.family, models: [x.model], training: x.kind === 'training' }, f.title)}>Download</button>}
        {x.exists && x.kind === 'inference' && !need && <button className="secondary sm" onClick={() => (hub ? onUse(x.model) : onUse(x.model, x.path))}>Use</button>}
      </td>
    </tr>
  )

  return (
    <section className={`fam ${need ? 'need' : ''}`}>
      <header>
        <div>
          <h3>{f.title}</h3>
          <p>{f.year ? `${f.year} · ` : ''}{f.backend === 'repo' ? 'The authors’ own code' : f.backend === 'darknet' ? 'The authors’ Darknet files, run with PyTorch on the GPU' : hub ? 'From the Hugging Face Hub, run with the transformers package' : 'Runs through the Ultralytics package'}</p>
        </div>
        <span className="spacer" />
        {need ? (
          <button className="primary" onClick={() => onInstall({ family: f.family, models: first ? [first] : [] }, f.title)}>Install</button>
        ) : (
          <button className="secondary" onClick={() => onUse(f.models[0])}><Icon name="play" size={14} /> Open in Inference</button>
        )}
      </header>
      <div className="pipes">
        {f.repo && <Chip ok={repoOk}>{f.repo.ok ? 'Code downloaded' : 'Code not downloaded'}</Chip>}
        <Chip ok={envWait ? null : envOk} warn={!!e?.exists}>{envText}</Chip>
        <Chip ok={inf.length ? have > 0 : false} warn>{have} of {inf.length} weights</Chip>
      </div>
      {e?.error && <p className="error">{e.error}</p>}
      {f.python_max && need && <p className="hint">Needs Python {f.python_max} or older to install. The installer looks for one, or you can give it a path.</p>}
      <table className="w-table">
        <tbody>{rows.map(wrow)}</tbody>
      </table>
      {w.length > 5 && <button className="link" onClick={() => setOpen(!open)}>{open ? 'Show fewer' : `Show all ${w.length} files`}</button>}
      {hub ? <p className="hint">Downloaded into weights/huggingface/ (also by itself the first time the model starts). A model you fine-tuned with transformers runs too: give its folder as the weights on the Inference page.</p> : <details className="byurl">
        <summary>Add weights from a link</summary>
        <div className="inline">
          <input value={link} placeholder="https://…/my_model.pt" onChange={e => setLink(e.target.value)} />
          <button className="secondary" disabled={!/^https?:\/\//.test(link.trim())} onClick={() => { onInstall({ family: f.family, kind: 'url', url: link.trim() }, f.title); setLink('') }}>Download</button>
        </div>
        <p className="hint">Saved in weights/{f.backend === 'repo' || f.backend === 'darknet' ? f.family : 'ultralytics'}/ and offered in the Weights list on the Inference page.</p>
      </details>}
    </section>
  )
}

export function Models({ active, version, families, onLuggage, onInstall, onUse }: { active: boolean; version: number; families: Family[]; onLuggage: () => void; onInstall: (r: InstallRequest, title: string) => void; onUse: (model: string, path?: string) => void }) {
  const [lib, setLib] = useState<LibFamily[]>([])
  const [probed, setProbed] = useState(false)
  const [err, setErr] = useState('')
  const load = useCallback(() => {
    setProbed(false)
    api.library().then(setLib).catch(e => setErr((e as Error).message))
    api.library(true).then(l => { setLib(l); setProbed(true) }).catch(() => setProbed(true))
  }, [])
  useEffect(() => { if (active) load() }, [active, version, load])

  const sorted = [...lib].sort((a, b) => (a.released ?? `${a.year ?? 9999}-01`).localeCompare(b.released ?? `${b.year ?? 9999}-01`))
  const repo = sorted.filter(f => !f.planned && f.backend === 'repo')
  const dark = sorted.filter(f => !f.planned && f.backend === 'darknet')
  const hf = sorted.filter(f => !f.planned && f.backend === 'transformers')
  const ultra = sorted.filter(f => !f.planned && f.backend !== 'repo' && f.backend !== 'darknet' && f.backend !== 'transformers')
  const planned = sorted.filter(f => f.planned)
  const grid = (list: LibFamily[]) => <div className="fams">{list.map(f => <Card key={f.family} f={f} probed={probed} onInstall={onInstall} onUse={onUse} />)}</div>

  return (
    <div className="work models">
      <header className="run-head">
        <div>
          <h1>Models</h1>
          <p>Install a model family with one button: its code, a private Python environment, PyTorch and the weights. Then pick it on the Inference page.</p>
        </div>
        <span className="spacer" />
        <button className="secondary" onClick={load}><Icon name="refresh" size={15} /> Check again</button>
      </header>
      {err && <p className="error">{err}</p>}
      <OurModels active={active} families={families} onUse={onUse} onLuggage={onLuggage} />
      <div className="sh"><h2>Original repositories</h2><p>YOLOv5, YOLOv6, YOLOv7, YOLOv9 and GELAN run from their authors’ code, each in its own environment.</p></div>
      {repo.length ? grid(repo) : <p className="empty">Loading…</p>}
      {dark.length > 0 && (
        <>
          <div className="sh"><h2>Original Darknet models</h2><p>YOLOv2, YOLOv3 and YOLOv4 as their authors released them (.cfg + .weights), loaded into PyTorch so they run on the GPU. Live, Compare and Small objects only; no training.</p></div>
          {grid(dark)}
        </>
      )}
      {hf.length > 0 && (
        <>
          <div className="sh"><h2>Detection transformers from Hugging Face</h2><p>DETR, Deformable DETR, Conditional DETR, YOLOS, RT-DETRv2 and D-FINE, trained on COCO, run with the Hugging Face transformers package. One install adds it next to the Ultralytics environment; each model’s weights come from the Hub. Inference, Compare, Small objects and label suggestions; no training here.</p></div>
          {grid(hf)}
        </>
      )}
      <div className="sh"><h2>Through the Ultralytics package</h2><p>The weights are fetched by Ultralytics itself; here you can fetch them ahead of time.</p></div>
      {grid(ultra)}
      {planned.length > 0 && (
        <>
          <div className="sh"><h2>Not available yet</h2></div>
          <ul className="soon">{planned.map(f => <li key={f.family}><b>{f.title}</b> {f.note}</li>)}</ul>
        </>
      )}
    </div>
  )
}
