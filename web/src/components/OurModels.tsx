import { useCallback, useEffect, useState } from 'react'
import { api } from '../api'
import { Icon, Field } from './ui'
import { FileBrowser } from './FileBrowser'
import type { Family, OurModel } from '../types'

const size = (n: number | null) => (n ? (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`) : '')

/** The weights we trained for the papers (luggage, weapons), plus any the user adds. */
export function OurModels({ active, families, onUse, onLuggage }: { active: boolean; families: Family[]; onUse: (model: string, path?: string) => void; onLuggage: () => void }) {
  const [items, setItems] = useState<OurModel[]>([])
  const [groups, setGroups] = useState<string[]>([])
  const [err, setErr] = useState('')
  const [adding, setAdding] = useState(false)
  const [pickFile, setPickFile] = useState(false)
  const [form, setForm] = useState({ title: '', path: '', model: 'yolo12s', group: 'Luggage', note: '' })
  const load = useCallback(() => api.ours().then(r => { setItems(r.items); setGroups(r.groups) }).catch(e => setErr((e as Error).message)), [])
  useEffect(() => { if (active) load() }, [active, load])
  const names = families.filter(f => !f.planned).flatMap(f => f.models)
  const save = async () => {
    setErr('')
    try { await api.oursAdd(form); setAdding(false); setForm({ ...form, title: '', path: '', note: '' }); load() } catch (e) { setErr((e as Error).message) }
  }
  const upd = (p: Partial<typeof form>) => setForm(f => ({ ...f, ...p }))
  return (
    <>
      <div className="sh"><h2>Our models</h2><p>The luggage and weapon detectors trained for the papers. Pick one on the Inference page, or run the luggage ones on a video in Unattended luggage.</p></div>
      {err && <p className="error">{err}</p>}
      <div className="fams">
        {groups.map(g => {
          const list = items.filter(i => i.group === g)
          if (!list.length) return null
          return (
            <section className="fam" key={g}>
              <header>
                <div><h3>{g}</h3><p>{list.filter(i => i.exists).length} of {list.length} files found</p></div>
                <span className="spacer" />
                {g === 'Luggage' && <button className="secondary" onClick={onLuggage}><Icon name="bag" size={14} /> Unattended luggage</button>}
              </header>
              <table className="w-table"><tbody>
                {list.map(m => (
                  <tr key={m.id}>
                    <td><b>{m.title}</b>{m.note && <p className="hint">{m.note}</p>}</td>
                    <td className="mono" title={m.path}>{m.path.split('/').slice(-1)[0]}</td>
                    <td>{m.exists ? <span className="have"><Icon name="check" size={12} /> {size(m.size)}</span> : <span className="miss" title={m.path}>file not found</span>}</td>
                    <td className="act">
                      {m.exists && m.model && <button className="secondary sm" onClick={() => onUse(m.model!, m.path)}>Use</button>}
                      {m.user && <button className="secondary sm" onClick={() => api.oursDelete(m.id).then(load).catch(e => setErr((e as Error).message))} aria-label={`Remove ${m.title}`}>Remove</button>}
                    </td>
                  </tr>
                ))}
              </tbody></table>
            </section>
          )
        })}
      </div>
      <details className="byurl" open={adding} onToggle={e => setAdding((e.target as HTMLDetailsElement).open)}>
        <summary>Add a model</summary>
        <div className="two">
          <Field label="Name"><input value={form.title} placeholder="Luggage YOLO12m" onChange={e => upd({ title: e.target.value })} /></Field>
          <Field label="Group"><select value={form.group} onChange={e => upd({ group: e.target.value })}>{groups.map(g => <option key={g}>{g}</option>)}</select></Field>
        </div>
        <Field label="Weights file (.pt)">
          <div className="inline"><input value={form.path} placeholder="/home/…/best.pt" onChange={e => upd({ path: e.target.value })} /><button className="secondary" onClick={() => setPickFile(true)}><Icon name="folder" size={14} /> Browse</button></div>
        </Field>
        <div className="two">
          <Field label="Architecture" hint="The model it was made with; it decides which environment runs it."><select value={form.model} onChange={e => upd({ model: e.target.value })}>{[...new Set([form.model, ...names])].map(n => <option key={n}>{n}</option>)}</select></Field>
          <Field label="Note"><input value={form.note} onChange={e => upd({ note: e.target.value })} /></Field>
        </div>
        <button className="primary" disabled={!form.title.trim() || !form.path.trim()} onClick={save}>Add</button>
      </details>
      {pickFile && <FileBrowser title="Choose the weights" fileExts=".pt" onPick={p => { upd({ path: p }); setPickFile(false) }} onClose={() => setPickFile(false)} />}
    </>
  )
}
