import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import type { WebState } from '../types'
import { WebCollect } from './autolabel/WebCollect'
import { Icon } from './ui'

/* Datasets → Download: openly licensed pictures from the web for the classes you name (allyolo/webimages.py), without labels:
   Auto-label labels them next. Next to Roboflow and Open Images, which come with labels. */
export function WebSection({ openReq, onLook, onAutoLabel }: { openReq?: number; onLook: (ref?: string) => void; onAutoLabel: (ref: string, classes: string[], words?: Record<string, string>) => void }) {
  const [open, setOpen] = useState(false)
  const [st, setSt] = useState<WebState | null>(null)
  const [del, setDel] = useState<string | null>(null)
  const [err, setErr] = useState('')
  const box = useRef<HTMLElement>(null)
  const load = () => api.web.state().then(setSt).catch(() => undefined)
  useEffect(() => { load() }, [])
  // Auto-label's "get them from the web" opens this section
  useEffect(() => {
    if (!openReq) return
    setOpen(true)
    window.setTimeout(() => box.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 80)
  }, [openReq])
  const n = st?.collections.length ?? 0
  return (
    <section className="ds-group rf oi wc-sect" ref={box}>
      <button className="rf-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
        <Icon name="chevron" size={16} />
        <h3>Pictures from the web</h3>
        <span className="dim">{open ? 'Hide' : `Openly licensed pictures of the classes you name, for Auto-label to label${n ? ` · ${n} downloaded` : ''}`}</span>
      </button>
      {open && <>
        <p className="ds-gnote">For classes no dataset has. Searched on Openverse, Wikimedia Commons and (with a free key) Pexels, never on search engines:
          every picture comes with its licence and author, listed in the dataset's <code>credits.csv</code>. The pictures have no labels yet: <b>Auto-label</b> labels
          them, with the classes you searched for.</p>
        <WebCollect inline useLabel="Label them with Auto-label" onUse={(ref, rows) => onAutoLabel(ref, rows.map(r => r.name), Object.fromEntries(rows.filter(r => r.words.trim()).map(r => [r.name, r.words.trim()])))} onChanged={load} />
        {err && <p className="notice err">{err}</p>}
        {n > 0 && (
          <div className="rf-list">
            {st!.collections.map(c => (
              <article key={c.name} className="rf-item">
                <div>
                  <b>{c.name}</b>
                  <span className="ds-task">Pictures, no labels yet</span>
                  <p className="dim">{c.total.toLocaleString()} pictures · {Object.entries(c.pictures).map(([k, v]) => `${k} ${v.toLocaleString()}`).join(' · ')}
                    {c.sources.length ? ` · from ${c.sources.map(s => st!.sources[s]?.title ?? s).join(', ')}` : ''}{c.updated ? ` · ${c.updated.slice(0, 16)}` : ''}</p>
                  <code className="rf-path">{c.ref.replace(/\/data\.yaml$/, '')}</code>
                </div>
                <div className="rf-act">
                  <button className="secondary sm" onClick={() => onLook(c.ref)}>Look inside</button>
                  <button className="primary sm" onClick={() => onAutoLabel(c.ref, c.classes, c.words)}><Icon name="spark" size={12} /> Label with Auto-label</button>
                  <button className="ghost sm" onClick={() => setDel(c.name)}>Delete</button>
                </div>
              </article>
            ))}
          </div>
        )}
      </>}
      {del && (
        <div className="modal-back" role="dialog" aria-modal="true" onClick={() => setDel(null)}>
          <div className="tr-confirm" onClick={e => e.stopPropagation()}>
            <h3>Delete {del}?</h3>
            <p>Its folder, with the pictures and their credits, is deleted from the disk. Datasets saved from it by Auto-label are kept.</p>
            <div className="row"><span className="spacer" /><button className="ghost" onClick={() => setDel(null)}>Keep it</button>
              <button className="danger" onClick={async () => { const x = del; setDel(null); try { await api.mydataExportDelete(x); load() } catch (e) { setErr((e as Error).message) } }}>Delete</button></div>
          </div>
        </div>
      )}
    </section>
  )
}
