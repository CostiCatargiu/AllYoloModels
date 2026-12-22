import { useMemo, useState } from 'react'
import type { AutoRunRow } from '../../types'
import { Icon } from '../ui'
import { n0, plural } from './common'

/* Choose any results to compare: also ones run on other days, the same model with other words, or members of earlier comparisons.
   Only results on the same pictures (the same folder or dataset) can go together. */
export function Picker({ all, initial, onCancel, onCompare }: { all: AutoRunRow[]; initial: string[]; onCancel: () => void; onCompare: (ids: string[]) => void }) {
  const [sel, setSel] = useState<string[]>(initial.filter(id => all.some(r => r.id === id && r.status !== 'failed')))
  const src = sel.length ? all.find(r => r.id === sel[0])?.source : undefined
  const sources = useMemo(() => {
    const m = new Map<string, { name: string; rows: AutoRunRow[] }>()
    for (const r of [...all].sort((a, b) => (a.id < b.id ? 1 : -1))) {
      if (!m.has(r.source)) m.set(r.source, { name: r.name, rows: [] })
      m.get(r.source)!.rows.push(r)
    }
    return [...m.entries()].sort(([a], [b]) => (a === src ? -1 : b === src ? 1 : 0))
  }, [all, src])
  const [only, setOnly] = useState(src ?? '')
  const shown = sources.filter(([s]) => !only || s === only)
  const toggle = (id: string) => setSel(s => (s.includes(id) ? s.filter(x => x !== id) : [...s, id]))
  return (
    <section className="xc al-picker">
      <header>
        <h2>Compare results</h2>
        <span className="spacer" />
        <button className="ghost sm" onClick={onCancel} aria-label="Close"><Icon name="x" size={13} /></button>
      </header>
      <p className="hint">Tick two or more results on the same pictures: different models, the same model with other words or settings, a trial and a full run. They are compared on the pictures they have in common.</p>
      {sources.length > 1 && (
        <label className="al-inline al-pfilter">Pictures
          <select value={only} onChange={e => setOnly(e.target.value)}>
            <option value="">All ({plural(all.length, 'result')})</option>
            {sources.map(([s, v]) => <option key={s} value={s}>{v.name} ({v.rows.length})</option>)}
          </select>
        </label>
      )}
      <div className="al-plist">
        {shown.map(([s, v]) => {
          const other = !!src && s !== src
          const usable = v.rows.filter(r => r.status !== 'failed' && r.done > 0)
          return (
            <div key={s} className={`al-pgroup${other ? ' other' : ''}`}>
              <div className="al-phead">
                <b>{v.name}</b><span className="dim" title={s}>{s}</span>
                {!other && usable.length > 1 && <button className="ghost sm" onClick={() => setSel(usable.map(r => r.id))}>Tick all {usable.length}</button>}
              </div>
              {other && <p className="hint">Other pictures than the ones ticked: these cannot be compared with them.</p>}
              <ul>
                {v.rows.map(r => {
                  const bad = r.status === 'failed' || r.done === 0
                  const on = sel.includes(r.id)
                  return (
                    <li key={r.id} className={on ? 'on' : ''}>
                      <label title={bad ? r.error ?? 'This run did not finish' : undefined}>
                        <input type="checkbox" checked={on} disabled={(bad || other) && !on} onChange={() => toggle(r.id)} />
                        <span className="al-pmain">
                          <b>{r.title}</b>
                          <span className="dim">{r.created} · {r.trial ? `trial, ${n0(r.done)} of ${n0(r.total)}` : plural(r.done, 'picture')} · {plural(r.boxes, 'box', 'boxes')}</span>
                          <span className="al-pclasses">{(r.classes ?? []).join(', ')}</span>
                        </span>
                        {r.group && <span className="al-ptag" title="Made in a comparison run">comparison</span>}
                        {r.model === 'combined' && <span className="al-ptag" title="Made by combining other results">combined</span>}
                        {r.saved && <span className="al-ptag ok" title={`Saved as ${r.saved}`}>saved</span>}
                        {bad && <span className="al-ptag bad">did not run</span>}
                      </label>
                    </li>
                  )
                })}
              </ul>
            </div>
          )
        })}
      </div>
      <footer className="al-pfoot">
        <span className="dim">{sel.length ? `${plural(sel.length, 'result')} ticked` : 'Nothing ticked yet'}</span>
        <span className="spacer" />
        {sel.length > 0 && <button className="ghost sm" onClick={() => setSel([])}>Untick all</button>}
        <button className="secondary" onClick={onCancel}>Cancel</button>
        <button className="primary" disabled={sel.length < 2} onClick={() => onCompare(sel)}><Icon name="compare" size={14} /> Compare {sel.length >= 2 ? sel.length : ''} results</button>
      </footer>
    </section>
  )
}
