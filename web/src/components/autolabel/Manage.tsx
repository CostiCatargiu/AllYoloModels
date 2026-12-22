import { useMemo, useState } from 'react'
import { api } from '../../api'
import type { AutoGroup, AutoRunRow, AutoState } from '../../types'
import { Icon } from '../ui'
import { n0, plural } from './common'

/* Every Auto-label session in one list, to delete the ones not needed any more: single results, and comparisons (which hold
   one result per model). Datasets saved from a result are separate folders and stay. A result that is still running cannot be
   ticked. */
type Item = { key: string; kind: 'run' | 'group'; id: string; created: string; title: string; name: string; sub: string; classes: string[]
  trial: boolean; failed: boolean; saved: boolean; busy: boolean }

export function Manage({ st, onClose, onDeleted }: { st: AutoState; onClose: () => void; onDeleted: (ids: string[]) => void }) {
  const busyRuns = new Set(st.active.map(a => a.result?.run).filter(Boolean) as string[])
  const busyGroups = new Set(st.active.map(a => (a.result as { group?: string } | null)?.group).filter(Boolean) as string[])
  const items = useMemo<Item[]>(() => {
    const g = (x: AutoGroup): Item => ({
      key: `group:${x.id}`, kind: 'group', id: x.id, created: x.created, title: `Comparison: ${x.runs.map(r => r.title).join(' vs ')}`, name: x.name,
      sub: `${plural(x.runs.length, 'model')} · ${x.trial ? `trial, ${n0(x.images)} of ${n0(x.total)}` : plural(x.images, 'picture')}`, classes: x.classes ?? [],
      trial: x.trial, failed: x.runs.every(r => r.status === 'failed'), saved: x.runs.some(r => r.saved), busy: busyGroups.has(x.id) || x.runs.some(r => busyRuns.has(r.id)),
    })
    const r = (x: AutoRunRow): Item => ({
      key: `run:${x.id}`, kind: 'run', id: x.id, created: x.created, title: x.title, name: x.name,
      sub: `${x.trial ? `trial, ${n0(x.done)} of ${n0(x.total)}` : plural(x.done, 'picture')} · ${plural(x.boxes, 'box', 'boxes')}`, classes: x.classes ?? [],
      trial: x.trial, failed: x.status === 'failed' || x.done === 0, saved: !!x.saved, busy: busyRuns.has(x.id),
    })
    return [...st.groups.map(g), ...st.runs.map(r)].sort((a, b) => (a.created < b.created ? 1 : -1))
  }, [st]) // eslint-disable-line react-hooks/exhaustive-deps
  const [sel, setSel] = useState<string[]>([])
  const [show, setShow] = useState<'all' | 'trial' | 'failed'>('all')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [ask, setAsk] = useState(false)
  const shown = items.filter(x => show === 'all' || (show === 'trial' ? x.trial : x.failed))
  const toggle = (k: string) => setSel(s => (s.includes(k) ? s.filter(x => x !== k) : [...s, k]))
  const ticked = items.filter(x => sel.includes(x.key))
  const nRuns = ticked.reduce((a, x) => a + (x.kind === 'group' ? (st.groups.find(g => g.id === x.id)?.runs.length ?? 0) : 1), 0)
  const go = async () => {
    setBusy(true); setErr('')
    const gone: string[] = []
    const bad: string[] = []
    for (const x of ticked) {
      try {
        if (x.kind === 'run') await api.auto.remove(x.id); else await api.auto.removeGroup(x.id)
        gone.push(x.id)
      } catch (e) { bad.push(`${x.title}: ${(e as Error).message}`) }
    }
    setBusy(false); setAsk(false); setSel([])
    if (bad.length) setErr(`Not deleted: ${bad.join('; ')}`)
    onDeleted(gone)
  }
  const tick = (f: (x: Item) => boolean) => setSel(items.filter(x => !x.busy && f(x)).map(x => x.key))
  const nTrial = items.filter(x => x.trial && !x.busy).length
  const nFailed = items.filter(x => x.failed && !x.busy).length
  return (
    <section className="xc al-picker al-manage">
      <header>
        <h2>Manage results</h2>
        <span className="dim">{plural(items.length, 'session')}</span>
        <span className="spacer" />
        <button className="ghost sm" onClick={onClose} aria-label="Close"><Icon name="x" size={13} /></button>
      </header>
      <p className="hint">Tick the results and comparisons you do not need any more and delete them. Datasets you saved from them are separate folders and are kept.</p>
      <div className="al-mtools">
        <div className="tr-seg" role="radiogroup" aria-label="Show">
          {([['all', `All ${items.length}`], ['trial', `Trials ${items.filter(x => x.trial).length}`], ['failed', `Did not run ${items.filter(x => x.failed).length}`]] as const).map(([k, t]) => (
            <button key={k} role="radio" aria-checked={show === k} className={show === k ? 'on' : ''} onClick={() => setShow(k)}>{t}</button>
          ))}
        </div>
        <span className="spacer" />
        {nTrial > 0 && <button className="ghost sm" onClick={() => tick(x => x.trial)}>Tick the {plural(nTrial, 'trial')}</button>}
        {nFailed > 0 && <button className="ghost sm" onClick={() => tick(x => x.failed)}>Tick the {nFailed} that did not run</button>}
        {shown.length > 0 && <button className="ghost sm" onClick={() => setSel(shown.filter(x => !x.busy).map(x => x.key))}>Tick all shown</button>}
      </div>
      <div className="al-plist">
        {shown.length === 0 && <p className="dim">Nothing here.</p>}
        {shown.length > 0 && (
          <div className="al-pgroup">
            <ul>
              {shown.map(x => {
                const on = sel.includes(x.key)
                return (
                  <li key={x.key} className={on ? 'on' : ''}>
                    <label title={x.busy ? 'Still running' : undefined}>
                      <input type="checkbox" checked={on} disabled={x.busy} onChange={() => toggle(x.key)} />
                      <span className="al-pmain">
                        <b>{x.title}</b>
                        <span className="dim">{x.created} · on {x.name} · {x.sub}</span>
                        <span className="al-pclasses">{x.classes.join(', ')}</span>
                      </span>
                      {x.kind === 'group' && <span className="al-ptag">comparison</span>}
                      {x.trial && <span className="al-ptag">trial</span>}
                      {x.saved && <span className="al-ptag ok" title="A dataset was saved from it: the dataset is kept">saved</span>}
                      {x.failed && <span className="al-ptag bad">did not run</span>}
                      {x.busy && <span className="al-ptag">running</span>}
                    </label>
                  </li>
                )
              })}
            </ul>
          </div>
        )}
      </div>
      {err && <p className="error" role="alert">{err}</p>}
      <footer className="al-pfoot">
        {!ask ? <>
          <span className="dim">{sel.length ? `${plural(sel.length, 'session')} ticked${nRuns > sel.length ? ` (${plural(nRuns, 'result')})` : ''}` : 'Nothing ticked yet'}</span>
          <span className="spacer" />
          {sel.length > 0 && <button className="ghost sm" onClick={() => setSel([])}>Untick all</button>}
          <button className="secondary" onClick={onClose}>Close</button>
          <button className="danger" disabled={!sel.length} onClick={() => setAsk(true)}><Icon name="trash" size={13} /> Delete {sel.length || ''}</button>
        </> : <>
          <span><b>Delete {plural(sel.length, 'session')}{nRuns > sel.length ? ` (${plural(nRuns, 'result')})` : ''} for good?</b>{ticked.some(x => x.saved) ? ' The datasets saved from them are kept.' : ''}</span>
          <span className="spacer" />
          <button className="secondary" onClick={() => setAsk(false)} disabled={busy}>Cancel</button>
          <button className="danger" onClick={go} disabled={busy} autoFocus>{busy ? 'Deleting…' : 'Delete'}</button>
        </>}
      </footer>
    </section>
  )
}
