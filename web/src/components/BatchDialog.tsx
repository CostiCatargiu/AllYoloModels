import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { Icon } from './ui'
import { FileBrowser } from './FileBrowser'
import { api } from '../api'

export interface PickItem { key: string; label: string; sub?: string }
export interface PickGroup { title: string; items: PickItem[] }
export interface Setup { id: number; l: string; p: string; t: string; m?: string; v?: string }
const base = (p: string) => p.split('/').pop() || p
const dirOf = (p: string) => { const a = p.split('/'); return a.length > 1 ? a[a.length - 2] : '' }

function Select({ label, value, onChange, groups, hint }: { label: string; value: string; onChange: (v: string) => void; groups: PickGroup[]; hint?: string }) {
  return (
    <label className="bd-field">
      <span>{label}</span>
      <select value={value} onChange={e => onChange(e.target.value)}>
        {groups.map(g => <optgroup key={g.title} label={g.title}>{g.items.map(i => <option key={i.key} value={i.key}>{i.label}</option>)}</optgroup>)}
      </select>
      {hint && <small>{hint}</small>}
    </label>
  )
}

export function BatchDialog(p: {
  luggage: PickGroup[]; persons: PickGroup[]; trackers: Record<string, string>
  setups: Setup[]; setSetups: (v: Setup[]) => void
  initial: { l: string; p: string; t: string; m: string }; video: string
  labelL: (k: string) => string; labelP: (k: string) => string
  canRun: boolean; onRun: () => void; onClose: () => void
}) {
  const [f, setF] = useState(p.initial)
  const [ls, setLs] = useState<string[]>(p.initial.l ? [p.initial.l] : [])
  const [ts, setTs] = useState<string[]>([p.initial.t])
  const [ms, setMs] = useState<string[]>([p.initial.m || 'paper'])
  const [q, setQ] = useState('')
  const flip = (a: string[], k: string) => (a.includes(k) ? a.filter(x => x !== k) : [...a, k])
  const [vids, setVids] = useState<string[]>([])
  const [pickV, setPickV] = useState<'file' | 'folder' | null>(null)
  const [vErr, setVErr] = useState('')
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && p.onClose()
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [p])
  const next = () => Math.max(0, ...p.setups.map(s => s.id)) + 1
  const vs = vids.length ? vids : ['']
  // every combination: video (outermost, so each clip's comparison is complete early) × model × tracker × algorithm
  const combos = vs.length * ls.length * ts.length * ms.length
  const add = () => {
    const out: Setup[] = []
    const id0 = next()
    for (const v of vs) for (const l of ls) for (const t of ts) for (const m of ms) out.push({ id: id0 + out.length, l, p: f.p, t, m, ...(v ? { v } : {}) })
    p.setSetups([...p.setups, ...out])
  }
  const allL = p.luggage.flatMap(g => g.items)
  const ql = q.trim().toLowerCase()
  const addVideo = (v: string) => setVids(a => (a.includes(v) ? a : [...a, v]))
  const addFolder = (dir: string) => api.fs(dir).then(l => {
    const found = l.entries.filter(e => e.type === 'video').map(e => `${l.path}/${e.name}`)
    if (!found.length) { setVErr(`No videos in ${base(dir)}.`); return }
    setVErr(''); setVids(a => [...a, ...found.filter(x => !a.includes(x))])
  }).catch(e => setVErr((e as Error).message))
  const del = (id: number) => p.setSetups(p.setups.filter(s => s.id !== id))
  const dup = (s: Setup) => p.setSetups(p.setups.flatMap(x => (x.id === s.id ? [x, { ...s, id: next() }] : [x])))
  const move = (i: number, d: number) => {
    const a = [...p.setups]; const j = i + d
    if (j < 0 || j >= a.length) return
    ;[a[i], a[j]] = [a[j], a[i]]; p.setSetups(a)
  }
  const edit = (s: Setup) => { setF({ l: s.l, p: s.p, t: s.t, m: s.m ?? 'paper' }); setLs([s.l]); setTs([s.t]); setMs([s.m ?? 'paper']); if (s.v) setVids([s.v]) }
  const n = p.setups.length
  return createPortal(
    <div className="modal" role="dialog" aria-modal="true" aria-label="Queue of runs" onMouseDown={e => e.target === e.currentTarget && p.onClose()}>
      <div className="sheet bd-sheet">
        <header>
          <div>
            <h2>Queue of runs</h2>
            <p className="bd-sub">Tick the videos, models, trackers and algorithms to compare: every combination is added as one run. The queue runs top to bottom, with the other settings (alarm time, confidences) from the main panel.</p>
          </div>
          <button className="ghost" onClick={p.onClose} aria-label="Close"><Icon name="x" size={16} /></button>
        </header>
        <div className="bd-body two">
          <section className="bd-col">
            <header><div><h3>Combinations</h3><p>Choose one or more of each.</p></div></header>
            <div className="bd-form">
              <div className="bd-field">
                <span>Videos <em className="bd-sel">{vids.length} selected</em></span>
                {vids.length > 0 ? (
                  <ul className="bd-vlist">
                    {vids.map(v => {
                      const twin = vids.some(x => x !== v && base(x) === base(v))
                      return (
                        <li key={v} title={v} className={twin ? 'twin' : ''}>
                          <Icon name="video" size={13} />
                          <b>{base(v)}</b>
                          <small>{twin ? `same name, in ${dirOf(v)}/` : `${dirOf(v)}/`}</small>
                          <button className="ghost sm" aria-label={`Remove ${base(v)}`} onClick={() => setVids(a => a.filter(x => x !== v))}><Icon name="x" size={12} /></button>
                        </li>
                      )
                    })}
                  </ul>
                ) : <small className="bd-none">No video chosen yet.</small>}
                <div className="bd-vbtn">
                  <button className="secondary sm" onClick={() => setPickV('file')}><Icon name="plus" size={12} /> Add a video…</button>
                  <button className="secondary sm" onClick={() => setPickV('folder')}><Icon name="folder" size={12} /> Add all videos of a folder…</button>
                  {p.video && !vids.includes(p.video) && <button className="link sm" onClick={() => addVideo(p.video)}>Add {base(p.video)} (from the main panel)</button>}
                  {vids.length > 1 && <button className="link sm" onClick={() => setVids([])}>Remove all</button>}
                </div>
                {vErr && <small className="error">{vErr}</small>}
              </div>
              <div className="bd-field">
                <span>Luggage models <em className="bd-sel">{ls.length} selected</em></span>
                {allL.length > 8 && <input className="bd-q" placeholder="Filter the models…" value={q} onChange={e => setQ(e.target.value)} />}
                <div className="bd-models">
                  {p.luggage.map(g => {
                    const items = g.items.filter(i => !ql || `${i.label} ${i.sub ?? ''}`.toLowerCase().includes(ql))
                    if (!items.length) return null
                    return (
                      <div key={g.title} className="bd-mg">
                        <b>{g.title}</b>
                        {items.map(i => (
                          <label key={i.key} className={ls.includes(i.key) ? 'on' : ''} title={i.sub}>
                            <input type="checkbox" checked={ls.includes(i.key)} onChange={() => setLs(a => flip(a, i.key))} />
                            <span>{i.label}</span>
                          </label>
                        ))}
                      </div>
                    )
                  })}
                </div>
              </div>
              <Select label="Person detector" value={f.p} onChange={v => setF({ ...f, p: v })} groups={p.persons} />
              <div className="bd-field">
                <span>Trackers <em className="bd-sel">{ts.length} selected</em></span>
                <div className="bd-chips">
                  {Object.entries(p.trackers).map(([k, v]) => (
                    <button key={k} aria-pressed={ts.includes(k)} className={ts.includes(k) ? 'on' : ''} onClick={() => setTs(a => flip(a, k))}>{ts.includes(k) && <Icon name="check" size={12} />}{v}</button>
                  ))}
                </div>
              </div>
              <div className="bd-field">
                <span>Algorithms <em className="bd-sel">{ms.length} selected</em></span>
                <div className="bd-chips">
                  {([['paper', 'Paper'], ['improved', 'Improved']] as const).map(([k, v]) => (
                    <button key={k} aria-pressed={ms.includes(k)} className={ms.includes(k) ? 'on' : ''} onClick={() => setMs(a => flip(a, k))}>{ms.includes(k) && <Icon name="check" size={12} />}{v}</button>
                  ))}
                </div>
              </div>
            </div>
            <div className="bd-add">
              <p className="bd-sum">
                <b>{vids.length}</b> video{vids.length === 1 ? '' : 's'} × <b>{ls.length}</b> model{ls.length === 1 ? '' : 's'} × <b>{ts.length}</b> tracker{ts.length === 1 ? '' : 's'} × <b>{ms.length}</b> algorithm{ms.length === 1 ? '' : 's'} = <b className="bd-tot">{vids.length ? combos : 0} runs</b>
              </p>
              {!vids.length ? <small>Add at least one video.</small> : !ls.length ? <small>Tick at least one luggage model.</small> : !ts.length ? <small>Tick at least one tracker.</small> : !ms.length ? <small>Tick at least one algorithm.</small> : combos > 150 ? <small>That is a lot of runs; at 2–3 minutes each it takes about {Math.round(combos * 2.5 / 60)} hours.</small> : null}
              <button className="primary" disabled={!vids.length || !ls.length || !ts.length || !ms.length} onClick={add}><Icon name="plus" size={14} /> Add {vids.length ? combos : ''} run{combos === 1 ? '' : 's'} to the queue</button>
            </div>
          </section>
          <section className="bd-col">
            <header><div><h3>Queue</h3><p>Runs one after the other, top to bottom.</p></div><span className="bd-count">{n}</span></header>
            <ol className="bd-queue">
              {p.setups.map((s, i) => (
                <li key={s.id}>
                  <span className="bd-n">{i + 1}</span>
                  <div className="bd-what">
                    <b>{s.v ? base(s.v) : 'Main-panel video'} · {p.trackers[s.t]} · {s.m === 'improved' ? 'Improved' : 'Paper'}</b>
                    <small>{p.labelL(s.l)} · People: {p.labelP(s.p)}</small>
                  </div>
                  <div className="bd-act">
                    <button className="ghost sm" title="Load into the form" onClick={() => edit(s)}>Edit</button>
                    <button className="ghost sm" title="Duplicate" onClick={() => dup(s)}>Copy</button>
                    <button className="ghost sm" title="Move up" disabled={i === 0} onClick={() => move(i, -1)}>↑</button>
                    <button className="ghost sm" title="Move down" disabled={i === n - 1} onClick={() => move(i, 1)}>↓</button>
                    <button className="ghost sm" title="Remove" onClick={() => del(s.id)}><Icon name="x" size={13} /></button>
                  </div>
                </li>
              ))}
              {!n && <li className="none">The queue is empty. Add a setup on the left.</li>}
            </ol>
            {n > 0 && (
              <div className="bd-bulk">
                <button className="link" onClick={() => p.setSetups([...p.setups, ...p.setups.filter(s => s.m !== 'improved').map((s, i) => ({ ...s, id: next() + i, m: 'improved' }))])}>Add an Improved copy of every Paper setup</button>
                <button className="link" onClick={() => p.setSetups([])}>Empty the queue</button>
              </div>
            )}
          </section>
        </div>
        <footer className="bd-foot">
          <span><b>{n}</b> run{n === 1 ? '' : 's'} in the queue</span>
          <button className="ghost" onClick={p.onClose}>Close</button>
          <button className="primary" disabled={!p.canRun || !n} onClick={p.onRun}><Icon name="play" size={14} /> Run {n || ''} in a row</button>
        </footer>
      </div>
      {pickV === 'file' && <FileBrowser title="Add a video" start={vids[vids.length - 1] || undefined} onPick={v => { addVideo(v); setPickV(null) }} onClose={() => setPickV(null)} />}
      {pickV === 'folder' && <FileBrowser title="Choose a folder of videos" folderOnly folderLabel="Add every video in this folder" start={vids[0] || undefined} onPick={d => { addFolder(d); setPickV(null) }} onClose={() => setPickV(null)} />}
    </div>, document.body)
}
