import { useEffect, useMemo, useState } from 'react'
import { api } from '../../api'
import type { WebCollection, WebItem, WebState } from '../../types'
import { Progress, useJob } from '../Job'
import { Icon } from '../ui'
import { ClassPicker, type Row } from './ClassPicker'
import { n0, plural } from './common'

/* Pictures from the web for a new dataset, through image services that give each picture's licence (allyolo/webimages.py).
   The result is a dataset of unlabelled pictures whose classes are the ones searched for: Auto-label labels it next. */

const KEY = 'ay.web'
interface Form { mode: 'new' | 'add'; name: string; add: string; rows: Row[]; count: number; sources: string[]; licence: string; max_side: number; min_side: number }
const EMPTY: Form = { mode: 'new', name: '', add: '', rows: [{ name: '', words: '' }], count: 100, sources: ['openverse', 'wikimedia'], licence: 'open', max_side: 1280, min_side: 256 }
const stored = (): Form => { try { return { ...EMPTY, ...JSON.parse(localStorage.getItem(KEY) ?? '{}') } } catch { return EMPTY } }
const keyOf = (s: string) => { try { return localStorage.getItem(`${KEY}.key.${s}`) ?? '' } catch { return '' } }
const queriesOf = (r: Row) => (r.words.trim() ? r.words.split(',').map(w => w.trim()).filter(Boolean) : [r.name.trim()])
const itemKey = (it: WebItem) => `${it.source}:${it.id}`

export function WebCollect({ onClose, onUse, inline, useLabel, onChanged }: {
  onClose?: () => void; onUse: (ref: string, rows: Row[]) => void; inline?: boolean; useLabel?: string; onChanged?: () => void
}) {
  const [st, setSt] = useState<WebState | null>(null)
  const [err, setErr] = useState('')
  const [f, setF] = useState<Form>(stored)
  const [keys, setKeys] = useState<Record<string, string>>(() => ({ pexels: keyOf('pexels') }))
  const [prev, setPrev] = useState<Record<string, { items: WebItem[]; error?: string; busy: boolean }>>({})
  const [out, setOut] = useState<Set<string>>(new Set())               // left out by a click in the preview
  const upd = (k: Partial<Form>) => setF(o => ({ ...o, ...k }))
  useEffect(() => { try { localStorage.setItem(KEY, JSON.stringify(f)) } catch { /* private mode */ } }, [f])
  const load = () => api.web.state().then(setSt).catch(e => setErr((e as Error).message))
  useEffect(() => { load() }, [])
  const job = useJob(() => { load(); onChanged?.() })
  useEffect(() => {
    // Escape in a field closes its suggestions, not the window (the form is kept either way)
    const k = (e: KeyboardEvent) => { if (!inline && onClose && e.key === 'Escape' && !(e.target as HTMLElement)?.closest?.('input, select, textarea')) onClose() }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose, inline])
  const setKey = (s: string, v: string) => { setKeys(o => ({ ...o, [s]: v })); try { localStorage.setItem(`${KEY}.key.${s}`, v) } catch { /* private mode */ } }

  const rows = f.rows.filter(r => r.name.trim())
  const target: WebCollection | undefined = f.mode === 'add' ? st?.collections.find(c => c.name === f.add) : undefined
  const name = f.mode === 'add' ? f.add : f.name.trim() || (rows[0] ? `web-${rows.map(r => r.name.trim()).join('-')}`.replace(/[^\w.-]+/g, '-').slice(0, 40) : '')
  const sources = f.sources.filter(s => st?.sources[s])
  const needKey = sources.filter(s => st?.sources[s].key && !keys[s]?.trim())
  const missing = !rows.length ? 'Name at least one class.' : !sources.length ? 'Choose at least one source.' : needKey.length ? `${st?.sources[needKey[0]].title} needs its API key.` : f.mode === 'add' && !target ? 'Choose the dataset to add to.' : !name ? 'Give the dataset a name.' : ''
  const running = job.busy || job.info?.state === 'running'
  const res = job.info && job.info.state !== 'running' ? (job.info.result as { ref?: string; name?: string } | null) : null
  const existing = !!st?.collections.some(c => c.name === name) && f.mode === 'new'
  // adding to a web dataset: start from its classes when none are named yet
  useEffect(() => {
    if (f.mode === 'add' && target && !f.rows.some(r => r.name.trim())) upd({ rows: target.classes.map(c => ({ name: c, words: '' })) })
  }, [f.mode, target?.name]) // eslint-disable-line react-hooks/exhaustive-deps

  // the first page of each class's first search, per source, to see whether the words find the right things
  const preview = () => {
    setPrev({})
    for (const r of rows) for (const s of sources) {
      const k = `${r.name.trim()}|${s}`
      setPrev(o => ({ ...o, [k]: { items: [], busy: true } }))
      api.web.search({ source: s, q: queriesOf(r)[0], licence: f.licence, key: keys[s] || undefined })
        .then(x => setPrev(o => ({ ...o, [k]: { items: x.items.slice(0, 18), busy: false } })))
        .catch(e => setPrev(o => ({ ...o, [k]: { items: [], busy: false, error: (e as Error).message } })))
    }
  }
  const go = () => {
    job.clear()
    job.start({ kind: 'webimages', name, count: f.count, sources, licence: f.licence, max_side: f.max_side, min_side: f.min_side, exclude: [...out],
      classes: rows.map(r => ({ name: r.name.trim(), queries: queriesOf(r) })), keys: Object.fromEntries(sources.filter(s => st?.sources[s].key).map(s => [s, keys[s]])) })
  }
  const shown = useMemo(() => Object.entries(prev), [prev])
  const total = rows.length * f.count

  const content = (
      <>
        {err && <p className="error">{err}</p>}
        <div className="wc-body">
          <div className="wc-form">
            <section className="wc-sec">
              <h3><span className="al-num">1</span> What to look for</h3>
              <ClassPicker rows={f.rows} onChange={r => upd({ rows: r })} datasetClasses={target?.classes ?? []} wordsTitle="Search words" />
              <p className="hint">The class is the label the pictures get; each search word is searched on its own (“trolley bag, rolling suitcase”). Several words find more, and more varied, pictures.</p>
              <label className="al-n">Pictures per class
                <select value={f.count} onChange={e => upd({ count: +e.target.value })}>{[25, 50, 100, 200, 300, 500, 1000].map(v => <option key={v} value={v}>{v}</option>)}</select>
              </label>
            </section>
            <section className="wc-sec">
              <h3><span className="al-num">2</span> Where from</h3>
              <div className="wc-srcs">
                {st && Object.entries(st.sources).map(([id, s]) => {
                  const on = f.sources.includes(id)
                  return (
                    <div key={id} className={`wc-src${on ? ' on' : ''}`}>
                      <label><input type="checkbox" checked={on} onChange={() => upd({ sources: on ? f.sources.filter(x => x !== id) : [...f.sources, id] })} />
                        <b>{s.title}</b>{!s.key && <span className="al-ptag ok">no key</span>}</label>
                      <small>{s.note} <a href={s.terms} target="_blank" rel="noreferrer">Terms</a></small>
                      {s.key && on && (
                        <div className="wc-key">
                          <input type="password" value={keys[id] ?? ''} placeholder="API key" autoComplete="off" aria-label={`${s.title} API key`} onChange={e => setKey(id, e.target.value)} />
                          {s.signup && <a href={s.signup} target="_blank" rel="noreferrer">Get a free key</a>}
                          <small className="dim">Kept in this browser only, and passed to the download without being written to disk.</small>
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
              <div className="al-opts">
                <div className="xf wc-wide"><label htmlFor="wc-lic">Licence</label>
                  <select id="wc-lic" value={f.licence} onChange={e => upd({ licence: e.target.value })}>{st && Object.entries(st.licences).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></div>
                <div className="xf"><label htmlFor="wc-max">Longest side</label>
                  <select id="wc-max" value={f.max_side} onChange={e => upd({ max_side: +e.target.value })}>{[640, 1024, 1280, 1920, 0].map(v => <option key={v} value={v}>{v ? `${v} px` : 'as published'}</option>)}</select></div>
                <div className="xf"><label htmlFor="wc-min">Skip smaller than</label>
                  <select id="wc-min" value={f.min_side} onChange={e => upd({ min_side: +e.target.value })}>{[128, 256, 400, 640].map(v => <option key={v} value={v}>{v} px</option>)}</select></div>
              </div>
            </section>
            <section className="wc-sec">
              <h3><span className="al-num">3</span> Into</h3>
              <div className="seg al-mode" role="radiogroup" aria-label="A new dataset or add to one">
                <button type="button" role="radio" aria-checked={f.mode === 'new'} className={f.mode === 'new' ? 'on' : ''} onClick={() => upd({ mode: 'new' })}>A new dataset</button>
                <button type="button" role="radio" aria-checked={f.mode === 'add'} className={f.mode === 'add' ? 'on' : ''} disabled={!st?.collections.length} onClick={() => upd({ mode: 'add', add: f.add || st?.collections[0]?.name || '' })}>Add to one{st?.collections.length ? ` (${st.collections.length})` : ''}</button>
              </div>
              {f.mode === 'new' ? (
                <div className="xf"><label htmlFor="wc-name">Name</label><input id="wc-name" value={f.name} placeholder={name || 'web-dogs'} spellCheck={false} onChange={e => upd({ name: e.target.value })} />
                  {existing && <small className="dim">A web dataset with this name exists: the new pictures are added to it.</small>}</div>
              ) : (
                <div className="xf"><label htmlFor="wc-add">Dataset</label>
                  <select id="wc-add" value={f.add} onChange={e => upd({ add: e.target.value })}>{st?.collections.map(c => <option key={c.name} value={c.name}>{c.name} · {plural(c.total, 'picture')} · {c.classes.join(', ')}</option>)}</select>
                  {target && <small className="dim">Pictures it has are not downloaded again; new classes are added to its list.</small>}</div>
              )}
            </section>
          </div>

          <div className="wc-side">
            <section className="wc-sec">
              <h3>Preview <span className="dim">the first results of each class</span></h3>
              <div className="al-go">
                <button className="secondary" disabled={!rows.length || !sources.length || !!needKey.length} onClick={preview}><Icon name="eye" size={14} /> Look at the first results</button>
                {out.size > 0 && <button className="ghost sm" onClick={() => setOut(new Set())}>Take back the {out.size} left out</button>}
              </div>
              {!shown.length && <p className="hint">See whether the search words find the right things before downloading. Click a picture to leave it out.</p>}
              {shown.map(([k, v]) => {
                const [cls, src] = k.split('|')
                return (
                  <div key={k} className="wc-strip">
                    <div className="wc-shead"><b>{cls}</b> <span className="dim">{st?.sources[src]?.title} · “{queriesOf(rows.find(r => r.name.trim() === cls) ?? { name: cls, words: '' })[0]}”{!v.busy && !v.error ? ` · ${v.items.length ? `first ${v.items.length}` : 'nothing found'}` : ''}</span></div>
                    {v.busy && <p className="hint">Searching…</p>}
                    {v.error && <p className="error">{v.error}</p>}
                    <div className="wc-thumbs">
                      {v.items.map(it => {
                        const off = out.has(itemKey(it))
                        return (
                          <button key={itemKey(it)} className={`wc-thumb${off ? ' off' : ''}`} onClick={() => setOut(o => { const n = new Set(o); if (off) n.delete(itemKey(it)); else n.add(itemKey(it)); return n })}
                            title={`${it.title || 'untitled'} · ${it.creator || 'unknown author'} · ${it.licence}${off ? ' · left out' : ''}`} aria-pressed={off}>
                            <img loading="lazy" src={it.thumb} alt={it.title} referrerPolicy="no-referrer" />
                            <span className="wc-lic">{it.licence}</span>
                            {off && <span className="wc-x"><Icon name="x" size={16} /></span>}
                          </button>
                        )
                      })}
                    </div>
                  </div>
                )
              })}
            </section>
          </div>
        </div>
        <footer className="wc-foot">
          <p className="hint">Every picture keeps its licence: <b>credits.csv</b> and <b>CREDITS.md</b> in the dataset list title, author, licence and link, for citing or publishing it. Copies and pictures under {f.min_side} px are skipped.</p>
          {job.err && <p className="error">{job.err}</p>}
          <Progress job={job} title="Downloading" />
          {res?.name && job.info?.state !== 'running' && (() => {
            const c = st?.collections.find(x => x.name === res.name)
            if (!c) return null
            const l = c.last, short = Object.entries(l?.short ?? {})
            return (
              <div className="wc-done">
                <p className="al-good"><Icon name="check" size={12} /> {c.name} has {plural(c.total, 'picture')}: {Object.entries(c.pictures).map(([k, v]) => `${k} ${n0(v)}`).join(', ')}.
                  {l?.kept ? ` This run added ${Object.entries(l.kept).map(([k, v]) => `${k} ${n0(v)}${l.count ? ` of ${n0(l.count)}` : ''}`).join(', ')}.` : ''}</p>
                {short.length > 0 && (
                  <div className="notice">
                    {short.map(([k, v]) => <p key={k}><b>{k}</b>: fewer than asked, because {v}.</p>)}
                    <p>To get more: download again later into the same dataset (what it has is skipped), add more search words, or add Pexels with a free key.</p>
                  </div>
                )}
              </div>
            )
          })()}
          <div className="al-go">
            {res?.ref && job.info?.state !== 'running' && (
              <button className="primary" onClick={() => onUse(res.ref!, rows.map(r => ({ name: r.name.trim(), words: r.words.trim() })))}><Icon name="next" size={14} /> {useLabel ?? 'Use these pictures in step 1'}</button>
            )}
            <span className="spacer" />
            {missing && <span className="hint">{missing}</span>}
            <button className={res?.ref ? 'secondary' : 'primary'} disabled={!!missing || running} onClick={go}><Icon name="download" size={14} /> {f.mode === 'add' || existing ? 'Add' : 'Download'} up to {n0(total)} pictures</button>
          </div>
        </footer>
      </>
  )
  if (inline) return <div className="wc-box wc-inline">{content}</div>
  return (
    <div className="modal-back md-viewer" role="dialog" aria-modal="true" aria-label="Pictures from the web" onClick={onClose}>
      <div className="wc-box" onClick={e => e.stopPropagation()}>
        <header className="wc-head">
          <div><h2>Pictures from the web</h2><p className="dim">A new dataset of openly licensed pictures, found by what you look for. Auto-label then labels them.</p></div>
          <button className="ghost sm" onClick={onClose} aria-label="Close"><Icon name="x" size={14} /></button>
        </header>
        {content}
      </div>
    </div>
  )
}
