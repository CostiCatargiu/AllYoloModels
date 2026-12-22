import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../api'
import type { AutoCheck, AutoCheckItem, AutoCheckPic, AutoRun } from '../../types'
import { Icon } from '../ui'
import { Marks, n0, pct, plural } from './common'

/* Where the model is sure and the dataset's labels say otherwise: often a mistake in the labels (a forgotten object, a wrong
   class, a loose box). Server side: autometrics.label_check. "Not a mistake" is remembered in this browser. */

export const KINDS: Record<AutoCheckItem['kind'], { title: string; short: string; help: string }> = {
  missing: { title: 'Possibly missing labels', short: 'no label', help: 'The model is sure there is an object, and nothing is labelled there.' },
  class: { title: 'Possibly wrong class', short: 'other class', help: 'A labelled object that the model is sure is of another class.' },
  box: { title: 'Possibly loose boxes', short: 'loose box', help: 'The model finds the labelled object, but its box overlaps the label box only 30 to 50 %: the label box may be too big, too small or shifted.' },
}
const LABEL = '#a0a8b4'
const okKey = (rid: string) => `ay.autolabel.ok.${rid}`
const itemKey = (p: AutoCheckPic, it: AutoCheckItem) => `${p.i}|${it.kind}|${it.box.slice(2).map(v => v.toFixed(3)).join(',')}`

export function describe(it: AutoCheckItem, classes: string[]) {
  const name = classes[it.box[0]], c = pct(it.box[1])
  if (it.kind === 'missing') return <>No label here, the model sees <b>{name}</b> ({c})</>
  if (it.kind === 'class') return <>Labelled <b>{it.label}</b>, the model sees <b>{name}</b> ({c})</>
  return <>The <b>{name}</b> label box overlaps the model's box only {pct(it.overlap)} ({c})</>
}

export function Check({ rid, r, body, onLabel }: {
  rid: string; r: AutoRun; body: Record<string, number | null>; onLabel: (path: string, sug?: string, pic?: { split: string; name: string }) => void
}) {
  const [sure, setSure] = useState(0.5)
  const [kind, setKind] = useState('')
  const [d, setD] = useState<AutoCheck | null | undefined>(undefined)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [ok, setOk] = useState<Set<string>>(() => { try { return new Set(JSON.parse(localStorage.getItem(okKey(rid)) ?? '[]') as string[]) } catch { return new Set() } })
  const [hideOk, setHideOk] = useState(true)
  const [big, setBig] = useState<number | null>(null)
  const sid = useRef<{ ref: string; set: string; key: string } | null>(null)
  const seq = useRef(0)
  const dep = JSON.stringify(body)
  const load = useCallback(async (offset: number) => {
    const s = ++seq.current
    try {
      const x = await api.auto.check(rid, { thresholds: body, sure, kind, offset, limit: 24 })
      if (s !== seq.current) return
      setErr('')
      setD(o => (offset && o && x ? { ...x, items: [...o.items, ...x.items] } : x))
    } catch (e) { setErr((e as Error).message) }
  }, [rid, dep, sure, kind]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { const t = window.setTimeout(() => load(0), 250); return () => window.clearTimeout(t) }, [load])
  const remember = (keys: string[], on: boolean) => setOk(o => {
    const n = new Set(o)
    keys.forEach(k => (on ? n.add(k) : n.delete(k)))
    try { localStorage.setItem(okKey(rid), JSON.stringify([...n].slice(-3000))) } catch { /* private mode */ }
    return n
  })
  // the model's boxes go to the Manual label page as suggestions once; the same set serves every picture opened from here
  const fix = async (p: AutoCheckPic) => {
    setBusy(true)
    try {
      if (!sid.current || sid.current.key !== dep) {
        const s = await api.auto.suggest(r.id, { thresholds: body })
        sid.current = { ref: s.ref, set: s.set, key: dep }
      }
      const [split, ...rest] = p.i.split('/')
      onLabel(sid.current.ref, sid.current.set, { split, name: rest.join('/') })
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  const items = useMemo(() => (d?.items ?? []).map(p => ({ p, its: p.items.filter(it => !hideOk || !ok.has(itemKey(p, it))) })).filter(x => x.its.length), [d, ok, hideOk])
  if (d === null) return <section className="xc"><p className="hint">These pictures have no labels for the classes of this result, so there is nothing to check against. Name a class like one of the dataset’s classes{r.own.length ? ` (${r.own.slice(0, 8).join(', ')})` : ''} to use this.</p></section>
  const cnt = d?.counts
  const okHere = d ? d.items.reduce((a, p) => a + p.items.filter(it => ok.has(itemKey(p, it))).length, 0) : 0
  return (
    <section className="al-pics al-check">
      <p className="al-evalbanner"><Icon name="info" size={14} />
        <span>A zero-shot model never saw your labels, so where it is <b>sure</b> and they disagree, the labels are often wrong: a forgotten object, a wrong class, a careless box. It is a fast way to clean a dataset. Not every case is a mistake: the model is wrong too, sometimes. Checked: {d ? plural(d.checked, 'labelled picture') : '…'}, classes {d?.evaluated.join(', ') ?? '…'}.</span></p>
      <div className="al-kinds" role="radiogroup" aria-label="What to show">
        <button role="radio" aria-checked={kind === ''} className={kind === '' ? 'on' : ''} onClick={() => setKind('')}><b>{cnt ? n0(cnt.missing + cnt.class + cnt.box) : '…'}</b> All</button>
        {(Object.keys(KINDS) as AutoCheckItem['kind'][]).map(k => (
          <button key={k} role="radio" aria-checked={kind === k} className={kind === k ? 'on' : ''} onClick={() => setKind(k)} title={KINDS[k].help}><b>{cnt ? n0(cnt[k]) : '…'}</b> {KINDS[k].title}</button>
        ))}
      </div>
      <div className="md-filters">
        <label className="al-sure" title="Only boxes the model is at least this sure about (and above the class's slider)">Model at least
          <input type="range" min={0.3} max={0.95} step={0.05} value={sure} onChange={e => setSure(+e.target.value)} aria-label="How sure the model must be" />
          <output>{Math.round(sure * 100)}% sure</output></label>
        {okHere > 0 && <label className="ut-check"><input type="checkbox" checked={!hideOk} onChange={e => setHideOk(!e.target.checked)} /> Show the {okHere} marked “not a mistake”</label>}
        <span className="spacer" />{d && <span className="dim">{plural(d.total, 'picture')}</span>}
      </div>
      {err && <p className="error">{err}</p>}
      {d && !d.total && <p className="hint al-clean"><Icon name="check" size={14} /> Nothing found at this level: where the model is {Math.round(sure * 100)}% sure, it agrees with your labels.{sure > 0.35 ? ' Lower the level to see less sure cases.' : ''}</p>}
      <div className="al-cgrid">
        {items.map(({ p, its }, n) => {
          const W = Math.min(520, Math.max(290, Math.round(260 * Math.min(2, Math.max(0.6, p.w / p.h)))))
          return (
            <article key={p.i} className="al-ccard" style={{ width: W }}>
              <span className="md-thumb al-zoomable" style={{ aspectRatio: `${p.w / p.h}` }} onClick={() => setBig(n)} title="Open larger">
                <img loading="lazy" src={api.auto.image(rid, p.i, 900)} alt="" />
                <Marks boxes={p.labels.map((b, k) => ({ d: b, k }))} dashed color={LABEL} />
                <Marks boxes={its.map((it, k) => ({ d: it.box, k: 1000 + k }))} names={d!.classes} thick />
              </span>
              <span className="al-cfile dim" title={p.i}>{p.i.split('/').slice(1).join('/')}</span>
              <ul>{its.map(it => <li key={itemKey(p, it)} className={ok.has(itemKey(p, it)) ? 'ok' : ''}><span className={`al-ktag ${it.kind}`}>{KINDS[it.kind].short}</span><span>{describe(it, d!.classes)}</span></li>)}</ul>
              <footer>
                <span className="spacer" />
                <button className="ghost sm" onClick={() => remember(its.map(it => itemKey(p, it)), !its.every(it => ok.has(itemKey(p, it))))} title="Hide it here: the label is right">{its.every(it => ok.has(itemKey(p, it))) ? 'Undo' : 'Not a mistake'}</button>
                <button className="secondary sm" disabled={busy} onClick={() => fix(p)} title="Open this picture on the Manual label page, with the model's boxes as suggestions"><Icon name="tag" size={12} /> Fix</button>
              </footer>
            </article>
          )
        })}
      </div>
      {big != null && items[big] && <CheckBig rid={rid} x={items[big]} d={d!} onClose={() => setBig(null)}
        onPrev={big > 0 ? () => setBig(big - 1) : undefined} onNext={big < items.length - 1 ? () => setBig(big + 1) : undefined}
        onFix={() => fix(items[big].p)} busy={busy} />}
      {d && d.items.length < d.total && <div className="md-more"><button className="secondary" onClick={() => load(d.items.length)}>Show more ({n0(d.total - d.items.length)} left)</button></div>}
      <p className="md-hint al-legend"><span><i style={{ background: LABEL }} /> Your labels (dashed)</span><span>Thick: what the model is sure about</span></p>
    </section>
  )
}

/* One case large: the picture, the labels with their names, and what the model is sure about. */
function CheckBig({ rid, x, d, onClose, onPrev, onNext, onFix, busy }: {
  rid: string; x: { p: AutoCheckPic; its: AutoCheckItem[] }; d: AutoCheck; onClose: () => void; onPrev?: () => void; onNext?: () => void; onFix: () => void; busy: boolean
}) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); else if (e.key === 'ArrowLeft') onPrev?.(); else if (e.key === 'ArrowRight') onNext?.() }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose, onPrev, onNext])
  const { p, its } = x
  const ar = p.w / p.h
  return (
    <div className="modal-back md-viewer" role="dialog" aria-modal="true" aria-label={p.i} onClick={onClose}>
      <div className="md-vbox al-big" onClick={e => e.stopPropagation()}>
        <div className="md-vimg">
          <span className="md-vframe" style={{ aspectRatio: `${ar}`, width: `min(100cqw, ${ar.toFixed(4)} * 100cqh)` }}>
            <img src={api.auto.image(rid, p.i, 1920)} alt={p.i} />
            <Marks boxes={p.labels.map((b, k) => ({ d: b, k }))} names={d.label_names} dashed color={LABEL} />
            <Marks boxes={its.map((it, k) => ({ d: it.box, k: 1000 + k }))} names={d.classes} thick />
          </span>
          {onPrev && <button className="md-nav prev" onClick={onPrev} aria-label="Previous picture">‹</button>}
          {onNext && <button className="md-nav next" onClick={onNext} aria-label="Next picture">›</button>}
        </div>
        <footer>
          <span>{p.i.split('/').slice(1).join('/')}</span>
          <span className="dim al-bigwhat">{its.map((it, k) => <span key={k}>{describe(it, d.classes)}</span>)}</span>
          <span className="spacer" />
          <button className="secondary sm" disabled={busy} onClick={onFix}><Icon name="tag" size={12} /> Fix on the Manual label page</button>
          <button className="ghost sm" onClick={onClose}>Close</button>
        </footer>
      </div>
    </div>
  )
}
