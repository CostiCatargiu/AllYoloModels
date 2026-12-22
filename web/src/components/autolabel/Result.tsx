import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../api'
import { Check } from './Check'
import { Tips, type TryPatch } from './Tips'
import type { AutoPic, AutoRun, AutoSaved, AutoStats } from '../../types'
import { Icon } from '../ui'
import { classColor, Kpi, Marks, n0, pct, plural, secs } from './common'

type Tab = 'overview' | 'pictures' | 'check' | 'save'

/* One finished result: the numbers, the pictures, and saving the labels. The sliders stay the same across the tabs. */
export function Result({ rid, carry, busy, onAll, onSaved, onTrain, onLabel, onReuse, onDelete, onCompareWith, onTry }: {
  rid: string; carry: Record<string, number | null>; busy: boolean; onAll: (request: Record<string, unknown>) => void; onSaved: () => void; onTrain: () => void
  onLabel: (path: string, sug?: string, pic?: { split: string; name: string }) => void; onReuse: (r: AutoRun) => void; onDelete: () => void; onCompareWith?: () => void
  onTry?: (r: AutoRun, p: TryPatch) => void
}) {
  const [r, setR] = useState<AutoRun | null>(null)
  const [err, setErr] = useState('')
  const [thr, setThr] = useState<(number | null)[]>([])             // null: the class is switched off
  const [tab, setTab] = useState<Tab>('overview')
  const [s, setS] = useState<AutoStats | null>(null)
  useEffect(() => {
    api.auto.run(rid).then(x => { setR(x); setThr(x.classes.map(c => { const v = carry[c.name]; return v === undefined ? x.start : v === null ? null : Math.max(v, x.floor) })) }).catch(e => setErr((e as Error).message))
  }, [rid]) // eslint-disable-line react-hooks/exhaustive-deps
  const set = (i: number, v: number | null) => { if (r) carry[r.classes[i].name] = v; setThr(t => t.map((x, k) => (k === i ? v : x))) }
  const body = useMemo(() => Object.fromEntries(thr.map((v, i) => [i, v])), [thr])
  const key = JSON.stringify(body)
  useEffect(() => {
    if (!thr.length) return
    let off = false
    const t = window.setTimeout(() => api.auto.stats(rid, body).then(x => { if (!off) setS(x) }).catch(e => { if (!off) setErr((e as Error).message) }), 180)
    return () => { off = true; window.clearTimeout(t) }
  }, [rid, key]) // eslint-disable-line react-hooks/exhaustive-deps
  // how often the model, where sure, disagrees with the labels: for the tab's name and a tip
  const [found, setFound] = useState<number | null>(null)
  const evald = !!s?.eval
  useEffect(() => {
    if (!evald) { setFound(null); return }
    let off = false
    const t = window.setTimeout(() => api.auto.check(rid, { thresholds: body, sure: 0.5, limit: 1 }).then(x => { if (!off) setFound(x ? x.counts.missing + x.counts.class + x.counts.box : null) }).catch(() => undefined), 400)
    return () => { off = true; window.clearTimeout(t) }
  }, [rid, key, evald]) // eslint-disable-line react-hooks/exhaustive-deps
  if (err && !r) return <p className="error">{err}</p>
  if (!r || !thr.length) return <p className="hint">Opening the result…</p>
  const at = (i: number) => (thr[i] == null ? 0 : r.hist[i].slice(Math.round(thr[i]! * 100)).reduce((a, b) => a + b, 0))
  const total = r.classes.reduce((a, _, i) => a + at(i), 0)
  const t = r.timing ?? {}
  return (
    <>
      <section className="xc al-rhead">
        <div className="al-rtitle">
          <h2>{r.title} <span className="dim">on {r.name}</span></h2>
          <p className="dim">{r.created} · {plural(r.done, 'picture')}{r.trial ? ` of ${n0(r.total)} (trial)` : ''}{t.device ? ` · ${t.device}` : ''}{t.run_s ? ` · ${secs(t.run_s)}` : ''}{r.slice ? ` · tiles of ${r.slice} px` : ''}</p>
        </div>
        <div className="al-ractions">
          {onCompareWith && <button className="ghost sm" onClick={onCompareWith} title="Put this result next to other results on the same pictures"><Icon name="compare" size={12} /> Compare with…</button>}
          {!r.combined && <button className="ghost sm" onClick={() => onReuse(r)} title="Put the pictures, classes and model of this result back in the form"><Icon name="undo" size={12} /> Use these settings</button>}
          <button className="ghost sm" onClick={onDelete} title="Delete this result (datasets saved from it are kept)" aria-label="Delete this result"><Icon name="trash" size={13} /></button>
        </div>
      </section>
      {r.combined && <p className="al-evalbanner"><Icon name="info" size={14} /><span>Made from {r.combined.titles.join(', ')}: a box is kept when {r.combined.votes === r.combined.titles.length ? 'all of them' : `${r.combined.votes} of the ${r.combined.titles.length}`} found it, at confidences {r.combined.thresholds.map(t => `${Math.round(t * 100)}%`).join(', ')}. Its confidence grows with the agreement.</span></p>}
      {r.status === 'partial' && <p className="notice">This run stopped early: {n0(r.done)} of {n0(r.images)} pictures.{r.error ? ` ${r.error}` : ''}</p>}
      {r.trial && (
        <section className="xc al-next">
          <div><b>A trial on {r.done} of {n0(r.total)} pictures.</b><p className="hint">Does it look right on the Pictures tab? Then label the rest with the same words and model. The sliders stay where you put them.{s?.per_image_s ? ` The rest takes about ${secs(s.per_image_s * (r.total - r.done))}${t.device ? ` on ${t.device}` : ''}.` : ''}</p></div>
          <button className="primary" disabled={busy} onClick={() => onAll(r.request)}><Icon name="play" size={14} /> Label all {n0(r.total)}</button>
        </section>
      )}
      <nav className="md-sub al-tabs" role="tablist">
        {([['overview', 'Overview'], ['pictures', 'Pictures'], ...(evald ? [['check', `Check your labels${found ? ` (${n0(found)})` : ''}`]] : []), ['save', r.trial ? 'Save (after the full run)' : 'Save the labels']] as [Tab, string][]).map(([k, x]) => (
          <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{x}</button>
        ))}
      </nav>
      {tab === 'overview' && s && <Tips r={r} s={s} thr={thr} set={set} onTry={onTry && !r.combined ? p => onTry(r, p) : undefined} onCheck={evald ? () => setTab('check') : undefined} found={found}
        onAll={r.trial ? () => onAll(r.request) : undefined} busy={busy} />}
      {tab === 'overview' && <Overview r={r} s={s} thr={thr} set={set} at={at} />}
      {tab === 'check' && <Check rid={rid} r={r} body={body} onLabel={onLabel} />}
      {tab === 'pictures' && <Pictures rid={rid} r={r} thr={thr} body={body} />}
      {tab === 'save' && (r.trial
        ? <section className="xc"><p className="hint">Saving is for a full run. Use <b>Label all {n0(r.total)}</b> above first.</p></section>
        : <Save r={r} thr={body} total={total} onSaved={onSaved} onTrain={onTrain} onLabel={onLabel} />)}
    </>
  )
}

/* ================================================================== the numbers */
function Overview({ r, s, thr, set, at }: { r: AutoRun; s: AutoStats | null; thr: (number | null)[]; set: (i: number, v: number | null) => void; at: (i: number) => number }) {
  const ev = s?.eval
  const sug = s ? s.classes.flatMap((c, i) => (c.eval?.best && thr[i] != null ? [[i, Math.max(r.floor, c.eval.best.t)] as [number, number]] : [])) : []
  const tot = s ? s.classes.reduce((a, c) => ({ small: a.small + c.small, medium: a.medium + c.medium, large: a.large + c.large }), { small: 0, medium: 0, large: 0 }) : null
  return (
    <div className="al-ov">
      <dl className="al-kpis">
        <Kpi label="Objects found" value={s ? n0(s.objects) : '…'} sub={s ? `${s.per_picture.toFixed(1)} per picture` : undefined} />
        <Kpi label="Pictures with objects" value={s ? pct(s.with_objects / Math.max(1, s.pictures)) : '…'} sub={s ? `${n0(s.with_objects)} of ${n0(s.pictures)}; ${n0(s.pictures - s.with_objects)} empty` : undefined} />
        <Kpi label="Worth a look" value={s ? n0(s.review) : '…'} sub="boxes just above their threshold" tone={s && s.objects && s.review / s.objects > 0.3 ? 'warn' : undefined} />
        <Kpi label="Speed" value={s?.per_image_s != null ? secs(s.per_image_s) : '–'} sub={s?.per_image_s ? `per picture · ${(1 / s.per_image_s).toFixed(1)} pictures/s` : 'not measured for this run'} />
        {ev && <Kpi label="mAP50" value={pct(ev.total.map50, 1)} sub={`against your labels, ${n0(ev.pictures)} pictures`} tone="ok" />}
        {ev && <Kpi label="Precision · Recall" value={<>{pct(ev.total.p)} <span className="dim">·</span> {pct(ev.total.r)}</>} sub={`F1 ${pct(ev.total.f1)} at your thresholds`} />}
      </dl>
      {s && !ev && r.own.length > 0 && <p className="hint al-evalnote">No accuracy here: {r.scope === 'unlabeled' ? 'only pictures without labels were used' : <>none of these classes has the same name as a class of the dataset ({r.own.slice(0, 6).join(', ')}{r.own.length > 6 ? ', …' : ''}). Name a class like the dataset does to see precision, recall and mAP50</>}.</p>}

      <section className="md-card">
        <header><h3>Confidence per class</h3><span className="md-hint">Bars: how many boxes the model gave each confidence. Coloured: the ones kept.{sug.length > 0 && ' Suggested: the confidence with the best F1 against your labels.'}</span>
          {sug.length > 0 && <><span className="spacer" /><button className="secondary sm" onClick={() => sug.forEach(([i, v]) => set(i, v))} title="Move every slider of a labelled class to its best F1 (fewest mistakes overall)"><Icon name="spark" size={12} /> Use the suggestions</button></>}
        </header>
        <div className={`al-thr${sug.length ? ' sug' : ''}`}>
          {r.classes.map((c, i) => (
            <div key={c.name} className={thr[i] == null ? 'off' : ''}>
              <label title={thr[i] == null ? 'Switch this class on' : 'Leave this class out'}><input type="checkbox" checked={thr[i] != null} onChange={e => set(i, e.target.checked ? r.start : null)} /><i style={{ background: classColor(i) }} /><b>{c.name}</b></label>
              <div className="al-hslider">
                <Histo h={r.hist[i]} floor={r.floor} thr={thr[i]} color={classColor(i)} />
                <input type="range" min={r.floor} max={0.95} step={0.01} value={thr[i] ?? r.start} disabled={thr[i] == null} aria-label={`Confidence for ${c.name}`} onChange={e => set(i, +e.target.value)} />
              </div>
              <output>{thr[i] == null ? 'off' : `${Math.round(thr[i]! * 100)}%`}</output>
              <span title="boxes kept">{n0(at(i))}</span>
              {sug.length > 0 && (() => {
                const b = s?.classes[i]?.eval?.best
                if (!b) return <small className="dim al-nosug">–</small>
                const here = thr[i] != null && Math.abs(thr[i]! - b.t) < 0.005
                return <button className={`al-sug${here ? ' on' : ''}`} disabled={here} title={`At ${Math.round(b.t * 100)}%: precision ${pct(b.p)}, recall ${pct(b.r)}, F1 ${pct(b.f1)}`} onClick={() => set(i, b.t)}>{here ? 'best' : `best ${Math.round(b.t * 100)}%`}</button>
              })()}
            </div>
          ))}
        </div>
      </section>

      {s && (
        <section className="md-card">
          <header><h3>Per class</h3>{ev && <span className="md-hint">Checked against the dataset’s own labels (IoU 0.5). AP50 does not depend on the sliders; precision and recall do.</span>}</header>
          <div className="di-scroll">
            <table className="md-table al-ctable">
              <thead><tr>
                <th>Class</th><th className="num">Objects</th><th className="num">Pictures</th><th className="num" title="Average confidence of the boxes kept">Avg conf.</th>
                <th className="num" title="Side of the middle box, in pixels of the picture">Typical size</th><th className="num" title="Under 32 px">Small</th><th className="num" title="Boxes within 10 points above the threshold">To look at</th>
                {ev && <><th className="num" title="Objects in the dataset’s labels">Labelled</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1</th><th className="num">AP50</th></>}
              </tr></thead>
              <tbody>{r.classes.map((c, i) => {
                const k = s.classes[i], e = k.eval
                return (
                  <tr key={c.name} className={thr[i] == null ? 'none' : ''}>
                    <td><i className="al-dot" style={{ background: classColor(i) }} />{c.name}</td>
                    <td className="num"><b>{n0(k.objects)}</b></td><td className="num">{n0(k.pictures)}</td><td className="num">{pct(k.mean_conf)}</td>
                    <td className="num">{k.median_side == null ? '–' : `${Math.round(k.median_side)} px`}</td><td className="num">{k.objects ? pct(k.small / k.objects) : '–'}</td><td className="num">{n0(k.review)}</td>
                    {ev && (e ? <><td className="num">{n0(e.gt)}</td><td className="num">{pct(e.p)}</td><td className="num">{pct(e.r)}</td><td className="num"><b>{pct(e.f1)}</b></td><td className="num">{pct(e.ap50, 1)}</td></>
                      : <td className="num dim" colSpan={5}>not among the dataset’s classes</td>)}
                  </tr>
                )
              })}</tbody>
            </table>
          </div>
        </section>
      )}

      {s && tot && (
        <div className="al-two">
          <section className="md-card">
            <header><h3>Objects per picture</h3></header>
            <Columns values={s.distribution} labels={['0', '1', '2', '3', '4', '5', '6+']} unit="pictures" />
          </section>
          <section className="md-card">
            <header><h3>Object sizes</h3><span className="md-hint">Side of the box in the picture</span></header>
            <Columns values={[tot.small, tot.medium, tot.large]} labels={['small, < 32 px', 'medium', 'large, ≥ 96 px']} unit="objects" />
          </section>
        </div>
      )}
    </div>
  )
}

/** The confidences of one class (one bin per 2 points), with the kept part in its colour. */
function Histo({ h, floor, thr, color }: { h: number[]; floor: number; thr: number | null; color: string }) {
  const lo = Math.round(floor * 100), hi = 96
  const bins: number[] = []
  for (let v = lo; v < hi; v += 2) bins.push((h[v] ?? 0) + (h[v + 1] ?? 0) + (v + 2 >= hi ? h.slice(hi).reduce((a, b) => a + b, 0) : 0))
  const max = Math.max(1, ...bins)
  const W = bins.length
  return (
    <svg className="al-histo" viewBox={`0 0 ${W} 20`} preserveAspectRatio="none" aria-hidden="true">
      {bins.map((b, k) => b > 0 && <rect key={k} x={k + 0.12} y={20 - (20 * Math.sqrt(b)) / Math.sqrt(max)} width={0.76} height={(20 * Math.sqrt(b)) / Math.sqrt(max)}
        style={{ fill: thr != null && (lo + 2 * k) / 100 >= thr - 1e-6 ? color : 'var(--track)' }} />)}
    </svg>
  )
}

function Columns({ values, labels, unit }: { values: number[]; labels: string[]; unit: string }) {
  const max = Math.max(1, ...values), sum = values.reduce((a, b) => a + b, 0) || 1
  return (
    <div className="al-cols" style={{ gridTemplateColumns: `repeat(${values.length}, 1fr)` }}>
      {values.map((v, i) => (
        <div key={i} title={`${n0(v)} ${unit} (${pct(v / sum)})`}>
          <span className="v">{n0(v)}</span>
          <span className="b"><i style={{ height: `${v ? Math.max(3, (100 * v) / max) : 0}%` }} /></span>
          <span className="l">{labels[i]}</span>
        </div>
      ))}
    </div>
  )
}

/* ================================================================== the pictures */
function Pictures({ rid, r, thr, body }: { rid: string; r: AutoRun; thr: (number | null)[]; body: Record<string, number | null> }) {
  const [cls, setCls] = useState('')
  const [sort, setSort] = useState('unsure')
  const [pics, setPics] = useState<{ total: number; items: AutoPic[] } | null>(null)
  const [open, setOpen] = useState<number | null>(null)
  const [err, setErr] = useState('')
  const seq = useRef(0)
  const dep = cls || sort !== 'name' ? JSON.stringify(body) : ''
  const more = useCallback(async (offset: number) => {
    const s = ++seq.current
    try {
      const p = await api.auto.pictures(rid, { thresholds: body, cls, sort, offset, limit: 40 })
      if (s === seq.current) setPics(o => (offset && o ? { total: p.total, items: [...o.items, ...p.items] } : p))
    } catch (e) { setErr((e as Error).message) }
  }, [rid, dep, cls, sort]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { const t = window.setTimeout(() => more(0), dep ? 250 : 0); return () => window.clearTimeout(t) }, [more, dep])
  const shown = (p: AutoPic) => p.d.map((d, k) => ({ d, k })).filter(({ d }) => thr[d[0]] != null && d[1] >= thr[d[0]]! && (cls === '' || cls === 'none' || d[0] === +cls))
  return (
    <section className="al-pics">
      <div className="md-filters">
        <label>Show<select value={cls} onChange={e => setCls(e.target.value)}><option value="">All pictures</option>{r.classes.map((c, i) => <option key={c.name} value={i}>With {c.name}</option>)}<option value="none">Where nothing was found</option></select></label>
        <label>Order<select value={sort} onChange={e => setSort(e.target.value)}><option value="unsure">Least sure first</option><option value="many">Most objects first</option><option value="name">By name</option></select></label>
        <span className="spacer" />{pics && <span className="dim">{plural(pics.total, 'picture')}</span>}
      </div>
      {err && <p className="error">{err}</p>}
      <div className="md-grid">
        {pics?.items.map((p, i) => {
          const W = Math.round(190 * Math.min(2.4, Math.max(0.5, p.w / p.h)))
          return (
            <button key={p.i} className="md-pic" style={{ width: W }} onClick={() => setOpen(i)} aria-label={`Open ${p.i}`}>
              <span className="md-thumb" style={{ height: 190 }}><img loading="lazy" src={api.auto.image(rid, p.i, 640)} alt="" /><Marks boxes={shown(p)} outlines={p.s} /></span>
              <span className="md-cap"><span className="md-cname" title={p.i}>{p.i.split('/').slice(1).join('/')}</span><span className="md-cn">{shown(p).length}</span></span>
            </button>
          )
        })}
      </div>
      {pics && pics.items.length < pics.total && <div className="md-more"><button className="secondary" onClick={() => more(pics.items.length)}>Show more ({n0(pics.total - pics.items.length)} left)</button></div>}
      {open != null && pics?.items[open] && <Big src={api.auto.image(rid, pics.items[open].i, 1920)} p={pics.items[open]} on={shown(pics.items[open])} names={r.classes.map(c => c.name)} onClose={() => setOpen(null)}
        onPrev={open > 0 ? () => setOpen(open - 1) : undefined} onNext={open < pics.items.length - 1 ? () => setOpen(open + 1) : undefined} />}
    </section>
  )
}

export function Big({ src, p, on, names, onClose, onPrev, onNext }: { src: string; p: AutoPic; on: { d: number[]; k: number }[]; names: string[]; onClose: () => void; onPrev?: () => void; onNext?: () => void }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); else if (e.key === 'ArrowLeft') onPrev?.(); else if (e.key === 'ArrowRight') onNext?.() }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose, onPrev, onNext])
  const ar = p.w / p.h
  return (
    <div className="modal-back md-viewer" role="dialog" aria-modal="true" aria-label={p.i} onClick={onClose}>
      <div className="md-vbox al-big" onClick={e => e.stopPropagation()}>
        <div className="md-vimg">
          <span className="md-vframe" style={{ aspectRatio: `${ar}`, width: `min(100cqw, ${ar.toFixed(4)} * 100cqh)` }}><img src={src} alt={p.i} /><Marks boxes={on} outlines={p.s} names={names} /></span>
          {onPrev && <button className="md-nav prev" onClick={onPrev} aria-label="Previous picture">‹</button>}
          {onNext && <button className="md-nav next" onClick={onNext} aria-label="Next picture">›</button>}
        </div>
        <footer><span>{p.i.split('/').slice(1).join('/')}</span><span className="dim">{p.w} × {p.h} px · {plural(on.length, 'object')}</span><span className="spacer" /><button className="ghost sm" onClick={onClose}>Close</button></footer>
      </div>
    </div>
  )
}

/* ================================================================== saving */
function Save({ r, thr, total, onSaved, onTrain, onLabel }: { r: AutoRun; thr: Record<string, number | null>; total: number; onSaved: () => void; onTrain: () => void; onLabel: (path: string, sug?: string, pic?: { split: string; name: string }) => void }) {
  const [name, setName] = useState(`${r.name}-auto`.replace(/[^\w.-]+/g, '-'))
  const [val, setVal] = useState(20)
  const [empty, setEmpty] = useState(true)
  const [outlines, setOutlines] = useState(r.masks)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [done, setDone] = useState<AutoSaved | null>(null)
  const oneSplit = r.splits.length < 2 || !!r.split
  const go = async (fn: () => Promise<void>) => { setBusy(true); setErr(''); try { await fn() } catch (e) { setErr((e as Error).message) } finally { setBusy(false) } }
  return (
    <div className="al-savegrid">
      <section className="xc">
        <header><h2>As a new dataset</h2></header>
        <p className="hint">For training. Written to datasets/exports/{name || '…'} with its own data.yaml; the pictures are hard-linked (no extra space) and the originals are not changed.</p>
        <div className="al-save">
          <div className="xf"><label htmlFor="al-name">Name</label><input id="al-name" value={name} spellCheck={false} onChange={e => setName(e.target.value.replace(/[^\w.-]+/g, '-'))} /></div>
          {oneSplit && <div className="xf"><label htmlFor="al-val">Set aside for validation</label><select id="al-val" value={val} onChange={e => setVal(+e.target.value)}>{[0, 10, 15, 20, 30].map(v => <option key={v} value={v}>{v ? `${v}% of the pictures` : 'None'}</option>)}</select></div>}
        </div>
        <label className="ut-check"><input type="checkbox" checked={empty} onChange={e => setEmpty(e.target.checked)} /> Keep pictures where nothing was found, as background</label>
        {r.masks && <label className="ut-check"><input type="checkbox" checked={outlines} onChange={e => setOutlines(e.target.checked)} /> Save outlines instead of boxes</label>}
        <button className="primary al-savebtn" disabled={busy || !name || !total} onClick={() => go(async () => { setDone(await api.auto.save(r.id, { name, thresholds: thr, val, empty, outlines })); onSaved() })}>{busy ? 'Saving…' : `Save ${plural(total, 'label')}`}</button>
        {done && (
          <div className="ut-inline done">
            <div className="ut-row"><Icon name="check" size={14} /><b>Saved {done.name}:</b><span>{plural(done.boxes, 'label')} on {plural(Object.values(done.pictures).reduce((a, b) => a + b, 0), 'picture')} ({Object.entries(done.pictures).map(([k, v]) => `${n0(v)} ${k}`).join(', ')}){done.missing ? `; ${plural(done.missing, 'picture')} no longer there` : ''}</span></div>
            <div className="ut-row"><button className="secondary sm" onClick={() => onLabel(done.ref)}><Icon name="tag" size={12} /> Check and correct the labels</button><button className="secondary sm" onClick={onTrain}><Icon name="wand" size={12} /> Go to Train</button></div>
          </div>
        )}
      </section>
      <section className="xc">
        <header><h2>As suggestions</h2></header>
        <p className="hint">To keep working in the dataset itself: the boxes appear on the Manual label page next to its own labels, and you accept them one by one.{r.own.length ? '' : ' The folder has no class list yet, so one is added to it.'}</p>
        <button className="secondary al-savebtn" disabled={busy || !total} onClick={() => go(async () => { const s = await api.auto.suggest(r.id, { thresholds: thr }); if (s.note) window.alert(s.note); onLabel(s.ref, s.set) })}><Icon name="tag" size={13} /> Open on the Manual label page</button>
      </section>
      {err && <p className="error">{err}</p>}
    </div>
  )
}
