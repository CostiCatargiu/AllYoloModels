import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { api } from '../api'
import { ClassPicker, type Row } from '../components/autolabel/ClassPicker'
import { Guard, n0, plural, secs, SPEED } from '../components/autolabel/common'
import type { TryPatch } from '../components/autolabel/Tips'
import { Compare } from '../components/autolabel/Compare'
import { Picker } from '../components/autolabel/Picker'
import { Manage } from '../components/autolabel/Manage'
import { Result } from '../components/autolabel/Result'
import { FileBrowser } from '../components/FileBrowser'
import { Progress, useJob } from '../components/Job'
import { Icon } from '../components/ui'
import type { AutoClass, AutoFamily, AutoGroup, AutoLook, AutoRun, AutoState, MyDataItem, ServerInfo } from '../types'

/* Auto-label: name classes in words, let a zero-shot model (or several, to compare them) find them, look at the numbers and the
   pictures, choose the confidence, save labels. Server side: allyolo/autolabel.py, allyolo/autometrics.py. */

const KEY = 'ay.autolabel'
const TRIAL = 12
type Mode = 'one' | 'compare'
interface Form {
  source: string; split: string; unlabeled: boolean; rows: Row[]; mode: Mode; model: string; picks: string[]; sizes: Record<string, string>
  cmpN: number; imgsz: number; slice: boolean; tile: number; masks: boolean; exclusive: boolean; device: string
}
const EMPTY: Form = {
  source: '', split: '', unlabeled: false, rows: [{ name: '', words: '' }], mode: 'one', model: 'llmdet', picks: [], sizes: {},
  cmpN: 50, imgsz: 640, slice: false, tile: 640, masks: false, exclusive: true, device: '',
}
const stored = (): Form => {
  try {
    const f = { ...EMPTY, ...JSON.parse(localStorage.getItem(KEY) ?? '{}') } as Form
    if (f.model.includes('-')) { const [fam] = f.model.split('-'); f.sizes = { ...f.sizes, [fam]: f.model }; f.model = fam }    // stored before families had sizes of their own
    return f
  } catch { return EMPTY }
}
const toRows = (c: AutoClass[]): Row[] => c.map(x => ({ name: x.name, words: x.prompts.join(', ') === x.name ? '' : x.prompts.join(', ') }))
type View = { kind: 'run' | 'group'; id: string } | { kind: 'mix'; id: string; ids: string[] } | null
const MIX = 'ay.autolabel.mix'

export function AutoLabel({ active, info, onTrain, onLabel, openReq, onWeb }: {
  active: boolean; info: ServerInfo | null; onTrain: () => void; onLabel: (path: string, sug?: string, pic?: { split: string; name: string }) => void
  openReq?: { ref: string; classes: string[]; words?: Record<string, string>; n: number } | null; onWeb?: () => void
}) {
  const [st, setSt] = useState<AutoState | null>(null)
  const [err, setErr] = useState('')
  const [f, setF] = useState<Form>(stored)
  const [known, setKnown] = useState<MyDataItem[]>([])
  const [look, setLook] = useState<AutoLook | null>(null)
  const [lookErr, setLookErr] = useState('')
  const [browse, setBrowse] = useState(false)
  const [more, setMore] = useState(false)
  const [txt, setTxt] = useState(f.source)
  const [view, setView] = useState<View>(null)
  const [back, setBack] = useState<View>(null)                             // where "Back" goes from a result opened in a comparison
  const [picking, setPicking] = useState<string[] | null>(null)          // the results ticked in the picker, while it is open
  const carry = useRef<Record<string, number | null>>({})      // thresholds by class name: they stay when the same classes run again
  const upd = (k: Partial<Form>) => setF(o => ({ ...o, ...k }))
  useEffect(() => { try { localStorage.setItem(KEY, JSON.stringify(f)) } catch { /* private mode */ } }, [f])

  const load = useCallback(() => api.auto.state().then(s => { setSt(s); setErr(''); return s }).catch(e => { setErr((e as Error).message); return null }), [])
  const setup = useJob(load)
  const job = useJob(load)
  useEffect(() => {
    if (!active) return
    load().then(s => {
      const i = s?.active.find(x => x.kind === 'zs-install'), r = s?.active.find(x => x.kind === 'autolabel')
      if (i && !setup.info) setup.attach(i.id)
      if (r && !job.info) job.attach(r.id)
    })
    api.mydata().then(setKnown).catch(() => undefined)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, load])
  // what a run made opens by itself when it ends, also when it was cancelled half-way
  const res = job.info && job.info.state !== 'running' ? (job.info.result as { run?: string; group?: string } | null) : null
  // a long run that ends while the tab is in the background: say so in the tab's title (and a notification, if allowed)
  const was = useRef<string | undefined>(undefined)
  useEffect(() => {
    const now = job.info?.state
    if (was.current === 'running' && now && now !== 'running' && document.hidden) {
      const ok = now === 'done', base = document.title.replace(/^[✓✗] [^·]*· /, '')
      document.title = `${ok ? '✓ Auto-label finished' : '✗ Auto-label stopped'} · ${base}`
      try { if ('Notification' in window && Notification.permission === 'granted') new Notification(ok ? 'Auto-label finished' : 'Auto-label stopped', { body: job.info?.title ?? '' }) } catch { /* not supported */ }
      const back = () => { if (!document.hidden) { document.title = base; document.removeEventListener('visibilitychange', back) } }
      document.addEventListener('visibilitychange', back)
    }
    was.current = now
  }, [job.info?.state]) // eslint-disable-line react-hooks/exhaustive-deps
  const askNotify = () => { try { if ('Notification' in window && Notification.permission === 'default') void Notification.requestPermission() } catch { /* not supported */ } }
  useEffect(() => { if (res?.group) setView({ kind: 'group', id: res.group }); else if (res?.run) setView({ kind: 'run', id: res.run }) }, [res?.run, res?.group])
  useEffect(() => {
    if (view || job.info || !st) return
    const g = st.groups[0], r = st.runs[0]
    if (g && (!r || g.id > r.id)) setView({ kind: 'group', id: g.id }); else if (r) setView({ kind: 'run', id: r.id })
  }, [st, view, job.info])

  useEffect(() => {
    setLook(null); setLookErr('')
    if (!f.source) return
    let off = false
    api.auto.look(f.source).then(l => { if (!off) setLook(l) }).catch(e => { if (!off) setLookErr((e as Error).message) })
    return () => { off = true }
  }, [f.source])
  // the Datasets page sends new pictures from the web: they go into step 1, with the classes they were searched for
  useEffect(() => {
    if (!openReq) return
    setTxt(openReq.ref)
    upd({ source: openReq.ref, split: '', unlabeled: false, rows: openReq.classes.length ? openReq.classes.map(n => ({ name: n, words: openReq.words?.[n] ?? '' })) : f.rows })
    api.mydata().then(setKnown).catch(() => undefined)
    window.scrollTo({ top: 0 })
  }, [openReq?.n]) // eslint-disable-line react-hooks/exhaustive-deps
  const choose = (p: string) => { setTxt(p.trim()); upd({ source: p.trim(), split: '' }) }

  const fams = st?.families ?? []
  const famOf = (id: string) => fams.find(x => x.id === id)
  const sizeOf = (x: AutoFamily) => x.models.find(m => m.id === f.sizes[x.id]) ?? x.models.find(m => m.id === x.default) ?? x.models[0]
  const one = famOf(f.model) ?? fams[0]
  // in a comparison each pick is a model (family and size), so two sizes of one family can be compared too
  const byModel = (id: string) => fams.find(x => x.models.some(m => m.id === id))
  const picks = (f.picks.length ? f.picks : fams.filter(x => ['llmdet', 'yoloe'].includes(x.id)).map(x => sizeOf(x).id))
    .map(id => famOf(id) ? sizeOf(famOf(id)!).id : id).filter((id, i, a) => byModel(id) && a.indexOf(id) === i)
  const chosen = f.mode === 'one' ? (one ? [one] : []) : fams.filter(x => x.models.some(m => picks.includes(m.id)))
  const models = f.mode === 'one' ? (one ? [sizeOf(one).id] : []) : fams.flatMap(x => x.models.filter(m => picks.includes(m.id)).map(m => m.id))
  const togglePick = (id: string) => upd({ picks: picks.includes(id) ? picks.filter(p => p !== id) : [...picks, id] })
  const rows = f.rows.filter(r => r.name.trim() || r.words.trim())
  const split = look?.splits.some(s => s.id === f.split) ? f.split : ''
  const count = look ? look.splits.filter(s => !split || s.id === split).reduce((a, s) => a + s.images, 0) : 0
  const gpus = info?.gpus ?? []
  const device = f.device || (gpus.length ? String(gpus[0].index) : 'cpu')
  const running = job.busy || job.info?.state === 'running'
  const own = (look?.classes ?? []).map(c => c.toLowerCase())
  const graded = f.unlabeled ? [] : rows.filter(r => own.includes(r.name.trim().toLowerCase())).map(r => r.name.trim())
  const anyMasks = chosen.some(x => x.masks)
  const missing = !st?.env.ready ? 'Install the zero-shot models first.' : !look ? 'Choose the pictures (step 1).' : !rows.length ? 'Name at least one class (step 2).'
    : f.mode === 'compare' && models.length < 2 ? 'Choose at least two models to compare (step 3).' : ''
  const body = (sample: number, models: string[]) => ({
    kind: 'autolabel', source: f.source, split, scope: f.unlabeled ? 'unlabeled' : 'all', sample, device, ...(models.length > 1 ? { models } : { model: models[0] }),
    classes: rows.map(r => ({ name: r.name.trim(), prompts: r.words })), imgsz: f.imgsz, masks: f.masks && anyMasks, exclusive: f.exclusive, slice: f.slice ? { on: true, size: f.tile } : null,
  })
  const run = (b: Record<string, unknown>) => { if (!b.sample || (b.models as unknown[] | undefined)?.length) askNotify(); job.clear(); job.start(b) }
  const datasets = known.filter(k => k.task !== 'classify' && !k.error)
  const all = useMemo(() => [...(st?.runs ?? []), ...(st?.groups ?? []).flatMap(g => g.runs)], [st])
  const mix = useMemo((): AutoGroup | undefined => {
    if (view?.kind !== 'mix') return undefined
    const rows = view.ids.map(id => all.find(r => r.id === id)).filter((r): r is NonNullable<typeof r> => !!r)
    if (!rows.length) return undefined
    return { id: view.id, created: '', name: rows[0].name, source: rows[0].source, images: Math.min(...rows.map(r => r.done)), total: rows[0].total, trial: rows.some(r => r.trial),
      classes: [...new Set(rows.flatMap(r => (r.classes ?? []).map(c => c.toLowerCase())))], runs: rows }
  }, [view, all])
  const openFrom = (id: string, threshold?: number) => {
    // the result opens at the confidence its comparison had, for every class
    const r = all.find(x => x.id === id)
    if (threshold != null && r) for (const n of r.classes ?? []) carry.current[n] = threshold
    setBack(view); setView({ kind: 'run', id })
  }
  const combined = (rid: string, from: string[]) => { load().then(() => openMix([...from, rid])) }
  const openMix = (ids: string[]) => {
    setPicking(null)
    setView({ kind: 'mix', id: `mix:${ids.join(',')}`, ids })
    try { localStorage.setItem(MIX, JSON.stringify(ids)) } catch { /* private mode */ }
  }
  const lastMix = useMemo(() => { try { const ids = JSON.parse(localStorage.getItem(MIX) ?? '[]') as string[]; return ids.filter(id => all.some(r => r.id === id)) } catch { return [] } }, [all, view])
  const group = view?.kind === 'group' ? st?.groups.find(g => g.id === view.id) : undefined
  const single = view?.kind === 'run' ? view.id : ''
  const parent = single ? st?.groups.find(g => g.runs.some(r => r.id === single)) : undefined
  const member = parent?.runs.find(r => r.id === single)
  // a tip's "try again": the result's settings back in the form, with the change, and the run step in view
  const tryAgain = (r: AutoRun, p: TryPatch) => {
    reuse(r)
    setF(o => ({ ...o, mode: 'one', ...(p.slice ? { slice: true } : {}),
      rows: p.words ? toRows(r.classes).map(x => (p.words![x.name] != null ? { ...x, words: p.words![x.name] } : x)) : o.rows }))
    if (p.slice) setMore(true)
    setNudge(Date.now())
  }
  const [nudge, setNudge] = useState(0)
  const [managing, setManaging] = useState(false)
  useEffect(() => {
    if (!nudge) return
    document.querySelector('.al-step.last')?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }, [nudge])
  // how long a run takes: from the last finished run of the same model (on the same kind of device when there is one)
  const speedOf = (model: string) => {
    const same = all.filter(x => x.model === model && x.s_per_image)
    const cpu = device === 'cpu'
    const pick = same.find(x => (x.device === 'CPU') === cpu) ?? same[0]
    return pick ? { s: pick.s_per_image!, load: pick.load_s ?? 0, where: pick.device ?? '' } : null
  }
  const estimate = (n: number, ms: string[]) => {
    const sp = ms.map(speedOf)
    if (!n || sp.some(x => !x)) return ''
    const t = sp.reduce((a, x) => a + x!.s * n + x!.load, 0)
    return `about ${secs(t)}`
  }
  const reuse = (r: AutoRun) => { setTxt(r.source); const [fam] = r.model.split('-'); upd({ source: r.source, rows: toRows(r.classes), mode: 'one', model: famOf(fam) ? fam : r.model, sizes: { ...f.sizes, [fam]: r.model } }) }
  const remove = (what: 'run' | 'group', id: string) => {
    if (!window.confirm(what === 'run' ? 'Delete this result? Datasets you saved from it are kept.' : 'Delete this comparison and the results of its models? Datasets you saved from them are kept.')) return
    ;(what === 'run' ? api.auto.remove(id) : api.auto.removeGroup(id)).then(() => { setView(null); job.clear(); load() }).catch(e => setErr((e as Error).message))
  }

  return (
    <div className="work autolabel">
      <header className="run-head">
        <div>
          <h1>Auto-label</h1>
          <p>Name what you are looking for in plain words. A zero-shot model finds it without any training; you check the result and turn it into labels. Not sure which model? Compare a few on the same pictures.</p>
        </div>
      </header>
      {err && <p className="error">{err}</p>}

      {st && !st.env.ready && (
        <section className="xc al-setup">
          <header><h2>Install the zero-shot models first</h2></header>
          <p>They need an environment of their own ({st.env.path}). It takes a few GB and about ten minutes, once. Your other environments are not changed, and each model is downloaded the first time you use it.</p>
          {!setup.info && <button className="primary" disabled={setup.busy} onClick={() => setup.start({ kind: 'zs-install' })}><Icon name="download" size={14} /> Install</button>}
          {setup.err && <p className="error">{setup.err}</p>}
          <Progress job={setup} title="Installing" />
        </section>
      )}

      <div className="al-grid">
        <div className="al-form">
          <Step n={1} title="Pictures" done={!!look} summary={look ? `${plural(count, 'picture')} in ${look.name}${split ? ` · ${split}` : ''}` : undefined}>
            <div className="xf">
              <label htmlFor="al-src">A folder of pictures, or a dataset</label>
              <div className="ut-pick">
                <input id="al-src" list="al-known" value={txt} spellCheck={false} placeholder="Choose, or paste a path and press Enter" onChange={e => { setTxt(e.target.value); if (datasets.some(g => g.ref === e.target.value)) choose(e.target.value) }}
                  onKeyDown={e => { if (e.key === 'Enter') choose(txt) }} onBlur={() => { if (txt.trim() !== f.source) choose(txt) }} />
                <datalist id="al-known">{datasets.map(g => <option key={g.ref} value={g.ref}>{g.title}</option>)}</datalist>
                <button className="secondary" onClick={() => setBrowse(true)}><Icon name="folder" size={14} /> Browse…</button>
              </div>
              {onWeb && <button className="ghost sm al-webbtn" onClick={onWeb} title="Datasets → Download → Pictures from the web: openly licensed pictures for the classes you want, in a new dataset"><Icon name="download" size={12} /> No pictures yet? Get them from the web…</button>}
              {lookErr && <p className="error">{lookErr}</p>}
            </div>
            {look && (
              <div className="al-inline">
                {look.splits.length > 1 && (
                  <label>Split<select value={split} onChange={e => upd({ split: e.target.value })}><option value="">All ({n0(look.splits.reduce((a, s) => a + s.images, 0))})</option>{look.splits.map(s => <option key={s.id} value={s.id}>{s.id} ({n0(s.images)})</option>)}</select></label>
                )}
                <label className="ut-check"><input type="checkbox" checked={f.unlabeled} onChange={e => upd({ unlabeled: e.target.checked })} /> Only pictures without labels</label>
              </div>
            )}
            {look && look.classes.length > 0 && !f.unlabeled && <p className="hint">This dataset has labels ({look.classes.slice(0, 6).join(', ')}{look.classes.length > 6 ? ', …' : ''}). Name a class the same way and you get precision, recall and mAP50 for it.</p>}
          </Step>

          <Step n={2} title="What to look for" done={rows.length > 0} summary={rows.length ? rows.map(r => r.name || r.words).join(', ') : undefined}>
            <ClassPicker rows={f.rows} onChange={r => upd({ rows: r })} datasetClasses={look?.classes ?? []} />
            <p className="hint">The class is the label the boxes get; the model looks for each word on its own (“suitcase, trolley bag, rolling luggage”) and whatever it finds for any of them gets the class. Words that describe what can be seen work best. Start typing a class for COCO suggestions.</p>
            {graded.length > 0 && <p className="al-good"><Icon name="check" size={12} /> {graded.join(', ')}: checked against the dataset’s labels.</p>}
          </Step>

          <Step n={3} title="Model" done={chosen.length > 0 && (f.mode === 'one' || chosen.length > 1)} summary={models.map(id => byModel(id)?.models.find(m => m.id === id)?.title ?? id).join(' vs ')}>
            <div className="seg al-mode" role="radiogroup" aria-label="One model or a comparison">
              {(['one', 'compare'] as Mode[]).map(m => <button key={m} type="button" role="radio" aria-checked={f.mode === m} className={f.mode === m ? 'on' : ''} onClick={() => upd({ mode: m })}>{m === 'one' ? 'One model' : 'Compare models'}</button>)}
            </div>
            <div className="al-cards" role={f.mode === 'one' ? 'radiogroup' : 'group'} aria-label="Models">
              {fams.map(x => {
                const on = chosen.includes(x)
                const m = sizeOf(x)
                return (
                  <div key={x.id} className={`al-card${on ? ' on' : ''}`} role={f.mode === 'one' ? 'radio' : 'checkbox'} aria-checked={on} tabIndex={0}
                    onClick={() => upd(f.mode === 'one' ? { model: x.id } : { picks: on ? picks.filter(p => !x.models.some(m => m.id === p)) : [...picks, sizeOf(x).id] })}
                    onKeyDown={e => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); (e.currentTarget as HTMLElement).click() } }}>
                    <span className="al-ctop">
                      {f.mode === 'compare' && <span className={`al-tick${on ? ' on' : ''}`} aria-hidden><Icon name="check" size={11} /></span>}
                      <b>{x.title}</b><span className={`al-speed ${x.speed}`}>{SPEED[x.speed]}</span>
                    </span>
                    <span className="al-cbest">{x.best}{x.masks ? ' · outlines' : ''}</span>
                    <span className="al-cfoot" onClick={e => e.stopPropagation()}>
                      {f.mode === 'compare' && x.models.length > 1 ? (
                        <span className="al-sizes" role="group" aria-label={`Sizes of ${x.title} to compare`}>
                          {x.models.map(s => <button key={s.id} type="button" aria-pressed={picks.includes(s.id)} className={picks.includes(s.id) ? 'on' : ''} title={s.here ? 'downloaded' : 'downloads once'} onClick={() => togglePick(s.id)}>{s.size}</button>)}
                        </span>
                      ) : x.models.length > 1 ? (
                        <select value={m.id} aria-label={`Size of ${x.title}`} onChange={e => upd({ sizes: { ...f.sizes, [x.id]: e.target.value }, ...(f.mode === 'one' ? { model: x.id } : {}) })}>
                          {x.models.map(s => <option key={s.id} value={s.id}>{s.size}{s.id === x.default ? ' (default)' : ''}</option>)}
                        </select>
                      ) : <span />}
                      {f.mode === 'compare' && x.models.length > 1 ? null : <span className={m.here ? 'al-here' : 'dim'}>{m.here ? 'downloaded' : 'downloads once'}</span>}
                    </span>
                  </div>
                )
              })}
            </div>
            {f.mode === 'compare' && <p className="hint">Tick the models to compare. The size buttons let you compare sizes of the same model too (is the large one worth the wait?).</p>}
            {f.mode === 'one' && one && <p className="hint">{one.note} {one.by}. Licence: {one.licence}.</p>}
            {chosen.filter(x => x.gated && !sizeOf(x).here).map(x => (
              <p key={x.id} className="notice">{x.title}: Meta asks for approval first. Accept the terms at <a href={`https://huggingface.co/${x.gated}`} target="_blank" rel="noreferrer">huggingface.co/{x.gated}</a>, then sign in once in a terminal: <code>{st?.env.path}/bin/hf auth login</code></p>
            ))}
            <button className="al-more" aria-expanded={more} onClick={() => setMore(o => !o)}><Icon name="chevron" size={12} /> More options{!more && (f.slice || !f.exclusive || f.masks || f.imgsz !== 640) ? ' (changed)' : ''}</button>
            {more && (
              <div className="al-advanced">
                <div className="al-opts">
                  <div className="xf"><label htmlFor="al-img">Image size (YOLO models)</label>
                    <select id="al-img" value={f.imgsz} onChange={e => upd({ imgsz: +e.target.value })}>{[640, 800, 960, 1280, 1600].map(v => <option key={v} value={v}>{v} px</option>)}</select></div>
                  <div className="xf"><label htmlFor="al-dev">Run on</label>
                    <select id="al-dev" value={device} onChange={e => upd({ device: e.target.value })}>{gpus.map(g => <option key={g.index} value={String(g.index)}>{g.name}</option>)}<option value="cpu">CPU (slow)</option></select></div>
                </div>
                <label className="ut-check"><input type="checkbox" checked={f.slice} onChange={e => upd({ slice: e.target.checked })} /> Small objects: also search in tiles of
                  <select className="al-tile" value={f.tile} disabled={!f.slice} aria-label="Tile size" onChange={e => upd({ tile: +e.target.value })}>{[320, 480, 640, 960].map(v => <option key={v} value={v}>{v} px</option>)}</select></label>
                <label className="ut-check"><input type="checkbox" checked={f.exclusive} onChange={e => upd({ exclusive: e.target.checked })} /> One object gets one class: the surest one wins</label>
                {anyMasks && <label className="ut-check"><input type="checkbox" checked={f.masks} onChange={e => upd({ masks: e.target.checked })} /> Keep the outlines too, for a segmentation dataset</label>}
              </div>
            )}
          </Step>

          <Step n={4} title={f.mode === 'one' ? 'Run' : 'Compare'} last>
            {f.mode === 'one' ? (<>
              <div className="al-go">
                <button className="primary" disabled={!!missing || running} onClick={() => run(body(TRIAL, models))}><Icon name="play" size={14} /> Try on {Math.min(TRIAL, count || TRIAL)} pictures</button>
                <button className="secondary" disabled={!!missing || running} onClick={() => run(body(0, models))}>{f.unlabeled ? 'Label the unlabelled ones' : count ? `Label all ${n0(count)}` : 'Label all'}</button>
              </div>
              {count > 0 && !missing && <p className="hint al-est">{(() => {
                const all1 = estimate(f.unlabeled ? 0 : count, models), tr = estimate(Math.min(TRIAL, count), models)
                return all1 ? `Labelling all takes ${all1}, the try ${tr} (from your last run of this model${f.slice ? '; tiles make it a few times longer' : ''}).` : tr ? `The try takes ${tr}.` : 'The first run of a model also downloads it and measures its speed: the next runs say how long they will take.'
              })()}</p>}
            </>) : (
              <>
                <div className="al-go">
                  <label className="al-n">On<select value={f.cmpN} onChange={e => upd({ cmpN: +e.target.value })} aria-label="Pictures to compare on">{[12, 50, 100, 200, 500, 0].map(v => <option key={v} value={v}>{v ? `${v} pictures` : `all ${n0(count)}`}</option>)}</select></label>
                  <button className="primary" disabled={!!missing || running} onClick={() => run(body(f.cmpN, models))}><Icon name="compare" size={14} /> Compare {models.length} models</button>
                </div>
                <p className="hint">Every model runs on the same pictures, one after the other. {graded.length ? 'The scoreboard ranks them against your labels.' : 'Without labels, they are compared with each other.'}{(() => { const e = estimate(f.cmpN ? Math.min(f.cmpN, count) : count, models); return e ? ` It takes ${e}.` : '' })()}</p>
              </>
            )}
            {missing && <p className="hint al-missing">{missing}</p>}
            {job.err && <p className="error">{job.err}</p>}
            <Progress job={job} title={f.mode === 'one' ? 'Looking' : 'Comparing'} />
          </Step>
        </div>

        <div className="al-out">
          {st && (st.runs.length > 0 || st.groups.length > 0) && (
            <div className="al-runs">
              <label htmlFor="al-run">Showing</label>
              <select id="al-run" value={view ? (view.kind === 'mix' ? 'mix' : `${view.kind}:${view.id}`) : ''} onChange={e => {
                const v = e.target.value
                setBack(null)
                if (v === 'mix') { if (lastMix.length > 1) openMix(lastMix); return }
                const [k, id] = v.split(':'); setView({ kind: k as 'run' | 'group', id })
              }}>
                {!view && <option value="">Choose a result</option>}
                {(view?.kind === 'mix' || lastMix.length > 1) && <optgroup label="Your comparison"><option value="mix">{(view?.kind === 'mix' ? view.ids : lastMix).map(id => all.find(r => r.id === id)?.title ?? '?').join(' vs ')}</option></optgroup>}
                {st.groups.length > 0 && <optgroup label="Comparisons">{st.groups.map(g => <option key={g.id} value={`group:${g.id}`}>{g.created} · {g.runs.map(r => r.title).join(' vs ')} · {plural(g.images, 'picture')} of {g.name}</option>)}</optgroup>}
                {st.runs.length > 0 && <optgroup label="Results">{st.runs.map(r => <option key={r.id} value={`run:${r.id}`}>{r.created} · {r.title} on {r.name} · {r.trial ? `trial, ${r.done}` : plural(r.done, 'picture')}{r.saved ? ` · saved as ${r.saved}` : ''}</option>)}</optgroup>}
                {view?.kind === 'run' && !st.runs.some(r => r.id === view.id) && <option value={`run:${view.id}`}>{member ? `${member.created} · ${member.title}, from the comparison` : 'From a comparison'}</option>}
              </select>
              {all.filter(r => r.status !== 'failed').length > 1 && <button className="secondary al-cmpbtn" onClick={() => setPicking(view?.kind === 'run' ? [view.id] : view?.kind === 'mix' ? view.ids : group ? group.runs.map(r => r.id) : [])}
                title="Put results side by side, also ones run separately"><Icon name="compare" size={14} /> Compare results…</button>}
              <button className="ghost al-cmpbtn" onClick={() => { setPicking(null); setManaging(true) }} title="See every result and comparison, and delete the ones not needed any more"><Icon name="trash" size={14} /> Manage…</button>
            </div>
          )}
          {managing && st && <Manage st={st} onClose={() => setManaging(false)} onDeleted={ids => {
            if (view && ((view.kind !== 'mix' && ids.includes(view.id)) || (view.kind === 'mix' && view.ids.some(i => ids.includes(i))))) setView(null)
            if (view?.kind === 'run' && parent && ids.includes(parent.id)) setView(null)
            load()
          }} />}
          {picking && <Picker all={all} initial={picking} onCancel={() => setPicking(null)} onCompare={openMix} />}
          <Guard key={view ? `${view.kind}:${view.id}` : 'none'} what="This result">
          {picking || managing ? null : mix ? <Compare key={mix.id} g={mix} adhoc onOpen={openFrom} onEdit={ids => setPicking(ids)} onCombined={combined} />
            : group ? <Compare key={group.id} g={group} onOpen={openFrom} onDelete={() => remove('group', group.id)} onEdit={ids => setPicking(ids)} onCombined={combined} />
            : single ? <>{(back?.kind === 'mix' || parent) && <button className="ghost sm al-back" onClick={() => { setView(back?.kind === 'mix' ? back : { kind: 'group', id: parent!.id }); setBack(null) }}>
                <Icon name="chevron" size={12} /> {back?.kind === 'mix' ? 'Back to your comparison' : `Back to the comparison (${parent!.runs.map(r => r.title).join(' vs ')})`}</button>}<Result key={single} rid={single} carry={carry.current} busy={running} onAll={r => run({ ...r, kind: 'autolabel', sample: 0 })} onSaved={load} onTrain={onTrain} onLabel={onLabel} onTry={tryAgain}
              onReuse={reuse} onDelete={() => remove('run', single)} onCompareWith={all.length > 1 ? () => setPicking([single]) : undefined} /></>
              : <Empty />}
          </Guard>
        </div>
      </div>
      {browse && <FileBrowser title="A folder of pictures, a dataset folder, or a data.yaml" fileExts=".yaml,.yml" folderLabel="Use this folder" start={f.source.startsWith('/') ? `${f.source}/` : undefined}
        onPick={p => { setBrowse(false); choose(p) }} onClose={() => setBrowse(false)} />}
    </div>
  )
}

function Step({ n, title, done, summary, last, children }: { n: number; title: string; done?: boolean; summary?: string; last?: boolean; children: ReactNode }) {
  return (
    <section className={`xc al-step${done ? ' done' : ''}${last ? ' last' : ''}`}>
      <header>
        <span className="al-num" aria-hidden>{done ? <Icon name="check" size={13} /> : n}</span>
        <h2>{title}</h2>
        {summary && <span className="al-sum" title={summary}>{summary}</span>}
      </header>
      {children}
    </section>
  )
}

function Empty() {
  const steps: [string, string][] = [
    ['Try', 'Run a model on 12 pictures and look at them. Change the words and try again until it finds the right things.'],
    ['Label', 'Run it on all the pictures, then move the confidence sliders until the wrong boxes are gone.'],
    ['Save', 'Save the boxes as a new dataset for training, or open them on the Manual label page to correct them.'],
  ]
  return (
    <section className="xc al-empty">
      <Icon name="spark" size={22} />
      <h2>Results appear here</h2>
      <ol className="al-how">{steps.map(([t, d], i) => <li key={t}><b><span>{i + 1}</span>{t}</b><p>{d}</p></li>)}</ol>
      <p className="hint">Not sure which model fits your pictures? Choose <b>Compare models</b> in step 3. If the pictures already have labels, you get precision, recall and mAP50 for each model.</p>
    </section>
  )
}
