import { useCallback, useEffect, useRef, useState } from 'react'
import { api, mediaUrl } from '../api'
import { Field, Icon, Slider, Toggle } from '../components/ui'
import { FileBrowser } from '../components/FileBrowser'
import { useJob } from '../components/Job'
import { LogView } from '../components/LogView'
import { TrackingInfo } from '../components/TrackingInfo'
import { SahiInfoButton } from '../components/SahiInfo'
import { BatchDialog, type PickGroup, type Setup } from '../components/BatchDialog'
import { LuggageStatsView } from '../components/LuggageStats'
import type { LuggageAlarm, LuggageRun, LuggageState, ServerInfo, WeightFile } from '../types'

const mmss = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`
const alarmsOf = (r: LuggageRun): LuggageAlarm[] => (r.events?.events ?? (Array.isArray(r.alarms) ? r.alarms : []))
const algOf = (r: LuggageRun) => { const i = r.request?.improve; return i && i !== 'off' && !(Array.isArray(i) && !i.length) ? 'improved' : 'paper' }
const TRK_LONG: Record<string, string> = { ours: 'Ours (appearance + re-ID)', bytetrack: 'ByteTrack', sort: 'SORT' }
const trkOf = (r: LuggageRun) => String(r.request?.tracker ?? 'ours')
const count = (r: LuggageRun) => (Array.isArray(r.alarms) ? r.alarms.length : (r.alarms ?? 0))

const name = (p?: string | null) => (p ?? '').split('/').slice(-1)[0]

const KEY = 'allyolo.luggage'
const DEF = '__default__'
const SAME = '__same__'
const TRK: Record<string, string> = { ours: 'Ours', bytetrack: 'ByteTrack', sort: 'SORT' }
const saved = (): Record<string, unknown> => { try { return JSON.parse(localStorage.getItem(KEY) || '{}') } catch { return {} } }
const LAST = 'allyolo.luggage.last'

export function Luggage({ active, weights, info }: { active: boolean; weights: WeightFile[]; info: ServerInfo | null }) {
  const [st, setSt] = useState<LuggageState | null>(null)
  const [err, setErr] = useState('')
  const mem = useRef(saved()).current
  const [video, setVideo] = useState(String(mem.video ?? ''))
  const [pickVideo, setPickVideo] = useState(false)
  const [model, setModel] = useState(String(mem.model ?? ''))           // path of the luggage weights
  const [custom, setCustom] = useState(String(mem.custom ?? ''))
  const [same, setSame] = useState(Boolean(mem.same))
  const [person, setPerson] = useState(String(mem.person ?? ''))
  const [device, setDevice] = useState('0')
  const [tracker, setTracker] = useState(String(mem.tracker ?? 'ours'))
  const [algo, setAlgo] = useState(String(mem.algo ?? 'paper'))
  const [adv, setAdv] = useState({ unattended_seconds: 10, owner_grace_sec: '', conf_person: 0.25, conf_luggage: 0.2, only_owners: false, clean_view: false, hide_labels: false, dedupe: 'auto', focus: '', imgsz: '', frame_limit: '', ...((mem.adv as object) ?? {}) })
  const [shown, setShown] = useState<LuggageRun | null>(null)
  const [last, setLast] = useState<Record<string, unknown> | null>(() => { try { return JSON.parse(localStorage.getItem(LAST) || 'null') } catch { return null } })
  const [tick, setTick] = useState(0)
  const vref = useRef<HTMLVideoElement>(null)
  const [pickModel, setPickModel] = useState(false)
  const [queue, setQueue] = useState<{ req: Record<string, unknown>; name: string }[]>([])
  const [qTotal, setQTotal] = useState(0)
  const qSeen = useRef('')
  const [setups, setSetupsRaw] = useState<Setup[]>(() => { try { return JSON.parse(localStorage.getItem('allyolo.luggage.queue') || '[]') } catch { return [] } })
  const setSetups = (v: Setup[]) => { setSetupsRaw(v); try { localStorage.setItem('allyolo.luggage.queue', JSON.stringify(v)) } catch { /* */ } }
  const [batchOpen, setBatchOpen] = useState(false)
  const [trkInfo, setTrkInfo] = useState(false)
  const [fStatus, setFStatus] = useState('all')
  const [fTrk, setFTrk] = useState('all')
  const [fAlg, setFAlg] = useState('all')
  const [sel, setSel] = useState<string[]>([])
  const [confirmDel, setConfirmDel] = useState(false)
  const load = useCallback(() => api.luggage().then(setSt).catch(e => setErr((e as Error).message)), [])
  const job = useJob(() => { load() })
  const done = useRef('')
  const running = job.info?.state === 'running'
  const res = job.info?.result as { run?: string; dir?: string } | null | undefined

  useEffect(() => { if (active) load() }, [active, load])
  // the run being made shows up in the list at once and the list keeps refreshing while it runs
  useEffect(() => { if (res?.run) load() }, [res?.run, load])
  useEffect(() => {
    if (!running) return
    const t = window.setInterval(load, 4000)
    return () => window.clearInterval(t)
  }, [running, load])
  useEffect(() => { try { localStorage.setItem(KEY, JSON.stringify({ video, model, custom, same, person, adv, tracker, algo })) } catch { /* private mode */ } }, [video, model, custom, same, person, adv, tracker, algo])
  useEffect(() => { if (!info) return; setDevice(() => (mem.device && (mem.device === 'cpu' || info.gpus.some(g => String(g.index) === mem.device)) ? String(mem.device) : info.gpus.length ? String(info.gpus[0].index) : 'cpu')) }, [info])
  useEffect(() => { try { const m = saved(); localStorage.setItem(KEY, JSON.stringify({ ...m, device })) } catch { /* */ } }, [device])
  useEffect(() => {
    if (!model && st?.models.length) { setModel(st.models[0].path) }
  }, [st, model])
  useEffect(() => {
    if (!running) return
    const t = window.setInterval(() => setTick(x => x + 1), 1000)
    return () => window.clearInterval(t)
  }, [running])
  // when a run ends, open it with its alarms and the annotated video
  useEffect(() => {
    if (job.info && job.info.state !== 'running' && res?.run && done.current !== job.info.id) {
      done.current = job.info.id
      api.luggageRun(res.run).then(setShown).catch(() => undefined)
    }
  }, [job.info, res?.run])

  const trainedW = weights.filter(w => w.kind === 'trained' && w.path.endsWith('.pt'))
  const cachedW = weights.filter(w => w.kind === 'pretrained')
  const otherW = [...trainedW, ...cachedW]
  const luggagePath = model === '__custom__' ? custom : model
  const num = (v: string | number) => (v === '' ? undefined : Number(v))
  const knownArch = () => ([...(st?.models ?? []), ...otherW].find(x => x.path === model)?.model ?? undefined)
  const launch = (req: Record<string, unknown>) => {
    setShown(null)
    try { localStorage.setItem(LAST, JSON.stringify(req)) } catch { /* */ }
    setLast(req)
    job.start({ kind: 'luggage', ...req })
  }
  const allModels = [...(st?.models ?? []).map(m => ({ path: m.path, label: m.title, arch: m.model })), ...otherW.map(w => ({ path: w.path, label: w.label, arch: undefined as string | undefined }))]
  const buildReq = (luggage: string, trk: string, label?: string, arch?: string, pers?: string, alg?: string, vid?: string): Record<string, unknown> => {
    const sm = pers === undefined ? same : pers === SAME
    const pp = pers === undefined ? person : (pers === SAME || pers === DEF ? '' : pers)
    return {
    video: vid || video, luggage, model: arch, person: sm ? undefined : pp || undefined, same_model: sm, device, tracker: trk, improve: (alg ?? algo) === 'improved' ? 'all' : 'off', focus: String(adv.focus || ''), dedupe: String(adv.dedupe || 'auto'), label,
    params: { unattended_seconds: num(adv.unattended_seconds), owner_grace_sec: num(adv.owner_grace_sec), conf_person: num(adv.conf_person), conf_luggage: num(adv.conf_luggage), only_owners: adv.only_owners ? 1 : 0, clean_view: adv.clean_view ? 1 : 0, hide_labels: adv.hide_labels ? 1 : 0, imgsz: num(adv.imgsz), frame_limit: num(adv.frame_limit) },
    }
  }
  const start = () => {
    setQueue([]); setQTotal(0)
    launch(buildReq(luggagePath, tracker, st?.models.find(m => m.path === model)?.title ?? otherW.find(w => w.path === model)?.label, knownArch()))
  }
  // several runs in a row on the same video with the same settings: every luggage model x person detector x tracking method
  const luggageGroups: PickGroup[] = [
    { title: 'Our luggage models', items: (st?.models ?? []).map(m => ({ key: m.path, label: m.title })) },
    { title: 'Trained here', items: trainedW.map(w => ({ key: w.path, label: w.label })) },
    { title: 'Downloaded', items: cachedW.map(w => ({ key: w.path, label: w.label })) },
  ].filter(g => g.items.length)
  const personGroups: PickGroup[] = [
    { title: 'Automatic', items: [{ key: DEF, label: 'Default', sub: 'YOLO12x, or YOLO26x with a YOLO26 luggage model' }, { key: SAME, label: 'Same model as luggage', sub: 'only for a model that also detects people' }] },
    { title: 'Downloaded detectors', items: (st?.pretrained ?? []).map(p => ({ key: p, label: name(p) })) },
  ]
  const labelOf = (k: string) => allModels.find(x => x.path === k)?.label ?? name(k)
  const persLabel = (k: string) => (k === DEF ? 'Default' : k === SAME ? 'Same model' : name(k))
  const startBatch = () => {
    const items = setups.map(c => {
      const m = allModels.find(x => x.path === c.l)
      return { req: buildReq(c.l, c.t, m?.label, m?.arch ?? undefined, c.p, c.m ?? 'paper', c.v), name: `${c.v ? name(c.v) + ' · ' : ''}${labelOf(c.l)} · people: ${persLabel(c.p)} · ${TRK[c.t]}${c.m === 'improved' ? ' · Improved' : ''}` }
    })
    if (!items.length) return
    setBatchOpen(false)
    const [first, ...rest] = items
    qSeen.current = ''
    setQueue(rest); setQTotal(items.length)
    launch(first.req)
  }
  const cancelBatch = () => { setQueue([]); setQTotal(0) }
  const stop = () => { cancelBatch(); job.cancel() }
  // when a run ends the next one of the batch starts (a stopped run ends the batch, a failed one does not)
  useEffect(() => {
    const i = job.info
    if (!i || i.state === 'running' || !queue.length || qSeen.current === i.id) return
    qSeen.current = i.id
    if (i.state === 'cancelled') { cancelBatch(); return }
    const [next, ...rest] = queue
    setQueue(rest)
    launch(next.req)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.info?.id, job.info?.state])
  const again = (req: Record<string, unknown> | null | undefined, alg?: string) => { if (req && !running) launch(alg ? { ...req, improve: alg === 'improved' ? 'all' : 'off' } : req) }
  const isImp = (req: Record<string, unknown> | null | undefined) => !!req?.improve && req.improve !== 'off' && !(Array.isArray(req.improve) && !req.improve.length)
  const step = job.info?.steps[0]
  const live = running && res?.dir
  const open = (r: LuggageRun) => api.luggageRun(r.id).then(setShown).catch(e => setErr((e as Error).message))
  const del = (r: LuggageRun) => api.luggageDelete(r.id).then(() => { if (shown?.id === r.id) setShown(null); load() }).catch(e => setErr((e as Error).message))
  const busyRun = new Set([...(st?.active ?? []).map(a => a.run), ...(running && res?.run ? [res.run] : [])])
  const statusOf = (r: LuggageRun) => (busyRun.has(r.id) ? 'running' : r.state === 'ok' ? (count(r) ? 'alarm' : 'none') : r.state === 'unfinished' ? 'unfinished' : 'failed')
  const allRuns = st?.runs ?? []
  const visibleRuns = allRuns.filter(r => (fStatus === 'all' || statusOf(r) === fStatus) && (fTrk === 'all' || trkOf(r) === fTrk) && (fAlg === 'all' || algOf(r) === fAlg))
  const deletable = visibleRuns.filter(r => !busyRun.has(r.id))
  const nOf = (k: string) => allRuns.filter(r => statusOf(r) === k).length
  const setFilter = (f: (v: string) => void, v: string) => { f(v); setSel([]); setConfirmDel(false) }
  const delSelected = async () => {
    for (const id of sel) {
      try { await api.luggageDelete(id) } catch (e) { setErr((e as Error).message) }
    }
    if (shown && sel.includes(shown.id)) setShown(null)
    setSel([]); setConfirmDel(false); load()
  }
  const alarms = shown ? alarmsOf(shown) : []
  const dur = shown?.frames && shown?.fps ? shown.frames / shown.fps : 0
  const seek = (t: number) => {
    const v = vref.current
    if (!v) return
    v.currentTime = Math.max(0, t - 1)
    v.play().catch(() => undefined)
    v.scrollIntoView({ block: 'center', behavior: 'smooth' })
  }
  const pct = step?.progress != null ? Math.round(step.progress * 100) : null
  const stage = live
    ? <img className="lug-frame" alt="Current frame with detections" src={`${mediaUrl(`${res!.dir}/preview.jpg`)}&t=${tick}`} />
    : shown?.video_out ? <video ref={vref} className="lug-frame" src={mediaUrl(shown.video_out)} controls />
    : shown?.preview ? <img className="lug-frame" alt="Last frame" src={`${mediaUrl(shown.preview)}&t=${shown.id}`} />
    : <div className="lug-empty"><Icon name="bag" size={34} /><h3>Nothing running</h3><p>Choose a video and a model on the left, then press Start. The annotated frames appear here while it runs.</p></div>

  return (
    <div className="work luggage">
      <header className="run-head">
        <div>
          <h1>Unattended luggage</h1>
          <p>Finds bags and people, works out whose bag it is, and raises an alarm when the owner stays away longer than the set time.</p>
        </div>
        <span className="spacer" />
        <button className="secondary" onClick={load}><Icon name="refresh" size={15} /> Refresh</button>
      </header>
      {err && <p className="error">{err}</p>}
      <div className="lug-grid">
        <section className="lug-form">
          <div className="lug-step">
            <h3><i>1</i> Video</h3>
            <button className={`lug-file ${video ? 'has' : ''}`} onClick={() => setPickVideo(true)}>
              <Icon name="folder" size={18} />
              {video ? <span><b>{name(video)}</b><small className="path">{video}</small></span> : <span><b>Choose a video…</b><small>mp4, avi, mpg and others</small></span>}
              {video && <em>Change</em>}
            </button>
          </div>
          <div className="lug-step">
            <h3><i>2</i> Models</h3>
            <Field label="Luggage model" hint={st && !st.models.length ? 'None of our luggage files was found. Pick another model, or add ours on the Models page.' : undefined}>
              <select value={model} onChange={e => setModel(e.target.value)}>
                {st && st.models.length > 0 && <optgroup label="Our luggage models">{st.models.map(m => <option key={m.id} value={m.path}>{m.title}</option>)}</optgroup>}
                {trainedW.length > 0 && <optgroup label="My trained models">{trainedW.map(w => <option key={w.path} value={w.path}>{w.label}{w.model ? ` · ${w.model}` : ''}</option>)}</optgroup>}
                {cachedW.length > 0 && <optgroup label="Downloaded">{cachedW.map(w => <option key={w.path} value={w.path}>{w.label}</option>)}</optgroup>}
                <option value="__custom__">A .pt file at a path…</option>
              </select>
            </Field>
            {model === '__custom__' && (
              <Field label="Weights file">
                <div className="inline"><input value={custom} placeholder="/home/…/best.pt" onChange={e => setCustom(e.target.value)} /><button className="secondary" onClick={() => setPickModel(true)}>Browse</button></div>
              </Field>
            )}
            <label className="check"><input type="checkbox" checked={same} onChange={e => setSame(e.target.checked)} /> Use this model for people too <span className="hint">One model, run once per frame. Only for a model that also detects people.</span></label>
            {!same && (
              <Field label="Person detector" hint="Default: YOLO12x, or YOLO26x with a YOLO26 luggage model.">
                <select value={person} onChange={e => setPerson(e.target.value)}>
                  <option value="">Default</option>
                  {st?.pretrained.map(p => <option key={p} value={p}>{name(p)}</option>)}
                </select>
              </Field>
            )}
            <Field label="Device"><select value={device} onChange={e => setDevice(e.target.value)}>{info?.gpus.map(g => <option key={g.index} value={String(g.index)}>GPU {g.index} · {g.name}</option>)}<option value="cpu">CPU</option></select></Field>
          </div>
          <div className="lug-step">
            <h3><i>3</i> Alarm</h3>
            <Field label="Raise an alarm after the owner has been away for">
              <div className="unit"><input type="number" min={1} step={1} value={adv.unattended_seconds} onChange={e => setAdv({ ...adv, unattended_seconds: Number(e.target.value) })} /><span>seconds of video</span></div>
            </Field>
            <div className="lug-thr">
              <Slider label="People: detect from" value={Number(adv.conf_person) || 0.25} min={0.05} max={0.9} step={0.05} format={v => v.toFixed(2)} onChange={v => setAdv({ ...adv, conf_person: v })} />
              <Slider label="Luggage: detect from" value={Number(adv.conf_luggage) || 0.2} min={0.05} max={0.9} step={0.05} format={v => v.toFixed(2)} onChange={v => setAdv({ ...adv, conf_luggage: v })} />
              <p className="hint">Confidence a box needs to count. Lower finds more, with more false boxes; higher is stricter.</p>
            </div>
            <Toggle label="Show only people who own a bag" checked={!!adv.only_owners} onChange={v => setAdv({ ...adv, only_owners: v })}
              title="Hides every person the system has not paired with a piece of luggage. Tracking and alarms are not affected." />
            <Toggle label="Clean view: hide bags that have no owner yet" checked={!!adv.clean_view} onChange={v => setAdv({ ...adv, clean_view: v })}
              title="Bags still being 'found' are not drawn. Far fewer boxes, the alarm logic is unchanged." />
            <Toggle label="Boxes only: hide the labels" checked={!!adv.hide_labels} onChange={v => setAdv({ ...adv, hide_labels: v })}
              title="No tags or confidence numbers on the video, only the coloured boxes. The side panel stays." />
            <Field label="Duplicate boxes" hint="Detectors such as RT-DETR do not remove overlapping boxes themselves, which gives several boxes on one person or bag. Auto cleans them for RT-DETR only.">
              <select value={String(adv.dedupe || 'auto')} onChange={e => setAdv({ ...adv, dedupe: e.target.value })}>
                <option value="auto">Auto (clean up for RT-DETR)</option>
                <option value="off">Off (as the detector gives them)</option>
                <option value="on">Remove duplicates</option>
                <option value="strict">Remove duplicates, strict</option>
              </select>
            </Field>
            <Field label="Follow one bag" hint="Bag numbers, e.g. 31. Only these bags and their owners are drawn. Bag numbers are printed on the video, and in the alarm list.">
              <input value={String(adv.focus ?? '')} onChange={e => setAdv({ ...adv, focus: e.target.value })} placeholder="all bags" />
            </Field>
            <Field label={<span className="info-row"><span>Tracking method</span><SahiInfoButton onClick={() => setTrkInfo(true)} /></span>} hint="Run the same video with each one and compare the alarms.">
              <select value={tracker} onChange={e => setTracker(e.target.value)}>
                <option value="ours">Ours: appearance + re-ID (the paper)</option>
                <option value="bytetrack">ByteTrack (Kalman + IoU, two rounds)</option>
                <option value="sort">SORT (Kalman + IoU)</option>
              </select>
            </Field>
            <Field label={<span className="info-row"><span>Algorithm</span><SahiInfoButton onClick={() => setTrkInfo(true)} /></span>} hint="Paper: the published method, unchanged. Improved: waits for a box to be seen several times before giving it an id, keeps the countdown running while a standing bag is briefly missed, and lets a better-supported person replace an owner chosen on weak evidence.">
              <select value={algo} onChange={e => setAlgo(e.target.value)}>
                <option value="paper">Paper (baseline)</option>
                <option value="improved">Improved (fewer re-ids)</option>
              </select>
            </Field>
            <details className="byurl">
              <summary>More settings</summary>
              <div className="two">
                <Field label="Owner grace (s)"><input type="number" value={adv.owner_grace_sec} onChange={e => setAdv({ ...adv, owner_grace_sec: e.target.value })} placeholder="default" /></Field>
                <Field label="Image size"><input type="number" value={adv.imgsz} onChange={e => setAdv({ ...adv, imgsz: e.target.value })} placeholder="default" /></Field>
                <Field label="Stop after N frames" hint="For a quick test."><input type="number" value={adv.frame_limit} onChange={e => setAdv({ ...adv, frame_limit: e.target.value })} placeholder="whole video" /></Field>
              </div>
            </details>
          </div>
          <div className="lug-algo" role="radiogroup" aria-label="Algorithm for this run">
            <span>Algorithm</span>
            {([['paper', 'Paper'], ['improved', 'Improved']] as const).map(([k, v]) => (
              <button key={k} role="radio" aria-checked={algo === k} className={algo === k ? 'on' : ''} onClick={() => setAlgo(k)}>{v}</button>
            ))}
          </div>
          <div className="lug-go">
            {running
              ? <button className="secondary wide" onClick={stop}><Icon name="stop" size={14} /> Stop</button>
              : <button className="primary wide" disabled={!video.trim() || !luggagePath.trim() || job.busy} onClick={start}><Icon name="play" size={14} /> Start{algo === 'improved' ? ' (Improved)' : ''}</button>}
            {!running && last && <button className="ghost" disabled={job.busy} onClick={() => again(last)} title={`${name(String(last.video ?? ''))} with ${String(last.label ?? 'the last model')}`}><Icon name="refresh" size={14} /> Run the last one again ({isImp(last) ? 'Improved' : 'Paper'})</button>}
          </div>
          {qTotal > 0 && (running || queue.length > 0) && (
            <div className="lug-batch-now">
              <b>Batch: run {qTotal - queue.length} of {qTotal}</b>
              <span>{queue.length ? `Next: ${queue[0].name}` : 'Last one'}</span>
              <button className="ghost sm" onClick={cancelBatch}>Cancel the rest</button>
            </div>
          )}
          <button className="secondary wide lug-batch-open" disabled={running} onClick={() => setBatchOpen(true)}>
            <Icon name="play" size={14} /> Queue of runs{setups.length ? ` (${setups.length}: ${setups.filter(x => x.m === 'improved').length} improved)` : ''}…
          </button>
          {batchOpen && <BatchDialog luggage={luggageGroups} persons={personGroups} trackers={TRK} setups={setups} setSetups={setSetups}
            initial={{ l: luggagePath || luggageGroups[0]?.items[0]?.key || '', p: same ? SAME : person || DEF, t: tracker, m: algo }} labelL={labelOf} labelP={persLabel}
            canRun={!running && !job.busy && setups.every(x => !!(x.v || video.trim()))} video={video} onRun={startBatch} onClose={() => setBatchOpen(false)} />}
          {job.err && <p className="error">{job.err}</p>}
        </section>

        <div className="lug-right">
        <section className="lug-stage">
          <div className="lug-bar">
            <b>{name(running ? video : shown?.video ?? video) || 'No video yet'}</b>
            {job.info && <span className={`lug-chip ${job.info.state}`}>{running ? 'Running' : job.info.state === 'done' ? 'Finished' : job.info.state === 'cancelled' ? 'Stopped' : 'Failed'}</span>}
            <span className="spacer" />
            {running && <button className="danger sm" onClick={stop}><Icon name="stop" size={13} /> Stop</button>}
            {job.info && <span className="took">{Math.round(job.info.seconds)} s</span>}
          </div>
          {stage}
          {running && (
            <div className="lug-prog">
              <div className="meter"><i style={{ width: `${pct ?? 3}%` }} /></div>
              <span>{pct != null ? `${pct}%` : 'Starting…'}{step?.detail ? ` · ${step.detail}` : ''}</span>
            </div>
          )}
          {job.info?.error && <pre className="boot-error">{job.info.error}</pre>}
          {job.info?.warnings.map(w => <p key={w} className="notice">{w}</p>)}
          {job.info && <details open={job.info.state === 'error'}><summary>Technical output</summary><LogView lines={job.log.current} version={job.info.log_n} maxHeight={220} summary={() => job.log.current.join('\n')} /></details>}
        </section>
        {shown && (
          <section className="lug-result">
            <div className="lug-kpis">
              <div className={`kpi ${shown.state !== 'ok' ? 'bad' : alarms.length ? 'alarm' : 'good'}`}>
                <span>{shown.state !== 'ok' ? 'Run failed' : alarms.length ? 'Alarms' : 'No alarms'}</span>
                <b>{shown.state !== 'ok' ? '!' : alarms.length}</b>
              </div>
              {dur > 0 && <div className="kpi"><span>Video length</span><b>{mmss(dur)}</b></div>}
              {shown.frames != null && <div className="kpi"><span>Frames</span><b>{shown.frames}</b></div>}
              {shown.seconds ? <div className="kpi"><span>Took</span><b>{Math.round(shown.seconds)} s</b>{dur > 0 && <small>{(dur / shown.seconds).toFixed(1)}× real time</small>}</div> : null}
            </div>
            {shown.error && <p className="error">{shown.error}</p>}
            {dur > 0 && alarms.length > 0 && (
              <div className="lug-timeline" aria-label="When the owners were away and the alarms fired">
                <div className="track">
                  {alarms.map((a, i) => (
                    <button key={i} className="span" style={{ left: `${(a.left_at_sec / dur) * 100}%`, width: `${Math.max(0.6, ((a.alarm_at_sec - a.left_at_sec) / dur) * 100)}%` }} onClick={() => seek(a.alarm_at_sec)} title={`Bag #${a.luggage_track}: owner away from ${mmss(a.left_at_sec)}, alarm at ${mmss(a.alarm_at_sec)}`}><i /></button>
                  ))}
                </div>
                <div className="ends"><span>0:00</span><span>{mmss(dur)}</span></div>
              </div>
            )}
            {alarms.length > 0 ? (
              <ul className="lug-alarmlist">
                {alarms.map((a, i) => (
                  <li key={i}>
                    <span className="dot" />
                    <div>
                      <b>Bag #{a.luggage_track}{a.luggage_class ? ` · ${a.luggage_class}` : ''}</b>
                      <small>{a.owner_track != null ? `Owner: person #${a.owner_track}` : 'Owner not identified'} · bag seen at {mmss(a.first_seen_sec)} · owner left at {mmss(a.left_at_sec)}</small>
                    </div>
                    <button className="secondary sm" disabled={!shown.video_out} onClick={() => seek(a.alarm_at_sec)}><Icon name="play" size={12} /> Alarm at {mmss(a.alarm_at_sec)}</button>
                  </li>
                ))}
              </ul>
            ) : shown.state === 'ok' && <p className="empty">No bag was left alone for longer than the set time.</p>}
            {shown.stats && <LuggageStatsView st={shown.stats} onSeek={shown.video_out ? seek : undefined} />}
            {!!shown.stories?.length && (
              <div className="lug-stories">
                <h3>Bag stories</h3>
                <p className="hint">One close-up row per bag: with its owner, when the owner left, and how it ended. Click a picture to jump to that moment.</p>
                {shown.stories.map(s => (
                  <div key={s.lid} className="lug-story">
                    <b>{s.tag}</b>
                    <div className="row">
                      {s.snaps.map(n => (
                        <button key={n.file} className={`snap ${n.kind}`} disabled={!shown.video_out} onClick={() => seek(n.t)} title={`${n.caption} · ${mmss(n.t)}`}>
                          <img src={mediaUrl(`${shown.dir}/${n.file}`)} alt={`${s.tag}: ${n.caption}`} loading="lazy" />
                          <span>{mmss(n.t)}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
            {shown.video_raw && !shown.video_out && <p className="hint">The annotated video is saved as {shown.video_raw}, but your browser may not play it (install ffmpeg to get a playable copy).</p>}
          </section>
        )}
        </div>
      </div>

      <section className="lug-runs">
        <div className="lug-runs-head">
          <h2>Earlier runs</h2>
          {!!st?.runs.length && (
            <div className="lug-sel">
              <label><input type="checkbox" checked={sel.length > 0 && sel.length === deletable.length} ref={el => { if (el) el.indeterminate = sel.length > 0 && sel.length < deletable.length }} onChange={e => { setSel(e.target.checked ? deletable.map(r => r.id) : []); setConfirmDel(false) }} /> Select all</label>
              {sel.length > 0 && !confirmDel && <button className="secondary sm" onClick={() => setConfirmDel(true)}><Icon name="trash" size={13} /> Delete {sel.length} selected</button>}
              {sel.length > 0 && confirmDel && (
                <>
                  <span className="warn">Delete {sel.length} run{sel.length === 1 ? '' : 's'} and their videos?</span>
                  <button className="danger sm" onClick={delSelected}>Yes, delete</button>
                  <button className="ghost sm" onClick={() => setConfirmDel(false)}>No</button>
                </>
              )}
            </div>
          )}
        </div>
        {!!allRuns.length && (
          <div className="lug-filter">
            <div className="lug-chips" role="group" aria-label="Filter by result">
              {([['all', 'All', allRuns.length], ['alarm', 'With alarm', nOf('alarm')], ['none', 'No alarm', nOf('none')], ['unfinished', 'Not finished', nOf('unfinished')], ['failed', 'Failed', nOf('failed')]] as const).map(([k, v, n]) => (
                <button key={k} className={fStatus === k ? 'on' : ''} aria-pressed={fStatus === k} onClick={() => setFilter(setFStatus, k)}>{v} <i>{n}</i></button>
              ))}
            </div>
            <label>Tracking
              <select value={fTrk} onChange={e => setFilter(setFTrk, e.target.value)}>
                <option value="all">All</option>
                {Object.entries(TRK).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </label>
            <label>Algorithm
              <select value={fAlg} onChange={e => setFilter(setFAlg, e.target.value)}>
                <option value="all">All</option>
                <option value="paper">Paper</option>
                <option value="improved">Improved</option>
              </select>
            </label>
            <SahiInfoButton onClick={() => setTrkInfo(true)} />
          </div>
        )}
        {!allRuns.length ? <p className="empty">Nothing yet. Your runs will be listed here.</p> : !visibleRuns.length ? <p className="empty">No run matches this filter.</p> : (
          <ul className="lug-runlist">
            {visibleRuns.map(r => (
              <li key={r.id} className={`${shown?.id === r.id ? 'sel' : ''} ${busyRun.has(r.id) ? 'live' : ''}`}>
                <input type="checkbox" aria-label={`Select the run of ${name(r.video) || r.id}`} disabled={busyRun.has(r.id)} checked={sel.includes(r.id)} onChange={e => { setSel(e.target.checked ? [...sel, r.id] : sel.filter(x => x !== r.id)); setConfirmDel(false) }} />
                <div>
                  <b>{name(r.video) || r.id}</b>
                  <div className="lug-tags">
                    <span className="kv"><em>Luggage model</em>{r.label ?? name(r.luggage ?? '') ?? '?'}</span>
                    <span className="kv"><em>People model</em>{r.request?.same_model ? 'same as luggage' : r.request?.person ? name(String(r.request.person)) : 'default'}</span>
                    <span className="kv"><em>Tracking</em>{TRK_LONG[trkOf(r)] ?? TRK[trkOf(r)] ?? 'Ours'}</span>
                    <span className={`kv alg ${algOf(r)}`}><em>Algorithm</em>{algOf(r) === 'improved' ? 'Improved' : 'Paper (baseline)'}</span>
                    <small>{r.started}</small>
                  </div>
                  {busyRun.has(r.id) && <div className="meter lug-livebar"><i style={{ width: `${running && res?.run === r.id ? pct ?? 3 : 3}%` }} /></div>}
                </div>
                <span className={`lug-chip ${busyRun.has(r.id) ? 'running' : r.state === 'ok' ? (count(r) ? 'alarm' : 'done') : r.state === 'unfinished' ? 'cancelled' : 'error'}`}>
                  {busyRun.has(r.id) ? `Running${running && res?.run === r.id && pct != null ? ` ${pct}%` : ''}` : r.state === 'ok' ? (count(r) ? `${count(r)} alarm${count(r) === 1 ? '' : 's'}` : 'No alarms') : r.state === 'unfinished' ? 'Not finished' : 'Failed'}
                </span>
                <div className="act">
                  <button className="secondary sm" onClick={() => open(r)}>Open</button>
                  {r.request && <button className="secondary sm" disabled={running} title="Same settings, same algorithm" onClick={() => again(r.request)}>Run again</button>}
                  {r.request && <button className="secondary sm" disabled={running} title="Same settings, the other algorithm" onClick={() => again(r.request, algOf(r) === 'improved' ? 'paper' : 'improved')}>As {algOf(r) === 'improved' ? 'Paper' : 'Improved'}</button>}
                  <button className="ghost sm" onClick={() => del(r)} aria-label="Delete this run"><Icon name="trash" size={13} /></button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>
      {trkInfo && <TrackingInfo onClose={() => setTrkInfo(false)} />}
      {pickVideo && <FileBrowser title="Choose the video" start={video || undefined} onPick={p => { setVideo(p); setPickVideo(false) }} onClose={() => setPickVideo(false)} />}
      {pickModel && <FileBrowser title="Choose the weights" fileExts=".pt" onPick={p => { setCustom(p); setPickModel(false) }} onClose={() => setPickModel(false)} />}
    </div>
  )
}
