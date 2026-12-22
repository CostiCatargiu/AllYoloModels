import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import type { InstallInfo, InstallRequest, InstallStep, LibFamily } from '../types'
import { Icon, Toggle } from './ui'
import { LogView } from './LogView'

function Mark({ state }: { state: InstallStep['state'] }) {
  if (state === 'done') return <span className="mark done"><Icon name="check" size={14} /></span>
  if (state === 'error') return <span className="mark error"><Icon name="x" size={14} /></span>
  if (state === 'active') return <span className="mark active" aria-label="in progress" />
  return <span className="mark" />
}

/**
 * Install a model family, or only some of its weights: first a list of what will happen, then live progress.
 * The work runs on the server, so closing the browser tab does not stop it.
 */
export function InstallDialog(p: {
  req: InstallRequest
  title: string
  hidden: boolean
  onHide: () => void
  onShow: () => void
  onClose: (changed: boolean) => void
  onUse?: (model: string) => void
}) {
  const [req, setReq] = useState<InstallRequest>(p.req)
  const [fam, setFam] = useState<LibFamily | null>(null)
  const [plan, setPlan] = useState<{ warnings: string[]; steps: { key: string; title: string; detail: string }[] } | null>(null)
  const [planErr, setPlanErr] = useState('')
  const [info, setInfo] = useState<InstallInfo | null>(null)
  const [starting, setStarting] = useState(false)
  const [pySel, setPySel] = useState('')          // '' = automatic, 'download', a path, or '__other__'
  const [pyOther, setPyOther] = useState('')
  const [pythons, setPythons] = useState<{ path: string; version: string; source: string }[]>([])
  const python = pySel === '__other__' ? pyOther : pySel
  const log = useRef<string[]>([])
  const cursor = useRef(0)

  useEffect(() => { api.library().then(l => setFam(l.find(f => f.family === p.req.family) ?? null)).catch(() => undefined) }, [p.req.family])

  useEffect(() => {
    if (fam?.python_max) api.pythons(fam.python_max).then(setPythons).catch(() => undefined)
  }, [fam?.python_max])

  const key = JSON.stringify({ ...req, python })
  useEffect(() => {
    if (info) return
    let dead = false
    setPlan(null)
    setPlanErr('')
    api.installPlan({ ...req, python: python.trim() || undefined })
      .then(x => !dead && setPlan(x))
      .catch(e => !dead && setPlanErr((e as Error).message))
    return () => { dead = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, !!info])

  // follow the install on the server
  const id = info?.id
  const running = info?.state === 'running'
  useEffect(() => {
    if (!id || !running) return
    let dead = false
    const tick = async () => {
      try {
        const d = await api.installGet(id, cursor.current)
        if (dead) return
        cursor.current = d.log_n
        log.current = [...log.current, ...d.log].slice(-4000)
        setInfo(d)
      } catch { /* the server may be busy; the next poll tries again */ }
    }
    const t = window.setInterval(tick, 600)
    return () => { dead = true; window.clearInterval(t) }
  }, [id, running])

  const begin = async () => {
    setStarting(true)
    try {
      log.current = []
      cursor.current = 0
      setInfo(await api.install({ ...req, python: python.trim() || undefined }))
    } catch (e) {
      setPlanErr((e as Error).message)
    } finally {
      setStarting(false)
    }
  }
  const cancel = async () => { if (info) setInfo(await api.installCancel(info.id).catch(() => info)) }

  const done = info?.state === 'done'
  const failed = info?.state === 'error' || info?.state === 'cancelled'
  const current = info?.steps.find(s => s.state === 'active')
  const overall = info ? info.steps.filter(s => s.state === 'done').length / info.steps.length : 0
  const toggle = (m: string) => setReq(r => ({ ...r, models: r.models?.includes(m) ? r.models.filter(x => x !== m) : [...(r.models ?? []), m] }))
  const picks = fam?.weights ? [...new Map(fam.weights.filter(w => w.kind === 'inference').map(w => [w.model, w])).values()] : []
  const hasTraining = !!fam?.weights?.some(w => w.kind === 'training')
  const alreadyDone = planErr.startsWith('Everything for this is already installed')

  if (p.hidden) {
    return (
      <button className="install-pill" onClick={p.onShow} aria-label={`Show the ${p.title} installation`}>
        {running ? <span className="mark active" /> : done ? <span className="mark done"><Icon name="check" size={14} /></span> : <span className="mark error"><Icon name="x" size={14} /></span>}
        <span>{running ? `Installing ${p.title}${current ? `: ${current.title}` : ''}` : done ? `${p.title} is ready` : `${p.title} failed`}</span>
      </button>
    )
  }

  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label={`Install ${p.title}`}>
      <div className={`boot install ${failed ? 'failed' : ''}`}>
        <header>
          <h2>{done ? `${p.title} is ready` : failed ? (info?.state === 'cancelled' ? 'Installation cancelled' : `${p.title} did not install`) : info ? `Installing ${p.title}` : `Install ${p.title}`}</h2>
          <p>
            {done ? 'You can pick it in the model list on the Inference page.'
              : failed ? 'The step that stopped is marked below. Fix the cause and press Try again, nothing is done twice.'
              : info ? 'This runs on the server, so you can hide this window or close the tab. Large downloads take a few minutes.'
              : 'Everything goes into this project’s folders (repos, envs, weights). Nothing else on this computer is changed.'}
          </p>
        </header>

        {!info && (
          <>
            {picks.length > 0 && (
              <div className="plan-weights">
                <b>Weights to download</b>
                <div className="chips">
                  {picks.map(w => {
                    const have = fam!.weights!.filter(x => x.model === w.model && x.kind === 'inference').every(x => x.exists)
                    return (
                      <button key={w.model} className={`chip ${req.models?.includes(w.model) ? 'sel' : ''}`} disabled={have} onClick={() => toggle(w.model)}
                        title={have ? 'Already on this computer' : 'Download'}>
                        {have && <Icon name="check" size={12} />} {w.model}
                      </button>
                    )
                  })}
                </div>
                {hasTraining && (
                  <Toggle label="Also the training versions (needed to fine-tune)" checked={!!req.training} onChange={v => setReq(r => ({ ...r, training: v }))} />
                )}
              </div>
            )}
            {plan && (
              <ol className="steps">
                {plan.steps.map(s => (
                  <li key={s.key} className="pending">
                    <Mark state="pending" />
                    <div className="what"><div className="row"><b>{s.title}</b></div>{s.detail && <p className="detail">{s.detail}</p>}</div>
                  </li>
                ))}
              </ol>
            )}
            {!plan && !planErr && <p className="empty">Working out what is needed…</p>}
            {plan?.warnings.map(w => <p key={w} className="notice">{w}</p>)}
            {planErr && (alreadyDone ? <p className="notice">{planErr}</p> : <p className="error" role="alert">{planErr}</p>)}
            {fam?.python_max && (
              <div className="field">
                <label htmlFor="py-sel">Python to build it with <small>({fam.title} needs Python {fam.python_max} or older)</small></label>
                <select id="py-sel" value={pySel} onChange={e => setPySel(e.target.value)}>
                  <option value="">Automatic (recommended)</option>
                  {pythons.map(x => <option key={x.path} value={x.path}>Python {x.version} · {x.path}{x.source === 'this computer' ? '' : ` · ${x.source}`}</option>)}
                  <option value="download">Download Python {fam.python_max} into this project</option>
                  <option value="__other__">Another Python, by path…</option>
                </select>
                {pySel === '__other__' && <input value={pyOther} placeholder="/usr/bin/python3.10" onChange={e => setPyOther(e.target.value)} />}
              </div>
            )}
            {fam?.notes && <p className="hint">{fam.notes}</p>}
          </>
        )}

        {info && (
          <>
            <ol className="steps">
              {info.steps.map(s => (
                <li key={s.key} className={s.state}>
                  <Mark state={s.state} />
                  <div className="what">
                    <div className="row">
                      <b>{s.title}</b>
                      {s.secs !== null && s.state === 'done' && s.secs >= 1 && <span className="took">{s.secs < 90 ? `${Math.round(s.secs)} s` : `${Math.round(s.secs / 60)} min`}</span>}
                    </div>
                    {s.detail && <p className="detail">{s.detail}</p>}
                    {s.state === 'active' && (
                      s.progress !== null ? (
                        <div className="meter" role="progressbar" aria-valuenow={Math.round(s.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
                          <i style={{ width: `${Math.max(2, s.progress * 100)}%` }} />
                          <span>{Math.round(s.progress * 100)}%</span>
                        </div>
                      ) : (
                        <div className="meter busy" role="progressbar" aria-label="working"><i /></div>
                      )
                    )}
                  </div>
                </li>
              ))}
            </ol>
            {running && <p className="hint tight">{Math.round(overall * 100)}% of the steps done, {Math.round(info.seconds)} s so far.</p>}
            {info.warnings.map(w => <p key={w} className="notice">{w}</p>)}
            {info.error && failed && <pre className="boot-error">{info.error.slice(-800)}</pre>}
            <details className="logbox" open={failed}>
              <summary>Output{log.current.length ? ` (${log.current.length} lines)` : ''}</summary>
              <LogView lines={log.current} version={info?.log_n} maxHeight={220}
                summary={() => [`${p.title}: ${info?.state}`, ...(info?.steps ?? []).map(s => `- ${s.title}: ${s.state}${s.detail ? ` (${s.detail})` : ''}`), info?.error ? `Error: ${info.error}` : ''].filter(Boolean).join('\n')} />
            </details>
          </>
        )}

        <footer>
          {!info && (
            <>
              <button className="secondary" onClick={() => p.onClose(false)}>{alreadyDone ? 'Close' : 'Cancel'}</button>
              <span className="spacer" />
              <button className="primary" disabled={!plan || starting} onClick={begin}>{starting ? 'Starting…' : 'Install'}</button>
            </>
          )}
          {info && running && (
            <>
              <button className="danger" onClick={cancel}>Cancel</button>
              <span className="spacer" />
              <button className="secondary" onClick={p.onHide}>Hide this</button>
            </>
          )}
          {info && done && (
            <>
              <span className="spacer" />
              {p.onUse && req.models?.[0] && <button className="secondary" onClick={() => p.onUse!(req.models![0])}>Use {req.models[0]}</button>}
              <button className="primary" onClick={() => p.onClose(true)}>Done</button>
            </>
          )}
          {info && failed && (
            <>
              <button className="secondary" onClick={() => p.onClose(true)}>Close</button>
              <span className="spacer" />
              <button className="primary" onClick={() => { setInfo(null); log.current = []; cursor.current = 0 }}>Try again</button>
            </>
          )}
        </footer>
      </div>
    </div>
  )
}
