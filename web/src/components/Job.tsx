import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import type { InstallInfo } from '../types'
import { Icon } from './ui'
import { LogView } from './LogView'

export function Mark({ state }: { state: InstallInfo['steps'][number]['state'] }) {
  if (state === 'done') return <span className="mark done"><Icon name="check" size={14} /></span>
  if (state === 'error') return <span className="mark error"><Icon name="x" size={14} /></span>
  if (state === 'active') return <span className="mark active" aria-label="in progress" />
  return <span className="mark" />
}

/** Starts a job on the server (a conversion or a speed test) and follows it until it stops. */
export function useJob(onFinished: () => void) {
  const [info, setInfo] = useState<InstallInfo | null>(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const log = useRef<string[]>([])
  const cursor = useRef(0)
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
        if (d.state !== 'running') onFinished()
      } catch { /* the server may be busy; the next poll tries again */ }
    }
    const t = window.setInterval(tick, 600)
    return () => { dead = true; window.clearInterval(t) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, running])
  const start = async (body: Record<string, unknown>) => {
    setBusy(true)
    setErr('')
    try {
      log.current = []
      cursor.current = 0
      setInfo(await api.job(body))
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  /** Follow a job that is already running (after the page was reloaded). */
  const attach = async (jid: string) => { try { log.current = []; cursor.current = 0; setInfo(await api.installGet(jid)) } catch { /* it is gone */ } }
  const cancel = async () => { if (info) setInfo(await api.installCancel(info.id).catch(() => info)) }
  return { info, err, busy, start, attach, cancel, log, clear: () => { setInfo(null); setErr('') } }
}

export const summary = (info: InstallInfo, title: string) =>
  [`${title}: ${info.state} after ${Math.round(info.seconds)} s`, ...info.steps.map(s => `- ${s.title}: ${s.state}${s.detail ? ` (${s.detail})` : ''}`), info.error ? `Error: ${info.error}` : ''].filter(Boolean).join('\n')

export function Progress({ job, title }: { job: ReturnType<typeof useJob>; title: string }) {
  const { info } = job
  if (!info) return null
  const failed = info.state === 'error' || info.state === 'cancelled'
  const running = info.state === 'running'
  return (
    <div className={`job ${failed ? 'failed' : ''}`} aria-live="polite">
      <div className="job-head">
        <b>{running ? `${title}…` : info.state === 'done' ? `${title} finished` : info.state === 'cancelled' ? `${title} cancelled` : `${title} failed`}</b>
        <span className="took">{Math.round(info.seconds)} s</span>
        <span className="spacer" />
        {running ? <button className="secondary sm" onClick={job.cancel}>Cancel</button> : <button className="secondary sm" onClick={job.clear}>Close</button>}
      </div>
      <ol className="steps">
        {info.steps.map(s => (
          <li key={s.key} className={s.state}>
            <Mark state={s.state} />
            <div className="what">
              <div className="row"><b>{s.title}</b>{s.secs != null && <span className="took">{s.secs} s</span>}</div>
              {s.detail && <p className="detail">{s.detail}</p>}
              {s.state === 'active' && s.progress != null && <div className="meter"><i style={{ width: `${Math.round(s.progress * 100)}%` }} /></div>}
            </div>
          </li>
        ))}
      </ol>
      {info.warnings.map(w => <p key={w} className="notice">{w}</p>)}
      {info.error && <pre className="boot-error">{info.error}</pre>}
      <details open={failed}>
        <summary>Output{job.log.current.length ? ` (${job.log.current.length} lines)` : ''}</summary>
        <LogView lines={job.log.current} version={info.log_n} maxHeight={260} summary={() => summary(info, title)} />
      </details>
    </div>
  )
}

