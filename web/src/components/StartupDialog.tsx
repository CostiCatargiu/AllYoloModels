import { useEffect, useRef } from 'react'
import type { LiveSession } from '../live'
import type { Phase } from '../types'
import { Icon } from './ui'

function Mark({ state }: { state: Phase['state'] }) {
  if (state === 'done') return <span className="mark done"><Icon name="check" size={14} /></span>
  if (state === 'error') return <span className="mark error"><Icon name="x" size={14} /></span>
  if (state === 'active') return <span className="mark active" aria-label="in progress" />
  return <span className="mark" />
}

/** Shown while a run starts: every step between Start and the first frame, with download progress and the worker's own output. */
export function StartupDialog({ live, title, onCancel, onHide, onBack }: {
  live: LiveSession
  title: string
  onCancel: () => void
  onHide: () => void
  onBack: () => void
}) {
  const logRef = useRef<HTMLPreElement>(null)
  const phases = live.phases
  const failed = live.status === 'error' || phases.some(p => p.state === 'error')
  const weights = phases.find(p => p.key === 'weights')
  const downloading = weights?.state === 'active' && weights.progress !== null
  const lines = live.log.slice(-40)

  useEffect(() => {
    const el = logRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [lines.length, live.log[live.log.length - 1]])

  const intro = failed
    ? 'It did not start. The step that failed is marked below.'
    : downloading
      ? 'This model is not on this computer yet, so it is being downloaded. That only happens once.'
      : weights?.state === 'active' && /not here|Looking/.test(weights.detail)
        ? 'Checking for the weights. If they are missing they are downloaded first.'
        : 'Getting everything ready. This usually takes a few seconds.'

  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label={`Starting ${title}`}>
      <div className={`boot ${failed ? 'failed' : ''}`}>
        <header>
          <h2>{failed ? `${title} did not start` : `Starting ${title}`}</h2>
          <p>{intro}</p>
        </header>
        <ol className="steps">
          {phases.map(p => (
            <li key={p.key} className={p.state}>
              <Mark state={p.state} />
              <div className="what">
                <div className="row">
                  <b>{p.title}</b>
                  {p.secs !== null && p.state === 'done' && <span className="took">{p.secs < 0.1 ? '' : `${p.secs} s`}</span>}
                </div>
                {p.detail && <p className="detail">{p.detail}</p>}
                {p.state === 'active' && p.progress !== null && (
                  <div className="meter" role="progressbar" aria-valuenow={Math.round(p.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
                    <i style={{ width: `${Math.max(2, p.progress * 100)}%` }} />
                    <span>{Math.round(p.progress * 100)}%</span>
                  </div>
                )}
              </div>
            </li>
          ))}
        </ol>
        {live.error && <pre className="boot-error">{live.error.slice(-700)}</pre>}
        <details className="logbox" open={failed}>
          <summary>Output from the worker{lines.length ? ` (${lines.length} lines)` : ''}</summary>
          <pre ref={logRef}>{lines.length ? lines.join('\n') : 'Nothing printed yet.'}</pre>
        </details>
        <footer>
          {failed ? (
            <button className="primary" onClick={onBack}>Back to settings</button>
          ) : (
            <>
              <button className="danger" onClick={onCancel}>Cancel</button>
              <span className="spacer" />
              <button className="secondary" onClick={onHide}>Hide this</button>
            </>
          )}
        </footer>
      </div>
    </div>
  )
}
