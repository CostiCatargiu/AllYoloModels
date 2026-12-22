import { useCallback, useEffect, useRef } from 'react'
import type { LiveSession } from '../live'
import { render } from '../draw'
import type { Display } from '../types'
import { Scrubber } from './Scrubber'
import { Icon, Pill } from './ui'

const base = (p: string) => p.split(/[\\/]/).pop() || p

export function Stage({ live, display, tick, statusKey, statusLabel, active, onStop, onDetails }: {
  live: LiveSession
  display: Display
  tick: number
  statusKey: string
  statusLabel: string
  active: boolean
  onStop: () => void
  onDetails?: () => void
}) {
  const cv = useRef<HTMLCanvasElement>(null)
  const dispRef = useRef(display)
  dispRef.current = display

  const draw = useCallback(() => {
    const c = cv.current
    const l = live.last
    if (!c || !l) return
    const classes = live.params?.classes
    render(c, l.bitmap, l.hdr, dispRef.current, {
      model: live.model,
      device: live.device,
      names: live.names,
      countClasses: classes ?? Object.keys(live.names).map(Number),
      skeleton: live.skeleton,
      task: live.task,
      minProb: live.params?.conf ?? 0,
    })
  }, [live])

  useEffect(() => {
    live.onFrame = draw
    draw()
    return () => {
      live.onFrame = null
    }
  }, [live, draw])
  useEffect(draw, [display, draw])

  const total = live.source?.total ?? null
  const seekable = !!live.source?.seekable
  const P = live.params
  const last = live.last?.hdr

  const saveFrame = () => {
    cv.current?.toBlob(b => {
      if (!b) return
      const a = document.createElement('a')
      a.href = URL.createObjectURL(b)
      a.download = `${live.model}_frame${(last?.frame ?? 0) + 1}.png`
      a.click()
      URL.revokeObjectURL(a.href)
    })
  }

  return (
    <div className="player">
      <div className="player-top">
        <b>{live.model || 'Starting…'}</b>
        {live.source && <span className="src" title={live.source.path}>{base(live.source.path)}</span>}
        <span className="spacer" />
        <Pill kind={statusKey}>{statusLabel}</Pill>
      </div>
      <div className="screen">
        <canvas ref={cv} />
        {!live.last && (
          <p className="wait">
            {live.status === 'error' ? 'The run could not start.' : live.status === 'stopped' ? 'Stopped before the first frame.' : 'Getting ready…'}
            {onDetails && <button className="link light" onClick={onDetails}>Show what is happening</button>}
          </p>
        )}
      </div>
      <div className="deck">
        <button className="round" onClick={() => live.set({ paused: !P?.paused })} disabled={!P || !active} aria-label={P?.paused ? 'Play' : 'Pause'}>
          <Icon name={P?.paused ? 'play' : 'pause'} size={18} />
        </button>
        {active && (
          <button className="deck-btn" onClick={onStop}>
            <Icon name="stop" size={14} /> Stop
          </button>
        )}
        <span className="frameno">
          <b>{last ? last.frame + 1 : '–'}</b>
          <i>{total ? `/ ${total}` : ''}</i>
          {last && last.loop > 0 && <em>loop {last.loop + 1}</em>}
        </span>
        {P?.paused && <span className="deck-note">Paused. Moving a slider re-runs this frame.</span>}
        <span className="spacer" />
        <button className="deck-btn" onClick={saveFrame} disabled={!live.last}>
          <Icon name="save" size={14} /> Save frame
        </button>
      </div>
      {total || live.perFrame.length ? (
        <Scrubber
          values={live.perFrame}
          version={tick}
          current={last?.frame ?? null}
          total={total}
          onSeek={seekable ? f => live.seek(f) : undefined}
          idle={live.task === 'classify'
            ? `Each bar is a picture, taller means the model is surer of its answer.${seekable ? ' Click to jump.' : ''}`
            : seekable ? 'Each bar is a frame, taller means more detections. Click to jump.' : 'Last 400 frames. Each bar is a frame, taller means more detections.'}
          fmt={live.task === 'classify' ? (v, f) => `Picture ${f + 1}: ${v} % sure` : undefined}
        />
      ) : null}
    </div>
  )
}
