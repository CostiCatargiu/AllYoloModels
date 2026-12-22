import { useState } from 'react'
import { HeroScene } from './HeroScene'
import { Icon } from './ui'

/** The Inference page before a run: a street camera at dusk with what a run draws on it, and the three things left to do. */
export function StartHero({ model, source, device, onGo }: { model: string; source: string; device: string; onGo: (page: 'luggage' | 'train' | 'guide' | 'models') => void }) {
  const steps = [
    { n: 1, t: 'Model', v: model || 'Choose one', ok: !!model, note: 'Left, under Model' },
    { n: 2, t: 'Source', v: source ? source.split('/').pop() || source : 'Add a video', ok: !!source, note: 'A file, a folder, a webcam or a stream' },
    { n: 3, t: 'Run', v: device === 'cpu' ? 'CPU' : `GPU ${device.split(',')[0]}`, ok: !!model && !!source, note: source && model ? 'Press Start' : 'Ready when 1 and 2 are set' },
  ]
  const [paused, setPaused] = useState(() => {
    try { const v = localStorage.getItem('allyolo.heroPaused'); if (v != null) return v === '1' } catch { /* no storage */ }
    return !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  })
  const toggle = () => { const v = !paused; setPaused(v); try { localStorage.setItem('allyolo.heroPaused', v ? '1' : '0') } catch { /* no storage */ } }
  return (
    <div className="hero">
      <div className={`hero-stage${paused ? ' paused' : ''}`}>
        <HeroScene paused={paused} />
        <i className="hero-corner tl" aria-hidden /><i className="hero-corner tr" aria-hidden /><i className="hero-corner bl" aria-hidden /><i className="hero-corner br" aria-hidden />
        <div className="hero-rec" aria-hidden><b /> EXAMPLE<em>a street camera · detection, tracking, small-object tiles</em></div>
        <button className="hero-pause" onClick={toggle} aria-pressed={paused} title={paused ? 'Play the example' : 'Pause the example'}>
          <Icon name={paused ? 'play' : 'pause'} size={14} /><span>{paused ? 'Play' : 'Pause'}</span>
        </button>
      </div>
      <div className="hero-copy">
        <h2>See what your model sees.</h2>
        <p>Run any detector, segmenter or pose model on a video, a folder, a webcam or a stream. Change confidence, classes and box style while it runs, follow objects with SORT or ByteTrack, and find small objects with tiles. Every run is saved for replay.</p>
        <div className="hero-chips">
          {['Detect', 'Segment', 'Pose', 'Classify', 'Track', 'Small objects'].map(c => <span key={c}>{c}</span>)}
        </div>
      </div>
      <ol className="hero-steps">
        {steps.map(s => (
          <li key={s.n} className={s.ok ? 'ok' : ''}>
            <i>{s.ok ? <Icon name="check" size={14} /> : s.n}</i>
            <div><small>{s.t}</small><b title={s.v}>{s.v}</b><em>{s.note}</em></div>
          </li>
        ))}
      </ol>
      <div className="hero-go">
        <button onClick={() => onGo('luggage')}><Icon name="bag" size={18} /><span><b>Unattended luggage</b><small>Alarms for bags left behind</small></span></button>
        <button onClick={() => onGo('train')}><Icon name="wand" size={18} /><span><b>Train a model</b><small>Your dataset, your classes</small></span></button>
        <button onClick={() => onGo('models')}><Icon name="model" size={18} /><span><b>Models</b><small>Install, check, add your own</small></span></button>
        <button onClick={() => onGo('guide')}><Icon name="book" size={18} /><span><b>Guide</b><small>What each setting does</small></span></button>
      </div>
    </div>
  )
}
