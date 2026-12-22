import { useEffect, useState } from 'react'
import { api } from './api'
import { SessionPanel } from './components/SessionPanel'
import { Icon } from './components/ui'
import { InstallDialog } from './components/InstallDialog'
import { Compare } from './pages/Compare'
import { Models } from './pages/Models'
import { Export } from './pages/Export'
import { Label } from './pages/Label'
import { AutoLabel } from './pages/AutoLabel'
import { SmallObjects } from './pages/SmallObjects'
import { applyTheme, initialTheme, type Theme } from './theme'
import { RunView, SavedRuns, useSavedRuns } from './pages/Runs'
import { Train } from './pages/Train'
import { Guide } from './pages/Guide'
import { Datasets } from './pages/Datasets'
import { Luggage } from './pages/Luggage'
import { Utilities } from './pages/Utilities'
import type { Family, InstallRequest, ServerInfo, WeightFile } from './types'

type Page = 'inference' | 'train' | 'compare' | 'small' | 'models' | 'export' | 'label' | 'autolabel' | 'guide' | 'datasets' | 'luggage' | 'utilities'

function parseHash(): { page: Page; run: string | null; run2: string | null } {
  // #/live and #/runs/<id> are the old addresses of the Inference page and of a saved run on it
  const m = location.hash.match(/^#\/(inference|live|runs|train|compare|small|models|export|label|autolabel|guide|datasets|luggage|utilities)(?:\/([^/]+))?(?:\/([^/]+))?$/)
  if (!m) return { page: 'inference', run: null, run2: null }
  const page = (['live', 'runs'].includes(m[1]) ? 'inference' : m[1]) as Page
  return { page, run: m[2] ? decodeURIComponent(m[2]) : null, run2: m[3] ? decodeURIComponent(m[3]) : null }
}

export default function App() {
  const [info, setInfo] = useState<ServerInfo | null>(null)
  const [families, setFamilies] = useState<Family[]>([])
  const [weights, setWeights] = useState<WeightFile[]>([])
  const [slots, setSlots] = useState<string[]>(['a'])
  const [titles, setTitles] = useState<Record<string, string>>({})
  const [err, setErr] = useState('')
  const [attach, setAttach] = useState<Record<string, string>>({})
  const [ready, setReady] = useState(false)
  const [route, setRoute] = useState(parseHash)
  const [visitedCmp, setVisitedCmp] = useState(route.page === 'compare')
  const [visitedSmall, setVisitedSmall] = useState(route.page === 'small')
  const [visitedModels, setVisitedModels] = useState(route.page === 'models')
  const [visitedExport, setVisitedExport] = useState(route.page === 'export')
  const [visitedLabel, setVisitedLabel] = useState(route.page === 'label')
  const [visitedAuto, setVisitedAuto] = useState(route.page === 'autolabel')
  const [labelReq, setLabelReq] = useState<{ path: string; sug?: string; pic?: { split: string; name: string }; n: number } | null>(null)
  const [webReq, setWebReq] = useState(0)                                     // Auto-label → Datasets, Pictures from the web
  const [autoReq, setAutoReq] = useState<{ ref: string; classes: string[]; words?: Record<string, string>; n: number } | null>(null)   // and back, with the new pictures
  const [visitedTrain, setVisitedTrain] = useState(route.page === 'train')
  const [visitedGuide, setVisitedGuide] = useState(route.page === 'guide')
  const [visitedData, setVisitedData] = useState(route.page === 'datasets')
  const [visitedLug, setVisitedLug] = useState(route.page === 'luggage')
  const [visitedUt, setVisitedUt] = useState(route.page === 'utilities')
  const [install, setInstall] = useState<{ req: InstallRequest; title: string; hidden: boolean } | null>(null)
  const [libVersion, setLibVersion] = useState(0)
  const [pick, setPick] = useState<{ model: string; path?: string; n: number } | null>(null)
  const [theme, setTheme] = useState<Theme>(initialTheme)
  useEffect(() => applyTheme(theme), [theme])
  const [runIds, setRunIds] = useState<Record<string, string | null>>({})
  const saved = useSavedRuns(route.page === 'inference', Object.values(runIds).filter(Boolean).length)

  const go = (page: Page, run: string | null = null, run2: string | null = null) => {
    location.hash = `#/${page}${run ? '/' + encodeURIComponent(run) : run2 ? '/-' : ''}${run2 ? '/' + encodeURIComponent(run2) : ''}`
  }
  useEffect(() => {
    const on = () => setRoute(parseHash())
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  useEffect(() => { if (route.page === 'compare') setVisitedCmp(true); if (route.page === 'small') setVisitedSmall(true); if (route.page === 'models') setVisitedModels(true); if (route.page === 'export') setVisitedExport(true); if (route.page === 'label') setVisitedLabel(true); if (route.page === 'autolabel') setVisitedAuto(true); if (route.page === 'train') setVisitedTrain(true); if (route.page === 'guide') setVisitedGuide(true); if (route.page === 'datasets') setVisitedData(true); if (route.page === 'luggage') setVisitedLug(true); if (route.page === 'utilities') setVisitedUt(true) }, [route.page])

  const reload = () => Promise.all([api.models(), api.weights()]).then(([m, w]) => { setFamilies(m); setWeights(w); setLibVersion(v => v + 1) }).catch(() => undefined)
  const useModel = (model: string, path?: string) => { setPick({ model, path, n: Date.now() }); setInstall(null); go('inference') }
  useEffect(() => {
    Promise.all([api.info(), api.models(), api.weights(), api.sessions()])
      .then(([i, m, w, ss]) => {
        setInfo(i); setFamilies(m); setWeights(w)
        // a reload picks up sessions that are still running on the server
        const running = ss.filter(s => !['stopped', 'finished', 'error'].includes(s.status)).slice(0, 2)
        setAttach(Object.fromEntries(running.map((s, k) => [k ? 'b' : 'a', s.id])))
        if (running.length === 2) setSlots(['a', 'b'])
      })
      .catch(e => setErr(`Cannot reach the AllYolo server: ${e.message}. Start it with: allyolo serve`))
      .finally(() => setReady(true))
  }, [])

  const two = slots.length === 2
  const viewing = route.page === 'inference' && !!route.run
  const gpu = info && (info.gpus.length ? info.gpus.map(g => g.name).join(', ') : 'CPU only')
  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden>
            <path d="M3 8V4h4M17 4h4v4M21 16v4h-4M7 20H3v-4" stroke="#fff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            <rect x="8" y="8.5" width="8" height="7" rx="1" fill="#FF6A52" />
          </svg>
          <b>AllYolo</b>
        </div>
        <nav className="tabs" aria-label="Pages">
          <button className={route.page === 'inference' ? 'on' : ''} onClick={() => go('inference')}><Icon name="pulse" size={16} /><span className="tl">Inference</span></button>
          <button className={route.page === 'train' ? 'on' : ''} onClick={() => go('train')}><Icon name="wand" size={16} /><span className="tl">Train</span></button>
          <button className={route.page === 'compare' ? 'on' : ''} onClick={() => go('compare', route.page === 'compare' ? route.run : null, route.page === 'compare' ? route.run2 : null)}><Icon name="compare" size={16} /><span className="tl">Compare</span></button>
          <button className={route.page === 'models' ? 'on' : ''} onClick={() => go('models')}><Icon name="model" size={16} /><span className="tl">Models</span></button>
          <button className={route.page === 'export' ? 'on' : ''} onClick={() => go('export')}><Icon name="bolt" size={16} /><span className="tl">Convert</span></button>
          <button className={route.page === 'label' ? 'on' : ''} onClick={() => go('label')}><Icon name="tag" size={16} /><span className="tl">Manual label</span></button>
          <button className={route.page === 'autolabel' ? 'on' : ''} onClick={() => go('autolabel')}><Icon name="spark" size={16} /><span className="tl">Auto-label</span></button>
          <button className={route.page === 'small' ? 'on' : ''} onClick={() => go('small', route.page === 'small' ? route.run : null, route.page === 'small' ? route.run2 : null)}><Icon name="small" size={16} /><span className="tl">Small objects</span></button>
          <button className={route.page === 'luggage' ? 'on' : ''} onClick={() => go('luggage')}><Icon name="bag" size={16} /><span className="tl">Luggage</span></button>
          <button className={route.page === 'datasets' ? 'on' : ''} onClick={() => go('datasets')}><Icon name="data" size={16} /><span className="tl">Datasets</span></button>
          <button className={route.page === 'utilities' ? 'on' : ''} onClick={() => go('utilities')}><Icon name="video" size={16} /><span className="tl">Utilities</span></button>
          <button className={route.page === 'guide' ? 'on' : ''} onClick={() => go('guide')}><Icon name="book" size={16} /><span className="tl">Guide</span></button>
        </nav>
        <span className="spacer" />
        {route.page === 'inference' && !viewing && two && <span className="vs">{Object.values(titles).join('  vs  ')}</span>}
        {route.page === 'inference' && !viewing && two && runIds.a && runIds.b && (
          <>
            <button className="bar-btn hot" onClick={() => go('compare', runIds.a!, runIds.b!)}>Open the report</button>
            <button className="bar-btn" onClick={() => go('small', runIds.a!, runIds.b!)}>Small objects</button>
          </>
        )}
        {route.page === 'inference' && !viewing && (
          <>
            <button className="bar-btn icon" onClick={() => document.getElementById('saved-runs')?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
              title="Saved runs: play back an earlier run" aria-label={`Saved runs${saved.runs ? ` (${saved.runs.length})` : ''}`}>
              <Icon name="grid" size={16} />{saved.runs ? <i className="bar-count">{saved.runs.length}</i> : null}
            </button>
            <button className="bar-btn" onClick={() => setSlots(two ? ['a'] : ['a', 'b'])}>
              {two ? 'Close comparison' : 'Compare models'}
            </button>
          </>
        )}
        <button className="bar-btn theme" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label={theme === 'dark' ? 'Switch to the light theme' : 'Switch to the dark theme'} title={theme === 'dark' ? 'Light theme' : 'Dark theme'}>
          <Icon name={theme === 'dark' ? 'sun' : 'moon'} size={16} />
        </button>
        {gpu && <span className="gpu"><i className={info!.gpus.length ? 'on' : ''} />{gpu}</span>}
      </header>
      {err && <p className="error banner" role="alert">{err}</p>}
      {viewing && (
        <div className="page-runs">
          <RunView id={route.run!} active={route.page === 'inference'} runs={saved.runs} onSelect={id => go('inference', id)} onBack={() => go('inference')} onCompare={id => go('compare', id)} />
        </div>
      )}
      <div className={`slots ${two ? 'two' : ''}`} hidden={route.page !== 'inference' || viewing}>
        {ready && slots.map(s => (
          <SessionPanel
            key={s}
            slot={s}
            attachId={attach[s]}
            families={families}
            weights={weights}
            info={info}
            compact={two}
            onGo={page => go(page)}
            onOpenRun={id => go('inference', id)}
            pick={pick}
            onInstall={(family, model) => setInstall({ req: { family, models: [model] }, title: families.find(f => f.family === family)?.title ?? family, hidden: false })}
            onRunId={id => setRunIds(x => (x[s] === id ? x : { ...x, [s]: id }))}
            onTitle={t => setTitles(x => (x[s] === t ? x : { ...x, [s]: t }))}
          />
        ))}
      </div>
      {visitedTrain && (
        <div className="page-runs" hidden={route.page !== 'train'}>
          <Train active={route.page === 'train'} families={families} weights={weights} info={info} onUse={useModel}
            onInstall={(family, model) => setInstall({ req: { family, models: [model] }, title: families.find(f => f.family === family)?.title ?? family, hidden: false })} />
        </div>
      )}
      {route.page === 'inference' && !viewing && (
        <SavedRuns runs={saved.runs} err={saved.err} load={saved.load} busy={saved.busy} onOpen={id => go('inference', id)} onCompare={id => go('compare', id)} />
      )}
      {visitedCmp && (
        <div className="page-runs" hidden={route.page !== 'compare'}>
          <Compare active={route.page === 'compare'} a={route.run === '-' ? null : route.run} b={route.run2} onChange={(x, y) => go('compare', x, y)} onSmall={(x, y) => go('small', x, y)} />
        </div>
      )}
      {visitedData && (
        <div className="page-runs" hidden={route.page !== 'datasets'}>
          <Datasets active={route.page === 'datasets'} families={families} info={info} onTrain={() => go('train')} webReq={webReq}
            onAutoLabel={(ref, classes, words) => { setAutoReq({ ref, classes, words, n: Date.now() }); go('autolabel') }} />
        </div>
      )}
      {visitedLug && (
        <div className="page-runs" hidden={route.page !== 'luggage'}>
          <Luggage active={route.page === 'luggage'} weights={weights} info={info} />
        </div>
      )}
      {visitedAuto && (
        <div className="page-runs" hidden={route.page !== 'autolabel'}>
          <AutoLabel active={route.page === 'autolabel'} info={info} onTrain={() => go('train')} openReq={autoReq} onWeb={() => { setWebReq(Date.now()); go('datasets') }} onLabel={(path, sug, pic) => { setLabelReq({ path, sug, pic, n: Date.now() }); go('label') }} />
        </div>
      )}
      {visitedUt && (
        <div className="page-runs" hidden={route.page !== 'utilities'}>
          <Utilities active={route.page === 'utilities'} />
        </div>
      )}
      {visitedGuide && (
        <div className="page-runs" hidden={route.page !== 'guide'}>
          <Guide active={route.page === 'guide'} families={families} onUse={m => useModel(m)} />
        </div>
      )}
      {visitedModels && (
        <div className="page-runs" hidden={route.page !== 'models'}>
          <Models active={route.page === 'models'} version={libVersion} families={families} onLuggage={() => go('luggage')} onInstall={(req, title) => setInstall({ req, title, hidden: false })} onUse={useModel} />
        </div>
      )}
      {visitedExport && (
        <div className="page-runs" hidden={route.page !== 'export'}>
          <Export active={route.page === 'export'} families={families} weights={weights} info={info} onReload={reload} onUse={useModel} />
        </div>
      )}
      {visitedLabel && (
        <div className="page-runs" hidden={route.page !== 'label'}>
          <Label openReq={labelReq} active={route.page === 'label'} families={families} weights={weights} info={info} />
        </div>
      )}
      {install && (
        <InstallDialog
          key={JSON.stringify(install.req)}
          req={install.req}
          title={install.title}
          hidden={install.hidden}
          onHide={() => setInstall(x => (x ? { ...x, hidden: true } : x))}
          onShow={() => setInstall(x => (x ? { ...x, hidden: false } : x))}
          onClose={changed => { setInstall(null); if (changed) reload() }}
          onUse={model => { reload(); useModel(model) }}
        />
      )}
      {visitedSmall && (
        <div className="page-runs" hidden={route.page !== 'small'}>
          <SmallObjects active={route.page === 'small'} a={route.run === '-' ? null : route.run} b={route.run2} onChange={(x, y) => go('small', x, y)} />
        </div>
      )}
    </div>
  )
}
