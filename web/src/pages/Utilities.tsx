import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { FileBrowser } from '../components/FileBrowser'
import { VideoPreview } from '../components/VideoPreview'
import { Icon } from '../components/ui'
import { CutEditor, tc, type Section } from '../components/CutEditor'

type Op = 'preview' | 'cut' | 'merge' | 'grid'
interface ToolJob { id: string; op: Op; title: string; status: 'running' | 'done' | 'failed' | 'stopped'; progress: number; output: string; outputs: string[]; inputs: string[]; error: string | null; started: number; finished: number | null; log: string }
interface OutFile { path: string; name: string; size: number; mtime: number }

const name = (p: string) => p.split('/').pop() || p
const mb = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`)
const PLAYABLE = /\.(mp4|webm|m4v|mov)$/i
const post = <T,>(url: string, body: unknown) =>
  fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(async r => {
    if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail ?? m } catch { /* */ } throw new Error(m) }
    return r.json() as Promise<T>
  })
const getj = <T,>(url: string) => fetch(url).then(r => { if (!r.ok) throw new Error(r.statusText); return r.json() as Promise<T> })

function Seg<T extends string>({ value, options, onChange, label }: { value: T; options: { v: T; text: string }[]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="seg" role="radiogroup" aria-label={label}>
      {options.map(o => <button key={o.v} type="button" role="radio" aria-checked={value === o.v} className={value === o.v ? 'on' : ''} onClick={() => onChange(o.v)}>{o.text}</button>)}
    </div>
  )
}

/** One video picked with the folder browser. */
function PickOne({ value, onChange, label = 'Video' }: { value: string; onChange: (v: string) => void; label?: string }) {
  const [open, setOpen] = useState(false)
  const [txt, setTxt] = useState(value)
  useEffect(() => setTxt(value), [value])
  const commit = () => { if (txt.trim() !== value) onChange(txt.trim()) }
  return (
    <div className="xf">
      <label>{label}</label>
      <div className="ut-pick">
        <input value={txt} placeholder="Choose a video, or paste its path and press Enter" onChange={e => setTxt(e.target.value)} onBlur={commit}
          onKeyDown={e => { if (e.key === 'Enter') { commit(); (e.target as HTMLInputElement).blur() } }} spellCheck={false} />
        <button className="secondary" onClick={() => setOpen(true)}><Icon name="folder" size={14} /> Browse…</button>
      </div>
      {open && <FileBrowser title={`Choose the ${label.toLowerCase()}`} start={value || undefined} onPick={v => { onChange(v); setOpen(false) }} onClose={() => setOpen(false)} />}
    </div>
  )
}

/** An ordered list of videos, with titles for the grid. */
function PickMany({ items, setItems, titles, setTitles }: { items: string[]; setItems: (v: string[]) => void; titles?: Record<string, string>; setTitles?: (t: Record<string, string>) => void }) {
  const [open, setOpen] = useState<'file' | 'folder' | null>(null)
  const [err, setErr] = useState('')
  const move = (i: number, d: number) => { const a = [...items]; const j = i + d; if (j < 0 || j >= a.length) return; [a[i], a[j]] = [a[j], a[i]]; setItems(a) }
  const addFolder = (dir: string) => api.fs(dir).then(l => {
    const f = l.entries.filter(e => e.type === 'video').map(e => `${l.path}/${e.name}`)
    if (!f.length) { setErr(`No videos in ${name(dir)}.`); return }
    setErr(''); setItems([...items, ...f.filter(x => !items.includes(x))].slice(0, 16))
  }).catch(e => setErr((e as Error).message))
  return (
    <div className="xf">
      <label>Videos, in order ({items.length}/16)</label>
      {items.length ? (
        <ol className="ut-list">
          {items.map((p, i) => (
            <li key={p}>
              <span className="ut-n">{i + 1}</span>
              <span className="ut-name" title={p}>{name(p)}</span>
              {titles && setTitles && <input className="ut-title" value={titles[p] ?? ''} placeholder="Title on the video" onChange={e => setTitles({ ...titles, [p]: e.target.value })} />}
              <button className="ghost sm" aria-label="Move up" disabled={i === 0} onClick={() => move(i, -1)}>↑</button>
              <button className="ghost sm" aria-label="Move down" disabled={i === items.length - 1} onClick={() => move(i, 1)}>↓</button>
              <button className="ghost sm" aria-label={`Remove ${name(p)}`} onClick={() => setItems(items.filter(x => x !== p))}><Icon name="x" size={12} /></button>
            </li>
          ))}
        </ol>
      ) : <p className="hint">No videos yet.</p>}
      <div className="ut-row">
        <button className="secondary sm" disabled={items.length >= 16} onClick={() => setOpen('file')}><Icon name="plus" size={12} /> Add a video…</button>
        <button className="secondary sm" disabled={items.length >= 16} onClick={() => setOpen('folder')}><Icon name="folder" size={12} /> Add all videos of a folder…</button>
        {items.length > 0 && <button className="ghost sm" onClick={() => setItems([])}>Remove all</button>}
      </div>
      {err && <p className="error">{err}</p>}
      {open === 'file' && <FileBrowser title="Add a video" start={items[items.length - 1]} onPick={v => { if (!items.includes(v)) setItems([...items, v]); setOpen(null) }} onClose={() => setOpen(null)} />}
      {open === 'folder' && <FileBrowser title="Choose a folder of videos" folderOnly folderLabel="Add every video in this folder" start={items[0]} onPick={d => { addFolder(d); setOpen(null) }} onClose={() => setOpen(null)} />}
    </div>
  )
}

/** Where the result goes: blank = the utilities folder with an automatic name. */
function SaveAs({ value, onChange, folder }: { value: string; onChange: (v: string) => void; folder: string }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="xf">
      <label>Save as</label>
      <div className="ut-pick">
        <input value={value} placeholder="Automatic name in the utilities folder" onChange={e => onChange(e.target.value)} spellCheck={false} />
        <button className="secondary" onClick={() => setOpen(true)}><Icon name="folder" size={14} /> Folder…</button>
      </div>
      <p className="hint">Leave empty to save in {folder || 'the utilities folder'}. A name without .mp4 gets it added.</p>
      {open && <FileBrowser title="Save the result in" folderOnly folderLabel="Save here" start={value || undefined} onPick={d => { onChange(`${d}/${name(value) && value.includes('.') ? name(value) : 'result.mp4'}`); setOpen(false) }} onClose={() => setOpen(false)} />}
    </div>
  )
}

export function Utilities({ active }: { active: boolean }) {
  const [op, setOp] = useState<Op>('cut')
  const [jobs, setJobs] = useState<ToolJob[]>([])
  const [outs, setOuts] = useState<OutFile[]>([])
  const [folder, setFolder] = useState('')
  const [hasFf, setHasFf] = useState(true)
  const [err, setErr] = useState('')
  const [show, setShow] = useState<string | null>(null)
  const [mine, setMine] = useState<Partial<Record<Op, string>>>({})
  const viewer = useRef<HTMLDivElement>(null)
  const [copies, setCopies] = useState<Record<string, string>>({})

  // inputs per tool
  const [pv, setPv] = useState('')
  const [cutIn, setCutIn] = useState('')
  const [secs, setSecs] = useState<Section[]>([])
  const [sel, setSel] = useState<Section | null>(null)
  const [join, setJoin] = useState(false)
  const [fast, setFast] = useState(false)
  const [mergeIn, setMergeIn] = useState<string[]>([])
  const [gridIn, setGridIn] = useState<string[]>([])
  const [titles, setTitles] = useState<Record<string, string>>({})
  const [cols, setCols] = useState('auto')
  const [cell, setCell] = useState('640')
  const [labels, setLabels] = useState(true)
  const [until, setUntil] = useState<'longest' | 'shortest'>('longest')
  const [out, setOut] = useState('')

  const load = useCallback(() => {
    getj<ToolJob[]>('/api/tools/jobs').then(setJobs).catch(() => undefined)
    getj<{ folder: string; files: OutFile[]; ffmpeg: boolean }>('/api/tools/outputs').then(r => { setOuts(r.files); setFolder(r.folder); setHasFf(r.ffmpeg) }).catch(() => undefined)
  }, [])
  useEffect(() => { if (active) load() }, [active, load])
  const running = jobs.some(j => j.status === 'running')
  useEffect(() => {
    if (!running) return
    const t = window.setInterval(load, 1000)
    return () => window.clearInterval(t)
  }, [running, load])
  // remember finished playable copies
  useEffect(() => {
    const c: Record<string, string> = {}
    for (const j of jobs) if (j.op === 'preview' && j.status === 'done') c[j.inputs[0]] = j.output
    if (Object.keys(c).some(k => copies[k] !== c[k])) setCopies(x => ({ ...x, ...c }))
  }, [jobs, copies])

  const run = (body: Record<string, unknown>) => {
    setErr('')
    post<ToolJob>('/api/tools/jobs', { ...body, output: body.op === 'preview' ? undefined : out.trim() || undefined })
      .then(j => { setJobs(a => [j, ...a.filter(x => x.id !== j.id)]); if (j.op !== 'preview') setMine(m => ({ ...m, [j.op]: j.id })); load() })
      .catch(e => setErr((e as Error).message))
  }
  const makeCopy = (p: string) => run({ op: 'preview', input: p })
  const watch = (p: string) => { setShow(p); window.setTimeout(() => viewer.current?.scrollIntoView({ behavior: 'smooth', block: 'center' }), 50) }
  const cur = (o: Op) => jobs.find(j => j.id === mine[o])
  const busy = (o: Op) => cur(o)?.status === 'running'
  const Status = ({ o, verb }: { o: Op; verb: string }) => {
    const j = cur(o)
    if (!j) return null
    if (j.status === 'running') return (
      <div className="ut-inline">
        <div className="ut-row"><b>{verb}… {Math.round(j.progress * 100)}%</b><span className="spacer" /><button className="secondary sm" onClick={() => stop(j.id)}>Stop</button></div>
        <div className="lug-livebar"><i style={{ width: `${Math.max(2, j.progress * 100)}%` }} /></div>
      </div>
    )
    if (j.status === 'done') return (
      <div className="ut-inline done">
        <div className="ut-row"><Icon name="check" size={14} /><b>Done.</b><span>Saved {j.outputs.length > 1 ? `${j.outputs.length} videos` : name(j.output)}</span></div>
        <div className="ut-row">{j.outputs.map((p, i) => <button key={p} className="secondary sm" onClick={() => watch(p)}><Icon name="eye" size={12} /> Watch{j.outputs.length > 1 ? ` ${i + 1}` : ''}</button>)}</div>
      </div>
    )
    return <p className="error">{j.status === 'stopped' ? 'Stopped.' : j.error || 'Failed.'}</p>
  }
  const stop = (id: string) => post('/api/tools/jobs/' + id + '/stop', {}).then(load)
  const del = (p: string) => post('/api/tools/outputs/delete', { path: p }).then(() => { if (show === p) setShow(null); load() }).catch(e => setErr((e as Error).message))

  const cutList = secs.length ? secs : sel ? [sel] : []
  const copyJob = (p: string) => jobs.find(j => j.op === 'preview' && j.inputs[0] === p && j.status === 'running')

  return (
    <div className="work utilities">
      <header className="run-head">
        <div>
          <h1>Video utilities</h1>
          <p>Preview a video, cut a part out, join several into one, or put several side by side in a grid. The results are saved as MP4 and can be used anywhere in the app.</p>
        </div>
        <span className="spacer" />
        <button className="secondary" onClick={load}><Icon name="refresh" size={15} /> Refresh</button>
      </header>
      {!hasFf && <p className="error">ffmpeg was not found on this computer, so the tools cannot run. Install it (for example: sudo apt install ffmpeg) and restart the app.</p>}

      <div className="ut-grid">
        <section className="xc">
          <Seg label="Tool" value={op} onChange={v => { setOp(v); setErr('') }}
            options={[{ v: 'preview', text: 'Preview' }, { v: 'cut', text: 'Cut' }, { v: 'merge', text: 'Merge' }, { v: 'grid', text: 'Grid' }]} />

          {op === 'preview' && <>
            <p className="hint">Look at a video before using it: size, frame rate, length, and the video itself.</p>
            <PickOne value={pv} onChange={setPv} />
            {pv && <VideoPreview path={copies[pv] ?? pv} big />}
            {pv && !PLAYABLE.test(pv) && !copies[pv] && (
              <button className="secondary" disabled={!!copyJob(pv)} onClick={() => makeCopy(pv)}><Icon name="play" size={14} /> {copyJob(pv) ? 'Making a playable copy…' : 'Make a playable copy to watch it here'}</button>
            )}
          </>}

          {op === 'cut' && <>
            <PickOne value={cutIn} onChange={v => { setCutIn(v); setSecs([]); setSel(null) }} />
            {cutIn && <CutEditor path={cutIn} copy={copies[cutIn] ?? null} copying={!!copyJob(cutIn)} onMakeCopy={() => makeCopy(cutIn)}
              sections={secs} setSections={setSecs} onSelection={setSel} />}
            {cutIn && <>
              {secs.length > 1 && (
                <div className="xf"><label>Save the sections</label>
                  <Seg label="Output" value={join ? 'join' : 'each'} onChange={v => setJoin(v === 'join')}
                    options={[{ v: 'each', text: `As ${secs.length} separate videos` }, { v: 'join', text: 'Joined into one video' }]} />
                </div>
              )}
              <label className="ut-check"><input type="checkbox" checked={fast && !(join && secs.length > 1)} disabled={join && secs.length > 1} onChange={e => setFast(e.target.checked)} /> Fast: no re-encoding (keeps the format, but cuts at the nearest keyframe, so the times are approximate)</label>
              <SaveAs value={out} onChange={setOut} folder={folder} />
              <button className="primary" disabled={!cutList.length || !hasFf || busy('cut')}
                onClick={() => run({ op: 'cut', input: cutIn, segments: cutList.map(x => [x.a, x.b]), join: join && cutList.length > 1, fast: fast && !(join && cutList.length > 1) })}>
                <Icon name="play" size={14} /> {busy('cut') ? 'Cutting…' : cutList.length > 1 ? `Cut ${cutList.length} sections` : cutList.length ? `Cut ${tc(cutList[0].a)}–${tc(cutList[0].b)}` : 'Mark a section to cut'}
              </button>
              <Status o="cut" verb="Cutting" />
            </>}
          </>}

          {op === 'merge' && <>
            <p className="hint">Join videos one after another into a single video. Videos of other sizes are fitted to the size of the first one, with black bars. Sound is not kept.</p>
            <PickMany items={mergeIn} setItems={setMergeIn} />
            <SaveAs value={out} onChange={setOut} folder={folder} />
            <button className="primary" disabled={mergeIn.length < 2 || !hasFf || busy('merge')} onClick={() => run({ op: 'merge', inputs: mergeIn })}><Icon name="play" size={14} /> {busy('merge') ? 'Merging…' : `Merge ${mergeIn.length || ''} videos`}</button>
            <Status o="merge" verb="Merging" />
          </>}

          {op === 'grid' && <>
            <p className="hint">Put videos side by side so they play at the same time, for example the same clip from several runs. Each tile can show a title.</p>
            <PickMany items={gridIn} setItems={setGridIn} titles={labels ? titles : undefined} setTitles={setTitles} />
            <div className="ut-two">
              <div className="xf"><label>Columns</label>
                <select value={cols} onChange={e => setCols(e.target.value)}>
                  <option value="auto">Automatic{gridIn.length ? ` (${Math.ceil(Math.sqrt(gridIn.length))})` : ''}</option>
                  {[1, 2, 3, 4].map(n => <option key={n} value={n}>{n}</option>)}
                </select>
              </div>
              <div className="xf"><label>Tile width</label>
                <select value={cell} onChange={e => setCell(e.target.value)}>
                  {[320, 480, 640, 960].map(n => <option key={n} value={n}>{n} px</option>)}
                </select>
              </div>
            </div>
            <div className="xf"><label>When the videos have different lengths</label>
              <Seg label="Length" value={until} onChange={setUntil} options={[{ v: 'longest', text: 'Run to the longest (others freeze)' }, { v: 'shortest', text: 'Stop at the shortest' }]} />
            </div>
            <label className="ut-check"><input type="checkbox" checked={labels} onChange={e => setLabels(e.target.checked)} /> Show a title on each tile (the file name unless you type one)</label>
            {gridIn.length > 0 && <p className="hint">Result: {(() => { const c = cols === 'auto' ? Math.ceil(Math.sqrt(gridIn.length)) : Math.min(+cols, gridIn.length); const r = Math.ceil(gridIn.length / c); return `${c} × ${r} tiles, about ${c * +cell} px wide` })()}.</p>}
            <SaveAs value={out} onChange={setOut} folder={folder} />
            <button className="primary" disabled={!gridIn.length || !hasFf || busy('grid')}
              onClick={() => run({ op: 'grid', inputs: gridIn, cols: cols === 'auto' ? 0 : +cols, cell: +cell, labels, until, titles: gridIn.map(p => titles[p] || '') })}>
              <Icon name="grid" size={14} /> {busy('grid') ? 'Making the grid…' : 'Make the grid'}
            </button>
            <Status o="grid" verb="Making the grid" />
          </>}
          {err && <p className="error">{err}</p>}
        </section>

        <section className="xc">
          <header><h2>Results</h2><span className="spacer" /></header>
          {jobs.filter(j => j.op !== 'preview' || j.status !== 'done').slice(0, 6).map(j => (
            <div key={j.id} className={`ut-job ${j.status}`}>
              <div className="ut-row">
                <b>{j.title}</b><span className="spacer" />
                {j.status === 'running' ? <><span>{Math.round(j.progress * 100)}%</span><button className="secondary sm" onClick={() => stop(j.id)}>Stop</button></>
                  : j.status === 'done' ? j.outputs.map((p, i) => <button key={p} className="secondary sm" onClick={() => watch(p)}><Icon name="eye" size={12} /> Watch{j.outputs.length > 1 ? ` ${i + 1}` : ''}</button>)
                    : <span className="ut-bad">{j.status === 'stopped' ? 'Stopped' : 'Failed'}</span>}
              </div>
              {j.status === 'running' && <div className="lug-livebar"><i style={{ width: `${Math.max(2, j.progress * 100)}%` }} /></div>}
              {j.error && j.status === 'failed' && <p className="error">{j.error}</p>}
            </div>
          ))}
          {show && (
            <div className="ut-show" ref={viewer}>
              <VideoPreview path={show} big />
              <div className="ut-row"><code title={show}>{show}</code><span className="spacer" />
                <button className="secondary sm" onClick={() => navigator.clipboard?.writeText(show)}><Icon name="copy" size={12} /> Copy path</button>
                <button className="ghost sm" onClick={() => setShow(null)}>Close</button>
              </div>
            </div>
          )}
          <h3 className="ut-h3">Saved in the utilities folder</h3>
          {outs.length ? (
            <ul className="ut-outs">
              {outs.map(f => (
                <li key={f.path} className={show === f.path ? 'on' : ''}>
                  <button className="ut-out" onClick={() => watch(f.path)} title={f.path}><Icon name="video" size={14} /> <span>{f.name}</span></button>
                  <small>{mb(f.size)}</small>
                  <button className="ghost sm" aria-label={`Delete ${f.name}`} onClick={() => del(f.path)}><Icon name="trash" size={12} /></button>
                </li>
              ))}
            </ul>
          ) : <p className="hint">Nothing yet. What you cut, merge or put in a grid appears here{folder ? ` (${folder})` : ''}.</p>}
        </section>
      </div>
    </div>
  )
}
