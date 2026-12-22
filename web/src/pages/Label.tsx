import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, frameUrl, mediaUrl } from '../api'
import { FileBrowser } from '../components/FileBrowser'
import { LabelCanvas, type CanvasHandle, type Hover } from '../components/LabelCanvas'
import { CopyBtn, ExportDialog, Fname, HelpDialog, Ic, Kbd, ReasonChip, SetupDialog, reasonColor } from '../components/LabelParts'
import { Icon } from '../components/ui'
import { classColor } from '../draw'
import type { Family, LabelBox, LabelItem, LabelProject, LabelRow, QueueMeta, ServerInfo, Suggestion, SuggestionSet, WeightFile } from '../types'

const LS = 'allyolo.label'
type Saved = { sug?: string; ref?: string; split?: string; name?: string; queue?: string; sort?: 'file' | 'priority'; all?: boolean; recents?: { ref: string; name: string }[] }
const load = (): Saved => { try { return JSON.parse(localStorage.getItem(LS) || '{}') } catch { return {} } }
const keep = (patch: Record<string, unknown>) => { try { localStorage.setItem(LS, JSON.stringify({ ...load(), ...patch })) } catch { /* private mode */ } }
const typing = (t: EventTarget | null) => { const e = t as HTMLElement | null; return !!e && ((/INPUT|SELECT|TEXTAREA/.test(e.tagName) && (e as HTMLInputElement).type !== 'range' && (e as HTMLInputElement).type !== 'checkbox') || e.isContentEditable) }
const ROW = 56

type Filter = 'all' | 'todo' | 'done' | 'edited' | 'suggest'
type Save = 'saved' | 'unsaved' | 'saving' | 'error'
type Pick = 'open' | 'out' | 'queue' | 'preds' | 'txt' | null

function fmtDur(s: number) {
  if (!isFinite(s) || s <= 0) return '–'
  const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60)
  return h ? `${h} h ${m} m` : `${m} m`
}
const near = (a: LabelBox, b: LabelBox) => a.c === b.c && Math.abs(a.x - b.x) < 2e-4 && Math.abs(a.y - b.y) < 2e-4 && Math.abs(a.w - b.w) < 2e-4 && Math.abs(a.h - b.h) < 2e-4

/* ------------------------------------------------------------------ the list of pictures */
function Pictures(p: { rows: LabelRow[]; dir: string; current: string | null; hasQueue: boolean; sugs: boolean; onPick: (name: string) => void }) {
  const box = useRef<HTMLDivElement>(null)
  const [top, setTop] = useState(0)
  const [h, setH] = useState(600)
  useEffect(() => {
    const el = box.current!
    const ro = new ResizeObserver(() => setH(el.clientHeight))
    ro.observe(el)
    setH(el.clientHeight)
    return () => ro.disconnect()
  }, [])
  const at = p.rows.findIndex(r => r[0] === p.current)
  useEffect(() => {
    const el = box.current
    if (!el || at < 0) return
    if (at * ROW < el.scrollTop || (at + 1) * ROW > el.scrollTop + el.clientHeight) el.scrollTop = Math.max(0, at * ROW - el.clientHeight / 2 + ROW / 2)
  }, [at])
  const from = Math.max(0, Math.floor(top / ROW) - 4)
  const to = Math.min(p.rows.length, Math.ceil((top + h) / ROW) + 4)
  return (
    <div className="lb-list" ref={box} onScroll={e => setTop(e.currentTarget.scrollTop)} role="listbox" aria-label="Pictures">
      <div style={{ height: p.rows.length * ROW + 8, position: 'relative' }}>
        {p.rows.slice(from, to).map((r, k) => {
          const [name, n, rev, d, , ed, , reasons] = r
          const rs = reasons ? reasons.split('|').slice(0, 3) : []
          const st = ed ? 'e' : rev ? 'r' : ''
          return (
            <button key={name} role="option" aria-selected={name === p.current} className={`lb-qi ${name === p.current ? 'cur' : ''}`} style={{ top: (from + k) * ROW + 4 }} onClick={() => p.onPick(name)} title={name}>
              <span className="lb-stw">
                <img className="lb-th" loading="lazy" alt="" src={frameUrl(`${p.dir}/${name}`, 0, 96)} onError={e => { e.currentTarget.style.visibility = 'hidden' }} />
                <span className={`lb-st ${st}`} title={ed ? 'Edited' : rev ? 'Reviewed' : 'Not reviewed'}>{st === 'e' ? <Ic n="pen" s={9} w={3} /> : st === 'r' ? <Ic n="check" s={10} w={3.4} /> : null}</span>
              </span>
              <span className="lb-qt">
                <div className="lb-qn"><Fname name={name} short /></div>
                <div className="lb-qm">
                  {rs.length ? rs.map((x, i) => <span key={x}>{i ? ' · ' : ''}<span style={{ color: reasonColor(x) }}>{x.replace(/_/g, ' ')}</span></span>)
                    : p.hasQueue ? 'not flagged' : n < 0 ? 'No label file' : n === 0 ? 'No boxes' : `${n} box${n === 1 ? '' : 'es'}`}
                  {p.sugs && d > 0 ? ` · ${d} suggested` : ''}
                </div>
              </span>
            </button>
          )
        })}
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------ the page */
export function Label(p: { openReq?: { path: string; sug?: string; pic?: { split: string; name: string }; n: number } | null; active: boolean; families: Family[]; weights: WeightFile[]; info: ServerInfo | null }) {
  const [project, setProject] = useState<LabelProject | null>(null)
  const [split, setSplit] = useState('')
  const [rows, setRows] = useState<LabelRow[]>([])
  const [counts, setCounts] = useState<Record<string, number>>({})
  const [name, setName] = useState<string | null>(null)
  const [item, setItem] = useState<LabelItem | null>(null)
  const [boxes, setBoxesState] = useState<LabelBox[]>([])
  const [sel, setSel] = useState<number | null>(null)
  const [sugSel, setSugSel] = useState<number | null>(null)
  const [hover, setHover] = useState<Hover>(null)
  const [active, setActive] = useState(0)
  const [filter, setFilter] = useState<Filter>('all')
  const [query, setQuery] = useState('')
  const [reason, setReason] = useState('')
  const [save, setSave] = useState<Save>('saved')
  const [saveErr, setSaveErr] = useState('')
  const [conflict, setConflict] = useState(false)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [path, setPath] = useState(() => load().ref ?? '')
  const [pick, setPick] = useState<Pick>(null)
  const [pickedOut, setPickedOut] = useState('')
  const [dlg, setDlg] = useState<'' | 'help' | 'export' | 'setup'>('')
  const [runOpen, setRunOpen] = useState(false)
  const [sid, setSid] = useState('')
  const [conf, setConf] = useState(0.35)
  const [showMatch, setShowMatch] = useState(false)
  const [showSugs, setShowSugs] = useState(true)
  useEffect(() => { if (project && sid) keep({ sug: sid }) }, [sid, project])
  const [showOrig, setShowOrig] = useState(false)
  const [cross, setCross] = useState(true)
  const [queueId, setQueueId] = useState('')
  const [sort, setSort] = useState<'file' | 'priority'>('file')
  const [inclAll, setInclAll] = useState(false)
  const [size, setSize] = useState<{ w: number; h: number } | null>(null)
  const [zoom, setZoom] = useState(100)
  const [renaming, setRenaming] = useState<number | null>(null)
  const [newClass, setNewClass] = useState('')
  const [reading, setReading] = useState(false)
  const [note, setNote] = useState('')
  const [hiddenCls, setHiddenCls] = useState<number[]>([])
  const [showHidden, setShowHidden] = useState(false)
  const [, setTick] = useState(0)

  const canvas = useRef<CanvasHandle>(null)
  const boxesRef = useRef<LabelBox[]>([])
  const itemRef = useRef<LabelItem | null>(null)
  const mtime = useRef<number | null>(null)
  const disk = useRef<LabelBox[]>([])                           // what the file holds now, for the class totals
  const hist = useRef<{ past: LabelBox[][]; future: LabelBox[][]; live: boolean }>({ past: [], future: [], live: false })
  const dirty = useRef(false)
  const timer = useRef(0)
  const toastTimer = useRef(0)
  const chain = useRef<Promise<void>>(Promise.resolve())
  const sess = useRef<{ n: number; last: number; dts: number[] }>({ n: 0, last: 0, dts: [] })
  const stateRef = useRef({ project, split, sid, conf, queueId })
  stateRef.current = { project, split, sid, conf, queueId }

  const sp = project?.splits.find(s => s.id === split)
  const names = project?.classes ?? []
  const maxUsed = Math.max(-1, ...Object.keys(counts).map(Number), ...boxes.map(b => b.c))
  const shown = Math.max(names.length, maxUsed + 1)
  const nm = (c: number) => names[c] ?? `class ${c}`
  const queue = project?.queues.find(q => q.id === queueId)
  const keyed = useMemo(() => Array.from({ length: shown }, (_, c) => c).filter(c => !hiddenCls.includes(c)).slice(0, 9), [shown, hiddenCls])
  const keyOf = (c: number) => { const i = keyed.indexOf(c); return i >= 0 ? String(i + 1) : '–' }
  const toggleHidden = (c: number) => {
    const next = hiddenCls.includes(c) ? hiddenCls.filter(x => x !== c) : [...hiddenCls, c]
    setHiddenCls(next)
    if (project) try { localStorage.setItem(`${LS}.hide.${project.ref}`, JSON.stringify(next)) } catch { /* private mode */ }
    if (!next.includes(active)) return
    setActive(Array.from({ length: shown }, (_, k) => k).find(k => !next.includes(k)) ?? 0)
  }

  const toast = (t: string) => { setNote(t); window.clearTimeout(toastTimer.current); toastTimer.current = window.setTimeout(() => setNote(''), 1500) }

  // ------------------------------------------------------------------ opening
  const loadRows = useCallback(async (proj: LabelProject, s: string, o: { suggest: string; conf: number; queue: string; sort: 'file' | 'priority'; all: boolean }) => {
    setReading(true)
    try {
      const r = await api.label.images(proj.ref, s, o)
      setRows(r.items)
      setCounts(r.class_counts)
      return r.items
    } finally {
      setReading(false)
    }
  }, [])
  const opts = (o: Partial<{ suggest: string; conf: number; queue: string; sort: 'file' | 'priority'; all: boolean }> = {}) => ({ suggest: sid, conf, queue: queueId, sort, all: inclAll, ...o })

  const open = async (target: string, want?: { split?: string; name?: string; queue?: string; sort?: 'file' | 'priority'; all?: boolean }) => {
    setBusy(true); setErr('')
    try {
      if (dirty.current) await flush()
      const proj = await api.label.open(target)
      const s = proj.splits.find(x => x.id === want?.split)?.id ?? proj.splits.find(x => x.id === 'train')?.id ?? proj.splits[0].id
      const q = proj.queues.find(x => x.id === want?.queue && x.split === s)?.id ?? ''
      const so = want?.sort ?? 'file', al = !!want?.all
      let hid: number[] = []
      try { hid = JSON.parse(localStorage.getItem(`${LS}.hide.${proj.ref}`) || '[]') } catch { /* none */ }
      setHiddenCls(hid); setShowHidden(false)
      const sets = proj.suggestions.filter(x => !x.split || x.split === s)
      const sg = (sets.find(x => x.id === load().sug) ?? sets.find(x => x.boxes > 0) ?? proj.suggestions.find(x => x.boxes > 0) ?? sets[0])?.id ?? ''
      setProject(proj); setSplit(s); setSid(sg); setPath(proj.ref); setQueueId(q); setSort(so); setInclAll(al); setFilter('all'); setReason(''); setQuery('')
      const rs = await loadRows(proj, s, { suggest: sg, conf, queue: q, sort: so, all: al })
      const first = rs.find(r => r[0] === want?.name)?.[0] ?? rs[0]?.[0] ?? null
      setName(first); setActive(Math.max(0, Array.from({ length: Math.max(proj.classes.length, 1) }, (_, k) => k).find(k => !hid.includes(k)) ?? 0))
      const rec = [{ ref: proj.ref, name: proj.name }, ...(load().recents ?? []).filter(x => x.ref !== proj.ref)].slice(0, 6)
      keep({ ref: proj.ref, split: s, name: first, queue: q, sort: so, all: al, recents: rec })
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  useEffect(() => {
    const l = load()
    if (l.ref && p.active && !project && !p.openReq) open(l.ref, l)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.active])
  // another page sends a dataset here (Auto-label: the new labels, or suggestions for the old ones)
  useEffect(() => {
    if (!p.openReq) return
    if (p.openReq.sug) keep({ sug: p.openReq.sug })
    open(p.openReq.path, p.openReq.pic)       // Auto-label's label check opens one picture
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.openReq?.n])

  const refreshProject = async (): Promise<LabelProject | null> => {
    if (!project) return null
    try { const fresh = await api.label.open(project.ref); setProject(fresh); return fresh } catch (e) { setErr((e as Error).message); return null }
  }
  const relist = (o: Parameters<typeof opts>[0] = {}, proj = project, s = split) => (proj && s ? loadRows(proj, s, opts(o)) : Promise.resolve([] as LabelRow[]))

  const changeSplit = async (s: string) => {
    if (!project) return
    await flush()
    setSplit(s)
    const q = project.queues.find(x => x.id === queueId && x.split === s)?.id ?? ''
    setQueueId(q)
    const rs = await loadRows(project, s, opts({ queue: q }))
    setName(rs[0]?.[0] ?? null); keep({ split: s, name: rs[0]?.[0] ?? null, queue: q })
  }

  // suggestions or their confidence changed: the list's counts follow
  useEffect(() => {
    if (!project || !split) return
    const t = window.setTimeout(() => { relist().catch(() => undefined) }, 250)
    return () => window.clearTimeout(t)
  }, [sid, conf]) // eslint-disable-line react-hooks/exhaustive-deps

  const useQueue = async (id: string, so: 'file' | 'priority', al: boolean) => {
    await flush()
    setQueueId(id); setSort(so); setInclAll(al); setReason('')
    keep({ queue: id, sort: so, all: al })
    const rs = await relist({ queue: id, sort: so, all: al })
    if (!rs.some(r => r[0] === name)) setName(rs[0]?.[0] ?? null)
  }

  // ------------------------------------------------------------------ the current picture
  useEffect(() => {
    if (!project || !split || !name) { setItem(null); itemRef.current = null; return }
    let dead = false
    api.label.item(project.ref, split, name, sid, queueId).then(it => {
      if (dead) return
      itemRef.current = it; setItem(it)
      boxesRef.current = it.boxes; setBoxesState(it.boxes); disk.current = it.boxes
      mtime.current = it.mtime
      hist.current = { past: [], future: [], live: false }
      setSel(null); setSugSel(null); setHover(null); setConflict(false); setSave('saved'); setErr('')
      keep({ name })
    }).catch(e => !dead && setErr((e as Error).message))
    return () => { dead = true }
  }, [project?.ref, split, name, sid, queueId]) // eslint-disable-line react-hooks/exhaustive-deps

  // ------------------------------------------------------------------ saving
  const patchRow = (n: string, f: (r: LabelRow) => LabelRow) => setRows(rs => { const i = rs.findIndex(r => r[0] === n); if (i < 0) return rs; const c = rs.slice(); c[i] = f(c[i]); return c })

  const doSave = async (force = false) => {
    const it = itemRef.current
    const { project: pr, split: s, sid: su, conf: cf } = stateRef.current
    if (!it || !pr || !dirty.current) return
    dirty.current = false
    const mine = boxesRef.current
    setSave('saving')
    try {
      const r = await api.label.save({ project: pr.ref, split: s, name: it.name, boxes: mine, mtime: mtime.current, force, suggest: su || undefined, conf: cf })
      mtime.current = r.mtime
      setCounts(c => {
        const o = { ...c }
        for (const b of disk.current) o[b.c] = Math.max(0, (o[b.c] ?? 0) - 1)
        for (const b of mine) o[b.c] = (o[b.c] ?? 0) + 1
        return Object.fromEntries(Object.entries(o).filter(([, v]) => v > 0))
      })
      disk.current = mine
      patchRow(it.name, row => [row[0], r.n, row[2], r.d, r.s, r.edited ? 1 : 0, row[6], row[7]])
      setItem(x => (x && x.name === it.name ? { ...x, backup: true, has_file: true, edited: r.edited } : x))
      setSave(dirty.current ? 'unsaved' : 'saved'); setSaveErr('')
    } catch (e) {
      dirty.current = true
      if ((e as Error).message.includes('changed outside')) { setConflict(true); setSave('error'); setSaveErr('') } else { setSave('error'); setSaveErr((e as Error).message) }
    }
  }
  const flush = (force = false): Promise<void> => {
    window.clearTimeout(timer.current)
    chain.current = chain.current.then(() => doSave(force))
    return chain.current
  }
  const scheduleSave = () => { dirty.current = true; setSave('unsaved'); window.clearTimeout(timer.current); timer.current = window.setTimeout(() => { flush() }, 600) }
  useEffect(() => {
    const bye = (e: BeforeUnloadEvent) => { if (dirty.current) { e.preventDefault(); e.returnValue = '' } }
    window.addEventListener('beforeunload', bye)
    return () => window.removeEventListener('beforeunload', bye)
  }, [])

  const setBoxes = (next: LabelBox[], commit: boolean, select?: number | null) => {
    const h = hist.current
    if (!h.live) { h.past.push(boxesRef.current); h.future = []; h.live = true; if (h.past.length > 200) h.past.shift() }
    boxesRef.current = next
    setBoxesState(next)
    if (select !== undefined) { setSel(select); if (select != null) setSugSel(null) }
    if (commit) {
      h.live = false
      if (JSON.stringify(h.past[h.past.length - 1]) === JSON.stringify(next)) h.past.pop()
      else scheduleSave()
    }
  }
  const undo = () => {
    const h = hist.current
    const prev = h.past.pop()
    if (!prev) { toast('Nothing to undo'); return }
    h.future.push(boxesRef.current); boxesRef.current = prev; setBoxesState(prev); setSel(null); scheduleSave()
  }
  const redo = () => {
    const h = hist.current
    const nx = h.future.pop()
    if (!nx) return
    h.past.push(boxesRef.current); boxesRef.current = nx; setBoxesState(nx); setSel(null); scheduleSave()
  }

  // ------------------------------------------------------------------ the list and moving about
  const view = useMemo(() => {
    const q = query.trim().toLowerCase()
    let v = rows.filter(r => (filter === 'all' || (filter === 'todo' && !r[2]) || (filter === 'done' && r[2]) || (filter === 'edited' && r[5]) || (filter === 'suggest' && r[3] > 0))
      && (!reason || r[7].split('|').includes(reason)) && (!q || r[0].toLowerCase().includes(q)))
    if (filter === 'suggest') v = v.slice().sort((a, b) => b[4] - a[4] || a[0].localeCompare(b[0]))
    return v
  }, [rows, filter, query, reason])
  const pos = view.findIndex(r => r[0] === name)

  const go = async (n: string | undefined) => {
    if (!n || n === name) return
    await flush()
    if (dirty.current) return
    setName(n)
  }
  const step = (d: number) => {
    const t = pos < 0 ? 0 : pos + d
    if (t < 0) { toast('Start of the list'); return }
    if (t >= view.length) { toast('End of the list'); return }
    go(view[t]?.[0])
  }
  const prefetch = (n?: string) => { if (n && sp) { const im = new Image(); im.src = mediaUrl(`${sp.images}/${n}`) } }
  useEffect(() => { if (pos >= 0) { prefetch(view[pos + 1]?.[0]); prefetch(view[pos - 1]?.[0]) } }, [pos, name]) // eslint-disable-line react-hooks/exhaustive-deps

  const review = async (value: boolean, next: boolean) => {
    if (!project || !item) return
    await flush()
    if (dirty.current) return
    const was = rows.find(r => r[0] === item.name)?.[2] === 1
    const after = view[pos + 1]?.[0]
    await api.label.reviewed(project.ref, split, item.name, value).catch(e => setErr(e.message))
    patchRow(item.name, r => [r[0], r[1], value ? 1 : 0, r[3], r[4], r[5], r[6], r[7]])
    setItem(x => (x ? { ...x, reviewed: value } : x))
    if (value && !was) {
      const s = sess.current, now = Date.now()
      s.n++
      if (s.last && (now - s.last) / 1000 < 300) { s.dts.push((now - s.last) / 1000); if (s.dts.length > 30) s.dts.shift() }
      s.last = now
      setTick(t => t + 1)
    }
    if (next) { if (after) setName(after); else toast('End of the list') }
  }
  const nextUnreviewed = () => {
    if (!view.length) return
    for (let k = 1; k <= view.length; k++) {
      const j = (Math.max(pos, 0) + k) % view.length
      if (!view[j][2]) { go(view[j][0]); return }
    }
    toast('Everything here is reviewed')
  }

  // ------------------------------------------------------------------ classes
  const setClass = (c: number) => {
    setActive(c)
    if (sugSel != null) { const s = sugs.find(x => x.i === sugSel); if (s) { accept([s], c); return } }
    if (sel != null && boxes[sel] && boxes[sel].c !== c) setBoxes(boxes.map((b, i) => (i === sel ? { ...b, c } : b)), true)
    else toast(`New boxes: ${nm(c)}`)
  }
  const saveClasses = async (list: string[]) => {
    if (!project) return
    try {
      const r = await api.label.classes(project.ref, list)
      setProject({ ...project, classes: r.classes, classes_from: r.classes_from })
      setErr('')
    } catch (e) { setErr((e as Error).message) }
  }
  const addClass = async () => {
    const n = newClass.trim()
    if (!n) return
    const padd = Array.from({ length: Math.max(0, shown - names.length) }, (_, k) => `class ${names.length + k}`)
    const list = [...names, ...padd, n]
    await saveClasses(list)
    setNewClass(''); setActive(list.length - 1)
  }

  // ------------------------------------------------------------------ suggestions
  const sugs = useMemo(() => (item?.suggestions ?? []).filter(s => !s.gone && s.conf >= conf && (showMatch || s.kind !== 'match')).sort((a, b) => b.conf - a.conf), [item, conf, showMatch])
  const gone = (item?.suggestions ?? []).filter(s => s.gone && s.conf >= conf).length
  const patchSug = (f: (s: Suggestion) => Suggestion, which: (s: Suggestion) => boolean) =>
    setItem(x => (x ? { ...x, suggestions: x.suggestions.map(s => (which(s) ? f(s) : s)) } : x))

  const accept = (list: Suggestion[], cls?: number) => {
    let next = boxesRef.current.slice()
    const done = new Set<number>()
    let last: number | null = null
    for (const s of list) {
      const c = cls ?? s.c
      if (s.kind === 'new') { next.push({ c, x: s.x, y: s.y, w: s.w, h: s.h }); last = next.length - 1 }
      else if (s.kind === 'swap' && s.ref != null && next[s.ref]) { next = next.map((b, i) => (i === s.ref ? { ...b, c } : b)); last = s.ref }
      else if (s.kind === 'match' && cls != null) { const r = s.ref; if (r != null && next[r]) { next = next.map((b, i) => (i === r ? { ...b, c } : b)); last = r } else continue }
      else continue
      done.add(s.i)
    }
    if (!done.size) return
    setBoxes(next, true, last)
    patchSug(s => ({ ...s, kind: 'match' }), s => done.has(s.i))
    setSugSel(null); setHover(null)
  }
  const acceptSel = () => {
    const s = sugs.find(x => x.i === sugSel)
    if (s) { accept([s]); return }
    const open = sugs.filter(x => x.kind !== 'match')
    if (open.length === 1) accept(open)
    else toast(open.length ? 'Click a suggestion first' : 'No suggestions to accept')
  }
  const acceptAll = () => {
    const open = sugs.filter(x => x.kind !== 'match')
    if (!open.length) { toast('No suggestions to accept'); return }
    accept(open); toast(`Accepted ${open.length} suggestion${open.length > 1 ? 's' : ''}`)
  }
  const reject = async (list: Suggestion[]) => {
    if (!project || !sid || !item || !list.length) return
    const idx = list.map(s => s.i)
    await api.label.dismiss(project.ref, sid, split, item.name, idx).catch(e => setErr(e.message))
    patchSug(s => ({ ...s, gone: true }), s => idx.includes(s.i))
    patchRow(item.name, r => [r[0], r[1], r[2], Math.max(0, r[3] - list.filter(s => s.kind !== 'match').length), r[4], r[5], r[6], r[7]])
    setSugSel(null); setHover(null)
  }
  const restore = async () => {
    if (!project || !sid || !item) return
    const idx = item.suggestions.filter(s => s.gone).map(s => s.i)
    await api.label.dismiss(project.ref, sid, split, item.name, idx, true).catch(e => setErr(e.message))
    patchSug(s => ({ ...s, gone: false }), s => idx.includes(s.i))
    relist().catch(() => undefined)
  }
  const refreshSets = async (select?: string) => {
    const fresh = await refreshProject()
    if (select !== undefined) setSid(select)
    return fresh
  }
  const importPicked = async (kind: Pick, target: string) => {
    if (!project) return
    setPick(null); setBusy(true); setErr('')
    try {
      if (kind === 'queue') {
        const m = await api.label.importQueue(project.ref, split, target)
        await refreshProject()
        await useQueue(m.id, 'file', false)
        toast(`${m.images.toLocaleString()} pictures in the queue`)
      } else if (kind === 'preds' || kind === 'txt') {
        const m = await api.label.importSuggestions(project.ref, target, split)
        await refreshSets(m.id); setShowSugs(true)
        toast(`${m.boxes.toLocaleString()} suggested boxes on ${m.images.toLocaleString()} pictures`)
      }
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  const importFound = async (kind: 'queue' | 'preds', target: string) => {
    if (!project) return
    if (kind === 'queue') {
      const m = await api.label.importQueue(project.ref, split, target)
      await refreshProject()
      await useQueue(m.id, 'file', false)
      toast(`${m.images.toLocaleString()} pictures in the review list`)
    } else {
      const m = await api.label.importSuggestions(project.ref, target, split)
      await refreshSets(m.id); setShowSugs(true)
      toast(`${m.boxes.toLocaleString()} suggested boxes on ${m.images.toLocaleString()} pictures`)
    }
  }
  const dropSet = async (s: SuggestionSet) => {
    if (!project || !confirm(`Delete the suggestions "${s.title}"? Your labels are not touched.`)) return
    await api.label.deleteSuggestions(project.ref, s.id).catch(e => setErr(e.message))
    if (sid === s.id) setSid('')
    await refreshProject()
  }
  const dropQueue = async (q: QueueMeta) => {
    if (!project || !confirm(`Delete the queue "${q.title}"? Your labels and progress are not touched.`)) return
    await api.label.deleteQueue(project.ref, q.id).catch(e => setErr(e.message))
    if (q.id === queueId) await useQueue('', 'file', false)
    await refreshProject()
  }
  const setWorkspace = async (out: string | null): Promise<string | void> => {
    if (!project) return
    try {
      await flush()
      const ws = await api.label.workspace(project.ref, out)
      setProject(pr => (pr ? { ...pr, workspace: ws } : pr))
      await relist({}, project)
      if (name) {
        const it = await api.label.item(project.ref, split, name, sid, queueId)
        itemRef.current = it; setItem(it); boxesRef.current = it.boxes; setBoxesState(it.boxes); mtime.current = it.mtime; disk.current = it.boxes
        hist.current = { past: [], future: [], live: false }
      }
      toast(ws.mode === 'separate' ? 'The dataset stays untouched' : 'Editing the label files in place')
    } catch (e) { return (e as Error).message }
  }

  // ------------------------------------------------------------------ other actions
  const revertToOriginal = () => {
    if (!item) return
    if (JSON.stringify(boxesRef.current) === JSON.stringify(item.orig)) { toast('Already the original labels'); return }
    setBoxes(item.orig.slice(), true, null)
    toast('Back to the original labels. Ctrl+Z undoes this')
  }
  const reload = async () => {
    if (!project || !item) return
    dirty.current = false
    const it = await api.label.item(project.ref, split, item.name, sid, queueId)
    itemRef.current = it; setItem(it); boxesRef.current = it.boxes; setBoxesState(it.boxes); mtime.current = it.mtime; disk.current = it.boxes
    hist.current = { past: [], future: [], live: false }
    setConflict(false); setSave('saved')
  }
  const remove = () => {
    if (sel != null) setBoxes(boxes.filter((_, i) => i !== sel), true, null)
    else if (sugSel != null) { const s = sugs.find(x => x.i === sugSel); if (s) reject([s]) }
  }
  const duplicate = () => {
    if (sel == null || !boxes[sel]) return
    const b = boxes[sel]
    setBoxes([...boxes, { ...b, x: Math.min(1 - b.w / 2, b.x + 0.015), y: Math.min(1 - b.h / 2, b.y + 0.015) }], true, boxes.length)
  }
  const cycle = (d: number) => {
    if (!boxes.length) return
    setSugSel(null)
    setSel(s => (s == null ? (d > 0 ? 0 : boxes.length - 1) : (s + d + boxes.length) % boxes.length))
  }
  const saveNow = async () => { await flush(); toast(dirty.current ? 'Not saved' : 'Saved') }

  // ------------------------------------------------------------------ keyboard
  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined)
  keys.current = (e: KeyboardEvent) => {
    if (!p.active || !project || typing(e.target)) return
    const k = e.key
    if (dlg || pick) { if (k === '?' && dlg === 'help') setDlg(''); return }
    const onButton = (e.target as HTMLElement).tagName === 'BUTTON'          // Enter and Space keep their usual meaning on a focused button
    if (onButton && (k === 'Enter' || k === ' ' || k === 'Tab')) return
    const mod = e.ctrlKey || e.metaKey
    const lk = k.toLowerCase()
    if (mod && lk === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); return }
    if (mod && lk === 'y') { e.preventDefault(); redo(); return }
    if (mod && lk === 's') { e.preventDefault(); saveNow(); return }
    if (mod && lk === 'd') { e.preventDefault(); duplicate(); return }
    if (mod || e.altKey) return
    if (/^[1-9]$/.test(k)) { e.preventDefault(); const c = keyed[Number(k) - 1]; if (c !== undefined) setClass(c); return }
    switch (k) {
      case 'Enter': case ' ': e.preventDefault(); review(true, true); break
      case 'ArrowRight': case 'PageDown': e.preventDefault(); step(1); break
      case 'ArrowLeft': case 'PageUp': e.preventDefault(); step(-1); break
      case 'Delete': case 'Backspace': e.preventDefault(); remove(); break
      case 'a': acceptSel(); break
      case 'A': acceptAll(); break
      case 'z': undo(); break
      case 'r': case 'R': revertToOriginal(); break
      case 'h': case 'H': setShowSugs(x => !x); break
      case 'o': case 'O': setShowOrig(x => { toast(x ? 'Original labels hidden' : 'Showing original labels'); return !x }); break
      case 'f': case 'F': case '0': canvas.current?.fit(); break
      case 'n': case 'N': nextUnreviewed(); break
      case '?': setDlg('help'); break
      case 'Tab': e.preventDefault(); cycle(e.shiftKey ? -1 : 1); break
      case 'Escape': setSel(null); setSugSel(null); break
    }
  }
  useEffect(() => {
    const on = (e: KeyboardEvent) => keys.current(e)
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
  }, [])

  // ------------------------------------------------------------------ rendering
  const total = rows.length
  const reviewed = rows.filter(r => r[2]).length
  const editedN = rows.filter(r => r[5]).length
  const pct = total ? (100 * reviewed) / total : 0
  const changed = useMemo(() => boxes.map(b => !(item?.orig ?? []).some(o => near(o, b))), [boxes, item])
  const reasonsList = useMemo(() => Object.entries(queue?.reasons ?? {}), [queue])
  const avg = sess.current.dts.length ? sess.current.dts.reduce((a, b) => a + b, 0) / sess.current.dts.length : 0
  const hereSugs = sugs.filter(s => s.kind !== 'match')
  const sugSet = project?.suggestions.find(s => s.id === sid)

  if (!project) {
    const recents = load().recents ?? []
    return (
      <div className="work label-open">
        <header className="run-head"><div><h1>Manual label</h1><p>Draw boxes on your pictures by hand and save them in the YOLO format, ready for training. To let a model find the objects for you, use Auto-label.</p></div></header>
        <section className="xc lo-card">
          <h2>Open a folder of pictures</h2>
          <p className="hint">Any folder works, even one with only pictures in it. If it has labels and a data.yaml (Roboflow, Ultralytics) they are used, and your dataset stays untouched: edits are saved in a folder of their own. Otherwise you add your own classes and start drawing.</p>
          <div className="inline">
            <input value={path} placeholder="/path/to/folder or data.yaml" onChange={e => setPath(e.target.value)} onKeyDown={e => e.key === 'Enter' && path && open(path)} aria-label="Folder of pictures" />
            <button className="secondary" onClick={() => setPick('open')}>Browse</button>
            <button className="primary" disabled={!path || busy} onClick={() => open(path)}>{busy ? 'Opening…' : 'Open'}</button>
          </div>
          {err && <p className="error" role="alert">{err}</p>}
          {recents.length > 0 && (
            <div className="recents">
              <h3>Recent</h3>
              <ul>{recents.map(r => <li key={r.ref}><button className="ghost" onClick={() => open(r.ref, load().ref === r.ref ? load() : undefined)}><Icon name="folder" size={15} /> <b>{r.name}</b> <span className="mono">{r.ref}</span></button></li>)}</ul>
            </div>
          )}
          <details className="which">
            <summary>How labels are stored</summary>
            <p>One text file per picture, one line per box: class number, then the box centre, width and height as fractions of the picture. In a dataset that already has labels, your edits go to a separate folder with a log of every change, and Export builds an upload-ready copy. In a folder of bare pictures the label files are written next to the pictures.</p>
          </details>
        </section>
        {pick === 'open' && <FileBrowser start={path ? `${path}/x` : undefined} folderOnly title="Choose a folder of pictures" folderLabel="Open this folder" onPick={d => { setPick(null); setPath(d); open(d) }} onClose={() => setPick(null)} />}
      </div>
    )
  }

  const saveText = save === 'saving' ? 'Saving…' : save === 'unsaved' ? 'Unsaved changes' : save === 'error' ? 'Not saved' : 'All changes saved'
  const selSug = sugs.find(s => s.i === sugSel)
  const hv = (kind: 'label' | 'sug', i: number) => hover?.kind === kind && hover.i === i
  const sepMode = project.workspace.mode === 'separate'

  return (
    <div className="lb" onClickCapture={e => { const b = (e.target as HTMLElement).closest('button'); if (b && e.detail > 0 && !b.closest('.lb-modal')) window.setTimeout(() => b.blur(), 0) }}>
      <header className="lb-head">
        <div className="lb-brand"><div className="lb-logo"><Ic n="logo" s={16} w={2.4} /></div>Manual label</div>
        <button className="lb-crumb" onClick={() => setDlg('setup')} title="Project settings: where edits are saved, queue, suggestions"><Ic n="folder" s={13} /><span>{project.name}{project.splits.length > 1 || split !== 'all' ? ` / ${split}` : ''}</span></button>
        <button className={`lb-mode ${sepMode ? 'safe' : 'live'}`} onClick={() => setDlg('setup')} title={sepMode ? `Edits are saved in ${project.workspace.out}` : 'The label files are changed where they are'}>{sepMode ? 'Dataset untouched' : 'Editing in place'}</button>
        <div className="lb-grow" />
        <span className="lb-pct">{pct < 10 && pct > 0 ? pct.toFixed(1) : Math.round(pct)}%</span>
        <div className="lb-prog" role="progressbar" aria-valuenow={Math.round(pct)} aria-valuemin={0} aria-valuemax={100} aria-label="Reviewed"><div style={{ width: `${pct}%` }} /></div>
        <span className="lb-progtxt"><b>{reviewed.toLocaleString()}</b> / {total.toLocaleString()} reviewed</span>
        <span className="lb-edbadge">{editedN.toLocaleString()} edited</span>
        <span className="lb-sep" />
        <span className="lb-sess">Session: <b>{sess.current.n}</b> reviewed{avg ? ` · ${avg.toFixed(1)} s/img · ≈ ${fmtDur(avg * (total - reviewed))} left` : ''}</span>
        <button className="lb-hbtn" onClick={() => setDlg('export')} title="Build an upload-ready folder"><Ic n="download" />Export</button>
        <button className="lb-hbtn" onClick={() => setDlg('help')} title="Keyboard shortcuts (?)"><Ic n="keys" />Shortcuts</button>
        <button className="lb-hbtn" onClick={() => setDlg('setup')} title="Project settings" aria-label="Project settings"><Ic n="gear" /></button>
      </header>

      <aside className="lb-aside lb-left">
        <div className="lb-lhead">
          {(project.splits.length > 1 || project.queues.length > 0) && (
            <div className={project.splits.length > 1 && project.queues.length > 0 ? 'lb-row2' : ''}>
              {project.splits.length > 1 && <select value={split} onChange={e => changeSplit(e.target.value)} aria-label="Part of the dataset">{project.splits.map(s => <option key={s.id} value={s.id}>{s.id}</option>)}</select>}
              {project.queues.length > 0 && (
                <select value={queueId} onChange={e => useQueue(e.target.value, sort, inclAll)} aria-label="Review queue">
                  <option value="">No queue: all pictures</option>
                  {project.queues.filter(q => q.split === split).map(q => <option key={q.id} value={q.id}>{q.title} ({q.images})</option>)}
                </select>
              )}
            </div>
          )}
          <div className="lb-search"><Ic n="search" /><input value={query} onChange={e => setQuery(e.target.value)} placeholder="Search images…" autoComplete="off" aria-label="Search images" /></div>
          <div className="lb-seg" role="radiogroup" aria-label="Show">
            {([['all', 'All'], ['todo', 'To do'], ['done', 'Done'], ['edited', 'Edited'], ...(sid ? [['suggest', 'Suggested']] : [])] as [Filter, string][]).map(([v, t]) => (
              <button key={v} role="radio" aria-checked={filter === v} className={filter === v ? 'on' : ''} onClick={() => setFilter(v)}
                title={v === 'suggest' ? 'Pictures where the suggestions differ from your labels, strongest first' : undefined}>{t}</button>
            ))}
          </div>
          {reasonsList.length > 0 && (
            <select value={reason} onChange={e => setReason(e.target.value)} aria-label="Reason">
              <option value="">All reasons</option>
              {reasonsList.map(([r, n]) => <option key={r} value={r}>{r.replace(/_/g, ' ')} ({n})</option>)}
            </select>
          )}
        </div>
        {sp && <Pictures rows={view} dir={sp.images} current={name} hasQueue={!!queueId} sugs={!!sid} onPick={go} />}
        {!view.length && !reading && <div className="lb-empty pad">{total ? 'Nothing matches the filter' : 'This folder has no pictures.'}</div>}
        <div className="lb-lfoot" role="status">{reading && !total ? 'Reading the pictures and labels…' : `${view.length.toLocaleString()} image${view.length === 1 ? '' : 's'} in this view`}</div>
      </aside>

      <main className="lb-stage">
        {item && sp ? (
          <LabelCanvas
            ref={canvas}
            url={mediaUrl(item.path)}
            boxes={boxes}
            changed={changed}
            orig={item.orig}
            showOrig={showOrig}
            polys={item.polys}
            sugs={sugs}
            showSugs={showSugs}
            names={names}
            active={active}
            canDraw={shown > 0}
            cross={cross}
            sel={sel}
            sugSel={sugSel}
            hover={hover}
            onSelect={setSel}
            onSelectSug={setSugSel}
            onHover={setHover}
            onBoxes={setBoxes}
            onAccept={s => accept([s])}
            onSize={(w, h) => setSize({ w, h })}
            onZoom={setZoom}
          />
        ) : <div className="lb-msg">{err ? '' : view.length || !total ? (reading ? 'Loading…' : name ? 'Loading…' : 'Nothing to show') : 'Nothing matches the filter'}</div>}

        <div className="lb-topbar">
          <div className="lb-tbl lb-glass">
            <span className="lb-title" title={name ?? ''}>{name ? <Fname name={name} short /> : '–'}</span>
            <div className="lb-chips">
              {(item?.reasons ?? []).slice(0, 3).map(r => <ReasonChip key={r} r={r} />)}
              {item?.reviewed && <span className="lb-chip" style={{ color: '#56d364', borderColor: 'rgba(63,185,80,.35)', background: 'rgba(63,185,80,.12)' }}>reviewed</span>}
            </div>
          </div>
          <div className="lb-tools lb-glass">
            <button className="lb-tool" onClick={() => canvas.current?.zoomBy(1 / 1.25)} title="Zoom out (wheel)" aria-label="Zoom out"><Ic n="minus" w={2.2} /></button>
            <span className="lb-zoomv">{zoom}%</span>
            <button className="lb-tool" onClick={() => canvas.current?.zoomBy(1.25)} title="Zoom in (wheel)" aria-label="Zoom in"><Ic n="plus" w={2.2} /></button>
            <button className="lb-tool" onClick={() => canvas.current?.fit()} title="Fit to screen (F)" aria-label="Fit to screen"><Ic n="fit" w={2.2} /></button>
            <span className="lb-sep" />
            <button className={`lb-tool ${showSugs && sid ? 'on' : ''}`} onClick={() => { if (!sid) { if (project.suggestions.length) { setSid((project.suggestions.find(x => x.boxes > 0) ?? project.suggestions[0]).id); setShowSugs(true) } else { setRunOpen(true); setDlg('setup') } } else setShowSugs(x => !x) }} title={sid ? 'Show or hide suggestions (H)' : 'Turn on model suggestions'} aria-pressed={showSugs && !!sid}><Ic n="sugg" w={2.2} />Suggestions</button>
            <button className={`lb-tool ${showOrig ? 'on' : ''}`} onClick={() => setShowOrig(x => !x)} title="Show the original labels (O)" aria-pressed={showOrig}><Ic n="layers" w={2.2} />Original</button>
            <button className={`lb-tool ${cross ? 'on' : ''}`} onClick={() => setCross(x => !x)} title="Crosshair" aria-label="Crosshair" aria-pressed={cross}><Ic n="cross" w={2.2} /></button>
          </div>
        </div>

        {(err || saveErr) && <div className="lb-banner err" role="alert">{err || saveErr}</div>}
        {conflict && (
          <div className="lb-banner" role="alert">
            <span>This label file was changed outside AllYolo after you opened it.</span>
            <button onClick={reload}>Load the file from disk</button>
            <button onClick={() => { setConflict(false); flush(true) }}>Save mine over it</button>
          </div>
        )}
        {shown === 0 && item && <div className="lb-hintbox"><b>Add a class first.</b> Type a name in the panel on the right, for example the object you want to find. Then drag on the picture to draw a box.</div>}

        <div className="lb-botbar lb-glass">
          <button className="lb-nav" onClick={() => step(-1)} disabled={pos <= 0} title="Previous (←)" aria-label="Previous picture"><Ic n="prev" s={18} w={2.4} /></button>
          <span className="lb-posv">{view.length ? `${pos + 1} ` : '0 '}<span>/ {view.length}</span></span>
          <button className="lb-nav" onClick={() => step(1)} disabled={pos < 0 || pos >= view.length - 1} title="Next (→)" aria-label="Next picture"><Ic n="next" s={18} w={2.4} /></button>
          <span className="lb-sep" />
          <span className={`lb-savest ${save === 'unsaved' || save === 'saving' ? 'dirty' : save === 'error' ? 'err' : ''}`} role="status"><i /><span>{saveText}</span></span>
          {sugs.some(x => x.kind !== 'match') && <button className="lb-btn ok" onClick={() => { acceptAll(); window.setTimeout(() => review(true, true), 50) }} title="Accept every suggestion on this picture, save and go to the next one">Accept {sugs.filter(x => x.kind !== 'match').length} &amp; next</button>}
          <button className="lb-primary" onClick={() => review(true, true)} disabled={!item} title="Save, mark reviewed, next (Enter or Space)">Save &amp; next <Kbd lt>⏎</Kbd></button>
        </div>
        <div className={`lb-toast ${note ? 'show' : ''}`} role="status">{note}</div>
      </main>

      <aside className="lb-aside lb-right">
        <section className="lb-sec">
          <div className="lb-sh">
            <h3>Model suggestions</h3><span className="lb-cnt">{hereSugs.length}</span><span className="lb-grow" />
            <button className="lb-link" onClick={acceptAll} disabled={!hereSugs.length} title="Accept every visible suggestion">Accept all <Kbd>⇧A</Kbd></button>
          </div>
          {project.suggestions.length > 0 && (
            <select value={sid} onChange={e => { setSid(e.target.value); if (!e.target.value && filter === 'suggest') setFilter('all') }} aria-label="Suggestions to show" style={{ marginBottom: 10 }}>
              <option value="">Off</option>
              {project.suggestions.map(s => <option key={s.id} value={s.id}>{s.title} · {s.boxes.toLocaleString()} boxes</option>)}
            </select>
          )}
          {sid && (
            <>
              <div className="lb-slider"><span>Min confidence</span><input type="range" min={0.05} max={0.95} step={0.05} value={conf} onChange={e => setConf(Number(e.target.value))} aria-label="Minimum confidence" /><b>{Math.round(conf * 100)}%</b></div>
              <label className="lb-switch"><input type="checkbox" checked={!showMatch} onChange={e => setShowMatch(!e.target.checked)} /><span className="tr" />Hide suggestions that already match a label</label>
              {hereSugs.map(s => {
                const col = classColor(s.c)
                const lab = s.ref != null ? boxes[s.ref] : undefined
                return (
                  <div key={s.i} className={`lb-pcard ${s.i === sugSel ? 'sel' : ''} ${hv('sug', s.i) ? 'hv' : ''}`} style={{ ['--c' as string]: col }}
                    onClick={() => { setSugSel(s.i); setSel(null) }} onMouseEnter={() => setHover({ kind: 'sug', i: s.i })} onMouseLeave={() => setHover(null)}>
                    <div className="lb-pctop"><span className="lb-dsw" /><b>{nm(s.c)}</b><span className="lb-conf"><span className="lb-cbar"><i style={{ width: `${Math.round(s.conf * 100)}%` }} /></span>{Math.round(s.conf * 100)}%</span></div>
                    <div className="lb-pcwhy">{s.kind === 'match' ? 'Matches the existing label' : s.kind === 'swap' ? <>Label says <b>{nm(lab?.c ?? 0)}</b> · accept to change the class</> : 'No label here · accept to add this box'}</div>
                    <div className="lb-pcact">
                      <button className="lb-btn ok" onClick={e => { e.stopPropagation(); accept([s]) }}><Ic n="check" s={12} w={3.4} /> Accept <Kbd>A</Kbd></button>
                      <button className="lb-btn" onClick={e => { e.stopPropagation(); reject([s]) }}>Dismiss <Kbd>Del</Kbd></button>
                    </div>
                  </div>
                )
              })}
              {!hereSugs.length && <div className="lb-empty">{item?.suggestions.length ? `No suggestions above ${Math.round(conf * 100)}% for this image` : 'No suggestions for this image'}</div>}
              {gone > 0 && <div className="lb-acts"><button className="lb-link" onClick={restore}>Restore {gone} dismissed</button></div>}
            </>
          )}
          {!project.suggestions.length && (
            <div className="lb-start">
              <p>No model suggestions yet. A model can look at every picture and propose boxes; you only confirm or reject them.</p>
              <button className="lb-primary" onClick={() => { setRunOpen(true); setDlg('setup') }}><Ic n="wand" s={14} /> Run a model on this dataset</button>
              <button className="lb-link" onClick={() => { setRunOpen(false); setDlg('setup') }}>I already have a predictions file</button>
            </div>
          )}
          {project.suggestions.length > 0 && !sid && (
            <div className="lb-start">
              <p>Suggestions are switched off, so no dashed boxes are drawn.</p>
              <button className="lb-primary" onClick={() => { setSid((project.suggestions.find(x => x.boxes > 0) ?? project.suggestions[0]).id); setShowSugs(true) }}>Show model suggestions</button>
              <button className="lb-link" onClick={() => { setRunOpen(true); setDlg('setup') }}><Ic n="wand" s={13} /> Run another model…</button>
            </div>
          )}
          {sugSet && selSug && <p className="lb-hint" style={{ marginTop: 8 }}>{selSug.kind === 'swap' ? 'Accept sets the class of the box under it.' : 'Accept draws this box.'} Press 1–9 to accept it with another class.</p>}
        </section>

        <section className="lb-sec">
          <div className="lb-sh">
            <h3>Labels</h3><span className="lb-cnt">{boxes.length}</span><span className="lb-grow" />
            {item && <button className="lb-link" onClick={revertToOriginal} disabled={JSON.stringify(boxes) === JSON.stringify(item.orig)} title="Put the original labels back (R)">Revert <Kbd>R</Kbd></button>}
          </div>
          {boxes.map((b, i) => (
            <div key={i} className={`lb-lrow ${sel === i ? 'sel' : ''} ${hv('label', i) ? 'hv' : ''}`} onClick={() => { setSel(i); setSugSel(null) }} onMouseEnter={() => setHover({ kind: 'label', i })} onMouseLeave={() => setHover(null)}>
              <span className="bar" style={{ background: classColor(b.c) }} />
              <div className="lb-lt"><div className="lb-ln">{nm(b.c)}{changed[i] && <span className="lb-edot" title="Changed, not in the original labels" />}</div><div className="lb-ls">{size ? `${Math.round(b.w * size.w)} × ${Math.round(b.h * size.h)} px` : ''}</div></div>
              <select className="lb-csel" value={b.c} onClick={e => e.stopPropagation()} onChange={e => setBoxes(boxes.map((x, j) => (j === i ? { ...x, c: Number(e.target.value) } : x)), true, i)} aria-label={`Class of box ${i + 1}`}>
                {Array.from({ length: shown }, (_, c) => <option key={c} value={c}>{nm(c)}</option>)}
              </select>
              <button className="lb-ib" onClick={e => { e.stopPropagation(); setBoxes(boxes.filter((_, j) => j !== i), true, null) }} title="Delete (Del)" aria-label={`Delete box ${i + 1}`}><Ic n="trash" s={15} /></button>
            </div>
          ))}
          {!boxes.length && <div className="lb-empty">No labels · drag on the image to draw one</div>}
        </section>

        <section className="lb-sec">
          <div className="lb-sh"><h3>Classes</h3><span className="lb-grow" /><span className="lb-hint">new boxes use the highlighted class</span></div>
          <div className="lb-cgrid">
            {Array.from({ length: shown }, (_, c) => c).filter(c => showHidden || !hiddenCls.includes(c) || boxes.some(b => b.c === c)).map(c => {
              const here = boxes.filter(b => b.c === c).length
              const off = hiddenCls.includes(c)
              return renaming === c ? (
                <input key={c} className="lb-rename" autoFocus defaultValue={names[c] ?? ''} aria-label={`Name of class ${c}`}
                  onBlur={e => { const v = e.target.value.trim(); setRenaming(null); if (v && v !== names[c]) saveClasses(Array.from({ length: shown }, (_, k) => (k === c ? v : names[k] ?? `class ${k}`))) }}
                  onKeyDown={e => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); if (e.key === 'Escape') setRenaming(null) }} />
              ) : (
                <div key={c} className={`lb-ccell ${off ? 'off' : ''}`}>
                  <button className={`lb-cbtn ${c === active ? 'on' : ''}`} style={{ ['--c' as string]: classColor(c) }} onClick={() => setClass(c)} onDoubleClick={() => setRenaming(c)}
                    title={`${counts[c] ?? 0} boxes in this part. Click to use it, double-click to rename.`}>
                    <Kbd>{off ? '–' : keyOf(c)}</Kbd><span className="sw" /><span className="nm">{nm(c)}</span><span className="cc">{here || ''}</span>
                  </button>
                  <button className="lb-hide" onClick={() => toggleHidden(c)} title={off ? 'Use this class again' : 'Do not offer this class for new boxes or number keys'} aria-label={off ? `Use ${nm(c)} again` : `Hide ${nm(c)}`}>{off ? '+' : '×'}</button>
                </div>
              )
            })}
          </div>
          {hiddenCls.some(c => c < shown) && <div className="lb-acts"><button className="lb-link" onClick={() => setShowHidden(x => !x)}>{showHidden ? 'Hide' : 'Show'} {hiddenCls.filter(c => c < shown).length} hidden class{hiddenCls.filter(c => c < shown).length === 1 ? '' : 'es'}</button></div>}
          <div className="lb-newcls">
            <input value={newClass} placeholder={shown ? `Add class ${shown + 1}…` : 'Name of your first class'} onChange={e => setNewClass(e.target.value)} onKeyDown={e => e.key === 'Enter' && addClass()} aria-label="New class" />
            <button className="lb-btn fit" onClick={addClass} disabled={!newClass.trim()}><Ic n="plus" s={13} /> Add</button>
          </div>
          <p className="lb-hint" style={{ marginTop: 8 }}>{project.classes_from === 'none' ? 'Saved in classes.txt in the folder.' : `Saved in ${project.classes_from}.`} Classes can be added or renamed, not removed, because the label files refer to them by number.</p>
        </section>

        {queueId && (
          <section className="lb-sec">
            <div className="lb-sh"><h3>Why this image</h3></div>
            {item?.reasons.length ? <div className="lb-chips" style={{ flexWrap: 'wrap', marginBottom: 6 }}>{item.reasons.map(r => <ReasonChip key={r} r={r} />)}</div> : null}
            <div className="lb-detail">{item?.detail.length ? item.detail.map((d, i) => <div key={i}>{d}</div>) : <div>Not flagged</div>}</div>
          </section>
        )}

        {item && (
          <section className="lb-sec">
            <div className="lb-sh"><h3>Files</h3><span className="lb-grow" /><span className="lb-hint">{size ? `${size.w} × ${size.h} px` : ''}{item.priority ? ` · priority ${item.priority.toFixed(2)}` : ''}</span></div>
            <div className="lb-frow"><span className="lb-fk">Image</span><span className="lb-fv">{item.name}</span><CopyBtn text={item.name} onCopied={() => toast('Copied')} /></div>
            <div className="lb-frow"><span className="lb-fk">Label file</span><span className="lb-fv">{item.name.replace(/\.[^./]+$/, '')}.txt</span><CopyBtn text={`${item.name.replace(/\.[^./]+$/, '')}.txt`} onCopied={() => toast('Copied')} /></div>
            <div className="lb-frow"><span className="lb-fk">{sepMode ? 'Being edited' : 'Saved to'}</span><span className="lb-fv">{item.label_file}</span><CopyBtn text={item.label_file} onCopied={() => toast('Copied')} /></div>
          </section>
        )}

        <section className="lb-sec">
          <div className="lb-sh"><h3>Folders</h3></div>
          <div className="lb-frow"><span className="lb-fk">Source<br /><span className="lb-badge ro">{sepMode ? 'read-only' : 'pictures'}</span></span><span className="lb-fv">{sp?.images}</span><CopyBtn text={sp?.images ?? ''} onCopied={() => toast('Copied')} /></div>
          <div className="lb-frow"><span className="lb-fk">Edits saved to<br /><span className="lb-badge rw">writes</span></span><span className="lb-fv">{sepMode ? `${project.workspace.out}/labels` : sp?.labels}</span><CopyBtn text={sepMode ? `${project.workspace.out}/labels` : sp?.labels ?? ''} onCopied={() => toast('Copied')} /></div>
          <div className="lb-frow"><span className="lb-fk">Export<br /><span className="lb-badge ex">upload</span></span><span className="lb-fv">{project.workspace.export}/export_full</span><CopyBtn text={`${project.workspace.export}/export_full`} onCopied={() => toast('Copied')} /></div>
        </section>
        <div className="lb-rfoot"><button className="lb-link" onClick={() => setDlg('help')}>All keyboard shortcuts <Kbd>?</Kbd></button></div>
      </aside>

      {dlg === 'help' && <HelpDialog onClose={() => setDlg('')} />}
      {dlg === 'export' && <ExportDialog project={project} total={total} edited={editedN} flush={() => flush()} onClose={() => setDlg('')} onCopied={() => toast('Copied')} />}
      {dlg === 'setup' && (
        <SetupDialog
          project={project} split={split} sort={sort} all={inclAll} queueId={queueId} pickedOut={pickedOut}
          onClose={() => setDlg('')}
          onOpenOther={() => { setDlg(''); flush().then(() => { setProject(null); setItem(null); setName(null) }) }}
          onWorkspace={setWorkspace}
          onPick={k => setPick(k)}
          onUseQueue={useQueue}
          onDeleteQueue={dropQueue}
          onDeleteSet={dropSet}
          onImport={importFound}
          families={p.families} weights={p.weights} info={p.info} runOpen={runOpen}
          onRefresh={() => { refreshProject() }}
          onRunDone={async id => { setDlg(''); await refreshSets(id); setShowSugs(true); setFilter('suggest') }}
          onCopied={() => toast('Copied')}
        />
      )}
      {pick === 'out' && <FileBrowser start={(project.workspace.out ?? project.home) + '/x'} folderOnly title="Folder for the edited labels" folderLabel="Use this folder" onPick={d => { setPick(null); setPickedOut(d) }} onClose={() => setPick(null)} />}
      {pick === 'queue' && <FileBrowser start={project.home + '/x'} fileExts=".csv" title="Review queue (CSV with an image column)" folderLabel="Use this queue" onPick={f => importPicked('queue', f)} onClose={() => setPick(null)} />}
      {pick === 'preds' && <FileBrowser start={project.home + '/x'} fileExts=".jsonl,.json" title="Predictions file (.jsonl)" folderLabel="Read this file" onPick={f => importPicked('preds', f)} onClose={() => setPick(null)} />}
      {pick === 'txt' && <FileBrowser start={project.home + '/x'} folderOnly title="Folder with YOLO .txt files" folderLabel="Read this folder" onPick={f => importPicked('txt', f)} onClose={() => setPick(null)} />}
    </div>
  )
}
