import { useEffect, useRef, useState } from 'react'
import { Icon } from '../ui'
import { classColor } from './common'
import { PRESETS, suggest, type ClassIdea } from './coco'

export interface Row { name: string; words: string }
const blank = (): Row => ({ name: '', words: '' })

/* What to look for: one row per class, a name with COCO suggestions as you type, and the words the model reads. */
export function ClassPicker({ rows, onChange, datasetClasses, wordsTitle }: { rows: Row[]; onChange: (rows: Row[]) => void; datasetClasses: string[]; wordsTitle?: string }) {
  const [focus, setFocus] = useState(-1)
  const set = (i: number, r: Partial<Row>) => onChange(rows.map((x, k) => (k === i ? { ...x, ...r } : x)))
  const used = rows.map(r => r.name.trim()).filter(Boolean)
  const add = (list: ClassIdea[] | string[], replace = false) => {
    const ideas = list.map(x => (typeof x === 'string' ? { name: x, words: '' } : { name: x.name, words: x.words ?? '' }))
    const keep = replace ? [] : rows.filter(r => r.name.trim() || r.words.trim())
    const fresh = ideas.filter(x => !keep.some(r => r.name.trim().toLowerCase() === x.name.toLowerCase()))
    onChange([...keep, ...fresh].length ? [...keep, ...fresh] : [blank()])
  }
  const n = rows.filter(r => r.name.trim() || r.words.trim()).length
  return (
    <div className="al-classes">
      <div className="al-row head"><span /><span>Class</span><span>{wordsTitle ?? 'Words to look for'} <small>(optional, commas between)</small></span><span /></div>
      {rows.map((r, i) => (
        <div key={i} className="al-row">
          <i style={{ background: classColor(i) }} aria-hidden />
          <NameBox value={r.name} taken={used.filter(x => x !== r.name.trim())} autoFocus={focus === i} label={`Class ${i + 1}`}
            onChange={name => set(i, { name })}
            onPick={(x, next) => {
              const row = { name: x.name, words: r.words || x.words || '' }
              const out = rows.map((y, k) => (k === i ? row : y))
              // Enter: on to the next class (a new row when this is the last one), as typing a whole name and Enter does
              if (next && i === rows.length - 1) { onChange([...out, blank()]); setFocus(i + 1) } else { onChange(out); setFocus(next ? i + 1 : -1) }
            }}
            onEnter={() => { if (i === rows.length - 1 && r.name.trim()) { onChange([...rows, blank()]); setFocus(i + 1) } }} />
          <input value={r.words} placeholder={r.name ? r.name.replace(/[_-]/g, ' ') : 'suitcase, rolling bag'} aria-label={`Words for class ${i + 1}`} onChange={e => set(i, { words: e.target.value })}
            onKeyDown={e => { if (e.key === 'Enter' && i === rows.length - 1) { onChange([...rows, blank()]); setFocus(i + 1) } }} />
          <button className="ghost sm" aria-label={`Remove class ${i + 1}`} disabled={rows.length === 1 && !r.name && !r.words} onClick={() => onChange(rows.length > 1 ? rows.filter((_, k) => k !== i) : [blank()])}><Icon name="x" size={12} /></button>
        </div>
      ))}
      <div className="al-crow">
        <button className="secondary sm" onClick={() => { onChange([...rows, blank()]); setFocus(rows.length) }}><Icon name="plus" size={12} /> Add a class</button>
        <Presets onPick={(c, replace) => add(c, replace)} datasetClasses={datasetClasses} rows={rows} />
        {n > 1 && <button className="ghost sm" onClick={() => onChange([blank()])}>Clear all</button>}
        <span className="spacer" /><span className="dim">{n ? `${n} class${n === 1 ? '' : 'es'}` : ''}</span>
      </div>
    </div>
  )
}

function NameBox({ value, taken, onChange, onPick, onEnter, autoFocus, label }: {
  value: string; taken: string[]; onChange: (v: string) => void; onPick: (x: ClassIdea, next: boolean) => void; onEnter: () => void; autoFocus: boolean; label: string
}) {
  const [open, setOpen] = useState(false)
  const [at, setAt] = useState(0)
  const ref = useRef<HTMLInputElement>(null)
  useEffect(() => { if (autoFocus) ref.current?.focus() }, [autoFocus])
  const list = open ? suggest(value, taken) : []
  const exact = list.length === 1 && list[0].name === value.trim().toLowerCase()
  const show = list.length > 0 && !exact
  const pick = (x: ClassIdea, next = false) => { onPick(x, next); setOpen(false) }
  return (
    <div className="al-name">
      <input ref={ref} value={value} placeholder="Type, or choose…" aria-label={label} role="combobox" aria-expanded={show} aria-autocomplete="list" autoComplete="off" spellCheck={false}
        onChange={e => { onChange(e.target.value); setOpen(true); setAt(0) }} onFocus={() => setOpen(true)} onBlur={() => window.setTimeout(() => setOpen(false), 120)}
        onKeyDown={e => {
          if (e.key === 'ArrowDown' && show) { e.preventDefault(); setAt(a => Math.min(list.length - 1, a + 1)) }
          else if (e.key === 'ArrowUp' && show) { e.preventDefault(); setAt(a => Math.max(0, a - 1)) }
          else if (e.key === 'Enter') { if (show && (value.trim() === '' || list[at].name.startsWith(value.trim().toLowerCase()))) { e.preventDefault(); pick(list[at], true) } else onEnter() }
          else if (e.key === 'Escape') setOpen(false)
        }} />
      {show && (
        <ul className="al-sugg" role="listbox">
          {list.map((x, k) => (
            <li key={x.name} role="option" aria-selected={k === at} className={k === at ? 'on' : ''} onMouseDown={e => { e.preventDefault(); pick(x) }} onMouseEnter={() => setAt(k)}>
              <b>{x.name}</b>{x.words && <small>{x.words}</small>}<span className={x.coco ? 'tag coco' : 'tag'}>{x.coco ? 'COCO' : x.group}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

const MINE = 'ay.autolabel.lists'
interface Mine { title: string; classes: { name: string; words: string }[] }
const loadMine = (): Mine[] => { try { return JSON.parse(localStorage.getItem(MINE) ?? '[]') as Mine[] } catch { return [] } }

function Presets({ onPick, datasetClasses, rows }: { onPick: (c: ClassIdea[] | string[], replace: boolean) => void; datasetClasses: string[]; rows: Row[] }) {
  const [open, setOpen] = useState(false)
  const [mine, setMine] = useState<Mine[]>(loadMine)
  const keep = (m: Mine[]) => { setMine(m); try { localStorage.setItem(MINE, JSON.stringify(m)) } catch { /* private mode */ } }
  const named = rows.filter(r => r.name.trim())
  const save = () => {
    const title = window.prompt('A name for this list of classes', named.map(r => r.name.trim()).join(', ').slice(0, 60))?.trim()
    if (!title) return
    keep([{ title, classes: named.map(r => ({ name: r.name.trim(), words: r.words.trim() })) }, ...mine.filter(m => m.title !== title)].slice(0, 20))
  }
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const close = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false) }
    window.addEventListener('mousedown', close)
    return () => window.removeEventListener('mousedown', close)
  }, [open])
  return (
    <div className="al-presets" ref={box}>
      <button className="ghost sm" aria-expanded={open} onClick={() => setOpen(o => !o)}><Icon name="spark" size={12} /> Quick start <Icon name="chevron" size={11} /></button>
      {open && (
        <div className="al-menu" role="menu">
          {datasetClasses.length > 0 && datasetClasses.length <= 200 && (
            <button role="menuitem" onClick={() => { onPick(datasetClasses, true); setOpen(false) }}><b>The dataset’s own classes</b><small>{datasetClasses.slice(0, 8).join(', ')}{datasetClasses.length > 8 ? ', …' : ''}</small></button>
          )}
          {mine.length > 0 && <p className="al-mhead">Your lists (they replace the classes above)</p>}
          {mine.map(m => (
            <div key={m.title} className="al-mine">
              <button role="menuitem" onClick={() => { onPick(m.classes.map(c => ({ name: c.name, words: c.words, group: 'Yours', coco: false })), true); setOpen(false) }}>
                <b>{m.title}</b><small>{m.classes.map(c => c.name).join(', ')}</small></button>
              <button className="al-mdel" aria-label={`Forget the list ${m.title}`} title="Forget this list" onClick={() => keep(mine.filter(x => x.title !== m.title))}><Icon name="x" size={11} /></button>
            </div>
          ))}
          {named.length > 0 && <button role="menuitem" onClick={() => { save(); setOpen(false) }}><b><Icon name="save" size={12} /> Save these {named.length} classes as a list</b><small>With their words, to use again later in this browser</small></button>}
          <p className="al-mhead">Ready-made</p>
          {PRESETS.map(p => (
            <button key={p.title} role="menuitem" onClick={() => { onPick(p.classes, false); setOpen(false) }}><b>{p.title}</b><small>{p.note}</small></button>
          ))}
          <p>Added to your list; words are filled in where they help.</p>
        </div>
      )}
    </div>
  )
}
