import { useId, useState, type ReactNode } from 'react'

const ICONS: Record<string, string> = {
  model: 'M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3zM12 12l8-4.5M12 12v9M12 12L4 7.5',
  video: 'M4 6h11a1 1 0 011 1v10a1 1 0 01-1 1H4a1 1 0 01-1-1V7a1 1 0 011-1zM16 10l5-3v10l-5-3',
  sliders: 'M4 7h10M18 7h2M4 17h2M10 17h10M14 4v6M6 14v6',
  type: 'M5 7V5h14v2M12 5v14M9 19h6',
  stream: 'M4 12a8 8 0 0116 0M7.5 12a4.5 4.5 0 019 0M12 12h.01',
  play: 'M7 5l12 7-12 7V5z',
  filter: 'M4 5h16l-6 8v5l-4 2v-7L4 5z',
  folder: 'M3 7a1 1 0 011-1h5l2 2h8a1 1 0 011 1v8a1 1 0 01-1 1H4a1 1 0 01-1-1V7z',
  pulse: 'M3 12h4l2-6 4 12 2-6h6',
  gpu: 'M3 8h18v8H3zM7 8V5M11 8V5M15 8V5M6.5 12h3',
  grid: 'M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z',
  chevron: 'M7 10l5 5 5-5',
  search: 'M10.5 4a6.5 6.5 0 100 13 6.5 6.5 0 000-13zM15.5 15.5L20 20',
  download: 'M12 4v11M7.5 10.5L12 15l4.5-4.5M5 19h14',
  data: 'M12 4c4.4 0 8 1.3 8 3s-3.6 3-8 3-8-1.3-8-3 3.6-3 8-3zM4 7v10c0 1.7 3.6 3 8 3s8-1.3 8-3V7M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3',
  book: 'M5 4.5A1.5 1.5 0 016.5 3H19v15H6.5A1.5 1.5 0 005 19.5zM5 19.5A1.5 1.5 0 006.5 21H19v-3M9 7h6',
  kdet: 'M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M8.5 8.5h7v7h-7z',
  kseg: 'M7.5 5.5c3-2.5 8.5-2 10.5 1.5s.5 8.5-3.5 10.5-9 .5-10-3.5 0-6 3-8.5z',
  kpose: 'M12 3.5a1.6 1.6 0 100 3.2 1.6 1.6 0 000-3.2zM12 8.5v6M7 10.5l5 1.2 5-1.2M12 14.5l-3.5 6M12 14.5l3.5 6',
  kcls: 'M4 6h16M4 11h11M4 16h7M4 21h4',
  refresh: 'M20 11a8 8 0 10-2 6M20 5v6h-6',
  step: 'M6 5v14M10 12l9-7v14l-9-7z',
  stepf: 'M18 5v14M14 12L5 5v14l9-7z',
  save: 'M12 4v11M7 11l5 5 5-5M5 20h14',
  stop: 'M7 7h10v10H7z',
  pause: 'M8 5v14M16 5v14',
  expand: 'M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5',
  compare: 'M8 4v16M16 4v16M4 8h8M12 16h8',
  sun: 'M12 8a4 4 0 100 8 4 4 0 000-8zM12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4',
  moon: 'M20 14.5A8 8 0 019.5 4a8 8 0 1010.5 10.5z',
  small: 'M4 20V10M4 20h10M9 15V5h5M14 10v5',
  copy: 'M9 9h10v11H9zM5 15V4h10',
  bolt: 'M13 3L5 13h6l-1 8 8-10h-6l1-8z',
  tag: 'M4 4h8l8 8-8 8-8-8V4zM8.5 8.5h.01',
  undo: 'M9 14L4 9l5-5M4 9h10a6 6 0 010 12h-3',
  redo: 'M15 14l5-5-5-5M20 9H10a6 6 0 000 12h3',
  trash: 'M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13M10 11v6M14 11v6',
  prev: 'M15 5l-7 7 7 7',
  next: 'M9 5l7 7-7 7',
  plus: 'M12 5v14M5 12h14',
  eye: 'M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 9a3 3 0 100 6 3 3 0 000-6z',
  bag: 'M6 8h12l1 12H5L6 8zM9 8V6a3 3 0 016 0v2M9 13h6',
  wand: 'M5 19L15 9M14 4l1 2 2 1-2 1-1 2-1-2-2-1 2-1 1-2zM19 12l.7 1.3 1.3.7-1.3.7L19 16l-.7-1.3L17 14l1.3-.7L19 12z',
  spark: 'M11 4l1.9 5.6L18.5 11.5l-5.6 1.9L11 19l-1.9-5.6L3.5 11.5l5.6-1.9L11 4zM19 3v4M17 5h4M19.5 17v3M18 18.5h3',
  check: 'M5 12.5l4.5 4.5L19 7.5',
  x: 'M6 6l12 12M18 6L6 18',
  info: 'M12 21a9 9 0 100-18 9 9 0 000 18zM12 11v5M12 7.6v.1',
  warn: 'M12 4l9 16H3L12 4zM12 10v4.5M12 17.4v.1',
  link: 'M10 14a4 4 0 005.7 0l3-3a4 4 0 00-5.7-5.7l-1 1M14 10a4 4 0 00-5.7 0l-3 3a4 4 0 005.7 5.7l1-1',
}

export function Icon({ name, size = 16 }: { name: string; size?: number }) {
  return (
    <svg className="ic" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d={ICONS[name] ?? ''} />
    </svg>
  )
}

/** A block of controls in a side column. Click the title to fold it. */
export function Section({ title, children, aside, icon, open = true }: { title: string; children: ReactNode; aside?: ReactNode; icon?: string; open?: boolean }) {
  const [isOpen, setOpen] = useState(open)
  const id = useId()
  return (
    <section className={`sec ${isOpen ? 'open' : ''}`}>
      <header>
        <button className="sec-toggle" onClick={() => setOpen(!isOpen)} aria-expanded={isOpen} aria-controls={id}>
          {icon && <Icon name={icon} />}
          <h3>{title}</h3>
          <Icon name="chevron" size={15} />
        </button>
        {aside}
      </header>
      {isOpen && <div className="sec-body" id={id}>{children}</div>}
    </section>
  )
}

/** A titled area of the main column: heading and a one-line description above, content in a panel. */
export function Block({ title, note, children, flush }: { title: string; note?: ReactNode; children: ReactNode; flush?: boolean }) {
  return (
    <section className="block">
      <div className="sh">
        <h2>{title}</h2>
        {note && <p>{note}</p>}
      </div>
      <div className={`panel ${flush ? 'flush' : ''}`}>{children}</div>
    </section>
  )
}

export function Pill({ kind, children }: { kind: string; children: ReactNode }) {
  return <span className={`pill ${kind}`}>{children}</span>
}

export function Slider(p: {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (v: number) => void
  format?: (v: number) => string
  autoAtMin?: boolean
}) {
  const id = useId()
  const shown = p.autoAtMin && p.value <= p.min ? 'auto' : p.format ? p.format(p.value) : String(p.value)
  const pct = ((p.value - p.min) / (p.max - p.min)) * 100
  return (
    <div className="slider">
      <label htmlFor={id}>
        <span>{p.label}</span>
        <output>{shown}</output>
      </label>
      <input id={id} type="range" min={p.min} max={p.max} step={p.step} value={p.value} style={{ ['--fill' as string]: `${pct}%` }} onChange={e => p.onChange(Number(e.target.value))} />
    </div>
  )
}

export function Toggle({ label, checked, onChange, title }: { label: string; checked: boolean; onChange: (v: boolean) => void; title?: string }) {
  return (
    <label className="toggle" title={title}>
      <input type="checkbox" checked={checked} onChange={e => onChange(e.target.checked)} />
      <span className="track" aria-hidden />
      <span>{label}</span>
    </label>
  )
}

export function Field({ label, children, hint }: { label: ReactNode; children: ReactNode; hint?: ReactNode }) {
  return (
    <div className="field">
      <label>{label}</label>
      {children}
      {hint && <p className="hint">{hint}</p>}
    </div>
  )
}
