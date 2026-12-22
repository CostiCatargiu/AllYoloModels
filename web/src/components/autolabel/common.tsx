import { Component, type ReactNode } from 'react'

/* Shared by the Auto-label page, its result and its comparison. */

export const n0 = (v: number) => v.toLocaleString()
export const plural = (n: number, w: string, many = `${w}s`) => `${n0(n)} ${n === 1 ? w : many}`
export const pct = (v: number | null | undefined, digits = 0) => (v == null ? '–' : `${(v * 100).toFixed(digits)}%`)
export const secs = (v: number | null | undefined) => (v == null ? '–' : v < 1 ? `${Math.round(v * 1000)} ms` : `${v.toFixed(v < 10 ? 1 : 0)} s`)
// far apart from each other on photos; the class names always stand beside them
export const COLORS = ['#19b5fe', '#ff8a1f', '#37d67a', '#f0409a', '#ffd400', '#9b7bff', '#00c9b1', '#ff5a4d']
export const classColor = (i: number) => COLORS[i % COLORS.length]
export const SPEED: Record<string, string> = { fast: 'Fast', medium: 'Medium', slow: 'Slow' }

/** Boxes (and outlines) over a picture: d = [class, conf, cx, cy, w, h] in 0..1. */
export function Marks({ boxes, outlines, names, dashed, color, thick }: { boxes: { d: number[]; k: number }[]; outlines?: Record<string, number[]>; names?: string[]; dashed?: boolean; color?: string; thick?: boolean }) {
  return (
    <>
      {outlines && (
        <svg className="al-svg" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
          {boxes.map(({ d, k }) => outlines[k] && <polygon key={k} points={outlines[k].reduce<string[]>((a, v, i) => (i % 2 ? a : [...a, `${v},${outlines[k][i + 1]}`]), []).join(' ')} style={{ fill: classColor(d[0]) }} />)}
        </svg>
      )}
      {boxes.map(({ d, k }) => (
        <span key={k} className={`al-box${dashed ? ' gt' : ''}${thick ? ' thick' : ''}`} style={{ left: `${(d[2] - d[4] / 2) * 100}%`, top: `${(d[3] - d[5] / 2) * 100}%`, width: `${d[4] * 100}%`, height: `${d[5] * 100}%`, borderColor: color ?? classColor(d[0]) }}>
          {names && <em style={{ borderColor: color ?? classColor(d[0]) }} className={d[3] - d[5] / 2 < 0.05 ? 'in' : ''}>{names[d[0]]}{dashed ? '' : ` ${Math.round(d[1] * 100)}%`}</em>}
        </span>
      ))}
    </>
  )
}

/** A headline number with its label and a short line under it. */
export function Kpi({ label, value, sub, tone }: { label: string; value: ReactNode; sub?: ReactNode; tone?: 'ok' | 'warn' }) {
  return <div className={`al-kpi${tone ? ` ${tone}` : ''}`}><dt>{label}</dt><dd>{value}</dd>{sub != null && <small>{sub}</small>}</div>
}

/** A value with a thin bar under it, for comparing a column. */
export function Bar({ v, max, best, children }: { v: number | null | undefined; max: number; best?: boolean; children: ReactNode }) {
  return (
    <span className={`al-bar${best ? ' best' : ''}`}>
      <span>{children}{best && <b className="al-best">best</b>}</span>
      <i><i style={{ width: `${v == null || !max ? 0 : Math.max(2, (100 * v) / max)}%` }} /></i>
    </span>
  )
}

/** Shows what went wrong in a part of the page instead of leaving the whole page blank. */
export class Guard extends Component<{ children: ReactNode; what: string }, { err: string | null }> {
  state = { err: null as string | null }
  static getDerivedStateFromError(e: Error) { return { err: e.message || String(e) } }
  componentDidCatch(e: Error) { console.error(e) }
  render() {
    if (!this.state.err) return this.props.children
    return (
      <section className="xc al-guard">
        <p><b>{this.props.what} could not be shown.</b> The rest of the page still works.</p>
        <p className="dim">{this.state.err}</p>
        <button className="secondary sm" onClick={() => this.setState({ err: null })}>Try again</button>
      </section>
    )
  }
}

/** A text file the browser downloads. */
export function download(name: string, text: string, type = 'text/plain') {
  const url = URL.createObjectURL(new Blob([text], { type: `${type};charset=utf-8` }))
  const a = document.createElement('a')
  a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}
