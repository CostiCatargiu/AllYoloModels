import { classColor } from '../draw'
import { tone } from '../theme'

export interface Series {
  name: string
  color: string
  values: number[]
}

function path(values: number[], lo: number, hi: number, n: number) {
  if (!values.length) return ''
  const span = hi - lo || 1
  const off = n - values.length
  return values
    .map((v, i) => `${i ? 'L' : 'M'}${(((i + off) / Math.max(1, n - 1)) * 400).toFixed(1)},${(98 - ((v - lo) / span) * 94).toFixed(1)}`)
    .join('')
}

export function LineChart(p: { title: string; unit?: string; series: Series[]; window?: number; min?: number; max?: number; digits?: number }) {
  const n = p.window ?? 240
  const all = p.series.flatMap(s => s.values.slice(-n))
  const lo = p.min ?? 0
  const hi = p.max ?? Math.max(1, ...all) * 1.1
  const d = p.digits ?? 1
  return (
    <figure className="chart">
      <figcaption>
        <span className="t">{p.title}</span>
        <span className="legend">
          {p.series.map(s => {
            const v = s.values[s.values.length - 1]
            return (
              <span key={s.name}>
                <i style={{ background: tone(s.color) }} />
                {s.name} <b>{v === undefined ? '–' : v.toFixed(d)}</b>
              </span>
            )
          })}
        </span>
      </figcaption>
      <div className="plot">
        <svg viewBox="0 0 400 100" preserveAspectRatio="none" role="img" aria-label={p.title}>
          {[25, 50, 75].map(y => (
            <line key={y} x1="0" x2="400" y1={y} y2={y} />
          ))}
          {p.series.map(s => (
            <path key={s.name} d={path(s.values.slice(-n), lo, hi, n)} stroke={tone(s.color)} />
          ))}
        </svg>
        <span className="ymax">{hi.toFixed(hi < 10 ? 1 : 0)}{p.unit}</span>
        <span className="ymin">{lo}{p.unit}</span>
      </div>
    </figure>
  )
}

export function ClassTable(p: {
  names: Record<number, string>
  totals: Record<number, { count: number; conf: number }>
  now: Record<number, number>
}) {
  const ids = Object.keys(p.names).map(Number)
  const rows = ids.filter(i => p.totals[i]).sort((a, b) => p.totals[b].count - p.totals[a].count).slice(0, 12)
  const max = Math.max(1, ...rows.map(i => p.totals[i].count))
  if (!rows.length) return <p className="empty">No detections yet. Lower the confidence or check the class filter.</p>
  return (
    <table className="classes">
      <thead>
        <tr>
          <th>Class</th>
          <th>Now</th>
          <th>Total</th>
          <th>Mean conf.</th>
          <th aria-hidden />
        </tr>
      </thead>
      <tbody>
        {rows.map(i => {
          const t = p.totals[i]
          return (
            <tr key={i}>
              <td>
                <i className="sw" style={{ background: classColor(i) }} />
                {p.names[i]}
              </td>
              <td>{p.now[i] ?? 0}</td>
              <td>{t.count}</td>
              <td>{(t.conf / t.count).toFixed(2)}</td>
              <td className="bar">
                <span style={{ width: `${(t.count / max) * 100}%`, background: classColor(i) }} />
              </td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

/** A chart over a whole run with a playhead; click to jump. Long runs are reduced to at most 320 points. */
export function RunChart(p: {
  title: string
  series: Series[]
  frame: number
  agg: 'max' | 'mean'
  digits?: number
  unit?: string
  onSeek: (frame: number) => void
}) {
  const N = 320
  const bins = (v: number[]) => {
    if (v.length <= N) return v
    const out: number[] = []
    for (let i = 0; i < N; i++) {
      const a = Math.floor((i * v.length) / N), b = Math.max(a + 1, Math.floor(((i + 1) * v.length) / N))
      let m = 0, s = 0
      for (let k = a; k < b; k++) { m = Math.max(m, v[k]); s += v[k] }
      out.push(p.agg === 'max' ? m : s / (b - a))
    }
    return out
  }
  const n = p.series[0]?.values.length ?? 0
  const shown = p.series.map(s => ({ ...s, v: bins(s.values) }))
  const hi = Math.max(1, ...shown.flatMap(s => s.v)) * 1.1
  const len = shown[0]?.v.length ?? 0
  const d = p.digits ?? 1
  return (
    <figure className="chart">
      <figcaption>
        <span className="t">{p.title}</span>
        <span className="legend">
          {p.series.map(s => (
            <span key={s.name}>
              <i style={{ background: tone(s.color) }} />
              {s.name} <b>{s.values[p.frame] === undefined ? '–' : s.values[p.frame].toFixed(d)}</b>
            </span>
          ))}
        </span>
      </figcaption>
      <div
        className="plot seek"
        onClick={e => {
          const r = e.currentTarget.getBoundingClientRect()
          p.onSeek(Math.min(n - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * n))))
        }}
      >
        <svg viewBox="0 0 400 100" preserveAspectRatio="none" role="img" aria-label={p.title}>
          {[25, 50, 75].map(y => <line key={y} x1="0" x2="400" y1={y} y2={y} />)}
          {shown.map(s => <path key={s.name} d={path(s.v, 0, hi, len)} stroke={tone(s.color)} />)}
          {n > 0 && <line className="head" x1={((p.frame + 0.5) / n) * 400} x2={((p.frame + 0.5) / n) * 400} y1="0" y2="100" />}
        </svg>
        <span className="ymax">{hi.toFixed(hi < 10 ? 1 : 0)}{p.unit}</span>
      </div>
    </figure>
  )
}

/** Confidence histogram of two models, ten bins from 0.0 to 1.0. */
export function Histogram(p: { a: number[]; b: number[]; labelA: string; labelB: string; colorA: string; colorB: string }) {
  const max = Math.max(1, ...p.a, ...p.b)
  return (
    <figure className="chart">
      <figcaption>
        <span className="t">Confidence of the boxes</span>
        <span className="legend">
          <span><i style={{ background: tone(p.colorA) }} />{p.labelA}</span>
          <span><i style={{ background: tone(p.colorB) }} />{p.labelB}</span>
        </span>
      </figcaption>
      <div className="plot hist">
        <svg viewBox="0 0 400 100" preserveAspectRatio="none" role="img" aria-label="Confidence histogram">
          {[25, 50, 75].map(y => <line key={y} x1="0" x2="400" y1={y} y2={y} />)}
          {p.a.map((v, i) => (
            <g key={i}>
              <rect x={i * 40 + 4} width="15" y={96 - (v / max) * 90} height={(v / max) * 90} fill={tone(p.colorA)} />
              <rect x={i * 40 + 21} width="15" y={96 - (p.b[i] / max) * 90} height={(p.b[i] / max) * 90} fill={tone(p.colorB)} />
            </g>
          ))}
        </svg>
      </div>
      <div className="hist-axis">{[0, 0.2, 0.4, 0.6, 0.8, 1].map(v => <span key={v}>{v.toFixed(1)}</span>)}</div>
    </figure>
  )
}

/** Several series over a list of x labels (size limits). Click a point's column to pick that limit. */
export function SweepChart(p: {
  title: string
  xs: number[]
  series: { name: string; color: string; values: number[] }[]
  mark?: number
  unit: string
  onPick?: (x: number) => void
}) {
  const n = p.xs.length
  const xAt = (i: number) => 14 + (i / Math.max(1, n - 1)) * 372
  const y = (v: number) => 94 - v * 86
  const mi = p.mark === undefined ? -1 : p.xs.indexOf(p.mark)
  return (
    <figure className="chart">
      <figcaption>
        <span className="t">{p.title}</span>
        <span className="legend">{p.series.map(s => <span key={s.name}><i style={{ background: tone(s.color) }} />{s.name}</span>)}</span>
      </figcaption>
      <div className="plot tall">
        <svg viewBox="0 0 400 100" preserveAspectRatio="none" role="img" aria-label={p.title}>
          {[0.25, 0.5, 0.75].map(v => <line key={v} x1="0" x2="400" y1={y(v)} y2={y(v)} />)}
          {mi >= 0 && <line className="head" x1={xAt(mi)} x2={xAt(mi)} y1="0" y2="100" />}
          {p.series.map(s => <path key={s.name} d={s.values.map((v, i) => `${i ? 'L' : 'M'}${xAt(i).toFixed(1)},${y(v).toFixed(1)}`).join('')} stroke={tone(s.color)} />)}
        </svg>
        <span className="ymax">100%</span>
        <span className="ymin">0%</span>
        {p.onPick && (
          <div className="picks">
            {p.xs.map(x => <button key={x} onClick={() => p.onPick!(x)} aria-label={`Small means up to ${x} pixels`} />)}
          </div>
        )}
      </div>
      <div className="hist-axis">{p.xs.map(x => <span key={x} className={x === p.mark ? 'on' : ''}>{x}{p.unit}</span>)}</div>
    </figure>
  )
}

/** Counts of two models side by side for a list of labelled bins. */
export function BarPairs(p: { title: string; labels: string[]; a: number[]; b: number[]; labelA: string; labelB: string; colorA: string; colorB: string }) {
  const max = Math.max(1, ...p.a, ...p.b)
  const w = 400 / p.labels.length
  return (
    <figure className="chart">
      <figcaption>
        <span className="t">{p.title}</span>
        <span className="legend">
          <span><i style={{ background: tone(p.colorA) }} />{p.labelA}</span>
          <span><i style={{ background: tone(p.colorB) }} />{p.labelB}</span>
        </span>
      </figcaption>
      <div className="plot tall">
        <svg viewBox="0 0 400 100" preserveAspectRatio="none" role="img" aria-label={p.title}>
          {[25, 50, 75].map(y => <line key={y} x1="0" x2="400" y1={y} y2={y} />)}
          {p.a.map((v, i) => (
            <g key={i}>
              <rect x={i * w + w * 0.1} width={w * 0.38} y={96 - (v / max) * 90} height={(v / max) * 90} fill={tone(p.colorA)} />
              <rect x={i * w + w * 0.52} width={w * 0.38} y={96 - (p.b[i] / max) * 90} height={(p.b[i] / max) * 90} fill={tone(p.colorB)} />
            </g>
          ))}
        </svg>
        <span className="ymax">{max}</span>
      </div>
      <div className="hist-axis">{p.labels.map(l => <span key={l}>{l}</span>)}</div>
    </figure>
  )
}
