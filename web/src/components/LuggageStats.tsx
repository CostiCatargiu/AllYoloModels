import { useState } from 'react'
import type { LuggageStats } from '../types'

const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
const SERIES: { key: 'persons' | 'luggage' | 'owned' | 'unattended'; label: string; color: string }[] = [
  { key: 'persons', label: 'People', color: 'var(--cobalt)' },
  { key: 'luggage', label: 'Bags', color: 'var(--ink3)' },
  { key: 'owned', label: 'Bags with their owner', color: 'var(--ok)' },
  { key: 'unattended', label: 'Bags left alone', color: 'var(--live)' },
]

function Chart({ s }: { s: LuggageStats['series'] }) {
  const [hover, setHover] = useState<number | null>(null)
  const n = s.persons.length
  const W = 720, H = 190, L = 30, R = 10, T = 10, B = 22
  const max = Math.max(1, ...SERIES.flatMap(k => s[k.key]))
  const x = (i: number) => L + (n <= 1 ? 0 : (i / (n - 1)) * (W - L - R))
  const y = (v: number) => T + (1 - v / max) * (H - T - B)
  const path = (v: number[]) => v.map((a, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(a).toFixed(1)}`).join(' ')
  const ticks = [0, Math.ceil(max / 2), max]
  const at = hover != null ? Math.max(0, Math.min(n - 1, hover)) : null
  return (
    <div className="ls-chart">
      <div className="ls-legend">{SERIES.map(k => <span key={k.key}><i style={{ background: k.color }} />{k.label}</span>)}</div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="People and bags in view over time"
        onMouseMove={e => { const r = e.currentTarget.getBoundingClientRect(); setHover(Math.round(((e.clientX - r.left) / r.width * W - L) / (W - L - R) * (n - 1))) }}
        onMouseLeave={() => setHover(null)}>
        {ticks.map(t => <g key={t}><line x1={L} x2={W - R} y1={y(t)} y2={y(t)} stroke="var(--line2)" /><text x={L - 6} y={y(t) + 4} textAnchor="end" className="ls-ax">{t}</text></g>)}
        {SERIES.map(k => <path key={k.key} d={path(s[k.key])} fill="none" stroke={k.color} strokeWidth={k.key === 'persons' ? 1.6 : 2} strokeLinejoin="round" />)}
        {[0, 0.25, 0.5, 0.75, 1].map(f => <text key={f} x={x(f * (n - 1))} y={H - 6} textAnchor={f === 0 ? 'start' : f === 1 ? 'end' : 'middle'} className="ls-ax">{mmss(f * (n - 1) * s.step_s)}</text>)}
        {at != null && (
          <g>
            <line x1={x(at)} x2={x(at)} y1={T} y2={H - B} stroke="var(--ink3)" strokeDasharray="3 3" />
            {SERIES.map(k => <circle key={k.key} cx={x(at)} cy={y(s[k.key][at])} r={3.5} fill={k.color} stroke="var(--card)" strokeWidth={2} />)}
          </g>
        )}
      </svg>
      <div className="ls-tip">{at != null ? <><b>{mmss(at * s.step_s)}</b>{SERIES.map(k => <span key={k.key}>{k.label}: <b>{s[k.key][at]}</b></span>)}</> : <span className="hint">Move over the chart to read the numbers. Each point is the busiest frame of that second.</span>}</div>
    </div>
  )
}

const Tile = ({ label, value, sub }: { label: string; value: string | number; sub?: string }) => (
  <div className="ls-tile"><span>{label}</span><b>{value}</b>{sub && <small>{sub}</small>}</div>
)

export function LuggageStatsView({ st, onSeek }: { st: LuggageStats; onSeek?: (t: number) => void }) {
  const T = st.tracking
  const stateLabel: Record<string, string> = { OWNED: 'With owner', UNATTENDED: 'Left alone', ALARM: 'Alarm', PENDING: 'Owner not found' }
  return (
    <div className="ls">
      <h3>Statistics of this run</h3>
      <div className="ls-tiles">
        <Tile label="People per frame" value={st.detections.person.per_frame} sub={`mean confidence ${st.detections.person.avg_conf}`} />
        <Tile label="Bags per frame" value={st.detections.luggage.per_frame} sub={`mean confidence ${st.detections.luggage.avg_conf}`} />
        <Tile label="Bags paired with an owner" value={`${st.pairs.with_owner} of ${st.pairs.bags}`} sub={`${st.pairs.owned_frames_pct}% of the frames had one`} />
        <Tile label="Model time per frame" value={`${st.speed.infer_ms_avg} ms`} sub={`slowest 5%: ${st.speed.infer_ms_p95} ms`} />
      </div>
      <Chart s={st.series} />

      <h4>Tracking: how the identities held</h4>
      <table className="ls-table">
        <thead><tr><th /><th>Tracks created</th><th>Lost</th><th>Mean life</th><th>Brought back</th><th>Matches refused</th><th>Duplicates stopped</th><th>Most at once</th></tr></thead>
        <tbody>
          {(['person', 'luggage'] as const).map(r => (
            <tr key={r}><th>{r === 'person' ? 'People' : 'Bags'}</th><td>{T[r].created}</td><td>{T[r].lost}</td><td>{T[r].avg_life_s} s</td><td>{T[r].reidentified}</td><td>{T[r].refused}</td><td>{T[r].suppressed}</td><td>{T[r].max_alive}</td></tr>
          ))}
        </tbody>
      </table>
      <p className="hint">Fewer tracks created for the same video means fewer identity switches. "Brought back" and "Duplicates stopped" are only used by our method; SORT and ByteTrack show 0.</p>

      <h4>Pairs: who owns which bag</h4>
      {st.bags.length ? (
        <table className="ls-table">
          <thead><tr><th>Bag</th><th>Owner</th><th>Chosen at</th><th>Left alone</th><th>Away for</th><th>Seen</th><th>Outcome</th></tr></thead>
          <tbody>
            {st.bags.map(b => (
              <tr key={b.lid} className={b.alarmed ? 'alarm' : ''}>
                <th>{b.name} {b.lid}</th>
                <td>{b.owner != null ? `P${b.owner}` : '-'}</td>
                <td>{b.elected_t != null ? mmss(b.elected_t) : '-'}</td>
                <td>{b.away_since != null ? (onSeek ? <button className="link" onClick={() => onSeek(b.away_since!)}>{mmss(b.away_since)}</button> : mmss(b.away_since)) : '-'}</td>
                <td>{b.unattended_s ? `${Math.round(b.unattended_s)} s` : '-'}</td>
                <td>{mmss(b.first_t)}–{mmss(b.last_seen_t)}</td>
                <td><span className={`ls-state ${b.state}`}>{b.alarmed ? 'Alarm' : stateLabel[b.state] ?? b.state}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : <p className="hint">No bag was followed in this run.</p>}
      {st.physical && (
        <>
          <h4>Bags as they physically are</h4>
          <p className="ls-phys">The tracker made <b>{st.physical.ids}</b> bag id{st.physical.ids === 1 ? '' : 's'}. Joining the pieces of the same bag after the run gives <b>{st.physical.bags}</b> physical bag{st.physical.bags === 1 ? '' : 's'}
            {st.physical.joins > 0 ? ` (${st.physical.rebuilt} rebuilt from several ids)` : ' (no bag was split)'}.
            Id lifetimes: {st.physical.under_1s} under 1 s, {st.physical.to_5s} for 1 to 5 s, {st.physical.longer} longer.</p>
          {st.physical.groups.length > 0 && (
            <ul className="ls-groups">
              {st.physical.groups.map(g => (
                <li key={g.ids.join('-')} className={g.alarmed ? 'alarm' : ''}>
                  <b>{g.name} {g.ids.map(i => `#${i}`).join(' + ')}</b><span>{mmss(g.from)} to {mmss(g.to)}{g.ids.length > 1 ? ` · ${g.ids.length} ids` : ''}{g.alarmed ? ' · alarm' : ''}</span>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
      {!!st.alarms?.length && (
        <>
          <h4>Alarm evidence</h4>
          <table className="ls-table">
            <thead><tr><th>Bag</th><th>Owner</th><th>Left</th><th>Alarm</th><th>Bag moved</th><th>Bag seen</th><th>Owner seen</th><th>Confidence</th></tr></thead>
            <tbody>
              {st.alarms.map(a => (
                <tr key={a.lid}>
                  <th>{a.name} {a.lid}</th><td>{a.owner != null ? `P${a.owner}` : '-'}</td><td>{mmss(a.left_at_sec)}</td><td>{mmss(a.t)}</td>
                  <td>{a.bag_drift_w != null ? `${a.bag_drift_w.toFixed(1)} widths` : '-'}</td>
                  <td>{a.bag_seen_frac != null ? `${Math.round(a.bag_seen_frac * 100)}%` : '-'}</td>
                  <td>{a.owner_seen_frac != null ? `${Math.round(a.owner_seen_frac * 100)}%` : '-'}</td>
                  <td>{a.confidence != null ? a.confidence.toFixed(2) : '-'}{a.review && <span className="ls-flag">review</span>}{a.scene_object && <span className="ls-flag">scene object</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="hint">"Bag moved" is how far the bag drifted from where it stood when the owner left, in bag widths. "Owner seen" near 0% means the owner left the scene or the tracker lost them. A scene object was already there at the start and never carried. Alarms with low confidence are flagged for a human look.</p>
        </>
      )}
      {st.identity && Object.values(st.identity).some(v => v > 0) && (
        <>
          <h4>Identity events</h4>
          <div className="ls-chips">
            {([['weak_box_saves_person', 'Weak-box saves (people)'], ['weak_box_saves_luggage', 'Weak-box saves (bags)'], ['merges', 'Tracks merged'], ['owner_rebinds', 'Owner re-binds'], ['ownership_resets', 'Ownership resets'], ['suspicious_matches', 'Suspicious matches'], ['refused_jumps', 'Jumps refused'], ['owner_switches', 'Owner switches'], ['carrier_links', 'Carrier links'], ['bags_held', 'Bags held']] as const)
              .filter(([k]) => (st.identity?.[k] ?? 0) > 0).map(([k, l]) => <span key={k}>{l} <b>{st.identity![k]}</b></span>)}
          </div>
        </>
      )}
      {!!st.anomalies?.length && (
        <details className="ls-anom">
          <summary>Everything unusual the tracker did ({st.anomalies.length})</summary>
          <ul>
            {st.anomalies.map((a, i) => (
              <li key={i}>{onSeek ? <button className="link" onClick={() => onSeek(a.t)}>{mmss(a.t)}</button> : <span>{mmss(a.t)}</span>}<b>{a.kind}</b><span>{a.text}</span></li>
            ))}
          </ul>
        </details>
      )}
      {Object.keys(st.pairs.events).length > 0 && (
        <p className="hint">Owner events: {Object.entries(st.pairs.events).map(([k, v]) => `${k.replace('owner_', '').replace('ownership_', '').replace('_', ' ')} ${v}`).join(' · ')}</p>
      )}
    </div>
  )
}
