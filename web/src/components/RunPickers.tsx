import { useEffect, useState } from 'react'
import { api } from '../api'
import { base, when } from '../runs'
import type { RunSummary } from '../types'
import { COLOR_A, COLOR_B } from './DiffViewer'
import { Icon } from './ui'

/** Two drop-downs with the saved runs, and a button to swap them. */
export function RunPickers({ active, a, b, onChange }: { active: boolean; a: string | null; b: string | null; onChange: (a: string | null, b: string | null) => void }) {
  const [runs, setRuns] = useState<RunSummary[]>([])
  useEffect(() => { if (active) api.runs().then(setRuns).catch(() => undefined) }, [active])
  const options = (
    <>
      <option value="">Choose a run…</option>
      {runs.map(r => <option key={r.id} value={r.id}>{r.model} · {when(r.created)} · {r.source ? base(r.source) : '–'}</option>)}
    </>
  )
  return (
    <header className="cmp-pick">
      <label>
        <span><i style={{ background: COLOR_A }} />First run</span>
        <select value={a ?? ''} onChange={e => onChange(e.target.value || null, b)}>{options}</select>
      </label>
      <button className="ghost" onClick={() => onChange(b, a)} aria-label="Swap the two runs" title="Swap"><Icon name="refresh" size={16} /></button>
      <label>
        <span><i style={{ background: COLOR_B }} />Second run</span>
        <select value={b ?? ''} onChange={e => onChange(a, e.target.value || null)}>{options}</select>
      </label>
    </header>
  )
}
