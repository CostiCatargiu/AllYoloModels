import type { ReactNode } from 'react'
import type { LiveSession } from '../live'

export function R({ n, unit, label, sub }: { n: string; unit?: string; label: string; sub?: ReactNode }) {
  return (
    <div className="read">
      <div className="fig">
        <span className="n">{n}</span>
        {unit && <span className="u">{unit}</span>}
      </div>
      <div className="lab">{label}</div>
      {sub && <div className="sub">{sub}</div>}
    </div>
  )
}

export function Readouts({ live }: { live: LiveSession; tick: number }) {
  const s = live.samples[live.samples.length - 1]
  const recent = live.samples.slice(-30)
  const avgMs = recent.length ? recent.reduce((a, x) => a + x.total, 0) / recent.length : 0
  return (
    <div className="readouts">
      <R n={s ? s.fps.toFixed(1) : '–'} unit="fps" label="Pipeline speed" sub={avgMs ? `model alone: ${(1000 / avgMs).toFixed(0)} fps` : undefined} />
      <R n={s ? s.total.toFixed(1) : '–'} unit="ms" label="Time per frame" sub={s ? `prep ${s.pre.toFixed(1)} · model ${s.inf.toFixed(1)} · NMS ${s.post.toFixed(1)}` : undefined} />
      <R n={s ? String(s.n) : '–'} label="Detections in this frame" sub={`${live.framesSeen} frames processed`} />
    </div>
  )
}

export function GpuReadouts({ live }: { live: LiveSession }) {
  const g = live.gpus[0]
  if (!g) return <p className="empty">No NVIDIA GPU found, so this run uses the CPU.</p>
  return (
    <div className="readouts">
      <R n={g.util !== null ? g.util.toFixed(0) : '–'} unit="%" label="GPU load" sub={g.temp !== null ? `${g.temp.toFixed(0)} °C${g.power ? ` · ${g.power.toFixed(0)} W` : ''}` : undefined} />
      <R n={g.mem_used !== null ? (g.mem_used / 1024).toFixed(1) : '–'} unit="GB" label="GPU memory" sub={g.mem_total ? `of ${(g.mem_total / 1024).toFixed(0)} GB` : undefined} />
    </div>
  )
}
