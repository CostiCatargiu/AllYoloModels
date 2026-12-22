import { useMemo, useState } from 'react'
import { frameUrl } from '../api'
import { classColor } from '../draw'
import type { LiveSession } from '../live'
import type { Parsed } from '../replay'
import { R } from './Readouts'
import { Block } from './ui'

/* Image classification: what the model answered for the picture on screen, and over a whole run. A classifier's answer
   is its most likely class (top-1); its next four are the top-5. */

const pct = (p: number) => `${(p * 100).toFixed(1)} %`
const nice = (names: Record<number, string>, c: number) => (names[c] ?? `class ${c}`).replace(/_/g, ' ')

function TopList({ rows, names, big }: { rows: [number, number][]; names: Record<number, string>; big?: boolean }) {
  return (
    <ol className={`cl-top${big ? ' big' : ''}`}>
      {rows.map(([c, p], i) => (
        <li key={`${c}-${i}`} className={i === 0 ? 'first' : ''}>
          <span className="cl-name">{nice(names, c)}</span>
          <span className="cl-p">{pct(p)}</span>
          <span className="cl-track"><i style={{ width: `${Math.max(0.5, p * 100)}%`, background: classColor(c) }} /></span>
        </li>
      ))}
    </ol>
  )
}

function Tally({ totals, names, onPick, picked, n }: { totals: Record<number, { count: number; conf: number }>; names: Record<number, string>; onPick?: (c: number | null) => void; picked?: number | null; n: number }) {
  const rows = Object.entries(totals).map(([k, v]) => ({ c: Number(k), ...v })).sort((a, b) => b.count - a.count)
  const max = Math.max(1, ...rows.map(r => r.count))
  if (!rows.length) return <p className="empty">No picture yet.</p>
  return (
    <div className="cl-tally">
      <div className="cl-trow head"><span>Answer</span><span /><span>Pictures</span><span>Share</span><span title="Mean probability of the answer">Mean sure</span></div>
      {rows.slice(0, 40).map(r => (
        <button key={r.c} className={`cl-trow${picked === r.c ? ' on' : ''}`} disabled={!onPick} onClick={() => onPick?.(picked === r.c ? null : r.c)}
          title={onPick ? (picked === r.c ? 'Show every picture' : 'Show only these pictures') : undefined}>
          <span className="cl-name">{nice(names, r.c)}</span>
          <span className="cl-track"><i style={{ width: `${(100 * r.count) / max}%`, background: classColor(r.c) }} /></span>
          <span>{r.count}</span>
          <span className="dim">{n ? `${Math.round((100 * r.count) / n)} %` : ''}</span>
          <span className="dim">{pct(r.conf / r.count)}</span>
        </button>
      ))}
      {rows.length > 40 && <p className="hint">… and {rows.length - 40} more classes.</p>}
    </div>
  )
}

/* ------------------------------------------------------------------ the Inference page */
export function LiveClassify({ live }: { live: LiveSession; tick: number }) {
  const h = live.last?.hdr
  const rows = (h?.dets ?? []).map(d => [d[0], d[1]] as [number, number])
  const seen = Object.values(live.classTotals).reduce((a, v) => a + v.count, 0)
  return (
    <Block title="Classification" note="The model's answer for the picture on screen, and its answers so far.">
      <div className="cl-live">
        <section className="cl-card">
          <h4>This picture{h ? ` (${h.frame + 1})` : ''}</h4>
          {rows.length ? <TopList rows={rows} names={live.names} big /> : <p className="empty">Waiting for the first picture.</p>}
          <p className="hint">The five most likely classes. The first one is the model’s answer.</p>
        </section>
        <section className="cl-card">
          <h4>Answers so far <span className="dim">({seen} pictures)</span></h4>
          <Tally totals={live.classTotals} names={live.names} n={seen} />
        </section>
      </div>
    </Block>
  )
}

export function ClassifyReadouts({ live }: { live: LiveSession }) {
  const s = live.samples[live.samples.length - 1]
  const recent = live.samples.slice(-30)
  const avgMs = recent.length ? recent.reduce((a, x) => a + x.total, 0) / recent.length : 0
  const top = live.last?.hdr.dets[0]
  return (
    <div className="readouts">
      <R n={s ? s.fps.toFixed(1) : '–'} unit="pictures/s" label="Pipeline speed" sub={avgMs ? `model alone: ${(1000 / avgMs).toFixed(0)} per second` : undefined} />
      <R n={s ? s.total.toFixed(1) : '–'} unit="ms" label="Time per picture" sub={s ? `prep ${s.pre.toFixed(1)} · model ${s.inf.toFixed(1)} · after ${s.post.toFixed(1)}` : undefined} />
      <R n={top ? (top[1] * 100).toFixed(0) : '–'} unit="%" label={top ? nice(live.names, top[0]) : 'Answer'} sub={`the answer for this picture · ${live.framesSeen} pictures`} />
    </div>
  )
}

/* ------------------------------------------------------------------ a saved run (Inference page) */
type Order = 'run' | 'unsure' | 'sure'

export function ClassifyRun({ data, names, frame, onSeek, images, root }: { data: Parsed; names: Record<number, string>; frame: number; onSeek: (f: number) => void; images: string[] | null; root: string | null }) {
  const [picked, setPicked] = useState<number | null>(null)
  const [order, setOrder] = useState<Order>('run')
  const [shown, setShown] = useState(120)
  const st = useMemo(() => {
    const totals: Record<number, { count: number; conf: number }> = {}
    const top5: Record<number, number> = {}
    const hist = Array(10).fill(0)
    let n = 0, sure = 0, ms = 0, msN = 0
    data.frames.forEach((f, i) => {
      if (!data.seen[i] || !f.length) return
      n++
      const [c, p] = f[0]
      const t = (totals[c] ??= { count: 0, conf: 0 })
      t.count++
      t.conf += p
      sure += p
      hist[Math.min(9, Math.floor(p * 10))]++
      for (const d of f) top5[d[0]] = (top5[d[0]] ?? 0) + 1
      if (data.ms[i] > 0) { ms += data.ms[i]; msN++ }
    })
    return { totals, top5, hist, n, mean: n ? sure / n : 0, ms: msN ? ms / msN : 0, unsure: hist.slice(0, 5).reduce((a, b) => a + b, 0) }
  }, [data])
  const list = useMemo(() => {
    const idx = data.frames.map((_, i) => i).filter(i => data.seen[i] && data.frames[i].length && (picked === null || data.frames[i][0][0] === picked))
    if (order === 'unsure') idx.sort((a, b) => data.frames[a][0][1] - data.frames[b][0][1])
    if (order === 'sure') idx.sort((a, b) => data.frames[b][0][1] - data.frames[a][0][1])
    return idx
  }, [data, picked, order])
  const cur = data.frames[frame] ?? []
  const hmax = Math.max(1, ...st.hist)
  return (
    <>
      <Block title="Summary" note="The model's answer for each picture is its most likely class.">
        <div className="readouts">
          <R n={String(st.n)} label="Pictures classified" sub={`${Object.keys(st.totals).length} different answers`} />
          <R n={st.ms ? st.ms.toFixed(1) : '–'} unit="ms" label="Time per picture" sub={st.ms ? `model alone: ${(1000 / st.ms).toFixed(0)} per second` : 'not recorded'} />
          <R n={(st.mean * 100).toFixed(0)} unit="%" label="Sure of its answer, on average" sub={`${st.unsure} picture${st.unsure === 1 ? '' : 's'} under 50 %`} />
        </div>
      </Block>

      <div className="cl-two">
        <Block title="This picture" note={`Picture ${frame + 1}${images?.[frame] ? ` · ${images[frame]}` : ''}`}>
          {cur.length ? <TopList rows={cur.map(d => [d[0], d[1]] as [number, number])} names={names} big /> : <p className="empty">Not classified.</p>}
        </Block>
        <Block title="How sure" note="Pictures by the probability of the answer.">
          <div className="cl-hist">
            {st.hist.map((v, i) => (
              <div key={i} title={`${i * 10}–${i * 10 + 10} %: ${v} pictures`}>
                <span className="cl-hbar"><i style={{ height: `${(100 * v) / hmax}%` }} /></span>
                <small>{i * 10}</small>
              </div>
            ))}
          </div>
          <p className="hint">Probability of the answer, %. Pictures on the left are the ones the model hesitated on.</p>
        </Block>
      </div>

      <Block title="Answers" note="How often each class was the answer. Click one to see only its pictures.">
        <Tally totals={st.totals} names={names} n={st.n} onPick={c => { setPicked(c); setShown(120) }} picked={picked} />
      </Block>

      <Block title="Pictures" note={images ? 'Click a picture to show it above.' : 'The pictures of this run are not found any more.'}>
        <div className="cl-gbar">
          <span>{list.length} picture{list.length === 1 ? '' : 's'}{picked !== null && <> answered <b>{nice(names, picked)}</b> <button className="link" onClick={() => setPicked(null)}>show all</button></>}</span>
          <span className="spacer" />
          <span className="md-seg">
            {([['run', 'In order'], ['unsure', 'Least sure first'], ['sure', 'Surest first']] as [Order, string][]).map(([k, t]) => (
              <button key={k} className={order === k ? 'on' : ''} onClick={() => setOrder(k)}>{t}</button>
            ))}
          </span>
        </div>
        <div className="cl-gallery">
          {list.slice(0, shown).map(i => {
            const f = data.frames[i]
            const [c, p] = f[0]
            return (
              <button key={i} className={`cl-pic${i === frame ? ' on' : ''}`} onClick={() => { onSeek(i); window.scrollTo({ top: 0, behavior: 'smooth' }) }}
                title={f.map(d => `${nice(names, d[0])}  ${pct(d[1])}`).join('\n')}>
                <span className="cl-thumb">
                  {images && root ? <img loading="lazy" src={frameUrl(`${root}/${images[i]}`, 0, 320)} alt="" /> : <span className="dim">{i + 1}</span>}
                </span>
                <span className="cl-cap">
                  <b>{nice(names, c)}</b>
                  <span>{(p * 100).toFixed(0)} %</span>
                </span>
                <span className="cl-track"><i style={{ width: `${p * 100}%`, background: classColor(c) }} /></span>
              </button>
            )
          })}
        </div>
        {list.length > shown && <div className="md-more"><button className="secondary" onClick={() => setShown(shown + 240)}>Show more ({list.length - shown} left)</button></div>}
      </Block>
    </>
  )
}
