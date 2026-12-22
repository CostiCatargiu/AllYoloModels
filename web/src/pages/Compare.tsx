import { useCallback, useEffect, useMemo, useState } from 'react'
import { Histogram, RunChart } from '../components/Charts'
import { COLOR_A, COLOR_B, DiffViewer } from '../components/DiffViewer'
import { ClassChips } from '../components/OverlayControls'
import { R } from '../components/Readouts'
import { RunPickers } from '../components/RunPickers'
import { Block, Icon, Section, Slider } from '../components/ui'
import { analyse, conclusions, markdown, type Side } from '../compare'
import { base, classNames, loadRun, ranTogether, runLabel, when, type Loaded } from '../runs'
import type { Parsed } from '../replay'
import type { Det } from '../types'
import { objects } from '../small'
import { tone } from '../theme'

export function Compare({ active, a, b, onChange, onSmall }: { active: boolean; a: string | null; b: string | null; onChange: (a: string | null, b: string | null) => void; onSmall: (a: string, b: string) => void }) {
  const [LA, setLA] = useState<Loaded | null>(null)
  const [LB, setLB] = useState<Loaded | null>(null)
  const [err, setErr] = useState('')
  const [minConf, setMinConf] = useState(0)
  const [thr, setThr] = useState(0.5)
  const [classes, setClasses] = useState<number[] | null>(null)
  const [frame, setFrame] = useState(0)

  useEffect(() => {
    setLA(null); setLB(null); setErr(''); setClasses(null)
    if (!a || !b) return
    let dead = false
    Promise.all([loadRun(a), loadRun(b)])
      .then(([x, y]) => {
        if (dead) return
        setLA(x); setLB(y)
        setMinConf(Math.max(Number(x.detail.params?.conf ?? 0.25), Number(y.detail.params?.conf ?? 0.25)))
        setFrame(0)
      })
      .catch(e => !dead && setErr((e as Error).message))
    return () => { dead = true }
  }, [a, b])

  const sides = useMemo(() => {
    if (!LA || !LB) return null
    const nm = { ...classNames(LA), ...classNames(LB) }
    const A: Side = { label: runLabel(LA, LB), model: LA.detail.model ?? '', data: LA.data, names: nm }
    const B: Side = { label: runLabel(LB, LA), model: LB.detail.model ?? '', data: LB.data, names: nm }
    return { A, B, nm }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [LA, LB])

  const classKey = classes ? classes.join(',') : ''
  const filt = useCallback((data: Parsed): Det[][] => {
    const set = classes ? new Set(classes) : null
    return data.frames.map(f => f.filter(d => d[1] >= minConf && (!set || set.has(d[0]))))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [minConf, classKey])
  const fa = useMemo(() => (LA ? filt(LA.data) : []), [LA, filt])
  const fb = useMemo(() => (LB ? filt(LB.data) : []), [LB, filt])
  const res = useMemo(() => (sides ? analyse(fa, fb, sides.A, sides.B, thr) : null), [sides, fa, fb, thr])

  const overlap = useMemo(() => (LA && LB ? ranTogether(LA, LB) : false), [LA, LB])

  const pickers = <RunPickers active={active} a={a} b={b} onChange={onChange} />

  if (!a || !b || err || !LA || !LB || !sides || !res) {
    return (
      <div className="work replay">
        <header className="run-head"><div><h1>Compare two runs</h1><p>Line two models up on the same video and see where they differ.</p></div></header>
        {pickers}
        {err && <p className="error">{err}</p>}
        {a && b && !err && <p className="empty">Loading both runs…</p>}
        {!(a && b) && (
          <div className="blank">
            <h2>Pick two runs of the same video.</h2>
            <p>
              The easiest way: press <b>Compare two models</b> on the Inference page, give both the same video with the loop switched off, and open the report when both have finished.
              Any two saved runs (Inference page, under Saved runs) work too.
            </p>
          </div>
        )}
      </div>
    )
  }

  const { A, B, nm } = sides
  const sameVideo = LA.detail.source === LB.detail.source
  const runConf = Math.max(Number(LA.detail.params?.conf ?? 0.25), Number(LB.detail.params?.conf ?? 0.25))
  const total = Math.max(LA.data.n, LB.data.n)
  const found = conclusions(res, A, B, thr, overlap, nm)
  const w = LA.data.w, h = LA.data.h
  if (w && res.totals.onlyA + res.totals.onlyB > 0) {
    const objs = objects(fa, fb, f => !!LA.data.seen[f] && !!LB.data.seen[f], w, h, thr)
    const one = objs.filter(o => (o.ia < 0) !== (o.ib < 0))
    const small = one.filter(o => o.size <= 32).length
    if (one.length) found.splice(found.length - 1, 0, `Of the ${one.length} objects only one model found, ${Math.round((small / one.length) * 100)}% are up to 32 px across (the frame is ${w}×${h}). Open Small objects to see which model finds them better, and which of those boxes are real.`)
  }
  const ids = [...new Set([...LA.data.classes, ...LB.data.classes])].sort((x, y) => x - y)
  const fast = res.ms.a.mean && res.ms.b.mean ? (res.ms.a.mean < res.ms.b.mean ? A : B) : null
  const ratio = res.ms.a.mean && res.ms.b.mean ? Math.max(res.ms.a.mean, res.ms.b.mean) / Math.min(res.ms.a.mean, res.ms.b.mean) : 0
  const video = LA.detail.source ?? ''
  const series = (f: (i: number) => number, s: 'a' | 'b') => ({ name: s === 'a' ? A.label : B.label, color: s === 'a' ? COLOR_A : COLOR_B, values: Array.from({ length: total }, (_, i) => f(i)) })

  const download = () => {
    const blob = new Blob([markdown(res, A, B, { video: base(video), conf: minConf, thr }, found, nm)], { type: 'text/markdown' })
    const el = document.createElement('a')
    el.href = URL.createObjectURL(blob)
    el.download = `compare_${A.label}_vs_${B.label}.md`.replace(/[^\w.-]+/g, '_')
    el.click()
    URL.revokeObjectURL(el.href)
  }

  const canView = LA.detail.source_exists && LA.detail.is_video

  return (
    <div className="work replay report">
      <header className="run-head">
        <div>
          <h1><span style={{ color: tone(COLOR_A) }}>{A.label}</span> vs <span style={{ color: tone(COLOR_B) }}>{B.label}</span></h1>
          <p>{base(video)} · {res.compared.length} frames compared · confidence {minConf.toFixed(2)} and up</p>
        </div>
        <span className="spacer" />
        <button className="secondary" onClick={() => onSmall(a, b)}><Icon name="small" size={15} /> Small objects</button>
        <button className="secondary" onClick={download}><Icon name="save" size={15} /> Download report</button>
        <button className="secondary" onClick={() => window.print()}>Print</button>
      </header>
      {pickers}
      {!sameVideo && <div className="notice">These two runs used different videos ({base(LA.detail.source ?? '')} and {base(LB.detail.source ?? '')}), so frame numbers do not line up and the comparison may mean little.</div>}

      <div className="replay-grid">
        <div className="col">
          <Block title="Conclusions" note="Written from the numbers below.">
            <ul className="findings">{found.map((t, i) => <li key={i}>{t}</li>)}</ul>
          </Block>

          <Block title="At a glance">
            <div className="readouts">
              <R n={ratio ? `${ratio.toFixed(1)}×` : '–'} label="Speed difference" sub={fast ? `${fast.label} is faster` : 'no timings saved'} />
              <R n={`${Math.round(res.agreement * 100)}`} unit="%" label="Boxes that agree" sub={`${res.totals.both} shared of ${res.totals.a} and ${res.totals.b}`} />
              <R n={String(res.totals.a)} label={`Detections, ${A.label}`} sub={`${res.totals.onlyA} only from this model`} />
              <R n={String(res.totals.b)} label={`Detections, ${B.label}`} sub={`${res.totals.onlyB} only from this model`} />
            </div>
          </Block>

          <Block title="Speed" note="Model time per frame, taken from both runs.">
            {overlap && <p className="hint tight">These two ran at the same time, so each slowed the other. Run them one after the other for a fair speed number.</p>}
            <table className="classes cmp">
              <thead><tr><th /><th><i className="sw" style={{ background: COLOR_A }} />{A.label}</th><th><i className="sw" style={{ background: COLOR_B }} />{B.label}</th></tr></thead>
              <tbody>
                {([['Mean per frame', 'mean'], ['Median', 'median'], ['95th percentile', 'p95'], ['Slowest frame', 'max']] as const).map(([t, k]) => (
                  <tr key={k}><td>{t}</td><td>{res.ms.a[k].toFixed(1)} ms</td><td>{res.ms.b[k].toFixed(1)} ms</td></tr>
                ))}
                <tr><td>Model alone</td><td>{res.ms.a.mean ? (1000 / res.ms.a.mean).toFixed(0) : '–'} fps</td><td>{res.ms.b.mean ? (1000 / res.ms.b.mean).toFixed(0) : '–'} fps</td></tr>
              </tbody>
            </table>
            <div className="charts one">
              <RunChart title="Time per frame (ms)" series={[series(i => LA.data.ms[i] ?? 0, 'a'), series(i => LB.data.ms[i] ?? 0, 'b')]} frame={frame} agg="mean" unit=" ms" onSeek={setFrame} />
            </div>
          </Block>

          <Block title="What each model finds" note="Counted with the filters on the right.">
            <table className="classes cmp">
              <thead>
                <tr><th>Class</th><th>{A.label}</th><th>{B.label}</th><th>Shared</th><th>Only {A.label}</th><th>Only {B.label}</th><th>Conf. {A.label}</th><th>Conf. {B.label}</th></tr>
              </thead>
              <tbody>
                {res.classes.map(c => (
                  <tr key={c.id}>
                    <td>{nm[c.id] ?? c.id}</td><td>{c.a}</td><td>{c.b}</td><td>{c.both}</td><td>{c.a - c.both}</td><td>{c.b - c.both}</td>
                    <td>{c.a ? (c.confA / c.a).toFixed(2) : '–'}</td><td>{c.b ? (c.confB / c.b).toFixed(2) : '–'}</td>
                  </tr>
                ))}
                <tr className="sum"><td>Total</td><td>{res.totals.a}</td><td>{res.totals.b}</td><td>{res.totals.both}</td><td>{res.totals.onlyA}</td><td>{res.totals.onlyB}</td><td>{res.conf.a.toFixed(2)}</td><td>{res.conf.b.toFixed(2)}</td></tr>
              </tbody>
            </table>
            <div className="charts">
              <RunChart title="Detections per frame" series={[series(i => res.perFrame[i]?.a ?? 0, 'a'), series(i => res.perFrame[i]?.b ?? 0, 'b')]} frame={frame} agg="max" digits={0} onSeek={setFrame} />
              <Histogram a={res.hist.a} b={res.hist.b} labelA={A.label} labelB={B.label} colorA={COLOR_A} colorB={COLOR_B} />
            </div>
          </Block>

          <Block title="Where they disagree" note="Thick boxes are found by only one model. Look at these frames to judge who is right.">
            {canView ? (
              <>
                <DiffViewer
                  src={LA.detail.source!}
                  total={total}
                  frame={Math.min(frame, Math.max(0, total - 1))}
                  setFrame={setFrame}
                  fa={fa[frame] ?? []}
                  fb={fb[frame] ?? []}
                  thr={thr}
                  labelA={A.label}
                  labelB={B.label}
                  names={nm}
                  diff={res.diff}
                  hotspots={res.hotspots}
                />
                {res.hotspots.length > 0 && (
                  <div className="chips hot">
                    {res.hotspots.map(f => (
                      <button key={f} className={`chip ${f === frame ? 'sel' : ''}`} onClick={() => setFrame(f)}>Frame {f + 1} · {res.diff[f]} differ</button>
                    ))}
                  </div>
                )}
              </>
            ) : (
              <p className="empty">The video file is not available any more, so frames cannot be shown. The numbers above still hold.</p>
            )}
          </Block>
        </div>

        <aside className="col side">
          <Section title="Filters" icon="filter" aside={<span className="live-dot">instant</span>}>
            <Slider label="Confidence" value={Math.max(minConf, runConf)} min={runConf} max={1} step={0.01} format={v => v.toFixed(2)} onChange={setMinConf} />
            <p className="hint">Both runs are cut at the same confidence, so the comparison is fair. The runs saved detections from {runConf.toFixed(2)} up.</p>
            <Slider label="Boxes count as the same when overlap is at least" value={thr} min={0.1} max={0.95} step={0.05} format={v => v.toFixed(2)} onChange={setThr} />
            <ClassChips ids={ids} names={nm} selected={classes} onChange={setClasses} />
          </Section>
          <Section title="The two runs" icon="folder" open={false}>
            <dl className="facts">
              {([['A', LA, A, COLOR_A], ['B', LB, B, COLOR_B]] as const).map(([k, L, S, col]) => (
                <div key={k} className="facts-group">
                  <dt style={{ color: col }}>{S.label}</dt>
                  <dd>{L.detail.weights ? base(L.detail.weights) : 'pretrained'} · conf {String(L.detail.params?.conf ?? '–')} · {L.data.n} frames · {when(L.detail.created)}</dd>
                </div>
              ))}
            </dl>
          </Section>
        </aside>
      </div>
    </div>
  )
}
