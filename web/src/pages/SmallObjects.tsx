import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { BarPairs, SweepChart } from '../components/Charts'
import { COLOR_A, COLOR_B, DiffViewer } from '../components/DiffViewer'
import { ClassChips } from '../components/OverlayControls'
import { R } from '../components/Readouts'
import { RunPickers } from '../components/RunPickers'
import { SmallPapers } from '../components/SmallPapers'
import { SpotCheck } from '../components/SpotCheck'
import { Block, Icon, Section, Slider } from '../components/ui'
import type { Parsed } from '../replay'
import { base, classNames, loadRun, runLabel, type Loaded } from '../runs'
import {
  bands, count, EDGES, estimate, foundA, foundB, objects, objKey, rate, shuffled, type Count, type Obj, type Verdicts,
} from '../small'
import { tone } from '../theme'
import type { Det } from '../types'

const JUDGE = 'allyolo.judge.v1'
const pc = (x: number) => `${Math.round(x * 100)}%`

function loadVerdicts(pair: string): Verdicts {
  try { return JSON.parse(localStorage.getItem(JUDGE) ?? '{}')[pair] ?? {} } catch { return {} }
}
function saveVerdicts(pair: string, v: Verdicts) {
  try {
    const all = JSON.parse(localStorage.getItem(JUDGE) ?? '{}')
    all[pair] = v
    localStorage.setItem(JUDGE, JSON.stringify(all))
  } catch { /* storage blocked */ }
}

type View = 'compare' | 'papers'
const VIEW = 'allyolo.smallView'

export function SmallObjects(props: { active: boolean; a: string | null; b: string | null; onChange: (a: string | null, b: string | null) => void }) {
  const [view, setView] = useState<View>(() => { try { return localStorage.getItem(VIEW) === 'papers' ? 'papers' : 'compare' } catch { return 'compare' } })
  const pick = (v: View) => { setView(v); try { localStorage.setItem(VIEW, v) } catch { /* storage blocked */ } }
  const tabs = (
    <div className="ds-tabs so-tabs" role="tablist">
      <button role="tab" aria-selected={view === 'compare'} className={view === 'compare' ? 'on' : ''} onClick={() => pick('compare')}><Icon name="small" size={15} /> Compare two runs</button>
      <button role="tab" aria-selected={view === 'papers'} className={view === 'papers' ? 'on' : ''} onClick={() => pick('papers')}><Icon name="book" size={15} /> What papers tried</button>
    </div>
  )
  return view === 'papers' ? <SmallPapers tabs={tabs} /> : <SmallCompare {...props} tabs={tabs} />
}

function SmallCompare({ active, a, b, onChange, tabs }: { active: boolean; a: string | null; b: string | null; onChange: (a: string | null, b: string | null) => void; tabs: ReactNode }) {
  const [LA, setLA] = useState<Loaded | null>(null)
  const [LB, setLB] = useState<Loaded | null>(null)
  const [err, setErr] = useState('')
  const [minConf, setMinConf] = useState(0)
  const [thr, setThr] = useState(0.5)
  const [limit, setLimit] = useState(32)
  const [classes, setClasses] = useState<number[] | null>(null)
  const [frame, setFrame] = useState(0)
  const pair = `${a}|${b}`
  const [verdicts, setVerdicts] = useState<Verdicts>({})

  useEffect(() => {
    setLA(null); setLB(null); setErr(''); setClasses(null)
    if (!a || !b) return
    let dead = false
    Promise.all([loadRun(a), loadRun(b)])
      .then(([x, y]) => {
        if (dead) return
        setLA(x); setLB(y); setFrame(0)
        setMinConf(Math.max(Number(x.detail.params?.conf ?? 0.25), Number(y.detail.params?.conf ?? 0.25)))
      })
      .catch(e => !dead && setErr((e as Error).message))
    return () => { dead = true }
  }, [a, b])
  useEffect(() => setVerdicts(loadVerdicts(pair)), [pair])
  const setVerdict = useCallback((key: string, v: 0 | 1 | undefined) => {
    setVerdicts(old => {
      const next = { ...old }
      if (v === undefined) delete next[key]
      else next[key] = v
      saveVerdicts(pair, next)
      return next
    })
  }, [pair])

  const nm = useMemo(() => (LA && LB ? { ...classNames(LA), ...classNames(LB) } : {}), [LA, LB])
  const labels = useMemo(() => (LA && LB ? [runLabel(LA, LB), runLabel(LB, LA)] : ['', '']), [LA, LB])
  const [lA, lB] = labels
  const classKey = classes ? classes.join(',') : ''
  const filt = useCallback((data: Parsed): Det[][] => {
    const set = classes ? new Set(classes) : null
    return data.frames.map(f => f.filter(d => d[1] >= minConf && (!set || set.has(d[0]))))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [minConf, classKey])
  const fa = useMemo(() => (LA ? filt(LA.data) : []), [LA, filt])
  const fb = useMemo(() => (LB ? filt(LB.data) : []), [LB, filt])
  const W = LA?.data.w || LA?.detail.media?.w || 0
  const H = LA?.data.h || LA?.detail.media?.h || 0

  const objs = useMemo<Obj[]>(
    () => (LA && LB && W ? objects(fa, fb, f => !!LA.data.seen[f] && !!LB.data.seen[f], W, H, thr) : []),
    [LA, LB, fa, fb, W, H, thr],
  )
  const here = useMemo(() => count(objs, 0, limit), [objs, limit])
  const everything = useMemo(() => count(objs, 0, Infinity), [objs])
  const sweep = useMemo(() => EDGES.map(e => count(objs, 0, e)), [objs])
  const rows = useMemo(() => bands().map(bd => ({ bd, c: count(objs, bd.lo, bd.hi) })), [objs])

  const onlyA = useMemo(() => shuffled(objs.filter(o => o.size <= limit && o.ia >= 0 && o.ib < 0), `${pair}|a`), [objs, limit, pair])
  const onlyB = useMemo(() => shuffled(objs.filter(o => o.size <= limit && o.ib >= 0 && o.ia < 0), `${pair}|b`), [objs, limit, pair])
  const judge = (list: Obj[], side: 'a' | 'b') => {
    let n = 0, real = 0
    for (const o of list) {
      const v = verdicts[objKey(o, side)]
      if (v !== undefined) { n++; real += v }
    }
    return rate(n, real)
  }
  const ra = judge(onlyA, 'a'), rb = judge(onlyB, 'b')
  const est = estimate(here, ra, rb)

  // the frames with the most small-object disagreement, and just those boxes, for the viewer
  const view = useMemo(() => {
    const n = Math.max(fa.length, fb.length)
    const sa: Det[][] = Array.from({ length: n }, () => [])
    const sb: Det[][] = Array.from({ length: n }, () => [])
    const diff = new Array<number>(n).fill(-1)
    if (LA && LB) for (let f = 0; f < n; f++) if (LA.data.seen[f] && LB.data.seen[f]) diff[f] = 0
    for (const o of objs) {
      if (o.size > limit) continue
      if (o.ia >= 0) sa[o.f].push(fa[o.f][o.ia])
      if (o.ib >= 0) sb[o.f].push(fb[o.f][o.ib])
      if ((o.ia < 0) !== (o.ib < 0)) diff[o.f]++
    }
    const order = diff.map((d, f) => [d, f] as const).filter(x => x[0] > 0).sort((x, y) => y[0] - x[0])
    const hot: number[] = []
    for (const [, f] of order) {
      if (hot.every(h => Math.abs(h - f) >= 15)) hot.push(f)
      if (hot.length >= 8) break
    }
    return { sa, sb, diff, hot }
  }, [objs, limit, fa, fb, LA, LB])

  const pickers = <RunPickers active={active} a={a} b={b} onChange={onChange} />

  if (!a || !b || err || !LA || !LB) {
    return (
      <div className="work replay">
        <header className="run-head"><div><h1>Small objects</h1><p>Find out which model sees the small things better, and at what size the difference starts.</p></div><span className="spacer" />{tabs}</header>
        {pickers}
        {err && <p className="error">{err}</p>}
        {a && b && !err && <p className="empty">Loading both runs…</p>}
        {!(a && b) && (
          <div className="blank">
            <h2>Pick two runs of the same video.</h2>
            <p>Small things are where models differ most: people in a crowd, cars far away, a weapon in a hand. Choose two runs and decide what counts as small.</p>
          </div>
        )}
      </div>
    )
  }
  if (!W) {
    return <div className="work replay"><header className="run-head"><h1>Small objects</h1><span className="spacer" />{tabs}</header>{pickers}<p className="error">These runs have no frame size saved, so box sizes in pixels cannot be worked out.</p></div>
  }

  const video = LA.detail.source ?? ''
  const sameVideo = LA.detail.source === LB.detail.source
  const canView = LA.detail.source_exists && LA.detail.is_video
  const total = Math.max(LA.data.n, LB.data.n)
  const runConf = Math.max(Number(LA.detail.params?.conf ?? 0.25), Number(LB.detail.params?.conf ?? 0.25))
  const ids = [...new Set([...LA.data.classes, ...LB.data.classes])].sort((x, y) => x - y)
  const smallShareA = everything.all ? (here.both + here.onlyA) / Math.max(1, everything.both + everything.onlyA) : 0
  const smallShareB = (here.both + here.onlyB) / Math.max(1, everything.both + everything.onlyB)
  const gaps = sweep.map(c => foundA(c) - foundB(c))
  const lead = gaps.every(g => g >= 0) ? lA : gaps.every(g => g <= 0) ? lB : null
  const widest = EDGES[gaps.reduce((best, g, i) => (Math.abs(g) > Math.abs(gaps[best]) ? i : best), 0)]
  const classRows = ids.map(id => {
    const only = objs.filter(o => o.cls === id && o.size <= limit)
    const c: Count = { all: only.length, both: only.filter(o => o.ia >= 0 && o.ib >= 0).length, onlyA: only.filter(o => o.ia >= 0 && o.ib < 0).length, onlyB: only.filter(o => o.ib >= 0 && o.ia < 0).length }
    return { id, c }
  }).filter(r => r.c.all > 0).sort((x, y) => y.c.all - x.c.all)

  const findings: string[] = []
  if (!here.all) {
    findings.push(`Neither model found anything up to ${limit} px. Raise the limit or lower the confidence.`)
  } else {
    findings.push(`Up to ${limit} px (the frame is ${W}×${H}) the two models together found ${here.all} objects. ${lA} found ${pc(foundA(here))} of them and ${lB} found ${pc(foundB(here))}; ${here.both} are shared, ${here.onlyA} are only in ${lA} and ${here.onlyB} only in ${lB}.`)
    if (lead && sweep.some(c => c.all)) findings.push(`${lead} finds more at every size limit from ${EDGES[0]} to ${EDGES[EDGES.length - 1]} px. The gap is widest at ${widest} px.`)
    else findings.push(`Neither model leads at every size: the gap changes sign along the size limits, and is widest at ${widest} px.`)
    findings.push(`Small objects make up ${pc(smallShareA)} of what ${lA} reports and ${pc(smallShareB)} of what ${lB} reports.`)
    if (est.verdict === 'A' || est.verdict === 'B') {
      const w = est.verdict === 'A' ? lA : lB, l = est.verdict === 'A' ? lB : lA
      findings.push(`Judged by you on ${ra.n + rb.n} sampled boxes: ${w} finds more real objects up to ${limit} px (about ${Math.round(est.verdict === 'A' ? est.realA : est.realB)} against ${Math.round(est.verdict === 'A' ? est.realB : est.realA)} for ${l}). The ranges do not overlap, so this is unlikely to be chance.`)
    } else if (est.verdict === 'tie') {
      findings.push(`Judged by you on ${ra.n + rb.n} sampled boxes: about ${Math.round(est.realA)} real objects for ${lA} and ${Math.round(est.realB)} for ${lB}, but the ranges overlap. Mark more boxes to settle it.`)
    } else {
      findings.push(`Counting boxes cannot say who is right: a box only one model found may be a real find or a false alarm. Mark at least 8 boxes from each side in the spot-check below to get a verdict.`)
    }
  }
  if (!sameVideo) findings.push('The two runs used different videos, so frames do not line up and these numbers mean little.')

  const download = () => {
    const L: string[] = [`# Small objects: ${lA} vs ${lB}`, '', `Video: ${base(video)}. Frame ${W}×${H}. Confidence from ${minConf.toFixed(2)}, boxes match at overlap ${thr.toFixed(2)}.`, '', 'Size is the square root of the box area in pixels of the original frame.', '', '## Findings', '']
    findings.forEach(x => L.push(`- ${x}`))
    L.push('', '## By size', '', `| size (px) | objects | found by ${lA} | found by ${lB} | shared | only ${lA} | only ${lB} |`, '|---|---|---|---|---|---|---|')
    rows.forEach(({ bd, c }) => L.push(`| ${bd.label} | ${c.all} | ${c.all ? pc(foundA(c)) : '-'} | ${c.all ? pc(foundB(c)) : '-'} | ${c.both} | ${c.onlyA} | ${c.onlyB} |`))
    L.push('', `## Up to ${limit} px, by class`, '', `| class | objects | shared | only ${lA} | only ${lB} |`, '|---|---|---|---|---|')
    classRows.forEach(({ id, c }) => L.push(`| ${nm[id] ?? id} | ${c.all} | ${c.both} | ${c.onlyA} | ${c.onlyB} |`))
    if (ra.n + rb.n) {
      L.push('', '## Spot-check', '', `| | boxes marked | real | share real (95% range) |`, '|---|---|---|---|')
      L.push(`| only ${lA} | ${ra.n} | ${ra.real} | ${ra.n ? `${pc(ra.p)} (${pc(ra.lo)}–${pc(ra.hi)})` : '-'} |`, `| only ${lB} | ${rb.n} | ${rb.real} | ${rb.n ? `${pc(rb.p)} (${pc(rb.lo)}–${pc(rb.hi)})` : '-'} |`)
      L.push('', `Estimated real objects up to ${limit} px: ${lA} ${Math.round(est.realA)}, ${lB} ${Math.round(est.realB)}. Objects both models missed are not counted.`)
    }
    const el = document.createElement('a')
    el.href = URL.createObjectURL(new Blob([L.join('\n') + '\n'], { type: 'text/markdown' }))
    el.download = `small_objects_${lA}_vs_${lB}.md`.replace(/[^\w.-]+/g, '_')
    el.click()
    URL.revokeObjectURL(el.href)
  }

  const f = Math.min(frame, Math.max(0, total - 1))
  const bandLabels = rows.map(r => r.bd.label)
  const tdr = (r: ReturnType<typeof rate>) => (r.n ? `${pc(r.p)} (${pc(r.lo)}–${pc(r.hi)})` : '–')

  return (
    <div className="work replay report">
      <header className="run-head">
        <div>
          <h1><span style={{ color: tone(COLOR_A) }}>{lA}</span> vs <span style={{ color: tone(COLOR_B) }}>{lB}</span>, small objects</h1>
          <p>{base(video)} · frame {W}×{H} · small means up to {limit} px</p>
        </div>
        <span className="spacer" />
        {tabs}
        <button className="secondary" onClick={download}><Icon name="save" size={15} /> Download</button>
      </header>
      {pickers}
      {!sameVideo && <div className="notice">These two runs used different videos, so frame numbers do not line up.</div>}

      <div className="replay-grid">
        <div className="col">
          <Block title="Findings" note="Written from the numbers below.">
            <ul className="findings">{findings.map((t, i) => <li key={i}>{t}</li>)}</ul>
          </Block>

          <Block title="At this size" note={`Objects up to ${limit} px across, counted from both models.`}>
            <div className="readouts">
              <R n={String(here.all)} label="Objects found" sub="by at least one model" />
              <R n={pc(foundA(here))} label={`Found by ${lA}`} sub={`${here.both + here.onlyA} objects`} />
              <R n={pc(foundB(here))} label={`Found by ${lB}`} sub={`${here.both + here.onlyB} objects`} />
              <R n={String(here.both)} label="Found by both" sub={`${here.onlyA} only ${lA}, ${here.onlyB} only ${lB}`} />
            </div>
          </Block>

          <Block title="How the answer changes with the size limit" note="Share of all objects up to each limit that each model finds. Click a limit to use it.">
            <div className="charts one">
              <SweepChart
                title="Objects found, by size limit"
                xs={EDGES}
                unit=" px"
                mark={EDGES.includes(limit) ? limit : undefined}
                onPick={setLimit}
                series={[
                  { name: lA, color: COLOR_A, values: sweep.map(foundA) },
                  { name: lB, color: COLOR_B, values: sweep.map(foundB) },
                ]}
              />
            </div>
            <table className="classes cmp">
              <thead><tr><th>Size (px)</th><th>Objects</th><th>Found by {lA}</th><th>Found by {lB}</th><th>Shared</th><th>Only {lA}</th><th>Only {lB}</th></tr></thead>
              <tbody>
                {rows.map(({ bd, c }) => (
                  <tr key={bd.label} className={bd.hi <= limit ? 'in' : ''}>
                    <td>{bd.label}</td><td>{c.all}</td><td>{c.all ? pc(foundA(c)) : '–'}</td><td>{c.all ? pc(foundB(c)) : '–'}</td><td>{c.both}</td><td>{c.onlyA}</td><td>{c.onlyB}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="hint tight">Rows shaded are inside the current limit. An object counts as found by both when the boxes have the same class and overlap by {thr.toFixed(2)} or more.</p>
          </Block>

          <Block title="Size of what each model reports" note="How many boxes each model draws at each size.">
            <div className="charts one">
              <BarPairs
                title="Boxes by size (px)"
                labels={bandLabels}
                a={rows.map(r => r.c.both + r.c.onlyA)}
                b={rows.map(r => r.c.both + r.c.onlyB)}
                labelA={lA} labelB={lB} colorA={COLOR_A} colorB={COLOR_B}
              />
            </div>
          </Block>

          <Block title="Which classes are small" note={`Up to ${limit} px.`}>
            {classRows.length ? (
              <table className="classes cmp">
                <thead><tr><th>Class</th><th>Objects</th><th>Shared</th><th>Only {lA}</th><th>Only {lB}</th><th>Found by {lA}</th><th>Found by {lB}</th></tr></thead>
                <tbody>
                  {classRows.map(({ id, c }) => (
                    <tr key={id}><td>{nm[id] ?? id}</td><td>{c.all}</td><td>{c.both}</td><td>{c.onlyA}</td><td>{c.onlyB}</td><td>{pc(foundA(c))}</td><td>{pc(foundB(c))}</td></tr>
                  ))}
                </tbody>
              </table>
            ) : <p className="empty">No objects at this size.</p>}
          </Block>

          <Block title="Who is right? Mark a sample" note="A box that only one model found is either a real find or a false alarm. Mark some, and the page estimates the rest.">
            {canView ? (
              <>
                <div className="verdicts">
                  <div><b style={{ color: tone(COLOR_A) }}>{lA}</b><span>{ra.n} marked, {tdr(ra)} real</span></div>
                  <div><b style={{ color: tone(COLOR_B) }}>{lB}</b><span>{rb.n} marked, {tdr(rb)} real</span></div>
                </div>
                {here.all > 0 && (
                  <table className="classes cmp">
                    <thead><tr><th /><th>{lA}</th><th>{lB}</th></tr></thead>
                    <tbody>
                      <tr><td>Boxes up to {limit} px</td><td>{here.both + here.onlyA}</td><td>{here.both + here.onlyB}</td></tr>
                      <tr><td>Real objects found, estimated</td>
                        <td>{ra.n ? `${Math.round(est.realA)} (${Math.round(est.realALo)}–${Math.round(est.realAHi)})` : '–'}</td>
                        <td>{rb.n ? `${Math.round(est.realB)} (${Math.round(est.realBLo)}–${Math.round(est.realBHi)})` : '–'}</td></tr>
                      <tr><td>Share of its boxes that are real</td><td>{ra.n ? pc(est.precA) : '–'}</td><td>{rb.n ? pc(est.precB) : '–'}</td></tr>
                      <tr><td>Share of real objects it finds</td><td>{ra.n && rb.n ? pc(est.recallA) : '–'}</td><td>{ra.n && rb.n ? pc(est.recallB) : '–'}</td></tr>
                    </tbody>
                  </table>
                )}
                <p className="hint tight">Objects that both models missed cannot be counted. Take the boxes in the order shown, without picking the easy ones, so the sample stays fair. Your marks are kept in this browser.</p>
                <SpotCheck src={video} onlyA={onlyA} onlyB={onlyB} labelA={lA} labelB={lB} names={nm} verdicts={verdicts} setVerdict={setVerdict} />
              </>
            ) : <p className="empty">The video file is not available any more, so boxes cannot be shown.</p>}
          </Block>

          <Block title="Where they differ on small objects" note="Only boxes up to the limit are drawn. Thick boxes are found by one model only.">
            {canView ? (
              <>
                <DiffViewer
                  src={video} total={total} frame={f} setFrame={setFrame}
                  fa={view.sa[f] ?? []} fb={view.sb[f] ?? []} thr={thr}
                  labelA={lA} labelB={lB} names={nm} diff={view.diff} hotspots={view.hot}
                />
                {view.hot.length > 0 && (
                  <div className="chips hot">
                    {view.hot.map(h => <button key={h} className={`chip ${h === f ? 'sel' : ''}`} onClick={() => setFrame(h)}>Frame {h + 1} · {view.diff[h]} differ</button>)}
                  </div>
                )}
              </>
            ) : <p className="empty">The video file is not available any more, so frames cannot be shown.</p>}
          </Block>
        </div>

        <aside className="col side">
          <Section title="What counts as small" icon="small">
            <Slider label="Small means up to (px)" value={limit} min={8} max={128} step={2} format={v => `${v} px`} onChange={setLimit} />
            <div className="chips">
              {[16, 24, 32, 48, 64].map(v => <button key={v} className={`chip ${limit === v ? 'sel' : ''}`} onClick={() => setLimit(v)}>{v} px</button>)}
            </div>
            <p className="hint">Size is the square root of the box area, in pixels of the original frame. A 32 px object covers about 32×32 pixels, the usual limit for “small” in the COCO benchmark.</p>
          </Section>
          <Section title="Filters" icon="filter" aside={<span className="live-dot">instant</span>}>
            <Slider label="Confidence" value={Math.max(minConf, runConf)} min={runConf} max={1} step={0.01} format={v => v.toFixed(2)} onChange={setMinConf} />
            <Slider label="Boxes count as the same when overlap is at least" value={thr} min={0.1} max={0.95} step={0.05} format={v => v.toFixed(2)} onChange={setThr} />
            <ClassChips ids={ids} names={nm} selected={classes} onChange={setClasses} />
          </Section>
        </aside>
      </div>
    </div>
  )
}
