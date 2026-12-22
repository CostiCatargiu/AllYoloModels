import type { ReactNode } from 'react'
import type { AutoRun, AutoStats } from '../../types'
import { Icon } from '../ui'
import { IDEAS } from './coco'
import { n0, pct, secs } from './common'

/* What to do next, in words, from the numbers of a result: each tip with one action when there is one. */
export interface TryPatch { words?: Record<string, string>; slice?: boolean }
interface Tip { tone: 'good' | 'warn' | 'info'; text: ReactNode; act?: { label: string; run: () => void } }

/** Words worth adding for a class: those of the same class in the suggestions, not used yet. */
export function moreWords(name: string, now: string[]) {
  const idea = IDEAS.find(x => x.name.toLowerCase() === name.toLowerCase())
  const have = new Set(now.map(w => w.toLowerCase()))
  return (idea?.words ?? '').split(',').map(w => w.trim()).filter(w => w && !have.has(w.toLowerCase()))
}

export function Tips({ r, s, thr, set, onTry, onCheck, found, onAll, busy }: {
  r: AutoRun; s: AutoStats; thr: (number | null)[]; set: (i: number, v: number | null) => void; onTry?: (p: TryPatch) => void
  onCheck?: () => void; found?: number | null; onAll?: () => void; busy?: boolean
}) {
  const tips: Tip[] = []
  const on = r.classes.map((_, i) => thr[i] != null)
  r.classes.forEach((c, i) => {
    if (!on[i]) return
    const k = s.classes[i], e = k.eval, name = c.name
    if (e && e.gt >= 3 && e.r != null && e.r < 0.5) {
      const lower = e.best && e.best.t < (thr[i] ?? 1) - 0.04 && (e.best.r ?? 0) > e.r + 0.08 ? e.best : null
      const extra = moreWords(name, c.prompts)
      if (lower) tips.push({ tone: 'warn', text: <><b>{name}</b>: only {pct(e.r)} of the {n0(e.gt)} labelled ones are found. At {Math.round(lower.t * 100)}% it finds {pct(lower.r)}, with precision {pct(lower.p)}.</>,
        act: { label: `Set ${name} to ${Math.round(lower.t * 100)}%`, run: () => set(i, Math.max(r.floor, lower.t)) } })
      else if (extra.length && onTry) tips.push({ tone: 'warn', text: <><b>{name}</b>: only {pct(e.r)} of the {n0(e.gt)} labelled ones are found. More words often help: <i>{extra.join(', ')}</i>.</>,
        act: { label: 'Add the words and try again', run: () => onTry({ words: { [name]: [...c.prompts, ...extra].join(', ') } }) } })
      else tips.push({ tone: 'warn', text: <><b>{name}</b>: only {pct(e.r)} of the {n0(e.gt)} labelled ones are found. Describe it in other words too (what it looks like, what it is made of, where it usually is), or compare with another model.</> })
    }
    if (e && e.fp >= 3 && e.p != null && e.p < 0.6) {
      const up = e.best && e.best.t > (thr[i] ?? 0) + 0.04 && (e.best.p ?? 0) > e.p + 0.08 ? e.best : null
      tips.push({ tone: 'warn', text: <><b>{name}</b>: {n0(e.fp)} of its boxes are wrong (precision {pct(e.p)}).{up ? ` At ${Math.round(up.t * 100)}% precision is ${pct(up.p)} and F1 the best.` : ' More specific words, or “one class per object”, usually help.'}</>,
        act: up ? { label: `Set ${name} to ${Math.round(up.t * 100)}%`, run: () => set(i, up.t) } : undefined })
    }
    if (!e && k.objects === 0) {
      const below = r.hist[i].slice(Math.round(r.floor * 100), Math.round((thr[i] ?? 0) * 100)).reduce((a, b) => a + b, 0)
      tips.push({ tone: 'warn', text: below ? <><b>{name}</b>: nothing above {Math.round((thr[i] ?? 0) * 100)}%, but {n0(below)} less sure boxes below it. Lower the slider and look at them on the Pictures tab.</>
        : <><b>{name}</b>: not found at all. Try other words, or another model.</>,
      act: below ? { label: `Set ${name} to ${Math.round(r.floor * 100)}%`, run: () => set(i, r.floor) } : undefined })
    }
    if (k.objects >= 5 && k.small / k.objects > 0.4 && !r.slice && onTry && !r.combined)
      tips.push({ tone: 'info', text: <><b>{name}</b>: {pct(k.small / k.objects)} of the boxes are small (under 32 px). Searching in tiles finds more small objects (slower).</>,
        act: { label: 'Try again with tiles', run: () => onTry({ slice: true }) } })
  })
  if (found) tips.push({ tone: 'info', text: <>Where the model is sure, it disagrees with your labels {n0(found)} times: some may be mistakes in the labels.</>, act: onCheck ? { label: 'Check the labels', run: onCheck } : undefined })
  if (!s.eval && r.own.length && r.scope !== 'unlabeled') {
    const own = r.own.map(x => x.toLowerCase())
    if (!r.classes.some(c => own.includes(c.name.toLowerCase())))
      tips.push({ tone: 'info', text: <>The dataset has labels ({r.own.slice(0, 6).join(', ')}{r.own.length > 6 ? ', …' : ''}), but no class here has one of these names. Name a class the same way to get precision, recall and a check of the labels.</> })
  }
  if (r.trial && onAll) {
    const left = r.total - r.done
    const est = s.per_image_s ? s.per_image_s * left : null
    const good = !tips.some(t => t.tone === 'warn')
    tips.push({ tone: good ? 'good' : 'info', text: <>{good ? 'This trial looks fine. ' : 'When the trial looks right, '}label the other {n0(left)} pictures{est ? <> (about {secs(est)} on {r.timing?.device ?? 'this device'})</> : ''}.</>,
      act: busy ? undefined : { label: `Label all ${n0(r.total)}`, run: onAll } })
  }
  if (!tips.length) {
    if (s.eval) tips.push({ tone: 'good', text: <>Nothing stands out: mAP50 {pct(s.eval.total.map50, 1)}, precision {pct(s.eval.total.p)}, recall {pct(s.eval.total.r)}. Save the labels, or compare with another model to be sure.</> })
    else return null
  }
  return (
    <section className="md-card al-tips">
      <header><h3>Tips</h3><span className="md-hint">From the numbers of this result</span></header>
      <ul>{tips.map((t, k) => (
        <li key={k} className={t.tone}>
          <Icon name={t.tone === 'good' ? 'check' : t.tone === 'warn' ? 'warn' : 'info'} size={14} />
          <span>{t.text}</span>
          {t.act && <button className="secondary sm" onClick={t.act.run}>{t.act.label}</button>}
        </li>
      ))}</ul>
    </section>
  )
}
