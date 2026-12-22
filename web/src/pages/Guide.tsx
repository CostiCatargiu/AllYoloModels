import { useEffect, useMemo, useState } from 'react'
import { Icon } from '../components/ui'
import type { Family, ModelStats, Task } from '../types'

/* A guide to the kinds of models in AllYolo: what each kind gives you (classification, detection, segmentation, pose)
   and how one-stage and two-stage detectors get there. Drawings are made here (SVG); the numbers come from the
   catalog's published figures (model_stats.yaml). */

type Obj = 'person' | 'dog' | 'car'
const COL: Record<Obj, string> = { person: '#2F5BEA', dog: '#C2611F', car: '#1A9334' }
const BOX: Record<Obj, [number, number, number, number]> = { person: [86, 88, 154, 254], dog: [150, 198, 244, 258], car: [246, 146, 442, 262] }
const KPTS: [number, number][] = [[120, 104], [116, 100], [124, 100], [112, 103], [128, 103], [104, 128], [136, 128], [98, 158], [142, 158], [95, 186], [147, 184], [110, 188], [130, 188], [108, 220], [132, 220], [106, 250], [134, 250]]
const SKEL = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]]

/** A street with a person, a dog and a car: the same picture for every kind of model. */
function Street({ children, dim = false }: { children?: React.ReactNode; dim?: boolean }) {
  return (
    <svg className="gd-scene" viewBox="0 0 480 300" role="img" aria-label="A street with a person walking a dog next to a car">
      <defs>
        <linearGradient id="gd-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#9DC3E6" /><stop offset="1" stopColor="#D9E8F3" /></linearGradient>
      </defs>
      <g opacity={dim ? 0.45 : 1}>
        <rect width="480" height="300" fill="url(#gd-sky)" />
        <rect x="0" y="60" width="70" height="150" fill="#B9A58E" /><rect x="350" y="40" width="130" height="170" fill="#C9B8A2" />
        {[0, 1, 2].map(i => <rect key={i} x={366 + i * 38} y="62" width="22" height="30" fill="#8FA9BF" />)}
        {[0, 1, 2].map(i => <rect key={`b${i}`} x={366 + i * 38} y="110" width="22" height="30" fill="#8FA9BF" />)}
        <rect x="0" y="206" width="480" height="94" fill="#8E9499" /><rect x="0" y="200" width="480" height="10" fill="#B7BCC0" />
        {[0, 1, 2, 3, 4].map(i => <rect key={`l${i}`} x={20 + i * 100} y="276" width="50" height="5" fill="#E8E8E8" />)}
        <rect x="200" y="72" width="5" height="132" fill="#4A5560" /><rect x="192" y="56" width="21" height="44" rx="4" fill="#2B3238" />
        <circle cx="202.5" cy="66" r="5" fill="#E0463A" /><circle cx="202.5" cy="78" r="5" fill="#5A4A1A" /><circle cx="202.5" cy="90" r="5" fill="#2F4A2F" />
        {/* car */}
        <path d="M252 232 L252 200 Q256 186 276 184 L304 156 Q312 150 330 150 L392 150 Q408 150 418 166 L432 186 Q440 190 440 204 L440 232 Z" fill="#C7432F" />
        <path d="M312 160 L330 158 L330 184 L290 184 Z M338 158 L392 158 Q402 158 408 168 L418 184 L338 184 Z" fill="#B8D4EA" />
        <circle cx="290" cy="236" r="20" fill="#22272B" /><circle cx="290" cy="236" r="9" fill="#9AA3AA" />
        <circle cx="402" cy="236" r="20" fill="#22272B" /><circle cx="402" cy="236" r="9" fill="#9AA3AA" />
        {/* person */}
        <path d="M108 128 L132 128 L134 190 L106 190 Z" fill="#3B4E6B" />
        <path d="M106 130 L97 158 L94 186" stroke="#3B4E6B" strokeWidth="8" fill="none" strokeLinecap="round" />
        <path d="M134 130 L142 158 L147 184" stroke="#3B4E6B" strokeWidth="8" fill="none" strokeLinecap="round" />
        <path d="M112 188 L108 220 L106 250 M128 188 L132 220 L134 250" stroke="#2A2F38" strokeWidth="10" fill="none" strokeLinecap="round" />
        <circle cx="120" cy="106" r="15" fill="#E2B593" /><path d="M105 102 Q120 84 135 102 Q128 94 120 95 Q112 94 105 102 Z" fill="#3A2A20" />
        <path d="M147 186 Q170 200 186 214" stroke="#222" strokeWidth="1.5" fill="none" />
        {/* dog */}
        <ellipse cx="196" cy="230" rx="34" ry="14" fill="#C99A55" />
        <circle cx="228" cy="214" r="12" fill="#C99A55" /><ellipse cx="236" cy="219" rx="7" ry="5" fill="#B4874A" /><circle cx="231" cy="210" r="2" fill="#222" />
        <path d="M222 204 L218 194 L228 202 Z" fill="#A87A3E" />
        <path d="M172 238 L170 256 M184 240 L183 256 M208 240 L209 256 M220 236 L222 256" stroke="#B4874A" strokeWidth="6" strokeLinecap="round" />
        <path d="M163 226 Q150 214 154 204" stroke="#C99A55" strokeWidth="5" fill="none" strokeLinecap="round" />
      </g>
      {children}
    </svg>
  )
}

function Box({ o, label, score, faint = false, dash = false }: { o: Obj; label?: string; score?: number; faint?: boolean; dash?: boolean }) {
  const [x1, y1, x2, y2] = BOX[o]
  const t = label ?? `${o}${score != null ? ` ${score.toFixed(2)}` : ''}`
  return (
    <g className="gd-box" opacity={faint ? 0.55 : 1}>
      <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={COL[o]} strokeWidth={faint ? 1.5 : 3} strokeDasharray={dash ? '5 4' : undefined} rx="2" />
      {!faint && <><rect x={x1 - 1.5} y={y1 - 17} width={t.length * 6.6 + 10} height="17" fill={COL[o]} rx="2" /><text x={x1 + 4} y={y1 - 5} className="gd-lbl">{t}</text></>}
    </g>
  )
}

const MASKS: Record<Obj, string> = {
  person: 'M106 100 Q120 84 135 100 L136 116 L132 128 L140 132 L149 186 L141 190 L134 190 L134 222 L138 252 L126 252 L124 222 L120 196 L116 222 L112 252 L100 252 L104 220 L106 190 L94 190 L90 156 L106 128 L106 116 Z',
  dog: 'M154 206 Q150 214 162 224 Q164 216 172 216 L216 216 L218 196 L230 200 Q244 210 242 224 L228 228 L222 258 L216 258 L210 244 L186 244 L184 258 L176 258 L172 242 Q160 238 162 228 Z',
  car: 'M250 234 L250 198 Q256 184 276 182 L304 152 Q314 146 332 146 L394 146 Q410 148 420 164 L434 184 Q444 190 442 206 L442 234 L422 236 Q420 258 402 258 Q384 258 382 236 L310 236 Q308 258 290 258 Q272 258 270 236 Z',
}

const TASKS: { k: Task; label: string; icon: string; color: string; q: string; out: string; labels: string; score: string; use: string }[] = [
  { k: 'classify', label: 'Image classification', icon: 'kcls', color: '#8438FF', q: 'What is this picture?',
    out: 'One list of classes with probabilities for the whole picture. No positions.',
    labels: 'A folder per class: train/dog/*.jpg, train/car/*.jpg …',
    score: 'Top-1 / top-5 accuracy: is the right class first, or among the first five?',
    use: 'Sorting or filtering whole pictures: is there a weapon in this frame, which product is this, is the part good or faulty.' },
  { k: 'detect', label: 'Object detection', icon: 'kdet', color: '#2F5BEA', q: 'Which objects, and where?',
    out: 'A box, a class and a confidence for every object found; any number per picture.',
    labels: 'One .txt per picture: class x y w h for each object (YOLO format).',
    score: 'mAP50-95: precision and recall of the boxes, averaged over classes and over overlap thresholds 0.50 … 0.95.',
    use: 'Counting and locating: people, vehicles, weapons, defects; tracking objects across a video.' },
  { k: 'segment', label: 'Segmentation', icon: 'kseg', color: '#1A9334', q: 'Which pixels belong to each object?',
    out: 'Everything detection gives, plus the exact outline (mask) of each object.',
    labels: 'One .txt per picture: class and the polygon around each object.',
    score: 'Mask mAP50-95: like box mAP, with the overlap measured on the masks.',
    use: 'Measuring areas and shapes, cutting objects out, robots that must grasp the object, medical images.' },
  { k: 'pose', label: 'Pose', icon: 'kpose', color: '#C2611F', q: 'How is each person standing?',
    out: 'Every person’s box plus 17 body keypoints (nose, eyes, shoulders, elbows … ankles).',
    labels: 'One .txt per picture: box and x y visibility for each keypoint (kpt_shape in data.yaml).',
    score: 'Pose mAP50-95, with the overlap measured by keypoint similarity (OKS).',
    use: 'Sports and ergonomics, falls, gestures, how someone holds an object.' },
]

function TaskOverlay({ k }: { k: Task }) {
  if (k === 'classify') {
    const rows: [string, number][] = [['sports car', 0.46], ['minivan', 0.13], ['golden retriever', 0.09], ['traffic light', 0.05], ['convertible', 0.04]]
    return (
      <g className="gd-anim">
        <rect x="286" y="10" width="184" height="118" rx="8" fill="rgba(255,255,255,0.94)" />
        <text x="298" y="30" className="gd-cap">one answer for the picture</text>
        {rows.map(([n, p], i) => (
          <g key={n} transform={`translate(298 ${42 + i * 17})`}>
            <rect width={150 * p / 0.46} height="12" rx="2" fill="#8438FF" opacity={i === 0 ? 0.9 : 0.35} />
            <text x="4" y="10" className="gd-row" fontWeight={i === 0 ? 700 : 500}>{n}</text>
            <text x="166" y="10" className="gd-row" textAnchor="end">{Math.round(p * 100)}%</text>
          </g>
        ))}
      </g>
    )
  }
  if (k === 'detect') return <g className="gd-anim"><Box o="person" score={0.91} /><Box o="dog" score={0.84} /><Box o="car" score={0.95} /></g>
  if (k === 'segment') return (
    <g className="gd-anim">
      {(Object.keys(MASKS) as Obj[]).map(o => <path key={o} d={MASKS[o]} fill={COL[o]} fillOpacity="0.38" stroke={COL[o]} strokeWidth="2.5" strokeLinejoin="round" />)}
      <Box o="person" score={0.9} faint /><Box o="dog" faint /><Box o="car" faint />
    </g>
  )
  return (
    <g className="gd-anim">
      <Box o="person" score={0.9} />
      {SKEL.map(([a, b], i) => <line key={i} x1={KPTS[a][0]} y1={KPTS[a][1]} x2={KPTS[b][0]} y2={KPTS[b][1]} stroke="#FFB020" strokeWidth="3" strokeLinecap="round" />)}
      {KPTS.map(([x, y], i) => <circle key={i} cx={x} cy={y} r="3.6" fill="#fff" stroke="#C2611F" strokeWidth="2" />)}
    </g>
  )
}

/* ------------------------------------------------------------------ one stage / two stages */
// deterministic "random" proposals around and between the objects
const rnd = (i: number) => { const x = Math.sin(i * 12.9898) * 43758.5453; return x - Math.floor(x) }
const PROPOSALS = Array.from({ length: 70 }, (_, i) => {
  const o = (['person', 'dog', 'car'] as Obj[])[i % 3]
  const [x1, y1, x2, y2] = BOX[o]
  const j = i < 45 ? 0.35 : 1.4
  const w = (x2 - x1) * (0.6 + rnd(i) * 0.8), h = (y2 - y1) * (0.6 + rnd(i + 99) * 0.8)
  const cx = (x1 + x2) / 2 + (rnd(i + 7) - 0.5) * (x2 - x1) * j * 2, cy = (y1 + y2) / 2 + (rnd(i + 31) - 0.5) * (y2 - y1) * j
  return [cx - w / 2, cy - h / 2, w, h] as const
})

interface Step { title: string; text: string; draw: React.ReactNode }

const TWO: Step[] = [
  { title: 'Features', text: 'A backbone CNN (ResNet, VGG …) turns the picture into feature maps, once.',
    draw: <rect x="0" y="0" width="480" height="300" fill="url(#gd-grid)" opacity="0.35" /> },
  { title: 'Proposals', text: 'Stage one: a region proposal network (Faster R-CNN) or Selective Search (Fast R-CNN) suggests ~300–2000 boxes that might hold something, without saying what.',
    draw: <g>{PROPOSALS.map(([x, y, w, h], i) => <rect key={i} x={x} y={y} width={w} height={h} fill="none" stroke="#FFD24A" strokeWidth="1" opacity="0.7" />)}</g> },
  { title: 'Crop each region', text: 'RoI pooling (RoI Align) cuts the features under each proposal to the same small size, 7×7.',
    draw: <g>{PROPOSALS.slice(0, 12).map(([x, y, w, h], i) => <rect key={i} x={x} y={y} width={w} height={h} fill="#FFD24A" fillOpacity="0.12" stroke="#FFD24A" strokeWidth="2" />)}</g> },
  { title: 'Classify and refine', text: 'Stage two: a small head looks at every region on its own, names the class (or background) and corrects the box.',
    draw: <g><Box o="person" score={0.88} /><Box o="person" label="person 0.71" faint dash /><Box o="dog" score={0.8} /><Box o="car" score={0.93} /><Box o="car" label="car 0.62" faint dash /></g> },
  { title: 'Keep the best', text: 'Non-maximum suppression removes boxes that overlap a better one of the same class.',
    draw: <g><Box o="person" score={0.88} /><Box o="dog" score={0.8} /><Box o="car" score={0.93} /></g> },
]
const ONE: Step[] = [
  { title: 'Features', text: 'A backbone and a neck (FPN / PAN) make feature maps at 3 scales, once.',
    draw: <rect x="0" y="0" width="480" height="300" fill="url(#gd-grid)" opacity="0.35" /> },
  { title: 'Predict everywhere at once', text: 'Every cell of every grid predicts a box, how sure it is that an object is there, and the class: thousands of answers in the same pass (YOLO, SSD, RetinaNet, FCOS).',
    draw: <g><rect x="0" y="0" width="480" height="300" fill="url(#gd-cells)" />{PROPOSALS.slice(0, 40).map(([x, y, w, h], i) => <rect key={i} x={x} y={y} width={w} height={h} fill="none" stroke={COL[(['person', 'dog', 'car'] as Obj[])[i % 3]]} strokeWidth="1.2" opacity={0.25 + rnd(i + 3) * 0.6} />)}</g> },
  { title: 'Keep the best', text: 'NMS keeps the best box per object. YOLOv10 and YOLO26 are trained to give one box per object, so they skip NMS.',
    draw: <g><Box o="person" score={0.91} /><Box o="dog" score={0.84} /><Box o="car" score={0.95} /></g> },
]

function Pipeline({ kind, steps, step, playing, onStep }: { kind: string; steps: Step[]; step: number; playing: boolean; onStep: (i: number) => void }) {
  const at = Math.min(step, steps.length - 1)
  return (
    <div className="gd-pipe">
      <h4>{kind}</h4>
      <div className="gd-pipe-scene">
        <Street dim={at > 0}>
          <defs>
            <pattern id="gd-grid" width="16" height="16" patternUnits="userSpaceOnUse"><path d="M16 0H0V16" fill="none" stroke="#fff" strokeWidth="1" /></pattern>
            <pattern id="gd-cells" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M40 0H0V40" fill="none" stroke="#fff" strokeWidth="1" opacity="0.6" /></pattern>
          </defs>
          <g key={at} className="gd-anim">{steps[at].draw}</g>
        </Street>
      </div>
      <ol className="gd-steps">
        {steps.map((s, i) => (
          <li key={s.title} className={`${i === at ? 'on' : ''}${i < at ? ' done' : ''}`}>
            <button type="button" onClick={() => onStep(i)} aria-current={i === at ? 'step' : undefined}>
              <span className="n">{i + 1}</span>
              <span><b>{s.title}</b>{i === at && <small>{s.text}</small>}</span>
            </button>
          </li>
        ))}
      </ol>
      {!playing && at === steps.length - 1 && <p className="gd-done">Finished in {steps.length} steps.</p>}
    </div>
  )
}

/* ------------------------------------------------------------------ published numbers, by kind of detector */
const KIND_OF: Record<string, { label: string; color: string }> = {
  'YOLO': { label: 'One-stage: YOLO', color: '#2F5BEA' },
  'One-stage': { label: 'One-stage: SSD, RetinaNet, FCOS', color: '#26A3C9' },
  'Two-stage (R-CNN)': { label: 'Two-stage: R-CNN family', color: '#C2611F' },
  'Detection transformers': { label: 'Transformer: RT-DETR', color: '#8438FF' },
}

function DetectorMap({ families, onUse }: { families: Family[]; onUse: (m: string) => void }) {
  const [hov, setHov] = useState<string | null>(null)
  const pts = useMemo(() => families.filter(f => (f.task ?? 'detect') === 'detect' && !f.planned && KIND_OF[f.group ?? ''])
    .flatMap(f => f.models.map(m => ({ m, f, s: (f.stats?.[m] ?? {}) as ModelStats })))
    .filter(p => p.s.map != null && p.s.gflops != null && p.s.gflops > 0), [families])
  if (pts.length < 3) return null
  const W = 1080, H = 380, L = 44, R = 16, T = 14, B = 34
  const lx = pts.map(p => Math.log10(p.s.gflops!)), ys = pts.map(p => p.s.map!)
  const x0 = Math.floor(Math.min(...lx)), x1 = Math.ceil(Math.max(...lx))
  const y0 = Math.floor((Math.min(...ys) - 2) / 10) * 10, y1 = Math.ceil((Math.max(...ys) + 2) / 10) * 10
  const X = (v: number) => L + ((Math.log10(v) - x0) / (x1 - x0)) * (W - L - R)
  const Y = (v: number) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B)
  const h = pts.find(p => p.m === hov)
  return (
    <figure className="gd-map">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="COCO mAP against GFLOPs for every detection model">
        {Array.from({ length: (y1 - y0) / 10 + 1 }, (_, i) => y0 + i * 10).map(v => <g key={v}><line x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} className="g" /><text x={L - 8} y={Y(v) + 4} textAnchor="end" className="t">{v}</text></g>)}
        {Array.from({ length: x1 - x0 + 1 }, (_, i) => 10 ** (x0 + i)).map(v => <g key={v}><line x1={X(v)} x2={X(v)} y1={T} y2={H - B} className="g" /><text x={X(v)} y={H - B + 16} textAnchor="middle" className="t">{v >= 1 ? v : v.toFixed(1)}</text></g>)}
        <text x={L} y={H - 4} className="t">GFLOPs per picture (log scale) →</text>
        <text x={L + 4} y={T + 10} className="t">↑ COCO mAP50-95</text>
        {pts.map(p => (
          <circle key={p.m} cx={X(p.s.gflops!)} cy={Y(p.s.map!)} r={p.m === hov ? 7 : 4.5} fill={KIND_OF[p.f.group!].color} fillOpacity={hov && p.m !== hov ? 0.35 : 0.85}
            stroke="var(--card)" strokeWidth="1.5" className="gd-pt" onMouseEnter={() => setHov(p.m)} onMouseLeave={() => setHov(null)} onClick={() => onUse(p.m)}>
            <title>{`${p.m} (${p.f.title}): ${p.s.map} mAP, ${p.s.gflops} GFLOPs`}</title>
          </circle>
        ))}
        {h && (
          <g pointerEvents="none">
            <rect x={Math.min(X(h.s.gflops!) + 10, W - 190)} y={Y(h.s.map!) - 34} width="180" height="30" rx="5" fill="var(--ink)" />
            <text x={Math.min(X(h.s.gflops!) + 18, W - 182)} y={Y(h.s.map!) - 15} className="gd-tip">{h.m}: {h.s.map} mAP, {h.s.gflops} GFLOPs</text>
          </g>
        )}
      </svg>
      <figcaption>
        {Object.values(KIND_OF).map(k => <span key={k.label}><i style={{ background: k.color }} />{k.label}</span>)}
        <span className="dim">Published COCO numbers. Click a point to try the model on the Inference page.</span>
      </figcaption>
    </figure>
  )
}

const DIFFS: [string, string, string][] = [
  ['Passes over each picture', 'Two: propose regions, then judge each one', 'One: every answer at the same time'],
  ['Speed', 'Slower: the second stage runs once per region (R-CNN ~47 s per picture, Fast R-CNN ~2 s with Selective Search, Faster R-CNN ~0.2 s)', 'Fast: YOLO ran at 45 frames per second in 2016; today’s small YOLOs reach several hundred on a GPU'],
  ['Accuracy', 'Was the most accurate until about 2017, strong on small and crowded objects', 'Caught up with the focal loss (RetinaNet, 2017); recent YOLOs lead the COCO table at a fraction of the compute'],
  ['Training', 'Two parts to tune (proposals and head); 2 pictures per GPU at 800-1333 px was usual', 'One network, one loss; large batches at 640 px'],
  ['Extra outputs', 'Masks (Mask R-CNN) and keypoints (Keypoint R-CNN) come from extra heads on the regions', 'Masks and keypoints come from extra outputs of the same single pass (YOLOv8-seg / -pose …)'],
  ['In AllYolo', 'Fast R-CNN, Faster R-CNN, Mask R-CNN, Keypoint R-CNN', 'YOLOv2 … YOLO26, SSD, SSDlite, RetinaNet, FCOS'],
]

const HISTORY: [number, string, string, 'two' | 'one' | 'tr'][] = [
  [2014, 'R-CNN', 'A CNN on each of ~2000 cropped proposals', 'two'],
  [2015, 'Fast R-CNN', 'One CNN pass, RoI pooling on the features', 'two'],
  [2015, 'Faster R-CNN', 'Proposals learned too (RPN)', 'two'],
  [2016, 'YOLO', 'Boxes straight from one grid, real time', 'one'],
  [2016, 'SSD', 'Predictions from several scales', 'one'],
  [2017, 'Mask R-CNN', 'Adds a mask per region', 'two'],
  [2017, 'RetinaNet', 'Focal loss: one-stage as accurate as two', 'one'],
  [2019, 'FCOS', 'No anchor boxes', 'one'],
  [2023, 'RT-DETR', 'Transformer, a set of boxes, no NMS', 'tr'],
  [2024, 'YOLOv10', 'One box per object, no NMS', 'one'],
]

export function Guide({ active, families, onUse }: { active: boolean; families: Family[]; onUse: (model: string) => void }) {
  const [task, setTask] = useState<Task>('classify')
  const [step, setStep] = useState(0)
  const [playing, setPlaying] = useState(false)
  const reduced = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  useEffect(() => {
    if (!playing || !active) return
    const t = setInterval(() => setStep(s => {
      if (s >= TWO.length - 1) { setPlaying(false); return s }
      return s + 1
    }), reduced ? 2600 : 1700)
    return () => clearInterval(t)
  }, [playing, active, reduced])
  const T = TASKS.find(t => t.k === task)!
  const counts = useMemo(() => {
    const c: Record<string, number> = {}
    for (const f of families) if (!f.planned) c[f.task ?? 'detect'] = (c[f.task ?? 'detect'] ?? 0) + f.models.length
    return c
  }, [families])
  const examples: Record<Task, string[]> = { classify: ['resnet50', 'efficientnet-b0', 'vit-b16', 'yolo11n-cls'], detect: ['yolo11n', 'faster-rcnn-r50-v2', 'ssd300-vgg16', 'rtdetr-l'],
    segment: ['yolo11n-seg', 'mask-rcnn-r50'], pose: ['yolo11n-pose', 'keypoint-rcnn-r50'] }
  const all = new Set(families.flatMap(f => f.models))
  // the one-stage pipeline ends earlier: it shows its last step while the two-stage one keeps going
  const oneStep = Math.min(step <= 0 ? 0 : step === 1 ? 1 : 2, ONE.length - 1)

  return (
    <main className="gd">
      <header className="gd-hero">
        <h1>How the models differ</h1>
        <p>The same street, seen by the four kinds of model in AllYolo, and the two ways a detector finds objects.</p>
      </header>

      <section className="gd-sec" aria-labelledby="gd-kinds">
        <h2 id="gd-kinds">What the model gives you</h2>
        <div className="gd-tabs" role="tablist">
          {TASKS.map(t => (
            <button key={t.k} role="tab" aria-selected={t.k === task} className={t.k === task ? 'on' : ''} style={{ ['--kc' as string]: t.color }} onClick={() => setTask(t.k)}>
              <span className="ic-wrap"><Icon name={t.icon} size={18} /></span>
              <span><b>{t.label}</b><small>{t.q}</small></span>
            </button>
          ))}
        </div>
        <div className="gd-kind" style={{ ['--kc' as string]: T.color }}>
          <div className="gd-figure"><Street><TaskOverlay key={task} k={task} /></Street></div>
          <dl className="gd-facts">
            <div><dt>It answers</dt><dd className="q">{T.q}</dd></div>
            <div><dt>Output for each picture</dt><dd>{T.out}</dd></div>
            <div><dt>Labels you need to train it</dt><dd>{T.labels}</dd></div>
            <div><dt>How it is scored</dt><dd>{T.score}</dd></div>
            <div><dt>Good for</dt><dd>{T.use}</dd></div>
            <div><dt>Try one ({counts[task] ?? 0} in AllYolo)</dt>
              <dd className="gd-try">{examples[task].filter(m => all.has(m)).map(m => <button key={m} type="button" onClick={() => onUse(m)}>{m}<Icon name="chevron" size={13} /></button>)}</dd></div>
          </dl>
        </div>
        {task === 'classify' && (
          <p className="gd-callout">A classifier gives one answer for the whole picture. Here it says “sports car”: the biggest thing in view. It
            never mentions the person, and it could not: ImageNet, which these classifiers learned from, has no “person” class. When you need
            every object, or where it is, you need a detector.</p>
        )}
        {task === 'detect' && (
          <p className="gd-callout">A detector names every object it knows and draws its box: the person, the dog and the car, each with its own
            confidence. Classes it was not trained on (the traffic light, if the dataset has none) are simply not found.</p>
        )}
      </section>

      <section className="gd-sec" aria-labelledby="gd-stages">
        <div className="gd-sec-head">
          <h2 id="gd-stages">One stage or two stages</h2>
          <div className="gd-ctrl">
            <button type="button" className="primary sm" onClick={() => { if (step >= TWO.length - 1) setStep(0); setPlaying(p => !p) }}>
              {playing ? 'Pause' : step >= TWO.length - 1 ? 'Play again' : step > 0 ? 'Continue' : 'Play'}
            </button>
            <button type="button" className="ghost sm" disabled={step === 0} onClick={() => { setPlaying(false); setStep(s => Math.max(0, s - 1)) }}>Back</button>
            <button type="button" className="ghost sm" disabled={step >= TWO.length - 1} onClick={() => { setPlaying(false); setStep(s => Math.min(TWO.length - 1, s + 1)) }}>Next step</button>
          </div>
        </div>
        <p className="gd-lead">Both kinds turn the picture into features first. A <b>two-stage</b> detector then asks “where might something
          be?” and examines each candidate region on its own. A <b>one-stage</b> detector predicts every box and class directly from the
          features, in a single pass. Press Play to watch both on the same picture.</p>
        <div className="gd-pipes">
          <Pipeline kind="Two-stage · Faster R-CNN" steps={TWO} step={step} playing={playing} onStep={i => { setPlaying(false); setStep(i) }} />
          <Pipeline kind="One-stage · YOLO" steps={ONE} step={oneStep} playing={playing} onStep={i => { setPlaying(false); setStep(i === 0 ? 0 : i === 1 ? 1 : TWO.length - 1) }} />
        </div>
        <table className="gd-diff">
          <thead><tr><th /><th><span className="sw" style={{ background: '#C2611F' }} />Two-stage</th><th><span className="sw" style={{ background: '#2F5BEA' }} />One-stage</th></tr></thead>
          <tbody>{DIFFS.map(([a, b, c]) => <tr key={a}><th>{a}</th><td>{b}</td><td>{c}</td></tr>)}</tbody>
        </table>
        <h3 className="gd-h3">Where they stand today</h3>
        <DetectorMap families={families} onUse={onUse} />
        <h3 className="gd-h3">Ten years in ten steps</h3>
        <ol className="gd-hist">
          {HISTORY.map(([y, n, t, k]) => (
            <li key={n} className={`k-${k}`}><span className="y">{y}</span><b>{n}</b><span>{t}</span></li>
          ))}
        </ol>
      </section>
    </main>
  )
}
