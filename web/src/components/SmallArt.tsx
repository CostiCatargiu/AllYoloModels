import type { Fam } from '../smallLit'

/* Small drawings that show how each family of small-object changes works (orange = the small object, blue = the network). */

const range = (n: number) => Array.from({ length: n }, (_, i) => i)

function Grid({ x, y, n, s, hot = [], lost = [], cls = 'a-cell' }: { x: number; y: number; n: number; s: number; hot?: number[]; lost?: number[]; cls?: string }) {
  return (
    <g>
      {range(n * n).map(i => {
        const r = Math.floor(i / n), c = i % n
        return <rect key={i} x={x + c * s} y={y + r * s} width={s - 2} height={s - 2} rx={2}
          className={hot.includes(i) ? 'a-obj' : lost.includes(i) ? 'a-lost' : cls} />
      })}
    </g>
  )
}
const Arrow = ({ x1, y1, x2, y2, dashed }: { x1: number; y1: number; x2: number; y2: number; dashed?: boolean }) =>
  <line x1={x1} y1={y1} x2={x2} y2={y2} className={`a-arrow${dashed ? ' dash' : ''}`} markerEnd="url(#a-head)" />
const T = ({ x, y, children, a = 'middle', c = 'a-t' }: { x: number; y: number; children: React.ReactNode; a?: 'start' | 'middle' | 'end'; c?: string }) =>
  <text x={x} y={y} textAnchor={a} className={c}>{children}</text>

function Person({ x, y, h }: { x: number; y: number; h: number }) {
  return <g className="a-person"><circle cx={x} cy={y - h + h * 0.14} r={h * 0.14} /><rect x={x - h * 0.13} y={y - h * 0.72} width={h * 0.26} height={h * 0.72} rx={h * 0.08} /></g>
}

const ART: Record<Fam, () => JSX.Element> = {
  input: () => (
    <>
      <rect x={10} y={22} width={118} height={84} rx={4} className="a-frame" />
      {[[30, 60], [52, 92], [88, 54], [104, 88], [70, 78]].map(([x, y], i) => <Person key={i} x={x} y={y} h={9} />)}
      <rect x={10} y={22} width={64} height={46} className="a-tile" /><rect x={64} y={22} width={64} height={46} className="a-tile" />
      <rect x={10} y={60} width={64} height={46} className="a-tile" /><rect x={64} y={60} width={64} height={46} className="a-tile on" />
      <Arrow x1={134} y1={82} x2={152} y2={82} />
      <rect x={158} y={34} width={92} height={70} rx={4} className="a-frame" />
      <Person x={186} y={96} h={34} /><rect x={175} y={58} width={22} height={40} className="a-box" />
      <Person x={226} y={88} h={30} />
      <T x={69} y={120}>4 overlapping tiles</T><T x={204} y={120}>full model size per tile</T>
      <T x={204} y={20} c="a-t b">objects 4× more pixels</T>
    </>
  ),
  down: () => (
    <>
      <Grid x={8} y={34} n={4} s={16} hot={[5]} />
      <T x={40} y={26} c="a-t b">feature map</T>
      <Arrow x1={76} y1={52} x2={104} y2={40} /><T x={90} y={30} c="a-s">stride 2</T>
      <Grid x={110} y={22} n={2} s={16} lost={[0]} /><T x={162} y={36} a="start" c="a-s">the object falls</T><T x={162} y={47} a="start" c="a-s">between samples</T>
      <Arrow x1={76} y1={70} x2={104} y2={92} /><T x={84} y={122} c="a-s">space-to-depth</T>
      {range(4).map(k => <g key={k} transform={`translate(${110 + k * 6} ${76 - k * 6})`}><Grid x={0} y={0} n={2} s={16} hot={k === 3 ? [0] : []} /></g>)}
      <T x={162} y={88} a="start" c="a-s">SPD-Conv: 4 channels,</T><T x={162} y={99} a="start" c="a-s">no pixel dropped</T>
    </>
  ),
  light: () => (
    <>
      <rect x={10} y={42} width={34} height={52} rx={4} className="a-frame" /><T x={27} y={110}>input</T>
      <Arrow x1={48} y1={68} x2={74} y2={68} /><T x={61} y={60} c="a-s">conv</T>
      {range(3).map(k => <rect key={k} x={80 + k * 9} y={30 + k * 9} width={30} height={30} rx={3} className="a-map" />)}
      <T x={108} y={110}>half the maps</T>
      <Arrow x1={136} y1={60} x2={160} y2={60} dashed /><T x={148} y={52} c="a-s">cheap</T>
      {range(3).map(k => <rect key={k} x={166 + k * 9} y={30 + k * 9} width={30} height={30} rx={3} className="a-map ghost" />)}
      <T x={196} y={110}>"ghost" maps</T>
      <T x={130} y={18} c="a-t b">same output, about half the cost</T>
      <T x={130} y={132} c="a-s">GhostNet, FasterBlock, partial conv</T>
    </>
  ),
  rf: () => (
    <>
      <Grid x={10} y={26} n={7} s={13} hot={[16, 17, 18, 23, 24, 25, 30, 31, 32]} cls="a-cell soft" />
      <T x={55} y={18} c="a-t b">3 × 3 kernel</T><T x={55} y={128}>sees 3 × 3 pixels</T>
      <Grid x={150} y={26} n={7} s={13} hot={[8, 10, 12, 22, 24, 26, 36, 38, 40]} cls="a-cell soft" />
      <rect x={163} y={39} width={63} height={63} className="a-rf" />
      <T x={195} y={18} c="a-t b">dilated, rate 2</T><T x={195} y={128}>sees 5 × 5, same cost</T>
      <T x={130} y={72} c="a-s">→</T>
    </>
  ),
  att: () => (
    <>
      {range(36).map(i => {
        const r = Math.floor(i / 6), c = i % 6, d = Math.hypot(r - 3.5, c - 3.6), w = Math.max(0.06, 1 - d / 3.2)
        return <rect key={i} x={12 + c * 15} y={22 + r * 15} width={13} height={13} rx={2} className="a-heat" style={{ opacity: 0.12 + 0.88 * w }} />
      })}
      <rect x={58} y={68} width={14} height={14} className="a-box" />
      <T x={57} y={128}>where to look (spatial)</T>
      {[0.25, 0.9, 0.4, 0.15, 0.7, 0.3].map((v, k) => <rect key={k} x={140} y={26 + k * 14} width={8 + 90 * v} height={9} rx={3} className="a-bar" />)}
      <T x={190} y={128}>which channels (channel)</T>
      <T x={130} y={14} c="a-t b">re-weight the features toward the object</T>
    </>
  ),
  fuse: () => {
    const lv = [{ n: 'P2', y: 108 }, { n: 'P3', y: 80 }, { n: 'P4', y: 52 }, { n: 'P5', y: 24 }]
    const X = [30, 120, 210]
    return (
      <>
        {lv.map((l, i) => <g key={l.n}>
          <T x={8} y={l.y + 4} a="start" c="a-s">{l.n}</T>
          {X.map((x, k) => <circle key={k} cx={x} cy={l.y} r={i === 0 ? 8 : 7} className={k === 0 ? 'a-node' : 'a-node on'} />)}
        </g>)}
        {lv.slice(0, 3).map((l, i) => <Arrow key={`td${i}`} x1={120} y1={lv[i + 1].y + 8} x2={120} y2={l.y - 9} />)}
        {lv.slice(1).map((l, i) => <Arrow key={`bu${i}`} x1={210} y1={lv[i].y - 8} x2={210} y2={l.y + 9} />)}
        {lv.map((l, i) => <Arrow key={`h1${i}`} x1={39} y1={l.y} x2={111} y2={l.y} />)}
        {lv.map((l, i) => <Arrow key={`h2${i}`} x1={129} y1={l.y} x2={201} y2={l.y} />)}
        {lv.slice(1, 3).map((l, i) => <path key={`x${i}`} d={`M38 ${l.y - 4} Q120 ${l.y - 22} 202 ${l.y - 4}`} className="a-arrow dash curve" markerEnd="url(#a-head)" />)}
        <T x={30} y={136}>backbone</T><T x={120} y={136}>top-down</T><T x={210} y={136}>bottom-up</T>
        <circle cx={30} cy={108} r={3} className="a-dot" />
      </>
    )
  },
  up: () => (
    <>
      <Grid x={10} y={46} n={2} s={20} hot={[1]} cls="a-cell soft" /><T x={30} y={36} c="a-t b">2 × 2</T>
      <Arrow x1={56} y1={56} x2={86} y2={36} /><Arrow x1={56} y1={76} x2={86} y2={96} />
      <Grid x={92} y={10} n={4} s={11} hot={[2, 3, 6, 7]} cls="a-cell soft" /><T x={168} y={28} a="start" c="a-s">nearest: blocky,</T><T x={168} y={39} a="start" c="a-s">edges smear</T>
      {range(16).map(i => {
        const r = Math.floor(i / 4), c = i % 4, w = [[0, .2, .9, .6], [0, .15, .8, .5], [0, 0, .25, .1], [0, 0, 0, 0]][r][c]
        return <rect key={i} x={92 + c * 11} y={78 + r * 11} width={9} height={9} rx={2} className="a-obj" style={{ opacity: 0.08 + 0.92 * w }} />
      })}
      <T x={168} y={92} a="start" c="a-s">CARAFE: kernels</T><T x={168} y={103} a="start" c="a-s">from the content</T>
    </>
  ),
  p2: () => {
    const levels = [{ s: 32, n: 4 }, { s: 16, n: 8 }, { s: 8, n: 12 }, { s: 4, n: 18 }]
    return (
      <>
        {levels.map((l, i) => {
          const x = 8 + i * 63, size = 54, cell = size / l.n
          return (
            <g key={l.s}>
              <rect x={x} y={26} width={size} height={size} rx={3} className="a-frame" />
              {range(l.n - 1).map(k => <g key={k}><line x1={x + (k + 1) * cell} x2={x + (k + 1) * cell} y1={26} y2={26 + size} className="a-gl" /><line x1={x} x2={x + size} y1={26 + (k + 1) * cell} y2={26 + (k + 1) * cell} className="a-gl" /></g>)}
              <rect x={x + size * 0.55} y={26 + size * 0.55} width={5} height={5} className="a-objr" />
              <T x={x + size / 2} y={96} c={i === 3 ? 'a-t b' : 'a-t'}>stride {l.s}</T>
              <T x={x + size / 2} y={108} c="a-s">{['P5', 'P4', 'P3', 'P2'][i]} · {640 / l.s}²</T>
            </g>
          )
        })}
        <T x={130} y={16} c="a-t b">a 12 px object on a 640 px picture</T>
        <T x={130} y={128} c="a-s">a third of one cell at stride 32, about 3 × 3 cells at stride 4</T>
      </>
    )
  },
  head: () => (
    <>
      <rect x={10} y={50} width={36} height={36} rx={4} className="a-map" /><T x={28} y={102}>features</T>
      <T x={70} y={30} c="a-t b">coupled</T>
      <Arrow x1={50} y1={60} x2={84} y2={46} /><rect x={88} y={36} width={56} height={20} rx={4} className="a-frame" /><T x={116} y={50} c="a-s">box + class</T>
      <T x={180} y={88} c="a-t b">decoupled</T>
      <Arrow x1={50} y1={76} x2={84} y2={90} /><Arrow x1={50} y1={76} x2={84} y2={116} />
      <rect x={88} y={80} width={56} height={20} rx={4} className="a-node-r" /><T x={116} y={94} c="a-s">class</T>
      <rect x={88} y={106} width={56} height={20} rx={4} className="a-node-r" /><T x={116} y={120} c="a-s">box</T>
      <T x={204} y={104} c="a-s">each task gets</T><T x={204} y={115} c="a-s">its own branch</T>
    </>
  ),
  loss: () => (
    <>
      <T x={62} y={16} c="a-t b">8 px object, 3 px off</T>
      <rect x={40} y={40} width={32} height={32} className="a-gt" /><rect x={52} y={40} width={32} height={32} className="a-pred" />
      <T x={62} y={96} c="a-big">IoU 0.45</T>
      <T x={190} y={16} c="a-t b">64 px object, 3 px off</T>
      <rect x={154} y={26} width={64} height={64} className="a-gt" /><rect x={157} y={26} width={64} height={64} className="a-pred" />
      <T x={190} y={110} c="a-big">IoU 0.91</T>
      <T x={130} y={132} c="a-s">same error, far worse for the tiny box</T>
    </>
  ),
}

export function FamilyArt({ id }: { id: Fam }) {
  const Art = ART[id]
  return (
    <svg viewBox="0 0 260 140" className="a-svg" role="img" aria-hidden>
      <defs><marker id="a-head" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4L0 8z" className="a-ah" /></marker></defs>
      <Art />
    </svg>
  )
}

/* What "small" means: boxes of 8, 16, 32 and 96 px drawn to scale on a 640 × 640 picture (COCO's limits: 32² and 96²). */
export function SizeScale() {
  const S = 0.5, frame = 640 * S
  const boxes = [{ px: 8, l: '8 px' }, { px: 16, l: '16 px' }, { px: 32, l: '32 px' }, { px: 96, l: '96 px' }]
  return (
    <svg viewBox={`0 0 ${frame + 430} ${frame + 30}`} className="a-scale" role="img" aria-label="Object sizes drawn to scale on a 640 by 640 picture">
      <rect x={0} y={0} width={frame} height={frame} rx={6} className="a-frame" />
      {range(19).map(k => <g key={k}><line x1={(k + 1) * 16} x2={(k + 1) * 16} y1={0} y2={frame} className="a-gl" /><line x1={0} x2={frame} y1={(k + 1) * 16} y2={(k + 1) * 16} className="a-gl" /></g>)}
      <T x={0} y={frame + 20} a="start" c="a-s">a 640 × 640 picture; the grid is the stride-32 map (20 × 20 cells)</T>
      {boxes.map((b, i) => {
        const s = b.px * S, x = 32 + i * 64, y = 240 - s
        return <g key={b.px}><rect x={x} y={y} width={Math.max(2, s)} height={Math.max(2, s)} className={b.px <= 32 ? 'a-objr' : 'a-box'} /><T x={x + s / 2} y={258} c="a-s">{b.l}</T></g>
      })}
      <g transform={`translate(${frame + 30} 10)`}>
        <rect x={0} y={0} width={14} height={14} className="a-objr" /><T x={22} y={12} a="start" c="a-t b">small: under 32 × 32 px (COCO)</T>
        <T x={22} y={30} a="start" c="a-s">fewer than 0.25 % of the pixels; on VisDrone and</T>
        <T x={22} y={44} a="start" c="a-s">AI-TOD most objects are this size (AI-TOD: about 12 px)</T>
        <rect x={0} y={66} width={14} height={14} className="a-box" /><T x={22} y={78} a="start" c="a-t b">medium: 32–96 px</T>
        <T x={0} y={116} a="start" c="a-t b">Why they are hard</T>
        {['a 32 px object is a single cell on the stride-32 map', 'few pixels, so little texture to learn from', 'a 3 px error halves the overlap of an 8 px box', 'easily confused with background clutter'].map((s, i) =>
          <g key={i}><circle cx={5} cy={134 + i * 20} r={2.5} className="a-dot" /><T x={16} y={138 + i * 20} a="start" c="a-s">{s}</T></g>)}
      </g>
    </svg>
  )
}
