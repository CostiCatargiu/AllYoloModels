import { useEffect } from 'react'
import { Icon } from './ui'

/** A small synthetic street scene: two big objects and a crowd of tiny ones, so the effect of tiles can be seen without a photo. */
const BIG = [[70, 118, 52, 112], [370, 100, 60, 128]]
const SMALL = [[190, 96], [214, 100], [240, 94], [268, 102], [296, 98], [322, 95], [150, 92], [520, 96], [548, 100], [576, 94], [602, 99]]

function Scene({ found, grid }: { found: 'big' | 'all'; grid?: boolean }) {
  const W = 640, H = 240
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="info-scene" role="img" aria-label={found === 'all' ? 'Every object found' : 'Only the large objects found'}>
      <rect width={W} height={H} fill="var(--plot)" />
      <rect y={160} width={W} height={80} fill="var(--line2)" />
      <path d={`M0 160 H${W}`} stroke="var(--line)" />
      {BIG.map(([x, y, w, h], i) => (
        <g key={i}>
          <rect x={x} y={y} width={w} height={h} rx={6} fill="var(--track2)" />
          <rect x={x - 2} y={y - 2} width={w + 4} height={h + 4} rx={7} fill="none" stroke="var(--cobalt)" strokeWidth={2.5} />
        </g>
      ))}
      {SMALL.map(([x, y], i) => (
        <g key={i}>
          <rect x={x} y={y} width={9} height={22} rx={3} fill="var(--track2)" />
          {found === 'all' && <rect x={x - 2} y={y - 2} width={13} height={26} rx={2} fill="none" stroke="var(--live)" strokeWidth={1.8} />}
        </g>
      ))}
      {grid && [0, 1, 2, 3].map(c => [0, 1].map(r => (
        <rect key={`${c}${r}`} x={c * 150 + 10} y={r * 110 + 8} width={190} height={130} fill="none" stroke="var(--cobalt)" strokeDasharray="5 4" strokeWidth={1.2} opacity={0.7} />
      )))}
    </svg>
  )
}

function Cut() {
  // the three steps as one picture: the frame, the tiles, the merge
  return (
    <svg viewBox="0 0 640 150" className="info-steps" role="img" aria-label="The picture is cut into tiles, each tile is run through the model, the boxes are joined">
      <defs><marker id="sahiarrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="var(--ink3)" /></marker></defs>
      <rect x={6} y={26} width={150} height={96} rx={4} fill="var(--plot)" stroke="var(--line)" />
      <text x={81} y={142} textAnchor="middle" className="info-cap">1 · the frame</text>
      <path d="M160 74 H212" stroke="var(--ink3)" strokeWidth={1.5} markerEnd="url(#sahiarrow)" />
      {[0, 1, 2].map(c => [0, 1].map(r => (
        <rect key={`${c}${r}`} x={218 + c * 58 + c * 4} y={26 + r * 50} width={58} height={50} rx={3} fill="var(--plot)" stroke="var(--cobalt)" strokeWidth={1.4} />
      )))}
      <text x={308} y={142} textAnchor="middle" className="info-cap">2 · tiles, one pass each</text>
      <path d="M418 74 H470" stroke="var(--ink3)" strokeWidth={1.5} markerEnd="url(#sahiarrow)" />
      <rect x={476} y={26} width={150} height={96} rx={4} fill="var(--plot)" stroke="var(--line)" />
      {[[500, 70], [530, 76], [560, 68], [590, 74]].map(([x, y], i) => <rect key={i} x={x - 2} y={y - 2} width={13} height={26} rx={2} fill="none" stroke="var(--live)" strokeWidth={1.8} />)}
      <text x={551} y={142} textAnchor="middle" className="info-cap">3 · boxes joined back</text>
    </svg>
  )
}

export function SahiInfoButton({ onClick }: { onClick: () => void }) {
  return <button className="info-btn" onClick={onClick} aria-label="What is this? Open the explanation" title="What is this?"><Icon name="info" size={14} /></button>
}

export function SahiInfo({ onClose }: { onClose: () => void }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])
  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label="Small objects (SAHI)" onMouseDown={e => e.target === e.currentTarget && onClose()}>
      <div className="sheet info-sheet">
        <header>
          <h2>Small objects: cutting the picture into tiles</h2>
          <button className="ghost" onClick={onClose} aria-label="Close"><Icon name="x" size={16} /></button>
        </header>
        <div className="info-body">
          <p className="info-lead">A detector shrinks every picture to a fixed size, 640 px by default, before it looks. A person who is 12 pixels tall in a
            4K frame is about 2 pixels tall after that, and the model cannot see them. <b>SAHI</b> (Slicing Aided Hyper Inference) looks at the picture in
            pieces instead, so small things keep their detail.</p>

          <h3>How it works</h3>
          <Cut />
          <ol className="info-list">
            <li>The frame is cut into overlapping tiles of the size you choose.</li>
            <li>Each tile is shown to the model at full resolution. Small objects now fill many more pixels.</li>
            <li>The boxes from all tiles are placed back on the frame. An object seen in two tiles is joined into one box.</li>
          </ol>

          <h3>What you gain</h3>
          <div className="info-pair">
            <figure><Scene found="big" /><figcaption><b>One pass.</b> The two large objects are found; the crowd in the distance is lost.</figcaption></figure>
            <figure><Scene found="all" grid /><figcaption><b>With tiles</b> (dashed). The same frame, and now the small ones are found as well.</figcaption></figure>
          </div>

          <h3>When it helps</h3>
          <ul className="info-list">
            <li><b>Drone and aerial video:</b> people, cars and boats seen from far away.</li>
            <li><b>Surveillance cameras</b> with a wide view: luggage or people far from the lens.</li>
            <li><b>Crowds</b> and dense scenes, and small defects on large images.</li>
            <li>Large frames (2K, 4K and up) when the objects you need are small.</li>
          </ul>
          <p className="info-note">It does not help when the objects already fill a good part of the frame. There it only costs time.</p>

          <h3>The settings</h3>
          <dl className="info-dl">
            <dt>Tile size</dt><dd>Aim for about the model's image size (640 px). Smaller tiles zoom in further and cost more passes.</dd>
            <dt>Tiles overlap</dt><dd>Objects on a tile border are cut in two. Overlap makes sure one tile still sees them whole. 20 % is a good start.</dd>
            <dt>Also look at the whole picture</dt><dd>Adds one pass over the whole frame, so large objects are found in one piece too.</dd>
            <dt>Joining boxes</dt><dd>The recommended option merges boxes of the same object. "Keep the best" drops the others instead.</dd>
            <dt>Share</dt><dd>How much two boxes must overlap to be called the same object. Higher keeps more boxes; lower joins more aggressively.</dd>
          </dl>

          <h3>What it costs</h3>
          <p>Every tile is a full pass of the model. A frame cut into 8 tiles takes about 8 times as long, so the video will run slower than real time on a
            heavy model. Start with a larger tile size, check the live "tiles" count in the panel, and go smaller only if objects are still missed.
            Turn on "Show the tiles on the picture" to see the cuts.</p>
        </div>
      </div>
    </div>
  )
}
