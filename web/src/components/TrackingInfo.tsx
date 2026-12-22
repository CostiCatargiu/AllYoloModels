import { useEffect } from 'react'
import { createPortal } from 'react-dom'
import { Icon } from './ui'

export function TrackingInfo({ onClose }: { onClose: () => void }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])
  return createPortal(
    <div className="modal" role="dialog" aria-modal="true" aria-label="Tracking method and algorithm" onMouseDown={e => e.target === e.currentTarget && onClose()}>
      <div className="sheet info-sheet">
        <header>
          <h2>Tracking method and algorithm</h2>
          <button className="ghost" onClick={onClose} aria-label="Close"><Icon name="x" size={16} /></button>
        </header>
        <div className="info-body">
          <p className="info-lead">Two separate choices. The tracking method decides how a person or bag keeps the same number from frame to frame. The algorithm decides how the alarm logic around it behaves.</p>

          <h3>Tracking method</h3>
          <dl className="info-dl">
            <dt>Ours</dt>
            <dd>The method from the paper. Matches boxes with position and appearance (colours), and gives an id back to someone who returns after being hidden. Slowest, but the only one that can recover an identity after an occlusion. Use it as the main result.</dd>
            <dt>ByteTrack</dt>
            <dd>Predicts where each box should be next and matches by overlap, in two rounds: first confident boxes, then weak ones. No appearance. A good, fast comparison point.</dd>
            <dt>SORT</dt>
            <dd>The same prediction and overlap matching, one round, weak boxes ignored. The simplest comparison. It loses an id more easily when someone is hidden for a moment.</dd>
          </dl>
          <p className="info-note">To compare fairly, run the same video, models and settings once per method. The alarm rules stay the same; only the numbering changes.</p>

          <h3>Algorithm</h3>
          <dl className="info-dl">
            <dt>Paper</dt>
            <dd>The published pipeline exactly as it is. Use it as the baseline.</dd>
            <dt>Improved</dt>
            <dd>The same pipeline with five additions, aimed at fewer re-ids and fewer missed alarms.</dd>
          </dl>
          <ul className="info-list">
            <li><b>Confirmed ids.</b> A new id is given only to a box seen at least 3 times on the same spot, once with confidence 0.30 or more. Flickering false boxes stop creating ids.</li>
            <li><b>Countdown through misses.</b> A bag standing still keeps its unattended countdown running while the detector misses it, unless a person stands in front of it.</li>
            <li><b>Someone sitting by the bag.</b> A person who has stayed right beside a standing bag for a long time keeps it attended, even if they never carried it.</li>
            <li><b>Weak owners can change.</b> An owner chosen on less than half a second of evidence is replaced by a person who really stood by the bag.</li>
            <li><b>Standing bags stay put.</b> A bag that has been still for a while only gets its id back from a box on or next to its own spot, never from a similar bag somewhere else.</li>
          </ul>
          <p className="info-note">Every run in the list is tagged with its method and algorithm, and you can filter the list by either. The same words are used in the queue.</p>
        </div>
      </div>
    </div>, document.body)
}
