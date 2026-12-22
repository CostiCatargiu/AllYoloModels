import { classColor } from '../draw'
import { DEFAULT_DISPLAY, type Display } from '../types'
import { Section, Slider, Toggle } from './ui'

/** The overlay settings, shared by the live view and the replay. Everything is drawn in the browser, so it is instant. */
export function OverlayControls({ display, setDisplay, task }: { display: Display; setDisplay: (d: Display) => void; task?: 'detect' | 'segment' | 'pose' | 'classify' }) {
  const d = (k: Partial<Display>) => setDisplay({ ...display, ...k })
  return (
    <Section title="Overlay" icon="type" aside={<button className="link" onClick={() => setDisplay({ ...DEFAULT_DISPLAY })}>Reset</button>}>
      {task !== 'classify' && <Toggle label="Boxes" checked={display.showBoxes} onChange={v => d({ showBoxes: v })} />}
      {task === 'segment' && <Toggle label="Masks" checked={display.showMasks} onChange={v => d({ showMasks: v })} />}
      {task === 'pose' && <Toggle label="Keypoints and skeleton" checked={display.showKeypoints} onChange={v => d({ showKeypoints: v })} />}
      <Toggle label="Info panel" checked={display.showPanel} onChange={v => d({ showPanel: v })} />
      {task !== 'classify' && <Toggle label="Counts per class in the panel" checked={display.showCounts} onChange={v => d({ showCounts: v })} />}
      <Toggle label="Hide class names" checked={display.hideLabels} onChange={v => d({ hideLabels: v })} />
      <Toggle label="Hide confidence" checked={display.hideConf} onChange={v => d({ hideConf: v })} />
      <div className="gap" />
      <Slider label="Panel text size" value={display.fontSize} min={0.5} max={3} step={0.1} format={v => v.toFixed(1)} onChange={v => d({ fontSize: v })} />
      <Slider label="Panel text weight" value={display.fontThickness} min={0} max={6} step={1} autoAtMin onChange={v => d({ fontThickness: v })} />
      <Slider label="Panel line spacing" value={display.lineSpacing} min={0} max={120} step={2} autoAtMin format={v => `${v} px`} onChange={v => d({ lineSpacing: v })} />
      <Slider label="Panel offset" value={display.top} min={0} max={200} step={2} format={v => `${v} px`} onChange={v => d({ top: v })} />
      {task !== 'classify' && <Slider label="Box thickness" value={display.boxThickness} min={0} max={12} step={1} autoAtMin format={v => `${v} px`} onChange={v => d({ boxThickness: v })} />}
      <Slider label={task === 'classify' ? 'Class list size' : 'Label size'} value={display.labelSize} min={0} max={2} step={0.05} autoAtMin format={v => v.toFixed(2)} onChange={v => d({ labelSize: v })} />
    </Section>
  )
}

export function ClassChips({ ids, names, selected, onChange }: { ids: number[]; names: Record<number, string>; selected: number[] | null; onChange: (c: number[] | null) => void }) {
  const active = (i: number) => !selected || selected.includes(i)
  const toggle = (i: number) => {
    let next: number[] | null
    if (!selected) next = [i]
    else next = selected.includes(i) ? selected.filter(x => x !== i) : [...selected, i]
    if (next && (next.length === 0 || next.length === ids.length)) next = null
    onChange(next)
  }
  return (
    <div className="field">
      <div className="lbl-row">
        <label>Classes{selected ? ` · ${selected.length} shown` : ''}</label>
        <button className="link" onClick={() => onChange(null)} disabled={!selected}>Show all</button>
      </div>
      <div className="chips wrap">
        {ids.map(i => (
          <button key={i} className={`chip cls ${active(i) ? 'on' : ''}`} onClick={() => toggle(i)} aria-pressed={active(i)}>
            <i style={{ background: classColor(i) }} />
            {names[i] ?? i}
          </button>
        ))}
      </div>
    </div>
  )
}
