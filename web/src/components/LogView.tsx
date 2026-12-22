import { useEffect, useRef, useState } from 'react'
import { Icon } from './ui'

const BAD = /error|traceback|exception|failed|failure|\[E\]|✗|❌|exit code|insufficient|not found|no module/i

/** Lines worth sending to someone who has to find the cause: every error line, and each traceback in full. */
export function errorLines(lines: string[]): string[] {
  const keep = new Set<number>()
  lines.forEach((l, i) => {
    if (l.startsWith('Traceback')) {
      let j = i
      keep.add(j)
      while (j + 1 < lines.length && (/^\s/.test(lines[j + 1]) || lines[j + 1].trim() === '')) keep.add(++j)
      if (j + 1 < lines.length) keep.add(j + 1)                       // the exception line that ends the traceback
    } else if (BAD.test(l)) keep.add(i)
  })
  return [...keep].sort((a, b) => a - b).map(i => lines[i])
}

async function copy(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    const ta = document.createElement('textarea')       // older browsers, or a page that is not secure
    ta.value = text
    ta.style.position = 'fixed'
    ta.style.opacity = '0'
    document.body.appendChild(ta)
    ta.select()
    let ok = false
    try { ok = document.execCommand('copy') } catch { /* ignore */ }
    ta.remove()
    return ok
  }
}

/**
 * The text output of a job, with buttons that copy it: everything, the last lines, only the errors,
 * or a summary (what was done, what failed, the end of the log) to paste into a message.
 */
export function LogView(p: { lines: string[]; version?: number; summary?: () => string; empty?: string; maxHeight?: number }) {
  const lines = p.lines.filter(l => !l.startsWith('@@'))
  const el = useRef<HTMLPreElement>(null)
  const [done, setDone] = useState('')
  useEffect(() => { if (el.current) el.current.scrollTop = el.current.scrollHeight }, [p.version, lines.length])
  useEffect(() => {
    if (!done) return
    const t = window.setTimeout(() => setDone(''), 1800)
    return () => window.clearTimeout(t)
  }, [done])

  const go = async (what: string, text: string) => {
    if (!text.trim()) { setDone('Nothing to copy'); return }
    setDone((await copy(text)) ? `Copied ${what}` : 'Could not copy, select the text by hand')
  }
  const errs = errorLines(lines)
  return (
    <div className="logview">
      <div className="log-tools" role="group" aria-label="Copy the output">
        <Icon name="copy" size={14} />
        <button className="secondary sm" onClick={() => go(`all ${lines.length} lines`, lines.join('\n'))}>Copy all</button>
        <button className="secondary sm" onClick={() => go('the last 100 lines', lines.slice(-100).join('\n'))}>Last 100 lines</button>
        <button className="secondary sm" disabled={!errs.length} onClick={() => go(`${errs.length} error lines`, errs.join('\n'))} title="Error lines and tracebacks only">Errors only</button>
        {p.summary && <button className="secondary sm" onClick={() => go('the summary', `${p.summary!()}\n\n--- last 60 lines ---\n${lines.slice(-60).join('\n')}`)} title="What was done, what failed, and the end of the log">Summary</button>}
        <span className="copied" role="status" aria-live="polite">{done}</span>
      </div>
      <pre className="log" ref={el} style={p.maxHeight ? { maxHeight: p.maxHeight } : undefined} tabIndex={0}>{lines.length ? lines.slice(-400).join('\n') : p.empty ?? 'Nothing printed yet.'}</pre>
    </div>
  )
}
