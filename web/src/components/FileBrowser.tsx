import { useEffect, useState } from 'react'
import { api } from '../api'
import { VideoPreview } from './VideoPreview'

type Listing = Awaited<ReturnType<typeof api.fs>>

const size = (n?: number) => (n === undefined ? '' : n > 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n > 1e6 ? `${(n / 1e6).toFixed(0)} MB` : `${Math.max(1, Math.round(n / 1e3))} kB`)

export function FileBrowser({ start, onPick, onClose, folderOnly, title, folderLabel, fileExts }: { start?: string; onPick: (path: string) => void; onClose: () => void; folderOnly?: boolean; title?: string; folderLabel?: string; fileExts?: string }) {
  const [list, setList] = useState<Listing | null>(null)
  const [err, setErr] = useState('')
  const [sel, setSel] = useState<string | null>(null)

  const open = (path?: string) =>
    api.fs(path, fileExts).then(l => { setList(l); setErr(''); setSel(null) }).catch(e => setErr(e.message))

  useEffect(() => {
    const dir = start && start.includes('/') ? start.slice(0, start.lastIndexOf('/')) : undefined
    api.fs(dir, fileExts).then(l => { setList(l); if (start && l.entries.some(e => `${l.path}/${e.name}` === start && e.type !== 'dir')) setSel(start) }).catch(() => open())
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', esc)
    return () => window.removeEventListener('keydown', esc)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label={title ?? 'Choose a video or folder'} onMouseDown={e => e.target === e.currentTarget && onClose()}>
      <div className="sheet browser">
        <header>
          <h2>{title ?? 'Choose a video or a folder of images'}</h2>
          <button className="ghost" onClick={onClose}>Close</button>
        </header>
        {list && (
          <div className="br-body">
            <div className="br-list">
              <div className="crumbs">
                {list.parent && <button className="ghost" onClick={() => open(list.parent!)}>Up</button>}
                <code>{list.path}</code>
              </div>
              <ul className="files">
                {list.entries.filter(e => fileExts ? (e.type === 'dir' || e.type === 'file') : (!folderOnly || e.type === 'dir')).map(e => {
                  const full = `${list.path}/${e.name}`
                  return (
                    <li key={e.name}>
                      <button
                        className={`entry ${e.type} ${sel === full ? 'on' : ''}`}
                        onClick={() => (e.type === 'dir' ? open(full) : setSel(full))}
                        onDoubleClick={() => e.type !== 'dir' && onPick(full)}
                      >
                        <span className="kind">{e.type === 'dir' ? 'Folder' : e.type === 'video' ? 'Video' : e.type === 'file' ? 'File' : 'Image'}</span>
                        <span className="nm">{e.name}</span>
                        <span className="sz">{size(e.size)}</span>
                      </button>
                    </li>
                  )
                })}
                {!list.entries.length && <li className="empty">{fileExts ? `Nothing here. Folders and ${fileExts} files show up.` : 'Nothing here. Videos, images and folders show up.'}</li>}
              </ul>
            </div>
            {!folderOnly && !fileExts && (
              <aside className="br-preview">
                {sel ? <VideoPreview key={sel} path={sel} /> : <p className="hint">Click a video to look at it before you use it. Double-click to use it right away.</p>}
              </aside>
            )}
          </div>
        )}
        {err && <p className="error">{err}</p>}
        {list && (
          <footer className="br-foot">
            {!fileExts && <button className={folderOnly ? 'primary' : 'secondary'} onClick={() => onPick(list.path)}>{folderLabel ?? 'Use this folder as an image sequence'}</button>}
            <span className="spacer" />
            {fileExts && <span className="hint">{sel ? sel.split('/').pop() : 'Choose a file'}</span>}
            {fileExts && <button className="primary" disabled={!sel} onClick={() => sel && onPick(sel)}>{folderLabel ?? 'Use this file'}</button>}
            {!folderOnly && !fileExts && <button className="primary" disabled={!sel} onClick={() => sel && onPick(sel)}>Use this video</button>}
          </footer>
        )}
      </div>
    </div>
  )
}
