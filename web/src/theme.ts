export type Theme = 'light' | 'dark'
const KEY = 'allyolo.theme'

export function initialTheme(): Theme {
  try {
    const v = localStorage.getItem(KEY)
    if (v === 'dark' || v === 'light') return v
  } catch { /* storage blocked */ }
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

export function applyTheme(t: Theme, save = true) {
  document.documentElement.dataset.theme = t
  if (!save) return
  try { localStorage.setItem(KEY, t) } catch { /* storage blocked */ }
}

export const isDark = () => document.documentElement.dataset.theme === 'dark'

/** Chart colours are picked for a light page. On the dark theme they are lifted towards white so they stay readable. */
export function tone(color: string): string {
  if (!isDark() || !/^#[0-9a-f]{6}$/i.test(color)) return color
  const n = parseInt(color.slice(1), 16)
  const mix = (c: number) => Math.round(c + (255 - c) * 0.32)
  return `rgb(${mix((n >> 16) & 255)},${mix((n >> 8) & 255)},${mix(n & 255)})`
}

// Printing always uses the light colours, whatever the screen shows.
if (typeof window !== 'undefined') {
  let was: Theme | null = null
  window.addEventListener('beforeprint', () => { was = isDark() ? 'dark' : 'light'; applyTheme('light', false) })
  window.addEventListener('afterprint', () => { if (was) applyTheme(was, false); was = null })
}
