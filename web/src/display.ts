import { DEFAULT_DISPLAY, type Display } from './types'

const KEY = 'allyolo.display.v1'

export function loadDisplay(): Display {
  try {
    return { ...DEFAULT_DISPLAY, ...JSON.parse(localStorage.getItem(KEY) ?? '{}') }
  } catch {
    return { ...DEFAULT_DISPLAY }
  }
}

export function saveDisplay(d: Display) {
  try {
    localStorage.setItem(KEY, JSON.stringify(d))
  } catch {
    /* private mode */
  }
}

export function loadForm<T extends object>(slot: string, fallback: T): T {
  try {
    return { ...fallback, ...JSON.parse(localStorage.getItem(`allyolo.form.${slot}`) ?? '{}') }
  } catch {
    return fallback
  }
}

export function saveForm(slot: string, v: object) {
  try {
    localStorage.setItem(`allyolo.form.${slot}`, JSON.stringify(v))
  } catch {
    /* private mode */
  }
}
