import { useSyncExternalStore } from 'react'

const STORAGE_KEY = 'lfd-admin-theme'

export type ThemePreference = 'dark' | 'light'

export function getThemePreference(): ThemePreference {
  try {
    const v = localStorage.getItem(STORAGE_KEY)
    if (v === 'light' || v === 'dark') return v
    if (v === 'system') {
      return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'
    }
  } catch {
    /* ignore */
  }
  return 'dark'
}

export function setThemePreference(pref: ThemePreference): void {
  try {
    localStorage.setItem(STORAGE_KEY, pref)
  } catch {
    /* ignore */
  }
}

export function applyTheme(pref: ThemePreference): void {
  document.documentElement.setAttribute('data-theme', pref)
}

/** Call before React render to avoid a wrong-theme flash. */
export function bootstrapTheme(): void {
  applyTheme(getThemePreference())
}

function subscribeDataTheme(onStoreChange: () => void): () => void {
  const el = document.documentElement
  const obs = new MutationObserver(() => {
    onStoreChange()
  })
  obs.observe(el, { attributes: true, attributeFilter: ['data-theme'] })
  return () => {
    obs.disconnect()
  }
}

/**
 * Resolved CSS variable (e.g. --app-text) for Chart.js canvas, which does not inherit theme color.
 * Updates when `data-theme` on <html> changes.
 */
export function useResolvedCssVar(propertyName: string, fallback: string): string {
  return useSyncExternalStore(
    subscribeDataTheme,
    () => {
      const v = getComputedStyle(document.documentElement)
        .getPropertyValue(propertyName)
        .trim()
      return v || fallback
    },
    () => fallback,
  )
}
