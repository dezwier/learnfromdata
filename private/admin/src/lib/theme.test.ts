import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { applyTheme, setThemePreference } from './theme'

/** jsdom in Vitest may not expose a full Storage; stub for deterministic tests. */
function stubLocalStorage(): void {
  const store: Record<string, string> = {}
  const ls = {
    getItem: (k: string) => (Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null),
    setItem: (k: string, v: string) => {
      store[k] = v
    },
    removeItem: (k: string) => {
      delete store[k]
    },
    clear: () => {
      for (const k of Object.keys(store)) delete store[k]
    },
    key: (i: number) => Object.keys(store)[i] ?? null,
    get length() {
      return Object.keys(store).length
    },
  } as Storage
  vi.stubGlobal('localStorage', ls)
}

describe('theme helpers', () => {
  beforeEach(() => {
    stubLocalStorage()
    document.documentElement.removeAttribute('data-theme')
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('applyTheme sets data-theme on documentElement', () => {
    applyTheme('light')
    expect(document.documentElement.getAttribute('data-theme')).toBe('light')
    applyTheme('dark')
    expect(document.documentElement.getAttribute('data-theme')).toBe('dark')
  })

  it('setThemePreference persists to localStorage', () => {
    setThemePreference('light')
    expect(localStorage.getItem('lfd-admin-theme')).toBe('light')
  })
})
