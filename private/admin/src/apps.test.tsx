import { describe, expect, it } from 'vitest'
import { appFor, sectionsFor } from './apps'

const ids = (slug: string) =>
  Object.fromEntries(sectionsFor(appFor(slug)!).map((s) => [s.id, s.views.map((v) => v.id)]))

describe('apps', () => {
  it('knows Talivo: the shared views first in each tab, then its own', () => {
    expect(appFor('talivo')?.name).toBe('Talivo')
    expect(ids('talivo')).toEqual({
      analytics: ['activity', 'learning', 'reading'],
      monitoring: ['status', 'resources', 'jobs'],
      config: ['settings', 'crons', 'users', 'cards', 'guides', 'course', 'reports', 'shop'],
      costs: ['hosting', 'storage', 'ai'],
    })
  })
  it('gives every other app the shared views', () => {
    for (const slug of ['mesozoica', 'encyclopia', 'cycletravels']) {
      expect(ids(slug)).toEqual({ analytics: ['activity'], monitoring: ['status', 'resources', 'jobs'], config: ['settings', 'crons', 'users'], costs: ['hosting', 'storage', 'ai'] })
    }
  })
  it('names every view once, over all tabs', () => {
    const all = Object.values(ids('talivo')).flat()
    expect(new Set(all).size).toBe(all.length)
  })
  it('has nothing for an app that is not set up', () => {
    expect(appFor('nope')).toBeUndefined()
    expect(appFor('')).toBeUndefined()
  })
})
