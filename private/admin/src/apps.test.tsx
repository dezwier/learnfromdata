import { describe, expect, it } from 'vitest'
import { appFor, pagesFor } from './apps'

describe('apps', () => {
  it('knows Talivo, with the shared pages first', () => {
    const talivo = appFor('talivo')
    expect(talivo?.name).toBe('Talivo')
    expect(pagesFor(talivo!).map((p) => p.id)).toEqual(['users', 'ops', 'config', 'analytics', 'cards', 'learn', 'guides', 'report', 'shop'])
  })
  it('gives every other app the shared Users, Ops, Config and Analytics pages', () => {
    for (const slug of ['mesozoica', 'encyclopia', 'cycletravels']) {
      expect(pagesFor(appFor(slug)!).map((p) => p.id)).toEqual(['users', 'ops', 'config', 'analytics'])
    }
  })
  it('has nothing for an app that is not set up', () => {
    expect(appFor('nope')).toBeUndefined()
    expect(appFor('')).toBeUndefined()
  })
})
