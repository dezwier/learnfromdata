import { describe, expect, it } from 'vitest'
import { appFor, pagesFor } from './apps'

describe('apps', () => {
  it('knows Talivo, with the shared pages first', () => {
    const talivo = appFor('talivo')
    expect(talivo?.name).toBe('Talivo')
    expect(pagesFor(talivo!).map((p) => p.id)).toEqual(['users', 'ops', 'cards', 'learn', 'guides', 'report', 'config'])
  })
  it('has nothing for an app that is not set up', () => {
    expect(appFor('nope')).toBeUndefined()
    expect(appFor('')).toBeUndefined()
  })
})
