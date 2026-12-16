import { describe, expect, it } from 'vitest'
import { ApiError } from '../../../../lib/api'
import type { CourseCoverageRow } from '../../lib/contracts/adminCourseContract'
import { isNotOnApi, runCounts, toCourseTableRows } from './useCourseOverview'

const base: CourseCoverageRow = {
  stem: 'en-it',
  native: 'en',
  learning: 'it',
  cefr: 'A1',
  generation: 2,
  catalog_llm_model: 'gpt-x',
  total: 80,
  current: 50,
  older: 10,
  missing: 20,
  images: 40,
  users: 3,
}

describe('toCourseTableRows', () => {
  it('maps the four counts, the stem and the users', () => {
    const [r] = toCourseTableRows([base])
    expect(r).toMatchObject({
      key: 'en-it:A1',
      stem: 'en-it',
      total: 80,
      current: 50,
      older: 10,
      missing: 20,
      images: 40,
      users: 3,
      model: 'gpt-x',
      noCatalog: false,
    })
  })

  it('shows a pair with users but no generation as no catalog yet', () => {
    const [r] = toCourseTableRows([
      { ...base, cefr: '', generation: 0, total: 0, current: 0, older: 0, missing: 0, images: 0, catalog_llm_model: '' },
    ])
    expect(r.noCatalog).toBe(true)
    expect(r.key).toBe('en-it:')
  })

  it('orders by level, then users, then stem', () => {
    const rows = toCourseTableRows([
      { ...base, stem: 'a-b', native: 'a', learning: 'b', cefr: 'A2', users: 9 },
      { ...base, stem: 'c-d', native: 'c', learning: 'd', users: 1 },
      { ...base, stem: 'e-f', native: 'e', learning: 'f', users: 5 },
    ])
    expect(rows.map((r) => r.key)).toEqual(['e-f:A1', 'c-d:A1', 'a-b:A2'])
  })
})

describe('isNotOnApi', () => {
  it('is true for a 404 only', () => {
    expect(isNotOnApi(new ApiError(404, 'Not Found'))).toBe(true)
    expect(isNotOnApi(new ApiError(500, 'x'))).toBe(false)
    expect(isNotOnApi(new Error('x'))).toBe(false)
  })
})

describe('runCounts', () => {
  const none = { natives: [], learning: [], cefr: [] }
  const noCat = { ...base, stem: 'x-y', native: 'x', learning: 'y', cefr: '', generation: 0, total: 0, current: 0, older: 0, missing: 0, images: 0, catalog_llm_model: '' }

  it('counts catalogs even when a CEFR filter is set', () => {
    const rows = toCourseTableRows([base, noCat])
    expect(runCounts(rows, { ...none, cefr: ['A1'] }).catalogs).toBe(1)
  })

  it('counts images only for cards with content, not missing ones', () => {
    const rows = toCourseTableRows([{ ...base, total: 80, current: 50, older: 10, missing: 20, images: 40 }])
    expect(runCounts(rows, none).images).toBe(20)
  })

  it('counts cards as missing plus older', () => {
    expect(runCounts(toCourseTableRows([base]), none).cards).toBe(30)
  })

  it('ignores pairs without users, whatever the table checkbox says', () => {
    const rows = toCourseTableRows([{ ...base, users: 0 }, { ...noCat, users: 0 }])
    expect(runCounts(rows, none)).toEqual({ catalogs: 0, cards: 0, images: 0 })
  })
})
