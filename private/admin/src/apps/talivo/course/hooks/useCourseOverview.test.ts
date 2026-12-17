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

const noCatRow = {
  ...base,
  stem: 'x-y',
  native: 'x',
  learning: 'y',
  cefr: '',
  generation: 0,
  total: 0,
  current: 0,
  older: 0,
  missing: 0,
  images: 0,
  catalog_llm_model: '',
}

describe('toCourseTableRows', () => {
  it('makes one row per pair, its levels summed', () => {
    const rows = toCourseTableRows([base, { ...base, cefr: 'A2', total: 20, current: 20, older: 0, missing: 0, images: 5 }], [], 'gpt-x')
    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({
      key: 'en-it',
      total: 100,
      current: 70,
      older: 10,
      missing: 20,
      images: 45,
      users: 3,
      model: 'gpt-x',
      catalog: 'current',
      noCatalog: false,
    })
  })

  it('counts only the levels of the CEFR filter, and keeps a pair without a catalog', () => {
    const rows = toCourseTableRows([base, { ...base, cefr: 'A2', total: 20 }, noCatRow], ['A2'], 'gpt-x')
    expect(rows.map((r) => [r.key, r.total])).toEqual([
      ['en-it', 20],
      ['x-y', 0],
    ])
    expect(rows[0].cefr).toEqual(['A2'])
  })

  it('marks the catalog by its model: current, older, or missing', () => {
    expect(toCourseTableRows([base], [], 'gpt-x')[0].catalog).toBe('current')
    expect(toCourseTableRows([base], [], 'gpt-y')[0].catalog).toBe('older')
    const [none] = toCourseTableRows([noCatRow], [], 'gpt-x')
    expect([none.catalog, none.noCatalog]).toEqual(['missing', true])
  })

  it('orders by users, then the pair, also a pair without a catalog', () => {
    const rows = toCourseTableRows([
      { ...base, stem: 'a-b', native: 'a', learning: 'b', users: 1 },
      { ...noCatRow, users: 9 },
      { ...base, stem: 'e-f', native: 'e', learning: 'f', users: 5 },
      { ...base, stem: 'c-d', native: 'c', learning: 'd', users: 5 },
    ])
    expect(rows.map((r) => r.key)).toEqual(['x-y', 'c-d', 'e-f', 'a-b'])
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
  const none = { natives: [], learning: [] }

  it('counts catalogs missing or by another model', () => {
    const rows = toCourseTableRows([base, noCatRow, { ...base, stem: 'n-l', native: 'n', learning: 'l', catalog_llm_model: 'old' }], [], 'gpt-x')
    expect(runCounts(rows, none).catalogs).toBe(2)
  })

  it('counts images only for cards with content, not missing ones', () => {
    const rows = toCourseTableRows([{ ...base, total: 80, current: 50, older: 10, missing: 20, images: 40 }])
    expect(runCounts(rows, none).images).toBe(20)
  })

  it('counts cards as missing plus older', () => {
    expect(runCounts(toCourseTableRows([base]), none).cards).toBe(30)
  })

  it('ignores pairs without users, whatever the table checkbox says', () => {
    const rows = toCourseTableRows([{ ...base, users: 0 }, { ...noCatRow, users: 0 }])
    expect(runCounts(rows, none)).toEqual({ catalogs: 0, cards: 0, images: 0 })
  })
})
