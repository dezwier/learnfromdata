import { describe, expect, it } from 'vitest'
import { ApiError } from '../../../../lib/api'
import type { CourseCoverageRow } from '../../lib/contracts/adminCourseContract'
import { inModel, isNotOnApi, pairName, runCounts, toCourseTableRows } from './useCourseOverview'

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
  card_models: { 'gpt-x': 50, old: 10 },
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
  card_models: {},
  catalog_llm_model: '',
}

describe('toCourseTableRows', () => {
  it('makes one row per pair, its levels summed', () => {
    const rows = toCourseTableRows([base, { ...base, cefr: 'A2', total: 20, current: 20, older: 0, missing: 0, card_models: { 'gpt-x': 20 } }], [], 'gpt-x')
    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({
      key: 'en-it',
      total: 100,
      current: 70,
      older: 10,
      missing: 20,
      users: 3,
      speakers: 0,
      cardModels: { 'gpt-x': 70, old: 10 },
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

  it('breaks a tie in users on the speakers of both languages', () => {
    const rows = toCourseTableRows([
      { ...base, stem: 'a-b', native: 'a', learning: 'b', users: 5, speakers: 10 },
      { ...base, stem: 'c-d', native: 'c', learning: 'd', users: 5, speakers: 900 },
      { ...base, stem: 'e-f', native: 'e', learning: 'f', users: 6 },
    ])
    expect(rows.map((r) => r.key)).toEqual(['e-f', 'c-d', 'a-b'])
  })
})

describe('the model filter', () => {
  const older = { ...base, stem: 'n-l', native: 'n', learning: 'l', catalog_llm_model: 'old' }
  const rows = (model: string) => toCourseTableRows([base, older, noCatRow], [], 'gpt-x', model)

  it('keeps only that model\'s cards: the newest as current, another as older', () => {
    const [it, nl] = rows('old')
    expect([it.current, it.older, it.missing, it.total]).toEqual([0, 10, 0, 10])
    expect(it.catalogMatches).toBe(false)
    expect(nl.catalogMatches).toBe(true)
    const [newest] = rows('gpt-x')
    expect([newest.current, newest.older, newest.total]).toEqual([50, 0, 50])
  })

  it('missing: only missing cards and pairs without a catalog', () => {
    const all = rows('missing')
    const it = all.find((r) => r.key === 'en-it')!
    const none = all.find((r) => r.key === 'x-y')!
    expect([it.current, it.older, it.missing, it.catalogMatches]).toEqual([0, 0, 20, false])
    expect(none.catalogMatches).toBe(true)
  })

  it('counts the runs of what the filter leaves, never the newest model\'s', () => {
    const none = { natives: [], learning: [] }
    expect(runCounts(rows('old').filter((r) => inModel(r, 'old')), none)).toEqual({ catalogs: 1, cards: 20 })
    expect(runCounts(rows('missing'), none)).toEqual({ catalogs: 1, cards: 40 })
    expect(runCounts(rows('gpt-x'), none)).toEqual({ catalogs: 0, cards: 0 })
  })
})

describe('pairName', () => {
  it('shows the full names, a code where the name is unknown', () => {
    expect(pairName({ native: 'en', learning: 'it' }, { en: 'English (British)', it: 'Italian' })).toBe(
      'English (British) → Italian',
    )
    expect(pairName({ native: 'en', learning: 'xx' }, { en: 'English (British)' })).toBe('English (British) → xx')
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

  it('counts cards as missing plus older', () => {
    expect(runCounts(toCourseTableRows([base]), none).cards).toBe(30)
  })

  it('ignores pairs without users while the users check is on (the default), counts them with it off', () => {
    const rows = toCourseTableRows([{ ...base, users: 0 }, { ...noCatRow, users: 0 }], [], 'gpt-x')
    expect(runCounts(rows, none)).toEqual({ catalogs: 0, cards: 0 })
    expect(runCounts(rows, { ...none, usersOnly: true })).toEqual({ catalogs: 0, cards: 0 })
    expect(runCounts(rows, { ...none, usersOnly: false })).toEqual({ catalogs: 1, cards: 30 })
  })
})
