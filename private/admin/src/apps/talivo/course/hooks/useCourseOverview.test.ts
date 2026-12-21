import { describe, expect, it } from 'vitest'
import { ApiError } from '../../../../lib/api'
import type { CourseCoverageRow } from '../../lib/contracts/adminCourseContract'
import {
  fitsLevels,
  inModel,
  isNotOnApi,
  LEVEL_SIZE,
  needsCatalogRun,
  pairName,
  runCounts,
  toCourseTableRows,
  toPairRows,
} from './useCourseOverview'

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
  it('makes one row per pair and level, each with the users in that level and the pair\'s catalog', () => {
    const rows = toCourseTableRows(
      [
        { ...base, level_users: 3, order: 0 },
        { ...base, cefr: 'A2', total: 20, current: 20, older: 0, missing: 0, card_models: { 'gpt-x': 20 }, level_users: 1, order: 1 },
      ],
      [],
      'gpt-x',
    )
    expect(rows.map((r) => [r.key, r.cefr, r.total, r.users, r.pairUsers])).toEqual([
      ['en-it:A1', ['A1'], 80, 3, 3],
      ['en-it:A2', ['A2'], 20, 1, 3],
    ])
    expect(rows[0]).toMatchObject({
      current: 50, older: 10, missing: 20, speakers: 0, cardModels: { 'gpt-x': 50, old: 10 },
      model: 'gpt-x', catalog: 'current', noCatalog: false,
    })
    // The catalog is the pair's: every level's total, on each of its rows.
    expect(rows[1].levelTotals).toEqual({ A1: 80, A2: 20 })
    // An API from before level_users: the pair's users on each row.
    expect(toCourseTableRows([base, { ...base, cefr: 'A2' }], [], 'gpt-x').map((r) => r.users)).toEqual([3, 3])
  })

  it('goes in the order the API gives (the nightly job\'s), whatever the users', () => {
    const rows = toCourseTableRows([
      { ...base, level_users: 1, order: 2 },
      { ...base, cefr: 'A2', level_users: 9, order: 0 },
      { ...noCatRow, order: 1 },
    ])
    expect(rows.map((r) => r.key)).toEqual(['en-it:A2', 'x-y', 'en-it:A1'])
  })

  it('keeps only the levels of the CEFR filter, a pair without a catalog, and the whole catalog', () => {
    const rows = toCourseTableRows([base, { ...base, cefr: 'A2', total: 20 }, noCatRow], ['A2'], 'gpt-x')
    expect(rows.map((r) => [r.key, r.total])).toEqual([
      ['en-it:A2', 20],
      ['x-y', 0],
    ])
    expect(rows[0].cefr).toEqual(['A2'])
    expect(rows[0].levelTotals).toEqual({ A1: 80, A2: 20 })
  })

  it('marks the catalog by its model: current, older, or missing', () => {
    expect(toCourseTableRows([base], [], 'gpt-x')[0].catalog).toBe('current')
    expect(toCourseTableRows([base], [], 'gpt-y')[0].catalog).toBe('older')
    const [none] = toCourseTableRows([noCatRow], [], 'gpt-x')
    expect([none.catalog, none.noCatalog]).toEqual(['missing', true])
  })

  it('from an older API orders by users, then the pair, also a pair without a catalog', () => {
    const rows = toCourseTableRows([
      { ...base, stem: 'a-b', native: 'a', learning: 'b', users: 1 },
      { ...noCatRow, users: 9 },
      { ...base, stem: 'e-f', native: 'e', learning: 'f', users: 5 },
      { ...base, stem: 'c-d', native: 'c', learning: 'd', users: 5 },
    ])
    expect(rows.map((r) => r.stem)).toEqual(['x-y', 'c-d', 'e-f', 'a-b'])
  })

  it('breaks a tie in users on the speakers of both languages', () => {
    const rows = toCourseTableRows([
      { ...base, stem: 'a-b', native: 'a', learning: 'b', users: 5, speakers: 10 },
      { ...base, stem: 'c-d', native: 'c', learning: 'd', users: 5, speakers: 900 },
      { ...base, stem: 'e-f', native: 'e', learning: 'f', users: 6 },
    ])
    expect(rows.map((r) => r.stem)).toEqual(['e-f', 'c-d', 'a-b'])
  })
})

describe('toPairRows (the Catalog level)', () => {
  it('makes one row per pair with the pair\'s users: no catalog first, then one to make again, then the rest', () => {
    const levels = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']
    const full = (stem: string, users: number, model = 'gpt-x') =>
      levels.map((cefr, i) => ({
        ...base, stem, native: stem[0], learning: stem[2], cefr, total: LEVEL_SIZE, users, level_users: i ? 0 : users,
        catalog_llm_model: model,
      }))
    const rows = toPairRows(
      toCourseTableRows([...full('a-b', 2), ...full('c-d', 9), ...full('e-f', 1, 'old'), { ...noCatRow, users: 1 }], [], 'gpt-x'),
    )
    expect(rows.map((r) => [r.key, r.users, r.cefr])).toEqual([
      ['x-y', 1, []],
      ['e-f', 1, []],
      ['c-d', 9, []],
      ['a-b', 2, []],
    ])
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
    const it = all.find((r) => r.stem === 'en-it')!
    const none = all.find((r) => r.key === 'x-y')!
    expect([it.current, it.older, it.missing, it.catalogMatches]).toEqual([0, 0, 20, false])
    expect(none.catalogMatches).toBe(true)
  })

  it('counts the runs of what the filter leaves, never the newest model\'s', () => {
    const none = { natives: [], learning: [] }
    expect(runCounts(rows('old').filter((r) => inModel(r, 'old')), none)).toEqual({ catalogs: 1, cards: 20 })
    expect(runCounts(rows('missing'), none)).toEqual({ catalogs: 1, cards: 40 })
    // the newest model's catalog is made again only to fill it to 100 per level (base: A1 80 only)
    expect(runCounts(rows('gpt-x'), none)).toEqual({ catalogs: 1, cards: 0 })
  })
})

describe('100 cards per level', () => {
  const levels = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']
  const full = levels.map((cefr) => ({ ...base, cefr, total: LEVEL_SIZE }))

  it('a catalog of exactly 100 in every level needs no run', () => {
    const [row] = toCourseTableRows(full, ['A1'], 'gpt-x')
    expect(row.levelTotals).toEqual(Object.fromEntries(levels.map((l) => [l, 100])))
    expect([row.short, needsCatalogRun(row), row.total]).toEqual([false, false, 100])
  })

  it('the current model\'s catalog short or long in a level is made again, whatever the CEFR filter', () => {
    for (const total of [80, 101]) {
      const [row] = toCourseTableRows([...full.slice(0, 5), { ...full[5], total }], ['A1'], 'gpt-x')
      expect([row.catalog, row.short, needsCatalogRun(row)]).toEqual(['current', true, true])
      expect(runCounts([row], { natives: [], learning: [] }).catalogs).toBe(1)
    }
  })

  it('fitsLevels: every level 100, none missing, none other', () => {
    const totals = Object.fromEntries(levels.map((l) => [l, 100]))
    expect(fitsLevels(totals)).toBe(true)
    expect(fitsLevels({ ...totals, C2: 99 })).toBe(false)
    expect(fitsLevels({ ...totals, X: 1 })).toBe(false)
    expect(fitsLevels(Object.fromEntries(levels.slice(0, 5).map((l) => [l, 100])))).toBe(false)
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

  it('counts catalogs missing or by another model, and the current ones not 100 per level', () => {
    const full = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2'].map((cefr) => ({ ...base, cefr, total: LEVEL_SIZE }))
    const older = { ...base, stem: 'n-l', native: 'n', learning: 'l', catalog_llm_model: 'old' }
    expect(runCounts(toCourseTableRows([...full, noCatRow, older], [], 'gpt-x'), none).catalogs).toBe(2)
    // base alone is A1 80: the current model's catalog, made again
    expect(runCounts(toCourseTableRows([base, noCatRow, older], [], 'gpt-x'), none).catalogs).toBe(3)
  })

  it('counts cards as missing plus older', () => {
    expect(runCounts(toCourseTableRows([base]), none).cards).toBe(30)
  })

  it('ignores pairs without users while the users check is on (the default), counts them with it off', () => {
    const rows = toCourseTableRows([{ ...base, users: 0 }, { ...noCatRow, users: 0 }], [], 'gpt-x')
    expect(runCounts(rows, none)).toEqual({ catalogs: 0, cards: 0 })
    expect(runCounts(rows, { ...none, usersOnly: true })).toEqual({ catalogs: 0, cards: 0 })
    expect(runCounts(rows, { ...none, usersOnly: false })).toEqual({ catalogs: 2, cards: 30 }) // base: made again
  })
})

it('uses independent catalog and card models for the candidate counts', () => {
  const [r] = toCourseTableRows([base], [], 'old', '', 'gpt-x')
  expect(r.catalog).toBe('current')
  expect([r.current, r.older, r.missing]).toEqual([10, 50, 20])
  const [filtered] = toCourseTableRows([base], [], 'old', 'gpt-x', 'old')
  expect(filtered.catalog).toBe('older')
  expect(filtered.cardModels).toEqual({ 'gpt-x': 50 })
  expect(filtered.older).toBe(50)
})

describe('prompt version filtering', () => {
  it('counts the made cards of a pair by prompt version, narrowed by the filters', () => {
    const level = { ...base, card_prompt_models: { current: { 'gpt-x': 40 }, outdated: { 'gpt-x': 10, old: 3 }, untracked: { old: 7 } } }
    expect(toCourseTableRows([level], [], 'gpt-x')[0].prompts).toEqual({ current: 40, outdated: 13, untracked: 7 })
    expect(toCourseTableRows([level], [], 'gpt-x', 'old')[0].prompts).toEqual({ outdated: 3, untracked: 7 })
    expect(toCourseTableRows([level], [], 'gpt-x', '', 'gpt-x', 'current')[0].prompts).toEqual({ current: 40 })
  })

  it('counts matching cards even for the current model, separately from catalog instructions', () => {
    const level = { ...base, catalog_prompt_status: 'current', card_prompt_models: { outdated: { 'gpt-x': 4, old: 3 } } }
    const rows = toCourseTableRows([level, noCatRow], [], 'gpt-x', 'gpt-x', 'gpt-x', 'outdated')
    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({ total: 4, current: 4, older: 0, missing: 0, catalogMatches: false })
    expect(runCounts(rows, { natives: [], learning: [] })).toEqual({ catalogs: 0, cards: 4 })
    expect(toCourseTableRows([level], ['B1'], 'gpt-x', '', 'gpt-x', 'outdated')).toHaveLength(0)
  })

  it('keeps a catalog if any level is untracked and excludes missing card content', () => {
    const levels = [
      { ...base, catalog_prompt_status: 'untracked' },
      { ...base, cefr: 'B1', catalog_prompt_status: 'current' },
    ]
    const rows = toCourseTableRows(levels, ['B1'], 'gpt-x', '', 'gpt-x', 'untracked')
    expect(rows[0]).toMatchObject({ catalogMatches: true, total: 0, levelTotals: { A1: 80, B1: 80 } })
    expect(runCounts(rows, { natives: [], learning: [] })).toEqual({ catalogs: 1, cards: 0 })
  })
})

describe('work not made with the latest prompt', () => {
  const level = {
    ...base,
    catalog_prompt_status: 'current',
    card_prompt_models: { current: { 'gpt-x': 40 }, outdated: { 'gpt-x': 6, old: 3 }, untracked: { 'gpt-x': 4, old: 7 } },
  }
  const rows = (model = '', stale = true, catalog = 'current') =>
    toCourseTableRows(
      [{ ...level, catalog_prompt_status: catalog }, { ...level, cefr: 'A2', total: 0, current: 0, older: 0, missing: 0, card_models: {}, card_prompt_models: {} }],
      ['A1'], 'gpt-x', model, 'gpt-x', '', stale,
    )

  it('counts the selected model\'s outdated and untracked cards as to make', () => {
    const [r] = rows()
    expect(r.stale).toBe(10)
    expect(runCounts([r], { natives: [], learning: [] }).cards).toBe(r.missing + r.older + 10)
  })

  it('leaves them out on an API whose runs do not take the flag', () => {
    const [r] = rows('', false, 'outdated')
    expect([r.stale, r.catalogStale, r.catalogPrompt]).toEqual([0, false, 'outdated'])
  })

  it('follows the model filter', () => {
    expect(rows('gpt-x')[0].stale).toBe(10)
    expect(rows('old')[0].stale).toBe(0)
    expect(rows('missing')[0].stale).toBe(0)
  })

  it('makes a catalog again when any level is outdated or untracked', () => {
    expect(rows()[0].catalogStale).toBe(false)
    for (const status of ['outdated', 'untracked']) {
      const [r] = rows('', true, status)
      expect([r.catalogPrompt, r.catalogStale, needsCatalogRun(r)]).toEqual([status, true, true])
    }
  })
})
