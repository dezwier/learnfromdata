import { describe, expect, it } from 'vitest'
import { startRunBody } from '../lib/contracts/adminCardsContract'
import type { CourseTableRow } from './hooks/useCourseOverview'
import { catalogAgainMessage, courseFilters, rowFilters, rowRuns, speakersLabel } from './courseRuns'

const row: CourseTableRow = {
  key: 'en-it',
  stem: 'en-it',
  native: 'en',
  learning: 'it',
  cefr: ['A1'],
  generation: 2,
  model: 'gpt-x',
  catalog: 'current',
  total: 80,
  current: 50,
  older: 10,
  missing: 20,
  users: 3,
  speakers: 0,
  cardModels: { 'gpt-x': 50, old: 10 },
  catalogMatches: true,
  noCatalog: false,
}
const noCatalog: CourseTableRow = {
  ...row,
  key: 'en-fr',
  stem: 'en-fr',
  learning: 'fr',
  cefr: [],
  generation: 0,
  model: '',
  catalog: 'missing',
  total: 0,
  current: 0,
  older: 0,
  missing: 0,
  cardModels: {},
  noCatalog: true,
}

describe('rowRuns', () => {
  it('counts a row: cards missing or older (never the newest model\'s)', () => {
    expect(rowRuns(row)).toEqual({ catalogs: 0, cards: 30 })
  })

  it('gives a pair without a catalog one catalog and nothing else', () => {
    expect(rowRuns(noCatalog)).toEqual({ catalogs: 1, cards: 0 })
  })

  it('gives a catalog by another model one new catalog, unless the model filter leaves it out', () => {
    expect(rowRuns({ ...row, catalog: 'older' }).catalogs).toBe(1)
    expect(rowRuns({ ...row, catalog: 'older', catalogMatches: false }).catalogs).toBe(0)
  })
})

describe('rowFilters', () => {
  it('narrows to the row pair and its levels', () => {
    const f = rowFilters(row)
    expect([f.natives, f.languages, f.cefr]).toEqual([['en'], ['it'], ['A1']])
  })

  it('leaves the level out when the table shows all levels', () => {
    expect(rowFilters(noCatalog).cefr).toEqual([])
  })
})

describe('users only', () => {
  it('a row with users runs on user pairs; one without (shown with the check off) on every pair', () => {
    expect(rowFilters(row).userLanguages).toBe(true)
    expect(rowFilters({ ...row, users: 0 }).userLanguages).toBe(false)
  })

  it('the top runs follow the check, on by default', () => {
    expect(courseFilters([], [], []).userLanguages).toBe(true)
    expect(courseFilters([], [], [], false).userLanguages).toBe(false)
  })
})

describe('catalogAgainMessage', () => {
  it('asks before a new catalog, naming the model and the current generation', () => {
    const msg = catalogAgainMessage({ ...row, catalog: 'older', model: 'old-x' }, 'gpt-x')
    expect(msg).toContain('en → it with gpt-x')
    expect(msg).toContain('generation 2, old-x')
  })
})

describe('startRunBody', () => {
  it('sends the model filter and never an overwrite (there is no remake)', () => {
    const body = startRunBody({ jobType: 'theory_cards', maxItems: 5, filters: rowFilters(row, 'old') })
    expect(body).not.toHaveProperty('overwrite')
    expect(body.filters).toMatchObject({ natives: ['en'], languages: ['it'], cefr: ['A1'], model: 'old' })
    expect(courseFilters([], [], [], true, 'missing').model).toBe('missing')
  })
})

describe('speakersLabel', () => {
  it('shortens a speaker count', () => {
    expect([1_168_000_000, 68_000_000, 950_000, 400, 0].map(speakersLabel)).toEqual(['1.2B', '68M', '950K', '400', '—'])
  })
})
