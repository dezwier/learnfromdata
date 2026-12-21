import { describe, expect, it } from 'vitest'
import { startRunBody } from '../lib/contracts/adminCardsContract'
import type { CourseTableRow } from './hooks/useCourseOverview'
import {
  catalogAgainMessage,
  catalogRunWhat,
  courseFilters,
  levelTotalsLabel,
  rowFilters,
  rowRuns,
  speakersLabel,
} from './courseRuns'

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
  levelTotals: { A1: 100, A2: 100, B1: 100, B2: 100, C1: 100, C2: 100 },
  short: false,
  prompts: {},
  catalogPrompt: 'current',
  catalogStale: false,
  stale: 0,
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
  levelTotals: {},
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

describe('a catalog not 100 per level', () => {
  it('gets one run that makes a new catalog from scratch, after a confirm naming its levels', () => {
    const short = { ...row, short: true, levelTotals: { ...row.levelTotals, C2: 40 } }
    expect(rowRuns(short).catalogs).toBe(1)
    expect(catalogRunWhat(short)).toBe('new catalog for en → it')
    expect(catalogAgainMessage(short, 'gpt-x')).toContain('not 100 per level (A1 100 · A2 100 · B1 100 · B2 100 · C1 100 · C2 40)')
    expect(catalogAgainMessage(short, 'gpt-x')).toContain('the same model) is deleted')
    expect(catalogAgainMessage(short, 'gpt-y')).toContain('stays for the users on it')
    expect(rowRuns({ ...short, catalogMatches: false }).catalogs).toBe(0)
  })

  it('names what each run does', () => {
    expect(catalogRunWhat(noCatalog)).toBe('catalog for en → fr')
    expect(catalogRunWhat({ ...row, catalog: 'older' })).toBe('new catalog for en → it')
  })

  it('lists the levels in CEFR order', () => {
    expect(levelTotalsLabel({ B1: 80, A1: 100 })).toBe('A1 100 · A2 0 · B1 80 · B2 0 · C1 0 · C2 0')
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
    const body = startRunBody({ jobType: 'theory_card', maxItems: 5, filters: rowFilters(row, 'old') })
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

it('keeps the generation model independent of the model filter', () => {
  const body = startRunBody({
    jobType: 'theory_card', maxItems: 5, filters: rowFilters(row, 'gpt-6.1-terra'), generationModel: 'gpt-6-luna',
  })
  expect(body.filters.model).toBe('gpt-6.1-terra')
  expect(body.generation_model).toBe('gpt-6-luna')
})

it('carries the prompt filter through row runs and bulk runs', () => {
  const match = { ...row, promptStatus: 'outdated' as const }
  expect(rowRuns(match)).toEqual({ catalogs: 1, cards: row.total })
  expect(catalogAgainMessage(match, row.model)).toContain('keep their generation')
  for (const filters of [rowFilters(match), courseFilters([], [], [], true, '', 'outdated')]) {
    expect(startRunBody({ jobType: 'theory_card', maxItems: 5, filters }).filters.prompt_status).toBe('outdated')
    expect(startRunBody({ jobType: 'vocab_image', maxItems: 5, filters }).filters.prompt_status).toBeUndefined()
  }
})

describe('work not made with the latest prompt', () => {
  it('adds the selected model\'s stale cards and a stale catalog to the row\'s runs', () => {
    const stale: CourseTableRow = { ...row, stale: 7, catalogPrompt: 'untracked', catalogStale: true }
    expect(rowRuns(stale)).toEqual({ catalogs: 1, cards: 37 })
    expect(rowRuns({ ...stale, catalogMatches: false }).catalogs).toBe(0)
    const msg = catalogAgainMessage(stale, 'gpt-x')
    expect(msg).toContain('not made with the latest prompt (untracked)')
    expect(msg).toContain('keep their generation')
    // Another model's or a short catalog is replaced as ever.
    expect(catalogAgainMessage({ ...stale, catalog: 'older', model: 'old-x' }, 'gpt-x')).toContain('stays for the users on it')
  })

  it('asks the run for it, unless a prompt filter is set', () => {
    expect(startRunBody({ jobType: 'theory_card', maxItems: 5, filters: rowFilters(row) }).filters).toMatchObject({ stale_prompts: true })
    const filtered = startRunBody({ jobType: 'theory_card', maxItems: 5, filters: rowFilters({ ...row, promptStatus: 'outdated' }) }).filters
    expect(filtered).toMatchObject({ prompt_status: 'outdated' })
    expect(filtered).not.toHaveProperty('stale_prompts')
  })
})
