import { describe, expect, it, vi } from 'vitest'
import { NO_REMAKE_ON_API, startRunBody, startRunChecked, type Run } from '../lib/contracts/adminCardsContract'
import type { CourseTableRow } from './hooks/useCourseOverview'
import { catalogAgainMessage, courseFilters, remakeCost, remakeMessage, rowFilters, rowRuns } from './courseRuns'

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
  noCatalog: true,
}

describe('rowRuns', () => {
  it('counts a row: cards missing or older, remake all', () => {
    expect(rowRuns(row)).toEqual({ catalogs: 0, cards: 30, remake: 80 })
  })

  it('gives a pair without a catalog one catalog and nothing else', () => {
    expect(rowRuns(noCatalog)).toEqual({ catalogs: 1, cards: 0, remake: 0 })
  })

  it('gives a catalog by another model one new catalog', () => {
    expect(rowRuns({ ...row, catalog: 'older' }).catalogs).toBe(1)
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

describe('remake', () => {
  it('costs about $0.003 a card, in calls of 10', () => {
    expect(remakeCost(80)).toEqual({ usd: '$0.24', calls: 8 })
    expect(remakeCost(11)).toEqual({ usd: '$0.03', calls: 2 })
    expect(remakeCost(1)).toEqual({ usd: '<$0.01', calls: 1 })
  })

  it('states the cards, the pair and level, the model and the cost', () => {
    const msg = remakeMessage(row, 'gpt-x')
    expect(msg).toContain('80 cards')
    expect(msg).toContain('en → it A1')
    expect(msg).toContain('gpt-x')
    expect(msg).toContain('$0.24')
    expect(msg).toContain('8 calls')
    expect(remakeMessage({ ...row, cefr: [] }, undefined)).toContain('cards of en → it?')
  })

  it('asks before a new catalog, naming the model and the current generation', () => {
    const msg = catalogAgainMessage({ ...row, catalog: 'older', model: 'old-x' }, 'gpt-x')
    expect(msg).toContain('en → it with gpt-x')
    expect(msg).toContain('generation 2, old-x')
  })
})

describe('startRunBody', () => {
  const filters = rowFilters(row)

  it('sends overwrite only for a remake', () => {
    expect(startRunBody({ jobType: 'theory_cards', maxItems: 5, filters })).not.toHaveProperty('overwrite')
    expect(startRunBody({ jobType: 'theory_cards', maxItems: 80, filters, overwrite: true })).toMatchObject({
      job_type: 'theory_cards',
      max_items: 80,
      overwrite: true,
      filters: { natives: ['en'], languages: ['it'], cefr: ['A1'] },
    })
  })
})

describe('startRunChecked', () => {
  const filters = rowFilters(row)
  const run = (overwrite?: boolean) => ({ id: 'r1', job_type: 'theory_cards', overwrite }) as Run

  it('cancels a remake the API ran as a plain card run, and says so', async () => {
    const start = vi.fn().mockResolvedValue(run(undefined))
    const cancel = vi.fn().mockResolvedValue(run(undefined))
    await expect(
      startRunChecked({ jobType: 'theory_cards', maxItems: 80, filters, overwrite: true }, { start, cancel }),
    ).rejects.toThrow(NO_REMAKE_ON_API)
    expect(cancel).toHaveBeenCalledWith('r1')
  })

  it('keeps a remake the API ran as one, and a plain run', async () => {
    const cancel = vi.fn()
    const remake = await startRunChecked(
      { jobType: 'theory_cards', maxItems: 80, filters, overwrite: true },
      { start: vi.fn().mockResolvedValue(run(true)), cancel },
    )
    const plain = await startRunChecked(
      { jobType: 'theory_cards', maxItems: 5, filters },
      { start: vi.fn().mockResolvedValue(run(undefined)), cancel },
    )
    expect([remake.overwrite, plain.id]).toEqual([true, 'r1'])
    expect(cancel).not.toHaveBeenCalled()
  })
})
