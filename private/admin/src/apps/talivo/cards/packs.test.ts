import { describe, expect, it } from 'vitest'
import type { CardPair, LemmaStats } from '../lib/contracts/adminCardsContract'
import { EMPTY_FILTERS } from './filters'
import { lemmaChartRows, pairChartRows, rowFilters, shownPairRows } from './packs'

const lang = (key: string, users: number) => ({
  key, name: key.toUpperCase(), current: 1, older: 0, human: 0, missing: 2, audio: 0,
  users_native: users, users_learning: 0, speakers: 1, to_make: 2,
})
const stats = (extra: Partial<LemmaStats>): LemmaStats => ({
  total: 0, states: { current: 0, older: 0, human: 0, missing: 0 }, text_model: 'm',
  by_language: [lang('fr', 1), lang('nl', 5)], by_entry_kind: [], by_model: [], candidates: 0, ...extra,
})
const pair = (language: string, native: string, users: number): CardPair => ({
  language, native, total: 3, current: 1, older: 0, missing: 2, users, to_make: 2,
})

describe('lemmaChartRows', () => {
  it('is a row per language, most users first, without packs', () => {
    expect(lemmaChartRows(stats({})).map((r) => r.key)).toEqual(['nl', 'fr'])
    expect(lemmaChartRows(stats({ by_language_topic: [] })).map((r) => r.key)).toEqual(['nl', 'fr'])
  })

  it('follows the order the API gives each language', () => {
    const rows = stats({ by_language: [{ ...lang('fr', 1), order: 0 }, { ...lang('nl', 5), order: 1 }] })
    expect(lemmaChartRows(rows).map((r) => r.key)).toEqual(['fr', 'nl'])
  })

  it('is a row per language and pack, in the order the API gives', () => {
    const rows = lemmaChartRows(stats({
      by_language_topic: [
        { ...lang('fr', 1), topic_id: 7, topic: 'A1.1 Vocab' },
        { ...lang('nl', 5), topic_id: 8, topic: 'A1.2 Vocab' },
      ],
    }))
    expect(rows.map((r) => [r.key, r.name, r.language])).toEqual([
      ['7:fr', 'A1.1 Vocab · FR', 'fr'],
      ['8:nl', 'A1.2 Vocab · NL', 'nl'],
    ])
  })
})

describe('pairChartRows', () => {
  const names = { en: 'English', nl: 'Dutch', fr: 'French' }

  it('keeps the pairs with users, most users first, without packs', () => {
    const rows = pairChartRows([pair('nl', 'en', 1), pair('fr', 'en', 4), pair('fr', 'nl', 0)], [], names)
    expect(rows.map((r) => r.name)).toEqual(['English → French', 'English → Dutch'])
  })

  it('follows the order the API gives each pair', () => {
    const rows = pairChartRows([{ ...pair('nl', 'en', 1), order: 0 }, { ...pair('fr', 'en', 4), order: 1 }], [], names)
    expect(rows.map((r) => r.name)).toEqual(['English → Dutch', 'English → French'])
  })

  it('is a row per pair and pack with users, in the order the API gives', () => {
    const rows = pairChartRows([], [
      { ...pair('nl', 'en', 1), topic_id: 7, topic: 'A1.1 Vocab' },
      { ...pair('fr', 'nl', 0), topic_id: 7, topic: 'A1.1 Vocab' },
      { ...pair('nl', 'en', 1), topic_id: 8, topic: 'A1.2 Vocab' },
    ], names)
    expect(rows.map((r) => [r.key, r.name])).toEqual([
      ['7:en>nl', 'A1.1 Vocab · English → Dutch'],
      ['8:en>nl', 'A1.2 Vocab · English → Dutch'],
    ])
  })
})

describe('pairs without users', () => {
  const names = { en: 'English', nl: 'Dutch', fr: 'French' }

  it('follow the pairs with users, in the order given', () => {
    const rows = pairChartRows([
      { ...pair('fr', 'nl', 0), order: 0 }, { ...pair('nl', 'en', 1), order: 1 },
      { ...pair('nl', 'fr', 0), order: 2 }, { ...pair('fr', 'en', 4), order: 3 },
    ], [], names, true)
    expect(rows.map((r) => r.name)).toEqual(['English → Dutch', 'English → French', 'Dutch → French', 'French → Dutch'])
  })

  it('follow every pack row with users when there are packs', () => {
    const rows = pairChartRows([], [
      { ...pair('fr', 'nl', 0), topic_id: 7, topic: 'A1.1 Vocab' },
      { ...pair('nl', 'en', 1), topic_id: 7, topic: 'A1.1 Vocab' },
      { ...pair('nl', 'en', 2), topic_id: 8, topic: 'A1.2 Vocab' },
    ], names, true)
    expect(rows.map((r) => r.key)).toEqual(['7:en>nl', '8:en>nl', '7:nl>fr'])
  })

  it('are shown a few at a time, after all pairs with users', () => {
    const rows = pairChartRows([pair('nl', 'en', 1), pair('fr', 'en', 0), pair('fr', 'nl', 0), pair('nl', 'fr', 0)], [], names, true)
    expect(shownPairRows(rows, 2)).toMatchObject({ left: 1 })
    expect(shownPairRows(rows, 2).shown).toHaveLength(3)
    expect(shownPairRows(rows, 50)).toMatchObject({ left: 0 })
    expect(shownPairRows(pairChartRows([pair('nl', 'en', 1), pair('fr', 'en', 0)], [], names), 50)).toMatchObject({ left: 0 })
  })
})

describe('rowFilters', () => {
  const filters = { ...EMPTY_FILTERS, topicIds: [7, 8], cefr: ['A1'] }

  it('narrows to the row language and its pack', () => {
    const [row] = lemmaChartRows(stats({ by_language_topic: [{ ...lang('nl', 5), topic_id: 8, topic: 'A1.2 Vocab' }] }))
    expect(rowFilters(filters, row)).toEqual({ ...filters, languages: ['nl'], topicIds: [8] })
  })

  it('keeps the topics on a row without a pack, and narrows a pair to both languages', () => {
    const [row] = pairChartRows([pair('nl', 'en', 1)], undefined, {})
    expect(rowFilters(filters, row)).toEqual({ ...filters, languages: ['nl'], natives: ['en'] })
  })
})
