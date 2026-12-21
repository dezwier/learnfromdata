import type { CardsDimensions, CardsFilters, CardsLevel } from '../lib/contracts/adminCardsContract'

/** The Cards tab's levels and its default filters. */

export const LEVELS: { id: CardsLevel; label: string; note: string }[] = [
  { id: 'concepts', label: 'Concepts', note: 'One per meaning, across languages: its image.' },
  { id: 'lemmas', label: 'Lemmas', note: 'One per concept and language: its text.' },
  { id: 'cards', label: 'Breakdowns', note: 'One per lemma and explanation language: its grammar breakdown.' },
]

export const EMPTY_FILTERS: CardsFilters = {
  topicIds: [],
  cefr: [],
  wordTypes: [],
  term: '',
  languages: [],
  natives: [],
  entryKinds: [],
  userLanguages: false,
  model: '',
  imageModel: '',
}

/** The tab opens with no filter picked, on what users have: the languages and topics some user
 * follows, over every model's work. */
export const OPEN_FILTERS: CardsFilters = { ...EMPTY_FILTERS, userLanguages: true }

/** The "A1.1 only" preset: A1.1 (its packs' topics), the level every language is filled first. */
export function a11Filters(dims: CardsDimensions): CardsFilters {
  const a11 = dims.topics.filter((t) => /^A1\.1\b/i.test(t.name.trim())).map((t) => t.id)
  return { ...OPEN_FILTERS, topicIds: a11 }
}
