import type { CardsDimensions, CardsFilters, CardsLevel } from '../lib/contracts/adminCardsContract'

/** The Cards tab's levels and its default filters. */

export const LEVELS: { id: CardsLevel; label: string; note: string }[] = [
  { id: 'concepts', label: 'Concepts', note: 'One per meaning, across languages: its image.' },
  { id: 'lemmas', label: 'Lemmas', note: 'One per concept and language: its text.' },
  { id: 'cards', label: 'Cards', note: 'One per lemma and explanation language: its grammar breakdown.' },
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
}

/** The tab opens on A1.1 (its packs' topics), the level every language is filled first, in the
 * languages users speak or learn, counted for the model new content is made with. */
export function defaultFilters(dims: CardsDimensions): CardsFilters {
  const a11 = dims.topics.filter((t) => /^A1\.1\b/i.test(t.name.trim())).map((t) => t.id)
  return { ...EMPTY_FILTERS, topicIds: a11, userLanguages: true, model: dims.text_model }
}
