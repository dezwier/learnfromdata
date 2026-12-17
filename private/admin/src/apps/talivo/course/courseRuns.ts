import { useState } from 'react'
import type { CardsFilters, RunJobType } from '../lib/contracts/adminCardsContract'
import type { GenerateSettings } from '../cards/runs'
import type { CourseTableRow } from './hooks/useCourseOverview'

/** The Course tab's generate runs: which job each kind is, and its max. */
export type CourseKind = 'catalogs' | 'cards' | 'images'

export const COURSE_JOBS: Record<CourseKind, RunJobType> = {
  catalogs: 'course_catalog',
  cards: 'theory_cards',
  images: 'theory_images',
}

export type CourseGenerateState = {
  settings: Record<CourseKind, GenerateSettings>
  setSettings: (kind: CourseKind, next: GenerateSettings) => void
}

export function useCourseSettings(): CourseGenerateState {
  const [settings, setAll] = useState<Record<CourseKind, GenerateSettings>>({
    catalogs: { maxItems: 1 },
    cards: { maxItems: 20 },
    images: { maxItems: 20 },
  })
  return { settings, setSettings: (kind, next) => setAll((s) => ({ ...s, [kind]: next })) }
}

/** The run filters: the Cards tab's shape, with only the pair and level parts set. */
export function courseFilters(natives: string[], learning: string[], cefr: string[]): CardsFilters {
  return {
    topicIds: [],
    cefr,
    wordTypes: [],
    term: '',
    languages: learning,
    natives,
    entryKinds: [],
    userLanguages: false,
    model: '',
    imageModel: '',
  }
}

/** A row's runs: its pair's catalog (none yet, or another model's), the cards of its levels
 * (missing or older), images (made cards without one: what the images run picks) and the Remake
 * (every card of its levels). */
export function rowRuns(r: CourseTableRow): Record<CourseKind | 'remake', number> {
  return {
    catalogs: r.catalog === 'current' ? 0 : 1,
    cards: r.missing + r.older,
    images: Math.max(0, r.current + r.older - r.images),
    remake: r.total,
  }
}

/** The run filters narrowed to the row: its pair, and its levels (a catalog run ignores them). */
export function rowFilters(r: CourseTableRow): CardsFilters {
  return courseFilters([r.native], [r.learning], r.cefr)
}

/** The runs make user pairs only: a row no user has would find nothing. */
export function rowBlocked(r: CourseTableRow): string | undefined {
  return r.users > 0 ? undefined : 'No user has this pair: the runs make user pairs only.'
}

/** A row's pair and levels, e.g. "en → it A1, A2" or "en → it" for all levels. */
export function rowName(r: CourseTableRow): string {
  return `${r.native} → ${r.learning}${r.cefr.length ? ` ${r.cefr.join(', ')}` : ''}`
}

/** The confirm before a pair's catalog is made again: its cards then have to be made anew. */
export function catalogAgainMessage(r: CourseTableRow, model: string | undefined): string {
  return (
    `Make a new catalog for ${r.native} → ${r.learning}${model ? ` with ${model}` : ''}?\n\n` +
    `The current one (generation ${r.generation}${r.model ? `, ${r.model}` : ''}) stays for the users on it; ` +
    'the new one starts without cards. About 6 calls, one per level.'
  )
}

/** Rough cost of making cards: ~$0.003 a card, up to 10 per model call. */
export const CARD_COST_USD = 0.003
export const CARD_BATCH = 10

export function remakeCost(cards: number): { usd: string; calls: number } {
  const usd = cards * CARD_COST_USD
  return { usd: usd < 0.01 ? '<$0.01' : `$${usd.toFixed(2)}`, calls: Math.ceil(cards / CARD_BATCH) }
}

/** The Remake confirm: how many cards, of which pair and level, with which model, and the cost. */
export function remakeMessage(r: CourseTableRow, model: string | undefined): string {
  const { usd, calls } = remakeCost(r.total)
  return (
    `Remake all ${r.total} cards of ${rowName(r)}${model ? ` with ${model}` : ''}?\n\n` +
    'Also the cards the current model made: each is written again and replaces the one there. ' +
    `About ${usd} (${calls} calls of up to ${CARD_BATCH} cards).`
  )
}
