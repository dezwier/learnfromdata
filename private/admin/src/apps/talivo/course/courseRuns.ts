import { useState } from 'react'
import type { CardsFilters, RunJobType } from '../lib/contracts/adminCardsContract'
import type { GenerateSettings } from '../cards/runs'
import type { CourseTableRow } from './hooks/useCourseOverview'

/** The Course tab's generate runs: which job each kind is, and its max. */
export type CourseKind = 'catalogs' | 'cards'

export const COURSE_JOBS: Record<CourseKind, RunJobType> = {
  catalogs: 'course_catalog',
  cards: 'theory_cards',
}

export type CourseGenerateState = {
  settings: Record<CourseKind, GenerateSettings>
  setSettings: (kind: CourseKind, next: GenerateSettings) => void
}

export function useCourseSettings(): CourseGenerateState {
  const [settings, setAll] = useState<Record<CourseKind, GenerateSettings>>({
    catalogs: { maxItems: 1 },
    cards: { maxItems: 100 }, // ~10 calls of 10 cards (the job's batch), about $0.36
  })
  return { settings, setSettings: (kind, next) => setAll((s) => ({ ...s, [kind]: next })) }
}

/** The run filters: the Cards tab's shape, with only the pair and level parts set,
 * ``usersOnly`` (the table's "Only pairs with users") as the pairs some user has, and the model
 * filter (a model only its work, 'missing' only what none made). */
export function courseFilters(
  natives: string[],
  learning: string[],
  cefr: string[],
  usersOnly = true,
  model = '',
): CardsFilters {
  return {
    topicIds: [],
    cefr,
    wordTypes: [],
    term: '',
    languages: learning,
    natives,
    entryKinds: [],
    userLanguages: usersOnly,
    model,
    imageModel: '',
  }
}

/** A row's runs: its pair's catalog (none yet, or another model's; in the model filter) and the
 * cards of its levels (missing or another model's). The newest model's work is never made again. */
export function rowRuns(r: CourseTableRow): Record<CourseKind, number> {
  return {
    catalogs: r.catalog !== 'current' && r.catalogMatches ? 1 : 0,
    cards: r.missing + r.older,
  }
}

/** The run filters narrowed to the row: its pair, and its levels (a catalog run ignores them).
 * A pair no user has is made only with the users check off (the table shows it only then). */
export function rowFilters(r: CourseTableRow, model = ''): CardsFilters {
  return courseFilters([r.native], [r.learning], r.cefr, r.users > 0, model)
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

/** A speaker count, short: 1.2B, 68M, 950K. */
export function speakersLabel(n: number): string {
  if (!n) return '—'
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`
  if (n >= 1e6) return `${Math.round(n / 1e6)}M`
  if (n >= 1e3) return `${Math.round(n / 1e3)}K`
  return String(n)
}
