import { useState } from 'react'
import type { CardsFilters, RunJobType } from '../lib/contracts/adminCardsContract'
import type { GenerateSettings } from '../cards/runs'
import {
  cardsToRun,
  catalogOnlyStale,
  LEVEL_SIZE,
  needsCatalogRun,
  type CourseTableRow,
} from './hooks/useCourseOverview'

/** The Course tab's generate runs: which job each kind is, and its max. */
export type CourseKind = 'catalogs' | 'cards'

export const COURSE_JOBS: Record<CourseKind, RunJobType> = {
  catalogs: 'theory_catalog',
  cards: 'theory_card',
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
  promptStatus?: CardsFilters['promptStatus'],
): CardsFilters {
  return {
    ...(promptStatus ? { promptStatus } : {}),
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

/** A row's runs: its pair's catalog (none yet, another model's, not 100 per level, or not made
 * with the latest prompt; in the model filter) and the cards of its levels (missing, another
 * model's, or not made with the latest prompt). The selected model's work with the latest prompt
 * is never made again. */
export function rowRuns(r: CourseTableRow): Record<CourseKind, number> {
  return {
    catalogs: needsCatalogRun(r) ? 1 : 0,
    cards: cardsToRun(r),
  }
}

/** The run filters narrowed to the row: its pair, and its levels (a catalog run ignores them).
 * A pair no user has is made only with the users check off (the table shows it only then). */
export function rowFilters(r: CourseTableRow, model = ''): CardsFilters {
  return courseFilters([r.native], [r.learning], r.cefr, r.users > 0, model, r.promptStatus)
}

/** A row's pair and levels, e.g. "en → it A1, A2" or "en → it" for all levels. */
export function rowName(r: CourseTableRow): string {
  return `${r.native} → ${r.learning}${r.cefr.length ? ` ${r.cefr.join(', ')}` : ''}`
}

/** The confirm before a pair's catalog is made again: its cards then have to be made anew. The old
 * one is deleted when the same model made it (the job replaces it), else it stays for its users. */
export function catalogAgainMessage(r: CourseTableRow, model: string | undefined): string {
  if (r.promptStatus) {
    return `Refresh the entire catalog for ${r.native} → ${r.learning}? Existing learners keep their generation. The new catalog starts without cards.`
  }
  if (catalogOnlyStale(r)) {
    return (
      `Make a new catalog for ${r.native} → ${r.learning}${model ? ` with ${model}` : ''}?\n\n` +
      `The current one (generation ${r.generation}) was not made with the latest prompt ` +
      `(${r.catalogPrompt}). Existing learners keep their generation; the new one starts without ` +
      `cards. About 6 calls, one per level, ${LEVEL_SIZE} cards each.`
    )
  }
  return (
    `Make a new catalog for ${r.native} → ${r.learning}${model ? ` with ${model}` : ''}?\n\n` +
    (r.short ? `The current one is not ${LEVEL_SIZE} per level (${levelTotalsLabel(r.levelTotals)}).\n` : '') +
    (model && r.model === model
      ? `The current one (generation ${r.generation}, ${r.model}, the same model) is deleted, with its ` +
        "learners' progress: they start the new one once it has cards; "
      : `The current one (generation ${r.generation}${r.model ? `, ${r.model}` : ''}) stays for the users on it; `) +
    `the new one starts without cards. About 6 calls, one per level, ${LEVEL_SIZE} cards each.`
  )
}

/** A catalog's cards per level, e.g. "A1 80 · A2 80 · … · C2 40" (levels in CEFR order). */
export function levelTotalsLabel(totals: Record<string, number>): string {
  const order = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']
  const levels = [...order, ...Object.keys(totals).filter((l) => !order.includes(l)).sort()]
  return levels.map((l) => `${l} ${totals[l] ?? 0}`).join(' · ')
}

/** What a row's catalog run does: make the first one, or a new one from scratch (the current one
 * is another model's, or not 100 per level). */
export function catalogRunWhat(r: CourseTableRow): string {
  const pair = `${r.native} → ${r.learning}`
  return r.noCatalog ? `catalog for ${pair}` : `new catalog for ${pair}`
}

/** A speaker count, short: 1.2B, 68M, 950K. */
export function speakersLabel(n: number): string {
  if (!n) return '—'
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`
  if (n >= 1e6) return `${Math.round(n / 1e6)}M`
  if (n >= 1e3) return `${Math.round(n / 1e3)}K`
  return String(n)
}
