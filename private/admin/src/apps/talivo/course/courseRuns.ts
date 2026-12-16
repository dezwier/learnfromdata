import { useState } from 'react'
import type { CardsFilters, RunJobType } from '../lib/contracts/adminCardsContract'
import type { GenerateSettings } from '../cards/runs'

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
