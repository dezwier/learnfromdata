import { useState } from 'react'
import type { CardsFilters, RunJobType } from '../lib/contracts/adminCardsContract'
import type { GenerateSettings } from '../cards/runs'

/** The Guides tab's generate runs: which job each kind is, its max, and its filters. */

export const NO_LATEST = 'Generating makes the latest catalog generation: clear the Model filter.'

export type GuideKind = 'catalogs' | 'lessons' | 'quizzes'

/** Catalogs: only pairs without one (a new catalog is a new lesson list, never a rerun). */
export const GUIDE_JOBS: Record<GuideKind, RunJobType> = {
  catalogs: 'grammar_catalog',
  lessons: 'grammar_articles',
  quizzes: 'grammar_article_quiz',
}

export type GuideGenerateState = {
  settings: Record<GuideKind, GenerateSettings>
  setSettings: (kind: GuideKind, next: GenerateSettings) => void
}

/** One max per kind, shared by its panel and its row buttons. LLM lessons cost more than lemmas. */
export function useGuideSettings(): GuideGenerateState {
  const [settings, setAll] = useState<Record<GuideKind, GenerateSettings>>({
    catalogs: { maxItems: 1 },
    lessons: { maxItems: 20 },
    quizzes: { maxItems: 20 },
  })
  return { settings, setSettings: (kind, next) => setAll((s) => ({ ...s, [kind]: next })) }
}

/** The run filters: the Cards tab's shape, with only the pair and level parts set. */
export function guideFilters(natives: string[], learning: string[], cefr: string[]): CardsFilters {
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

