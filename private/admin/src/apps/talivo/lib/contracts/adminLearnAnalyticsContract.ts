import { apiFetch } from '../../../../lib/api'

type ListQuery = Record<string, string | string[] | undefined>

export type Breakdown = 'time_of_day' | 'weekday' | 'day_of_month' | 'day_of_year'

export type DailyBucket = { date: string; count: number }
export type ExercisesResponse = { buckets: DailyBucket[] }

export type ExerciseDimensionsResponse = {
  exercise_types: string[]
  languages: { language_code: string; language_name: string }[]
}

export type ExercisesByHourResponse = {
  breakdown: Breakdown
  granularity: 'hour' | 'half_hour' | null
  slot_count: number
  buckets: {
    slot: number
    success_count: number
    hint_count: number
    fail_count: number
  }[]
}

export type LanguageFeatureLemmaDimensionsResponse = {
  languages: {
    language_code: string
    language_name: string
    tagged_lemma_count: number
  }[]
  cefr_levels: string[]
  categories: string[]
}

export type LanguageFeatureRow = {
  grammar_catalog_id: number
  feature_name: string
  lemma_count: number
  cefr: string
  step: number | null
  category_key: string
}

export type LanguageFeatureLemmaCountsResponse = {
  rows: LanguageFeatureRow[]
}

export type LanguageFeatureReadTotalRow = {
  grammar_catalog_id: number
  total_read_seconds: number
  reader_count: number
  favorite_count: number
}

export type LanguageFeatureReadTotalsResponse = {
  rows: LanguageFeatureReadTotalRow[]
}

export type GrammarPairOverviewRow = {
  pair_key: string
  native_language_code: string
  native_language_name: string
  learning_language_code: string
  learning_language_name: string
  cefr: string
  user_count: number
  read_count: number
  lesson_count: number
  article_count: number
  quiz_article_count: number
  quiz_question_count: number
  /** Lessons by article: by the current text model, only by another, none yet. */
  lessons: GuideStates
  /** Lessons by quiz: on the current text model's article, only on another's, none yet. */
  quizzes: GuideStates
  /** What this row's generate buttons make (the latest catalog generation only). */
  lessons_to_make: number
  quizzes_to_make: number
  /** The pair's catalog (its lesson list): by the current text model, another (or unrecorded), none. */
  catalog_state: 'current' | 'older' | 'missing'
  /** The text model that wrote it, when recorded. */
  catalog_model: string | null
  /** 1 on the first row of a pair with users whose catalog is missing or an older model's. */
  catalog_to_make: number
}

export type GuideStates = { current: number; older: number; missing: number }

export type GrammarPairOverviewLanguageRow = {
  language_code: string
  language_name: string
}

export type GrammarPairOverviewResponse = {
  rows: GrammarPairOverviewRow[]
  cefr_levels: string[]
  native_languages: GrammarPairOverviewLanguageRow[]
  learning_languages: GrammarPairOverviewLanguageRow[]
  models: string[]
  /** The text model generating makes lessons and quizzes with. */
  text_model: string
}

function buildQuery(params: ListQuery): string {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value == null || value === '') continue
    if (Array.isArray(value)) {
      for (const item of value) {
        if (item) query.append(key, item)
      }
      continue
    }
    query.append(key, value)
  }
  return query.toString()
}

export function getExerciseDimensions(): Promise<ExerciseDimensionsResponse> {
  return apiFetch<ExerciseDimensionsResponse>('/api/v1/admin/analytics/exercise-dimensions')
}

export function getExercisesOverTime(params: {
  from: string
  to: string
  exerciseTypes: string[]
  languages: string[]
}): Promise<ExercisesResponse> {
  const query = buildQuery({
    from: params.from,
    to: params.to,
    exercise_type: params.exerciseTypes,
    language: params.languages,
  })
  return apiFetch<ExercisesResponse>(`/api/v1/admin/analytics/exercises-over-time?${query}`)
}

export function getExercisesByHour(params: {
  from: string
  to: string
  breakdown: Breakdown
  granularity?: 'hour' | 'half_hour'
  exerciseTypes: string[]
  languages: string[]
}): Promise<ExercisesByHourResponse> {
  const query = buildQuery({
    from: params.from,
    to: params.to,
    breakdown: params.breakdown,
    granularity: params.granularity,
    exercise_type: params.exerciseTypes,
    language: params.languages,
  })
  return apiFetch<ExercisesByHourResponse>(`/api/v1/admin/analytics/exercises-by-hour?${query}`)
}

export function getGrammarLemmaDimensions(): Promise<LanguageFeatureLemmaDimensionsResponse> {
  return apiFetch<LanguageFeatureLemmaDimensionsResponse>('/api/v1/admin/analytics/grammar-lemma-dimensions')
}

export function getGrammarFeatureLemmaCounts(params: {
  language: string
  isPrimary?: boolean
  cefr?: string | string[]
  category?: string
  models?: string[]
}): Promise<LanguageFeatureLemmaCountsResponse> {
  const query = buildQuery({
    language: params.language,
    is_primary: params.isPrimary ? 'true' : undefined,
    cefr: params.cefr,
    category: params.category,
    model: params.models,
  })
  return apiFetch<LanguageFeatureLemmaCountsResponse>(`/api/v1/admin/analytics/grammar-feature-lemma-counts?${query}`)
}

export function getGrammarFeatureReadStats(params: {
  language: string
  cefr?: string | string[]
  category?: string
  models?: string[]
}): Promise<LanguageFeatureReadTotalsResponse> {
  const query = buildQuery({
    language: params.language,
    cefr: params.cefr,
    category: params.category,
    model: params.models,
  })
  return apiFetch<LanguageFeatureReadTotalsResponse>(`/api/v1/admin/analytics/grammar-feature-read-stats?${query}`)
}

export function getGrammarPairOverview(params: {
  cefr?: string[]
  nativeLanguages?: string[]
  learningLanguages?: string[]
  models?: string[]
}): Promise<GrammarPairOverviewResponse> {
  const query = buildQuery({
    cefr: params.cefr,
    native_language: params.nativeLanguages,
    learning_language: params.learningLanguages,
    model: params.models,
  })
  return apiFetch<GrammarPairOverviewResponse>(
    `/api/v1/admin/analytics/grammar-pair-overview?${query}`,
  )
}
