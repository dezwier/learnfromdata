import { apiFetch } from '../../../../lib/api'

/** One pair and level of the Course (theory cards): its catalog generation and how many cards exist. */
export type CourseCoverageRow = {
  stem: string
  native: string
  learning: string
  /** "" for a pair with users but no catalog generation yet. */
  cefr: string
  generation: number
  catalog_llm_model: string
  catalog_prompt_status?: string
  card_prompt_models?: Record<string, Record<string, number>>
  total: number
  current: number
  older: number
  missing: number
  /** The made cards by the model that made them; none from an older API. */
  card_models?: Record<string, number>
  users: number
  /** Users of the pair in this level (everyone in A1, then who reached it); absent from an older API. */
  level_users?: number
  /** The row's place in the nightly card job's order; absent from an older API. */
  order?: number
  /** Speakers of both languages: the tiebreak between pairs with as many users. An older API
   * sends none. */
  speakers?: number
}

export type CourseOverviewResponse = {
  rows: CourseCoverageRow[]
  text_model: string
  /** Language code -> name, as on the Cards tab; none from an older API. */
  language_names?: Record<string, string>
  /** Its runs make stale-prompt work again (``stale_prompts``); absent from an API before that. */
  stale_prompts?: boolean
}

export function getCourseOverview(): Promise<CourseOverviewResponse> {
  return apiFetch<CourseOverviewResponse>('/api/v1/admin/course/overview')
}
