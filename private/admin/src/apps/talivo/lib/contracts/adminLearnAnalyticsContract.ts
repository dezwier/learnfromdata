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
