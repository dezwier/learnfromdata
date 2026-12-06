import { apiFetch } from '../../../../lib/api'
import type { EntryKind } from './adminAnalyticsContract'

export type AdminCronJobType =
  | 'image_prefill'
  | 'lemma_prefill'
  | 'grammar_breakdown_prefill'

export type AdminCronRunStatus =
  | 'pending'
  | 'running'
  | 'completed'
  | 'failed'
  | 'cancelled'

export type AdminCronRunFilters = {
  from: string
  to: string
  entryKinds: EntryKind[]
  cefrLevels: string[]
  wordTypes: string[]
  languages: string[]
  userId: string
  termContains: string
  descriptionContains: string
  topicIds: number[]
  hasImage: number[]
  topicVisibility: string[]
}

export type AdminCronRunResponse = {
  id: string
  job_type: AdminCronJobType
  status: AdminCronRunStatus
  max_items: number
  matched_concept_count: number
  admin_user_id: number
  exit_code: number | null
  stats: Record<string, unknown> | null
  cancel_requested: boolean
  started_at: string
  finished_at: string | null
}

export type AdminCronRunLogsResponse = {
  lines: string[]
  cursor: number
  status: AdminCronRunStatus
  done: boolean
}

function buildCronFilterBody(filters: AdminCronRunFilters) {
  const body: Record<string, unknown> = {
    from: filters.from,
    to: filters.to,
  }
  if (filters.entryKinds.length > 0) {
    body.entry_kind = filters.entryKinds
  }
  if (filters.cefrLevels.length > 0) {
    body.cefr = filters.cefrLevels
  }
  if (filters.wordTypes.length > 0) {
    body.word_type = filters.wordTypes
  }
  if (filters.languages.length > 0) {
    body.language = filters.languages
  }
  const uid = filters.userId.trim()
  if (uid !== '') {
    body.user_id = Number(uid)
  }
  const term = filters.termContains.trim()
  if (term !== '') {
    body.term_contains = term
  }
  const desc = filters.descriptionContains.trim()
  if (desc !== '') {
    body.description_contains = desc
  }
  if (filters.topicIds.length > 0) {
    body.topic_id = filters.topicIds
  }
  if (filters.hasImage.length > 0) {
    body.has_image = filters.hasImage
  }
  if (filters.topicVisibility.length > 0) {
    body.topic_visibility = filters.topicVisibility
  }
  return body
}

export function startCronRun(args: {
  jobType: AdminCronJobType
  maxItems: number
  filters: AdminCronRunFilters
  prefillLanguages?: string[]
}): Promise<AdminCronRunResponse> {
  const body: Record<string, unknown> = {
    job_type: args.jobType,
    max_items: args.maxItems,
    ...buildCronFilterBody(args.filters),
  }
  if (args.prefillLanguages != null && args.prefillLanguages.length > 0) {
    body.prefill_languages = args.prefillLanguages
  }
  return apiFetch<AdminCronRunResponse>('/api/v1/admin/cron-runs', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export function getCronRun(runId: string): Promise<AdminCronRunResponse> {
  return apiFetch<AdminCronRunResponse>(`/api/v1/admin/cron-runs/${runId}`)
}

export function getCronRunLogs(
  runId: string,
  cursor: number,
): Promise<AdminCronRunLogsResponse> {
  const q = new URLSearchParams({ cursor: String(cursor) })
  return apiFetch<AdminCronRunLogsResponse>(
    `/api/v1/admin/cron-runs/${runId}/logs?${q.toString()}`,
  )
}

export function cancelCronRun(runId: string): Promise<AdminCronRunResponse> {
  return apiFetch<AdminCronRunResponse>(`/api/v1/admin/cron-runs/${runId}/cancel`, {
    method: 'POST',
  })
}

export function listCronRuns(limit = 10): Promise<{ items: AdminCronRunResponse[] }> {
  const q = new URLSearchParams({ limit: String(limit) })
  return apiFetch<{ items: AdminCronRunResponse[] }>(`/api/v1/admin/cron-runs?${q.toString()}`)
}
