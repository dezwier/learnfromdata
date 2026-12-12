import { apiFetch, apiUploadFile } from '../../../../lib/api'
import type { EntryKind } from './adminAnalyticsContract'

export type ConceptAdminLemmaSummary = {
  language_code: string
  language_name: string
  text: string | null
  entry_kind: string | null
}

export type ConceptAdminTopicSummary = {
  id: number
  name: string
  icon: string | null
}

export type ConceptAdminListItem = {
  id: number
  user_id: number | null
  updated_by_user_id: number | null
  term: string
  description: string | null
  cefr: string | null
  example_sentence: string | null
  word_type: string | null
  attribution: string | null
  photo_created_at: string | null
  created_at: string
  updated_at: string | null
  lemma_count: number
  lemmas: ConceptAdminLemmaSummary[]
  image_url: string | null
  topics: ConceptAdminTopicSummary[]
}

export type ConceptAdminListResponse = {
  items: ConceptAdminListItem[]
  total: number
}

export type ConceptAdminDimensionsResponse = {
  cefr_levels: string[]
  word_types: string[]
  entry_kinds: EntryKind[]
  /** The admin's text models, newest first (lemma model filter). */
  text_models?: string[]
}

export type ConceptSortColumn =
  | 'id'
  | 'user_id'
  | 'updated_by_user_id'
  | 'term'
  | 'description'
  | 'cefr'
  | 'example_sentence'
  | 'word_type'
  | 'attribution'
  | 'photo_created_at'
  | 'created_at'
  | 'updated_at'
  | 'lemma_count'

export type ConceptSortDir = 'asc' | 'desc'

export type ConceptListParams = {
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
  /** has:<model> / lacks:<model>, all on one lemma of the card (in the language filter's languages). */
  lemmaModels?: string[]
  sortBy: ConceptSortColumn
  sortDir: ConceptSortDir
  skip: number
  limit: number
}

function appendListParams(q: URLSearchParams, params: ConceptListParams) {
  q.set('from', params.from)
  q.set('to', params.to)
  q.set('sort_by', params.sortBy)
  q.set('sort_dir', params.sortDir)
  q.set('skip', String(params.skip))
  q.set('limit', String(params.limit))
  for (const kind of params.entryKinds) {
    q.append('entry_kind', kind)
  }
  for (const level of params.cefrLevels) {
    q.append('cefr', level)
  }
  for (const wt of params.wordTypes) {
    q.append('word_type', wt)
  }
  for (const lang of params.languages) {
    q.append('language', lang)
  }
  const uid = params.userId.trim()
  if (uid !== '') {
    q.set('user_id', uid)
  }
  const term = params.termContains.trim()
  if (term !== '') {
    q.set('term_contains', term)
  }
  const desc = params.descriptionContains.trim()
  if (desc !== '') {
    q.set('description_contains', desc)
  }
  for (const topicId of params.topicIds) {
    q.append('topic_id', String(topicId))
  }
  for (const flag of params.hasImage) {
    q.append('has_image', String(flag))
  }
  for (const visibility of params.topicVisibility) {
    q.append('topic_visibility', visibility)
  }
  for (const m of params.lemmaModels ?? []) {
    q.append('lemma_model', m)
  }
}

export function getConceptAdminDimensions(): Promise<ConceptAdminDimensionsResponse> {
  return apiFetch<ConceptAdminDimensionsResponse>('/api/v1/admin/concepts/dimensions')
}

export function listConceptsAdmin(params: ConceptListParams): Promise<ConceptAdminListResponse> {
  const q = new URLSearchParams()
  appendListParams(q, params)
  return apiFetch<ConceptAdminListResponse>(`/api/v1/admin/concepts?${q.toString()}`)
}

export type ConceptAdminUpdateRequest = {
  term: string
  description: string | null
  example_sentence: string | null
  cefr: string | null
  word_type: string | null
  attribution: string | null
  topic_ids?: number[]
}

export type ConceptAdminUpdateResponse = {
  id: number
  term: string
  description: string | null
  example_sentence: string | null
  cefr: string | null
  word_type: string | null
  attribution: string | null
  topics: ConceptAdminTopicSummary[]
  lemmas_regenerated: boolean
  languages_regenerated: number
}

export type ConceptAdminTopicListResponse = {
  items: ConceptAdminTopicSummary[]
}

export function getConceptAdminTopics(): Promise<ConceptAdminTopicListResponse> {
  return apiFetch<ConceptAdminTopicListResponse>('/api/v1/admin/topics')
}

export function updateConceptAdmin(
  conceptId: number,
  body: ConceptAdminUpdateRequest,
): Promise<ConceptAdminUpdateResponse> {
  return apiFetch<ConceptAdminUpdateResponse>(`/api/v1/admin/concepts/${conceptId}`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  })
}

export async function deleteConcept(conceptId: number): Promise<void> {
  await apiFetch<void>(`/api/v1/concepts/${conceptId}`, { method: 'DELETE' })
}

export type ConceptAdminRegenerateImageResponse = {
  id: number
  image_url: string | null
}

export function regenerateConceptImageAdmin(
  conceptId: number,
): Promise<ConceptAdminRegenerateImageResponse> {
  return apiFetch<ConceptAdminRegenerateImageResponse>(
    `/api/v1/admin/concepts/${conceptId}/regenerate-image`,
    { method: 'POST' },
  )
}

/** Same endpoint and processing as the mobile app (`POST /concept-image/upload/{id}`). */
export async function uploadConceptImageAdmin(conceptId: number, file: File): Promise<Blob> {
  return apiUploadFile(`/api/v1/concept-image/upload/${conceptId}`, 'file', file)
}
