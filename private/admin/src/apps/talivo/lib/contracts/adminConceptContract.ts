import { apiFetch, apiUploadFile } from '../../../../lib/api'
export type ConceptAdminTopicSummary = {
  id: number
  name: string
  icon: string | null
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
