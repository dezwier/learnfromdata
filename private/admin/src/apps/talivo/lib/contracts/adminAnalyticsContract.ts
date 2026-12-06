import { apiFetch } from '../../../../lib/api'

export type AnalyticsScope = 'card' | 'lemma'
export type EntryKind = 'word' | 'phrase' | 'sentence'

export type ConceptsOverTimeResponse = { buckets: { date: string; count: number }[] }
export type EntryKindRow = { entry_kind: string; count: number }
export type EntryKindDistributionResponse = { rows: EntryKindRow[] }
export type LangRow = { language_code: string; language_name: string; count: number }
export type LemmasByLanguageResponse = { rows: LangRow[] }

function buildQuery(params: {
  from: string
  to: string
  scope: AnalyticsScope
  entryKinds?: EntryKind[]
}): string {
  const query = new URLSearchParams({
    from: params.from,
    to: params.to,
    scope: params.scope,
  })
  for (const kind of params.entryKinds ?? []) {
    query.append('entry_kind', kind)
  }
  return query.toString()
}

export function getConceptsOverTime(params: {
  from: string
  to: string
  scope: AnalyticsScope
  entryKinds: EntryKind[]
}): Promise<ConceptsOverTimeResponse> {
  return apiFetch<ConceptsOverTimeResponse>(
    `/api/v1/admin/analytics/concepts-over-time?${buildQuery(params)}`,
  )
}

export function getEntryKindDistribution(params: {
  from: string
  to: string
  scope: AnalyticsScope
  entryKinds: EntryKind[]
}): Promise<EntryKindDistributionResponse> {
  return apiFetch<EntryKindDistributionResponse>(
    `/api/v1/admin/analytics/entry-kind-distribution?${buildQuery(params)}`,
  )
}

export function getLemmasByLanguage(params: { scope: AnalyticsScope }): Promise<LemmasByLanguageResponse> {
  const query = new URLSearchParams({ scope: params.scope }).toString()
  return apiFetch<LemmasByLanguageResponse>(`/api/v1/admin/analytics/lemmas-by-language?${query}`)
}
