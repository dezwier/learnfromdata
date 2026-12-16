import { apiFetch } from '../../../../lib/api'

/** The Cards tab: concepts, lemmas and cards under one filter set (Talivo `admin_cards.py`). */

export type CardsLevel = 'concepts' | 'lemmas' | 'cards'
export type EntryKind = 'word' | 'sentence'

export type CardsFilters = {
  topicIds: number[]
  cefr: string[]
  wordTypes: string[]
  term: string
  /** Lemma languages; empty = every enabled language. */
  languages: string[]
  /** Card explanation languages; empty = every enabled language. */
  natives: string[]
  entryKinds: EntryKind[]
  /** Only languages some user has as native or learning language. */
  userLanguages: boolean
  /** Lemma and card levels: '' everything, a text model only its work, 'missing' only what no
   * model made yet. Generating always uses the newest model. */
  model: string
  /** Concept level, the same for images. */
  imageModel: string
}

export type CardsTopic = { id: number; name: string; icon: string | null; visibility: string; count: number }

export type CardsDimensions = {
  topics: CardsTopic[]
  cefr_levels: string[]
  word_types: string[]
  languages: { code: string; name: string; enabled: boolean }[]
  text_model: string
  image_model: string
  text_models: string[]
  image_models: string[]
}


/** A stacked chart row: its key and a count per state. */
export type StackRow = { key: string; name?: string } & Partial<Record<string, number | string>>

export type ConceptStats = {
  total: number
  image: { current: number; older: number; none: number }
  image_model: string
  by_cefr: StackRow[]
  by_word_type: StackRow[]
  by_topic: StackRow[]
  /** How many the level's generate button makes under the filters, with the newest model. */
  candidates: number
}

export type LemmaStats = {
  total: number
  states: { current: number; older: number; human: number; missing: number }
  text_model: string
  /** to_make: what that language's generate button makes. */
  by_language: (StackRow & {
    audio: number
    users_native: number
    users_learning: number
    /** Rough count of people who speak the language (0: ancient or invented); absent from an API
     * from before it had them. */
    speakers?: number
    to_make: number
  })[]
  by_entry_kind: { key: string; count: number }[]
  by_model: { key: string; count: number }[]
  /** How many the level's generate button makes under the filters, with the newest model. */
  candidates: number
}

export type CardPair = {
  language: string
  native: string
  total: number
  current: number
  older: number
  missing: number
  /** Users with this native (explanation) and learning (lemma) language. */
  users: number
  /** What this pair's generate button makes. */
  to_make: number
}

export type CardStats = {
  total: number
  states: { current: number; older: number; missing: number }
  text_model: string
  pairs: CardPair[]
  language_names: Record<string, string>
  by_model: { key: string; count: number }[]
  /** How many the level's generate button makes under the filters, with the newest model. */
  candidates: number
}

export type CardsTopicRef = { id: number; name: string; icon: string | null }

export type ConceptRow = {
  id: number
  term: string
  description: string | null
  example_sentence: string | null
  cefr: string | null
  word_type: string | null
  attribution: string | null
  user_id: number | null
  created_at: string
  topics: CardsTopicRef[]
  /** Its number in its (lowest) pack; null outside the packs. */
  pack_position: number | null
  image_url: string | null
  image_models: string[]
  image_state: 'current' | 'older' | 'none'
  lemma_count: number
  lemma_languages: string[]
}

export type LemmaRow = {
  id: number
  concept_id: number
  concept_term: string
  language: string
  text: string | null
  ipa: string | null
  description: string | null
  entry_kind: string
  models: string[]
  state: 'current' | 'older' | 'human'
  has_audio: boolean
  breakdown_count: number
  updated_at: string
}

export type CardRow = {
  lemma_id: number
  concept_id: number
  concept_term: string
  language: string
  native: string
  text: string | null
  entry_kind: string
  models: string[]
  state: 'current' | 'older' | 'missing'
  created_at: string | null
}

export type Page<T> = { items: T[]; total: number }

export type RowsQuery = {
  sortBy: string
  sortDir: 'asc' | 'desc'
  skip: number
  limit: number
  state?: string
}

export function filtersQuery(f: CardsFilters): URLSearchParams {
  const q = new URLSearchParams()
  for (const id of f.topicIds) q.append('topic_id', String(id))
  for (const c of f.cefr) q.append('cefr', c)
  for (const w of f.wordTypes) q.append('word_type', w)
  if (f.term.trim()) q.set('term', f.term.trim())
  for (const l of f.languages) q.append('language', l)
  for (const n of f.natives) q.append('native', n)
  for (const k of f.entryKinds) q.append('entry_kind', k)
  if (f.userLanguages) q.set('user_languages', 'true')
  if (f.model) q.set('model', f.model)
  if (f.imageModel) q.set('image_model', f.imageModel)
  return q
}

export function getCardsDimensions(): Promise<CardsDimensions> {
  return apiFetch<CardsDimensions>('/api/v1/admin/cards/dimensions')
}

export function getLevelStats<T>(level: CardsLevel, f: CardsFilters): Promise<T> {
  return apiFetch<T>(`/api/v1/admin/cards/${level}/stats?${filtersQuery(f).toString()}`)
}

export function getLevelRows<T>(level: CardsLevel, f: CardsFilters, rows: RowsQuery): Promise<Page<T>> {
  const q = filtersQuery(f)
  q.set('sort_by', rows.sortBy)
  q.set('sort_dir', rows.sortDir)
  q.set('skip', String(rows.skip))
  q.set('limit', String(rows.limit))
  if (rows.state) q.set('state', rows.state)
  return apiFetch<Page<T>>(`/api/v1/admin/cards/${level}/rows?${q.toString()}`)
}

// --- Generate buttons: admin prefill runs ---------------------------------------------------

export type RunJobType =
  | 'image_prefill'
  | 'lemma_prefill'
  | 'grammar_breakdown_prefill'
  | 'course_catalog'
  | 'theory_cards'
  | 'theory_images'
export type RunStatus = 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'

export type Run = {
  id: string
  job_type: RunJobType
  status: RunStatus
  max_items: number
  candidate_count: number
  total: number
  done: number
  failed: number
  filters: Record<string, unknown>
  /** A Course row's Remake (theory_cards); absent from an API older than it. */
  overwrite?: boolean
  admin_user_id: number
  exit_code: number | null
  error: string | null
  cancel_requested: boolean
  started_at: string
  finished_at: string | null
}

export type RunLogs = { lines: string[]; cursor: number; status: RunStatus; done: boolean }

function filtersBody(f: CardsFilters) {
  return {
    topic_ids: f.topicIds,
    cefr: f.cefr,
    word_types: f.wordTypes,
    term: f.term.trim(),
    languages: f.languages,
    natives: f.natives,
    entry_kinds: f.entryKinds,
    user_languages: f.userLanguages,
    model: f.model,
    image_model: f.imageModel,
  }
}

export type StartRunArgs = {
  jobType: RunJobType
  maxItems: number
  filters: CardsFilters
  /** theory_cards only (a Course row's Remake): also remake the cards the current model made. */
  overwrite?: boolean
}

/** The run request; `overwrite` only when set (the API rejects it for other jobs). */
export function startRunBody(args: StartRunArgs) {
  return {
    job_type: args.jobType,
    max_items: args.maxItems,
    filters: filtersBody(args.filters),
    ...(args.overwrite ? { overwrite: true } : {}),
  }
}

export function startRun(args: StartRunArgs): Promise<Run> {
  return apiFetch<Run>('/api/v1/admin/cron-runs', {
    method: 'POST',
    body: JSON.stringify(startRunBody(args)),
  })
}

export const NO_REMAKE_ON_API = "This API can't remake yet: promote the backend first"

/**
 * startRun, but a remake (overwrite) that an API older than it ran as a plain card run (it drops
 * the unknown field, so the run comes back without `overwrite: true`) is cancelled at once and
 * fails with NO_REMAKE_ON_API.
 */
export async function startRunChecked(
  args: StartRunArgs,
  api: { start: typeof startRun; cancel: typeof cancelRun } = { start: startRun, cancel: cancelRun },
): Promise<Run> {
  const run = await api.start(args)
  if (args.overwrite && run.overwrite !== true) {
    await api.cancel(run.id).catch(() => undefined)
    throw new Error(NO_REMAKE_ON_API)
  }
  return run
}

export function getRun(runId: string): Promise<Run> {
  return apiFetch<Run>(`/api/v1/admin/cron-runs/${runId}`)
}

export function getRunLogs(runId: string, cursor: number): Promise<RunLogs> {
  return apiFetch<RunLogs>(`/api/v1/admin/cron-runs/${runId}/logs?cursor=${cursor}`)
}

export function cancelRun(runId: string): Promise<Run> {
  return apiFetch<Run>(`/api/v1/admin/cron-runs/${runId}/cancel`, { method: 'POST' })
}

export function listRuns(limit = 20): Promise<{ items: Run[] }> {
  return apiFetch<{ items: Run[] }>(`/api/v1/admin/cron-runs?limit=${limit}`)
}
