import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ApiError } from '../../../../lib/api'
import { adminQueryKeys } from '../../lib/adminQueryKeys'
import type { PromptStatus } from '../../lib/contracts/adminCardsContract'
import { getCourseOverview, type CourseCoverageRow } from '../../lib/contracts/adminCourseContract'

const CEFR_ORDER = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']

/** Cards in every CEFR level of a catalog: each level is a pack of exactly this many. */
export const LEVEL_SIZE = 100

/** A pair's catalog: made by the current text model, by another, or not made yet. */
export type CatalogState = 'current' | 'older' | 'missing'

/** One language pair: its latest catalog, and its cards summed over the levels shown. */
export type CourseTableRow = {
  promptStatus?: PromptStatus
  key: string
  stem: string
  native: string
  learning: string
  /** The levels the counts cover: the CEFR filter (empty: all). */
  cefr: string[]
  generation: number
  model: string
  catalog: CatalogState
  total: number
  current: number
  older: number
  missing: number
  users: number
  /** Speakers of both languages (0 from an older API): the tiebreak on users. */
  speakers: number
  /** The made cards of the levels shown by how fresh their instructions are (current, outdated,
   * untracked); under a prompt filter only that one. */
  prompts: Record<string, number>
  /** The made cards of the levels shown by the model that made them. */
  cardModels: Record<string, number>
  /** The catalog is in the model filter (always without one): its run may make it anew. */
  catalogMatches: boolean
  /** A pair with users but no catalog generation yet: not generation 0. */
  noCatalog: boolean
  /** Cards per CEFR level of the latest catalog (every level, whatever the filters). */
  levelTotals: Record<string, number>
  /** The latest catalog is not exactly ``LEVEL_SIZE`` in every level: its run makes a new one. */
  short: boolean
  /** How fresh the catalog's prompt is, the worst of its levels ('' without a catalog, or from an
   * older API). */
  catalogPrompt: PromptStatus
  /** The catalog's prompt is not the latest (outdated or untracked), where the API's runs make such
   * work again: its run makes a new one. */
  catalogStale: boolean
  /** The selected model's cards of the levels shown whose prompt is not the latest, where the
   * API's runs make such work again: the cards run makes them again. */
  stale: number
}

/** The model filter's value for what no model made yet (as the Cards tab's). */
export const MISSING_MODEL = 'missing'

/** The overview's pair+level rows as one row per pair, the cards of the given levels (none: all)
 * summed; the most users first, then the most speakers of both languages, then the pair (the
 * order the runs make them in). ``model`` (the model filter, as the Cards tab's) keeps only that
 * model's cards (``MISSING_MODEL``: the missing ones) in the counts. ``stalePrompts`` (the API's
 * runs take the flag): a catalog and the selected model's cards whose prompt is not the latest
 * count as to make. ``usersOnly`` (the table's check) counts only the levels some user of the
 * pair is in (``level_users``: everyone in A1, then who reached a level; absent from an older API). */
export function toCourseTableRows(
  rows: CourseCoverageRow[],
  cefr: string[] = [],
  textModel?: string,
  model = '',
  catalogModel = textModel,
  promptStatus: PromptStatus = '',
  stalePrompts = false,
  usersOnly = false,
): CourseTableRow[] {
  const pairs = new Map<string, CourseTableRow>()
  for (const r of rows) {
    const noCatalog = r.cefr === '' && r.generation === 0
    const row =
      pairs.get(r.stem) ??
      ({
        key: r.stem,
        stem: r.stem,
        native: r.native,
        learning: r.learning,
        cefr,
        generation: r.generation,
        model: r.catalog_llm_model,
        catalog: noCatalog ? 'missing' : r.catalog_llm_model && r.catalog_llm_model === catalogModel ? 'current' : 'older',
        total: 0,
        current: 0,
        older: 0,
        missing: 0,
        users: r.users,
        speakers: r.speakers ?? 0,
        cardModels: {},
        prompts: {},
        promptStatus,
        catalogMatches: !promptStatus,
        noCatalog,
        levelTotals: {},
        short: false,
        catalogPrompt: '',
        catalogStale: false,
        stale: 0,
      } satisfies CourseTableRow)
    if (promptStatus && r.catalog_prompt_status === promptStatus) row.catalogMatches = true
    if (!noCatalog) row.levelTotals[r.cefr] = (row.levelTotals[r.cefr] ?? 0) + r.total
    if (!noCatalog && r.catalog_prompt_status) {
      row.catalogPrompt = worstPrompt(row.catalogPrompt, r.catalog_prompt_status as PromptStatus)
    }
    row.users = Math.max(row.users, r.level_users ?? 0)
    // "With users" is per pair and level: a level no user of the pair is in is left out.
    const inLevel = !usersOnly || r.level_users == null || r.level_users > 0
    if (!noCatalog && inLevel && (!cefr.length || cefr.includes(r.cefr))) {
      const models = promptStatus ? r.card_prompt_models?.[promptStatus] ?? {} : r.card_models
      const made = promptStatus ? Object.values(models ?? {}).reduce((a, b) => a + b, 0) : r.current + r.older
      const current = textModel && models ? models[textModel] ?? 0 : promptStatus ? 0 : r.current
      row.total += promptStatus ? made : r.total
      row.current += current
      row.older += made - current
      if (!promptStatus) row.missing += r.missing
      for (const [m, n] of Object.entries(models ?? {})) row.cardModels[m] = (row.cardModels[m] ?? 0) + n
      for (const [status, writers] of Object.entries(r.card_prompt_models ?? {})) {
        if (promptStatus && status !== promptStatus) continue
        for (const [m, n] of Object.entries(writers)) if (!model || m === model) row.prompts[status] = (row.prompts[status] ?? 0) + n
        if (stalePrompts && !promptStatus && status !== 'current' && textModel) row.stale += writers[textModel] ?? 0
      }
    }
    pairs.set(r.stem, row)
  }
  for (const row of pairs.values()) {
    row.short = !row.noCatalog && !fitsLevels(row.levelTotals)
    row.catalogStale = stalePrompts && !promptStatus && !!row.catalogPrompt && row.catalogPrompt !== 'current'
  }
  if (model) for (const row of pairs.values()) narrowToModel(row, model, textModel)
  return [...pairs.values()].filter((r) => !promptStatus || r.catalogMatches || r.total > 0).sort(
    (a, b) => b.users - a.users || b.speakers - a.speakers || a.stem.localeCompare(b.stem),
  )
}

const PROMPT_WORST: PromptStatus[] = ['current', 'untracked', 'outdated']

/** The less fresh of two prompt statuses ('' is none yet). */
function worstPrompt(a: PromptStatus, b: PromptStatus): PromptStatus {
  return PROMPT_WORST.indexOf(b) > PROMPT_WORST.indexOf(a) ? b : a
}

/** Exactly ``LEVEL_SIZE`` cards in each of A1-C2, and none elsewhere. */
export function fitsLevels(totals: Record<string, number>): boolean {
  const levels = Object.keys(totals)
  return (
    levels.every((l) => CEFR_ORDER.includes(l)) && CEFR_ORDER.every((l) => (totals[l] ?? 0) === LEVEL_SIZE)
  )
}

/** A pair's catalog run: none yet, another model's (a new generation), not exactly
 * ``LEVEL_SIZE`` per level (a new generation, from scratch), or not made with the latest prompt
 * (a new generation, its learners staying on theirs); only in the model filter. */
export const needsCatalogRun = (r: CourseTableRow) =>
  (!!r.promptStatus || r.catalog !== 'current' || r.short || r.catalogStale) && r.catalogMatches

/** The catalog's only fault is its prompt: its run keeps the old generation for its learners. */
export const catalogOnlyStale = (r: CourseTableRow) => r.catalogStale && r.catalog === 'current' && !r.short

/** A row's cards run: the missing ones, another model's, and the selected model's whose prompt is
 * not the latest. */
export const cardsToRun = (r: CourseTableRow) => (r.promptStatus ? r.total : r.missing + r.older + r.stale)

/** The row's counts as the model filter sees them: only that model's cards (the newest model's
 * current, another's older), or only the missing ones; its catalog only if that model made it. */
function narrowToModel(row: CourseTableRow, model: string, textModel: string | undefined) {
  if (model === MISSING_MODEL) {
    row.cardModels = {}
    Object.assign(row, { current: 0, older: 0, stale: 0, total: row.missing, catalogMatches: !row.promptStatus && row.noCatalog })
    return
  }
  const n = row.cardModels[model] ?? 0
  row.cardModels = n ? { [model]: n } : {}
  const newest = model === textModel
  Object.assign(row, {
    current: newest ? n : 0,
    older: newest ? 0 : n,
    missing: 0,
    stale: newest ? row.stale : 0,
    total: n,
    catalogMatches: row.catalogMatches && !row.noCatalog && row.model === model,
  })
}

/** A row the model filter leaves: its catalog or some of its cards are that model's. */
export const inModel = (r: CourseTableRow, model: string) => !model || r.catalogMatches || r.total > 0

export type RunCounts = { catalogs: number; cards: number }

/**
 * What the two runs would make: with ``usersOnly`` (the table's check, on by default, as the
 * scheduled jobs always are) pairs some user has, else every pair. A catalog is made for a pair
 * with none or one by another model, and made again when it is not 100 per level or not made with
 * the latest prompt (the CEFR filter does not apply: a catalog has every level).
 */
export function runCounts(
  all: CourseTableRow[],
  f: { natives: string[]; learning: string[]; usersOnly?: boolean },
): RunCounts {
  const pairs = all.filter(
    (r) =>
      (f.usersOnly === false || r.users > 0) &&
      (!f.natives.length || f.natives.includes(r.native)) &&
      (!f.learning.length || f.learning.includes(r.learning)),
  )
  return {
    catalogs: pairs.filter(needsCatalogRun).length,
    cards: pairs.reduce((n, r) => n + cardsToRun(r), 0),
  }
}

/** A pair by its languages' full names, as on the Cards tab ("English (British) → Italian"); a
 * code where the name is unknown. */
export function pairName(r: Pick<CourseTableRow, 'native' | 'learning'>, names: Record<string, string>): string {
  return `${names[r.native] ?? r.native} → ${names[r.learning] ?? r.learning}`
}

/** The API answers 404 until the backend with the Course routes is promoted. */
export const isNotOnApi = (err: unknown) => err instanceof ApiError && err.status === 404

export function useCourseOverview(catalogChoice?: string, cardChoice?: string) {
  const [natives, setNatives] = useState<string[]>([])
  const [learning, setLearning] = useState<string[]>([])
  const [cefr, setCefr] = useState<string[]>([])
  const [usersOnly, setUsersOnly] = useState(true)
  const [model, setModel] = useState('')
  const [promptStatus, setPromptStatus] = useState<PromptStatus>('')

  const query = useQuery({
    queryKey: adminQueryKeys.courseOverview(),
    queryFn: getCourseOverview,
    retry: (count, err) => !isNotOnApi(err) && count < 2,
  })

  const textModel = cardChoice || query.data?.text_model
  const catalogModel = catalogChoice || query.data?.text_model
  const all = useMemo(
    () =>
      toCourseTableRows(
        query.data?.rows ?? [], cefr, textModel, model, catalogModel, promptStatus, query.data?.stale_prompts === true,
        usersOnly,
      ),
    [query.data, cefr, textModel, model, catalogModel, promptStatus, usersOnly],
  )
  // The CEFR filter narrows a row's cards, not the rows: a pair without a catalog stays.
  const rows = useMemo(
    () =>
      all.filter(
        (r) =>
          (!usersOnly || r.users > 0) &&
          inModel(r, model) &&
          (!natives.length || natives.includes(r.native)) &&
          (!learning.length || learning.includes(r.learning)),
      ),
    [all, usersOnly, model, natives, learning],
  )
  // Every model that made a catalog or a card, for the model filter.
  const modelOptions = useMemo(() => {
    const seen = new Set<string>()
    for (const r of query.data?.rows ?? []) {
      if (r.catalog_llm_model) seen.add(r.catalog_llm_model)
      for (const m of Object.keys(r.card_models ?? {})) seen.add(m)
    }
    return [...seen].sort()
  }, [query.data])
  const levels = useMemo(() => new Set((query.data?.rows ?? []).map((r) => r.cefr)), [query.data])
  const distinct = (pick: (r: CourseTableRow) => string) =>
    [...new Set(all.map(pick).filter(Boolean))].sort()

  return {
    query,
    notOnApi: isNotOnApi(query.error),
    error: query.isError && !isNotOnApi(query.error) ? query.error : null,
    rows,
    counts: runCounts(all.filter((r) => inModel(r, model)), { natives, learning, usersOnly }),
    textModel,
    catalogModel,
    names: query.data?.language_names ?? {},
    nativeOptions: distinct((r) => r.native),
    learningOptions: distinct((r) => r.learning),
    cefrOptions: CEFR_ORDER.filter((c) => levels.has(c)),
    natives,
    setNatives,
    learning,
    setLearning,
    cefr,
    setCefr,
    usersOnly,
    setUsersOnly,
    model,
    setModel,
    promptStatus,
    setPromptStatus,
    modelOptions,
  }
}

export type CourseOverviewState = ReturnType<typeof useCourseOverview>
