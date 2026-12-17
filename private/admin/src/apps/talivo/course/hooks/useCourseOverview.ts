import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ApiError } from '../../../../lib/api'
import { adminQueryKeys } from '../../lib/adminQueryKeys'
import { getCourseOverview, type CourseCoverageRow } from '../../lib/contracts/adminCourseContract'

const CEFR_ORDER = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']

/** A pair's catalog: made by the current text model, by another, or not made yet. */
export type CatalogState = 'current' | 'older' | 'missing'

/** One language pair: its latest catalog, and its cards summed over the levels shown. */
export type CourseTableRow = {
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
  images: number
  users: number
  /** A pair with users but no catalog generation yet: not generation 0. */
  noCatalog: boolean
}

/** The overview's pair+level rows as one row per pair, the cards of the given levels (none: all)
 * summed; the most users first, then the pair. */
export function toCourseTableRows(
  rows: CourseCoverageRow[],
  cefr: string[] = [],
  textModel?: string,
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
        catalog: noCatalog ? 'missing' : r.catalog_llm_model && r.catalog_llm_model === textModel ? 'current' : 'older',
        total: 0,
        current: 0,
        older: 0,
        missing: 0,
        images: 0,
        users: r.users,
        noCatalog,
      } satisfies CourseTableRow)
    if (!noCatalog && (!cefr.length || cefr.includes(r.cefr))) {
      row.total += r.total
      row.current += r.current
      row.older += r.older
      row.missing += r.missing
      row.images += r.images
    }
    pairs.set(r.stem, row)
  }
  return [...pairs.values()].sort((a, b) => b.users - a.users || a.stem.localeCompare(b.stem))
}

export type RunCounts = { catalogs: number; cards: number; images: number }

/**
 * What the three runs would make: pairs with users only (as the server's runs do), whatever the
 * table's checkbox says. A catalog is made for a pair with none or one by another model (the CEFR
 * filter does not apply: a catalog has every level); an image needs a card with content (current
 * or older), a missing card cannot get one yet.
 */
export function runCounts(all: CourseTableRow[], f: { natives: string[]; learning: string[] }): RunCounts {
  const pairs = all.filter(
    (r) =>
      r.users > 0 &&
      (!f.natives.length || f.natives.includes(r.native)) &&
      (!f.learning.length || f.learning.includes(r.learning)),
  )
  return {
    catalogs: pairs.filter((r) => r.catalog !== 'current').length,
    cards: pairs.reduce((n, r) => n + r.missing + r.older, 0),
    images: pairs.reduce((n, r) => n + Math.max(0, r.current + r.older - r.images), 0),
  }
}

/** The API answers 404 until the backend with the Course routes is promoted. */
export const isNotOnApi = (err: unknown) => err instanceof ApiError && err.status === 404

export function useCourseOverview() {
  const [natives, setNatives] = useState<string[]>([])
  const [learning, setLearning] = useState<string[]>([])
  const [cefr, setCefr] = useState<string[]>([])
  const [usersOnly, setUsersOnly] = useState(true)

  const query = useQuery({
    queryKey: adminQueryKeys.courseOverview(),
    queryFn: getCourseOverview,
    retry: (count, err) => !isNotOnApi(err) && count < 2,
  })

  const textModel = query.data?.text_model
  const all = useMemo(
    () => toCourseTableRows(query.data?.rows ?? [], cefr, textModel),
    [query.data, cefr, textModel],
  )
  // The CEFR filter narrows a row's cards, not the rows: a pair without a catalog stays.
  const rows = useMemo(
    () =>
      all.filter(
        (r) =>
          (!usersOnly || r.users > 0) &&
          (!natives.length || natives.includes(r.native)) &&
          (!learning.length || learning.includes(r.learning)),
      ),
    [all, usersOnly, natives, learning],
  )
  const levels = useMemo(() => new Set((query.data?.rows ?? []).map((r) => r.cefr)), [query.data])
  const distinct = (pick: (r: CourseTableRow) => string) =>
    [...new Set(all.map(pick).filter(Boolean))].sort()

  return {
    query,
    notOnApi: isNotOnApi(query.error),
    error: query.isError && !isNotOnApi(query.error) ? query.error : null,
    rows,
    counts: runCounts(all, { natives, learning }),
    textModel,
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
  }
}

export type CourseOverviewState = ReturnType<typeof useCourseOverview>
