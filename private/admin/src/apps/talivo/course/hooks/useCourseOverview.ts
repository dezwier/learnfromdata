import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ApiError } from '../../../../lib/api'
import { adminQueryKeys } from '../../lib/adminQueryKeys'
import { getCourseOverview, type CourseCoverageRow } from '../../lib/contracts/adminCourseContract'

const CEFR_ORDER = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']
const cefrRank = (c: string) => {
  const i = CEFR_ORDER.indexOf(c.toUpperCase())
  return i >= 0 ? i : 100
}

export type CourseTableRow = {
  key: string
  stem: string
  native: string
  learning: string
  cefr: string
  generation: number
  model: string
  total: number
  current: number
  older: number
  missing: number
  images: number
  users: number
  /** A pair with users but no catalog generation yet: not generation 0. */
  noCatalog: boolean
}

/** The overview rows as table rows: level first, then the busiest, then the pair. */
export function toCourseTableRows(rows: CourseCoverageRow[]): CourseTableRow[] {
  return rows
    .map((r) => ({
      key: `${r.stem}:${r.cefr}`,
      stem: r.stem,
      native: r.native,
      learning: r.learning,
      cefr: r.cefr,
      generation: r.generation,
      model: r.catalog_llm_model,
      total: r.total,
      current: r.current,
      older: r.older,
      missing: r.missing,
      images: r.images,
      users: r.users,
      noCatalog: r.cefr === '' && r.generation === 0,
    }))
    .sort(
      (a, b) =>
        cefrRank(a.cefr) - cefrRank(b.cefr) || b.users - a.users || a.stem.localeCompare(b.stem),
    )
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

  const all = useMemo(() => toCourseTableRows(query.data?.rows ?? []), [query.data])
  const rows = useMemo(
    () =>
      all.filter(
        (r) =>
          (!usersOnly || r.users > 0) &&
          (!natives.length || natives.includes(r.native)) &&
          (!learning.length || learning.includes(r.learning)) &&
          (!cefr.length || (r.cefr !== '' && cefr.includes(r.cefr))),
      ),
    [all, usersOnly, natives, learning, cefr],
  )
  const distinct = (pick: (r: CourseTableRow) => string) =>
    [...new Set(all.map(pick).filter(Boolean))].sort()

  return {
    query,
    notOnApi: isNotOnApi(query.error),
    error: query.isError && !isNotOnApi(query.error) ? query.error : null,
    rows,
    textModel: query.data?.text_model,
    nativeOptions: distinct((r) => r.native),
    learningOptions: distinct((r) => r.learning),
    cefrOptions: CEFR_ORDER.filter((c) => all.some((r) => r.cefr === c)),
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
