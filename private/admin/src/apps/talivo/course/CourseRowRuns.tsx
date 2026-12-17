import { RowGenerateButton } from '../cards/GeneratePanel'
import {
  catalogAgainMessage,
  COURSE_JOBS,
  rowFilters,
  rowName,
  rowRuns,
  type CourseGenerateState,
} from './courseRuns'
import type { CourseTableRow } from './hooks/useCourseOverview'
import '../cards/cards.css'
import './course.css'

export type RowRunKind = 'catalog' | 'cards'

/**
 * One of a row's run buttons, like the Cards tab's per pair: its pair's catalog (none yet, or
 * another model's: a new generation, after a confirm) or its levels' missing or older cards. The
 * newest model's work is never made again. Each uses its kind's max; its run shows in the top
 * panel of that job.
 */
export function CourseRunButton({
  r,
  kind,
  gen,
  textModel,
  model,
}: {
  r: CourseTableRow
  kind: RowRunKind
  gen: CourseGenerateState
  textModel: string | undefined
  /** The model filter: the run makes only that model's work again (or only what is missing). */
  model: string
}) {
  const counts = rowRuns(r)
  const common = { filters: rowFilters(r, model) }
  const pair = `${r.native} → ${r.learning}`
  switch (kind) {
    case 'catalog':
      return (
        <RowGenerateButton
          {...common}
          jobType={COURSE_JOBS.catalogs}
          label="Generate"
          count={counts.catalogs}
          settings={{ maxItems: 1 }}
          what={r.noCatalog ? `catalog for ${pair}` : `new catalog for ${pair}`}
          confirm={r.noCatalog ? undefined : catalogAgainMessage(r, textModel)}
        />
      )
    case 'cards':
      return (
        <RowGenerateButton
          {...common}
          jobType={COURSE_JOBS.cards}
          label="Generate"
          count={counts.cards}
          settings={gen.settings.cards}
          what={`cards of ${rowName(r)}`}
        />
      )
  }
}
