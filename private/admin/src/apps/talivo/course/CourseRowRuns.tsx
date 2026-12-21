import { RowGenerateButton } from '../cards/GeneratePanel'
import {
  catalogAgainMessage,
  catalogRunWhat,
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
 * One of a row's run buttons, like the Cards tab's per pair: its pair's catalog (none yet, another
 * model's, not 100 per level or not made with the latest prompt: a new generation from scratch,
 * after a confirm) or its levels' cards that are missing, another model's or not made with the
 * latest prompt. The selected model's work with the latest prompt is never made again. Each uses
 * its kind's max; its run shows in the top panel of that job.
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
  switch (kind) {
    case 'catalog':
      return (
        <RowGenerateButton
          {...common}
          jobType={COURSE_JOBS.catalogs}
          count={counts.catalogs}
          settings={{ ...gen.settings.catalogs, maxItems: 1 }}
          what={catalogRunWhat(r)}
          confirm={r.noCatalog ? undefined : catalogAgainMessage(r, gen.settings.catalogs.generationModel || textModel)}
        />
      )
    case 'cards':
      return (
        <RowGenerateButton
          {...common}
          jobType={COURSE_JOBS.cards}
          count={counts.cards}
          settings={gen.settings.cards}
          what={`cards of ${rowName(r)}`}
        />
      )
  }
}
