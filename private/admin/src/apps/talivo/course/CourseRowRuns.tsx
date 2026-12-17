import { RowGenerateButton } from '../cards/GeneratePanel'
import {
  catalogAgainMessage,
  COURSE_JOBS,
  remakeMessage,
  rowBlocked,
  rowFilters,
  rowName,
  rowRuns,
  type CourseGenerateState,
} from './courseRuns'
import type { CourseTableRow } from './hooks/useCourseOverview'
import '../cards/cards.css'
import './course.css'

export type RowRunKind = 'catalog' | 'cards' | 'images' | 'remake'

/**
 * One of a row's run buttons, like the Cards tab's per pair: its pair's catalog (none yet, or
 * another model's: a new generation, after a confirm), its levels' missing or older cards, images
 * of made cards without one, and Remake (every card of its levels again, also the current model's,
 * after a confirm with the cost). Each uses its kind's max (Remake: all of them); its run shows in
 * the top panel of that job.
 */
export function CourseRunButton({
  r,
  kind,
  gen,
  textModel,
}: {
  r: CourseTableRow
  kind: RowRunKind
  gen: CourseGenerateState
  textModel: string | undefined
}) {
  const counts = rowRuns(r)
  const common = { filters: rowFilters(r), blocked: rowBlocked(r) }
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
    case 'images':
      return (
        <RowGenerateButton
          {...common}
          jobType={COURSE_JOBS.images}
          label="Images"
          count={counts.images}
          settings={gen.settings.images}
          what={`card images of ${rowName(r)}`}
        />
      )
    case 'remake':
      return (
        <RowGenerateButton
          {...common}
          jobType={COURSE_JOBS.cards}
          label="Remake"
          count={counts.remake}
          settings={{ maxItems: Math.max(1, counts.remake) }}
          what={`cards of ${rowName(r)} again, also the current model's`}
          overwrite
          confirm={remakeMessage(r, textModel)}
        />
      )
  }
}
