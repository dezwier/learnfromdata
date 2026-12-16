import { RowGenerateButton } from '../cards/GeneratePanel'
import {
  COURSE_JOBS,
  remakeMessage,
  rowBlocked,
  rowFilters,
  rowRuns,
  type CourseGenerateState,
} from './courseRuns'
import type { CourseTableRow } from './hooks/useCourseOverview'
import '../cards/cards.css'
import './course.css'

/**
 * A row's run buttons, like the Cards tab's per pair: its pair's catalog when it has none, else
 * its level's missing or older cards, images of made cards without one, and Remake (every card of
 * the level again, also the current model's, after a confirm with the cost). Each uses its kind's
 * max (Remake: the whole level); its run shows in the top panel of that job.
 */
export function CourseRowRuns({
  r,
  gen,
  textModel,
}: {
  r: CourseTableRow
  gen: CourseGenerateState
  textModel: string | undefined
}) {
  const counts = rowRuns(r)
  const filters = rowFilters(r)
  const blocked = rowBlocked(r)
  const pair = `${r.native} → ${r.learning}`
  if (r.noCatalog) {
    return (
      <span className="course-row-runs">
        <RowGenerateButton
          jobType={COURSE_JOBS.catalogs}
          label="Catalog"
          filters={filters}
          count={counts.catalogs}
          settings={gen.settings.catalogs}
          blocked={blocked}
          what={`catalog for ${pair}`}
        />
      </span>
    )
  }
  const level = `${pair} ${r.cefr}`
  return (
    <span className="course-row-runs">
      <RowGenerateButton
        jobType={COURSE_JOBS.cards}
        label="Cards"
        filters={filters}
        count={counts.cards}
        settings={gen.settings.cards}
        blocked={blocked}
        what={`cards of ${level}`}
      />
      <RowGenerateButton
        jobType={COURSE_JOBS.images}
        label="Images"
        filters={filters}
        count={counts.images}
        settings={gen.settings.images}
        blocked={blocked}
        what={`card images of ${level}`}
      />
      <RowGenerateButton
        jobType={COURSE_JOBS.cards}
        label="Remake"
        filters={filters}
        count={counts.remake}
        settings={{ maxItems: Math.max(1, counts.remake) }}
        blocked={blocked}
        what={`cards of ${level} again, also the current model's`}
        overwrite
        confirm={remakeMessage(r, textModel)}
      />
    </span>
  )
}
