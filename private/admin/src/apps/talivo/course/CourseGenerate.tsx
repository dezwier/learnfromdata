import { GeneratePanel } from '../cards/GeneratePanel'
import { COURSE_JOBS, courseFilters, type CourseGenerateState } from './courseRuns'
import type { CourseOverviewState } from './hooks/useCourseOverview'
import '../cards/cards.css'

const REFRESH_KEY = ['admin', 'course'] as const

/** The generate buttons: catalogs (theory_catalog) and cards (theory_card), of the pairs the
 * filters and the users check leave. */
export function CourseGenerate({ c, gen }: { c: CourseOverviewState; gen: CourseGenerateState }) {
  const loading = c.query.isPending || c.query.isFetching
  // These two buttons only ever make what users have; the rest only with its row's button.
  const filters = courseFilters(c.natives, c.learning, c.cefr, true, c.model, c.promptStatus)
  const noCatalogFilters = courseFilters(c.natives, c.learning, [], true, c.model, c.promptStatus)
  const candidates = c.counts
  return (
    <>
      <p className="muted">The run counts again on the server, so a number may differ slightly.</p>
      <GeneratePanel
        jobType={COURSE_JOBS.catalogs}
        title="Generate catalogs"
        what={c.promptStatus ? 'matching catalogs (all levels, existing progress preserved)' : "catalogs (pairs with users: none yet, another model's, not 100 per level, or not the latest prompt); other pairs only with their row's button"}
        candidates={candidates.catalogs}
        candidatesLoading={loading}
        filters={noCatalogFilters}
        model={c.catalogModel}
        settings={gen.settings.catalogs}
        onSettings={(next) => gen.setSettings('catalogs', next)}
        refreshKey={REFRESH_KEY}
      />
      <GeneratePanel
        jobType={COURSE_JOBS.cards}
        title="Generate cards"
        what={c.promptStatus ? 'matching cards' : "cards (missing, another model's, or not the latest prompt) in the levels users are in; other levels only with their row's button"}
        candidates={candidates.cards}
        candidatesLoading={loading}
        filters={filters}
        model={c.textModel}
        settings={gen.settings.cards}
        onSettings={(next) => gen.setSettings('cards', next)}
        refreshKey={REFRESH_KEY}
      />
    </>
  )
}
