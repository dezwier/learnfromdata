import { GeneratePanel } from '../cards/GeneratePanel'
import type { TheoryLevel } from './CourseFilters'
import { COURSE_JOBS, courseFilters, type CourseGenerateState } from './courseRuns'
import type { CourseOverviewState } from './hooks/useCourseOverview'
import '../cards/cards.css'

const REFRESH_KEY = ['admin', 'course'] as const

/** The level's generate button: catalogs (theory_catalog) or cards (theory_card) under the
 * filters, what users have first. */
export function CourseGenerate({ c, gen, level }: { c: CourseOverviewState; gen: CourseGenerateState; level: TheoryLevel }) {
  const loading = c.query.isPending || c.query.isFetching
  const filters = courseFilters(c.natives, c.learning, c.cefr, c.usersOnly, c.model, c.promptStatus)
  // Always only what users have: every pair of languages could get a catalog, and the table lists
  // only those that have one. Another one is made with its row's button.
  const noCatalogFilters = courseFilters(c.natives, c.learning, [], true, c.model, c.promptStatus)
  const candidates = c.counts
  return (
    <>
      <p className="muted">The run counts again on the server, so a number may differ slightly.</p>
      {level === 'catalog' && <GeneratePanel
        jobType={COURSE_JOBS.catalogs}
        title="Generate catalogs"
        what="catalogs"
        candidates={candidates.catalogs}
        candidatesLoading={loading}
        filters={noCatalogFilters}
        model={c.catalogModel}
        settings={gen.settings.catalogs}
        onSettings={(next) => gen.setSettings('catalogs', next)}
        refreshKey={REFRESH_KEY}
      />}
      {level === 'cards' && <GeneratePanel
        jobType={COURSE_JOBS.cards}
        title="Generate cards"
        what="cards"
        candidates={candidates.cards}
        candidatesLoading={loading}
        filters={filters}
        model={c.textModel}
        settings={gen.settings.cards}
        onSettings={(next) => gen.setSettings('cards', next)}
        refreshKey={REFRESH_KEY}
      />}
    </>
  )
}
