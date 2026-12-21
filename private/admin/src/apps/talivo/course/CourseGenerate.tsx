import { GeneratePanel } from '../cards/GeneratePanel'
import type { TheoryLevel } from './CourseFilters'
import { COURSE_JOBS, courseFilters, type CourseGenerateState } from './courseRuns'
import type { CourseOverviewState } from './hooks/useCourseOverview'
import '../cards/cards.css'

const REFRESH_KEY = ['admin', 'course'] as const

/** The level's generate button: catalogs (theory_catalog) or cards (theory_card), only of what
 * users have under the filters. */
export function CourseGenerate({ c, gen, level }: { c: CourseOverviewState; gen: CourseGenerateState; level: TheoryLevel }) {
  const loading = c.query.isPending || c.query.isFetching
  // These two buttons only ever make what users have; the rest only with its row's button.
  const filters = courseFilters(c.natives, c.learning, c.cefr, true, c.model, c.promptStatus)
  const noCatalogFilters = courseFilters(c.natives, c.learning, [], true, c.model, c.promptStatus)
  const candidates = c.counts
  return (
    <>
      <p className="muted">The run counts again on the server, so a number may differ slightly.</p>
      {level === 'catalog' && <GeneratePanel
        jobType={COURSE_JOBS.catalogs}
        title="Generate catalogs"
        what={c.promptStatus ? 'matching catalogs (all levels, existing progress preserved)' : "catalogs for pairs with users (none yet, another model's, not 100 per level, or not the latest prompt; other pairs only by their row's button)"}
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
        what={c.promptStatus ? 'matching cards' : "cards in the levels users are in (missing, another model's, or not the latest prompt; other levels only by their row's button)"}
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
