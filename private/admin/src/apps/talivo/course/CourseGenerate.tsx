import { GeneratePanel } from '../cards/GeneratePanel'
import { guideFilters } from '../guides/guideRuns'
import { COURSE_JOBS, type CourseGenerateState } from './courseRuns'
import type { CourseOverviewState } from './hooks/useCourseOverview'
import '../cards/cards.css'

const REFRESH_KEY = ['admin', 'course'] as const
const sum = (n: number[]) => n.reduce((a, b) => a + b, 0)

/** The generate buttons: catalogs (course_catalog), cards (theory_cards), images (theory_images). */
export function CourseGenerate({ c, gen }: { c: CourseOverviewState; gen: CourseGenerateState }) {
  const loading = c.query.isPending || c.query.isFetching
  const filters = guideFilters(c.natives, c.learning, c.cefr)
  const noCatalogFilters = guideFilters(c.natives, c.learning, [])
  const candidates = {
    catalogs: c.rows.filter((r) => r.noCatalog).length,
    cards: sum(c.rows.map((r) => r.missing + r.older)),
    images: sum(c.rows.map((r) => Math.max(0, r.total - r.images))),
  }
  return (
    <>
      <GeneratePanel
        jobType={COURSE_JOBS.catalogs}
        title="Generate catalogs"
        what="catalogs (pairs with users and none yet)"
        candidates={candidates.catalogs}
        candidatesLoading={loading}
        filters={noCatalogFilters}
        model={c.textModel}
        settings={gen.settings.catalogs}
        onSettings={(next) => gen.setSettings('catalogs', next)}
        refreshKey={REFRESH_KEY}
      />
      <GeneratePanel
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
      />
      <GeneratePanel
        jobType={COURSE_JOBS.images}
        title="Generate images"
        what="card images"
        candidates={candidates.images}
        candidatesLoading={loading}
        filters={filters}
        model={undefined}
        settings={gen.settings.images}
        onSettings={(next) => gen.setSettings('images', next)}
        refreshKey={REFRESH_KEY}
      />
    </>
  )
}
