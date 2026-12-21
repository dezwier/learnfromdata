import { FilterSidebar } from '../../../components/FilterSidebar'
import type { ViewProps } from '../../../sections'
import { CourseFilters } from './CourseFilters'
import { CourseGenerate } from './CourseGenerate'
import { CourseTable } from './CourseTable'
import { useCourseSettings } from './courseRuns'
import { useCourseOverview } from './hooks/useCourseOverview'

/** Config → Course: the theory cards per pair and level, and runs to make more. */
export function CourseTab({ nav }: ViewProps) {
  const gen = useCourseSettings()
  const c = useCourseOverview(gen.settings.catalogs.generationModel, gen.settings.cards.generationModel)
  return (
    <div className="analytics learn-layout">
      <FilterSidebar nav={nav}>
        <CourseFilters c={c} />
      </FilterSidebar>
      <div className="learn-charts-main">
        {!c.notOnApi && <CourseGenerate c={c} gen={gen} />}
        <CourseTable c={c} gen={gen} />
      </div>
    </div>
  )
}
