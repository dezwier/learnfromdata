import { useState } from 'react'
import { FilterSidebar } from '../../../components/FilterSidebar'
import type { ViewProps } from '../../../sections'
import { CourseFilters, type TheoryLevel } from './CourseFilters'
import { CourseGenerate } from './CourseGenerate'
import { CardsTable, CatalogTable } from './CourseTable'
import { useCourseSettings } from './courseRuns'
import { useCourseOverview } from './hooks/useCourseOverview'

/** Config → Theory: two levels under one set of filters, as the Cards tab's. Catalog: a row per
 * language pair (a catalog has every level). Cards: a row per pair and CEFR level. Each with its
 * own Generate button and row buttons. */
export function CourseTab({ nav }: ViewProps) {
  const gen = useCourseSettings()
  const c = useCourseOverview(gen.settings.catalogs.generationModel, gen.settings.cards.generationModel)
  const [level, setLevel] = useState<TheoryLevel>('catalog')
  return (
    <div className="analytics learn-layout">
      <FilterSidebar nav={nav}>
        <CourseFilters c={c} level={level} onLevel={setLevel} />
      </FilterSidebar>
      <div className="learn-charts-main">
        {!c.notOnApi && <CourseGenerate c={c} gen={gen} level={level} />}
        {level === 'catalog' ? <CatalogTable c={c} gen={gen} /> : <CardsTable c={c} gen={gen} />}
      </div>
    </div>
  )
}
