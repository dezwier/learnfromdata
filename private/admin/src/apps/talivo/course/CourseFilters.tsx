import { MultiSelectDropdown } from '../../../components/MultiSelectDropdown'
import type { CourseOverviewState } from './hooks/useCourseOverview'

/** The pair and level filters of the Course tab (the Guides filters carry grammar-only controls). */
export function CourseFilters({ c }: { c: CourseOverviewState }) {
  const loading = c.query.isPending
  const opts = (values: string[]) => values.map((v) => ({ value: v, label: v }))
  return (
    <div className="learn-filters-stack">
      <label className="cards-filter-check">
        <input type="checkbox" checked={c.usersOnly} onChange={(e) => c.setUsersOnly(e.target.checked)} />
        Only pairs with users
      </label>
      <MultiSelectDropdown
        title="CEFR"
        loading={loading}
        emptyText="No levels"
        allSummary="All CEFR"
        options={opts(c.cefrOptions)}
        selected={c.cefr}
        onChange={c.setCefr}
      />
      <MultiSelectDropdown
        title="Native language"
        loading={loading}
        emptyText="No languages"
        allSummary="All native"
        options={opts(c.nativeOptions)}
        selected={c.natives}
        onChange={c.setNatives}
      />
      <MultiSelectDropdown
        title="Learning language"
        loading={loading}
        emptyText="No languages"
        allSummary="All learning"
        options={opts(c.learningOptions)}
        selected={c.learning}
        onChange={c.setLearning}
      />
    </div>
  )
}
