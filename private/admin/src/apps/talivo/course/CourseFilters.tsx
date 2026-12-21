import { MultiSelectDropdown } from '../../../components/MultiSelectDropdown'
import { PromptFilter } from '../cards/PromptFilter'
import { MISSING_MODEL, type CourseOverviewState } from './hooks/useCourseOverview'

function modelNote(model: string) {
  if (!model) return 'Choose a generation model separately for catalogs and cards.'
  if (model === MISSING_MODEL) return 'Only pairs without a catalog and cards without content.'
  return 'Only this model’s work. Choose the generation model separately.'
}

function CourseModelFilter({ c }: { c: CourseOverviewState }) {
  return (
    <>
      <label className="learn-filter-field">
        <span>Text model</span>
        <select className="learn-filter-input" value={c.model} onChange={(e) => c.setModel(e.target.value)}>
          <option value="">All</option>
          {c.modelOptions.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
          <option value={MISSING_MODEL}>Missing (no model yet)</option>
        </select>
      </label>
      <p className="muted cards-level-note">{modelNote(c.model)}</p>
    </>
  )
}

/** The pair, level and model filters of the Course tab. */
export function CourseFilters({ c }: { c: CourseOverviewState }) {
  const loading = c.query.isPending
  const opts = (values: string[]) => values.map((v) => ({ value: v, label: c.names[v] ?? v }))
  return (
    <div className="learn-filters-stack">
      <label className="cards-filter-check">
        <input type="checkbox" checked={c.usersOnly} onChange={(e) => c.setUsersOnly(e.target.checked)} />
        Only pairs and levels with users
      </label>
      <CourseModelFilter c={c} />
      <PromptFilter value={c.promptStatus} onChange={c.setPromptStatus} />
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
