import { MultiSelectDropdown } from '../../../components/MultiSelectDropdown'
import { MISSING_MODEL, type CourseOverviewState } from './hooks/useCourseOverview'

const MODEL_NOTES = {
  all: 'Generate makes, with the newest model, what is missing or another model’s.',
  newest: 'Only the newest model’s work: nothing to generate, it is never made again.',
  model: 'Only this model’s catalogs and cards: Generate makes them anew with the newest model.',
  missing: 'Only what no model made yet: pairs without a catalog, cards not written.',
} as const

function modelNote(model: string, newest: string | undefined): string {
  if (!model) return MODEL_NOTES.all
  if (model === MISSING_MODEL) return MODEL_NOTES.missing
  return model === newest ? MODEL_NOTES.newest : MODEL_NOTES.model
}

/** The model filter, as the Cards tab's: All, each model (the newest marked), or Missing. */
function CourseModelFilter({ c }: { c: CourseOverviewState }) {
  return (
    <>
      <label className="learn-filter-field">
        <span>Text model</span>
        <select className="learn-filter-input" value={c.model} onChange={(e) => c.setModel(e.target.value)}>
          <option value="">All</option>
          {c.modelOptions.map((m) => (
            <option key={m} value={m}>
              {m === c.textModel ? `${m} (newest)` : m}
            </option>
          ))}
          <option value={MISSING_MODEL}>Missing (no model yet)</option>
        </select>
      </label>
      <p className="muted cards-level-note">{modelNote(c.model, c.textModel)}</p>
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
        Only pairs with users
      </label>
      <CourseModelFilter c={c} />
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
