import { MultiSelectDropdown } from '../../../components/MultiSelectDropdown'
import { PromptFilter } from '../cards/PromptFilter'
import { MISSING_MODEL, type CourseOverviewState } from './hooks/useCourseOverview'

function modelNote(model: string) {
  if (!model) return 'Choose the generation model beside the Generate button.'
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

export type TheoryLevel = 'catalog' | 'cards'

const LEVELS: { id: TheoryLevel; label: string; note: string }[] = [
  { id: 'catalog', label: 'Catalog', note: 'One per language pair: the list of theory cards, all CEFR levels at once.' },
  { id: 'cards', label: 'Cards', note: 'The content of the catalog\'s cards, per language pair and CEFR level.' },
]

/** The Theory tab's left column: the level, then the pair, CEFR and model filters. */
export function CourseFilters({
  c,
  level,
  onLevel,
}: {
  c: CourseOverviewState
  level: TheoryLevel
  onLevel: (level: TheoryLevel) => void
}) {
  const loading = c.query.isPending
  const opts = (values: string[]) => values.map((v) => ({ value: v, label: c.names[v] ?? v }))
  return (
    <div className="learn-filters-stack">
      <div className="learn-filter-field">
        <span>Level</span>
        <div className="scope-toggle cards-level-toggle" role="group" aria-label="Level">
          {LEVELS.map((l) => (
            <button
              key={l.id}
              type="button"
              className={level === l.id ? 'scope-toggle-btn active' : 'scope-toggle-btn'}
              aria-pressed={level === l.id}
              onClick={() => onLevel(l.id)}
            >
              {l.label}
            </button>
          ))}
        </div>
        <p className="muted cards-level-note">{LEVELS.find((l) => l.id === level)?.note}</p>
      </div>
      <label className="cards-filter-check">
        <input type="checkbox" checked={c.usersOnly} onChange={(e) => c.setUsersOnly(e.target.checked)} />
        {level === 'catalog' ? 'Only pairs with users' : 'Only pairs and levels with users'}
      </label>
      <CourseModelFilter c={c} />
      <PromptFilter value={c.promptStatus} onChange={c.setPromptStatus} />
      {level === 'cards' && (
        <MultiSelectDropdown
          title="CEFR"
          loading={loading}
          emptyText="No levels"
          allSummary="All CEFR"
          options={opts(c.cefrOptions)}
          selected={c.cefr}
          onChange={c.setCefr}
        />
      )}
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
