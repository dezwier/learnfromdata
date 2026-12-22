import { MultiSelectDropdown } from '../../../components/MultiSelectDropdown'
import type {
  CardsDimensions,
  CardsFilters,
  CardsLevel,
  EntryKind,
} from '../lib/contracts/adminCardsContract'
import { PromptFilter } from './PromptFilter'
import { a11Filters, EMPTY_FILTERS, LEVELS } from './filters'

/** A level's model filter: All, each model (the newest marked), or Missing. */
function ModelFilter({
  label,
  value,
  models,
  newest,
  onChange,
}: {
  label: string
  value: string
  models: string[]
  newest: string | undefined
  onChange: (value: string) => void
}) {
  return (
    <label className="learn-filter-field">
        <span>{label}</span>
        <select className="learn-filter-input" value={value} onChange={(e) => onChange(e.target.value)}>
          <option value="">All</option>
          {models.map((m) => (
            <option key={m} value={m}>
              {m === newest ? `${m} (default)` : m}
            </option>
          ))}
          <option value="missing">Missing (no model yet)</option>
        </select>
    </label>
  )
}

/** The Cards tab's left column: the level, then the filters every level shares. */

const ENTRY_KINDS: { value: EntryKind; label: string }[] = [
  { value: 'word', label: 'Word' },
  { value: 'sentence', label: 'Sentence' },
]

export function CardsSidebar({
  level,
  onLevel,
  filters,
  onFilters,
  dims,
  dimsLoading,
}: {
  level: CardsLevel
  onLevel: (level: CardsLevel) => void
  filters: CardsFilters
  onFilters: (next: CardsFilters) => void
  dims: CardsDimensions | undefined
  dimsLoading: boolean
}) {
  const set = <K extends keyof CardsFilters>(key: K, value: CardsFilters[K]) => onFilters({ ...filters, [key]: value })
  const languages = (dims?.languages ?? []).map((l) => ({
    value: l.code,
    label: `${l.name} (${l.code})${l.enabled ? '' : ' · off'}`,
  }))
  const topics = (dims?.topics ?? []).map((t) => ({
    value: String(t.id),
    label: `${t.icon?.trim() || '📁'} ${t.name} · ${t.count}${t.visibility === 'public' ? '' : ' · private'}`,
  }))

  return (
    <div className="learn-filters-stack cards-filters">
      <div className="learn-filter-field">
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
      </div>

      <MultiSelectDropdown
        title="Topic"
        loading={dimsLoading}
        emptyText="No topics"
        allSummary="All topics"
        options={topics}
        selected={filters.topicIds.map(String)}
        onChange={(v) => set('topicIds', v.map(Number).filter(Number.isFinite))}
      />
      <MultiSelectDropdown
        title="CEFR"
        loading={dimsLoading}
        emptyText="No levels"
        allSummary="All CEFR"
        options={(dims?.cefr_levels ?? []).map((c) => ({ value: c, label: c }))}
        selected={filters.cefr}
        onChange={(v) => set('cefr', v)}
      />
      <MultiSelectDropdown
        title="Type"
        loading={dimsLoading}
        emptyText="No types"
        allSummary="All types"
        options={(dims?.word_types ?? []).map((w) => ({ value: w, label: w }))}
        selected={filters.wordTypes}
        onChange={(v) => set('wordTypes', v)}
      />
      <label className="learn-filter-field">
        <span>Term</span>
        <input
          type="search"
          className="learn-filter-input"
          placeholder="Concept term contains…"
          value={filters.term}
          onChange={(e) => set('term', e.target.value)}
        />
      </label>

      {level === 'concepts' && (
        <ModelFilter
          label="Model"
          value={filters.imageModel}
          models={dims?.image_models ?? []}
          newest={dims?.image_model}
          onChange={(v) => set('imageModel', v)}
        />
      )}

      {level !== 'concepts' && (
        <>
          <ModelFilter
            label="Model"
            value={filters.model}
            models={dims?.text_models ?? []}
            newest={dims?.text_model}
            onChange={(v) => set('model', v)}
          />
          <PromptFilter value={filters.promptStatus ?? ''} onChange={(v) => set('promptStatus', v)} />
          <label className="cards-filter-check">
            <input
              type="checkbox"
              checked={filters.userLanguages}
              onChange={(e) => set('userLanguages', e.target.checked)}
            />
            Only with users
          </label>
          <MultiSelectDropdown
            title="Language"
            loading={dimsLoading}
            emptyText="No languages"
            allSummary="Every enabled language"
            options={languages}
            selected={filters.languages}
            onChange={(v) => set('languages', v)}
          />
          <MultiSelectDropdown
            title="Kind"
            emptyText="No kinds"
            allSummary="All kinds"
            options={ENTRY_KINDS}
            selected={filters.entryKinds}
            onChange={(v) => set('entryKinds', v as EntryKind[])}
          />
        </>
      )}
      {level === 'cards' && (
        <MultiSelectDropdown
          title="Explained in"
          loading={dimsLoading}
          emptyText="No languages"
          allSummary="Every enabled language"
          options={languages}
          selected={filters.natives}
          onChange={(v) => set('natives', v)}
        />
      )}

      <div className="cards-filter-actions">
        {dims && (
          <button type="button" className="btn-sm" onClick={() => onFilters(a11Filters(dims))}>
            A1.1 only
          </button>
        )}
        <button type="button" className="btn-sm" onClick={() => onFilters(EMPTY_FILTERS)}>
          Clear all
        </button>
      </div>
    </div>
  )
}
