import type { GrammarPairOverviewRow, GuideStates } from '../lib/contracts/adminLearnAnalyticsContract'
import { GeneratePanel, RowGenerateButton } from '../cards/GeneratePanel'
import { fmt, STATE_COLORS, stateLabel, type State } from '../cards/format'
import {
  GUIDE_JOBS,
  guideFilters,
  NO_LATEST,
  type GuideGenerateState,
  type GuideKind,
} from './guideRuns'
import '../cards/cards.css'

const REFRESH_KEY = ['admin', 'analytics', 'grammar-pair-overview'] as const
const GUIDE_STATES: State[] = ['current', 'older', 'missing']

/**
 * The Guides tab's generate buttons: lessons (grammar_articles) and quizzes (grammar_article_quiz),
 * the nightly jobs on the same work list (Talivo guide_queue): only pair+CEFR rows with users or
 * reads; A1 before A2, missing before an older model's, then the busiest rows, pairs taking turns.
 */

const toMake = (row: GrammarPairOverviewRow, kind: GuideKind) =>
  kind === 'catalogs'
    ? row.catalog_to_make ?? 0
    : kind === 'lessons'
      ? row.lessons_to_make ?? 0
      : row.quizzes_to_make ?? 0

export function GuidesGenerate({
  rows,
  loading,
  natives,
  learning,
  cefr,
  catalogModels,
  textModel,
  gen,
}: {
  rows: GrammarPairOverviewRow[]
  loading: boolean
  natives: string[]
  learning: string[]
  cefr: string[]
  /** The sidebar's catalog generation filter: generating needs the latest (none picked). */
  catalogModels: string[]
  textModel: string | undefined
  gen: GuideGenerateState
}) {
  const filters = guideFilters(natives, learning, cefr)
  const blocked = catalogModels.length ? NO_LATEST : undefined
  const count = (kind: GuideKind) => (loading ? undefined : rows.reduce((n, r) => n + toMake(r, kind), 0))
  return (
    <>
      <GeneratePanel
        jobType={GUIDE_JOBS.catalogs}
        title="Generate catalogs"
        what="catalogs (pairs with users: missing first, then an older model's, as a new lesson list)"
        candidates={count('catalogs')}
        candidatesLoading={loading}
        filters={guideFilters(natives, learning, [])}
        model={textModel}
        blocked={blocked}
        settings={gen.settings.catalogs}
        onSettings={(next) => gen.setSettings('catalogs', next)}
        refreshKey={REFRESH_KEY}
      />
      <GeneratePanel
        jobType={GUIDE_JOBS.lessons}
        title="Generate lessons"
        what="lessons"
        candidates={count('lessons')}
        candidatesLoading={loading}
        filters={filters}
        model={textModel}
        blocked={blocked}
        settings={gen.settings.lessons}
        onSettings={(next) => gen.setSettings('lessons', next)}
        refreshKey={REFRESH_KEY}
      />
      <GeneratePanel
        jobType={GUIDE_JOBS.quizzes}
        title="Generate quizzes"
        what="quizzes"
        candidates={count('quizzes')}
        candidatesLoading={loading}
        filters={filters}
        model={textModel}
        blocked={blocked}
        settings={gen.settings.quizzes}
        onSettings={(next) => gen.setSettings('quizzes', next)}
        refreshKey={REFRESH_KEY}
      />
    </>
  )
}

/** The state colours, as on the Cards tab. */
export function GuideLegend({ model }: { model?: string }) {
  return (
    <div className="cards-legend">
      {GUIDE_STATES.map((state) => (
        <span key={state} className="cards-legend-item">
          <span className="cards-state-dot" style={{ background: STATE_COLORS[state] }} aria-hidden />
          {stateLabel(state, model)}
        </span>
      ))}
    </div>
  )
}

/** A row's lessons (or quizzes) by state: a small stacked bar and the share made by the model. */
export function StateBar({ states, model }: { states: GuideStates | undefined; model?: string }) {
  const s = states ?? { current: 0, older: 0, missing: 0 }
  const total = s.current + s.older + s.missing
  const title = GUIDE_STATES.map((state) => `${stateLabel(state, model)}: ${fmt(s[state as keyof GuideStates])}`).join(' · ')
  return (
    <span className="guides-state" title={title}>
      <span className="guides-state-bar" aria-hidden>
        {total > 0 &&
          GUIDE_STATES.map((state) => {
            const n = s[state as keyof GuideStates]
            return n > 0 ? (
              <span key={state} style={{ width: `${(n / total) * 100}%`, background: STATE_COLORS[state] }} />
            ) : null
          })}
      </span>
      <span className="guides-state-count">
        {fmt(s.current)}
        <span className="muted">/{fmt(total)}</span>
      </span>
    </span>
  )
}

/** A pair's catalog: a dot in the state colour (its model on hover), and ▶ when it has none. */
export function CatalogCell({
  row,
  model,
  gen,
  blocked,
}: {
  row: GrammarPairOverviewRow
  model?: string
  gen: GuideGenerateState
  blocked?: string
}) {
  const state: State = row.catalog_state ?? 'missing'
  const by =
    state === 'missing'
      ? 'No catalog yet'
      : row.catalog_model
        ? `Catalog by ${row.catalog_model}`
        : 'Catalog by an older model (not recorded)'
  return (
    <>
      <span className="cards-state-dot" style={{ background: STATE_COLORS[state] }} title={`${by} · ${stateLabel(state, model)}`} />
      {(row.catalog_to_make ?? 0) > 0 && <GuideRowButton row={row} kind="catalogs" gen={gen} blocked={blocked} />}
    </>
  )
}

/** A row's own generate button: its pair and level only, with the kind's max. */
export function GuideRowButton({
  row,
  kind,
  gen,
  blocked,
}: {
  row: GrammarPairOverviewRow
  kind: GuideKind
  gen: GuideGenerateState
  blocked?: string
}) {
  return (
    // The row selects itself on click: the button's click is its own.
    <span className="guides-row-btn" onClick={(e) => e.stopPropagation()} onKeyDown={(e) => e.stopPropagation()}>
      <RowGenerateButton
        jobType={GUIDE_JOBS[kind]}
        filters={guideFilters(
          [row.native_language_code],
          [row.learning_language_code],
          kind === 'catalogs' ? [] : [row.cefr],
        )}
        count={toMake(row, kind)}
        settings={gen.settings[kind]}
        blocked={blocked}
        what={
          kind === 'catalogs'
            ? `${row.catalog_state === 'older' ? 'a new catalog' : 'the catalog'} of ${row.native_language_name} → ${row.learning_language_name}`
            : `${kind} for ${row.native_language_name} → ${row.learning_language_name} ${row.cefr}`
        }
      />
    </span>
  )
}

