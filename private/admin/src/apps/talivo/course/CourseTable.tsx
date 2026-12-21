import { modelColor } from '../../../shared/modelColors'
import { fmt, PROMPT_SERIES, STATE_COLORS, stateLabel, USER_COLORS } from '../cards/format'
import { CourseRunButton } from './CourseRowRuns'
import { levelTotalsLabel, speakersLabel, type CourseGenerateState } from './courseRuns'
import {
  LEVEL_SIZE,
  pairName,
  type CourseOverviewState,
  type CourseTableRow,
} from './hooks/useCourseOverview'



/** The users of a pair as a bar beside its count, the widest the busiest shown (as Cards' pair
 * chart). */
function UsersBar({ users, max }: { users: number; max: number }) {
  return (
    <span className="course-bar-cell">
      <span className="course-bar course-bar-users">
        <span style={{ width: `${max ? (users / max) * 100 : 0}%`, background: USER_COLORS.users }} />
      </span>
      <span className="course-bar-num course-users-num">{fmt(users)}</span>
    </span>
  )
}

/** The catalog shaded by writer, empty when
 * there is none. */
function CatalogBox({ r, model }: { r: CourseTableRow; model: string | undefined }) {
  const title = r.noCatalog
    ? 'No catalog yet'
    : `Generation ${r.generation}${r.model ? ` · ${r.model}` : ''}\n${levelTotalsLabel(r.levelTotals)}` +
      (r.short ? `\nNot ${LEVEL_SIZE} per level: Generate makes a new one` : '')
  return (
    <span className="course-bar-cell" title={title}>
      <span
        className={`course-box course-box-${r.catalog}`}
        style={r.catalog === 'missing' ? undefined : { background: modelColor(r.model) }}
        aria-label={r.noCatalog ? 'No catalog' : r.model || stateLabel(r.catalog, model)}
      />
    </span>
  )
}

/** The catalog's prompt version as a box in the prompt greens (the worst of its levels), empty
 * when there is no catalog. */
function CatalogPromptBox({ r }: { r: CourseTableRow }) {
  const series = PROMPT_SERIES.find((p) => p.status === r.catalogPrompt)
  const label = r.noCatalog ? 'No catalog yet' : series ? `Prompt ${series.label.toLowerCase()}` : 'Prompt version unknown'
  return (
    <span className="course-bar-cell" title={label}>
      <span
        className={`course-box${series ? '' : ' course-box-missing'}`}
        style={series ? { background: series.color } : undefined}
        aria-label={label}
      />
    </span>
  )
}

/** The made cards by how fresh their instructions are. */
function PromptBar({ r }: { r: CourseTableRow }) {
  const segments = PROMPT_SERIES.map((p) => ({ ...p, count: r.prompts[p.status] ?? 0 })).filter((p) => p.count > 0)
  const made = segments.reduce((a, p) => a + p.count, 0)
  return (
    <span className="course-bar-cell" title={made ? segments.map((p) => `${p.label}: ${fmt(p.count)}`).join('\n') : 'No cards made'}>
      <span className="course-bar">
        {segments.map((p) => (
          <span key={p.status} style={{ width: `${(p.count / made) * 100}%`, background: p.color }} />
        ))}
      </span>
      <span className="course-bar-num">{made ? `${fmt(r.prompts.current ?? 0)}/${fmt(made)}` : '—'}</span>
    </span>
  )
}

/** The share of cards written by each model. */
function CardsBar({ r, model }: { r: CourseTableRow; model: string | undefined }) {
  const segments = Object.entries(r.cardModels)
  if (!segments.length && r.current) segments.push([model ?? 'Current', r.current])
  if (!Object.keys(r.cardModels).length && r.older) segments.push(['Other', r.older])
  if (r.missing) segments.push(['Missing', r.missing])
  const title = segments.map(([name, count]) => name + ': ' + fmt(count)).join('\n')
  return (
    <span className="course-bar-cell" title={r.total ? title : 'No cards'}>
      <span className="course-bar">
        {r.total > 0 &&
          segments.map(([name, count]) => (
            <span key={name} style={{ width: `${(count / r.total) * 100}%`, background: name === 'Missing' ? STATE_COLORS.missing : modelColor(name) }} />
          ))}
      </span>
      <span className="course-bar-num">
        {r.total ? `${fmt(r.current)}/${fmt(r.total)}` : '—'}
      </span>
    </span>
  )
}

function Legend({ models }: { models: string[] }) {
  return (
    <div className="course-legend">
      {[...models, 'Missing'].map((s) => (
        <span key={s} className="cards-state-chip">
          <span className="cards-state-dot" style={{ background: s === 'Missing' ? STATE_COLORS.missing : modelColor(s) }} aria-hidden />
          {s}
        </span>
      ))}
      <span className="cards-state-chip">
        <span className="cards-state-dot" style={{ background: USER_COLORS.users }} aria-hidden />
        Users
      </span>
      {PROMPT_SERIES.map((p) => (
        <span key={p.status} className="cards-state-chip">
          <span className="cards-state-dot" style={{ background: p.color }} aria-hidden />
          Prompt {p.label.toLowerCase()}
        </span>
      ))}
    </div>
  )
}

/** One row per language pair and CEFR level, in the order the nightly card job makes them (the
 * level with the most users in it first, then the lower level): the users in that level, the
 * speakers of both languages, then the pair's catalog (on its first row: its model, its prompt
 * version, its Generate button) and the level's cards (by model, by prompt version, their Generate
 * button). A Generate button is enabled where the selected model or the latest prompt was not used. */
export function CourseTable({ c, gen }: { c: CourseOverviewState; gen: CourseGenerateState }) {
  const model = c.textModel
  const maxUsers = Math.max(0, ...c.rows.map((r) => r.users))
  const levels = c.cefr.length ? c.cefr.join(', ') : 'all levels'
  const seen = new Set<string>()
  return (
    <section className="panel">
      <div className="chart-panel-header">
        <div className="chart-panel-header-text">
          <div className="chart-panel-header-title-row">
            <h2>Course per language pair and level</h2>
            <button type="button" className="btn" onClick={() => void c.query.refetch()}>
              Refresh
            </button>
          </div>
          <p className="muted">
            {c.promptStatus ? 'A catalog matches if any level matches. Refreshing it creates a complete new generation. Card counts cover matching content in the selected levels of the latest generation.' : <>
            Native → learning and CEFR level, in the order the nightly job makes the cards: the
            level with the most users in it first (everyone counts in A1, then in each level they
            have a card of), then the lower level, missing before another model&apos;s. The catalog
            (all levels, on the pair&apos;s first row) and the cards of {levels}{' '}
            in its latest generation, by model (the model filter keeps one model&apos;s work);
            Generate makes what is missing, another model&apos;s, or not made with the latest prompt
            (outdated or untracked), with the max above (a new catalog asks first), and makes a new
            catalog for one that is not {LEVEL_SIZE} cards in every level. Each run skips work its
            selected model already made with the latest prompt. Cards also makes older generations
            users are still on, so a run may hold a few more.</>}
          </p>
          <Legend models={c.modelOptions} />
        </div>
      </div>
      {c.error && <p className="error">{c.error instanceof Error ? c.error.message : 'Failed to load'}</p>}
      {c.notOnApi ? (
        <p className="muted">
          The Course isn&apos;t on this API yet: it comes with the next backend promote.
        </p>
      ) : c.query.isPending ? (
        <p className="muted">Loading…</p>
      ) : (
        <div className="table-wrap">
          <table className="data-table course-table">
            <thead>
              <tr>
                <th rowSpan={2}>Pair · level</th>
                <th rowSpan={2}>Users</th>
                <th rowSpan={2} className="course-num">Speakers</th>
                <th colSpan={3} className="course-group">Catalog</th>
                <th colSpan={3} className="course-group">Cards</th>
              </tr>
              <tr>
                <th className="course-group-start" title="The model that made the catalog">Model</th>
                <th title="The catalog's prompt version: up to date, outdated (instructions changed since), untracked (none recorded)">Prompt</th>
                <th title="Enabled where the selected model or the latest prompt was not used">Generate</th>
                <th className="course-group-start" title="The cards by the model that made them">Model</th>
                <th title="The made cards by prompt version: up to date, outdated (instructions changed since), untracked (none recorded)">Prompt</th>
                <th title="Enabled where the selected model or the latest prompt was not used">Generate</th>
              </tr>
            </thead>
            <tbody>
              {c.rows.length === 0 ? (
                <tr>
                  <td colSpan={9}>
                    <span className="muted">No language pairs and levels match these filters.</span>
                  </td>
                </tr>
              ) : (
                c.rows.map((r) => {
                  const noCatalogCell = !!r.promptStatus && !r.catalogMatches
                  const firstOfPair = !seen.has(r.stem)
                  seen.add(r.stem)
                  const level = r.noCatalog ? '' : r.cefr.join(', ')
                  return (
                    <tr key={r.key}>
                      <td className="course-pair" title={`${pairName(r, c.names)} (${r.native} → ${r.learning})`}>
                        {pairName(r, c.names)}{level ? ` · ${level}` : ''}
                      </td>
                      <td>
                        <UsersBar users={r.users} max={maxUsers} />
                      </td>
                      <td className="course-num" title="Speakers of both languages">
                        {speakersLabel(r.speakers)}
                      </td>
                      <td className="course-group-start">{!firstOfPair ? '' : noCatalogCell ? '—' : <CatalogBox r={r} model={c.catalogModel} />}</td>
                      <td>{!firstOfPair ? '' : noCatalogCell ? '—' : <CatalogPromptBox r={r} />}</td>
                      <td>
                        {firstOfPair && <CourseRunButton r={r} kind="catalog" gen={gen} textModel={c.catalogModel} model={c.model} />}
                      </td>
                      <td className="course-group-start">
                        <CardsBar r={r} model={model} />
                      </td>
                      <td>
                        <PromptBar r={r} />
                      </td>
                      <td>
                        <CourseRunButton r={r} kind="cards" gen={gen} textModel={model} model={c.model} />
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
