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

function Panel({
  c,
  title,
  note,
  columns,
  empty,
  children,
}: {
  c: CourseOverviewState
  title: string
  note: React.ReactNode
  columns: React.ReactNode
  empty: boolean
  children: React.ReactNode
}) {
  return (
    <section className="panel">
      <div className="chart-panel-header">
        <div className="chart-panel-header-text">
          <div className="chart-panel-header-title-row">
            <h2>{title}</h2>
            <button type="button" className="btn" onClick={() => void c.query.refetch()}>
              Refresh
            </button>
          </div>
          <p className="muted">{note}</p>
          <Legend models={c.modelOptions} />
        </div>
      </div>
      {c.error && <p className="error">{c.error instanceof Error ? c.error.message : 'Failed to load'}</p>}
      {c.notOnApi ? (
        <p className="muted">Theory isn&apos;t on this API yet: it comes with the next backend promote.</p>
      ) : c.query.isPending ? (
        <p className="muted">Loading…</p>
      ) : (
        <div className="table-wrap">
          <table className="data-table course-table">
            <thead>
              <tr>{columns}</tr>
            </thead>
            <tbody>
              {empty ? (
                <tr>
                  <td colSpan={6}>
                    <span className="muted">Nothing matches these filters.</span>
                  </td>
                </tr>
              ) : (
                children
              )}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}

/** The Catalog level: one row per language pair, in the order the catalog job makes them (none
 * yet, then one to make again; within each the most users first): the pair's users, the speakers
 * of both languages, the catalog's model and prompt version, and its Generate button (enabled
 * where the selected model or the latest prompt was not used, or it is not 100 per level). */
export function CatalogTable({ c, gen }: { c: CourseOverviewState; gen: CourseGenerateState }) {
  const rows = c.pairRows
  const maxUsers = Math.max(0, ...rows.map((r) => r.users))
  return (
    <Panel
      c={c}
      title="Catalogs per language pair"
      note={
        c.promptStatus ? (
          'A catalog matches if any level matches. Refreshing it creates a complete new generation.'
        ) : (
          <>
            Native → learning, in the order the nightly job makes them: pairs without a catalog,
            then catalogs to make again, each the most users first, then the most speakers of both
            languages. A catalog holds every CEFR level, {LEVEL_SIZE} cards each. Generate makes one
            that is missing, another model&apos;s, not made with the latest prompt, or not{' '}
            {LEVEL_SIZE} in every level (a new catalog asks first); its cards are then made on the
            Cards level.
          </>
        )
      }
      empty={rows.length === 0}
      columns={
        <>
          <th>Pair</th>
          <th>Users</th>
          <th className="course-num">Speakers</th>
          <th title="The model that made the catalog">Model</th>
          <th title="The catalog's prompt version: up to date, outdated (instructions changed since), untracked (none recorded)">Prompt</th>
          <th title="Enabled where the selected model or the latest prompt was not used">Generate</th>
        </>
      }
    >
      {rows.map((r) => {
        const none = !!r.promptStatus && !r.catalogMatches
        return (
          <tr key={r.key}>
            <td className="course-pair" title={`${pairName(r, c.names)} (${r.native} → ${r.learning})`}>
              {pairName(r, c.names)}
            </td>
            <td>
              <UsersBar users={r.users} max={maxUsers} />
            </td>
            <td className="course-num" title="Speakers of both languages">
              {speakersLabel(r.speakers)}
            </td>
            <td>{none ? '—' : <CatalogBox r={r} model={c.catalogModel} />}</td>
            <td>{none ? '—' : <CatalogPromptBox r={r} />}</td>
            <td>
              <CourseRunButton r={r} kind="catalog" gen={gen} textModel={c.catalogModel} model={c.model} />
            </td>
          </tr>
        )
      })}
    </Panel>
  )
}

/** The Cards level: one row per language pair and CEFR level, in the order the nightly card job
 * makes them (the level with the most users in it first, then the lower level): the users in that
 * level, the speakers of both languages, the level's cards by model and by prompt version, and
 * their Generate button. */
export function CardsTable({ c, gen }: { c: CourseOverviewState; gen: CourseGenerateState }) {
  const rows = c.rows
  const maxUsers = Math.max(0, ...rows.map((r) => r.users))
  return (
    <Panel
      c={c}
      title="Cards per language pair and level"
      note={
        c.promptStatus ? (
          'Card counts cover matching content in the latest generation.'
        ) : (
          <>
            Native → learning and CEFR level, in the order the nightly job makes the cards: the
            level with the most users in it first (everyone counts in A1, then in each level they
            have a card of), then the lower level, missing before another model&apos;s. The cards
            of the pair&apos;s latest catalog, by model (the model filter keeps one model&apos;s
            work); Generate makes what is missing, another model&apos;s, or not made with the
            latest prompt, with the max above. Each run skips work its selected model already made
            with the latest prompt, and also makes older generations users are still on, so a run
            may hold a few more.
          </>
        )
      }
      empty={rows.length === 0}
      columns={
        <>
          <th>Pair · level</th>
          <th>Users</th>
          <th className="course-num">Speakers</th>
          <th title="The cards by the model that made them">Model</th>
          <th title="The made cards by prompt version: up to date, outdated (instructions changed since), untracked (none recorded)">Prompt</th>
          <th title="Enabled where the selected model or the latest prompt was not used">Generate</th>
        </>
      }
    >
      {rows.map((r) => (
        <tr key={r.key}>
          <td className="course-pair" title={`${pairName(r, c.names)} (${r.native} → ${r.learning})`}>
            {pairName(r, c.names)} · {r.cefr.join(', ')}
          </td>
          <td>
            <UsersBar users={r.users} max={maxUsers} />
          </td>
          <td className="course-num" title="Speakers of both languages">
            {speakersLabel(r.speakers)}
          </td>
          <td>
            <CardsBar r={r} model={c.textModel} />
          </td>
          <td>
            <PromptBar r={r} />
          </td>
          <td>
            <CourseRunButton r={r} kind="cards" gen={gen} textModel={c.textModel} model={c.model} />
          </td>
        </tr>
      ))}
    </Panel>
  )
}
