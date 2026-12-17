import { fmt, STATE_COLORS, stateLabel, USER_COLORS } from '../cards/format'
import { CourseRunButton } from './CourseRowRuns'
import type { CourseGenerateState } from './courseRuns'
import type { CourseOverviewState, CourseTableRow } from './hooks/useCourseOverview'

const CARD_STATES = ['current', 'older', 'missing'] as const

/** The users of a pair as a bar beside its count, the widest the busiest shown (as Cards' pair
 * chart). */
function UsersBar({ users, max }: { users: number; max: number }) {
  return (
    <span className="course-bar-cell">
      <span className="course-bar course-bar-users">
        <span style={{ width: `${max ? (users / max) * 100 : 0}%`, background: USER_COLORS.users }} />
      </span>
      <span className="course-bar-num">{fmt(users)}</span>
    </span>
  )
}

/** The catalog as a box: dark green by the current model, light green by another, empty when
 * there is none. */
function CatalogBox({ r, model }: { r: CourseTableRow; model: string | undefined }) {
  const title = r.noCatalog ? 'No catalog yet' : `Generation ${r.generation}${r.model ? ` · ${r.model}` : ''}`
  return (
    <span className="course-bar-cell" title={title}>
      <span
        className={`course-box course-box-${r.catalog}`}
        style={r.catalog === 'missing' ? undefined : { background: STATE_COLORS[r.catalog] }}
        aria-label={r.noCatalog ? 'No catalog' : stateLabel(r.catalog, model)}
      />
      <span className="course-dim">{r.noCatalog ? 'none' : `gen ${r.generation}`}</span>
    </span>
  )
}

/** The cards as one bar of their states (the share of each), the current model's dark green. */
function CardsBar({ r, model }: { r: CourseTableRow; model: string | undefined }) {
  const title = CARD_STATES.map((s) => `${stateLabel(s, model)}: ${fmt(r[s])}`).join('\n')
  return (
    <span className="course-bar-cell" title={r.total ? title : 'No cards'}>
      <span className="course-bar">
        {r.total > 0 &&
          CARD_STATES.map((s) => (
            <span key={s} style={{ width: `${(r[s] / r.total) * 100}%`, background: STATE_COLORS[s] }} />
          ))}
      </span>
      <span className="course-bar-num">
        {r.total ? `${fmt(r.current)}/${fmt(r.total)}` : '—'}
      </span>
    </span>
  )
}

function Legend({ model }: { model: string | undefined }) {
  return (
    <div className="course-legend">
      {CARD_STATES.map((s) => (
        <span key={s} className="cards-state-chip">
          <span className="cards-state-dot" style={{ background: STATE_COLORS[s] }} aria-hidden />
          {stateLabel(s, model)}
        </span>
      ))}
      <span className="cards-state-chip">
        <span className="cards-state-dot" style={{ background: USER_COLORS.users }} aria-hidden />
        Users
      </span>
    </div>
  )
}

/** One row per language pair, the most users first (as Cards' pair chart): users, the catalog,
 * the cards of the levels shown, images; a Generate button where the catalog or cards are
 * missing or another model's. */
export function CourseTable({ c, gen }: { c: CourseOverviewState; gen: CourseGenerateState }) {
  const model = c.textModel
  const maxUsers = Math.max(0, ...c.rows.map((r) => r.users))
  const levels = c.cefr.length ? c.cefr.join(', ') : 'all levels'
  return (
    <section className="panel">
      <div className="chart-panel-header">
        <div className="chart-panel-header-text">
          <div className="chart-panel-header-title-row">
            <h2>Course per language pair</h2>
            <button type="button" className="btn" onClick={() => void c.query.refetch()}>
              Refresh
            </button>
          </div>
          <p className="muted">
            Native → learning, most users first. The catalog (all levels) and the cards of {levels}{' '}
            in its latest generation, by model; Generate makes what is missing or another
            model&apos;s, with the max above (a new catalog asks first). Remake makes every card of
            the levels again. Cards and Images also make older generations users are still on, so a
            run may hold a few more.
          </p>
          <Legend model={model} />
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
                <th>Pair</th>
                <th>Users</th>
                <th>Catalog</th>
                <th>Cards</th>
                <th>Images</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {c.rows.length === 0 ? (
                <tr>
                  <td colSpan={6}>
                    <span className="muted">No language pairs match these filters.</span>
                  </td>
                </tr>
              ) : (
                c.rows.map((r) => (
                  <tr key={r.key}>
                    <td>
                      {r.native} → {r.learning}
                    </td>
                    <td>
                      <UsersBar users={r.users} max={maxUsers} />
                    </td>
                    <td>
                      <span className="course-cell-run">
                        <CatalogBox r={r} model={model} />
                        {r.catalog !== 'current' && (
                          <CourseRunButton r={r} kind="catalog" gen={gen} textModel={model} />
                        )}
                      </span>
                    </td>
                    <td>
                      <span className="course-cell-run">
                        <CardsBar r={r} model={model} />
                        {r.missing + r.older > 0 && (
                          <CourseRunButton r={r} kind="cards" gen={gen} textModel={model} />
                        )}
                      </span>
                    </td>
                    <td>
                      <span className="course-cell-run">
                        <span className="course-bar-num">
                          {r.total ? `${fmt(r.images)}/${fmt(r.current + r.older)}` : '—'}
                        </span>
                        {r.current + r.older > r.images && (
                          <CourseRunButton r={r} kind="images" gen={gen} textModel={model} />
                        )}
                      </span>
                    </td>
                    <td>
                      {r.total > 0 && <CourseRunButton r={r} kind="remake" gen={gen} textModel={model} />}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
