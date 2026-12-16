import { fmt } from '../cards/format'
import type { CourseOverviewState } from './hooks/useCourseOverview'

/** Per pair and level: cards by state, images, the catalog's model and generation, users. */
export function CourseTable({ c }: { c: CourseOverviewState }) {
  return (
    <section className="panel">
      <div className="chart-panel-header">
        <div className="chart-panel-header-text">
          <div className="chart-panel-header-title-row">
            <h2>Course cards</h2>
            <button type="button" className="btn" onClick={() => void c.query.refetch()}>
              Refresh
            </button>
          </div>
          <p className="muted">
            Per native→learning pair and CEFR: cards in the catalog, how many are current, older
            (another model&apos;s) or missing, and how many have an image.
          </p>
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
          <table className="data-table">
            <thead>
              <tr>
                <th>Pair</th>
                <th>CEFR</th>
                <th>Users</th>
                <th>Catalog</th>
                <th>Cards</th>
                <th>Current</th>
                <th>Older</th>
                <th>Missing</th>
                <th>Images</th>
              </tr>
            </thead>
            <tbody>
              {c.rows.length === 0 ? (
                <tr>
                  <td colSpan={9}>
                    <span className="muted">No pair+level rows match these filters.</span>
                  </td>
                </tr>
              ) : (
                c.rows.map((r) => (
                  <tr key={r.key}>
                    <td>{r.native} → {r.learning}</td>
                    <td>{r.cefr || '—'}</td>
                    <td>{fmt(r.users)}</td>
                    {r.noCatalog ? (
                      <>
                        <td className="muted">no catalog yet</td>
                        <td colSpan={5} />
                      </>
                    ) : (
                      <>
                        <td title={r.model || 'Model not recorded'}>
                          gen {r.generation}
                          {r.model && <span className="muted"> · {r.model}</span>}
                        </td>
                        <td>{fmt(r.total)}</td>
                        <td>{fmt(r.current)}</td>
                        <td>{fmt(r.older)}</td>
                        <td>{fmt(r.missing)}</td>
                        <td>{fmt(r.images)}</td>
                      </>
                    )}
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
