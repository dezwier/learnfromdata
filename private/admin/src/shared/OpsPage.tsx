import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '../lib/api'
import { adminPath } from './adminApi'
import { STATUSES, formatDuration, queueRows, runState, type Ops, type Run } from './opsData'

const STATE_LABEL = { ok: 'OK', failed: 'Failed', running: 'Running', never: 'Never ran' } as const

function when(value: string | null | undefined): string {
  return value ? value.slice(0, 16).replace('T', ' ') : '—'
}

/** Is the app keeping up? Its job queue, scheduled jobs and own figures (lfd-admin GET ops). */
export function OpsPage() {
  const ops = useQuery({
    queryKey: ['lfd-admin', 'ops'],
    queryFn: () => apiFetch<Ops>(adminPath('ops')),
    refetchInterval: 30_000,
  })
  const data = ops.data
  const { rows, total } = queueRows(data?.queue ?? null)

  return (
    <div className="lfd-page">
      <section className="panel">
        <div className="chart-panel-header">
          <div className="chart-panel-header-text">
            <h2>Is the app keeping up?</h2>
            <p className="muted">Jobs in the queue per kind. Refreshes every 30 seconds.</p>
          </div>
          <button type="button" className="btn" onClick={() => void ops.refetch()}>
            Refresh
          </button>
        </div>
        {ops.error && <p className="error">{ops.error.message}</p>}
        {ops.isLoading && <p className="muted">Loading…</p>}
        {data && data.figures.length > 0 && (
          <div className="lfd-figures">
            {data.figures.map((f) => (
              <div key={f.label} className="lfd-figure">
                <span className="lfd-figure-label">{f.label}</span>
                <span className="lfd-figure-value">{f.value}</span>
                {f.hint && <span className="muted">{f.hint}</span>}
              </div>
            ))}
          </div>
        )}
        {data && data.queue === null && <p className="muted">This app has no job queue.</p>}
        {data && data.queue !== null && rows.length === 0 && <p className="muted">No jobs in the queue.</p>}
        {rows.length > 0 && (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Kind</th>
                  {STATUSES.map((s) => (
                    <th key={s} className="num">
                      {s[0].toUpperCase() + s.slice(1)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...rows, ...(rows.length > 1 && total ? [total] : [])].map((r) => (
                  <tr key={r.kind} className={r.kind === 'All' ? 'lfd-total' : undefined}>
                    <td>{r.kind}</td>
                    {STATUSES.map((s) => (
                      <td key={s} className={s === 'failed' && r[s] > 0 ? 'num error' : 'num'}>
                        {r[s]}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {data && data.failed.length > 0 && (
        <section className="panel">
          <h2>Latest failed jobs</h2>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>When</th>
                  <th>Kind</th>
                  <th>About</th>
                  <th>Error</th>
                </tr>
              </thead>
              <tbody>
                {data.failed.map((j) => (
                  <tr key={j.id}>
                    <td className="col-created">{when(j.finished_at)}</td>
                    <td>{j.kind}</td>
                    <td>{j.subject ?? '—'}</td>
                    <td className="lfd-wrap">
                      {j.error_code ? `${j.error_code}: ` : ''}
                      {j.error ?? '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section className="panel">
        <h2>Scheduled jobs</h2>
        {data && data.scheduled === null && <p className="muted">This app has no scheduled jobs.</p>}
        {data && data.scheduled && data.scheduled.length > 0 && (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Job</th>
                  <th>Schedule (UTC)</th>
                  <th>Last run</th>
                  <th>Took</th>
                  <th>Last 7 days</th>
                </tr>
              </thead>
              <tbody>
                {data.scheduled.map((job) => {
                  const state = runState(job.last_run)
                  return (
                    <tr key={job.id}>
                      <td>
                        {job.id}
                        {!job.enabled && <span className="muted"> (off)</span>}
                      </td>
                      <td>
                        <code>{job.schedule}</code>
                      </td>
                      <td className={state === 'failed' ? 'error' : undefined}>
                        {STATE_LABEL[state]}
                        {job.last_run && <span className="muted"> {when(job.last_run.started_at)}</span>}
                      </td>
                      <td>{formatDuration(job.last_run?.duration_s)}</td>
                      <td>
                        <RunStrip runs={job.runs} />
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  )
}

function RunStrip({ runs }: { runs: Run[] }) {
  if (runs.length === 0) return <span className="muted">No runs</span>
  return (
    <span className="lfd-runs" aria-label={`${runs.length} runs`}>
      {[...runs].reverse().map((r, i) => {
        const state = runState(r)
        return (
          <span
            key={i}
            className={`lfd-run lfd-run--${state}`}
            title={`${when(r.started_at)}: ${STATE_LABEL[state]}, ${formatDuration(r.duration_s)}${r.summary ? `. ${r.summary}` : ''}`}
          />
        )
      })}
    </span>
  )
}
