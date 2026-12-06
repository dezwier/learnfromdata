import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '../lib/api'
import { adminPath } from './adminApi'
import { STATUSES, formatDuration, queueRows, runState, type Ops, type Run } from './opsData'

/** Columns left out on a phone, to keep the queue table on one screen. */
const HIDDEN_ON_PHONE = new Set(['completed', 'cancelled'])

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
        <div className="lfd-head">
          <div>
            <h2>Is the app keeping up?</h2>
            <p className="muted">Refreshes every 30 seconds.</p>
          </div>
          <button type="button" className="btn btn-sm" onClick={() => void ops.refetch()}>
            Refresh
          </button>
        </div>
        {ops.error && <p className="error">{ops.error.message}</p>}
        {ops.isLoading && <p className="muted">Loading…</p>}
        {data && data.figures.length > 0 && (
          <div className="lfd-figures">
            {data.figures.map((f, i) => (
              <div key={`${f.label}-${i}`} className="lfd-figure">
                <span className="lfd-figure-label">{f.label}</span>
                <span className="lfd-figure-value">{f.value}</span>
                {f.hint && <span className="lfd-figure-hint">{f.hint}</span>}
              </div>
            ))}
          </div>
        )}
        <h3 className="lfd-subhead">Job queue</h3>
        {data && data.queue === null && <p className="muted">This app has no job queue.</p>}
        {data && data.queue !== null && rows.length === 0 && <p className="muted">No jobs in the queue.</p>}
        {rows.length > 0 && (
          <div className="table-wrap">
            <table className="data-table lfd-queue">
              <thead>
                <tr>
                  <th>Kind</th>
                  {STATUSES.map((s) => (
                    <th key={s} className={HIDDEN_ON_PHONE.has(s) ? 'num col-hide-mobile' : 'num'}>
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
                      <td
                        key={s}
                        className={[
                          'num',
                          HIDDEN_ON_PHONE.has(s) ? 'col-hide-mobile' : '',
                          s === 'failed' && r[s] > 0 ? 'error' : '',
                          r[s] === 0 ? 'lfd-zero' : '',
                        ].join(' ')}
                      >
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
          <ul className="lfd-list">
            {data.failed.map((j) => (
              <li key={j.id}>
                <div className="lfd-list-top">
                  <span>
                    <strong>{j.kind}</strong>
                    {j.subject && <span className="muted"> · {j.subject}</span>}
                  </span>
                  <span className="muted lfd-nowrap">{when(j.finished_at)}</span>
                </div>
                <div className="lfd-list-detail error">
                  {j.error_code ? `${j.error_code}: ` : ''}
                  {j.error ?? 'No error message'}
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="panel">
        <h2>Scheduled jobs</h2>
        {data && data.scheduled === null && <p className="muted">This app has no scheduled jobs.</p>}
        {data && data.scheduled && data.scheduled.length > 0 && (
          <ul className="lfd-list">
            {data.scheduled.map((job) => {
              const state = runState(job.last_run)
              return (
                <li key={job.id} className={job.enabled ? undefined : 'lfd-off'}>
                  <div className="lfd-list-top">
                    <span>
                      <strong>{job.id}</strong>
                      {!job.enabled && <span className="muted"> · off</span>}
                    </span>
                    <span className={`lfd-pill lfd-pill--${state}`}>{STATE_LABEL[state]}</span>
                  </div>
                  <div className="lfd-list-meta muted">
                    <code>{job.schedule}</code> UTC
                    {job.last_run && (
                      <>
                        {' · '}last {when(job.last_run.started_at)}, took {formatDuration(job.last_run.duration_s)}
                      </>
                    )}
                  </div>
                  <RunStrip runs={job.runs} />
                </li>
              )
            })}
          </ul>
        )}
      </section>
    </div>
  )
}

function RunStrip({ runs }: { runs: Run[] }) {
  if (runs.length === 0) return <span className="muted lfd-runs-none">No runs in the last 7 days</span>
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
