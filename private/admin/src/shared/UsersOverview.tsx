import { useMemo, useState, type ReactNode } from 'react'
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { Line } from 'react-chartjs-2'
import { ChartStatus } from '../components/ChartStatus'
import { ApiError, apiFetch } from '../lib/api'
import { adminPath } from './adminApi'
import { percent } from './analyticsData'
import {
  ACTIVE_PAGE,
  PERIODS,
  activeQuery,
  bucketLabel,
  defaultVisible,
  lineValues,
  moment,
  seriesColor,
  type ActiveUsers,
  type Overview,
  type Period,
} from './usersOverviewData'

/** An API from before users/overview: GET there is no route (404), or only users/{id}'s (405). */
const missing = (error: unknown) => error instanceof ApiError && (error.status === 404 || error.status === 405)

/**
 * Analytics > Users: one period, a figure and a line for each thing counted in it (lfd-admin
 * users/overview), and the users behind them (users/active). Cumulative draws every line as
 * its total so far in the period. `legacy` is shown in its place
 * for an app whose API does not have these yet.
 */
export function UsersOverview({ legacy }: { legacy: ReactNode }) {
  const [period, setPeriod] = useState<Period>('30')
  const [picked, setPicked] = useState<string[] | null>(null)
  const [cumulative, setCumulative] = useState(false)
  const [sort, setSort] = useState('last_active')
  const [dir, setDir] = useState<'asc' | 'desc'>('desc')
  const [page, setPage] = useState(0)

  const overview = useQuery({
    queryKey: ['lfd-admin', 'users-overview', period],
    queryFn: () => apiFetch<Overview>(adminPath(`users/overview?period=${period}`)),
    placeholderData: keepPreviousData,
    retry: (count, error) => !missing(error) && count < 2,
  })
  const people = useQuery({
    queryKey: ['lfd-admin', 'users-active', period, sort, dir, page],
    queryFn: () => apiFetch<ActiveUsers>(adminPath(`users/active?${activeQuery({ period, sort, dir, page })}`)),
    placeholderData: keepPreviousData,
    enabled: overview.isSuccess,
  })

  const series = useMemo(() => overview.data?.series ?? [], [overview.data])
  const visible = useMemo(() => picked ?? defaultVisible(series), [picked, series])
  const shown = series.filter((s) => visible.includes(s.key))
  const counts = shown.some((s) => s.axis === 'count')
  const persons = shown.some((s) => s.axis === 'people')

  const lineData = useMemo(
    () => ({
      labels: (overview.data?.labels ?? []).map(bucketLabel),
      datasets: series
        .map((s, i) => ({ s, color: seriesColor(i) }))
        .filter(({ s }) => visible.includes(s.key))
        .map(({ s, color }) => ({
          label: s.label,
          data: lineValues(s, cumulative),
          borderColor: color,
          backgroundColor: color,
          yAxisID: s.axis === 'people' ? 'y' : 'y1',
          borderDash: s.axis === 'people' ? undefined : [5, 3],
          borderWidth: 2,
          tension: 0.15,
          pointRadius: s.data.length > 31 ? 0 : 2,
        })),
    }),
    [overview.data, series, visible, cumulative],
  )

  if (missing(overview.error)) return <>{legacy}</>

  const words = PERIODS.find((p) => p.id === period)?.words ?? ''
  const hourly = overview.data?.unit === 'hour'
  const toggle = (key: string) =>
    setPicked(visible.includes(key) ? visible.filter((k) => k !== key) : [...visible, key])
  const pickPeriod = (id: Period) => {
    setPeriod(id)
    setPage(0)
  }
  const sortBy = (key: string) => {
    if (key === sort) setDir(dir === 'asc' ? 'desc' : 'asc')
    else {
      setSort(key)
      setDir('desc')
    }
    setPage(0)
  }
  const arrow = (key: string) => (key === sort ? (dir === 'asc' ? ' ↑' : ' ↓') : '')
  const header = (key: string, label: string, cls = 'lfd-right') => (
    <th key={key} className={cls}>
      <button type="button" className="th-sort" onClick={() => sortBy(key)}>
        {label}
        {arrow(key)}
      </button>
    </th>
  )

  const items = people.data?.items ?? []
  const labels = people.data?.labels ?? []
  const total = people.data?.total ?? 0
  const pages = Math.max(1, Math.ceil(total / ACTIVE_PAGE))
  const events = people.data?.has_analytics !== false

  return (
    <>
      <section className="panel">
        <div className="lfd-head">
          <div>
            <h2>Users</h2>
            <p className="muted">
              {cumulative ? 'The total so far in the period, by' : 'Per'} {hourly ? 'hour' : 'day'} (UTC). A figure
              shows or hides its line; dashed lines read on the right axis.
            </p>
          </div>
          <div className="lfd-seg" role="group" aria-label="Period">
            {PERIODS.map((p) => (
              <button
                key={p.id}
                type="button"
                className={p.id === period ? 'active' : undefined}
                aria-pressed={p.id === period}
                onClick={() => pickPeriod(p.id)}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>
        {series.length > 0 && (
          <div className="lfd-figures">
            {series.map((s, i) => {
              const on = visible.includes(s.key)
              return (
                <button
                  key={s.key}
                  type="button"
                  className={`lfd-figure lfd-figure--toggle${on ? '' : ' off'}`}
                  aria-pressed={on}
                  title={on ? 'Hide its line' : 'Show its line'}
                  onClick={() => toggle(s.key)}
                >
                  <span className="lfd-figure-label">
                    <span className="lfd-dot" style={{ background: seriesColor(i) }} />
                    {s.label}
                  </span>
                  <span className="lfd-figure-value">{s.total.toLocaleString('en')}</span>
                  <span className="lfd-figure-hint">{s.hint || words}</span>
                </button>
              )
            })}
            {overview.data && overview.data.stickiness !== null && (
              <div className="lfd-figure">
                <span className="lfd-figure-label">Stickiness</span>
                <span className="lfd-figure-value">{percent(overview.data.stickiness)}</span>
                <span className="lfd-figure-hint">active today ÷ last 30 days</span>
              </div>
            )}
          </div>
        )}
        <div className="lfd-controls" style={{ marginTop: 12, marginBottom: 0, justifyContent: 'flex-end' }}>
          <label className="lfd-check">
            <input type="checkbox" checked={cumulative} onChange={(e) => setCumulative(e.target.checked)} />
            Cumulative
          </label>
        </div>
        <div className="chart-wrap" style={{ marginTop: 8 }}>
          <ChartStatus
            loading={overview.isLoading}
            error={overview.error?.message}
            empty={overview.data && shown.length === 0 ? 'Pick a figure to draw its line.' : undefined}
          >
            <Line
              data={lineData}
              options={{
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                plugins: { legend: { display: false } },
                scales: {
                  x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: hourly ? 8 : 5 } },
                  y: { display: persons, beginAtZero: true, grid: { display: false }, ticks: { precision: 0 } },
                  y1: { display: counts, position: 'right', beginAtZero: true, grid: { display: false }, ticks: { precision: 0 } },
                },
              }}
            />
          </ChartStatus>
        </div>
      </section>

      <section className="panel">
        <div className="lfd-head">
          <div>
            <h2>The users in it</h2>
            <p className="muted">
              {people.data ? `${total.toLocaleString('en')} ${total === 1 ? 'user' : 'users'}` : 'Users'} who
              {events ? ' used the app, joined or learned' : ' joined or did something'} {words}, with what they did in
              that time (UTC).
            </p>
          </div>
        </div>
        {people.error && <p className="error">{people.error.message}</p>}
        {people.isLoading || overview.isLoading ? (
          <p className="muted">Loading…</p>
        ) : items.length === 0 ? (
          <p className="muted">No one {words}.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table lfd-users">
              <thead>
                <tr>
                  <th>User</th>
                  {header('created_at', 'Joined', 'lfd-right col-hide-mobile')}
                  {header('last_active', 'Last active')}
                  {events && <th className="lfd-right col-hide-mobile">Days</th>}
                  {events && header('events', 'Events', 'lfd-right col-hide-mobile')}
                  {labels.map((label) => header(label, label))}
                </tr>
              </thead>
              <tbody>
                {items.map((u) => (
                  <tr key={u.id}>
                    <td className="lfd-user lfd-user--wide" title={`ID ${u.id}`}>
                      <span className="lfd-user-name">{u.name ?? u.email ?? `User ${u.id}`}</span>
                      {u.new && <span className="lfd-badge">New</span>}
                      {u.is_premium && <span className="lfd-badge lfd-badge--premium">Premium</span>}
                      {u.name && u.email && <span className="lfd-user-email">{u.email}</span>}
                    </td>
                    <td className="lfd-right lfd-nowrap col-hide-mobile">{u.created_at?.slice(0, 10) ?? '—'}</td>
                    <td className="lfd-right lfd-nowrap">{moment(u.last_active)}</td>
                    {events && <td className="lfd-right col-hide-mobile">{u.active_days ?? '—'}</td>}
                    {events && <td className="lfd-right col-hide-mobile">{u.events ?? '—'}</td>}
                    {labels.map((label) => (
                      <td key={label} className={`lfd-right${u.activity[label] ? '' : ' lfd-zero'}`}>
                        {(u.activity[label] ?? 0).toLocaleString('en')}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {pages > 1 && (
          <div className="pager">
            <button type="button" className="btn" disabled={page === 0} onClick={() => setPage(page - 1)}>
              Previous
            </button>
            <span className="muted">
              Page {page + 1} of {pages}
            </span>
            <button type="button" className="btn" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>
              Next
            </button>
          </div>
        )}
      </section>
    </>
  )
}
