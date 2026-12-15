import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Line } from 'react-chartjs-2'
import { appFor } from '../apps'
import { ChartStatus } from '../components/ChartStatus'
import { FilterSidebar } from '../components/FilterSidebar'
import { ApiError, apiFetch } from '../lib/api'
import { chartTheme } from '../lib/chartTheme'
import { CURRENT } from '../lib/route'
import { adminPath } from './adminApi'
import { UsersOverTime } from './UsersOverTime'
import { change, percent, type Active, type EventList, type Retention } from './analyticsData'

const RANGES = [
  { days: 30, label: '30 days' },
  { days: 90, label: '90 days' },
  { days: 365, label: '1 year' },
] as const

const notFound = (count: number, error: Error) => !(error instanceof ApiError && error.status === 404) && count < 2

type View = 'users' | 'app'

const viewKey = () => `lfd-admin-analytics-view:${CURRENT.slug}`

function savedView(): View {
  try {
    return localStorage.getItem(viewKey()) === 'app' ? 'app' : 'users'
  } catch {
    return 'users'
  }
}

/**
 * Analytics. With an app's own section (AdminApp.analyticsSection, Talivo's Learning) a sidebar,
 * as on Cards, switches between Users (the shared panels) and that section, which puts the switch
 * at the top of its own sidebar; the choice is kept per app. Without one, just the shared panels.
 */
export function AnalyticsPage() {
  const section = appFor(CURRENT.slug)?.analyticsSection
  const [view, setView] = useState<View>(savedView)
  if (!section) return <SharedPanels />

  function choose(next: View) {
    setView(next)
    try {
      localStorage.setItem(viewKey(), next)
    } catch {
      // Private mode: the choice lasts until the page reloads.
    }
  }

  const options: { id: View; label: string }[] = [
    { id: 'users', label: 'Users' },
    { id: 'app', label: section.title },
  ]
  const switcher = (
    <div className="learn-filter-field">
      <span>Show</span>
      <div className="scope-toggle cards-level-toggle" role="group" aria-label="Show">
        {options.map((o) => (
          <button
            key={o.id}
            type="button"
            className={view === o.id ? 'scope-toggle-btn active' : 'scope-toggle-btn'}
            aria-pressed={view === o.id}
            onClick={() => choose(o.id)}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  )

  if (view === 'app') {
    const Section = section.component
    return <Section switcher={switcher} />
  }
  return (
    <div className="analytics learn-layout">
      <FilterSidebar>{switcher}</FilterSidebar>
      <div className="learn-charts-main">
        <SharedPanels />
      </div>
    </div>
  )
}

/** How the app is used (lfd-admin analytics, from lfd-analytics): users, active people, retention, events. */
function SharedPanels() {
  const [days, setDays] = useState<number>(30)
  const [signedIn, setSignedIn] = useState(false)
  const [eventDays, setEventDays] = useState<7 | 30>(7)

  const active = useQuery({
    queryKey: ['lfd-admin', 'analytics', 'active', days, signedIn],
    queryFn: () => apiFetch<Active>(adminPath(`analytics/active?days=${days}&signed_in=${signedIn}`)),
    retry: notFound,
  })
  const retention = useQuery({
    queryKey: ['lfd-admin', 'analytics', 'retention'],
    queryFn: () => apiFetch<Retention>(adminPath('analytics/retention?weeks=8')),
    enabled: active.isSuccess,
  })
  const events = useQuery({
    queryKey: ['lfd-admin', 'analytics', 'events', eventDays],
    queryFn: () => apiFetch<EventList>(adminPath(`analytics/events?days=${eventDays}`)),
    enabled: active.isSuccess,
  })

  const lineData = useMemo(() => {
    const buckets = active.data?.buckets ?? []
    return {
      labels: buckets.map((b) => b.date),
      datasets: [
        {
          label: 'Active people',
          data: buckets.map((b) => b.users),
          borderColor: chartTheme.line.borderColor,
          backgroundColor: chartTheme.line.backgroundColor,
          tension: 0.15,
          fill: true,
          pointRadius: 0,
        },
      ],
    }
  }, [active.data])

  if (active.error instanceof ApiError && active.error.status === 404) {
    return (
      <div className="lfd-page">
        <UsersOverTime />
        <section className="panel">
          <p className="muted">
            This app doesn't record analytics yet. See learnfromdata shared/analytics/SPEC.md: a table, the events
            endpoint, and <code>lfd_analytics</code> in the app.
          </p>
        </section>
      </div>
    )
  }

  const a = active.data
  const figures = a
    ? [
        { label: 'Today', value: a.dau, hint: 'active people (UTC day)' },
        { label: 'Last 7 days', value: a.wau, hint: 'active people' },
        { label: 'Last 30 days', value: a.mau, hint: 'active people' },
        { label: 'Stickiness', value: percent(a.stickiness), hint: 'today ÷ last 30 days' },
      ]
    : []
  const cohorts = retention.data?.cohorts ?? []
  const maxWeeks = cohorts.reduce((n, c) => Math.max(n, c.shares.length), 0)
  const eventItems = events.data?.items ?? []

  return (
    <div className="lfd-page">
      <UsersOverTime />
      <section className="panel">
        <div className="lfd-head">
          <div>
            <h2>Active people</h2>
            <p className="muted">
              Everyone who opened the app or did anything that counts, per day (UTC).
              {signedIn ? ' Signed-in people only.' : ' Before sign-in, an install counts as a person.'}
            </p>
          </div>
        </div>
        {figures.length > 0 && (
          <div className="lfd-figures">
            {figures.map((f) => (
              <div key={f.label} className="lfd-figure">
                <span className="lfd-figure-label">{f.label}</span>
                <span className="lfd-figure-value">{f.value}</span>
                <span className="lfd-figure-hint">{f.hint}</span>
              </div>
            ))}
          </div>
        )}
        <div className="lfd-controls" style={{ marginTop: 12 }}>
          <div className="lfd-seg" role="group" aria-label="Range">
            {RANGES.map((r) => (
              <button
                key={r.days}
                type="button"
                className={r.days === days ? 'active' : undefined}
                aria-pressed={r.days === days}
                onClick={() => setDays(r.days)}
              >
                {r.label}
              </button>
            ))}
          </div>
          <label className="lfd-check">
            <input type="checkbox" checked={signedIn} onChange={(e) => setSignedIn(e.target.checked)} />
            Signed in only
          </label>
        </div>
        <div className="chart-wrap">
          <ChartStatus loading={active.isLoading} error={active.error?.message}>
            <Line
              data={lineData}
              options={{
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                  x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 5 } },
                  y: { beginAtZero: true, grid: { display: false }, ticks: { precision: 0 } },
                },
              }}
            />
          </ChartStatus>
        </div>
      </section>

      <section className="panel">
        <div className="lfd-head">
          <div>
            <h2>Coming back</h2>
            <p className="muted">
              People by the week they first used the app (Monday to Sunday, UTC), and the share who used it again in each
              week after. The latest week is still filling in.
            </p>
          </div>
        </div>
        {retention.error && <p className="error">{retention.error.message}</p>}
        {retention.isLoading ? (
          <p className="muted">Loading…</p>
        ) : cohorts.every((c) => c.size === 0) ? (
          <p className="muted">No one yet.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table lfd-cohorts">
              <thead>
                <tr>
                  <th>First week</th>
                  <th className="lfd-right">People</th>
                  {Array.from({ length: maxWeeks }, (_, n) => (
                    <th key={n} className="lfd-right">
                      {n === 0 ? 'Week 0' : `+${n}`}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cohorts.map((c) => (
                  <tr key={c.week}>
                    <td className="lfd-nowrap">
                      {c.week}
                      {!c.complete && <span className="lfd-badge">this week</span>}
                    </td>
                    <td className="lfd-right">{c.size}</td>
                    {Array.from({ length: maxWeeks }, (_, n) => {
                      const share = c.shares[n]
                      if (share === undefined) return <td key={n} />
                      if (share === null || c.size === 0) return <td key={n} className="lfd-right lfd-zero">—</td>
                      return (
                        <td
                          key={n}
                          className="lfd-right lfd-heat"
                          style={{ ['--share' as string]: String(share) }}
                          title={`${Math.round(share * c.size)} of ${c.size}`}
                        >
                          {percent(share)}
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="panel">
        <div className="lfd-head">
          <div>
            <h2>Events</h2>
            <p className="muted">What people did, compared with the {eventDays} days before.</p>
          </div>
          <div className="lfd-seg" role="group" aria-label="Period">
            {([7, 30] as const).map((d) => (
              <button
                key={d}
                type="button"
                className={d === eventDays ? 'active' : undefined}
                aria-pressed={d === eventDays}
                onClick={() => setEventDays(d)}
              >
                {d} days
              </button>
            ))}
          </div>
        </div>
        {events.error && <p className="error">{events.error.message}</p>}
        {events.isLoading ? (
          <p className="muted">Loading…</p>
        ) : eventItems.length === 0 ? (
          <p className="muted">No events yet.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Event</th>
                  <th className="lfd-right">People</th>
                  <th className="lfd-right">Times</th>
                  <th className="lfd-right col-hide-mobile">Before</th>
                  <th className="lfd-right">Change</th>
                </tr>
              </thead>
              <tbody>
                {eventItems.map((e) => {
                  const c = change(e.users, e.prev_users)
                  return (
                    <tr key={e.name}>
                      <td>
                        <code>{e.name}</code>
                      </td>
                      <td className="lfd-right">{e.users}</td>
                      <td className="lfd-right">{e.count}</td>
                      <td className="lfd-right col-hide-mobile lfd-muted-cell">{e.prev_users}</td>
                      <td className={`lfd-right ${c.cls}`}>{c.text}</td>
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
