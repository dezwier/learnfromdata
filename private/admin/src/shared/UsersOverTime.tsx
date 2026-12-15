import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Line } from 'react-chartjs-2'
import { ChartStatus } from '../components/ChartStatus'
import { apiFetch } from '../lib/api'
import { chartTheme } from '../lib/chartTheme'
import { adminPath } from './adminApi'
import { runningTotal } from './usersData'

const RANGES = [
  { days: 30, label: '30 days' },
  { days: 90, label: '90 days' },
  { days: 365, label: '1 year' },
] as const

/** Users over time: everyone so far, or sign-ups per day (lfd-admin users/over-time). On Analytics. */
export function UsersOverTime() {
  const [days, setDays] = useState<number>(30)
  const [cumulative, setCumulative] = useState(true)

  const overTime = useQuery({
    queryKey: ['lfd-admin', 'users-over-time', days],
    queryFn: () =>
      apiFetch<{ buckets: { date: string; count: number }[]; before: number }>(adminPath(`users/over-time?days=${days}`)),
  })

  const lineData = useMemo(() => {
    const buckets = overTime.data?.buckets ?? []
    const daily = buckets.map((b) => b.count)
    return {
      labels: buckets.map((b) => b.date),
      datasets: [
        {
          label: cumulative ? 'Users' : 'Sign-ups',
          data: cumulative ? runningTotal(overTime.data?.before ?? 0, daily) : daily,
          borderColor: chartTheme.line.borderColor,
          backgroundColor: chartTheme.line.backgroundColor,
          tension: 0.15,
          fill: true,
          pointRadius: 0,
        },
      ],
    }
  }, [overTime.data, cumulative])

  const signUps = (overTime.data?.buckets ?? []).reduce((n, b) => n + b.count, 0)
  const rangeLabel = RANGES.find((r) => r.days === days)?.label ?? `${days} days`
  const summary = !overTime.data
    ? 'Users over time (UTC).'
    : cumulative
      ? `${overTime.data.before + signUps} users, ${signUps} joined in the last ${rangeLabel}.`
      : `${signUps} new users in the last ${rangeLabel}, per day (UTC).`

  return (
      <section className="panel">
        <div className="lfd-head">
          <div>
            <h2>Users over time</h2>
            <p className="muted">{summary}</p>
          </div>
        </div>
        <div className="lfd-controls">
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
            <input type="checkbox" checked={cumulative} onChange={(e) => setCumulative(e.target.checked)} />
            Cumulative
          </label>
        </div>
        <div className="chart-wrap">
          <ChartStatus loading={overTime.isLoading} error={overTime.error?.message}>
            <Line
              data={lineData}
              options={{
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                  x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 5 } },
                  y: { beginAtZero: !cumulative, grid: { display: false }, ticks: { precision: 0 } },
                },
              }}
            />
          </ChartStatus>
        </div>
      </section>
  )
}
