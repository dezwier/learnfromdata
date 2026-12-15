import { useMemo, useState } from 'react'
import { Line } from 'react-chartjs-2'
import { ChartStatus } from '../../components/ChartStatus'
import { FilterSidebar } from '../../components/FilterSidebar'
import { CURRENT } from '../../lib/route'
import { useResolvedCssVar } from '../../lib/theme'
import type { ViewProps } from '../../sections'
import { RangeSwitch } from './RangeSwitch'
import {
  SERVICE_COLORS,
  avg,
  last,
  num,
  peak,
  serviceLabel,
  tickLabel,
  usePlatformRange,
  useUsage,
  type Measure,
  type RangeId,
  type Series,
  type ServiceUsage,
  MEASURES,
} from './platformData'

const CHARTS: { measure: Measure; title: string; unit: string }[] = [
  { measure: 'CPU_USAGE', title: 'CPU', unit: 'vCPU' },
  { measure: 'MEMORY_USAGE_GB', title: 'Memory', unit: 'GB' },
  { measure: 'DISK_USAGE_GB', title: 'Volume', unit: 'GB' },
  { measure: 'NETWORK_TX_GB', title: 'Egress', unit: 'GB' },
]

/** One line on the charts and one table row: a service (one app) or an app (all apps). */
type Line = { key: string; label: string; color: string; environment: string; series: Series }

const ENV = (s: ServiceUsage) => s.environment || 'other'

/** The services' series added up, point by point (an app's line over all apps). */
function sumSeries(services: ServiceUsage[]): Series {
  const out = {} as Series
  for (const m of MEASURES) {
    const by = new Map<number, number>()
    for (const s of services) for (const [ts, v] of s.series[m] ?? []) by.set(ts, (by.get(ts) ?? 0) + v)
    out[m] = [...by.entries()].sort((a, b) => a[0] - b[0])
  }
  return out
}

function ResourceChart({
  lines,
  measure,
  title,
  unit,
  range,
  loading,
  error,
}: {
  lines: Line[]
  measure: Measure
  title: string
  unit: string
  range: RangeId
  loading: boolean
  error?: string
}) {
  const ink = useResolvedCssVar('--muted', '#8b95a8')
  const grid = useResolvedCssVar('--border', '#252b38')
  const datasets = useMemo(
    () =>
      lines
        .filter((l) => l.series[measure]?.some(([, v]) => v > 0))
        .map((l) => ({
          label: l.label,
          data: l.series[measure].map(([x, y]) => ({ x, y })),
          borderColor: l.color,
          backgroundColor: l.color,
          borderWidth: 1.6,
          pointRadius: 0,
          tension: 0.25,
        })),
    [lines, measure],
  )
  // Pin the time axis to the data, or Chart.js rounds it out to a "nice" start well before it.
  const xs = datasets.flatMap((d) => (d.data.length ? [d.data[0].x, d.data[d.data.length - 1].x] : []))
  return (
    <section className="panel">
      <h2>
        {title} <span className="muted platform-unit">{unit}</span>
      </h2>
      <div className="chart-wrap platform-chart">
        <ChartStatus
          loading={loading}
          error={error}
          empty={!loading && !error && datasets.length === 0 ? `No ${title.toLowerCase()} in this range.` : undefined}
        >
          <Line
            data={{ datasets }}
            options={{
              responsive: true,
              maintainAspectRatio: false,
              animation: false,
              parsing: false,
              interaction: { mode: 'index', intersect: false },
              scales: {
                x: {
                  type: 'linear',
                  min: xs.length ? Math.min(...xs) : undefined,
                  max: xs.length ? Math.max(...xs) : undefined,
                  ticks: {
                    color: ink,
                    maxTicksLimit: 7,
                    callback: (v) => tickLabel(Number(v), range),
                  },
                  grid: { color: grid },
                },
                y: {
                  beginAtZero: true,
                  ticks: { color: ink },
                  grid: { color: grid },
                },
              },
              plugins: {
                legend: { labels: { color: ink, boxWidth: 10, boxHeight: 10 } },
                tooltip: {
                  callbacks: {
                    title: (items) => (items.length ? new Date(items[0].parsed.x! * 1000).toLocaleString() : ''),
                    label: (item) => ` ${item.dataset.label}: ${num(item.parsed.y, 3)} ${unit}`,
                  },
                },
              },
            }}
          />
        </ChartStatus>
      </div>
    </section>
  )
}

/** Monitoring → Resources: what the app's Railway services use (CPU, memory, volumes, egress),
 * in production by default; for "all", one line per app. */
export function ResourcesView({ nav }: ViewProps) {
  const [range, setRange] = usePlatformRange()
  const [env, setEnv] = useState('production')
  const usage = useUsage(range)
  const everyApp = CURRENT.slug === 'all'
  const apps = (usage.data?.apps ?? []).filter((a) => everyApp || a.slug === CURRENT.slug)
  const app = everyApp ? undefined : apps[0]
  const all = apps.flatMap((a) => a.services)
  const envs = [...new Set(all.map(ENV))].sort((a, b) =>
    a === 'production' ? -1 : b === 'production' ? 1 : a.localeCompare(b),
  )
  const keep = (list: ServiceUsage[]) => (env === '' ? list : list.filter((s) => ENV(s) === env))
  const services = keep(all)
  const lines: Line[] = everyApp
    ? apps
        .map((a) => ({
          key: a.slug,
          label: a.name,
          color: a.color,
          environment: '',
          series: sumSeries(keep(a.services)),
        }))
        .filter((l) => MEASURES.some((m) => l.series[m].length))
    : services.map((s, i) => ({
        key: `${s.name}:${s.environment}:${i}`,
        label: serviceLabel(s),
        color: SERVICE_COLORS[i % SERVICE_COLORS.length],
        environment: s.environment,
        series: s.series,
      }))
  const error = usage.error?.message
  const loading = usage.isPending

  const figures = [
    {
      label: 'CPU now',
      value: `${num(
        lines.reduce((s, x) => s + (last(x.series.CPU_USAGE) ?? 0), 0),
        2,
      )} vCPU`,
    },
    {
      label: 'Memory now',
      value: `${num(lines.reduce((s, x) => s + (last(x.series.MEMORY_USAGE_GB) ?? 0), 0))} GB`,
    },
    {
      label: 'Volumes',
      value: `${num(lines.reduce((s, x) => s + (last(x.series.DISK_USAGE_GB) ?? 0), 0))} GB`,
    },
    { label: 'Services', value: String(services.length) },
  ]

  const envOptions = [...envs.map((e) => ({ id: e, label: e[0].toUpperCase() + e.slice(1) })), { id: '', label: 'All' }]

  return (
    <div className="analytics learn-layout">
      <FilterSidebar nav={nav}>
        <div className="learn-filter-field">
          <span>Environment</span>
          <div className="scope-toggle" role="group" aria-label="Environment">
            {envOptions.map((o) => (
              <button
                key={o.id || 'all'}
                type="button"
                className={env === o.id ? 'scope-toggle-btn active' : 'scope-toggle-btn'}
                aria-pressed={env === o.id}
                onClick={() => setEnv(o.id)}
              >
                {o.label}
              </button>
            ))}
          </div>
        </div>
      </FilterSidebar>
      <div className="learn-charts-main">
        <div className="lfd-page">
          <section className="panel">
            <div className="lfd-head">
              <div>
                <h2>Resources</h2>
                <p className="muted">
                  What {everyApp ? 'every app' : `${app?.name ?? 'the app'}'s`} Railway services use
                  {app?.project ? ` (project ${app.project})` : ''}
                  {env ? `, in ${env}` : ', in every environment but pull requests'}.
                  {usage.data &&
                    ` Updated ${new Date(usage.data.generatedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}.`}
                </p>
              </div>
              <RangeSwitch range={range} onChange={setRange} />
            </div>
            {error && <p className="error">Could not read Railway: {error}</p>}
            {usage.data && apps.length === 0 && <p className="muted">Railway has nothing for this app.</p>}
            {apps.length > 0 && (
              <div className="lfd-figures">
                {figures.map((f) => (
                  <div key={f.label} className="lfd-figure">
                    <span className="lfd-figure-label">{f.label}</span>
                    <span className="lfd-figure-value">{f.value}</span>
                  </div>
                ))}
              </div>
            )}
          </section>
          <div className="platform-charts">
            {CHARTS.map((c) => (
              <ResourceChart key={c.measure} lines={lines} {...c} range={range} loading={loading} error={error} />
            ))}
          </div>
          {lines.length > 0 && (
            <section className="panel">
              <h2>{everyApp ? 'Apps' : 'Services'}</h2>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>{everyApp ? 'App' : 'Service'}</th>
                      {!everyApp && <th className="col-hide-mobile">Environment</th>}
                      <th className="lfd-right">CPU avg</th>
                      <th className="lfd-right">Memory avg</th>
                      <th className="lfd-right col-hide-mobile">Memory peak</th>
                      <th className="lfd-right">Volume</th>
                    </tr>
                  </thead>
                  <tbody>
                    {lines.map((s) => (
                      <tr key={s.key}>
                        <td>{everyApp ? s.label : s.label.replace(/ \(.*\)$/, '')}</td>
                        {!everyApp && <td className="muted col-hide-mobile">{s.environment || 'other'}</td>}
                        <td className="lfd-right">{num(avg(s.series.CPU_USAGE), 3)}</td>
                        <td className="lfd-right">{num(avg(s.series.MEMORY_USAGE_GB))} GB</td>
                        <td className="lfd-right col-hide-mobile">{num(peak(s.series.MEMORY_USAGE_GB))} GB</td>
                        <td className="lfd-right">
                          {last(s.series.DISK_USAGE_GB) ? `${num(last(s.series.DISK_USAGE_GB))} GB` : '–'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  )
}
