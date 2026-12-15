import type { ReactNode } from 'react'
import { Bar } from 'react-chartjs-2'
import { useResolvedCssVar } from '../../lib/theme'
import { RangeSwitch } from './RangeSwitch'
import { dayLabel, type BarSeries } from './costsData'
import { fxNote, type Fx, type RangeId } from './platformData'

/** A Costs view's first panel: its title, what it shows, the range, and how dollars become euros. */
export function CostsHead({
  title,
  description,
  range,
  onRange,
  fx,
  loading,
}: {
  title: string
  description: ReactNode
  range: RangeId
  onRange: (r: RangeId) => void
  fx?: Fx
  loading: boolean
}) {
  return (
    <section className="panel">
      <div className="lfd-head">
        <div>
          <h2>{title}</h2>
          <p className="muted">{description}</p>
        </div>
        <RangeSwitch range={range} onChange={onRange} />
      </div>
      {fx && <p className="muted cost-note">{fxNote(fx)}</p>}
      {loading && <p className="muted cost-note">Loading…</p>}
    </section>
  )
}

/** A provider's first panel: its name, what it is, a failure, then its figures. */
export function ProviderPanel({ name, sub, error, children }: { name: string; sub: ReactNode; error?: string; children?: ReactNode }) {
  return (
    <section className="panel">
      <div className="cost-provider">
        <h2>{name}</h2>
        <span className="muted">{sub}</span>
      </div>
      {error && <p className="error">{error}</p>}
      {children}
    </section>
  )
}

export type Figure = { label: string; value: string; hint?: string }

export function Figures({ items }: { items: Figure[] }) {
  return (
    <div className="lfd-figures">
      {items.map((f) => (
        <div key={f.label} className="lfd-figure">
          <span className="lfd-figure-label">{f.label}</span>
          <span className="lfd-figure-value">{f.value}</span>
          {f.hint && <span className="lfd-figure-hint">{f.hint}</span>}
        </div>
      ))}
    </div>
  )
}

/** A panel's title, with a muted unit or range beside it. */
export function PanelTitle({ title, aside }: { title: string; aside?: ReactNode }) {
  return (
    <h2>
      {title} {aside && <span className="muted platform-unit">{aside}</span>}
    </h2>
  )
}

/** Horizontal bars, one per row, as long as its cost against the largest; a projection, when
 * given, as a faint bar behind it. */
export function CostBars({ rows }: { rows: { name: string; color: string; value: number; projected?: number; text: string }[] }) {
  const max = Math.max(0.01, ...rows.map((r) => Math.max(r.value, r.projected ?? 0)))
  return (
    <div className="cost-bars">
      {rows.map((r, i) => (
        <div key={`${r.name}:${i}`} className="cost-row">
          <span className="cost-name" title={r.name}>
            {r.name}
          </span>
          <div className="cost-track">
            {r.projected != null && (
              <div className="cost-bar cost-bar--projected" style={{ width: `${(Math.max(0, r.projected) / max) * 100}%`, background: r.color }} />
            )}
            <div className="cost-bar" style={{ width: `${(Math.max(0, r.value) / max) * 100}%`, background: r.color }} />
          </div>
          <span className="cost-val">{r.text}</span>
        </div>
      ))}
    </div>
  )
}

export function CostNote({ children }: { children: ReactNode }) {
  return <p className="muted cost-note">{children}</p>
}

/** All apps: a table row that heads an app's rows, its dot in its own colour (none: what is no app's). */
export function AppRow({
  app,
  span,
  aside,
  muted,
  children,
}: {
  app: { name: string; color?: string }
  span: number
  aside?: string
  muted?: boolean
  children?: ReactNode
}) {
  return (
    <tr className="cost-app-row">
      <td colSpan={span} className={muted ? 'muted' : undefined}>
        {app.color && <span className="cost-dot" style={{ background: app.color }} />}
        {app.name}
        {aside && <span className="muted"> · {aside}</span>}
      </td>
      {children}
    </tr>
  )
}

/** Cost per UTC day, stacked by feature, service or app (costsData stackedBars, googleAppBars, llmAppBars). */
export function DailyCostChart({
  title,
  unit,
  days,
  bars,
  format,
}: {
  title: string
  unit: string
  days: string[]
  bars: BarSeries[]
  format: (v: number) => string
}) {
  const ink = useResolvedCssVar('--muted', '#8b95a8')
  const grid = useResolvedCssVar('--border', '#252b38')
  return (
    <section className="panel">
      <PanelTitle title={title} aside={unit} />
      <div className="chart-wrap platform-chart">
        <Bar
          data={{
            labels: days.map(dayLabel),
            datasets: bars.map((b) => ({ label: b.label, data: b.values, backgroundColor: b.color, borderRadius: 3 })),
          }}
          options={{
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            interaction: { mode: 'index', intersect: false },
            scales: {
              x: { stacked: true, ticks: { color: ink, maxTicksLimit: 10 }, grid: { display: false } },
              y: { stacked: true, beginAtZero: true, ticks: { color: ink, callback: (v) => format(Number(v)) }, grid: { color: grid } },
            },
            plugins: {
              legend: { labels: { color: ink, boxWidth: 10, boxHeight: 10 } },
              tooltip: { callbacks: { label: (item) => ` ${item.dataset.label}: ${format(item.parsed.y ?? 0)}` } },
            },
          }}
        />
      </div>
    </section>
  )
}
