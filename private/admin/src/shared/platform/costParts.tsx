import type { ReactNode } from 'react'
import { Bar } from 'react-chartjs-2'
import { CURRENT } from '../../lib/route'
import { useResolvedCssVar } from '../../lib/theme'
import { RangeSwitch } from './RangeSwitch'
import { dayLabel, daysHint, findApp, googleMoney, googleUnit, int, stackedBars, type Google, type GoogleKind } from './costsData'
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

/** Horizontal bars, one per row, as long as its cost against the largest. */
export function CostBars({ rows }: { rows: { name: string; color: string; value: number; text: string }[] }) {
  const max = Math.max(0.01, ...rows.map((r) => r.value))
  return (
    <div className="cost-bars">
      {rows.map((r, i) => (
        <div key={`${r.name}:${i}`} className="cost-row">
          <span className="cost-name" title={r.name}>
            {r.name}
          </span>
          <div className="cost-track">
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

/** Cost per UTC day, stacked by feature or service. */
export function DailyCostChart({
  title,
  unit,
  days,
  byKey,
  format,
}: {
  title: string
  unit: string
  days: string[]
  byKey: Record<string, [string, number][]>
  format: (v: number) => string
}) {
  const ink = useResolvedCssVar('--muted', '#8b95a8')
  const grid = useResolvedCssVar('--border', '#252b38')
  const bars = stackedBars(byKey)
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

/**
 * Google Cloud for the current app: its non-AI services under Hosting, its AI services under AI.
 * The caller decides whether it is shown (costsData googleShown).
 */
export function GoogleCosts({ data, error, kind }: { data?: Google; error?: string; kind: GoogleKind }) {
  const ai = kind === 'ai'
  const name = ai ? 'Google AI' : 'Google Cloud'
  const sub = ai ? 'Gemini, Vertex AI, speech and other AI services' : 'Firebase, Cloud Run, storage and other services'
  if (error || !data) return <ProviderPanel name={name} sub={sub} error={`Could not load Google billing: ${error ?? 'no answer'}`} />
  const failed = data.errors.length ? `Google billing: ${data.errors.join('; ')}` : undefined
  const app = data.connected ? findApp(data.apps, CURRENT.slug) : undefined
  if (!app) return <ProviderPanel name={name} sub={sub} error={failed} />
  const fmt = (v: number) => googleMoney(v, data.currency, data.fx)
  const days = data.days.length
  const services = new Set(app.breakdown.map((r) => r.service)).size
  return (
    <>
      <ProviderPanel name={name} sub={sub} error={failed}>
        <Figures
          items={[
            { label: ai ? 'Google AI cost' : 'Google Cloud cost', value: fmt(app.cost), hint: daysHint(days) },
            { label: 'Per day', value: fmt(app.cost / Math.max(1, days)), hint: 'average' },
            { label: 'Services', value: int(services), hint: 'with cost in this range' },
          ]}
        />
      </ProviderPanel>
      <DailyCostChart title="Cost per day, by service" unit={googleUnit(data.currency)} days={data.days} byKey={app.dailyByService} format={fmt} />
      <section className="panel">
        <PanelTitle title="By service and SKU" aside={data.days.length ? `${data.days[0]} – ${data.days[data.days.length - 1]}` : undefined} />
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Service</th>
                <th>SKU</th>
                <th className="lfd-right">Cost</th>
              </tr>
            </thead>
            <tbody>
              {app.breakdown.length === 0 && (
                <tr>
                  <td colSpan={3} className="muted">
                    No cost in this range
                  </td>
                </tr>
              )}
              {app.breakdown.map((r) => (
                <tr key={`${r.service}:${r.sku}`}>
                  <td>{r.service}</td>
                  <td className="muted">{r.sku}</td>
                  <td className="num">{fmt(r.cost)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <CostNote>From Google's billing export: cost after credits (free tier, promotions). Google exports with a delay of several hours.</CostNote>
      </section>
    </>
  )
}
