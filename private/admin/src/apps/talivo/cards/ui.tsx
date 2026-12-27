import { modelColor } from '../../../shared/modelColors'
import { useMemo, useRef, useState, type ReactNode } from 'react'
import { Bar } from 'react-chartjs-2'
import { ChartStatus } from '../../../components/ChartStatus'
import type { StackRow } from '../lib/contracts/adminCardsContract'
import { fmt, STATE_COLORS, stateLabel, type State } from './format'
import { CHART_PAGE } from './packs'


/** Shared components of the Cards tab's three levels: tiles, stacked bars, tables. */

export function StateChip({ state, model }: { state: State; model?: string }) {
  return (
    <span className="cards-state-chip">
      <span className="cards-state-dot" style={{ background: state === 'current' && model ? modelColor(model) : STATE_COLORS[state] }} aria-hidden />
      {stateLabel(state, model)}
    </span>
  )
}

export function ChartPanel({
  title,
  note,
  children,
  height,
  footer,
}: {
  title: string
  note?: string
  children: ReactNode
  /** Fixed chart height in px; default the panel's 320px. */
  height?: number
  /** Under the chart, e.g. its pager. */
  footer?: ReactNode
}) {
  return (
    <section className="panel">
      <div className="chart-panel-header">
        <div className="chart-panel-header-text">
          <h2>{title}</h2>
          {note && <p className="muted">{note}</p>}
        </div>
      </div>
      <div className="chart-wrap" style={height ? { height } : undefined}>
        {children}
      </div>
      {footer}
    </section>
  )
}

/** Horizontal stacked bars, one per row, segments in state order (legend on top). */
export function StackedBars({
  rows,
  states,
  model,
  loading,
  error,
  empty = 'Nothing under these filters.',
}: {
  rows: StackRow[]
  states: State[]
  model?: string
  loading: boolean
  error: string | null
  empty?: string
}) {
  const data = {
    labels: rows.map((r) => String(r.name ?? r.key)),
    datasets: states.map((state) => ({
      label: stateLabel(state, model),
      data: rows.map((r) => Number(r[state] ?? 0)),
      backgroundColor: state === 'current' && model ? modelColor(model) : STATE_COLORS[state],
      borderColor: 'transparent',
      borderWidth: 1,
      borderSkipped: false as const,
      borderRadius: 2,
      barPercentage: 0.8,
    })),
  }
  return (
    <ChartStatus loading={loading} error={error} empty={!loading && !error && rows.length === 0 ? empty : undefined}>
      <Bar
        data={data}
        options={{
          indexAxis: 'y',
          responsive: true,
          maintainAspectRatio: false,
          // Horizontal bars: hover finds the row under the pointer (y), and the tooltip sits there.
          interaction: { mode: 'index', axis: 'y', intersect: false },
          plugins: {
            legend: { position: 'top', labels: { boxWidth: 12, boxHeight: 12 } },
            tooltip: { mode: 'index', axis: 'y', intersect: false, position: 'nearest' },
          },
          scales: {
            x: { stacked: true, beginAtZero: true, grid: { display: false } },
            y: { stacked: true, grid: { display: false } },
          },
        }}
      />
    </ChartStatus>
  )
}

function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="cards-legend">
      {items.map((i) => (
        <span key={i.label} className="cards-legend-item">
          <span className="cards-state-dot" style={{ background: i.color }} aria-hidden />
          {i.label}
        </span>
      ))}
    </div>
  )
}

const X_AXIS_HEIGHT = 26

type LabelAxis = { width: number; chart: { width: number }; _labelSizes?: { widest?: { width: number } } }

function hideLabels(axis: { width: number }) {
  axis.width = 0
}

function fitLabels(axis: LabelAxis) {
  const widest = axis._labelSizes?.widest?.width ?? 0
  axis.width = Math.max(axis.width, Math.min(widest + 14, axis.chart.width * 0.6))
}

export type UserSeries = { key: string; label: string; color: string }

/** Two horizontal bar charts on the same rows, side by side: the model split (wide) and the
 * users of each row (narrow). Both have a one-line legend and an x axis, so their rows line up. */
export function BarsWithUsers({
  rows,
  states,
  model,
  users,
  prompts,
  loading,
  error,
  onPick,
  rowAction,
  label = (r) => String(r.name ?? r.key),
  empty = 'Nothing under these filters.',
}: {
  rows: StackRow[]
  /** A row's name on the chart (default: its name, else its key). */
  label?: (row: StackRow) => string
  states: State[]
  model?: string
  users: UserSeries[]
  /** A third chart between the two: the prompt version of each row's generated work. */
  prompts?: readonly UserSeries[]
  /** Something to show at the end of each row (a button), lined up with its bars. */
  rowAction?: (row: StackRow) => ReactNode
  loading: boolean
  error: string | null
  /** Clicking a row (either chart). */
  onPick?: (row: StackRow) => void
  empty?: string
}) {
  const labels = rows.map(label)
  // Where the chart draws each row (px from its top), so the row actions line up with the bars.
  const [rowTops, setRowTops] = useState<number[]>([])
  const lastTops = useRef('')
  // react-chartjs-2 registers plugins once, when the chart is made: this one must not close over
  // `rows` (a filter that changes the row count would keep the old count, and no button shows).
  const rowPlugin = useMemo(
    () => ({
      id: 'cardsRowTops',
      afterLayout(chart: {
        data: { labels?: unknown[] }
        scales: { y?: { getPixelForValue: (i: number) => number } }
      }) {
        const y = chart.scales.y
        if (!y) return
        const tops = (chart.data.labels ?? []).map((_, i) => Math.round(y.getPixelForValue(i)))
        const key = tops.join(',')
        if (key === lastTops.current) return
        lastTops.current = key
        queueMicrotask(() => setRowTops(tops))
      },
    }),
    [],
  )
  const bar = { borderColor: 'transparent', borderWidth: 1, borderSkipped: false as const, borderRadius: 2, barPercentage: 0.8 }
  const options = (showLabels: boolean) => ({
    indexAxis: 'y' as const,
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: 'index' as const, axis: 'y' as const, intersect: false },
    onClick: onPick
      ? (_e: unknown, items: { index: number }[]) => {
          const row = items[0] ? rows[items[0].index] : undefined
          if (row) onPick(row)
        }
      : undefined,
    plugins: {
      // Legends are HTML above each column: a wrapping canvas legend would shift one chart's rows.
      legend: { display: false },
      tooltip: { mode: 'index' as const, axis: 'y' as const, intersect: false, position: 'nearest' as const },
    },
    scales: {
      // Same x axis height on both charts (no rotated ticks), so their rows sit at the same height.
      x: {
        stacked: true,
        beginAtZero: true,
        grid: { display: false },
        ticks: { precision: 0, maxRotation: 0, autoSkipPadding: 8 },
        afterFit: (axis: { height: number }) => {
          axis.height = X_AXIS_HEIGHT
        },
      },
      y: {
        stacked: true,
        grid: { display: false },
        // The users chart draws the same labels, invisible and in no width: Chart.js pads a plot for
        // its row labels, so both plots then start at the same height and their rows line up.
        // Every row keeps its name: rows of one language differ only by their pack.
        ticks: showLabels ? { autoSkip: false } : { color: 'transparent', autoSkip: false },
        // Chart.js keeps a label axis under half the chart and clips longer names: fit them, to 60%.
        afterFit: showLabels ? fitLabels : hideLabels,
      },
    },
  })
  return (
    <ChartStatus loading={loading} error={error} empty={!loading && !error && rows.length === 0 ? empty : undefined}>
      <div
        className={[
          'cards-split-bars',
          onPick ? 'cards-split-bars-pick' : '',
          rowAction ? 'cards-split-bars-actions' : '',
        ].join(' ')}
        style={prompts ? { gridTemplateColumns: `minmax(0, 3fr) minmax(0, 1.4fr) minmax(0, 1fr)${rowAction ? ' auto' : ''}` } : undefined}
      >
        <Legend items={states.map((state) => ({ label: stateLabel(state, model), color: state === 'current' && model ? modelColor(model) : STATE_COLORS[state] }))} />
        {prompts && <Legend items={prompts.map((u) => ({ label: u.label, color: u.color }))} />}
        <Legend items={users.map((u) => ({ label: u.label, color: u.color }))} />
        {rowAction && <div className="cards-legend">Generate</div>}
        <div className="cards-split-main">
          <Bar
            data={{
              labels,
              datasets: states.map((state) => ({
                label: stateLabel(state, model),
                data: rows.map((r) => Number(r[state] ?? 0)),
                backgroundColor: state === 'current' && model ? modelColor(model) : STATE_COLORS[state],
                ...bar,
              })),
            }}
            options={options(true)}
            plugins={rowAction ? [rowPlugin] : []}
          />
        </div>
        {prompts && (
          <div className="cards-split-users">
            <Bar
              data={{
                labels,
                datasets: prompts.map((u) => ({
                  label: u.label,
                  data: rows.map((r) => Number(r[u.key] ?? 0)),
                  backgroundColor: u.color,
                  ...bar,
                })),
              }}
              options={options(false)}
            />
          </div>
        )}
        <div className="cards-split-users">
          <Bar
            data={{
              labels,
              datasets: users.map((u) => ({
                label: u.label,
                data: rows.map((r) => Number(r[u.key] ?? 0)),
                backgroundColor: u.color,
                ...bar,
              })),
            }}
            options={options(false)}
          />
        </div>
        {rowAction && (
          <div className="cards-split-row-actions">
            {rowTops.length === rows.length &&
              rows.map((row, i) => (
                <div key={row.key} className="cards-split-row-action" style={{ top: rowTops[i] }}>
                  {rowAction(row)}
                </div>
              ))}
          </div>
        )}
      </div>
    </ChartStatus>
  )
}

/** Simple counts as vertical bars (one series: no legend). */
export function CountBars({
  rows,
  label,
  loading,
  error,
}: {
  rows: { key: string; count: number }[]
  label: string
  loading: boolean
  error: string | null
}) {
  return (
    <ChartStatus loading={loading} error={error} empty={!loading && !error && rows.length === 0 ? 'None yet.' : undefined}>
      <Bar
        data={{
          labels: rows.map((r) => r.key),
          datasets: [{ label, data: rows.map((r) => r.count), backgroundColor: rows.map((r) => r.key.startsWith('gpt-') ? modelColor(r.key) : STATE_COLORS.human), borderRadius: 4, maxBarThickness: 48 }],
        }}
        options={{
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: { x: { grid: { display: false } }, y: { beginAtZero: true, grid: { display: false } } },
        }}
      />
    </ChartStatus>
  )
}

export function SortHeader({
  label,
  column,
  sortBy,
  sortDir,
  onSort,
}: {
  label: string
  column?: string
  sortBy: string
  sortDir: 'asc' | 'desc'
  onSort: (column: string) => void
}) {
  if (!column) return <th>{label}</th>
  return (
    <th>
      <button type="button" className="th-sort-btn" onClick={() => onSort(column)}>
        {label}
        {sortBy === column ? (sortDir === 'asc' ? ' ▲' : ' ▼') : ''}
      </button>
    </th>
  )
}

export function Pager({
  skip,
  limit,
  total,
  shown,
  onSkip,
}: {
  skip: number
  limit: number
  total: number
  shown: number
  onSkip: (skip: number) => void
}) {
  return (
    <div className="pager">
      <span className="muted">
        {total === 0 ? 'No rows' : `${fmt(skip + 1)}–${fmt(skip + shown)} of ${fmt(total)}`}
      </span>
      <button type="button" className="btn" disabled={skip === 0} onClick={() => onSkip(Math.max(0, skip - limit))}>
        Previous
      </button>
      <button type="button" className="btn" disabled={skip + limit >= total} onClick={() => onSkip(skip + limit)}>
        Next
      </button>
    </div>
  )
}

/** Under a chart with more rows than one page; nothing under a chart that fits. */
/** Pages through the packs of a chart with a row per pack: the server counts a page of packs at a time. */
export function PackPager({
  stats,
  onSkip,
}: {
  stats?: { packs_total?: number; pack_skip?: number; packs_per_page?: number }
  onSkip: (skip: number) => void
}) {
  const total = stats?.packs_total ?? 0
  const limit = stats?.packs_per_page ?? 0
  const skip = stats?.pack_skip ?? 0
  if (!limit || total <= limit) return null
  return (
    <div className="pack-pager">
      <span className="muted">Packs</span>
      <Pager skip={skip} limit={limit} total={total} shown={Math.min(limit, total - skip)} onSkip={onSkip} />
    </div>
  )
}

export function ChartPager({ total, skip, onSkip }: { total: number; skip: number; onSkip: (skip: number) => void }) {
  if (total <= CHART_PAGE) return null
  return <Pager skip={skip} limit={CHART_PAGE} total={total} shown={Math.min(CHART_PAGE, total - skip)} onSkip={onSkip} />
}
