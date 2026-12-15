import { useMemo } from 'react'
import { Line } from 'react-chartjs-2'
import { CURRENT } from '../../lib/route'
import { useResolvedCssVar } from '../../lib/theme'
import { CostNote, CostsHead, Figures, PanelTitle, ProviderPanel } from './costParts'
import {
  RANGE_WORDS,
  cloudflareShown,
  findApp,
  gb,
  int,
  stepWords,
  useCloudflare,
  type R2Bucket,
  type R2Measure,
} from './costsData'
import { SERVICE_COLORS, money, num, tickLabel, usePlatformRange, type RangeId } from './platformData'

/** One line per bucket: stored GB (the latest sample, stepped) or requests per chart step. */
function BucketChart({ buckets, measure, title, unit, range }: { buckets: R2Bucket[]; measure: R2Measure; title: string; unit: string; range: RangeId }) {
  const ink = useResolvedCssVar('--muted', '#8b95a8')
  const grid = useResolvedCssVar('--border', '#252b38')
  const stored = measure === 'storedGb'
  const datasets = useMemo(
    () =>
      buckets
        .map((b, i) => ({ b, color: SERVICE_COLORS[i % SERVICE_COLORS.length] }))
        .filter(({ b }) => b.series?.[measure]?.length)
        .map(({ b, color }) => ({
          label: b.bucket,
          data: b.series[measure].filter(([, y]) => y != null).map(([x, y]) => ({ x, y: y as number })),
          borderColor: color,
          backgroundColor: color,
          borderWidth: 1.6,
          pointRadius: 0,
          tension: stored ? 0 : 0.25,
          stepped: stored ? ('before' as const) : false,
        })),
    [buckets, measure, stored],
  )
  // Pin the time axis to the data, or Chart.js rounds it out to a "nice" start well before it.
  const xs = datasets.flatMap((d) => (d.data.length ? [d.data[0].x, d.data[d.data.length - 1].x] : []))
  return (
    <section className="panel">
      <PanelTitle title={title} aside={unit} />
      <div className="chart-wrap platform-chart">
        {datasets.length === 0 ? (
          <div className="chart-loading">
            <p className="muted">Nothing in this range.</p>
          </div>
        ) : (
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
                  ticks: { color: ink, maxTicksLimit: 7, callback: (v) => tickLabel(Number(v), range) },
                  grid: { color: grid },
                },
                y: { beginAtZero: true, ticks: { color: ink, precision: stored ? undefined : 0 }, grid: { color: grid } },
              },
              plugins: {
                legend: { labels: { color: ink, boxWidth: 10, boxHeight: 10 } },
                tooltip: {
                  callbacks: {
                    title: (items) => (items.length ? new Date(items[0].parsed.x! * 1000).toLocaleString() : ''),
                    label: (item) => ` ${item.dataset.label}: ${stored ? `${num(item.parsed.y, 3)} GB` : int(item.parsed.y)}`,
                  },
                },
              },
            }}
          />
        )}
      </div>
    </section>
  )
}

/** Costs → Storage: the app's media on Cloudflare R2 (each bucket, and its staging twin). */
export function StorageCostsView() {
  const [range, setRange] = usePlatformRange()
  const cf = useCloudflare(range)
  const data = cf.data
  const app = data?.connected ? findApp(data.apps, CURRENT.slug) : undefined
  const shown = Boolean(cf.error) || cloudflareShown(data, CURRENT.slug)
  const days = RANGE_WORDS[data?.range ?? range]
  const per = stepWords(data?.step)
  const since = data?.month ? `since ${new Date(`${data.month.start}T00:00:00Z`).toLocaleDateString([], { day: 'numeric', month: 'short', timeZone: 'UTC' })}` : ''
  const error = cf.error
    ? `Could not load Cloudflare: ${cf.error.message}`
    : data?.errors.length
      ? `Cloudflare: ${data.errors.join('; ')}`
      : undefined

  return (
    <div className="lfd-page">
      <CostsHead
        title="Storage"
        description={`What ${app?.name ?? 'the app'} keeps on Cloudflare R2, how often it is read and written, and what that costs.`}
        range={range}
        onRange={setRange}
        fx={data?.fx}
        loading={cf.isPending}
      />
      {shown && (
        <ProviderPanel name="Cloudflare" sub="media storage (R2)" error={error}>
          {app && (
            <Figures
              items={[
                { label: 'Stored', value: gb(app.storedGb), hint: `${int(app.objects)} objects` },
                { label: 'Class A requests', value: int(app.classA), hint: `uploads and listings, ${days}` },
                { label: 'Class B requests', value: int(app.classB), hint: `downloads, ${days}` },
                { label: 'Cost so far', value: money(app.monthListCost, data?.fx), hint: `${since}, list price, before the free tier` },
              ]}
            />
          )}
        </ProviderPanel>
      )}
      {app && (
        <div className="platform-charts">
          <BucketChart buckets={app.buckets} measure="storedGb" title="Stored" unit="GB" range={range} />
          <BucketChart buckets={app.buckets} measure="classA" title="Uploads and listings" unit={`Class A requests ${per}`} range={range} />
          <BucketChart buckets={app.buckets} measure="classB" title="Downloads" unit={`Class B requests ${per}`} range={range} />
        </div>
      )}
      {app && (
        <section className="panel">
          <PanelTitle title="By bucket" aside={days} />
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Bucket</th>
                  <th className="lfd-right">Stored</th>
                  <th className="lfd-right col-hide-mobile">Objects</th>
                  <th className="lfd-right">Class A</th>
                  <th className="lfd-right">Class B</th>
                </tr>
              </thead>
              <tbody>
                {app.buckets.map((b) => (
                  <tr key={b.bucket}>
                    <td>{b.bucket}</td>
                    <td className="num">{gb(b.storedGb)}</td>
                    <td className="num col-hide-mobile">{int(b.objects)}</td>
                    <td className="num">{int(b.classA)}</td>
                    <td className="num">{int(b.classB)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <CostNote>
            Storage is the latest figure; requests are counted over the range. Costs are R2's list prices in dollars ($0.015 per GB-month,
            $4.50 per million Class A requests such as uploads and listings, $0.36 per million Class B requests such as downloads). The
            free tier (10 GB-month, 1 million Class A and 10 million Class B requests a month) is for the whole account, so this app's
            cost is before it.
          </CostNote>
        </section>
      )}
      {!cf.isPending && !shown && <p className="muted">This app keeps no media on Cloudflare R2.</p>}
    </div>
  )
}
