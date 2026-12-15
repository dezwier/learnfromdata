import { Fragment, useMemo } from 'react'
import { Line } from 'react-chartjs-2'
import { CURRENT } from '../../lib/route'
import { useResolvedCssVar } from '../../lib/theme'
import { AppRow, CostNote, CostsHead, Figures, PanelTitle, ProviderPanel, type Figure } from './costParts'
import {
  RANGE_WORDS,
  appsFor,
  cloudflareShown,
  gb,
  int,
  r2Totals,
  stepWords,
  useCloudflare,
  type Cloudflare,
  type R2Measure,
  type R2Series,
  type R2Totals,
} from './costsData'
import { SERVICE_COLORS, isAll, money, num, tickLabel, usePlatformRange, type RangeId } from './platformData'

type ChartLine = { label: string; color: string; series: R2Series }

/** One line per bucket (all apps: per app): stored GB (the latest sample, stepped) or requests per chart step. */
function BucketChart({ lines, measure, title, unit, range }: { lines: ChartLine[]; measure: R2Measure; title: string; unit: string; range: RangeId }) {
  const ink = useResolvedCssVar('--muted', '#8b95a8')
  const grid = useResolvedCssVar('--border', '#252b38')
  const stored = measure === 'storedGb'
  const datasets = useMemo(
    () =>
      lines
        .filter((l) => l.series?.[measure]?.length)
        .map((l) => ({
          label: l.label,
          data: l.series[measure].filter(([, y]) => y != null).map(([x, y]) => ({ x, y: y as number })),
          borderColor: l.color,
          backgroundColor: l.color,
          borderWidth: 1.6,
          pointRadius: 0,
          tension: stored ? 0 : 0.25,
          stepped: stored ? ('before' as const) : false,
        })),
    [lines, measure, stored],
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

/** The charts' lines: one per app in its own colour (all apps), or one per bucket of the app. */
function chartLines(data: Cloudflare | undefined, all: boolean): ChartLine[] {
  const apps = data?.connected ? appsFor(data.apps, CURRENT.slug) : []
  if (all) return apps.map((a) => ({ label: a.name, color: a.color, series: a.series }))
  return (apps[0]?.buckets ?? []).map((b, i) => ({ label: b.bucket, color: SERVICE_COLORS[i % SERVICE_COLORS.length], series: b.series }))
}

function R2Cells({ u, unknownStorage }: { u: R2Totals; unknownStorage?: boolean }) {
  return (
    <>
      <td className={unknownStorage ? 'num muted' : 'num'}>{unknownStorage ? '–' : gb(u.storedGb)}</td>
      <td className={unknownStorage ? 'num muted col-hide-mobile' : 'num col-hide-mobile'}>{unknownStorage ? '–' : int(u.objects)}</td>
      <td className="num">{int(u.classA)}</td>
      <td className="num">{int(u.classB)}</td>
    </>
  )
}

/** Costs → Storage: the app's media on Cloudflare R2 (each bucket, and its staging twin), or every app's. */
export function StorageCostsView() {
  const [range, setRange] = usePlatformRange()
  const cf = useCloudflare(range)
  const data = cf.data
  const all = isAll()
  const apps = data?.connected ? appsFor(data.apps, CURRENT.slug) : []
  const app = all ? undefined : apps[0]
  const other = all ? data?.other : null
  const shown = Boolean(cf.error) || cloudflareShown(data, CURRENT.slug)
  const days = RANGE_WORDS[data?.range ?? range]
  const per = stepWords(data?.step)
  const since = data?.month ? `since ${new Date(`${data.month.start}T00:00:00Z`).toLocaleDateString([], { day: 'numeric', month: 'short', timeZone: 'UTC' })}` : ''
  const error = cf.error
    ? `Could not load Cloudflare: ${cf.error.message}`
    : data?.errors.length
      ? `Cloudflare: ${data.errors.join('; ')}`
      : undefined

  // All apps: the apps added up, with the buckets that are no app's, and the account's cost after the free tier.
  const totals = all ? r2Totals(apps, other) : app
  const figures: Figure[] = totals
    ? [
        { label: 'Stored', value: gb(totals.storedGb), hint: `${int(totals.objects)} objects` },
        { label: 'Class A requests', value: int(totals.classA), hint: `uploads and listings, ${days}` },
        { label: 'Class B requests', value: int(totals.classB), hint: `downloads, ${days}` },
        ...(app
          ? [{ label: 'Cost so far', value: money(app.monthListCost, data?.fx), hint: `${since}, list price, before the free tier` }]
          : data?.month
            ? [{ label: 'Cost so far', value: money(data.month.cost, data.fx), hint: `${since}, whole account, after the free tier` }]
            : []),
      ]
    : []
  const lines = useMemo(() => chartLines(data, all), [data, all])
  const withApps = apps.length > 0

  return (
    <div className="lfd-page">
      <CostsHead
        title="Storage"
        description={
          all
            ? 'What the apps keep on Cloudflare R2, how often it is read and written, and what that costs.'
            : `What ${app?.name ?? 'the app'} keeps on Cloudflare R2, how often it is read and written, and what that costs.`
        }
        range={range}
        onRange={setRange}
        fx={data?.fx}
        loading={cf.isPending}
      />
      {shown && (
        <ProviderPanel name="Cloudflare" sub="media storage (R2)" error={error}>
          {withApps && figures.length > 0 && <Figures items={figures} />}
        </ProviderPanel>
      )}
      {withApps && (
        <div className="platform-charts">
          <BucketChart lines={lines} measure="storedGb" title="Stored" unit="GB" range={range} />
          <BucketChart lines={lines} measure="classA" title="Uploads and listings" unit={`Class A requests ${per}`} range={range} />
          <BucketChart lines={lines} measure="classB" title="Downloads" unit={`Class B requests ${per}`} range={range} />
        </div>
      )}
      {withApps && (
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
                {apps.map((a) => (
                  <Fragment key={a.slug}>
                    {all && (
                      <AppRow app={a} span={1}>
                        <R2Cells u={a} />
                      </AppRow>
                    )}
                    {a.buckets.map((b) => (
                      <tr key={b.bucket}>
                        <td>{b.bucket}</td>
                        <R2Cells u={b} />
                      </tr>
                    ))}
                  </Fragment>
                ))}
                {other && (
                  <AppRow app={{ name: 'Other buckets on the account' }} span={1} muted>
                    <R2Cells u={other} unknownStorage />
                  </AppRow>
                )}
              </tbody>
            </table>
          </div>
          <CostNote>
            Storage is the latest figure; requests are counted over the range. Costs are R2's list prices in dollars ($0.015 per GB-month,
            $4.50 per million Class A requests such as uploads and listings, $0.36 per million Class B requests such as downloads). The
            free tier (10 GB-month, 1 million Class A and 10 million Class B requests a month) is for the whole account,{' '}
            {all ? "so only the account's cost takes it off." : "so this app's cost is before it."}
          </CostNote>
        </section>
      )}
      {!cf.isPending && !shown && <p className="muted">{all ? 'No app keeps media on Cloudflare R2 yet.' : 'This app keeps no media on Cloudflare R2.'}</p>}
    </div>
  )
}
