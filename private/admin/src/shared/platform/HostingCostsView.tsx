import { CURRENT } from '../../lib/route'
import { CostBars, CostNote, CostsHead, Figures, GoogleCosts, PanelTitle, ProviderPanel } from './costParts'
import { appNameIn, findApp, googleShown, serviceCostRows, shortDate, useGoogle } from './costsData'
import { money, usePlatformRange, useUsage } from './platformData'

/** Costs → Hosting: what the app costs to run on Railway, and on Google Cloud's services other than AI. */
export function HostingCostsView() {
  const [range, setRange] = usePlatformRange()
  const usage = useUsage(range)
  const google = useGoogle(range, 'hosting')
  const slug = CURRENT.slug
  const app = findApp(usage.data?.apps, slug)
  const name = appNameIn(slug, usage.data?.apps, google.data?.apps)
  const fx = usage.data?.fx ?? google.data?.fx
  const loading = usage.isPending || google.isPending

  const railwayShown = Boolean(usage.error || app)
  const showGoogle = Boolean(google.error) || googleShown(google.data, slug, 'hosting')

  const b = usage.data?.billing ?? {}
  // The billing period comes from Railway (it follows the subscription, not the calendar month).
  const since = b.periodStart ? `since ${shortDate(b.periodStart)}` : 'this billing period'
  const until = b.periodStart && b.periodEnd ? `${shortDate(b.periodStart)} – ${shortDate(b.periodEnd)}` : 'the whole billing period'
  const railwayError = usage.error
    ? `Could not load Railway data: ${usage.error.message}`
    : usage.data?.errors.length
      ? `Some projects could not be read: ${usage.data.errors.join('; ')}`
      : undefined

  return (
    <div className="lfd-page">
      <CostsHead
        title="Hosting"
        description={`What ${name ?? 'the app'} costs to run: Railway's servers, databases and volumes, and Google Cloud's services other than AI.`}
        range={range}
        onRange={setRange}
        fx={fx}
        loading={loading}
      />
      {railwayShown && (
        <ProviderPanel name="Railway" sub="servers, databases and volumes" error={railwayError}>
          {app && (
            <Figures
              items={[
                { label: 'Cost so far', value: money(app.monthCost, fx), hint: `${since}, estimated` },
                { label: 'Projected', value: money(app.projectedCost, fx), hint: `billing period ${until}` },
              ]}
            />
          )}
        </ProviderPanel>
      )}
      {app && app.services.length > 0 && (
        <section className="panel">
          <PanelTitle title="Cost this billing period" aside={b.periodStart && b.periodEnd ? until : undefined} />
          <CostBars rows={serviceCostRows(app.services).map((r) => ({ ...r, value: r.cost, text: money(r.cost, fx) }))} />
        </section>
      )}
      {app && app.services.length > 0 && (
        <section className="panel">
          <PanelTitle
            title="Services"
            aside={usage.data && `Updated ${new Date(usage.data.generatedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`}
          />
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Service</th>
                  <th>Environment</th>
                  <th className="lfd-right">Cost so far</th>
                </tr>
              </thead>
              <tbody>
                {app.services.map((s) => (
                  <tr key={`${s.name}:${s.environment}`}>
                    <td>{s.name}</td>
                    <td className="muted">{s.environment || '–'}</td>
                    <td className="num">{money(s.monthCost, fx)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <CostNote>
            Costs are estimates from Railway's usage times its prices, which are in dollars ($20 per vCPU-month, $10 per GB-month of
            memory, $0.15 per GB-month of volume, $0.05 per GB egress). Projections share each project's Railway estimate by use so far.
          </CostNote>
        </section>
      )}
      {showGoogle && <GoogleCosts data={google.data} error={google.error?.message} kind="hosting" />}
      {!loading && !railwayShown && !showGoogle && <p className="muted">Nothing to show in this range.</p>}
    </div>
  )
}
