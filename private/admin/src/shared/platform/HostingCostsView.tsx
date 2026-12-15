import { Fragment } from 'react'
import { CURRENT } from '../../lib/route'
import { AppRow, CostBars, CostNote, CostsHead, Figures, PanelTitle, ProviderPanel, type Figure } from './costParts'
import { GoogleCosts } from './GoogleCosts'
import { appCostRows, appNameIn, appsFor, googleShown, serviceCostRows, shortDate, useGoogle } from './costsData'
import { isAll, money, usePlatformRange, useUsage } from './platformData'

/** Costs → Hosting: what the app (or all apps) costs to run on Railway, and on Google Cloud's services other than AI. */
export function HostingCostsView() {
  const [range, setRange] = usePlatformRange()
  const usage = useUsage(range)
  const google = useGoogle(range, 'hosting')
  const slug = CURRENT.slug
  const all = isAll(slug)
  const apps = appsFor(usage.data?.apps, slug)
  const app = all ? undefined : apps[0]
  const name = appNameIn(slug, usage.data?.apps, google.data?.apps)
  const fx = usage.data?.fx ?? google.data?.fx
  const loading = usage.isPending || google.isPending

  const railwayShown = Boolean(usage.error || apps.length)
  const showGoogle = Boolean(google.error) || googleShown(google.data, slug, 'hosting')
  const withServices = all ? apps.length > 0 : Boolean(app && app.services.length > 0)

  const b = usage.data?.billing ?? {}
  // The billing period comes from Railway (it follows the subscription, not the calendar month).
  const since = b.periodStart ? `since ${shortDate(b.periodStart)}` : 'this billing period'
  const until = b.periodStart && b.periodEnd ? `${shortDate(b.periodStart)} – ${shortDate(b.periodEnd)}` : 'the whole billing period'
  const railwayError = usage.error
    ? `Could not load Railway data: ${usage.error.message}`
    : usage.data?.errors.length
      ? `Some projects could not be read: ${usage.data.errors.join('; ')}`
      : undefined

  const figures: Figure[] = all
    ? [
        { label: 'Billed so far', value: money(b.currentUsage, fx), hint: `Railway, ${since}, whole workspace` },
        { label: 'Apps so far', value: money(apps.reduce((s, a) => s + a.monthCost, 0), fx), hint: `${since}, estimated` },
        { label: 'Projected', value: money(apps.reduce((s, a) => s + a.projectedCost, 0), fx), hint: `billing period ${until}` },
      ]
    : app
      ? [
          { label: 'Cost so far', value: money(app.monthCost, fx), hint: `${since}, estimated` },
          { label: 'Projected', value: money(app.projectedCost, fx), hint: `billing period ${until}` },
        ]
      : []
  const bars = all
    ? appCostRows(apps).map((r) => ({ ...r, value: r.cost, text: `${money(r.cost, fx)} · ${money(r.projected, fx)} projected` }))
    : serviceCostRows(app?.services ?? []).map((r) => ({ ...r, value: r.cost, text: money(r.cost, fx) }))

  return (
    <div className="lfd-page">
      <CostsHead
        title="Hosting"
        description={
          all
            ? "What the apps cost to run: Railway's servers, databases and volumes, and Google Cloud's services other than AI."
            : `What ${name ?? 'the app'} costs to run: Railway's servers, databases and volumes, and Google Cloud's services other than AI.`
        }
        range={range}
        onRange={setRange}
        fx={fx}
        loading={loading}
      />
      {railwayShown && (
        <ProviderPanel name="Railway" sub="servers, databases and volumes" error={railwayError}>
          {figures.length > 0 && <Figures items={figures} />}
        </ProviderPanel>
      )}
      {withServices && (
        <section className="panel">
          <PanelTitle title="Cost this billing period" aside={b.periodStart && b.periodEnd ? until : undefined} />
          <CostBars rows={bars} />
        </section>
      )}
      {withServices && (
        <section className="panel">
          <PanelTitle
            title={all ? 'Apps and services' : 'Services'}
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
                {apps.map((a) => (
                  <Fragment key={a.slug}>
                    {all && (
                      <AppRow app={a} span={2} aside={a.project}>
                        <td className="num">{money(a.monthCost, fx)}</td>
                      </AppRow>
                    )}
                    {a.services.map((s) => (
                      <tr key={`${s.name}:${s.environment}`}>
                        <td>{s.name}</td>
                        <td className="muted">{s.environment || '–'}</td>
                        <td className="num">{money(s.monthCost, fx)}</td>
                      </tr>
                    ))}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
          <CostNote>
            Costs are estimates from Railway's usage times its prices, which are in dollars ($20 per vCPU-month, $10 per GB-month of
            memory, $0.15 per GB-month of volume, $0.05 per GB egress).
            {all && " “Billed so far” is Railway's own figure for the whole workspace."} Projections share each project's Railway estimate
            by use so far.
          </CostNote>
        </section>
      )}
      {showGoogle && <GoogleCosts data={google.data} error={google.error?.message} kind="hosting" />}
      {!loading && !railwayShown && !showGoogle && <p className="muted">Nothing to show in this range.</p>}
    </div>
  )
}
