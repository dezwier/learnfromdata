import { Fragment } from 'react'
import { CURRENT } from '../../lib/route'
import { AppRow, CostNote, DailyCostChart, Figures, PanelTitle, ProviderPanel } from './costParts'
import { appsFor, daysHint, googleAppBars, googleMoney, googleTotal, googleUnit, int, stackedBars, type Google, type GoogleKind } from './costsData'
import { isAll } from './platformData'

/**
 * Google Cloud for the current app (or all apps): its non-AI services under Hosting, its AI
 * services under AI. The caller decides whether it is shown (costsData googleShown).
 */
export function GoogleCosts({ data, error, kind }: { data?: Google; error?: string; kind: GoogleKind }) {
  const ai = kind === 'ai'
  const all = isAll()
  const name = ai ? 'Google AI' : 'Google Cloud'
  const sub = ai ? 'Gemini, Vertex AI, speech and other AI services' : 'Firebase, Cloud Run, storage and other services'
  if (error || !data) return <ProviderPanel name={name} sub={sub} error={`Could not load Google billing: ${error ?? 'no answer'}`} />
  const failed = data.errors.length ? `Google billing: ${data.errors.join('; ')}` : undefined
  if (all && !data.connected) {
    return (
      <ProviderPanel name={name} sub={sub} error={failed}>
        <h3>Not connected yet</h3>
        <p>
          Google bills per Cloud project, not per app. Costs come from Google's Cloud Billing export to BigQuery, each Cloud project
          mapped to its app, once the export is switched on and this service can read it.
        </p>
      </ProviderPanel>
    )
  }
  const apps = data.connected ? appsFor(data.apps, CURRENT.slug) : []
  if (!apps.length) return <ProviderPanel name={name} sub={sub} error={failed} />
  const fmt = (v: number) => googleMoney(v, data.currency, data.fx)
  const days = data.days.length
  const total = googleTotal(data, apps, all)
  const services = new Set(apps.flatMap((a) => a.breakdown.map((r) => r.service))).size
  const others = all ? (data.otherProjects ?? []) : []
  return (
    <>
      <ProviderPanel name={name} sub={sub} error={failed}>
        <Figures
          items={[
            { label: ai ? 'Google AI cost' : 'Google Cloud cost', value: fmt(total), hint: daysHint(days) },
            { label: 'Per day', value: fmt(total / Math.max(1, days)), hint: 'average' },
            { label: 'Services', value: int(services), hint: 'with cost in this range' },
          ]}
        />
      </ProviderPanel>
      <DailyCostChart
        title={all ? 'Cost per day, by app' : 'Cost per day, by service'}
        unit={googleUnit(data.currency)}
        days={data.days}
        bars={all ? googleAppBars(data, apps) : stackedBars(apps[0].dailyByService)}
        format={fmt}
      />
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
              {apps.map((a) => (
                <Fragment key={a.slug}>
                  {all && (
                    <AppRow app={a} span={2}>
                      <td className="num">{fmt(a.cost)}</td>
                    </AppRow>
                  )}
                  {a.breakdown.length === 0 && (
                    <tr>
                      <td colSpan={3} className="muted">
                        No cost in this range
                      </td>
                    </tr>
                  )}
                  {a.breakdown.map((r) => (
                    <tr key={`${r.service}:${r.sku}`}>
                      <td>{r.service}</td>
                      <td className="muted">{r.sku}</td>
                      <td className="num">{fmt(r.cost)}</td>
                    </tr>
                  ))}
                </Fragment>
              ))}
              {others.length > 0 && (
                <AppRow app={{ name: 'Other Cloud projects on the billing account' }} span={2}>
                  <td className="num">{fmt(others.reduce((s, o) => s + o.cost, 0))}</td>
                </AppRow>
              )}
              {others.map((o) => (
                <tr key={`other:${o.project}`}>
                  <td>{o.project}</td>
                  <td className="muted">not mapped to an app</td>
                  <td className="num">{fmt(o.cost)}</td>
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
