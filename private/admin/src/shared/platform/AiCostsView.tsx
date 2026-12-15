import { Fragment } from 'react'
import { CURRENT } from '../../lib/route'
import { useResolvedCssVar } from '../../lib/theme'
import { AppRow, CostsHead, DailyCostChart, Figures, PanelTitle, ProviderPanel, type Figure } from './costParts'
import { GoogleCosts } from './GoogleCosts'
import { appNameIn, appsFor, daysHint, googleShown, int, llmAppBars, llmTotals, stackedBars, useGoogle, useLlm, type Llm, type LlmApp } from './costsData'
import { isAll, money, usePlatformRange } from './platformData'

function llmFigures(apps: LlmApp[], data: Llm, all: boolean): Figure[] {
  const usd = (v: number) => money(v, data.fx)
  const days = data.days.length
  const account = data.account
  const t = llmTotals(apps)
  return [
    { label: account ? (all ? 'Recorded by the apps' : 'Recorded by this app') : 'OpenAI cost', value: usd(t.costUsd), hint: daysHint(days) },
    // The whole account, from OpenAI itself: more than the apps recorded when something called
    // OpenAI without lfd-llm (a script, a test with the key).
    ...(account
      ? [
          { label: 'Billed by OpenAI', value: usd(account.costUsd), hint: 'the whole account, all apps' },
          { label: 'Not recorded', value: usd(account.unrecordedUsd), hint: 'billed, but no app recorded it' },
        ]
      : []),
    { label: 'Per day', value: usd(t.costUsd / Math.max(1, days)), hint: 'average' },
    { label: 'Calls', value: int(t.calls), hint: 'requests to OpenAI' },
    { label: 'Tokens', value: int(t.tokens), hint: 'input + output' },
    { label: 'Images', value: int(t.images), hint: 'generated' },
  ]
}

/** OpenAI for the app, by feature and model; all apps: by app, then feature and model. */
function OpenAiCosts({ apps, data, all }: { apps: LlmApp[]; data: Llm; all: boolean }) {
  const usd = (v: number) => money(v, data.fx)
  const ink = useResolvedCssVar('--muted', '#8b95a8')
  return (
    <>
      <ProviderPanel
        name="OpenAI"
        sub={
          data.account
            ? 'one key for all apps; each app records its own calls, OpenAI reports what it billed'
            : 'one key for all apps; each app records its own calls'
        }
        error={data.errors.length ? `Some apps could not be read: ${data.errors.join('; ')}` : undefined}
      >
        <Figures items={llmFigures(apps, data, all)} />
      </ProviderPanel>
      <DailyCostChart
        title={all ? 'Cost per day, by app' : 'Cost per day, by feature'}
        unit="EUR"
        days={data.days}
        bars={all ? llmAppBars(data, apps, ink) : stackedBars(apps[0].dailyByFeature)}
        format={usd}
      />
      <section className="panel">
        <PanelTitle title="By feature and model" aside={data.days.length ? `${data.days[0]} – ${data.days[data.days.length - 1]}` : undefined} />
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Model</th>
                <th className="lfd-right">Calls</th>
                <th className="lfd-right col-hide-mobile">Input tokens</th>
                <th className="lfd-right col-hide-mobile">Cached</th>
                <th className="lfd-right col-hide-mobile">Output tokens</th>
                <th className="lfd-right col-hide-mobile">Images</th>
                <th className="lfd-right col-hide-mobile">Audio</th>
                <th className="lfd-right">Cost</th>
              </tr>
            </thead>
            <tbody>
              {apps.map((a) => (
                <Fragment key={a.slug}>
                  {all && (
                    <AppRow app={a} span={8}>
                      <td className="num">{usd(a.costUsd)}</td>
                    </AppRow>
                  )}
                  {a.breakdown.length === 0 && (
                    <tr>
                      <td colSpan={9} className="muted">
                        No calls in this range
                      </td>
                    </tr>
                  )}
                  {a.breakdown.map((r) => (
                    <tr key={`${r.feature}:${r.model}`}>
                      <td>{r.feature || '–'}</td>
                      <td className="muted">{r.model}</td>
                      <td className="num">{int(r.calls)}</td>
                      <td className="num col-hide-mobile">{int(r.input_tokens)}</td>
                      <td className="num col-hide-mobile">{int(r.cached_tokens)}</td>
                      <td className="num col-hide-mobile">{int(r.output_tokens)}</td>
                      <td className="num col-hide-mobile">{r.images ? int(r.images) : '–'}</td>
                      <td className="num col-hide-mobile">{r.audio_seconds ? `${Math.round(r.audio_seconds / 60)} min` : '–'}</td>
                      <td className="num">{usd(r.cost_usd)}</td>
                    </tr>
                  ))}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}

/** Costs → AI: the app's (or all apps') AI models, OpenAI (each app's own record of its calls) and Google's AI services. */
export function AiCostsView() {
  const [range, setRange] = usePlatformRange()
  const llm = useLlm(range)
  const google = useGoogle(range, 'ai')
  const slug = CURRENT.slug
  const all = isAll(slug)
  const apps = appsFor(llm.data?.apps, slug)
  const name = appNameIn(slug, llm.data?.apps, google.data?.apps)
  const loading = llm.isPending || google.isPending

  const openAiShown = Boolean(llm.error || apps.length)
  const showGoogle = Boolean(google.error) || googleShown(google.data, slug, 'ai')

  return (
    <div className="lfd-page">
      <CostsHead
        title="AI models"
        description={
          all
            ? "What the apps' calls to AI models cost: OpenAI, by app, feature and model, and Google's AI services (Gemini, Vertex AI, speech)."
            : `What ${name ?? 'the app'}'s calls to AI models cost: OpenAI, by feature and model, and Google's AI services (Gemini, Vertex AI, speech).`
        }
        range={range}
        onRange={setRange}
        fx={llm.data?.fx ?? google.data?.fx}
        loading={loading}
      />
      {llm.error && <ProviderPanel name="OpenAI" sub="per feature and model" error={`Could not load OpenAI usage: ${llm.error.message}`} />}
      {apps.length > 0 && llm.data && <OpenAiCosts apps={apps} data={llm.data} all={all} />}
      {showGoogle && <GoogleCosts data={google.data} error={google.error?.message} kind="ai" />}
      {!loading && !openAiShown && !showGoogle && (
        <p className="muted">{all ? 'No app uses AI models yet in this range.' : `${name ?? 'This app'} uses no AI models in this range.`}</p>
      )}
    </div>
  )
}
