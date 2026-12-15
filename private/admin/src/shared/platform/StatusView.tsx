import type { UseQueryResult } from '@tanstack/react-query'
import { CURRENT } from '../../lib/route'
import { appOf, plural, problems, timeOf, useStatusRepos, useStatusServices, useStatusStores } from './statusData'
import { ServicesPanel, StatusBadge, type PartStatus } from './statusParts'
import { ReleasesPanel, RepositoryPanel } from './statusRepo'
import { StatusAll } from './statusAll'

/** The public hub's /hub/all/: every app at a glance instead of one app's panels. */
const ALL = CURRENT.slug === 'all'

function partStatus(q: UseQueryResult<{ errors: string[] }>): PartStatus {
  return { loading: q.isPending, error: q.data ? undefined : q.error?.message, errors: q.data?.errors ?? [] }
}

/**
 * Monitoring → Status: what the app runs where and whether it answers. Three parts, each loading
 * on its own: Railway's services (every minute), the repository (every 3), the stores (every 5).
 */
export function StatusView() {
  const servicesQ = useStatusServices()
  const reposQ = useStatusRepos()
  const storesQ = useStatusStores()
  const slug = CURRENT.slug
  if (ALL) {
    const status = [servicesQ, reposQ, storesQ].map(partStatus)
    return <StatusAll services={servicesQ.data} repos={reposQ.data} stores={storesQ.data} status={status} />
  }

  const svc = appOf(servicesQ.data, slug)
  const rep = appOf(reposQ.data, slug)
  const sto = appOf(storesQ.data, slug)
  const head = svc ?? rep ?? sto
  const name = head?.name ?? slug
  const mobile = !!head?.mobile

  const issues = problems(svc?.services, rep?.repo, sto?.stores)
  const updated = [servicesQ.data, reposQ.data, storesQ.data]
    .map((d) => d?.generatedAt)
    .filter((t): t is string => !!t)
    .sort()
    .pop()

  return (
    <div className="lfd-page">
      <section className="panel">
        <div className="lfd-head">
          <div>
            <h2>Status</h2>
            <p className="muted">
              What {name} runs on Railway and whether it answers, its repository{mobile ? ', its releases and the stores' : ''}.
              {updated && ` Updated ${timeOf(updated)}.`}
            </p>
          </div>
          {issues.length > 0 && <StatusBadge badge={{ tone: 'bad', text: plural(issues.length, 'issue'), title: issues.join('\n') }} />}
        </div>
      </section>
      <ServicesPanel rows={svc === undefined ? undefined : (svc?.services ?? null)} mobile={mobile} status={partStatus(servicesQ)} />
      <RepositoryPanel repo={rep === undefined ? undefined : (rep?.repo ?? null)} status={partStatus(reposQ)} />
      {mobile && (
        <ReleasesPanel
          repo={rep?.repo}
          stores={sto === undefined ? undefined : (sto?.stores ?? null)}
          repoStatus={partStatus(reposQ)}
          storesStatus={partStatus(storesQ)}
        />
      )}
    </div>
  )
}
