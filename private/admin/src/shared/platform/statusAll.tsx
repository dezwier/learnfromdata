import type { ReactNode } from 'react'
import { ExternalLink, StatusBadge, StatusBadges, type PartStatus } from './statusParts'
import { appHeads, appPageHref, deployCheck, servicesSummary } from './statusAllData'
import {
  ago,
  appOf,
  behindBadge,
  branchBadges,
  plural,
  problems,
  short,
  storeRows,
  timeOf,
  type AppHead,
  type RepoStatus,
  type ReposPart,
  type ServiceRow,
  type ServicesPart,
  type Stores,
  type StoresPart,
} from './statusData'

const Pending = () => <span className="muted">…</span>

function Line({ label, children }: { label: ReactNode; children: ReactNode }) {
  return (
    <div className="status-all-line">
      <span className="status-all-label">{label}</span>
      {children}
    </div>
  )
}

/** A branch: its head on hover, how it stands to the other one (make promote), its CI. */
function BranchLine({ repo, name }: { repo: RepoStatus | null | undefined; name: 'main' | 'development' }) {
  if (repo === undefined) return <Line label={name}>{<Pending />}</Line>
  const head = repo?.[name]
  if (!repo || !head) {
    return <Line label={name}>{<span className="muted">{name === 'development' && repo?.main ? 'none: work lands on main' : '–'}</span>}</Line>
  }
  const label = (
    <ExternalLink href={`https://github.com/${repo.repo}/tree/${name}`} title={[short(head.sha), head.message].filter(Boolean).join(' · ')}>
      {name}
    </ExternalLink>
  )
  return (
    <Line label={label}>
      <span className="muted status-all-age">{ago(head.date)}</span>
      <StatusBadges badges={branchBadges(repo, name)} />
    </Line>
  )
}

/** A Railway environment: whether it runs its branch's head, and its services in one badge. */
function RailLine({ services, env, mobile }: { services: ServiceRow[] | null | undefined; env: string; mobile: boolean }) {
  if (services === undefined) return <Line label="Railway">{<Pending />}</Line>
  const rows = (services ?? []).filter((s) => s.environment === env)
  if (!rows.length) return <Line label="Railway">{<span className="muted">{env === 'staging' ? 'no staging' : '–'}</span>}</Line>
  const { newest, check } = deployCheck(rows, mobile)
  const runs = newest && `runs ${short(newest.sha)}${newest.deployedAt ? `, deployed ${ago(newest.deployedAt)}` : ''}`
  return (
    <Line label="Railway">
      {!newest && <span className="muted">nothing from git</span>}
      <StatusBadges badges={[check && { ...check, title: [runs, check.title].filter(Boolean).join('\n') }, servicesSummary(rows, mobile)]} />
    </Line>
  )
}

/** The stores: what is live, on its way and in testing; a build behind its branch says so. */
function StoreLines({ app, stores }: { app: AppHead; stores: Stores | null | undefined }) {
  if (!app.mobile) return <span className="muted">no mobile app</span>
  if (stores === undefined) return <Pending />
  if (!stores) return <span className="muted">–</span>
  const { rows, notes } = storeRows(stores)
  return (
    <>
      {rows.map((r, i) => (
        <Line key={`${r.store}:${r.version}:${i}`} label={r.store === 'App Store' ? 'iOS' : 'Android'}>
          <span className="status-nowrap" title={r.commit ? `release tag ${r.commit.tag}` : undefined}>
            {r.version}
          </span>
          <StatusBadges badges={[r.badge, r.commit?.behind ? behindBadge(r.commit, r.commit.ref || 'main', 'app') : null]} />
        </Line>
      ))}
      {notes.length > 0 && <p className="muted status-all-note">{notes.join(' · ')}</p>}
    </>
  )
}

function AppRow({ app, services, repos, stores }: { app: AppHead; services?: ServicesPart; repos?: ReposPart; stores?: StoresPart }) {
  const svc = appOf(services, app.slug)
  const rep = appOf(repos, app.slug)
  const sto = appOf(stores, app.slug)
  const svcRows = svc === undefined ? undefined : (svc?.services ?? null)
  const repo = rep === undefined ? undefined : (rep?.repo ?? null)
  const issues = problems(svc?.services, rep?.repo, sto?.stores)
  return (
    <tr>
      <td data-label="App">
        <span className="status-all-app">
          <a href={appPageHref(window.location.pathname, app.slug)} target="_top" className="status-all-name">
            <span className="status-dot" style={{ background: app.color }} aria-hidden="true" />
            {app.name}
          </a>
          {issues.length > 0 && <StatusBadge badge={{ tone: 'bad', text: plural(issues.length, 'issue'), title: issues.join('\n') }} />}
        </span>
      </td>
      <td data-label="Production">
        <div>
          <BranchLine repo={repo} name="main" />
          <RailLine services={svcRows} env="production" mobile={app.mobile} />
        </div>
      </td>
      <td data-label="Staging">
        <div>
          <BranchLine repo={repo} name="development" />
          <RailLine services={svcRows} env="staging" mobile={app.mobile} />
        </div>
      </td>
      <td data-label="Stores">
        <div>
          <StoreLines app={app} stores={sto === undefined ? undefined : (sto?.stores ?? null)} />
        </div>
      </td>
    </tr>
  )
}

/**
 * Monitoring → Status for every app (/hub/all/): one row per app, the mobile apps first. Each says
 * what needs a look, how main and Railway production stand, development and staging, the stores.
 */
export function StatusAll({
  services,
  repos,
  stores,
  status,
}: {
  services?: ServicesPart
  repos?: ReposPart
  stores?: StoresPart
  status: PartStatus[]
}) {
  const heads = appHeads(services, repos, stores)
  const updated = [services, repos, stores]
    .map((d) => d?.generatedAt)
    .filter((t): t is string => !!t)
    .sort()
    .pop()
  const failed = status.flatMap((s) => (s.error ? [s.error] : s.errors))
  return (
    <div className="lfd-page">
      <section className="panel">
        <div className="lfd-head">
          <div>
            <h2>Status</h2>
            <p className="muted">
              Every app at a glance: what needs a look, main and Railway production, development and staging, the stores.
              {updated && ` Updated ${timeOf(updated)}.`}
            </p>
          </div>
        </div>
        {failed.length > 0 && <p className="muted">Not everything could be read ({failed.join('; ')}): this may be incomplete.</p>}
        {!heads.length && (status.some((s) => s.loading) ? <p className="muted">Loading…</p> : <p className="muted">No apps.</p>)}
        {heads.length > 0 && (
          <div className="table-wrap status-all-wrap">
            <table className="data-table status-all">
              <thead>
                <tr>
                  <th>App</th>
                  <th>Production</th>
                  <th>Staging</th>
                  <th>Stores</th>
                </tr>
              </thead>
              <tbody>
                {heads.map((a) => (
                  <AppRow key={a.slug} app={a} services={services} repos={repos} stores={stores} />
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  )
}
