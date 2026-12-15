import { CommitLink, ExternalLink, PartNote, StatusBadge, StatusBadges, type PartStatus } from './statusParts'
import {
  ago,
  behindBadge,
  ciBadge,
  ciSummary,
  plural,
  storeRows,
  type Badge,
  type Branch,
  type RepoStatus,
  type StoreCommit,
  type Stores,
} from './statusData'

function branchBadges(r: RepoStatus, name: 'main' | 'development'): Badge[] {
  const out: (Badge | null)[] = []
  const head = r[name]!
  if (name === 'main' && r.promote) {
    out.push(behindBadge({ behind: r.promote.ahead, changed: r.promote.backendChanged }, 'development', 'backend'))
  }
  if (name === 'development' && r.promote?.ahead) {
    out.push({
      tone: r.promote.backendChanged ? 'warn' : 'neutral',
      text: `${r.promote.ahead} ahead`,
      title: `${r.promote.ahead} ahead of main: ${r.promote.backendChanged ? 'the backend changed (make promote takes it live)' : 'no backend change'}`,
    })
  }
  if (name === r.work) out.push(...ciSummary(r.ci, `https://github.com/${r.repo}/actions?query=branch%3A${name}`))
  else if (name === 'main' && r.mainCi.length) out.push(...ciSummary(r.mainCi, `https://github.com/${r.repo}/commit/${head.sha}/checks`))
  return out.filter((b): b is Badge => !!b)
}

function BranchRow({ r, name }: { r: RepoStatus; name: 'main' | 'development' }) {
  const head: Branch | null = r[name]
  if (!head) return null
  return (
    <tr>
      <td>
        <ExternalLink href={`https://github.com/${r.repo}/tree/${name}`}>{name}</ExternalLink>
      </td>
      <td>
        <span className="status-commit">
          <CommitLink repo={r.repo} sha={head.sha} title={head.message} />
          <span className="muted">{ago(head.date)}</span>
        </span>
        {head.message && (
          <span className="status-msg muted col-hide-mobile" title={head.message}>
            {head.message}
          </span>
        )}
      </td>
      <td>
        <StatusBadges badges={branchBadges(r, name)} />
      </td>
    </tr>
  )
}

function PromoteLine({ r }: { r: RepoStatus }) {
  if (!r.development) return <p className="muted">No development branch: work lands on main, which is live.</p>
  if (!r.promote) return null
  if (!r.promote.ahead) return <p className="muted">Nothing waiting for make promote: main has everything development has.</p>
  return (
    <p className="status-line">
      <strong>Waiting for make promote:</strong>{' '}
      <ExternalLink href={`https://github.com/${r.repo}/compare/main...development`}>
        {plural(r.promote.ahead, 'commit')} on development
      </ExternalLink>{' '}
      that main lacks;{' '}
      {r.promote.backendChanged ? (
        <StatusBadge badge={{ tone: 'warn', text: 'the backend changed' }} />
      ) : (
        <span className="muted">no backend change</span>
      )}
    </p>
  )
}

/** Monitoring → Status → Repository: main, what waits for make promote, the latest workflow runs. */
export function RepositoryPanel({ repo, status }: { repo: RepoStatus | null | undefined; status: PartStatus }) {
  return (
    <section className="panel">
      <div className="lfd-head">
        <div>
          <h2>Repository</h2>
          <p className="muted status-intro">
            {repo ? <ExternalLink href={`https://github.com/${repo.repo}`}>{repo.repo}</ExternalLink> : 'GitHub'}: main is live,
            development is where work lands.
          </p>
        </div>
      </div>
      <PartNote status={status} />
      {repo === null && !status.loading && !status.error && <p className="muted">No repository for this app.</p>}
      {repo && (
        <>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Branch</th>
                  <th>Head</th>
                  <th>Checks</th>
                </tr>
              </thead>
              <tbody>
                <BranchRow r={repo} name="main" />
                <BranchRow r={repo} name="development" />
              </tbody>
            </table>
          </div>
          <PromoteLine r={repo} />
          <h3 className="lfd-subhead">Latest workflow runs on {repo.work}</h3>
          {repo.ci.length === 0 ? (
            <p className="muted">No runs.</p>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Workflow</th>
                    <th>Result</th>
                    <th className="col-hide-mobile">Commit</th>
                    <th className="lfd-right">When</th>
                  </tr>
                </thead>
                <tbody>
                  {repo.ci.map((c) => (
                    <tr key={c.workflow ?? c.url ?? c.sha}>
                      <td>{c.workflow ?? '–'}</td>
                      <td>
                        <StatusBadge badge={ciBadge(c)} />
                      </td>
                      <td className="col-hide-mobile">{c.sha ? <CommitLink repo={repo.repo} sha={c.sha} /> : '–'}</td>
                      <td className="lfd-right muted">{ago(c.at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </section>
  )
}

/** A store build's release tag and commit, and how far its branch has moved on since. */
function BuildCommit({ repo, c }: { repo: string | undefined; c: StoreCommit | null | undefined }) {
  if (c === undefined) return <span className="muted">–</span>
  if (c === null) return <span className="muted">no release tag found</span>
  return (
    <span className="status-commit">
      <CommitLink repo={repo} sha={c.sha} title={`release tag ${c.tag}`} />
      <StatusBadges badges={[behindBadge(c, c.ref || 'main', 'app')]} />
    </span>
  )
}

function ReleaseFacts({ repo, stores, storesLoading }: { repo: RepoStatus; stores: Stores | null | undefined; storesLoading: boolean }) {
  const m = repo.mobile
  if (!m) return null
  const tag = (t: string | null) => (t ? <ExternalLink href={`https://github.com/${repo.repo}/releases/tag/${t}`}>{t}</ExternalLink> : '–')
  const since = m.sinceRelease
  const rel = m.release
  return (
    <dl className="lfd-facts">
      <dt>Version in pubspec</dt>
      <dd>
        {m.version ?? '–'} <span className="muted">on {repo.work}</span>
      </dd>
      <dt>Public release</dt>
      <dd>
        {tag(m.public)}
        {since && (
          <>
            {' '}
            <span className="muted">{ago(since.releasedAt)}</span>{' '}
            <StatusBadges
              badges={[
                since.ahead
                  ? {
                      tone: since.appChanged ? 'warn' : 'neutral',
                      text: `${plural(since.ahead, 'commit')} since`,
                      title: since.appChanged ? 'the app changed since' : 'no app change since',
                    }
                  : { tone: 'ok', text: 'nothing since' },
              ]}
            />
          </>
        )}
      </dd>
      <dt>Beta release</dt>
      <dd>{tag(m.beta)}</dd>
      <dt>Last Release run</dt>
      <dd>
        {rel ? (
          <>
            <StatusBadge badge={{ ...ciBadge(rel), text: `${rel.branch ?? 'release'}: ${ciBadge(rel).text}` }} />{' '}
            <span className="muted">{ago(rel.at)}</span>
          </>
        ) : (
          '–'
        )}
      </dd>
      <dt>Oldest version let in</dt>
      <dd>{storesLoading ? <span className="muted">Loading…</span> : (stores?.minAppVersion ?? '–')}</dd>
    </dl>
  )
}

/** Monitoring → Status → Releases and stores (mobile apps): tags, the Release workflow, App Store and Google Play. */
export function ReleasesPanel({
  repo,
  stores,
  repoStatus,
  storesStatus,
}: {
  repo: RepoStatus | null | undefined
  stores: Stores | null | undefined
  repoStatus: PartStatus
  storesStatus: PartStatus
}) {
  const store = stores ? storeRows(stores) : null
  return (
    <section className="panel">
      <h2>Releases and stores</h2>
      <h3 className="lfd-subhead">Releases</h3>
      <PartNote status={repoStatus} />
      {repo && <ReleaseFacts repo={repo} stores={stores} storesLoading={storesStatus.loading} />}
      <h3 className="lfd-subhead">Stores</h3>
      <PartNote status={storesStatus} />
      {stores === null && !storesStatus.loading && !storesStatus.error && <p className="muted">The stores have nothing for this app.</p>}
      {store && store.rows.length > 0 && (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Store</th>
                <th>Version</th>
                <th>State</th>
                <th className="col-hide-mobile">Release tag</th>
              </tr>
            </thead>
            <tbody>
              {store.rows.map((row, i) => (
                <tr key={`${row.store}:${row.version}:${i}`}>
                  <td>{row.store}</td>
                  <td className="status-nowrap">{row.version}</td>
                  <td>
                    <StatusBadge badge={row.badge} />
                  </td>
                  <td className="col-hide-mobile">
                    <BuildCommit repo={repo?.repo} c={row.commit} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {store && store.notes.length > 0 && <p className="muted status-note">{store.notes.join(' · ')}</p>}
    </section>
  )
}
