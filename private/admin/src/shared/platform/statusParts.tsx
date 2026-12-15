import type { ReactNode } from 'react'
import { ago, serviceBadges, short, type Badge, type ServiceRow } from './statusData'

/** Where a part of the status is: loading, failed, or in (with what it could not read). */
export type PartStatus = { loading: boolean; error?: string; errors: string[] }

export function StatusBadge({ badge }: { badge: Badge }) {
  const chip = (
    <span className={`status-badge status-badge--${badge.tone}`} title={badge.title}>
      {badge.text}
    </span>
  )
  return badge.href ? (
    <a href={badge.href} target="_blank" rel="noopener noreferrer" className="status-badge-link">
      {chip}
    </a>
  ) : (
    chip
  )
}

export function StatusBadges({ badges }: { badges: (Badge | null | undefined)[] }) {
  const shown = badges.filter((b): b is Badge => !!b)
  if (!shown.length) return null
  return (
    <span className="status-badges">
      {shown.map((b, i) => (
        <StatusBadge key={`${b.text}:${i}`} badge={b} />
      ))}
    </span>
  )
}

export function ExternalLink({ href, title, children }: { href: string; title?: string; children: ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noopener noreferrer" title={title}>
      {children}
    </a>
  )
}

/** A commit's short id, linked to it on GitHub; its message (or what it is) on hover. */
export function CommitLink({ repo, sha, title }: { repo: string | null | undefined; sha: string; title?: string | null }) {
  const code = <code className="status-sha">{short(sha)}</code>
  return repo ? (
    <ExternalLink href={`https://github.com/${repo}/commit/${sha}`} title={title ?? undefined}>
      {code}
    </ExternalLink>
  ) : (
    <span title={title ?? undefined}>{code}</span>
  )
}

/**
 * What a panel shows before or instead of its rows: "Loading…" until its part is in, the error when
 * it failed, a note when some sources could not be read. True when the rows can be drawn.
 */
export function PartNote({ status }: { status: PartStatus }) {
  if (status.loading) return <p className="muted">Loading…</p>
  if (status.error) return <p className="error">Could not read it: {status.error}</p>
  if (status.errors.length) return <p className="muted">Not everything could be read ({status.errors.join('; ')}): this may be incomplete.</p>
  return null
}

/** Monitoring → Status → Services: each Railway service in each environment. */
export function ServicesPanel({ rows, mobile, status }: { rows: ServiceRow[] | null | undefined; mobile: boolean; status: PartStatus }) {
  const railway = rows?.[0]?.railway
  return (
    <section className="panel">
      <div className="lfd-head">
        <div>
          <h2>Services</h2>
          <p className="muted status-intro">
            Each Railway service in each environment: the commit it runs, a deploy on its way or failed, whether it answers, and
            whether its branch {mobile ? 'has moved on since' : "has changed the service's folder since"}.
          </p>
        </div>
        {railway && (
          <ExternalLink href={railway}>
            <span className="muted status-nowrap">Railway ↗</span>
          </ExternalLink>
        )}
      </div>
      <PartNote status={status} />
      {rows === null && !status.loading && !status.error && <p className="muted">The platform has nothing for this app.</p>}
      {rows && rows.length === 0 && <p className="muted">No services on Railway.</p>}
      {rows && rows.length > 0 && (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Service</th>
                <th className="col-hide-mobile">Environment</th>
                <th>Commit</th>
                <th>State</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((s) => (
                <tr key={`${s.service}:${s.environment}`}>
                  <td>
                    <ExternalLink href={s.railway}>{s.service}</ExternalLink>
                    {s.cron && <span className="muted"> · cron</span>}
                    <span className="status-env-inline muted"> · {s.environment}</span>
                  </td>
                  <td className="muted col-hide-mobile">{s.environment}</td>
                  <td>
                    {s.sha && !s.image ? (
                      <span className="status-commit">
                        <CommitLink repo={s.repo} sha={s.sha} title={s.message} />
                        <span className="muted">
                          {s.branch ? `${s.branch} · ` : ''}
                          {ago(s.deployedAt)}
                        </span>
                      </span>
                    ) : (
                      <span className="muted">{s.image ? 'image' : '–'}</span>
                    )}
                  </td>
                  <td>
                    <StatusBadges badges={serviceBadges(s, mobile)} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
