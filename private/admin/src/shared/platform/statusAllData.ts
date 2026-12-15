import { behindBadge, rewrittenBadge, short, synced, type AppHead, type Badge, type ServiceRow, type Tone } from './statusData'

/**
 * Monitoring → Status for every app at once (the public hub's /hub/all/): the pure parts. As the
 * old App Monitoring page's status matrix (private/platform app/static/app.js, railCell and on).
 */

/** The apps the parts name, the mobile apps first, from the first part that is in. */
export function appHeads(...parts: ({ apps: AppHead[] } | undefined)[]): AppHead[] {
  const first = parts.find((p) => p && p.apps.length)
  const heads = (first?.apps ?? []).map(({ slug, name, color, mobile }) => ({ slug, name, color, mobile }))
  return [...heads.filter((a) => a.mobile), ...heads.filter((a) => !a.mobile)]
}

/**
 * Where an app's own status is: this page's address (/<prefix>/<slug>/app/<view>) with the
 * other app's slug, as the site's page around the frame has it (/<prefix>/<slug>/#status).
 */
export function appPageHref(pathname: string, slug: string, view = 'status'): string {
  const m = /^\/([a-z0-9-]+)\/[a-z0-9_-]+\/app(?:\/|$)/.exec(pathname)
  return `/${m ? m[1] : 'hub'}/${slug}/#${view}`
}

const isBad = (s: ServiceRow) => s.state === 'failed' || s.state === 'crashed' || (!!s.health && !s.health.up)
const isUp = (s: ServiceRow) => !isBad(s) && s.state !== 'deploying' && s.state !== 'none'
const lagging = (s: ServiceRow, mobile: boolean) => !!synced(s.drift, mobile)?.changed

/** One badge for an environment's services: "5/5 up", "deploying (4/5 up)", each service on hover. */
export function servicesSummary(services: ServiceRow[], mobile: boolean): Badge {
  const n = services.length
  const up = services.filter(isUp).length
  const bad = services.some(isBad)
  const deploying = services.some((s) => s.state === 'deploying')
  const tone: Tone = up < n ? (bad ? 'bad' : deploying ? 'busy' : 'warn') : 'ok'
  const text = up < n && deploying && !bad ? `deploying (${up}/${n} up)` : `${up}/${n} up`
  const title = services
    .map((s) => {
      const state = s.health && !s.health.up ? 'down' : s.state === 'none' ? 'not deployed' : s.state
      return [
        `${s.service}: ${state}`,
        s.health?.up && s.health.ms != null && `${s.health.ms} ms`,
        s.sha && `runs ${short(s.sha)}`,
        lagging(s, mobile) && `behind ${s.branch}`,
        s.pending && `latest deploy ${s.pending.toLowerCase()}`,
      ]
        .filter(Boolean)
        .join(', ')
    })
    .join('\n')
  return { tone, text, title, href: services[0]?.railway || undefined }
}

/**
 * An environment's newest deploy from git, and how it stands to its branch: "deployed" when every
 * service runs the head (learnfromdata: its folder there), "3/5 deployed", or how far behind.
 */
export function deployCheck(services: ServiceRow[], mobile: boolean): { newest: ServiceRow | null; check: Badge | null } {
  const withCode = services.filter((s) => s.sha && !s.image)
  const newest = [...withCode].sort((x, y) => (y.deployedAt ?? '').localeCompare(x.deployedAt ?? ''))[0] ?? null
  const d = newest && synced(newest.drift, mobile)
  if (!newest || !d) return { newest, check: null }
  const branch = newest.branch ?? 'its branch'
  if (d.rewritten) return { newest, check: rewrittenBadge(d, branch, mobile) }
  if (d.behind !== 0) return { newest, check: behindBadge(d, branch, mobile ? 'code' : "service's folder") }
  const behind = withCode.filter((s) => lagging(s, mobile))
  const check: Badge = behind.length
    ? { tone: 'warn', text: `${withCode.length - behind.length}/${withCode.length} deployed`, title: `behind ${branch}: ${behind.map((s) => s.service).join(', ')}` }
    : { tone: 'ok', text: 'deployed', title: `runs the head of ${branch}` }
  return { newest, check }
}
