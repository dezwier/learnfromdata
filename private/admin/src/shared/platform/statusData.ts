import { useQuery } from '@tanstack/react-query'
import { platformFetch } from './platformData'

/**
 * Monitoring → Status: what an app runs where (Railway, GitHub, the stores) and whether it answers.
 * The platform service answers it in three parts, each from its own cache (private/platform
 * app/status.py, app/stores.py): services (Railway and health), repos (GitHub), stores.
 */

// ---- GET api/status/services

export type Health = { up: boolean; code: number | null; ms: number | null }
/** How far a running commit is behind its branch; `changed`: the commits since touch the service's folder. */
export type Drift = { behind: number | null; changed: boolean; rewritten?: boolean }
export type ServiceState = 'running' | 'deploying' | 'failed' | 'crashed' | 'sleeping' | 'none'
export type ServiceRow = {
  service: string
  environment: string
  state: ServiceState
  /** the newest deploy's status when it is not the one running (BUILDING, FAILED, ...) */
  pending: string | null
  deployedAt: string | null
  repo: string | null
  image: boolean
  folder: string | null
  watch: string[]
  branch: string | null
  sha: string | null
  message: string | null
  cron: boolean
  /** the environment's canvas on Railway */
  railway: string
  health: Health | null
  drift: Drift | null
}

// ---- GET api/status/repos

export type Branch = { name: string; sha: string; date: string; message: string | null }
export type CiRun = {
  workflow: string | null
  status: string | null
  conclusion: string | null
  branch: string | null
  sha: string
  at: string | null
  url: string | null
}
export type MobileRepo = {
  version: string | null
  public: string | null
  beta: string | null
  sinceRelease: { ahead: number; appChanged: boolean; releasedAt: string | null } | null
  release: CiRun | null
}
export type RepoStatus = {
  repo: string
  development: Branch | null
  main: Branch | null
  /** the branch work lands on: development, or main where there is none */
  work: string
  promote: { ahead: number; behind: number; backendChanged: boolean } | null
  ci: CiRun[]
  mainCi: CiRun[]
  mobile: MobileRepo | null
}

// ---- GET api/status/stores

/** A store build's release tag and commit, and how far its branch (`ref`) has moved on since. */
export type StoreCommit = { tag: string; sha: string; ref: string; behind?: number; changed?: boolean }
export type IosStore = {
  appId: string
  live: string | null
  liveCommit?: StoreCommit | null
  latest: { version: string; state: string; commit?: StoreCommit | null } | null
  build: { version: string | null; build: string | null; state: string | null; at: string | null; commit?: StoreCommit | null } | null
}
export type PlayRelease = { name: string | null; codes: string[]; status: string | null; fraction: number | null; commit?: StoreCommit | null }
export type Stores = {
  ios: IosStore | null
  /** track (production, beta, alpha, internal) → its release that matters */
  android: Record<string, PlayRelease> | null
  package: string | null
  iosConfigured: boolean
  androidConfigured: boolean
  minAppVersion: string | null
}

// ---- the parts

export type AppHead = { slug: string; name: string; color: string; mobile: boolean }
type Part<K extends string, V> = { generatedAt: string; apps: (AppHead & Record<K, V>)[]; errors: string[] }
export type ServicesPart = Part<'services', ServiceRow[]>
export type ReposPart = Part<'repo', RepoStatus | null>
export type StoresPart = Part<'stores', Stores | null>
export type StatusPartName = 'services' | 'repos' | 'stores'

function useStatusPart<T>(part: StatusPartName, minutes: number) {
  return useQuery({
    queryKey: ['platform', 'status', part],
    queryFn: () => platformFetch<T>(`api/status/${part}`),
    refetchInterval: minutes * 60_000,
  })
}

/** Railway and health: every minute, as the service keeps it. */
export const useStatusServices = () => useStatusPart<ServicesPart>('services', 1)
/** GitHub: every 3 minutes. */
export const useStatusRepos = () => useStatusPart<ReposPart>('repos', 3)
/** App Store and Google Play: every 5 minutes. */
export const useStatusStores = () => useStatusPart<StoresPart>('stores', 5)

/** One app's entry of a part: undefined while the part is not in, null when it has no such app. */
export function appOf<A extends { slug: string }>(part: { apps: A[] } | undefined, slug: string): A | null | undefined {
  if (!part) return undefined
  return part.apps.find((a) => a.slug === slug) ?? null
}

// ---- badges

export type Tone = 'ok' | 'warn' | 'bad' | 'busy' | 'neutral'
export type Badge = { tone: Tone; text: string; title?: string; href?: string }

export const short = (sha: string | null | undefined) => (sha ?? '').slice(0, 7)
export const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`

export function ago(iso: string | null | undefined, now = Date.now()): string {
  if (!iso) return ''
  const s = Math.max(0, (now - new Date(iso).getTime()) / 1000)
  if (s < 90) return 'just now'
  if (s < 5400) return `${Math.round(s / 60)} min ago`
  if (s < 129600) return `${Math.round(s / 3600)} h ago`
  return `${Math.round(s / 86400)} days ago`
}

const STATE: Record<ServiceState, [Tone, string]> = {
  running: ['ok', 'running'],
  deploying: ['busy', 'deploying'],
  failed: ['bad', 'last deploy failed'],
  crashed: ['bad', 'crashed'],
  sleeping: ['neutral', 'sleeping'],
  none: ['neutral', 'not deployed'],
}

/**
 * The drift the page shows. A mobile app's services deploy every push (no watch paths), so they
 * should run their branch's own commit: any commit behind counts. learnfromdata keeps watch paths:
 * only its folder counts.
 */
export function synced(drift: Drift | null, mobile: boolean): Drift | null {
  if (!drift || !mobile) return drift
  return { ...drift, changed: !!drift.rewritten || (drift.behind ?? 0) > 0 || drift.changed }
}

/** "= main", or "3 behind main" (warn when those commits change what it is about). */
export function behindBadge(info: { behind?: number | null; changed?: boolean } | null | undefined, ref: string, what: string): Badge | null {
  if (!info || info.behind == null) return null
  if (info.behind === 0) return { tone: 'ok', text: `= ${ref}` }
  return info.changed
    ? { tone: 'warn', text: `${info.behind} behind ${ref}`, title: `${ref} has changed the ${what} since` }
    : { tone: 'neutral', text: `${info.behind} behind ${ref}`, title: `${ref} moved on, but not in the ${what}` }
}

/** A service's badges: its state, whether it answers, and whether its branch changed its folder since. */
export function serviceBadges(s: ServiceRow, mobile: boolean): Badge[] {
  const out: Badge[] = []
  const [tone, text] = STATE[s.state] ?? ['neutral', s.state]
  if (s.state !== 'running' || !s.health) {
    out.push({ tone, text, title: s.pending ? `latest deploy ${s.pending.toLowerCase()}` : undefined })
  }
  if (s.health) {
    out.push(
      s.health.up
        ? { tone: 'ok', text: 'up', title: [s.health.code && `HTTP ${s.health.code}`, s.health.ms != null && `${s.health.ms} ms`].filter(Boolean).join(', ') }
        : { tone: 'bad', text: 'down', title: s.health.code ? `HTTP ${s.health.code}` : 'no answer' },
    )
  }
  const d = synced(s.drift, mobile)
  const branch = s.branch ?? 'its branch'
  const b = d?.rewritten ? rewrittenBadge(d, branch, mobile) : behindBadge(d, branch, mobile ? 'code' : "service's folder")
  if (b) out.push(b)
  return out
}

/** A running commit that is no longer in its branch's history (a force push). */
export function rewrittenBadge(d: Drift, branch: string, mobile: boolean): Badge {
  const title = `its commit is no longer in ${branch}'s history`
  if (mobile) return { tone: 'warn', text: `not on ${branch}`, title }
  return d.changed ? { tone: 'warn', text: `older than ${branch}`, title } : { tone: 'neutral', text: `same code as ${branch}`, title }
}

const failed = (r: CiRun) => r.status === 'completed' && !['success', 'skipped', 'cancelled'].includes(r.conclusion ?? '')

export function ciBadge(r: CiRun): Badge {
  const tone: Tone =
    r.status !== 'completed' ? 'busy' : r.conclusion === 'success' ? 'ok' : r.conclusion === 'skipped' || r.conclusion === 'cancelled' ? 'neutral' : 'bad'
  const text = r.status !== 'completed' ? 'running' : (r.conclusion ?? 'done')
  return { tone, text, title: [r.sha, ago(r.at)].filter(Boolean).join(' · '), href: r.url ?? undefined }
}

/** A set of runs in short: each failing one, then "CI running" or "CI green". */
export function ciSummary(runs: CiRun[], allRuns: string): Badge[] {
  const failing = runs.filter(failed)
  const running = runs.filter((c) => c.status !== 'completed')
  const out: Badge[] = failing.map((c) => ({ ...ciBadge(c), text: `${c.workflow}: ${c.conclusion}` }))
  if (running.length) {
    out.push({ tone: 'busy', text: 'CI running', title: running.map((c) => c.workflow).join(', '), href: (running.length === 1 && running[0].url) || allRuns })
  }
  if (!failing.length && !running.length && runs.length) {
    out.push({ tone: 'ok', text: 'CI green', title: runs.map((c) => c.workflow).join(', '), href: allRuns })
  }
  return out
}

/** A branch head's badges: how it stands to the other branch (make promote), then its CI. */
export function branchBadges(r: RepoStatus, name: 'main' | 'development'): Badge[] {
  const out: (Badge | null)[] = []
  const head = r[name]
  if (!head) return []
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

const pretty = (s: string) => s.toLowerCase().replaceAll('_', ' ')

/** App Store Connect's appStoreState. */
const ASC_STATE: Record<string, [Tone, string]> = {
  READY_FOR_SALE: ['ok', 'live'],
  WAITING_FOR_REVIEW: ['busy', 'waiting for review'],
  IN_REVIEW: ['busy', 'in review'],
  PROCESSING_FOR_APP_STORE: ['busy', 'processing'],
  PENDING_DEVELOPER_RELEASE: ['warn', 'approved, not released'],
  PENDING_APPLE_RELEASE: ['busy', 'approved, releasing'],
  PREPARE_FOR_SUBMISSION: ['neutral', 'preparing'],
  READY_FOR_REVIEW: ['warn', 'not submitted'],
  REJECTED: ['bad', 'rejected'],
  METADATA_REJECTED: ['bad', 'metadata rejected'],
  INVALID_BINARY: ['bad', 'invalid binary'],
  DEVELOPER_REJECTED: ['neutral', 'withdrawn'],
}

export function ascBadge(state: string): Badge {
  const [tone, text] = ASC_STATE[state] ?? ['neutral', pretty(state)]
  return { tone, text }
}

/** A Play release: rolling out, halted, live, or a test track. */
export function playBadge(track: string, r: PlayRelease): Badge {
  if (track !== 'production') return { tone: 'busy', text: `${track} testing` }
  if (r.status === 'inProgress') return { tone: 'busy', text: `${Math.round((r.fraction ?? 0) * 100)}% rollout` }
  if (r.status === 'halted') return { tone: 'bad', text: 'halted' }
  return { tone: 'ok', text: 'live' }
}

const playCode = (r: PlayRelease) => Math.max(0, ...r.codes.map(Number))

/** Google Play's tracks to show: production, and each test track ahead of it. */
export function playTracks(android: Record<string, PlayRelease>): [string, PlayRelease][] {
  const prod = android.production
  return Object.entries(android).filter(([k, r]) => k === 'production' || !prod || playCode(r) > playCode(prod))
}

/** One store build as the page lists it. `commit`: undefined when unknown, null when no release tag matched. */
export type StoreRow = { store: 'App Store' | 'Google Play'; version: string; badge: Badge; commit?: StoreCommit | null }

/** The stores' rows (live, on its way, test builds), and a note for a store that could not be read. */
export function storeRows(s: Stores): { rows: StoreRow[]; notes: string[] } {
  const rows: StoreRow[] = []
  const notes: string[] = []
  const i = s.ios
  if (!i) notes.push(`App Store: ${s.iosConfigured ? 'not read' : 'keys not set'}`)
  else {
    // App Store Connect's page of the app, where a version in review or waiting is followed
    const asc = i.appId ? `https://appstoreconnect.apple.com/apps/${i.appId}/distribution` : undefined
    const next = i.latest && i.latest.version !== i.live ? i.latest : null
    if (i.live) {
      const href = i.appId ? `https://apps.apple.com/app/id${i.appId}` : undefined
      rows.push({ store: 'App Store', version: i.live, badge: { tone: 'ok', text: 'live', title: href && 'Open on the App Store', href }, commit: i.liveCommit })
    }
    if (next) rows.push({ store: 'App Store', version: next.version, badge: { ...ascBadge(next.state), title: asc && 'Open in App Store Connect', href: asc }, commit: next.commit })
    if (!i.live && !next) rows.push({ store: 'App Store', version: '–', badge: { tone: 'neutral', text: 'not live' } })
    const b = i.build
    if (b && b.version !== i.live && (!next || b.version !== next.version)) {
      rows.push({ store: 'App Store', version: `${b.version ?? '?'} (${b.build ?? '?'})`, badge: { tone: 'busy', text: 'TestFlight' }, commit: b.commit })
    }
  }
  const a = s.android
  if (!a) notes.push(`Google Play: ${s.androidConfigured ? 'not read' : 'keys not set'}`)
  else {
    const play = s.package ? `https://play.google.com/store/apps/details?id=${s.package}` : undefined
    if (!a.production) rows.push({ store: 'Google Play', version: '–', badge: { tone: 'neutral', text: 'not live' } })
    for (const [track, r] of playTracks(a)) {
      const badge = playBadge(track, r)
      if (track === 'production' && play) Object.assign(badge, { href: play, title: 'Open on Google Play' })
      rows.push({ store: 'Google Play', version: r.name || r.codes.join(', '), badge, commit: r.commit })
    }
  }
  return { rows, notes }
}

/** What needs a look, from the parts in so far: services down or broken, red CI, a failed release, the stores. */
export function problems(services: ServiceRow[] | null | undefined, repo: RepoStatus | null | undefined, stores: Stores | null | undefined): string[] {
  const out: string[] = []
  for (const s of services ?? []) {
    if (s.state === 'failed' || s.state === 'crashed') out.push(`${s.service} (${s.environment}): ${STATE[s.state][1]}`)
    if (s.health && !s.health.up) out.push(`${s.service} (${s.environment}) is not answering`)
  }
  if (repo) {
    for (const c of repo.ci) if (failed(c)) out.push(`CI ${c.workflow}: ${c.conclusion}`)
    const rel = repo.mobile?.release
    if (rel && rel.status === 'completed' && rel.conclusion !== 'success') out.push(`Release ${rel.branch}: ${rel.conclusion}`)
  }
  const latest = stores?.ios?.latest
  if (latest && ascBadge(latest.state).tone === 'bad') out.push(`App Store ${latest.version}: ${ascBadge(latest.state).text}`)
  if (stores?.android?.production?.status === 'halted') out.push('Google Play: rollout halted')
  return out
}

export const timeOf = (iso: string) => new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
