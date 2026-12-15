import { describe, expect, it } from 'vitest'
import {
  ago,
  appOf,
  behindBadge,
  ciSummary,
  problems,
  serviceBadges,
  storeRows,
  synced,
  type CiRun,
  type ServiceRow,
  type ServicesPart,
  type Stores,
} from './statusData'

const row = (over: Partial<ServiceRow> = {}): ServiceRow => ({
  service: 'api',
  environment: 'production',
  state: 'running',
  pending: null,
  deployedAt: '2026-12-10T10:00:00Z',
  repo: 'learnfromdata/talivo',
  image: false,
  folder: 'api',
  watch: [],
  branch: 'main',
  sha: 'abc1234',
  message: 'A change',
  cron: false,
  railway: 'https://railway.com/project/p?environmentId=e',
  health: { up: true, code: 200, ms: 42 },
  drift: { behind: 0, changed: false },
  ...over,
})

const run = (over: Partial<CiRun> = {}): CiRun => ({
  workflow: 'Backend',
  status: 'completed',
  conclusion: 'success',
  branch: 'development',
  sha: 'abc1234',
  at: null,
  url: null,
  ...over,
})

describe('appOf', () => {
  const part: ServicesPart = {
    generatedAt: '2026-12-15T10:00:00Z',
    errors: [],
    apps: [
      { slug: 'talivo', name: 'Talivo', color: '#000', mobile: true, services: [row()] },
      { slug: 'learnfromdata', name: 'learnfromdata', color: '#111', mobile: false, services: [] },
    ],
  }
  it('picks the current app', () => {
    expect(appOf(part, 'talivo')?.name).toBe('Talivo')
  })
  it('is undefined while the part is coming, null when it has no such app', () => {
    expect(appOf(undefined, 'talivo')).toBeUndefined()
    expect(appOf(part, 'mesozoica')).toBeNull()
  })
})

describe('serviceBadges', () => {
  const texts = (s: ServiceRow, mobile = false) => serviceBadges(s, mobile).map((b) => `${b.tone}:${b.text}`)

  it('a running service that answers and runs its branch head', () => {
    expect(texts(row())).toEqual(['ok:up', 'ok:= main'])
  })
  it('down, deploying, failed', () => {
    expect(texts(row({ health: { up: false, code: 502, ms: 10 } }))).toEqual(['bad:down', 'ok:= main'])
    expect(texts(row({ state: 'deploying', pending: 'BUILDING' }))[0]).toBe('busy:deploying')
    expect(texts(row({ state: 'failed', pending: 'FAILED' }))[0]).toBe('bad:last deploy failed')
  })
  it('a service with no health check says it runs', () => {
    expect(texts(row({ health: null, drift: null }))).toEqual(['ok:running'])
  })
  it('behind its branch: warn only when its folder changed (any commit for a mobile app)', () => {
    expect(texts(row({ drift: { behind: 3, changed: true } }))).toContain('warn:3 behind main')
    expect(texts(row({ drift: { behind: 3, changed: false } }))).toContain('neutral:3 behind main')
    expect(texts(row({ drift: { behind: 3, changed: false } }), true)).toContain('warn:3 behind main')
  })
  it('a rewritten history', () => {
    expect(texts(row({ drift: { behind: null, changed: false, rewritten: true } }))).toContain('neutral:same code as main')
    expect(texts(row({ drift: { behind: null, changed: false, rewritten: true } }), true)).toContain('warn:not on main')
  })
})

describe('helpers', () => {
  it('synced leaves learnfromdata alone', () => {
    expect(synced({ behind: 2, changed: false }, false)).toEqual({ behind: 2, changed: false })
    expect(synced({ behind: 2, changed: false }, true)?.changed).toBe(true)
  })
  it('behindBadge', () => {
    expect(behindBadge(null, 'main', 'app')).toBeNull()
    expect(behindBadge({ behind: 0 }, 'main', 'app')?.text).toBe('= main')
  })
  it('ciSummary: failures, then running or green', () => {
    expect(ciSummary([run(), run({ workflow: 'Flutter' })], 'x').map((b) => b.text)).toEqual(['CI green'])
    expect(ciSummary([run({ conclusion: 'failure' }), run({ workflow: 'Flutter', status: 'in_progress', conclusion: null })], 'x').map((b) => b.text)).toEqual([
      'Backend: failure',
      'CI running',
    ])
    expect(ciSummary([], 'x')).toEqual([])
  })
  it('ago', () => {
    const now = Date.parse('2026-12-15T12:00:00Z')
    expect(ago('2026-12-15T11:59:30Z', now)).toBe('just now')
    expect(ago('2026-12-15T11:30:00Z', now)).toBe('30 min ago')
    expect(ago('2026-12-15T09:00:00Z', now)).toBe('3 h ago')
    expect(ago('2026-12-10T12:00:00Z', now)).toBe('5 days ago')
    expect(ago(null, now)).toBe('')
  })
})

describe('storeRows', () => {
  const stores: Stores = {
    ios: {
      appId: '123',
      live: '1.4.8',
      liveCommit: { tag: 'v1.4.8', sha: 'aaa1111', ref: 'main', behind: 0, changed: false },
      latest: { version: '1.4.9', state: 'WAITING_FOR_REVIEW', commit: null },
      build: { version: '1.4.9', build: '53', state: 'VALID', at: null },
    },
    android: {
      production: { name: '52 (1.4.8)', codes: ['52'], status: 'inProgress', fraction: 0.2 },
      internal: { name: '53 (1.4.9)', codes: ['53'], status: 'completed', fraction: null },
      beta: { name: '50 (1.4.7)', codes: ['50'], status: 'completed', fraction: null },
    },
    package: 'ai.learnfromdata.talivo',
    iosConfigured: true,
    androidConfigured: true,
    minAppVersion: '1.3.0',
  }
  it('lists live, in review and the test tracks ahead of production', () => {
    const { rows, notes } = storeRows(stores)
    expect(rows.map((r) => `${r.store} ${r.version} ${r.badge.text}`)).toEqual([
      'App Store 1.4.8 live',
      'App Store 1.4.9 waiting for review',
      'Google Play 52 (1.4.8) 20% rollout',
      'Google Play 53 (1.4.9) internal testing',
    ])
    expect(rows[0].badge.href).toBe('https://apps.apple.com/app/id123')
    expect(notes).toEqual([])
  })
  it('notes a store it could not read', () => {
    expect(storeRows({ ...stores, ios: null, android: null, iosConfigured: false }).notes).toEqual(['App Store: keys not set', 'Google Play: not read'])
  })
})

describe('problems', () => {
  it('collects what needs a look', () => {
    const out = problems(
      [row({ state: 'crashed' }), row({ service: 'web', health: { up: false, code: null, ms: null } })],
      {
        repo: 'r',
        development: null,
        main: null,
        work: 'main',
        promote: null,
        ci: [run({ conclusion: 'failure' })],
        mainCi: [],
        mobile: null,
      },
      { ios: null, android: { production: { name: '1', codes: ['1'], status: 'halted', fraction: null } }, package: null, iosConfigured: false, androidConfigured: true, minAppVersion: null },
    )
    expect(out).toEqual(['api (production): crashed', 'web (production) is not answering', 'CI Backend: failure', 'Google Play: rollout halted'])
  })
  it('nothing while the parts are coming', () => {
    expect(problems(undefined, undefined, undefined)).toEqual([])
  })
})
