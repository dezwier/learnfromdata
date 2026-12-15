import { describe, expect, it } from 'vitest'
import {
  appCostRows,
  appNameIn,
  appsFor,
  cloudflareShown,
  googleAppBars,
  googleTotal,
  llmAppBars,
  llmTotals,
  r2Totals,
  daysHint,
  gb,
  googleMoney,
  googleShown,
  googleUnit,
  int,
  serviceCostRows,
  stackedBars,
  stepWords,
  type Cloudflare,
  type Google,
  type Llm,
  type LlmApp,
} from './costsData'
import { ALL_APPS, SERVICE_COLORS, isAll, type AppUsage, type ServiceUsage } from './platformData'

const fx = { eurPerUsd: 0.5, date: null, source: 'ECB' }

function google(over: Partial<Google> = {}): Google {
  return { range: '7d', kind: 'ai', days: ['2026-12-14', '2026-12-15'], connected: true, currency: 'EUR', apps: [], errors: [], fx, ...over }
}
const gApp = (slug: string, cost: number) => ({ slug, name: slug, color: '#000', cost, daily: [], dailyByService: {}, breakdown: [] })

function cloudflare(over: Partial<Cloudflare> = {}): Cloudflare {
  return { range: '7d', connected: true, apps: [], month: null, errors: [], fx, ...over }
}

describe('formats', () => {
  it('counts, sizes, days and steps', () => {
    expect(int(null)).toBe('–')
    expect(int(0)).toBe('0')
    expect(gb(null)).toBe('–')
    expect(gb(0.0042)).toBe('4.2 MB')
    expect(gb(0.25)).toBe('250 MB')
    expect(gb(3.456)).toBe('3.46 GB')
    expect(daysHint(1)).toBe('today (UTC)')
    expect(daysHint(7)).toBe('last 7 days (UTC)')
    expect(stepWords(3600)).toBe('per hour')
    expect(stepWords(undefined)).toBe('')
  })
  it("Google's amounts in euros, dollars converted, another currency as is", () => {
    expect(googleMoney(2, 'EUR', fx)).toBe('€2.00')
    expect(googleMoney(2, null, fx)).toBe('€2.00')
    expect(googleMoney(2, 'USD', fx)).toBe('€1.00')
    expect(googleMoney(2, 'GBP', fx)).toBe('2.00 GBP')
    expect(googleMoney(null, 'EUR', fx)).toBe('–')
    expect(googleUnit('USD')).toBe('EUR')
    expect(googleUnit('GBP')).toBe('GBP')
  })
})

describe('stackedBars', () => {
  it('one series per key, coloured in order, unnamed as a dash', () => {
    const bars = stackedBars({ chat: [['2026-12-14', 1], ['2026-12-15', 2]], '': [['2026-12-14', 0], ['2026-12-15', 3]] })
    expect(bars).toEqual([
      { label: 'chat', color: SERVICE_COLORS[0], values: [1, 2] },
      { label: '–', color: SERVICE_COLORS[1], values: [0, 3] },
    ])
  })
})

describe('serviceCostRows', () => {
  it('keeps each service its colour, the costliest first, staging named', () => {
    const svc = (name: string, environment: string, monthCost: number) => ({ name, environment, monthCost }) as ServiceUsage
    const rows = serviceCostRows([svc('api', 'production', 1), svc('db', 'production', 3), svc('api', 'staging', 2)])
    expect(rows).toEqual([
      { name: 'db', color: SERVICE_COLORS[1], cost: 3 },
      { name: 'api (staging)', color: SERVICE_COLORS[2], cost: 2 },
      { name: 'api', color: SERVICE_COLORS[0], cost: 1 },
    ])
  })
})

describe('googleShown', () => {
  it('hosting: an app with Cloud projects', () => {
    expect(googleShown(google({ apps: [gApp('a', 0)] }), 'a', 'hosting')).toBe(true)
    expect(googleShown(google({ apps: [gApp('b', 5)] }), 'a', 'hosting')).toBe(false)
  })
  it('AI: only with cost in the range', () => {
    expect(googleShown(google({ apps: [gApp('a', 0)] }), 'a', 'ai')).toBe(false)
    expect(googleShown(google({ apps: [gApp('a', 0.2)] }), 'a', 'ai')).toBe(true)
  })
  it('all apps: any app (AI: with cost, counting other projects); not connected: Hosting says so', () => {
    expect(googleShown(google({ apps: [gApp('a', 0)] }), ALL_APPS, 'hosting')).toBe(true)
    expect(googleShown(google({ apps: [gApp('a', 0)] }), ALL_APPS, 'ai')).toBe(false)
    expect(googleShown(google({ apps: [gApp('a', 0)], otherProjects: [{ project: 'x', cost: 1 }] }), ALL_APPS, 'ai')).toBe(true)
    expect(googleShown(google({ apps: [] }), ALL_APPS, 'hosting')).toBe(false)
    expect(googleShown(google({ connected: false }), ALL_APPS, 'hosting')).toBe(true)
    expect(googleShown(google({ connected: false }), ALL_APPS, 'ai')).toBe(false)
  })
  it('not connected: left out; errors: shown', () => {
    expect(googleShown(google({ connected: false, apps: [gApp('a', 1)] }), 'a', 'hosting')).toBe(false)
    expect(googleShown(google({ errors: ['x'] }), 'a', 'ai')).toBe(true)
    expect(googleShown(undefined, 'a', 'ai')).toBe(false)
  })
})

describe('cloudflareShown', () => {
  const r2 = { slug: 'a', name: 'A', color: '#000', storedGb: 0, objects: 0, classA: 0, classB: 0, buckets: [], series: { storedGb: [], classA: [], classB: [] }, monthClassA: 0, monthClassB: 0, monthListCost: 0 }
  it('an app with a bucket, or a failure', () => {
    expect(cloudflareShown(cloudflare({ apps: [r2] }), 'a')).toBe(true)
    expect(cloudflareShown(cloudflare({ apps: [r2] }), 'b')).toBe(false)
    expect(cloudflareShown(cloudflare({ connected: false, apps: [r2] }), 'a')).toBe(false)
    expect(cloudflareShown(cloudflare({ errors: ['x'] }), 'a')).toBe(true)
    expect(cloudflareShown(cloudflare({ apps: [r2] }), ALL_APPS)).toBe(true)
    expect(cloudflareShown(cloudflare(), ALL_APPS)).toBe(false)
  })
  it('all apps: added up, with the requests of buckets that are no app\'s', () => {
    const b = { ...r2, slug: 'b', storedGb: 2, objects: 5, classA: 3, classB: 4 }
    const other = { storedGb: 0, objects: 0, classA: 10, classB: 20 }
    expect(r2Totals([{ ...r2, storedGb: 1, objects: 1, classA: 1, classB: 1 }, b], other)).toEqual({ storedGb: 3, objects: 6, classA: 14, classB: 25 })
    expect(r2Totals([b], null)).toEqual({ storedGb: 2, objects: 5, classA: 3, classB: 4 })
  })
})

describe('all apps', () => {
  it('isAll and appsFor: every app, or the one', () => {
    expect(isAll(ALL_APPS)).toBe(true)
    expect(isAll('talivo')).toBe(false)
    const apps = [{ slug: 'a' }, { slug: 'b' }]
    expect(appsFor(apps, ALL_APPS)).toEqual(apps)
    expect(appsFor(apps, 'b')).toEqual([{ slug: 'b' }])
    expect(appsFor(apps, 'c')).toEqual([])
    expect(appsFor(undefined, ALL_APPS)).toEqual([])
  })
  it("Railway: one bar per app in its colour, with its projection, the costliest projection first", () => {
    const app = (slug: string, monthCost: number, projectedCost: number) => ({ slug, name: slug.toUpperCase(), color: `#${slug}`, monthCost, projectedCost }) as AppUsage
    expect(appCostRows([app('a', 2, 3), app('b', 1, 5)])).toEqual([
      { name: 'B', color: '#b', cost: 1, projected: 5 },
      { name: 'A', color: '#a', cost: 2, projected: 3 },
    ])
  })
  it('Google: the whole bill with other projects; a bar per app with cost, then the other projects', () => {
    const a = { ...gApp('a', 2), color: '#a', daily: [['2026-12-14', 1], ['2026-12-15', 1]] as [string, number][] }
    const data = google({ apps: [a, gApp('b', 0)], otherProjects: [{ project: 'Other Cloud projects', cost: 0.5 }], otherDaily: [['2026-12-14', 0], ['2026-12-15', 0.5]] })
    expect(googleTotal(data, data.apps, true)).toBe(2.5)
    expect(googleTotal(data, [a], false)).toBe(2)
    expect(googleAppBars(data, data.apps)).toEqual([
      { label: 'a', color: '#a', values: [1, 1] },
      { label: 'Other Cloud projects', color: SERVICE_COLORS[9], values: [0, 0.5] },
    ])
    expect(googleAppBars(google({ apps: [a], otherDaily: [['2026-12-14', 0]] }), [a])).toHaveLength(1)
  })
  it('OpenAI: added up; a bar per app, then what no app recorded', () => {
    const app = (slug: string, costUsd: number) =>
      ({ slug, name: slug, color: `#${slug}`, costUsd, calls: 1, tokens: 10, images: 0, daily: [['2026-12-15', costUsd]] }) as unknown as LlmApp
    const apps = [app('a', 1), app('b', 2)]
    expect(llmTotals(apps)).toEqual({ costUsd: 3, calls: 2, tokens: 20, images: 0 })
    const llm = { days: ['2026-12-15'], apps, account: null } as unknown as Llm
    expect(llmAppBars(llm, apps, '#999').map((b) => b.label)).toEqual(['a', 'b'])
    const billed = { ...llm, account: { costUsd: 4, daily: [], unrecordedUsd: 1, unrecordedDaily: [['2026-12-15', 1]] } } as Llm
    expect(llmAppBars(billed, apps, '#999')[2]).toEqual({ label: 'Not recorded', color: '#999', values: [1] })
  })
})

describe('appNameIn', () => {
  it('from the first answer that has the app', () => {
    expect(appNameIn('a', undefined, [{ slug: 'b', name: 'B' }], [{ slug: 'a', name: 'A' }])).toBe('A')
    expect(appNameIn('a', undefined)).toBeUndefined()
  })
})
