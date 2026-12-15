import { describe, expect, it } from 'vitest'
import {
  appNameIn,
  cloudflareShown,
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
} from './costsData'
import { SERVICE_COLORS, type ServiceUsage } from './platformData'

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
  })
})

describe('appNameIn', () => {
  it('from the first answer that has the app', () => {
    expect(appNameIn('a', undefined, [{ slug: 'b', name: 'B' }], [{ slug: 'a', name: 'A' }])).toBe('A')
    expect(appNameIn('a', undefined)).toBeUndefined()
  })
})
