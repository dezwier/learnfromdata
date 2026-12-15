import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { CURRENT } from '../../lib/route'

/**
 * The platform service's data (private/platform: Railway, Cloudflare, OpenAI, Google, status),
 * for Monitoring and Costs. Admins read it at /admin/_platform/ (nginx; in dev Vite's proxy), the
 * public site at /monitoring/app/. Every answer comes from the service's cache of a few minutes.
 */
export function platformBase(): string {
  return window.location.hostname === 'learnfromdata.ai' ? '/monitoring/app/' : '/admin/_platform/'
}

export async function platformFetch<T>(path: string): Promise<T> {
  const res = await fetch(platformBase() + path, { redirect: 'manual' })
  if (res.type === 'opaqueredirect') {
    // Signed out: the site's page around us signs in again.
    ;(window.top ?? window).location.reload()
    throw new Error('Signed out')
  }
  const body = (await res.json().catch(() => ({}))) as { detail?: string }
  if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`)
  return body as T
}

/**
 * The slug that shows every app at once (the public hub's "All apps"): the views add up the apps,
 * split their bars and tables per app, and count what is no app's (other buckets, Cloud projects).
 * Any other slug shows that one app.
 */
export const ALL_APPS = 'all'

export function isAll(slug: string = CURRENT.slug): boolean {
  return slug === ALL_APPS
}

export type RangeId = '24h' | '7d' | '30d'
export const RANGES: { id: RangeId; label: string }[] = [
  { id: '24h', label: '24 hours' },
  { id: '7d', label: '7 days' },
  { id: '30d', label: '30 days' },
]

const RANGE_KEY = 'lfd-usage-range'

/** The range of the platform's views, one for all of them, kept in this browser. */
export function usePlatformRange(): [RangeId, (r: RangeId) => void] {
  const [range, setRange] = useState<RangeId>(() => {
    try {
      const saved = localStorage.getItem(RANGE_KEY)
      return RANGES.some((r) => r.id === saved) ? (saved as RangeId) : '7d'
    } catch {
      return '7d'
    }
  })
  function choose(next: RangeId) {
    setRange(next)
    try {
      localStorage.setItem(RANGE_KEY, next)
    } catch {
      // Private mode: not kept.
    }
  }
  return [range, choose]
}

/** Euros per dollar (the ECB's reference rate); every answer carries it. */
export type Fx = { eurPerUsd: number; date: string | null; source: string }
export const FALLBACK_FX: Fx = { eurPerUsd: 0.92, date: null, source: 'fallback' }

export function eur(v: number | null | undefined): string {
  if (v == null) return '–'
  const a = Math.abs(v)
  return `${v < 0 ? '−' : ''}€${a.toFixed(a && a < 0.1 ? 3 : a < 100 ? 2 : 0)}`
}

/** Dollars (Railway, OpenAI) in euros. */
export function money(usd: number | null | undefined, fx: Fx | undefined): string {
  return usd == null ? '–' : eur(usd * (fx ?? FALLBACK_FX).eurPerUsd)
}

export function num(v: number | null | undefined, digits = 2): string {
  return v == null || Number.isNaN(v) ? '–' : v.toFixed(digits)
}

export function fxNote(fx: Fx | undefined): string {
  if (!fx) return ''
  if (fx.source !== 'ECB') {
    return `Dollar amounts (Railway, OpenAI) in euros at an approximate rate ($1 = €${fx.eurPerUsd.toFixed(2)}); the ECB's rate could not be read.`
  }
  const day = fx.date
    ? new Date(`${fx.date}T00:00:00Z`).toLocaleDateString([], { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })
    : ''
  return `Dollar amounts (Railway, OpenAI) in euros at the ECB's reference rate of ${day}: $1 = €${fx.eurPerUsd.toFixed(4)}.`
}

export const SERVICE_COLORS = ['#c9962f', '#d0574b', '#5f9e6e', '#6f95c4', '#a77bc2', '#c27b4f', '#4fa3a5', '#9a8f5a', '#b5667f', '#7c8a99']

// ---- Railway (GET api/usage)

export type Measure = 'CPU_USAGE' | 'MEMORY_USAGE_GB' | 'DISK_USAGE_GB' | 'NETWORK_TX_GB'
export const MEASURES: Measure[] = ['CPU_USAGE', 'MEMORY_USAGE_GB', 'DISK_USAGE_GB', 'NETWORK_TX_GB']
/** [unix seconds, value] */
export type Point = [number, number]
export type Series = Record<Measure, Point[]>

export type ServiceUsage = { name: string; environment: string; monthCost: number; series: Series }
export type AppUsage = {
  slug: string
  name: string
  color: string
  project: string
  monthCost: number
  projectedCost: number
  series: Series
  services: ServiceUsage[]
}
export type Usage = {
  generatedAt: string
  range: RangeId
  step: number
  billing: { workspace?: string; plan?: string; periodStart?: string; periodEnd?: string; currentUsage?: number }
  apps: AppUsage[]
  errors: string[]
  fx: Fx
}

export function useUsage(range: RangeId) {
  return useQuery({
    queryKey: ['platform', 'usage', range],
    queryFn: () => platformFetch<Usage>(`api/usage?range=${range}`),
    refetchInterval: 5 * 60_000,
  })
}

export const avg = (pts: Point[]) => (pts.length ? pts.reduce((s, [, v]) => s + v, 0) / pts.length : null)
export const peak = (pts: Point[]) => (pts.length ? Math.max(...pts.map(([, v]) => v)) : null)
export const last = (pts: Point[]) => (pts.length ? pts[pts.length - 1][1] : null)

/** A service's name, with its environment when that is not production ("other": one Railway no
 * longer names, such as a removed pull request environment). */
export function serviceLabel(s: { name: string; environment: string }): string {
  if (s.environment === 'production') return s.name
  return `${s.name} (${s.environment || 'other'})`
}

export function tickLabel(ts: number, range: RangeId): string {
  const d = new Date(ts * 1000)
  return range === '24h'
    ? d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    : d.toLocaleDateString([], { day: 'numeric', month: 'short' })
}
