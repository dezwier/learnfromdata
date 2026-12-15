import { useQuery } from '@tanstack/react-query'
import {
  SERVICE_COLORS,
  eur,
  money,
  platformFetch,
  serviceLabel,
  type Fx,
  type RangeId,
  type ServiceUsage,
} from './platformData'

/**
 * The platform service's cost data for Costs (Hosting, Storage, AI): OpenAI (api/llm), Cloudflare
 * R2 (api/cloudflare) and Google Cloud (api/google). Railway's comes from useUsage (platformData).
 * Every answer lists all apps; the views keep the current one's.
 */

/** [UTC day "2026-12-15", value] */
export type DayPoint = [string, number]

// ---- OpenAI (GET api/llm): each app's own record of its calls (shared lfd-llm)

export type LlmRow = {
  feature: string
  model: string
  calls: number
  input_tokens: number
  cached_tokens: number
  output_tokens: number
  images: number
  audio_seconds: number
  cost_usd: number
}
export type LlmApp = {
  slug: string
  name: string
  color: string
  costUsd: number
  calls: number
  tokens: number
  images: number
  daily: DayPoint[]
  dailyByFeature: Record<string, DayPoint[]>
  breakdown: LlmRow[]
}
/** What OpenAI billed the whole account (null without its admin key). */
export type LlmAccount = { costUsd: number; daily: DayPoint[]; unrecordedUsd: number; unrecordedDaily: DayPoint[] }
export type Llm = { range: RangeId; days: string[]; apps: LlmApp[]; account: LlmAccount | null; errors: string[]; fx: Fx }

export function useLlm(range: RangeId) {
  return useQuery({
    queryKey: ['platform', 'llm', range],
    queryFn: () => platformFetch<Llm>(`api/llm?range=${range}`),
    refetchInterval: 5 * 60_000,
  })
}

// ---- Cloudflare R2 (GET api/cloudflare): each app's media buckets

export type R2Measure = 'storedGb' | 'classA' | 'classB'
/** [unix seconds, value]; stored GB is null before a bucket's first sample. */
export type R2Series = Record<R2Measure, [number, number | null][]>
export type R2Totals = { storedGb: number; objects: number; classA: number; classB: number }
export type R2Bucket = R2Totals & { bucket: string; series: R2Series }
export type R2App = R2Totals & {
  slug: string
  name: string
  color: string
  buckets: R2Bucket[]
  series: R2Series
  monthClassA: number
  monthClassB: number
  monthListCost: number
}
export type Cloudflare = {
  range: RangeId
  connected: boolean
  step?: number
  apps: R2App[]
  month: { start: string; cost: number; listCost: number } | null
  errors: string[]
  fx: Fx
}

export function useCloudflare(range: RangeId) {
  return useQuery({
    queryKey: ['platform', 'cloudflare', range],
    queryFn: () => platformFetch<Cloudflare>(`api/cloudflare?range=${range}`),
    refetchInterval: 5 * 60_000,
  })
}

// ---- Google Cloud (GET api/google): the Cloud Billing export, per app; AI services or the rest

export type GoogleKind = 'ai' | 'hosting'
export type GoogleRow = { service: string; sku: string; cost: number }
export type GoogleApp = {
  slug: string
  name: string
  color: string
  cost: number
  daily: DayPoint[]
  dailyByService: Record<string, DayPoint[]>
  breakdown: GoogleRow[]
}
export type Google = {
  range: RangeId
  kind: GoogleKind | null
  days: string[]
  connected: boolean
  /** The billing account's currency (EUR); null when nothing was billed. */
  currency: string | null
  apps: GoogleApp[]
  errors: string[]
  fx: Fx
}

export function useGoogle(range: RangeId, kind: GoogleKind) {
  return useQuery({
    queryKey: ['platform', 'google', range, kind],
    queryFn: () => platformFetch<Google>(`api/google?range=${range}&kind=${kind}`),
    refetchInterval: 5 * 60_000,
  })
}

// ---- Pure helpers

export function findApp<T extends { slug: string }>(apps: T[] | undefined, slug: string): T | undefined {
  return apps?.find((a) => a.slug === slug)
}

/** The app's name, from whichever answer has it. */
export function appNameIn(slug: string, ...lists: ({ slug: string; name: string }[] | undefined)[]): string | undefined {
  for (const list of lists) {
    const a = findApp(list, slug)
    if (a) return a.name
  }
  return undefined
}

export const int = (v: number | null | undefined): string => (v == null ? '–' : v.toLocaleString())

/** Gigabytes, in MB below one. */
export function gb(v: number | null | undefined): string {
  if (v == null) return '–'
  if (v < 1) return `${(v * 1000).toFixed(v * 1000 < 10 ? 1 : 0)} MB`
  return `${v.toFixed(2)} GB`
}

/** "2026-12-15" as "15 Dec" (a UTC day). */
export const dayLabel = (d: string): string =>
  new Date(`${d}T00:00:00Z`).toLocaleDateString([], { day: 'numeric', month: 'short', timeZone: 'UTC' })

/** A timestamp as "15 Dec", in local time (Railway's billing period). */
export const shortDate = (iso: string): string => new Date(iso).toLocaleDateString([], { day: 'numeric', month: 'short' })

export const daysHint = (n: number): string => (n === 1 ? 'today (UTC)' : `last ${n} days (UTC)`)

export const RANGE_WORDS: Record<RangeId, string> = { '24h': 'last 24 hours', '7d': 'last 7 days', '30d': 'last 30 days' }

/** Requests per chart step (Cloudflare's charts). */
export const stepWords = (step: number | undefined): string =>
  ({ 3600: 'per hour', 21600: 'per 6 hours', 86400: 'per day' } as Record<number, string>)[step ?? 0] ?? ''

/** Google's amounts: in the account's currency (euros), dollars converted like the rest. */
export function googleMoney(v: number | null | undefined, currency: string | null, fx: Fx | undefined): string {
  if (v == null) return '–'
  const cur = currency || 'EUR'
  if (cur === 'USD') return money(v, fx)
  if (cur === 'EUR') return eur(v)
  return `${v.toFixed(2)} ${cur}`
}
export const googleUnit = (currency: string | null): string => (!currency || currency === 'USD' ? 'EUR' : currency)

/** One bar series per key (feature, service), stacked per day, in the order given. */
export function stackedBars(byKey: Record<string, DayPoint[]>): { label: string; color: string; values: number[] }[] {
  return Object.entries(byKey).map(([label, pts], i) => ({
    label: label || '–',
    color: SERVICE_COLORS[i % SERVICE_COLORS.length],
    values: pts.map(([, v]) => v),
  }))
}

/** Railway's cost bars: one per service, its colour by its place, the costliest first. */
export function serviceCostRows(services: ServiceUsage[]): { name: string; color: string; cost: number }[] {
  return services
    .map((s, i) => ({ name: serviceLabel(s), color: SERVICE_COLORS[i % SERVICE_COLORS.length], cost: s.monthCost }))
    .sort((a, b) => b.cost - a.cost)
}

/** Google is shown for an app with Cloud projects (Hosting) or AI cost in the range (AI), or to say what failed. */
export function googleShown(data: Google | undefined, slug: string, kind: GoogleKind): boolean {
  if (!data) return false
  if (data.errors.length) return true
  const app = data.connected ? findApp(data.apps, slug) : undefined
  return Boolean(app && (kind === 'hosting' || app.cost !== 0))
}

/** Cloudflare is shown for an app with a bucket, or to say what failed. */
export function cloudflareShown(data: Cloudflare | undefined, slug: string): boolean {
  if (!data) return false
  return data.errors.length > 0 || (data.connected && Boolean(findApp(data.apps, slug)))
}
