/** Shapes of lfd-admin's users/overview and users/active (Analytics > Users), and how the page shows them. */
export const PERIODS = [
  { id: 'today', label: 'Today', words: 'today' },
  { id: '7', label: '7 days', words: 'in the last 7 days' },
  { id: '30', label: '30 days', words: 'in the last 30 days' },
  { id: '90', label: '90 days', words: 'in the last 90 days' },
  { id: '365', label: '1 year', words: 'in the last year' },
] as const

export type Period = (typeof PERIODS)[number]['id']

/** axis: people per day or hour (left), or a count of things (right). */
export type Series = { key: string; label: string; hint: string; axis: 'people' | 'count'; total: number; data: number[] }

export type Overview = {
  period: Period
  unit: 'hour' | 'day'
  labels: string[]
  series: Series[]
  stickiness: number | null
  has_analytics: boolean
}

export type ActiveUser = {
  id: number | string
  name: string | null
  email: string | null
  created_at: string | null
  is_premium: boolean | null
  /** Joined in the period. */
  new: boolean
  /** A moment, or only a day (or hour) when the app's own figures are all that is known. */
  last_active: string
  /** null when the app records no events. */
  events: number | null
  active_days: number | null
  activity: Record<string, number>
}

export type ActiveUsers = { items: ActiveUser[]; total: number; labels: string[]; has_analytics: boolean }

export const ACTIVE_PAGE = 25

/** One color per line, by its place in the answer (the shared ones first, then the app's own). */
export const SERIES_COLORS = ['#7d8894', '#4d7a62', '#4682b4', '#c9962f', '#9370db', '#cd853f', '#3cb3a3', '#dc5078'] as const

export function seriesColor(index: number): string {
  return SERIES_COLORS[index % SERIES_COLORS.length]
}

/** The lines shown before anyone picks: the people, and the app's first own figure. */
export function defaultVisible(series: Series[]): string[] {
  const people = series.filter((s) => s.axis === 'people').map((s) => s.key)
  const own = series.find((s) => s.axis === 'count' && s.key !== 'users')
  const shown = own ? [...people, own.key] : people
  return shown.length > 1 ? shown : series.map((s) => s.key)
}

/**
 * What a line draws: each day (or hour) on its own, or, cumulative, the total so far in the
 * period. All users is every account so far either way: a running total already.
 */
export function lineValues(series: Series, cumulative: boolean): number[] {
  if (!cumulative || series.key === 'users') return series.data
  let total = 0
  return series.data.map((n) => (total += n))
}

/** "2026-12-09T14" → "14:00"; a day stays as it is. */
export function bucketLabel(label: string): string {
  return label.length > 10 ? `${label.slice(11, 13)}:00` : label
}

/** "2026-12-09T14:03:22" → "2026-12-09 14:03"; "2026-12-09T14" → "2026-12-09 14:00"; a day stays. */
export function moment(value: string | null): string {
  if (!value) return '—'
  if (value.length <= 10) return value
  if (value.length === 13) return `${value.slice(0, 10)} ${value.slice(11)}:00`
  return value.slice(0, 16).replace('T', ' ')
}

export function activeQuery(q: { period: Period; sort: string; dir: 'asc' | 'desc'; page: number }): string {
  const p = new URLSearchParams({ period: q.period, sort: q.sort, dir: q.dir })
  p.set('skip', String(q.page * ACTIVE_PAGE))
  p.set('limit', String(ACTIVE_PAGE))
  return p.toString()
}
