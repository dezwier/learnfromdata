/** Plain helpers of the Cards tab: state colours and labels, number and date formats. */

export type State = 'current' | 'older' | 'human' | 'none' | 'missing'

/** One colour per state, the same on every level (checked with the dataviz palette validator:
 * dark green, light green, blue pass CVD separation; grey is the neutral "not there"). */
export const STATE_COLORS: Record<State, string> = {
  current: '#2b7e2b',
  older: '#86c46d',
  human: '#2f7fd0',
  none: '#8f98a6',
  missing: '#8f98a6',
}

/** The users bars beside a level's language bars (purple: apart from the state colours;
 * checked with the dataviz palette validator). */
export const USER_COLORS = { native: '#5b4fc9', learning: '#9a8ee6', users: '#5b4fc9' } as const

/** How fresh the instructions behind generated work are, as greens that fade with age. */
export const PROMPT_SERIES = [
  { key: 'prompt_current', status: 'current', label: 'Up to date', color: '#1f6b3a' },
  { key: 'prompt_outdated', status: 'outdated', label: 'Outdated', color: '#6fbf7f' },
  { key: 'prompt_untracked', status: 'untracked', label: 'Untracked', color: '#cdebd0' },
] as const

export function stateLabel(state: State, model?: string): string {
  switch (state) {
    case 'current':
      return model ? `By ${model}` : 'Current model'
    case 'older':
      return 'Other model only'
    case 'human':
      return 'Typed by hand'
    default:
      return 'Missing'
  }
}

export function errMessage(e: unknown): string {
  return e instanceof Error ? e.message : 'Failed to load'
}

export function fmt(n: number | undefined): string {
  return n == null ? '—' : n.toLocaleString()
}

export function pct(part: number, total: number): string {
  if (!total) return '—'
  return `${Math.round((part / total) * 100)}%`
}

/** Height of a horizontal bar chart that fits its rows (legend and axis included). */
export function barsHeight(rows: number): number {
  return Math.max(170, 80 + rows * (rows > 30 ? 20 : 30))
}

/** Share of a stacked row that is made by the model (current), then by another one (older). */
export function progressOf(row: { current?: unknown; older?: unknown; human?: unknown; missing?: unknown; none?: unknown }): [number, number] {
  const n = (v: unknown) => Number(v ?? 0)
  const total = n(row.current) + n(row.older) + n(row.human) + n(row.missing) + n(row.none)
  return total ? [n(row.current) / total, n(row.older) / total] : [0, 0]
}

/** Rows with the most progress first: made by the model, then by another, then by name. */
export function byProgress<T extends { key: string; name?: string }>(rows: T[]): T[] {
  return [...rows].sort((a, b) => {
    const [ca, oa] = progressOf(a as never)
    const [cb, ob] = progressOf(b as never)
    return cb - ca || ob - oa || String(a.name ?? a.key).localeCompare(String(b.name ?? b.key))
  })
}

/** Rows with the most users first, then (given) the most speakers, then the most progress. */
export function byUsers<T extends { key: string; name?: string }>(
  rows: T[],
  users: (row: T) => number,
  speakers: (row: T) => number = () => 0,
): T[] {
  const progress = byProgress(rows)
  return [...rows].sort(
    (a, b) => users(b) - users(a) || speakers(b) - speakers(a) || progress.indexOf(a) - progress.indexOf(b),
  )
}

/** A rough speaker count, short: 1.1B, 60M, 950K, 0 for an ancient or invented language. */
export function speakersShort(n: number): string {
  if (n >= 1e9) return `${+(n / 1e9).toFixed(1)}B`
  if (n >= 1e6) return `${+(n / 1e6).toFixed(n < 1e7 ? 1 : 0)}M`
  if (n >= 1e3) return `${Math.round(n / 1e3)}K`
  return String(n)
}

export function shortDate(value: string | null): string {
  return value ? value.slice(0, 10) : '—'
}
