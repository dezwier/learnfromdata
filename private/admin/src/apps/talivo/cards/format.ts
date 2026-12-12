/** Plain helpers of the Cards tab: state colours and labels, number and date formats. */

export type State = 'current' | 'older' | 'human' | 'none' | 'missing'

/** One colour per state, the same on every level (checked with the dataviz palette validator:
 * green, amber, blue pass CVD separation; grey is the neutral "not there"). */
export const STATE_COLORS: Record<State, string> = {
  current: '#2b7e2b',
  older: '#d4974a',
  human: '#2f7fd0',
  none: '#a3adbb',
  missing: '#a3adbb',
}

export function stateLabel(state: State, model?: string): string {
  switch (state) {
    case 'current':
      return model ? `Current model (${model})` : 'Current model'
    case 'older':
      return 'Older model only'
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

export function shortDate(value: string | null): string {
  return value ? value.slice(0, 10) : '—'
}
