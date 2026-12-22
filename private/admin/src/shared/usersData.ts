/** Shapes for the Users page (lfd-admin GET users). */
export const PAGE_SIZE = 50

export type UserItem = {
  /** A number, or a UUID as a string (Encyclopia, Cycle Travels). */
  id: number | string
  name: string | null
  email: string | null
  created_at: string | null
  is_admin: boolean
  is_premium: boolean | null
  columns: Record<string, unknown>
}

/** has_admin: false when the app has no admin flag (no Admin badge or toggle). */
export type UserFilter = { label: string; options: { value: string; label: string; count: number }[] }

/** filters: the app's own dropdowns (Talivo: native and learning language); none on an older API. */
export type UserList = { items: UserItem[]; total: number; columns: string[]; has_admin?: boolean; filters?: UserFilter[] }

/** A short id for the table: UUIDs by their first block, full in the tooltip and the dialog. */
export function shortId(id: number | string): string {
  return typeof id === 'string' && id.length > 12 ? `${id.slice(0, 8)}…` : String(id)
}

export type Sort = 'created_at' | 'email' | 'id'

export function usersQuery(q: { search: string; sort: Sort; dir: 'asc' | 'desc'; page: number; filters?: Record<string, string> }): string {
  const p = new URLSearchParams()
  if (q.search.trim()) p.set('search', q.search.trim())
  for (const [label, value] of Object.entries(q.filters ?? {})) if (value) p.append('filter', `${label}=${value}`)
  p.set('sort', q.sort)
  p.set('dir', q.dir)
  p.set('skip', String(q.page * PAGE_SIZE))
  p.set('limit', String(PAGE_SIZE))
  return p.toString()
}

export function formatCell(value: unknown): string {
  if (value == null) return '—'
  if (typeof value === 'boolean') return value ? 'Yes' : 'No'
  if (Array.isArray(value)) return value.join(', ')
  return String(value)
}

/** Total users at the end of each day: those before the range plus each day's sign-ups. */
export function runningTotal(before: number, daily: number[]): number[] {
  let total = before
  return daily.map((n) => (total += n))
}
