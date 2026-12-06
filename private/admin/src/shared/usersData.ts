/** Shapes for the Users page (lfd-admin GET users). */
export const PAGE_SIZE = 50

export type UserItem = {
  id: number
  name: string | null
  email: string | null
  created_at: string | null
  is_admin: boolean
  is_premium: boolean | null
  columns: Record<string, unknown>
}

export type UserList = { items: UserItem[]; total: number; columns: string[] }

export type Sort = 'created_at' | 'email' | 'id'

export function usersQuery(q: { search: string; sort: Sort; dir: 'asc' | 'desc'; page: number }): string {
  const p = new URLSearchParams()
  if (q.search.trim()) p.set('search', q.search.trim())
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
