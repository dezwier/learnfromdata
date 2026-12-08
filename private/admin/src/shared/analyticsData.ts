/** Shapes of lfd-admin's analytics endpoints, and how the page shows them. */
export type Active = {
  buckets: { date: string; users: number }[]
  dau: number
  wau: number
  mau: number
  stickiness: number | null
}

export type Retention = {
  cohorts: { week: string; size: number; shares: (number | null)[]; complete: boolean }[]
}

export type EventList = {
  days: number
  items: { name: string; count: number; users: number; prev_count: number; prev_users: number }[]
}

/** 0.4567 → "46%"; null → "—". */
export function percent(share: number | null | undefined): string {
  return share === null || share === undefined ? '—' : `${Math.round(share * 100)}%`
}

/** People now against the period before: "+25%", "−10%", "new", or "gone". */
export function change(now: number, before: number): { text: string; cls: string } {
  if (before === 0) return now === 0 ? { text: '—', cls: 'lfd-zero' } : { text: 'new', cls: 'lfd-up' }
  if (now === 0) return { text: 'gone', cls: 'lfd-down' }
  const pct = Math.round(((now - before) / before) * 100)
  if (pct === 0) return { text: '0%', cls: 'lfd-zero' }
  return pct > 0 ? { text: `+${pct}%`, cls: 'lfd-up' } : { text: `−${-pct}%`, cls: 'lfd-down' }
}
