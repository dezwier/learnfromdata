/** Shapes for the Ops page (lfd-admin GET ops). */
export const STATUSES = ['pending', 'running', 'completed', 'failed', 'cancelled'] as const
export type Status = (typeof STATUSES)[number]

export type Run = {
  started_at?: string | null
  finished_at?: string | null
  exit_code?: number | null
  duration_s?: number | null
  summary?: string | null
}

export type Ops = {
  queue: Record<string, Partial<Record<Status, number>>> | null
  failed: { id: string; kind: string; subject: string | null; error: string | null; error_code: string | null; finished_at: string | null }[]
  scheduled: { id: string; schedule: string; enabled: boolean; last_run: Run | null; runs: Run[] }[] | null
  figures: { label: string; value: string | number; hint?: string | null }[]
}

export type QueueRow = { kind: string } & Record<Status, number>

export function queueRows(queue: Ops['queue']): { rows: QueueRow[]; total: QueueRow | null } {
  const kinds = Object.keys(queue ?? {}).sort()
  if (!queue || kinds.length === 0) return { rows: [], total: null }
  const row = (kind: string, counts: Partial<Record<Status, number>>): QueueRow =>
    ({ kind, ...Object.fromEntries(STATUSES.map((s) => [s, counts[s] ?? 0])) }) as QueueRow
  const rows = kinds.map((k) => row(k, queue[k]))
  const sums = Object.fromEntries(STATUSES.map((s) => [s, rows.reduce((n, r) => n + r[s], 0)]))
  return { rows, total: row('All', sums) }
}

export function runState(run: Run | null): 'ok' | 'failed' | 'running' | 'never' {
  if (!run) return 'never'
  if (run.finished_at == null || run.exit_code == null) return 'running'
  return run.exit_code === 0 ? 'ok' : 'failed'
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null) return '—'
  const s = Math.round(seconds)
  if (s < 60) return `${s} s`
  if (s < 3600) return `${Math.floor(s / 60)} min ${s % 60} s`
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`
}
