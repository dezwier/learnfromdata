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
  scheduled: ScheduledJob[] | null
  figures: { label: string; value: string | number; hint?: string | null }[]
  /** The app keeps admin settings for its scheduled jobs (PUT/DELETE ops/scheduled/{id}). */
  editable?: boolean
}

export type CronEntry = { enabled: boolean; schedule: string; params: Record<string, unknown> }

export type ScheduledJob = {
  id: string
  schedule: string
  enabled: boolean
  params?: Record<string, unknown>
  /** As in crons.yaml; null or absent when the app's jobs are not editable. */
  default?: CronEntry | null
  /** The admin's setting differs from crons.yaml. */
  custom?: boolean
  last_run: Run | null
  runs: Run[]
  /** Choices for list params (topics, languages): a dropdown of checkboxes; none checked is null. */
  options?: Record<string, ParamOption[]>
}

export type ParamOption = { value: string; label: string }

/** The choices for a param, with any current value that is not among them (an old pattern) kept. */
export function choicesWith(options: ParamOption[], value: unknown): ParamOption[] {
  const known = new Set(options.map((o) => o.value))
  const extra = (Array.isArray(value) ? value : []).map(String).filter((v) => !known.has(v))
  return [...options, ...extra.map((v) => ({ value: v, label: v }))]
}

export type RunTable = { header: string[]; rows: string[][] }

/** A run's hover text: when, state and duration first, then its summary's lines. The summary's
 * tab-separated lines are a table, the first of them its header (Talivo's prefills: what they
 * made and failed per topic and language, with the model). */
export function runLines(run: Run, state: string): { head: string; lines: string[]; table: RunTable | null } {
  const when = run.started_at ? run.started_at.slice(0, 16).replace('T', ' ') : '—'
  const all = (run.summary ?? '').split('\n').map((l) => l.trim()).filter(Boolean)
  const [header, ...rows] = all.filter((l) => l.includes('\t')).map((l) => l.split('\t').map((c) => c.trim()))
  return {
    head: `${when} UTC · ${state} · ${formatDuration(run.duration_s)}`,
    lines: all.filter((l) => !l.includes('\t')),
    table: header ? { header, rows } : null,
  }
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

/** trophies, vocab_image → "Trophies", "Vocab image". */
export function jobLabel(id: string): string {
  const words = id.replace(/[_-]+/g, ' ').trim()
  return words ? words[0].toUpperCase() + words.slice(1) : id
}

const DAYS = ['Sundays', 'Mondays', 'Tuesdays', 'Wednesdays', 'Thursdays', 'Fridays', 'Saturdays', 'Sundays']
const pad = (n: string) => n.padStart(2, '0')
const isNum = (v: string) => /^\d+$/.test(v)

/** A cron expression in words, for the common shapes; anything else as itself. Times are UTC. */
export function describeCron(expr: string): string {
  const f = expr.trim().split(/\s+/)
  if (f.length !== 5) return expr
  const [min, hour, dom, mon, dow] = f
  const every = /^\*\/(\d+)$/
  if (mon !== '*') return expr
  if (hour === '*' && dom === '*' && dow === '*') {
    if (min === '*') return 'Every minute'
    const m = every.exec(min)
    if (m) return m[1] === '1' ? 'Every minute' : `Every ${m[1]} min`
    if (isNum(min)) return min === '0' ? 'Hourly' : `Hourly at :${pad(min)}`
    return expr
  }
  if (isNum(min) && every.test(hour) && dom === '*' && dow === '*') {
    const h = every.exec(hour)![1]
    return `Every ${h} h at :${pad(min)}`
  }
  if (!isNum(min) || !isNum(hour)) return expr
  const time = `${pad(hour)}:${pad(min)}`
  if (dom === '*' && dow === '*') return `Daily ${time}`
  if (dom === '*' && isNum(dow) && Number(dow) <= 7) return `${DAYS[Number(dow)]} ${time}`
  if (dom === '*' && dow === '1-5') return `Weekdays ${time}`
  if (isNum(dom) && dow === '*') return `Monthly, day ${dom}, ${time}`
  return expr
}

/** Schedules one click away in the editor. */
export const SCHEDULE_PRESETS: { label: string; schedule: string }[] = [
  { label: '15 min', schedule: '*/15 * * * *' },
  { label: 'Hourly', schedule: '0 * * * *' },
  { label: 'Daily', schedule: '0 3 * * *' },
  { label: 'Weekly', schedule: '0 3 * * 0' },
]

/** "4 min ago", "3 h ago", "2 d ago". */
export function ago(value: string | null | undefined, now: number = Date.now()): string {
  if (!value) return ''
  const t = Date.parse(/[zZ]|[+-]\d\d:?\d\d$/.test(value) ? value : `${value}Z`)
  if (Number.isNaN(t)) return ''
  const s = Math.max(0, Math.round((now - t) / 1000))
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`
  return `${Math.floor(s / 86400)} d ago`
}

// ---- job params as typed fields

export type ParamKind = 'bool' | 'number' | 'text' | 'list' | 'json'
export type ParamField = { key: string; kind: ParamKind; nullable: boolean; numbers: boolean }

/** The field for a param, from its default (falling back to its value): a null default stays nullable. */
export function paramField(key: string, def: unknown, value: unknown): ParamField {
  const sample = def ?? value
  const nullable = def === null || def === undefined
  const numbers = Array.isArray(sample) && sample.length > 0 && sample.every((x) => typeof x === 'number')
  let kind: ParamKind = 'text'
  if (typeof sample === 'boolean') kind = 'bool'
  else if (typeof sample === 'number') kind = 'number'
  else if (Array.isArray(sample) && sample.every((x) => typeof x !== 'object' || x === null)) kind = 'list'
  else if (sample !== null && typeof sample === 'object') kind = 'json'
  return { key, kind, nullable, numbers }
}

/** What the input shows for a value. */
export function paramText(field: ParamField, value: unknown): string | boolean {
  if (field.kind === 'bool') return Boolean(value)
  if (value === null || value === undefined) return ''
  if (field.kind === 'list') return Array.isArray(value) ? value.join(', ') : String(value)
  if (field.kind === 'json') return JSON.stringify(value, null, 2)
  return String(value)
}

/** The value for what was typed; throws on a number or JSON that does not parse. */
export function paramValue(field: ParamField, text: string | boolean): unknown {
  if (field.kind === 'bool') return Boolean(text)
  const raw = String(text).trim()
  if (raw === '') return field.nullable ? null : field.kind === 'list' ? [] : field.kind === 'number' ? 0 : ''
  if (field.kind === 'number') {
    const n = Number(raw)
    if (!Number.isFinite(n)) throw new Error(`${field.key} must be a number`)
    return n
  }
  if (field.kind === 'list') {
    const items = raw.split(',').map((x) => x.trim()).filter(Boolean)
    return field.numbers ? items.map(Number) : items
  }
  if (field.kind === 'json') {
    try {
      return JSON.parse(raw)
    } catch {
      throw new Error(`${field.key} is not valid JSON`)
    }
  }
  return raw
}

export function sameEntry(a: CronEntry, b: CronEntry): boolean {
  return a.enabled === b.enabled && a.schedule.trim().split(/\s+/).join(' ') === b.schedule.trim().split(/\s+/).join(' ') && JSON.stringify(a.params) === JSON.stringify(b.params)
}
