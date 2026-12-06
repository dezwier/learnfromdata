import type { PlatformConfigItem } from '../lib/contracts/adminPlatformConfigContract'

export type CronJobConfigDraft = {
  enabled: boolean
  schedule: string
  paramsText: string
}

export type CronJobsDraft = Record<string, CronJobConfigDraft>

export const CRON_JOB_ORDER = [
  'notifications',
  'trophies',
  'image_prefill',
  'lemma_prefill',
  'grammar_breakdown_prefill',
  'grammar_import',
  'grammar_catalog',
  'grammar_articles',
  'grammar_article_quiz',
  'grammar_tag_lemmas',
] as const

export function sortedCronJobIds(ids: Iterable<string>): string[] {
  const rank = new Map<string, number>(CRON_JOB_ORDER.map((id, i) => [id, i]))
  return [...ids].sort((a, b) => {
    const ia = rank.get(a) ?? CRON_JOB_ORDER.length
    const ib = rank.get(b) ?? CRON_JOB_ORDER.length
    if (ia !== ib) return ia - ib
    return a.localeCompare(b)
  })
}

function asJobMap(value: unknown): Record<string, Record<string, unknown>> {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    return value as Record<string, Record<string, unknown>>
  }
  return {}
}

export function cronJobsFromItem(item: PlatformConfigItem): CronJobsDraft {
  const raw = asJobMap(item.effective)
  const out: CronJobsDraft = {}
  for (const id of sortedCronJobIds(Object.keys(raw))) {
    const entry = raw[id]
    const params = entry?.params && typeof entry.params === 'object' ? entry.params : {}
    out[id] = {
      enabled: Boolean(entry?.enabled),
      schedule: typeof entry?.schedule === 'string' ? entry.schedule : '',
      paramsText: JSON.stringify(params, null, 2),
    }
  }
  return out
}

export function cronDraftToPayload(draft: CronJobsDraft): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const id of sortedCronJobIds(Object.keys(draft))) {
    const job = draft[id]
    out[id] = {
      enabled: job.enabled,
      schedule: job.schedule.trim(),
      params: JSON.parse(job.paramsText || '{}'),
    }
  }
  return out
}
