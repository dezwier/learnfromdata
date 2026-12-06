import type { PlatformConfigItem } from '../lib/contracts/adminPlatformConfigContract'
import {
  CRON_JOB_ORDER,
  cronJobsFromItem,
  type CronJobConfigDraft,
  type CronJobsDraft,
} from './cronJobsDraft'

const JOB_LABELS: Record<string, string> = {
  notifications: 'Notifications',
  trophies: 'Trophies',
  image_prefill: 'Image prefill',
  lemma_prefill: 'Lemma prefill',
  grammar_breakdown_prefill: 'Grammar breakdowns',
  grammar_import: 'Grammar import',
  grammar_catalog: 'Grammar catalog',
  grammar_articles: 'Grammar articles',
  grammar_article_quiz: 'Grammar article quiz',
  grammar_tag_lemmas: 'Grammar tags',
}

type Props = {
  item: PlatformConfigItem
  draft: CronJobsDraft | undefined
  onDraftChange: (next: CronJobsDraft) => void
  onReset: () => Promise<void>
}

export function CronJobsConfigField({ item, draft, onDraftChange, onReset }: Props) {
  const current = draft ?? cronJobsFromItem(item)
  const known = new Set<string>(CRON_JOB_ORDER)
  const jobIds = [
    ...CRON_JOB_ORDER.filter((id) => current[id] != null),
    ...Object.keys(current).filter((id) => !known.has(id)),
  ]

  function patchJob(id: string, patch: Partial<CronJobConfigDraft>) {
    onDraftChange({
      ...current,
      [id]: { ...current[id], ...patch },
    })
  }

  return (
    <article
      className={`config-field-card config-field-card--wide${
        draft ? ' config-field-card--dirty' : ''
      }${item.source === 'override' ? ' config-field-card--override' : ''}`}
    >
      <header className="config-field-header">
        <div className="config-field-title">
          <span className="config-field-label">{item.label}</span>
          {item.source === 'override' && <span className="config-field-status">Custom</span>}
        </div>
        <button type="button" className="config-reset-link" onClick={() => void onReset()}>
          Reset
        </button>
      </header>
      <p className="muted" style={{ margin: '0 0 0.75rem', fontSize: '0.88rem' }}>
        {item.description}
      </p>
      <div className="config-cron-jobs">
        {jobIds.map((id) => {
          const job = current[id]
          return (
            <div key={id} className="config-cron-job">
              <div className="config-cron-job-head">
                <strong>{JOB_LABELS[id] ?? id}</strong>
                <label className="config-cron-enable">
                  <input
                    type="checkbox"
                    checked={job.enabled}
                    onChange={(e) => patchJob(id, { enabled: e.target.checked })}
                  />
                  On
                </label>
                <code className="ops-cron-schedule">{id}</code>
              </div>
              <div className="config-cron-fields">
                <label className="config-flow-label" htmlFor={`cron-sched-${id}`}>
                  UTC schedule
                </label>
                <input
                  id={`cron-sched-${id}`}
                  className="config-input"
                  value={job.schedule}
                  onChange={(e) => patchJob(id, { schedule: e.target.value })}
                  spellCheck={false}
                />
                <label className="config-flow-label" htmlFor={`cron-params-${id}`}>
                  Params (JSON)
                </label>
                <textarea
                  id={`cron-params-${id}`}
                  className="config-input config-input--code"
                  rows={6}
                  value={job.paramsText}
                  onChange={(e) => patchJob(id, { paramsText: e.target.value })}
                  spellCheck={false}
                />
              </div>
            </div>
          )
        })}
      </div>
    </article>
  )
}
