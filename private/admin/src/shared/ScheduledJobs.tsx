import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'
import { apiFetch } from '../lib/api'
import { adminPath } from './adminApi'
import {
  SCHEDULE_PRESETS,
  ago,
  describeCron,
  formatDuration,
  jobLabel,
  paramField,
  paramText,
  paramValue,
  runState,
  sameEntry,
  type CronEntry,
  type Run,
  type ScheduledJob,
} from './opsData'

const STATE_LABEL = { ok: 'OK', failed: 'Failed', running: 'Running', never: 'Never ran' } as const

function when(value: string | null | undefined): string {
  return value ? value.slice(0, 16).replace('T', ' ') : '—'
}

/**
 * The app's scheduled jobs (crons.yaml), one compact row each: on/off, name, when in words,
 * the last week's runs and the last one. When the app keeps admin settings (`editable`), the
 * switch saves at once and a row opens into its editor: schedule and params.
 */
export function ScheduledJobs({ jobs, editable }: { jobs: ScheduledJob[]; editable: boolean }) {
  const [open, setOpen] = useState<string | null>(null)
  const on = jobs.filter((j) => j.enabled).length
  return (
    <>
      <p className="muted lfd-cron-summary">
        {jobs.length} {jobs.length === 1 ? 'job' : 'jobs'} · {on} on · times in UTC
        {!editable && ' · set in crons.yaml'}
      </p>
      <ul className="lfd-crons">
        {jobs.map((job) => (
          <CronRow
            key={job.id}
            job={job}
            editable={editable}
            open={open === job.id}
            onToggleOpen={() => setOpen(open === job.id ? null : job.id)}
          />
        ))}
      </ul>
    </>
  )
}

function useSaveJob(id: string) {
  const qc = useQueryClient()
  const save = useMutation({
    mutationFn: (entry: CronEntry) =>
      apiFetch(adminPath(`ops/scheduled/${encodeURIComponent(id)}`), { method: 'PUT', body: JSON.stringify(entry) }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['lfd-admin', 'ops'] }),
  })
  const reset = useMutation({
    mutationFn: () => apiFetch<void>(adminPath(`ops/scheduled/${encodeURIComponent(id)}`), { method: 'DELETE' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['lfd-admin', 'ops'] }),
  })
  return { save, reset }
}

function CronRow({
  job,
  editable,
  open,
  onToggleOpen,
}: {
  job: ScheduledJob
  editable: boolean
  open: boolean
  onToggleOpen: () => void
}) {
  const { save, reset } = useSaveJob(job.id)
  const state = runState(job.last_run)
  const current: CronEntry = { enabled: job.enabled, schedule: job.schedule, params: job.params ?? {} }
  // The switch shows the change at once; the list catches up when the save is in.
  const enabled = save.isPending && save.variables ? save.variables.enabled : job.enabled
  const canEdit = editable && Boolean(job.default)

  return (
    <li className={`lfd-cron${enabled ? '' : ' lfd-cron--off'}${open ? ' lfd-cron--open' : ''}`}>
      <div className="lfd-cron-row">
        {canEdit ? (
          <button
            type="button"
            role="switch"
            aria-checked={enabled}
            aria-label={`${jobLabel(job.id)} ${enabled ? 'on' : 'off'}`}
            className="lfd-switch"
            disabled={save.isPending}
            onClick={() => save.mutate({ ...current, enabled: !job.enabled })}
          />
        ) : (
          <span className={`lfd-dot${enabled ? ' lfd-dot--on' : ''}`} title={enabled ? 'On' : 'Off'} />
        )}
        <button
          type="button"
          className="lfd-cron-main"
          onClick={canEdit ? onToggleOpen : undefined}
          aria-expanded={canEdit ? open : undefined}
          disabled={!canEdit}
        >
          <span className="lfd-cron-name">
            {jobLabel(job.id)}
            {job.custom && <span className="lfd-badge lfd-badge--custom">Custom</span>}
          </span>
          <span className="lfd-cron-when" title={`${job.schedule} (UTC)`}>
            {describeCron(job.schedule)}
          </span>
        </button>
        <RunStrip runs={job.runs} />
        <span className={`lfd-cron-last lfd-cron-last--${state}`} title={lastTitle(job.last_run)}>
          {job.last_run ? ago(job.last_run.started_at) : STATE_LABEL.never}
          {state === 'failed' && ' · failed'}
          {state === 'running' && ' · running'}
        </span>
        {canEdit && (
          <button type="button" className="lfd-chevron" aria-label={open ? 'Close' : 'Edit'} onClick={onToggleOpen} />
        )}
      </div>
      {save.error && !open && <p className="error lfd-cron-error">{save.error.message}</p>}
      {canEdit && (
        <div className="lfd-cron-drawer" aria-hidden={!open}>
          <div className="lfd-cron-drawer-inner">
            {open && (
              <CronEditor
                job={job}
                current={current}
                saving={save.isPending || reset.isPending}
                error={(save.error ?? reset.error)?.message ?? null}
                onSave={(entry) => save.mutate(entry, { onSuccess: onToggleOpen })}
                onReset={() => reset.mutate(undefined, { onSuccess: onToggleOpen })}
                onCancel={onToggleOpen}
              />
            )}
          </div>
        </div>
      )}
    </li>
  )
}

function lastTitle(run: Run | null): string {
  if (!run) return 'No run recorded'
  const state = STATE_LABEL[runState(run)]
  return `Last run ${when(run.started_at)} UTC: ${state}, took ${formatDuration(run.duration_s)}${run.summary ? `. ${run.summary}` : ''}`
}

function CronEditor({
  job,
  current,
  saving,
  error,
  onSave,
  onReset,
  onCancel,
}: {
  job: ScheduledJob
  current: CronEntry
  saving: boolean
  error: string | null
  onSave: (entry: CronEntry) => void
  onReset: () => void
  onCancel: () => void
}) {
  const def = job.default!
  const keys = [...new Set([...Object.keys(def.params), ...Object.keys(current.params)])]
  const fields = keys.map((k) => paramField(k, def.params[k], current.params[k]))
  const [schedule, setSchedule] = useState(current.schedule)
  const [texts, setTexts] = useState<Record<string, string | boolean>>(() =>
    Object.fromEntries(fields.map((f) => [f.key, paramText(f, current.params[f.key])])),
  )
  const [problem, setProblem] = useState<string | null>(null)

  let draft: CronEntry | null = null
  let parseError: string | null = null
  try {
    draft = {
      enabled: current.enabled,
      schedule: schedule.trim().split(/\s+/).join(' '),
      params: Object.fromEntries(fields.map((f) => [f.key, paramValue(f, texts[f.key])])),
    }
  } catch (e) {
    parseError = e instanceof Error ? e.message : String(e)
  }
  const changed = draft ? !sameEntry(draft, current) : true
  const words = describeCron(schedule)
  const fiveFields = schedule.trim().split(/\s+/).length === 5

  function submit(e: FormEvent) {
    e.preventDefault()
    if (!draft) return setProblem(parseError)
    if (!fiveFields) return setProblem('A schedule has five fields: minute hour day month weekday')
    setProblem(null)
    onSave(draft)
  }

  return (
    <form className="lfd-cron-editor" onSubmit={submit}>
      <div className="lfd-cron-field">
        <label htmlFor={`cron-${job.id}`}>Schedule</label>
        <div className="lfd-cron-schedule">
          <input
            id={`cron-${job.id}`}
            className="lfd-cron-input lfd-mono"
            value={schedule}
            onChange={(e) => setSchedule(e.target.value)}
            spellCheck={false}
            autoComplete="off"
          />
          <div className="lfd-chips" role="group" aria-label="Presets">
            {SCHEDULE_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                className={`lfd-chip${schedule.trim() === p.schedule ? ' active' : ''}`}
                onClick={() => setSchedule(p.schedule)}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>
        <span className="lfd-cron-hint">
          {words !== schedule.trim() ? `${words} UTC` : 'minute hour day month weekday, UTC'}
          {def.schedule !== current.schedule && ` · default ${describeCron(def.schedule)}`}
        </span>
      </div>

      {fields.length > 0 && (
        <div className="lfd-params">
          {fields.map((f) => {
            const id = `cron-${job.id}-${f.key}`
            const text = texts[f.key]
            const set = (v: string | boolean) => setTexts({ ...texts, [f.key]: v })
            return (
              <div key={f.key} className={`lfd-param lfd-param--${f.kind}`}>
                <label htmlFor={id}>{f.key.replace(/_/g, ' ')}</label>
                {f.kind === 'bool' ? (
                  <button
                    id={id}
                    type="button"
                    role="switch"
                    aria-checked={Boolean(text)}
                    className="lfd-switch lfd-switch--sm"
                    onClick={() => set(!text)}
                  />
                ) : f.kind === 'json' ? (
                  <textarea
                    id={id}
                    className="lfd-cron-input lfd-mono"
                    rows={3}
                    value={String(text)}
                    onChange={(e) => set(e.target.value)}
                    spellCheck={false}
                  />
                ) : (
                  <input
                    id={id}
                    className={`lfd-cron-input${f.kind === 'number' ? ' lfd-num' : ''}`}
                    inputMode={f.kind === 'number' ? 'numeric' : undefined}
                    value={String(text)}
                    placeholder={f.nullable ? 'all' : f.kind === 'list' ? 'a, b, c' : undefined}
                    onChange={(e) => set(e.target.value)}
                    spellCheck={false}
                    autoComplete="off"
                  />
                )}
              </div>
            )
          })}
        </div>
      )}

      {(problem || error) && <p className="error lfd-cron-error">{problem ?? error}</p>}
      <div className="lfd-cron-actions">
        {job.custom && (
          <button type="button" className="btn btn-sm lfd-cron-reset" disabled={saving} onClick={onReset}>
            Reset to crons.yaml
          </button>
        )}
        <span className="lfd-spacer" />
        <button type="button" className="btn btn-sm" onClick={onCancel}>
          Cancel
        </button>
        <button type="submit" className="btn btn-sm primary" disabled={saving || !changed}>
          {saving ? 'Saving…' : 'Save'}
        </button>
      </div>
    </form>
  )
}

function RunStrip({ runs }: { runs: Run[] }) {
  if (runs.length === 0) return <span className="lfd-runs lfd-runs--none" aria-label="No runs in the last 7 days" />
  const shown = runs.slice(0, 28)
  return (
    <span className="lfd-runs" aria-label={`${runs.length} runs in the last 7 days`}>
      {[...shown].reverse().map((r, i) => {
        const state = runState(r)
        return (
          <span
            key={i}
            className={`lfd-run lfd-run--${state}`}
            title={`${when(r.started_at)}: ${STATE_LABEL[state]}, ${formatDuration(r.duration_s)}${r.summary ? `. ${r.summary}` : ''}`}
          />
        )
      })}
    </span>
  )
}
