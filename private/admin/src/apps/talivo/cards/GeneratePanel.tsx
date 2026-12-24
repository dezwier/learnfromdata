import { ModelBadge, ModelSelect } from '../../../shared/ModelSelect'
import { useEffect, useRef, useState } from 'react'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ApiError } from '../../../lib/api'
import {
  cancelRun,
  getRunLogs,
  generationModels,
  startRun,
  type CardsFilters,
  type Run,
  type RunJobType,
} from '../lib/contracts/adminCardsContract'
import { errMessage, fmt } from './format'
import { isActive, RUNS_KEY, useRuns, type GenerateSettings } from './runs'

/**
 * A level's generate button: the nightly prefill job on the candidates under the filters, up to a
 * max. The run's
 * progress (made / failed / total) shows here until the next one starts, also after a reload.
 */


function elapsed(run: Run): string {
  const start = new Date(run.started_at).getTime()
  const end = run.finished_at ? new Date(run.finished_at).getTime() : Date.now()
  const s = Math.max(0, Math.round((end - start) / 1000))
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s`
}

function remaining(run: Run): string | null {
  const handled = run.done + run.failed
  if (run.status !== 'running' || handled === 0 || handled >= run.total) return null
  const secs = (Date.now() - new Date(run.started_at).getTime()) / 1000
  const left = Math.round((secs / handled) * (run.total - handled))
  return left < 60 ? `~${left}s left` : `~${Math.round(left / 60)}m left`
}

function statusText(run: Run): string {
  if (run.status === 'pending') return 'Queued'
  if (run.status === 'running') return run.cancel_requested ? 'Stopping…' : 'Running'
  return run.status.charAt(0).toUpperCase() + run.status.slice(1)
}

function RunLog({ run }: { run: Run }) {
  const logRef = useRef<HTMLPreElement>(null)
  // The status is in the key: when the run ends the log is read once more, for the last items and
  // the token / cost report written after the last poll.
  const logs = useQuery({
    queryKey: ['admin', 'cron-runs', run.id, 'logs', run.status],
    queryFn: () => getRunLogs(run.id, 0),
    refetchInterval: isActive(run) ? 2000 : false,
    placeholderData: keepPreviousData,
  })
  const lines = logs.data?.lines ?? []
  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight
  }, [lines.length])
  return (
    <pre ref={logRef} className="cards-run-log">
      {logs.isPending ? 'Loading…' : lines.length ? lines.join('\n') : 'No output yet.'}
    </pre>
  )
}

function RunProgress({ run, onCancel, cancelling }: { run: Run; onCancel: () => void; cancelling: boolean }) {
  const [showLog, setShowLog] = useState(false)
  const total = Math.max(run.total, 1)
  const donePct = (run.done / total) * 100
  const failedPct = (run.failed / total) * 100
  const left = remaining(run)
  return (
    <div className="cards-run" aria-live="polite">
      <div className="cards-run-head">
        {run.generation_model && <ModelBadge model={run.generation_model} />}
        <span className={`cards-run-status cards-run-${run.status}`}>{statusText(run)}</span>
        <span>
          <strong>{fmt(run.done)}</strong> / {fmt(run.total)} made
          {run.failed > 0 && <span className="cards-run-failed"> · {fmt(run.failed)} failed</span>}
        </span>
        <span className="muted">
          {elapsed(run)}
          {left && ` · ${left}`}
          {run.candidate_count > run.total && ` · ${fmt(run.candidate_count - run.total)} more candidates left`}
        </span>
        <span className="cards-run-actions">
          {isActive(run) && (
            <button type="button" className="btn-sm btn-danger" disabled={cancelling} onClick={onCancel}>
              {run.cancel_requested ? 'Force stop' : 'Cancel'}
            </button>
          )}
          <button type="button" className="btn-sm" onClick={() => setShowLog((v) => !v)}>
            {showLog ? 'Hide log' : 'Log'}
          </button>
        </span>
      </div>
      <div
        className="cards-progress"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={run.total}
        aria-valuenow={run.done + run.failed}
      >
        <span className="cards-progress-done" style={{ width: `${donePct}%` }} />
        <span className="cards-progress-failed" style={{ width: `${failedPct}%` }} />
        {run.status === 'pending' && <span className="cards-progress-waiting" />}
      </div>
      {run.error && run.status === 'failed' && <p className="error">{run.error}</p>}
      {showLog && <RunLog run={run} />}
    </div>
  )
}

export function GeneratePanel({
  jobType,
  title,
  what,
  candidates,
  candidatesLoading,
  filters,
  model,
  blocked,
  settings,
  onSettings,
  refreshKey = ['admin', 'cards'],
}: {
  jobType: RunJobType
  /** Button text, e.g. "Generate images". */
  title: string
  /** What one candidate is, plural, e.g. "concepts". */
  what: string
  /** How many the button would make under the filters. */
  candidates: number | undefined
  candidatesLoading: boolean
  filters: CardsFilters
  model: string | undefined
  /** Why this button can't run now (shown instead of running). */
  blocked?: string
  /** Max, kept by the level so its row buttons use it too. */
  settings: GenerateSettings
  onSettings: (next: GenerateSettings) => void
  /** The queries a finished run reloads (default: the Cards tab's). */
  refreshKey?: readonly unknown[]
}) {
  const queryClient = useQueryClient()
  const { maxItems } = settings
  const models = useQuery({ queryKey: ['admin', 'generation-models'], queryFn: generationModels, staleTime: 60_000 })
  const config = models.data?.[jobType]
  const defaultModel = config?.default ?? model
  const setMaxItems = (v: number) => onSettings({ ...settings, maxItems: v })
  const runs = useRuns()
  const run = (runs.data?.items ?? []).find((r) => r.job_type === jobType)
  const active = isActive(run)

  // A run that just ended changed the counts: reload the level's charts and table.
  const wasActive = useRef(active)
  useEffect(() => {
    if (wasActive.current && !active) void queryClient.invalidateQueries({ queryKey: refreshKey })
    wasActive.current = active
  }, [active, queryClient, refreshKey])

  const start = useMutation({
    mutationFn: () => startRun({ jobType, generationModel: settings.generationModel, maxItems, filters }),
    onSettled: () => queryClient.invalidateQueries({ queryKey: RUNS_KEY }),
  })
  const cancel = useMutation({
    mutationFn: (id: string) => cancelRun(id),
    onSettled: () => queryClient.invalidateQueries({ queryKey: RUNS_KEY }),
  })

  const count = candidates
  const willMake = count == null ? undefined : Math.min(count, maxItems)
  const startError = start.error
    ? start.error instanceof ApiError && start.error.status === 409
      ? 'A run of this job is already going.'
      : errMessage(start.error)
    : null

  return (
    <section className="panel cards-generate">
      <div className="cards-generate-row">
        <div className="cards-generate-count">
          <span className="cards-generate-number">{candidatesLoading || count == null ? '…' : fmt(count)}</span>
          <span className="muted" title={`${what} to make under these filters. The run counts again on the server, so the number may differ slightly.`}>
            {what} to make
            {!config && model && <> with <code>{model}</code></>}
          </span>
        </div>
        {config && defaultModel && (
          <ModelSelect label={title + ' model'} value={settings.generationModel ?? ''}
            fallback={defaultModel} disabled={active || start.isPending}
            options={[
              { value: '', label: 'Default (' + defaultModel + ')' },
              ...config.choices.map((value) => ({ value, label: value })),
            ]}
            onChange={(generationModel) => onSettings({ ...settings, generationModel })} />
        )}
        <label className="cards-generate-max">
          <span>Max</span>
          <input
            type="number"
            min={1}
            max={10000}
            value={maxItems}
            onChange={(e) => {
              const v = Math.trunc(Number(e.target.value))
              if (Number.isFinite(v)) setMaxItems(Math.max(1, Math.min(10000, v)))
            }}
          />
        </label>
        <button
          type="button"
          className="btn cards-generate-btn"
          title={title}
          disabled={candidatesLoading || active || start.isPending || !willMake || !!blocked}
          onClick={() => start.mutate()}
        >
          {start.isPending ? 'Starting…' : active ? 'Running…' : willMake ? `Generate (${fmt(willMake)})` : 'Generate'}
        </button>
      </div>
      {blocked && <p className="muted cards-generate-blocked">{blocked}</p>}
      {startError && <p className="error">{startError}</p>}
      {run && <RunProgress run={run} cancelling={cancel.isPending} onCancel={() => cancel.mutate(run.id)} />}
    </section>
  )
}

/** A chart row's own generate button: the level's job for that row's language (or pair) only,
 * with the level's max. Its run shows in the level's generate panel. */
export function RowGenerateButton({
  jobType,
  filters,
  count,
  settings,
  blocked,
  what,
  label,
  confirm,
}: {
  jobType: RunJobType
  /** The level's filters narrowed to the row. */
  filters: CardsFilters
  /** The row's candidates. */
  count: number
  settings: GenerateSettings
  blocked?: string
  /** What is made, for the tooltip, e.g. "lemmas in Dutch". */
  what: string
  /** Text before the count, e.g. "Cards" (several buttons on one row). */
  label?: string
  /** Asked before the run starts; cancelled, nothing runs. */
  confirm?: string
}) {
  const queryClient = useQueryClient()
  const runs = useRuns()
  const active = isActive((runs.data?.items ?? []).find((r) => r.job_type === jobType))
  const willMake = Math.min(count, settings.maxItems)
  const start = useMutation({
    mutationFn: () => startRun({ jobType, generationModel: settings.generationModel, maxItems: settings.maxItems, filters }),
    onSettled: () => queryClient.invalidateQueries({ queryKey: RUNS_KEY }),
  })
  const title = blocked
    ? blocked
    : start.error
      ? errMessage(start.error)
      : active
        ? 'A run of this job is going: wait for it to finish.'
        : willMake
          ? `Generate ${fmt(willMake)} ${what}`
          : `Nothing to generate for ${what}`
  return (
    <button
      type="button"
      className={start.error ? 'cards-row-btn cards-row-btn-error' : 'cards-row-btn'}
      disabled={!willMake || active || start.isPending || !!blocked}
      title={title}
      onClick={() => {
        if (!confirm || window.confirm(confirm)) start.mutate()
      }}
    >
      {start.isPending ? '…' : [willMake ? '▶' : '', label, willMake ? fmt(willMake) : '—'].filter(Boolean).join(' ')}
    </button>
  )
}
