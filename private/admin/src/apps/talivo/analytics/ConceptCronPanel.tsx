import { useEffect, useMemo, useRef, useState } from 'react'
import { ApiError } from '../../../lib/api'
import {
  cancelCronRun,
  getCronRun,
  getCronRunLogs,
  listCronRuns,
  startCronRun,
  type AdminCronJobType,
  type AdminCronRunFilters,
  type AdminCronRunResponse,
  type AdminCronRunStatus,
} from '../lib/contracts/adminCronRunContract'
import { MultiSelectDropdown } from '../../../components/MultiSelectDropdown'

const JOB_TYPES: AdminCronJobType[] = [
  'image_prefill',
  'lemma_prefill',
  'grammar_breakdown_prefill',
]

const JOBS: {
  type: AdminCronJobType
  label: string
  note?: string
  showLanguagePicker?: boolean
}[] = [
  {
    type: 'image_prefill',
    label: 'Image prefill',
    note: 'Skips concepts that already have an image.',
  },
  {
    type: 'lemma_prefill',
    label: 'Lemma prefill',
    note: 'Only fills missing/incomplete lemmas; never overwrites complete ones.',
    showLanguagePicker: true,
  },
  {
    type: 'grammar_breakdown_prefill',
    label: 'Grammar breakdown',
    note: 'Only creates missing breakdown rows; never overwrites existing ones.',
    showLanguagePicker: true,
  },
]

const ACTIVE_STATUSES = new Set<AdminCronRunStatus>(['pending', 'running'])

function emptyJobRecord<T>(value: T): Record<AdminCronJobType, T> {
  return {
    image_prefill: value,
    lemma_prefill: value,
    grammar_breakdown_prefill: value,
  }
}

function errMessage(e: unknown): string {
  return e instanceof Error ? e.message : 'Request failed'
}

function runIdFromDuplicateError(message: string): string | null {
  const match = /run_id=([0-9a-f-]{36})/i.exec(message)
  return match?.[1] ?? null
}

async function attachRunFromList(
  jobType: AdminCronJobType,
  items: AdminCronRunResponse[],
): Promise<{
  run: AdminCronRunResponse | null
  logs: string[]
  cursor: number
}> {
  const run = latestRunForJob(items, jobType)
  if (run == null) {
    return { run: null, logs: [], cursor: 0 }
  }
  const logPayload = await getCronRunLogs(run.id, 0)
  return { run, logs: logPayload.lines, cursor: logPayload.cursor }
}

function statusClass(status: AdminCronRunStatus): string {
  switch (status) {
    case 'running':
    case 'pending':
      return 'cron-status-running'
    case 'completed':
      return 'cron-status-completed'
    case 'cancelled':
      return 'cron-status-cancelled'
    case 'failed':
      return 'cron-status-failed'
    default:
      return ''
  }
}

function matchedCountLabel(jobType: AdminCronJobType, count: number | undefined): string {
  const n = count ?? '—'
  switch (jobType) {
    case 'image_prefill':
      return `${n} concepts without images`
    case 'lemma_prefill':
      return `${n} lemma candidates`
    case 'grammar_breakdown_prefill':
      return `${n} breakdown candidates`
    default:
      return `${n} matched`
  }
}

function latestRunForJob(
  items: AdminCronRunResponse[],
  jobType: AdminCronJobType,
): AdminCronRunResponse | null {
  const forJob = items.filter((run) => run.job_type === jobType)
  return forJob.find((run) => ACTIVE_STATUSES.has(run.status)) ?? forJob[0] ?? null
}

function isStoppableRun(run: AdminCronRunResponse | null | undefined): boolean {
  return run != null && ACTIVE_STATUSES.has(run.status)
}

function runNeedsPolling(run: AdminCronRunResponse | null | undefined): boolean {
  if (run == null) return false
  if (ACTIVE_STATUSES.has(run.status)) return true
  return run.cancel_requested && run.finished_at == null
}

function statusLabel(run: AdminCronRunResponse): string {
  if (run.status === 'pending') return 'queued'
  if (run.status === 'running' && run.cancel_requested) return 'cancelling'
  return run.status
}

type ConceptCronPanelProps = {
  filters: AdminCronRunFilters
  dimLanguages: { language_code: string; language_name: string }[]
  dimLoading: boolean
}

type CronJobColumnProps = {
  job: (typeof JOBS)[number]
  run: AdminCronRunResponse | null
  logLines: string[]
  restoring: boolean
  error: string | null
  maxItems: number
  prefillLanguages: string[]
  languageOptions: { value: string; label: string }[]
  dimLoading: boolean
  isRunning: boolean
  isStarting: boolean
  isCancelling: boolean
  cancelPending: boolean
  logRef: (node: HTMLPreElement | null) => void
  onMaxItemsChange: (value: number) => void
  onPrefillLanguagesChange: (values: string[]) => void
  onStart: () => void
  onCancel: () => void
}

function CronJobColumn({
  job,
  run,
  logLines,
  restoring,
  error,
  maxItems,
  prefillLanguages,
  languageOptions,
  dimLoading,
  isRunning,
  isStarting,
  isCancelling,
  cancelPending,
  logRef,
  onMaxItemsChange,
  onPrefillLanguagesChange,
  onStart,
  onCancel,
}: CronJobColumnProps) {
  const isActive = isStoppableRun(run)

  return (
    <div className="concept-cron-column">
      <div className="concept-cron-column-header">
        <h4>{job.label}</h4>
        {job.note && <p className="muted concept-cron-job-note">{job.note}</p>}
      </div>

      <div className="concept-cron-column-controls">
        {job.showLanguagePicker && (
          <MultiSelectDropdown
            title="Prefill languages"
            loading={dimLoading}
            emptyText="No languages"
            allSummary="All languages"
            options={languageOptions}
            selected={prefillLanguages}
            onChange={onPrefillLanguagesChange}
          />
        )}
        <label className="concept-cron-max-items">
          <span>Max</span>
          <input
            type="number"
            min={1}
            max={10000}
            value={maxItems}
            disabled={isRunning || isStarting}
            onChange={(e) => {
              const value = Number(e.target.value)
              if (!Number.isFinite(value)) return
              onMaxItemsChange(Math.max(1, Math.min(10000, Math.trunc(value))))
            }}
          />
        </label>
        <button
          type="button"
          className="btn-sm"
          disabled={isRunning || isStarting}
          onClick={onStart}
        >
          {isStarting ? 'Starting…' : isRunning ? 'Running…' : 'Run'}
        </button>
      </div>

      {error && <p className="error concept-cron-column-error">{error}</p>}

      <div className="concept-cron-log-panel">
        <div className="concept-cron-log-header">
          {run ? (
            <>
              <span className={`concept-cron-status ${statusClass(run.status)}`}>
                {statusLabel(run)}
              </span>
              <span className="muted concept-cron-matched">
                matched {matchedCountLabel(job.type, run.matched_concept_count)}
              </span>
            </>
          ) : (
            <span className="muted">No runs yet</span>
          )}
          {isActive && (
            <button
              type="button"
              className="btn-sm btn-danger"
              disabled={isCancelling}
              onClick={onCancel}
            >
              {isCancelling
                ? 'Cancelling…'
                : cancelPending
                  ? 'Force stop'
                  : 'Cancel'}
            </button>
          )}
        </div>
        <pre ref={logRef} className="concept-cron-log-output">
          {restoring
            ? 'Loading log output…'
            : logLines.length > 0
              ? logLines.join('\n')
              : run
                ? 'Waiting for log output…'
                : 'Run this job to see output here.'}
        </pre>
      </div>
    </div>
  )
}

export function ConceptCronPanel({ filters, dimLanguages, dimLoading }: ConceptCronPanelProps) {
  const [maxItemsByJob, setMaxItemsByJob] = useState<Record<AdminCronJobType, number>>(
    emptyJobRecord(100),
  )
  const [prefillLanguagesByJob, setPrefillLanguagesByJob] = useState<
    Record<'lemma_prefill' | 'grammar_breakdown_prefill', string[]>
  >({
    lemma_prefill: [],
    grammar_breakdown_prefill: [],
  })
  const [runByJob, setRunByJob] = useState<Partial<Record<AdminCronJobType, AdminCronRunResponse>>>(
    {},
  )
  const [logLinesByJob, setLogLinesByJob] = useState<Record<AdminCronJobType, string[]>>(
    emptyJobRecord([]),
  )
  const [logCursorByJob, setLogCursorByJob] = useState<Record<AdminCronJobType, number>>(
    emptyJobRecord(0),
  )
  const [errorByJob, setErrorByJob] = useState<Partial<Record<AdminCronJobType, string>>>({})
  const [startingJob, setStartingJob] = useState<AdminCronJobType | null>(null)
  const [cancellingByJob, setCancellingByJob] = useState<Record<AdminCronJobType, boolean>>(
    emptyJobRecord(false),
  )
  const [cancelPendingByJob, setCancelPendingByJob] = useState<Record<AdminCronJobType, boolean>>(
    emptyJobRecord(false),
  )
  const [restoringRuns, setRestoringRuns] = useState(true)

  const logCursorRefs = useRef<Record<AdminCronJobType, number>>(emptyJobRecord(0))
  const logRefs = useRef<Record<AdminCronJobType, HTMLPreElement | null>>(emptyJobRecord(null))
  const runByJobRef = useRef(runByJob)

  const languageOptions = useMemo(
    () =>
      dimLanguages.map((lang) => ({
        value: lang.language_code,
        label: `${lang.language_name} (${lang.language_code})`,
      })),
    [dimLanguages],
  )

  const pollingRunIds = useMemo(
    () =>
      JOB_TYPES.map((jobType) => runByJob[jobType])
        .filter((run): run is AdminCronRunResponse => runNeedsPolling(run))
        .map((run) => run.id)
        .sort()
        .join(','),
    [runByJob],
  )

  useEffect(() => {
    runByJobRef.current = runByJob
  }, [runByJob])

  useEffect(() => {
    logCursorRefs.current = { ...logCursorByJob }
  }, [logCursorByJob])

  useEffect(() => {
    let cancelled = false

    async function restoreRuns() {
      setRestoringRuns(true)
      setErrorByJob({})
      try {
        const { items } = await listCronRuns(30)
        if (cancelled) return

        const nextRuns: Partial<Record<AdminCronJobType, AdminCronRunResponse>> = {}
        const nextLogs = emptyJobRecord<string[]>([])
        const nextCursors = emptyJobRecord(0)
        const nextCancelPending = emptyJobRecord(false)

        await Promise.all(
          JOB_TYPES.map(async (jobType) => {
            const attached = await attachRunFromList(jobType, items)
            if (attached.run == null) return
            nextRuns[jobType] = attached.run
            nextLogs[jobType] = attached.logs
            nextCursors[jobType] = attached.cursor
            nextCancelPending[jobType] =
              attached.run.cancel_requested && ACTIVE_STATUSES.has(attached.run.status)
          }),
        )

        if (cancelled) return
        setRunByJob(nextRuns)
        setLogLinesByJob(nextLogs)
        setLogCursorByJob(nextCursors)
        setCancelPendingByJob(nextCancelPending)
        logCursorRefs.current = nextCursors
      } catch (e: unknown) {
        if (!cancelled) {
          setErrorByJob({ image_prefill: errMessage(e) })
        }
      } finally {
        if (!cancelled) setRestoringRuns(false)
      }
    }

    void restoreRuns()

    function onVisible() {
      if (document.visibilityState === 'visible') {
        void restoreRuns()
      }
    }
    document.addEventListener('visibilitychange', onVisible)

    return () => {
      cancelled = true
      document.removeEventListener('visibilitychange', onVisible)
    }
  }, [])

  useEffect(() => {
    if (!pollingRunIds) return undefined
    let cancelled = false

    async function pollActiveRuns() {
      const runs = runByJobRef.current
      const jobsToPoll = JOB_TYPES.filter((jobType) => runNeedsPolling(runs[jobType]))

      await Promise.all(
        jobsToPoll.map(async (jobType) => {
          const currentRun = runs[jobType]
          if (currentRun == null) return
          try {
            const [run, logs] = await Promise.all([
              getCronRun(currentRun.id),
              getCronRunLogs(currentRun.id, logCursorRefs.current[jobType]),
            ])
            if (cancelled) return
            setRunByJob((prev) => ({ ...prev, [jobType]: run }))
            if (!isStoppableRun(run)) {
              setCancelPendingByJob((prev) => ({ ...prev, [jobType]: false }))
              setCancellingByJob((prev) => ({ ...prev, [jobType]: false }))
            } else {
              setCancelPendingByJob((prev) => ({
                ...prev,
                [jobType]: run.cancel_requested,
              }))
            }
            if (logs.lines.length > 0) {
              setLogLinesByJob((prev) => ({
                ...prev,
                [jobType]: [...prev[jobType], ...logs.lines],
              }))
              setLogCursorByJob((prev) => ({ ...prev, [jobType]: logs.cursor }))
              logCursorRefs.current[jobType] = logs.cursor
            }
            if (!runNeedsPolling(run)) {
              setRunByJob((prev) => ({ ...prev, [jobType]: run }))
            }
          } catch (e: unknown) {
            if (!cancelled) {
              setErrorByJob((prev) => ({ ...prev, [jobType]: errMessage(e) }))
            }
          }
        }),
      )
    }

    void pollActiveRuns()
    const timer = window.setInterval(() => void pollActiveRuns(), 1500)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [pollingRunIds])

  useEffect(() => {
    for (const jobType of JOB_TYPES) {
      const node = logRefs.current[jobType]
      if (node) {
        node.scrollTop = node.scrollHeight
      }
    }
  }, [logLinesByJob])

  async function attachExistingRun(jobType: AdminCronJobType, runId: string) {
    const [run, logs] = await Promise.all([getCronRun(runId), getCronRunLogs(runId, 0)])
    setRunByJob((prev) => ({ ...prev, [jobType]: run }))
    setLogLinesByJob((prev) => ({ ...prev, [jobType]: logs.lines }))
    setLogCursorByJob((prev) => ({ ...prev, [jobType]: logs.cursor }))
    logCursorRefs.current[jobType] = logs.cursor
    setErrorByJob((prev) => ({ ...prev, [jobType]: undefined }))
  }

  async function onStart(jobType: AdminCronJobType) {
    setErrorByJob((prev) => ({ ...prev, [jobType]: undefined }))
    setStartingJob(jobType)
    try {
      const prefillLanguages =
        jobType === 'lemma_prefill' || jobType === 'grammar_breakdown_prefill'
          ? prefillLanguagesByJob[jobType]
          : undefined
      const run = await startCronRun({
        jobType,
        maxItems: maxItemsByJob[jobType],
        filters,
        prefillLanguages,
      })
      setRunByJob((prev) => ({ ...prev, [jobType]: run }))
      setLogLinesByJob((prev) => ({ ...prev, [jobType]: [] }))
      setLogCursorByJob((prev) => ({ ...prev, [jobType]: 0 }))
      setCancelPendingByJob((prev) => ({ ...prev, [jobType]: false }))
      logCursorRefs.current[jobType] = 0
    } catch (e: unknown) {
      if (e instanceof ApiError && e.status === 409) {
        const runId = runIdFromDuplicateError(e.message)
        if (runId != null) {
          try {
            await attachExistingRun(jobType, runId)
            return
          } catch (attachErr: unknown) {
            setErrorByJob((prev) => ({
              ...prev,
              [jobType]: `${errMessage(e)} (${errMessage(attachErr)})`,
            }))
            return
          }
        }
      }
      setErrorByJob((prev) => ({ ...prev, [jobType]: errMessage(e) }))
    } finally {
      setStartingJob(null)
    }
  }

  async function onCancel(jobType: AdminCronJobType) {
    const run = runByJob[jobType]
    if (run == null) return
    setCancellingByJob((prev) => ({ ...prev, [jobType]: true }))
    setErrorByJob((prev) => ({ ...prev, [jobType]: undefined }))
    try {
      const updated = await cancelCronRun(run.id)
      setRunByJob((prev) => ({ ...prev, [jobType]: updated }))
      setCancelPendingByJob((prev) => ({ ...prev, [jobType]: true }))
    } catch (e: unknown) {
      setErrorByJob((prev) => ({ ...prev, [jobType]: errMessage(e) }))
    } finally {
      setCancellingByJob((prev) => ({ ...prev, [jobType]: false }))
    }
  }

  const filterSummary = useMemo(() => {
    const parts: string[] = [`${filters.from} → ${filters.to}`]
    if (filters.entryKinds.length) parts.push(`entry: ${filters.entryKinds.join(', ')}`)
    if (filters.cefrLevels.length) parts.push(`CEFR: ${filters.cefrLevels.join(', ')}`)
    if (filters.wordTypes.length) parts.push(`word type: ${filters.wordTypes.join(', ')}`)
    if (filters.languages.length) parts.push(`table lemma lang: ${filters.languages.join(', ')}`)
    if (filters.topicIds.length) parts.push(`topics: ${filters.topicIds.length} selected`)
    if (filters.hasImage.length) parts.push(`has image: ${filters.hasImage.join(', ')}`)
    if (filters.topicVisibility.length) {
      parts.push(`topic visibility: ${filters.topicVisibility.join(', ')}`)
    }
    if (filters.userId.trim()) parts.push(`user_id=${filters.userId.trim()}`)
    if (filters.termContains.trim()) parts.push(`term contains "${filters.termContains.trim()}"`)
    if (filters.descriptionContains.trim()) {
      parts.push(`description contains "${filters.descriptionContains.trim()}"`)
    }
    return parts.join(' · ')
  }, [filters])

  return (
    <section className="concept-cron-panel">
      <div className="chart-panel-header">
        <div className="chart-panel-header-text">
          <h3>Prefill jobs</h3>
          <p className="muted">
            Run image, lemma, or grammar-breakdown prefill on all concepts matching the filters
            above (not just this page).
          </p>
          <p className="muted concept-cron-filter-summary">{filterSummary}</p>
        </div>
      </div>

      {restoringRuns && <p className="muted concept-cron-restoring">Restoring cron runs…</p>}

      <div className="concept-cron-columns">
        {JOBS.map((job) => {
          const run = runByJob[job.type] ?? null
          const isRunning = isStoppableRun(run)
          return (
            <CronJobColumn
              key={job.type}
              job={job}
              run={run}
              logLines={logLinesByJob[job.type]}
              restoring={restoringRuns}
              error={errorByJob[job.type] ?? null}
              maxItems={maxItemsByJob[job.type]}
              prefillLanguages={
                job.type === 'lemma_prefill' || job.type === 'grammar_breakdown_prefill'
                  ? prefillLanguagesByJob[job.type]
                  : []
              }
              languageOptions={languageOptions}
              dimLoading={dimLoading}
              isRunning={isRunning}
              isStarting={startingJob === job.type}
              isCancelling={cancellingByJob[job.type]}
              cancelPending={cancelPendingByJob[job.type]}
              logRef={(node) => {
                logRefs.current[job.type] = node
              }}
              onMaxItemsChange={(value) => {
                setMaxItemsByJob((prev) => ({ ...prev, [job.type]: value }))
              }}
              onPrefillLanguagesChange={(values) => {
                if (job.type !== 'lemma_prefill' && job.type !== 'grammar_breakdown_prefill') {
                  return
                }
                setPrefillLanguagesByJob((prev) => ({ ...prev, [job.type]: values }))
              }}
              onStart={() => void onStart(job.type)}
              onCancel={() => void onCancel(job.type)}
            />
          )
        })}
      </div>
    </section>
  )
}
