import { ChartStatus } from "../../../components/ChartStatus";
import type { ViewProps } from "../../../sections";
import { useEffect, useMemo, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Line } from 'react-chartjs-2'
import { apiFetch, apiFetchBlob } from '../../../lib/api'
import { adminQueryKeys } from '../lib/adminQueryKeys'
import {
  cumulativeCounts,
  fillBuckets,
  formatISODate,
  LINE_CHART_DEFAULT_FROM,
} from '../../../lib/dateBuckets'
import { chartTheme } from '../../../lib/chartTheme'
import { MultiSelectDropdown } from '../../../components/MultiSelectDropdown'
import { FilterSidebar } from '../../../components/FilterSidebar'

const STATUSES = ['new', 'in_review', 'resolved', 'dismissed'] as const

/** A report from the shared lfd-moderation queue (learnfromdata/shared/moderation/SPEC.md). */
type ReportItem = {
  id: number
  target_type: string
  target_id: number
  target_label: string
  extra: Record<string, number | null>
  reason_code: string
  reason_text: string | null
  status: string
  priority: number | null
  created_at: string
  has_screenshot: boolean
  reported_by_user_id: number
  owned_by_user_id: number | null
}

type ListResponse = { items: ReportItem[]; total: number }
type OverTimeResponse = { buckets: { date: string; count: number }[] }
type DimensionsResponse = { reason_codes: string[]; target_types: string[] }

function errMessage(e: unknown): string {
  return e instanceof Error ? e.message : 'Failed to load'
}

function appendReportFilters(
  q: URLSearchParams,
  selectedStatus: string[],
  selectedReason: string[],
  priorityMin: string,
  priorityMax: string,
  selectedTargetTypes: string[],
) {
  for (const s of selectedStatus) {
    q.append('status', s)
  }
  for (const r of selectedReason) {
    q.append('reason_code', r)
  }
  const pmin = priorityMin.trim()
  const pmax = priorityMax.trim()
  if (pmin !== '') q.set('priority_min', pmin)
  if (pmax !== '') q.set('priority_max', pmax)
  for (const t of selectedTargetTypes) {
    q.append('target_type', t)
  }
}

export function ReportTab({ nav }: ViewProps) {
  const queryClient = useQueryClient()
  const defaultTo = useMemo(() => formatISODate(new Date()), [])
  const [from, setFrom] = useState(LINE_CHART_DEFAULT_FROM)
  const [to, setTo] = useState(defaultTo)
  const [selectedStatus, setSelectedStatus] = useState<string[]>([])
  const [selectedReason, setSelectedReason] = useState<string[]>([])
  const [priorityMin, setPriorityMin] = useState('')
  const [priorityMax, setPriorityMax] = useState('')
  const [selectedTargetTypes, setSelectedTargetTypes] = useState<string[]>([])

  const [cumulative, setCumulative] = useState(false)

  const [skip, setSkip] = useState(0)
  const limit = 25

  const [selected, setSelected] = useState<ReportItem | null>(null)
  const [patchStatus, setPatchStatus] = useState<string>('in_review')
  const [patchPriority, setPatchPriority] = useState<string>('')
  const [patching, setPatching] = useState(false)
  const [patchErr, setPatchErr] = useState<string | null>(null)
  const [screenshotUrl, setScreenshotUrl] = useState<string | null>(null)
  const [shotLoading, setShotLoading] = useState(false)
  const [shotErr, setShotErr] = useState<string | null>(null)

  const statusKey = useMemo(() => [...selectedStatus].sort().join(','), [selectedStatus])
  const reasonKey = useMemo(() => [...selectedReason].sort().join(','), [selectedReason])
  const pMin = priorityMin.trim()
  const pMax = priorityMax.trim()
  const targetTypeKey = useMemo(() => [...selectedTargetTypes].sort().join(','), [selectedTargetTypes])

  const dimQuery = useQuery({
    queryKey: adminQueryKeys.reportDimensions(),
    queryFn: () => apiFetch<DimensionsResponse>('/api/v1/admin/content-reports/dimensions'),
  })

  const chartQuery = useQuery({
    queryKey: adminQueryKeys.reportOverTime(from, to, statusKey, reasonKey, pMin, pMax, targetTypeKey),
    queryFn: async () => {
      const q = new URLSearchParams({ from, to })
      appendReportFilters(q, selectedStatus, selectedReason, priorityMin, priorityMax, selectedTargetTypes)
      const data = await apiFetch<OverTimeResponse>(
        `/api/v1/admin/content-reports/over-time?${q.toString()}`,
      )
      return fillBuckets(from, to, data.buckets)
    },
  })

  const listQuery = useQuery({
    queryKey: adminQueryKeys.reportList(from, to, skip, limit, statusKey, reasonKey, pMin, pMax, targetTypeKey),
    queryFn: async () => {
      const q = new URLSearchParams({ skip: String(skip), limit: String(limit), from, to })
      appendReportFilters(q, selectedStatus, selectedReason, priorityMin, priorityMax, selectedTargetTypes)
      return apiFetch<ListResponse>(`/api/v1/admin/content-reports?${q}`)
    },
  })

  const reasonOptions = dimQuery.data?.reason_codes ?? []
  const targetTypeOptions = (dimQuery.data?.target_types ?? ['card', 'user']).map((t) => ({
    value: t,
    label: t === 'card' ? 'Card reports' : t === 'user' ? 'User reports' : t,
  }))
  const dimLoading = dimQuery.isPending

  const lineLoading = chartQuery.isPending
  const lineErr = chartQuery.isError ? errMessage(chartQuery.error) : null

  const items = listQuery.data?.items ?? []
  const total = listQuery.data?.total ?? 0
  const loading = listQuery.isPending
  const listErr = listQuery.isError ? errMessage(listQuery.error) : null

  useEffect(() => {
    if (selected) {
      setPatchStatus(selected.status)
      setPatchPriority(selected.priority != null ? String(selected.priority) : '')
    }
  }, [selected])

  useEffect(() => {
    if (!selected?.has_screenshot) {
      setScreenshotUrl(null)
      setShotErr(null)
      setShotLoading(false)
      return
    }
    let cancelled = false
    setShotLoading(true)
    setShotErr(null)
    void apiFetchBlob(`/api/v1/admin/content-reports/${selected.id}/screenshot`)
      .then((blob) => {
        if (cancelled) return
        const u = URL.createObjectURL(blob)
        setScreenshotUrl(u)
      })
      .catch((e: unknown) => {
        if (!cancelled) setShotErr(e instanceof Error ? e.message : 'Could not load screenshot')
      })
      .finally(() => {
        if (!cancelled) setShotLoading(false)
      })
    return () => {
      cancelled = true
      setScreenshotUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev)
        return null
      })
    }
  }, [selected?.id, selected?.has_screenshot])

  async function applyPatch() {
    if (!selected) return
    setPatching(true)
    setPatchErr(null)
    try {
      const body: { status?: string; priority?: number } = {}
      if (patchStatus !== selected.status) body.status = patchStatus
      const pr = patchPriority.trim()
      if (pr !== '') {
        const n = Math.trunc(Number(pr))
        if (!Number.isFinite(n)) {
          setPatchErr('Priority must be a number')
          return
        }
        if (n !== selected.priority) body.priority = n
      }
      if (Object.keys(body).length === 0) {
        setPatchErr('No changes to save')
        return
      }
      await apiFetch(`/api/v1/admin/content-reports/${selected.id}`, {
        method: 'PATCH',
        body: JSON.stringify(body),
      })
      setSelected(null)
      await queryClient.invalidateQueries({ queryKey: ['admin', 'content-reports'] })
    } catch (e) {
      setPatchErr(e instanceof Error ? e.message : 'Patch failed')
    } finally {
      setPatching(false)
    }
  }

  const lineData = useMemo(() => {
    const chartBuckets = chartQuery.data ?? []
    const labels = chartBuckets.map((b) => b.date)
    const daily = chartBuckets.map((b) => b.count)
    const data = cumulative ? cumulativeCounts(daily) : daily
    return {
      labels,
      datasets: [
        {
          label: cumulative ? 'Cumulative reports' : 'Reports per day',
          data,
          borderColor: chartTheme.line.borderColor,
          backgroundColor: chartTheme.line.backgroundColor,
          tension: 0.15,
          fill: true,
        },
      ],
    }
  }, [chartQuery.data, cumulative])

  const statusOptions = STATUSES.map((s) => ({ value: s, label: s }))
  const reasonSelectOptions = reasonOptions.map((r) => ({ value: r, label: r }))

  const displayErr = patchErr || listErr

  return (
    <div className="analytics learn-layout report-tab">
      <FilterSidebar nav={nav}>
        <div className="learn-filters-stack">
          <div className="learn-filter-field">
            <span>From</span>
            <input
              type="date"
              value={from}
              onChange={(e) => {
                setSkip(0)
                setFrom(e.target.value)
              }}
            />
          </div>
          <div className="learn-filter-field">
            <span>To</span>
            <input
              type="date"
              value={to}
              onChange={(e) => {
                setSkip(0)
                setTo(e.target.value)
              }}
            />
          </div>
          <MultiSelectDropdown
            title="Status"
            loading={false}
            emptyText="No statuses"
            allSummary="All statuses"
            options={statusOptions}
            selected={selectedStatus}
            onChange={(next) => {
              setSkip(0)
              setSelectedStatus(next)
            }}
          />
          <MultiSelectDropdown
            title="Report type"
            loading={dimLoading}
            emptyText="No types"
            allSummary="All report types"
            options={targetTypeOptions}
            selected={selectedTargetTypes}
            onChange={(next) => {
              setSkip(0)
              setSelectedTargetTypes(next)
            }}
          />
          <MultiSelectDropdown
            title="Reason"
            loading={dimLoading}
            emptyText="No reasons"
            allSummary="All reasons"
            options={reasonSelectOptions}
            selected={selectedReason}
            onChange={(next) => {
              setSkip(0)
              setSelectedReason(next)
            }}
          />
          <div className="learn-filter-field learn-filter-priority">
            <span className="learn-filter-select-title">Priority</span>
            <div className="learn-filter-priority-row">
              <input
                type="text"
                inputMode="numeric"
                className="learn-filter-input"
                placeholder="Min"
                aria-label="Minimum priority"
                autoComplete="off"
                value={priorityMin}
                onChange={(e) => {
                  setSkip(0)
                  setPriorityMin(e.target.value)
                }}
              />
              <span className="learn-filter-priority-sep" aria-hidden>
                –
              </span>
              <input
                type="text"
                inputMode="numeric"
                className="learn-filter-input"
                placeholder="Max"
                aria-label="Maximum priority"
                autoComplete="off"
                value={priorityMax}
                onChange={(e) => {
                  setSkip(0)
                  setPriorityMax(e.target.value)
                }}
              />
            </div>
          </div>
        </div>
      </FilterSidebar>

      <div className="learn-charts-main">
        <section className="panel">
          <div className="chart-panel-header">
            <div className="chart-panel-header-text">
              <h2>Reports over time</h2>
              <p className="muted">New reports per day (UTC), or a running total over the selected range.</p>
            </div>
            <button type="button" className="btn" onClick={() => void chartQuery.refetch()}>
              Refresh
            </button>
          </div>
          <div className="chart-panel-controls">
            <label>
              <input
                type="checkbox"
                checked={cumulative}
                onChange={(e) => setCumulative(e.target.checked)}
              />
              Cumulative
            </label>
          </div>
          <div className="chart-wrap">
            <ChartStatus loading={lineLoading} error={lineErr}>
              <Line
                data={lineData}
                options={{
                  responsive: true,
                  maintainAspectRatio: false,
                  plugins: {
                    legend: { display: false },
                  },
                  scales: {
                    x: { grid: { display: false } },
                    y: { beginAtZero: true, grid: { display: false } },
                  },
                }}
              />
            </ChartStatus>
          </div>
        </section>

        <section className="panel">
          <div className="chart-panel-header">
            <div className="chart-panel-header-text">
              <h2>Queue</h2>
              <p className="muted">Reports matching the filters above.</p>
            </div>
            <button type="button" className="btn" onClick={() => void listQuery.refetch()}>
              Refresh
            </button>
          </div>
          {displayErr && <p className="error">{displayErr}</p>}
          {loading ? (
            <p className="muted">Loading…</p>
          ) : (
            <>
              <p className="muted">
                Showing {items.length} of {total}
              </p>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th className="col-id col-sticky">ID</th>
                      <th className="col-concept">Concept</th>
                      <th className="col-reason">Reason</th>
                      <th className="col-status">Status</th>
                      <th className="col-priority col-hide-mobile">Prio</th>
                      <th className="col-created">Created</th>
                      <th className="col-actions" />
                    </tr>
                  </thead>
                  <tbody>
                    {items.map((r) => (
                      <tr key={r.id}>
                        <td className="col-id col-sticky">{r.id}</td>
                        <td className="col-concept">
                          {r.target_label} {r.target_type === 'user' ? '(user)' : ''}
                        </td>
                        <td className="col-reason">{r.reason_code}</td>
                        <td className="col-status">{r.status}</td>
                        <td className="col-priority col-hide-mobile">{r.priority ?? '—'}</td>
                        <td className="col-created">{r.created_at.slice(0, 19)}</td>
                        <td className="col-actions">
                          <button type="button" className="btn-sm" onClick={() => setSelected(r)}>
                            Process
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="pager">
                <button
                  type="button"
                  className="btn"
                  disabled={skip === 0}
                  onClick={() => setSkip(Math.max(0, skip - limit))}
                >
                  Previous
                </button>
                <button
                  type="button"
                  className="btn"
                  disabled={skip + limit >= total}
                  onClick={() => setSkip(skip + limit)}
                >
                  Next
                </button>
              </div>
            </>
          )}
        </section>
      </div>

      {selected && (
        <div className="modal-backdrop" role="presentation" onClick={() => setSelected(null)}>
          <div
            className={`modal modal-report${selected.has_screenshot ? ' modal-report--split' : ''}`}
            role="dialog"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="report-modal-layout">
              <div className="report-modal-fields">
                <h3>Report #{selected.id}</h3>
                <p>
                  <strong>{selected.target_type === 'user' ? 'User' : 'Concept'}:</strong> {selected.target_label} ({selected.target_id})
                </p>
                <p>
                  <strong>Reason:</strong> {selected.reason_code}
                  {selected.reason_text ? ` — ${selected.reason_text}` : ''}
                </p>
                <p>
                  <strong>Status:</strong> {selected.status} · <strong>Priority:</strong>{' '}
                  {selected.priority ?? '—'}
                </p>
                <div className="form-row">
                  <label>
                    New status{' '}
                    <select value={patchStatus} onChange={(e) => setPatchStatus(e.target.value)}>
                      {STATUSES.map((s) => (
                        <option key={s} value={s}>
                          {s}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                <div className="form-row">
                  <label>
                    Priority (integer){' '}
                    <input
                      type="text"
                      inputMode="numeric"
                      placeholder="empty = unchanged"
                      value={patchPriority}
                      onChange={(e) => setPatchPriority(e.target.value)}
                    />
                  </label>
                </div>
                <div className="modal-actions">
                  <button type="button" className="btn ghost" onClick={() => setSelected(null)}>
                    Cancel
                  </button>
                  <button type="button" className="btn" onClick={() => void applyPatch()} disabled={patching}>
                    {patching ? 'Saving…' : 'Save'}
                  </button>
                </div>
              </div>
              {selected.has_screenshot && (
                <div className="report-modal-preview">
                  <div className="report-screenshot-block">
                    {shotLoading && <p className="muted">Loading screenshot…</p>}
                    {shotErr && <p className="error">{shotErr}</p>}
                    {screenshotUrl && (
                      <img
                        className="report-screenshot"
                        src={screenshotUrl}
                        alt="Report screenshot"
                      />
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
