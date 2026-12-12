import { useMemo, useState } from 'react'
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import {
  getLevelRows,
  getLevelStats,
  type CardRow,
  type CardStats,
  type StackRow,
} from '../lib/contracts/adminCardsContract'
import type { LevelProps } from './CardsTab'
import { GeneratePanel, RowGenerateButton } from './GeneratePanel'
import { DEFAULT_SETTINGS } from './runs'
import { barsHeight, byProgress, byUsers, errMessage, fmt, shortDate, USER_COLORS } from './format'
import { BarsWithUsers, ChartPanel, CountBars, KpiRow, Pager, SortHeader, StackedBars, StateChip } from './ui'

const CARD_STATES = ['current', 'older', 'missing'] as const
const PAIR_USERS = [{ key: 'users', label: 'Users', color: USER_COLORS.users }]
const LIMIT = 50

/** Cards: one per lemma and explanation language; the grammar breakdown lives here. */
export function CardsLevelView({ filters, onFilters, dims, ready }: LevelProps) {
  const stats = useQuery({
    queryKey: ['admin', 'cards', 'cards', 'stats', filters],
    queryFn: () => getLevelStats<CardStats>('cards', filters),
    enabled: ready,
    placeholderData: keepPreviousData,
  })
  const [state, setState] = useState('')
  const sortBy = 'id'
  const [settings, setSettings] = useState(DEFAULT_SETTINGS)
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc')
  const [skip, setSkip] = useState(0)
  const [skipFor, setSkipFor] = useState(filters)
  if (skipFor !== filters) {
    setSkipFor(filters)
    setSkip(0)
  }
  const rows = useQuery({
    queryKey: ['admin', 'cards', 'cards', 'rows', filters, state, sortBy, sortDir, skip],
    queryFn: () =>
      getLevelRows<CardRow>('cards', filters, { sortBy, sortDir, skip, limit: LIMIT, state: state || undefined }),
    enabled: ready,
    placeholderData: keepPreviousData,
  })

  const s = stats.data
  const loading = !s
  const err = stats.isError ? errMessage(stats.error) : null
  const model = s?.text_model ?? dims?.text_model

  const names = useMemo(() => s?.language_names ?? {}, [s])
  const byNative = useMemo(() => {
    const acc = new Map<string, { key: string; name: string; current: number; older: number; missing: number }>()
    for (const p of s?.pairs ?? []) {
      const row = acc.get(p.native) ?? { key: p.native, name: names[p.native] ?? p.native, current: 0, older: 0, missing: 0 }
      row.current += p.current
      row.older += p.older
      row.missing += p.missing
      acc.set(p.native, row)
    }
    return byProgress([...acc.values()])
  }, [s, names])

  const userPairs = useMemo(
    () =>
      byUsers(
        (s?.pairs ?? [])
          .filter((p) => p.users > 0)
          .map((p) => ({
            ...p,
            key: `${p.native}>${p.language}`,
            name: `${names[p.native] ?? p.native} → ${names[p.language] ?? p.language}`,
          })),
        (r) => r.users,
      ),
    [s, names],
  )
  const hiddenPairs = (s?.pairs.length ?? 0) - userPairs.length

  function onSort() {
    setSkip(0)
    setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
  }

  const blocked = model && dims && model !== dims.text_model ? `New breakdowns are made with ${dims.text_model}: pick it as text model to generate.` : undefined
  const rowCount = (r: StackRow) =>
    Number(r.older ?? 0) + Number(r.missing ?? 0) + (settings.rerun ? Number(r.current ?? 0) : 0)

  const items = rows.data?.items ?? []
  const header = { sortBy, sortDir, onSort }
  return (
    <>
      <KpiRow
        loading={loading}
        items={[
          { label: 'Cards', value: s?.total ?? 0 },
          { label: model ? `Breakdown by ${model}` : 'Breakdown, current model', value: s?.states.current ?? 0, total: s?.total, state: 'current' },
          { label: 'Breakdown, other model only', value: s?.states.older ?? 0, total: s?.total, state: 'older' },
          { label: 'No breakdown', value: s?.states.missing ?? 0, total: s?.total, state: 'missing' },
        ]}
      />
      <GeneratePanel
        jobType="grammar_breakdown_prefill"
        title="Generate breakdowns"
        what="grammar breakdowns"
        candidates={s?.candidates}
        candidatesLoading={stats.isFetching}
        filters={filters}
        model={model}
        blocked={blocked}
        settings={settings}
        onSettings={setSettings}
      />
      <div className="cards-chart-grid">
        <ChartPanel
          title="Breakdowns per language pair, most users first"
          note={`Native → learning language. Left: cards by model; right: users with that pair. Click a row to filter on it.${hiddenPairs ? ` ${fmt(hiddenPairs)} pairs no user has are left out.` : ''}`}
          height={barsHeight(userPairs.length || 1)}
        >
          <BarsWithUsers
            rows={userPairs}
            states={[...CARD_STATES]}
            model={model}
            users={PAIR_USERS}
            loading={loading}
            error={err}
            empty="No user has a language pair under these filters."
            onPick={(row) => onFilters({ ...filters, natives: [String(row.native)], languages: [String(row.language)] })}
            rowAction={(row) => (
              <RowGenerateButton
                jobType="grammar_breakdown_prefill"
                filters={{ ...filters, natives: [String(row.native)], languages: [String(row.language)] }}
                count={rowCount(row)}
                settings={settings}
                blocked={blocked}
                what={`breakdowns for ${row.name ?? row.key}`}
              />
            )}
          />
        </ChartPanel>
        <ChartPanel title="Breakdowns by explanation language" height={barsHeight(byNative.length || 1)}>
          <StackedBars rows={byNative} states={[...CARD_STATES]} model={model} loading={loading} error={err} />
        </ChartPanel>
        <ChartPanel title="Breakdowns by text model">
          <CountBars rows={s?.by_model ?? []} label="Breakdowns" loading={loading} error={err} />
        </ChartPanel>
      </div>

      <section className="panel">
        <div className="chart-panel-header">
          <div className="chart-panel-header-text">
            <h2>Cards</h2>
          </div>
          <label className="cards-inline-select">
            Breakdown
            <select
              value={state}
              onChange={(e) => {
                setState(e.target.value)
                setSkip(0)
              }}
            >
              <option value="">Any</option>
              <option value="current">By {model ?? 'the model'}</option>
              <option value="older">Other model only</option>
              <option value="missing">Missing</option>
            </select>
          </label>
        </div>
        {rows.isError && <p className="error">{errMessage(rows.error)}</p>}
        <div className="table-wrap cards-table-wrap">
          <table className="data-table cards-table">
            <thead>
              <tr>
                <SortHeader label="Lemma" column="id" {...header} />
                <SortHeader label="Concept" {...header} />
                <SortHeader label="Lang" {...header} />
                <SortHeader label="Explained in" {...header} />
                <SortHeader label="Text" {...header} />
                <SortHeader label="Kind" {...header} />
                <SortHeader label="Breakdown" {...header} />
                <SortHeader label="Created" {...header} />
              </tr>
            </thead>
            <tbody>
              {items.map((row) => (
                <tr key={`${row.lemma_id}-${row.native}`}>
                  <td>{row.lemma_id}</td>
                  <td>
                    {row.concept_term} <span className="muted">#{row.concept_id}</span>
                  </td>
                  <td>{row.language}</td>
                  <td>{row.native}</td>
                  <td>
                    <strong>{row.text ?? '—'}</strong>
                  </td>
                  <td>{row.entry_kind}</td>
                  <td title={row.models.join(', ') || undefined}>
                    <StateChip state={row.state} model={model} />
                  </td>
                  <td>{shortDate(row.created_at)}</td>
                </tr>
              ))}
              {rows.isPending && (
                <tr>
                  <td colSpan={8} className="muted">
                    Loading…
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <Pager skip={skip} limit={LIMIT} total={rows.data?.total ?? 0} shown={items.length} onSkip={setSkip} />
      </section>
    </>
  )
}
