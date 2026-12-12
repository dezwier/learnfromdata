import { useMemo, useState } from 'react'
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import {
  getLevelRows,
  getLevelStats,
  type CardPair,
  type CardRow,
  type CardStats,
} from '../lib/contracts/adminCardsContract'
import type { LevelProps } from './CardsTab'
import { GeneratePanel } from './GeneratePanel'
import { barsHeight, byProgress, errMessage, fmt, pct, shortDate, STATE_COLORS } from './format'
import { ChartPanel, CountBars, KpiRow, Pager, SortHeader, StackedBars, StateChip } from './ui'

const CARD_STATES = ['current', 'older', 'missing'] as const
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

  function onSort() {
    setSkip(0)
    setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
  }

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
        blocked={model && dims && model !== dims.text_model ? `New breakdowns are made with ${dims.text_model}: pick it as text model to generate.` : undefined}
      />
      <div className="cards-chart-grid">
        <ChartPanel
          title="Coverage per language pair"
          note={`Share of cards with a breakdown by ${model ?? 'the model'}, most done first. Click a cell to filter on that pair.`}
          height={barsHeight(new Set(s?.pairs.map((p) => p.language)).size || 1)}
        >
          <PairGrid
            pairs={s?.pairs ?? []}
            names={names}
            loading={loading}
            error={err}
            onPick={(language, native) => onFilters({ ...filters, languages: [language], natives: [native] })}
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

/** Lemma language (rows) × explanation language (columns), shaded by current-model coverage. */
function PairGrid({
  pairs,
  names,
  loading,
  error,
  onPick,
}: {
  pairs: CardPair[]
  names: Record<string, string>
  loading: boolean
  error: string | null
  onPick: (language: string, native: string) => void
}) {
  if (error) return <p className="error">{error}</p>
  if (loading) return <div className="cards-grid-placeholder" />
  if (pairs.length === 0) return <p className="muted">Nothing under these filters.</p>
  const languages = mostDone(pairs, (p) => p.language)
  const natives = mostDone(pairs, (p) => p.native)
  const byKey = new Map(pairs.map((p) => [`${p.language}|${p.native}`, p]))
  return (
    <div className="cards-pair-grid-wrap">
      <table className="cards-pair-grid">
        <thead>
          <tr>
            <th className="cards-pair-corner">Lemma ↓ / explained in →</th>
            {natives.map((n) => (
              <th key={n} title={names[n] ?? n}>
                {n}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {languages.map((l) => (
            <tr key={l}>
              <th title={names[l] ?? l}>{l}</th>
              {natives.map((n) => {
                const p = byKey.get(`${l}|${n}`)
                if (!p) return <td key={n} className="cards-pair-empty" />
                const share = p.total ? p.current / p.total : 0
                return (
                  <td key={n}>
                    <button
                      type="button"
                      className="cards-pair-cell"
                      style={{
                        background: `color-mix(in srgb, ${STATE_COLORS.current} ${Math.round(share * 100)}%, rgba(128, 138, 152, 0.18))`,
                        color: share > 0.55 ? '#fff' : undefined,
                      }}
                      title={`${names[l] ?? l} explained in ${names[n] ?? n}: ${fmt(p.current)} by the model, ${fmt(p.older)} by another, ${fmt(p.missing)} missing of ${fmt(p.total)}`}
                      onClick={() => onPick(l, n)}
                    >
                      {pct(p.current, p.total)}
                    </button>
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** The languages on one side of the pairs, most done first (by the model, then by another). */
function mostDone(pairs: CardPair[], side: (p: CardPair) => string): string[] {
  const acc = new Map<string, { key: string; current: number; older: number; missing: number }>()
  for (const p of pairs) {
    const row = acc.get(side(p)) ?? { key: side(p), current: 0, older: 0, missing: 0 }
    row.current += p.current
    row.older += p.older
    row.missing += p.missing
    acc.set(side(p), row)
  }
  return byProgress([...acc.values()]).map((r) => r.key)
}
