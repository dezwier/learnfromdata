import { ModelBadge } from '../../../shared/ModelSelect'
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
import { barsHeight, byProgress, errMessage, fmt, shortDate, PROMPT_SERIES, USER_COLORS } from './format'
import { chartPage, pairChartRows, rowFilters } from './packs'
import { BarsWithUsers, ChartPager, ChartPanel, PackPager, CountBars, Pager, SortHeader, StackedBars, StateChip } from './ui'

const CARD_STATES = ['current', 'older', 'missing'] as const
const PAIR_USERS = [{ key: 'users', label: 'Users', color: USER_COLORS.users }]
const LIMIT = 50

/** Cards: one per lemma and explanation language; the lemma breakdown lives here. */
export function CardsLevelView({ filters, onFilters, dims, ready }: LevelProps) {
  const [settings, setSettings] = useState(DEFAULT_SETTINGS)
  const [packSkip, setPackSkip] = useState(0)
  const [packSkipFor, setPackSkipFor] = useState(filters)
  if (packSkipFor !== filters) {
    setPackSkipFor(filters)
    setPackSkip(0)
  }
  const stats = useQuery({
    queryKey: ['admin', 'cards', 'cards', 'stats', filters, settings.generationModel, packSkip],
    queryFn: () => getLevelStats<CardStats>('cards', filters, settings.generationModel, packSkip),
    enabled: ready,
    placeholderData: keepPreviousData,
  })
  const [state, setState] = useState('')
  const sortBy = 'id'
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc')
  const [skip, setSkip] = useState(0)
  const [skipFor, setSkipFor] = useState(filters)
  const [chartSkip, setChartSkip] = useState(0)
  if (skipFor !== filters) {
    setSkipFor(filters)
    setSkip(0)
    setChartSkip(0)
  }
  const rows = useQuery({
    queryKey: ['admin', 'cards', 'cards', 'rows', filters, settings.generationModel, state, sortBy, sortDir, skip],
    queryFn: () =>
      getLevelRows<CardRow>('cards', filters, { sortBy, sortDir, skip, limit: LIMIT, state: state || undefined }, settings.generationModel),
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

  const allPairs = useMemo(
    () => pairChartRows(s?.pairs, s?.topic_pairs, names, !filters.userLanguages),
    [s, names, filters.userLanguages],
  )
  const page = useMemo(() => chartPage(allPairs, chartSkip), [allPairs, chartSkip])
  const pairsLeftOut = filters.userLanguages ? 0 : (s?.pairs_left_out ?? 0)
  const byPack = (s?.topic_pairs?.length ?? 0) > 0

  function onSort() {
    setSkip(0)
    setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
  }

  const rowCount = (r: StackRow) => Number(r.to_make ?? 0)

  const items = rows.data?.items ?? []
  const header = { sortBy, sortDir, onSort }
  return (
    <>
      <GeneratePanel
        jobType="vocab_breakdown"
        title="Generate breakdowns"
        what="breakdowns"
        candidates={s?.candidates}
        candidatesLoading={stats.isFetching}
        filters={filters}
        model={dims?.text_model}
        settings={settings}
        onSettings={setSettings}
      />
      <div className="cards-chart-grid">
        <ChartPanel
          title={byPack ? 'Breakdowns per language pair and pack' : 'Breakdowns per language pair'}
          note={[
            pairsLeftOut ? `${fmt(pairsLeftOut)} more pairs without users: pick a language to see them.` : '',
          ].filter(Boolean).join(' ') || undefined}
          height={barsHeight(page.shown.length || 1)}
          footer={<><ChartPager total={allPairs.length} skip={page.skip} onSkip={setChartSkip} /><PackPager stats={s} onSkip={(n) => { setPackSkip(n); setChartSkip(0) }} /></>}
        >
          <BarsWithUsers
            rows={page.shown}
            states={[...CARD_STATES]}
            model={model}
            users={PAIR_USERS}
            prompts={PROMPT_SERIES}
            loading={loading}
            error={err}
            empty={filters.userLanguages ? 'No user has a language pair under these filters.' : 'No card has a lemma in both languages under these filters.'}
            onPick={(row) => onFilters(rowFilters(filters, row))}
            rowAction={(row) => (
              <RowGenerateButton
                jobType="vocab_breakdown"
                filters={rowFilters(filters, row)}
                count={rowCount(row)}
                settings={settings}
                what={`breakdowns for ${row.name ?? row.key}`}
              />
            )}
          />
        </ChartPanel>
        <ChartPanel title="Breakdowns by explanation language" height={barsHeight(byNative.length || 1)}>
          <StackedBars rows={byNative} states={[...CARD_STATES]} model={model} loading={loading} error={err} />
        </ChartPanel>
        <ChartPanel title="Breakdowns by writer">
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
              <option value="current">For {model ?? 'default'} lemmas</option>
              <option value="older">Other lemma versions</option>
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
                  <td title={row.models.length ? 'Lemma version: ' + row.models.join(', ') : undefined}>
                    {row.writers?.length ? row.writers.map((writer) => <ModelBadge key={writer} model={writer} />)
                      : <StateChip state={row.state} model={model} />}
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
