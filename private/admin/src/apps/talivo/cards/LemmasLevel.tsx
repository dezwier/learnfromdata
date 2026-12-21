import { useState } from 'react'
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { getLevelRows, getLevelStats, type LemmaRow, type LemmaStats, type StackRow } from '../lib/contracts/adminCardsContract'
import type { LevelProps } from './CardsTab'
import { GeneratePanel, RowGenerateButton } from './GeneratePanel'
import { DEFAULT_SETTINGS } from './runs'
import { barsHeight, errMessage, shortDate, speakersShort, PROMPT_SERIES, USER_COLORS } from './format'
import { lemmaChartRows, rowFilters } from './packs'
import { BarsWithUsers, ChartPanel, CountBars, KpiRow, Pager, SortHeader, StateChip } from './ui'

const LEMMA_STATES = ['current', 'older', 'human', 'missing'] as const
const LIMIT = 50

/** Lemmas: one per concept and language, written by a text model or typed by hand. */
const USER_SERIES = [
  { key: 'users_native', label: 'Native speakers', color: USER_COLORS.native },
  { key: 'users_learning', label: 'Learners', color: USER_COLORS.learning },
]

export function LemmasLevel({ filters, onFilters, dims, ready }: LevelProps) {
  const [settings, setSettings] = useState(DEFAULT_SETTINGS)
  const stats = useQuery({
    queryKey: ['admin', 'cards', 'lemmas', 'stats', filters, settings.generationModel],
    queryFn: () => getLevelStats<LemmaStats>('lemmas', filters, settings.generationModel),
    enabled: ready,
    placeholderData: keepPreviousData,
  })
  const [sortBy, setSortBy] = useState('id')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc')
  const [skip, setSkip] = useState(0)
  const [skipFor, setSkipFor] = useState(filters)
  if (skipFor !== filters) {
    setSkipFor(filters)
    setSkip(0)
  }
  const rows = useQuery({
    queryKey: ['admin', 'cards', 'lemmas', 'rows', filters, settings.generationModel, sortBy, sortDir, skip],
    queryFn: () => getLevelRows<LemmaRow>('lemmas', filters, { sortBy, sortDir, skip, limit: LIMIT }, settings.generationModel),
    enabled: ready,
    placeholderData: keepPreviousData,
  })

  const s = stats.data
  const loading = !s
  const err = stats.isError ? errMessage(stats.error) : null
  const model = s?.text_model ?? dims?.text_model
  const slots = s ? s.total + s.states.missing : 0

  function onSort(column: string) {
    setSkip(0)
    if (column === sortBy) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
    else {
      setSortBy(column)
      setSortDir(column === 'updated_at' ? 'desc' : 'asc')
    }
  }

  const rowCount = (r: StackRow) => Number(r.to_make ?? 0)
  const chartRows = lemmaChartRows(s)
  const byPack = (s?.by_language_topic?.length ?? 0) > 0

  const items = rows.data?.items ?? []
  const header = { sortBy, sortDir, onSort }
  return (
    <>
      <KpiRow
        loading={loading}
        items={[
          { label: 'Lemmas', value: s?.total ?? 0 },
          { label: model ? `By ${model}` : 'Current model', value: s?.states.current ?? 0, total: slots, state: 'current' },
          { label: 'Other model only', value: s?.states.older ?? 0, total: slots, state: 'older' },
          { label: 'Typed by hand', value: s?.states.human ?? 0, total: slots, state: 'human' },
          { label: 'Missing', value: s?.states.missing ?? 0, total: slots, state: 'missing' },
        ]}
      />
      <GeneratePanel
        jobType="vocab_lemma"
        title="Generate lemmas"
        what={filters.promptStatus ? 'matching lemmas' : "lemmas (missing, another model's, typed by hand, or not the latest prompt)"}
        candidates={s?.candidates}
        candidatesLoading={stats.isFetching}
        filters={filters}
        model={dims?.text_model}
        settings={settings}
        onSettings={setSettings}
      />
      <div className="cards-chart-grid">
        <ChartPanel
          title={byPack ? 'Lemmas by language and pack, in the order the nightly job makes them' : 'Lemmas by language, in the order the nightly job makes them'}
          note={`${byPack ? 'A row per language and picked pack; a concept on two packs counts in both. ' : ''}Rows stand where their first lemma is in the nightly job's list: languages with users, the lower pack, missing before another model's, more users; rows it has nothing to make for come last. Prompt versions and the model filter do not move a row. Left: lemmas by model${byPack ? '' : ', each language with its rough number of speakers'}; middle: the prompt version of the versions by ${filters.model && filters.model !== 'missing' ? filters.model : model ?? 'the model'}; right: users who speak or learn it. Click a row to filter on it.${byPack ? '' : filters.topicIds.length === 1 ? '' : ' Pick several packs to see each on its own row.'}${filters.entryKinds.length ? ' Missing lemmas are not counted while an entry kind is picked.' : ''}`}
          height={barsHeight(chartRows.length || 1)}
        >
          <BarsWithUsers
            rows={chartRows}
            label={(r) => `${r.name ?? r.key}${byPack || r.speakers == null ? '' : ` · ${speakersShort(Number(r.speakers))}`}`}
            states={[...LEMMA_STATES]}
            model={model}
            users={USER_SERIES}
            prompts={PROMPT_SERIES}
            loading={loading}
            error={err}
            onPick={(row) => onFilters(rowFilters(filters, row))}
            rowAction={(row) => (
              <RowGenerateButton
                jobType="vocab_lemma"
                filters={rowFilters(filters, row)}
                count={rowCount(row)}
                settings={settings}
                what={`lemmas in ${row.name ?? row.key}`}
              />
            )}
          />
        </ChartPanel>
        <ChartPanel title="Lemmas by text model" note="A lemma counts once for each model that wrote a version of it.">
          <CountBars rows={s?.by_model ?? []} label="Lemmas" loading={loading} error={err} />
        </ChartPanel>
        <ChartPanel title="Lemmas by entry kind">
          <CountBars rows={s?.by_entry_kind ?? []} label="Lemmas" loading={loading} error={err} />
        </ChartPanel>
      </div>

      <section className="panel">
        <div className="chart-panel-header">
          <div className="chart-panel-header-text">
            <h2>Lemmas</h2>
          </div>
        </div>
        {rows.isError && <p className="error">{errMessage(rows.error)}</p>}
        <div className="table-wrap cards-table-wrap">
          <table className="data-table cards-table">
            <thead>
              <tr>
                <SortHeader label="ID" column="id" {...header} />
                <SortHeader label="Concept" column="term" {...header} />
                <SortHeader label="Lang" column="language" {...header} />
                <SortHeader label="Lemma" {...header} />
                <SortHeader label="Kind" {...header} />
                <SortHeader label="Model" {...header} />
                <SortHeader label="Audio" {...header} />
                <SortHeader label="Cards" {...header} />
                <SortHeader label="Updated" column="updated_at" {...header} />
              </tr>
            </thead>
            <tbody>
              {items.map((row) => (
                <tr key={row.id}>
                  <td>{row.id}</td>
                  <td>
                    {row.concept_term} <span className="muted">#{row.concept_id}</span>
                  </td>
                  <td>{row.language}</td>
                  <td title={row.description ?? undefined}>
                    <strong>{row.text ?? '—'}</strong>
                    {row.ipa && <span className="muted"> /{row.ipa}/</span>}
                  </td>
                  <td>{row.entry_kind}</td>
                  <td title={row.models.join(', ') || undefined}>
                    <StateChip state={row.state} model={model} />
                  </td>
                  <td>{row.has_audio ? 'Yes' : '—'}</td>
                  <td>{row.breakdown_count}</td>
                  <td>{shortDate(row.updated_at)}</td>
                </tr>
              ))}
              {rows.isPending && (
                <tr>
                  <td colSpan={9} className="muted">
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
