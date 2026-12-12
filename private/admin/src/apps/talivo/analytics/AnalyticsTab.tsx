import { ChartStatus } from "../../../components/ChartStatus";
import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Bar, Line, Pie } from 'react-chartjs-2'
import { adminQueryKeys } from '../lib/adminQueryKeys'
import {
  cumulativeCounts,
  fillBuckets,
  formatISODate,
  LINE_CHART_DEFAULT_FROM,
} from '../../../lib/dateBuckets'
import { chartLanguageFeatureGroupColors, chartTheme } from '../../../lib/chartTheme'
import {
  getConceptsOverTime,
  getEntryKindDistribution,
  getLemmasByLanguage,
  type AnalyticsScope,
  type EntryKind,
} from '../lib/contracts/adminAnalyticsContract'
import { getConceptAdminDimensions } from '../lib/contracts/adminConceptContract'
import { ConceptsTable } from './ConceptsTable'
import { FilterSidebar } from '../../../components/FilterSidebar'
import { useMediaQuery } from '../../../lib/useMediaQuery'

const ENTRY_KIND_OPTIONS: { value: EntryKind; label: string }[] = [
  { value: 'word', label: 'Word' },
  { value: 'phrase', label: 'Phrase' },
  { value: 'sentence', label: 'Sentence' },
]

function errMessage(e: unknown): string {
  return e instanceof Error ? e.message : 'Failed to load'
}

function formatDistributionLabel(category: string): string {
  if (!category) return '—'
  return category.charAt(0).toUpperCase() + category.slice(1)
}

export function AnalyticsTab() {
  const defaultTo = useMemo(() => formatISODate(new Date()), [])
  const [from, setFrom] = useState(LINE_CHART_DEFAULT_FROM)
  const [to, setTo] = useState(defaultTo)
  const [scope, setScope] = useState<AnalyticsScope>('card')
  const [lineCumulative, setLineCumulative] = useState(true)
  const [entryKinds, setEntryKinds] = useState<EntryKind[]>(() =>
    ENTRY_KIND_OPTIONS.map((option) => option.value),
  )
  const [cefrLevels, setCefrLevels] = useState<string[]>([])
  const [wordTypes, setWordTypes] = useState<string[]>([])
  const [languages, setLanguages] = useState<string[]>([])
  const [userId, setUserId] = useState('')
  const [termContains, setTermContains] = useState('')
  const [descriptionContains, setDescriptionContains] = useState('')
  const sortedEntryKinds = useMemo(() => [...entryKinds].sort(), [entryKinds])
  const sortedEntryKindsKey = sortedEntryKinds.join(',')
  const hasSelectedEntryKinds = entryKinds.length > 0
  const isMobileChart = useMediaQuery('(max-width: 640px)')

  const lineQuery = useQuery({
    queryKey: adminQueryKeys.conceptsOverTime(from, to, scope, sortedEntryKindsKey),
    enabled: hasSelectedEntryKinds,
    queryFn: async () => {
      const data = await getConceptsOverTime({
        from,
        to,
        scope,
        entryKinds: sortedEntryKinds,
      })
      return fillBuckets(from, to, data.buckets)
    },
  })

  const pieQuery = useQuery({
    queryKey: adminQueryKeys.entryKindDistribution(from, to, scope, sortedEntryKindsKey),
    enabled: hasSelectedEntryKinds,
    queryFn: () =>
      getEntryKindDistribution({
        from,
        to,
        scope,
        entryKinds: sortedEntryKinds,
      }),
  })

  const barQuery = useQuery({
    queryKey: adminQueryKeys.lemmasByLanguage(scope),
    queryFn: async () => (await getLemmasByLanguage({ scope })).rows,
  })

  const conceptDimQuery = useQuery({
    queryKey: adminQueryKeys.conceptDimensions(),
    queryFn: getConceptAdminDimensions,
  })

  const langs = barQuery.data ?? []
  const lineLoading = lineQuery.isPending
  const barLoading = barQuery.isPending
  const pieLoading = pieQuery.isPending
  const lineErr = lineQuery.isError ? errMessage(lineQuery.error) : null
  const barErr = barQuery.isError ? errMessage(barQuery.error) : null
  const pieErr = pieQuery.isError ? errMessage(pieQuery.error) : null

  const lineData = useMemo(() => {
    const concepts = hasSelectedEntryKinds ? (lineQuery.data ?? []) : []
    const labels = concepts.map((b) => b.date)
    const daily = concepts.map((b) => b.count)
    const data = lineCumulative ? cumulativeCounts(daily) : daily
    const itemLabel = scope === 'card' ? 'Cards' : 'Lemmas'
    return {
      labels,
      datasets: [
        {
          label: lineCumulative ? `Cumulative ${itemLabel.toLowerCase()}` : `${itemLabel} per day`,
          data,
          borderColor: chartTheme.line.borderColor,
          backgroundColor: chartTheme.line.backgroundColor,
          tension: 0.15,
          fill: true,
        },
      ],
    }
  }, [hasSelectedEntryKinds, lineQuery.data, lineCumulative, scope])

  const barData = {
    labels: langs.map((r) => r.language_name || r.language_code),
    datasets: [
      {
        label: scope === 'card' ? 'Cards' : 'Lemmas',
        data: langs.map((r) => r.count),
        backgroundColor: chartTheme.barGreen,
      },
    ],
  }

  const pieData = useMemo(() => {
    const rows = pieQuery.data?.rows ?? []

    if (scope === 'card') {
      return {
        labels: rows.map((row) => formatDistributionLabel(row.entry_kind)),
        datasets: [
          {
            label: 'Cards',
            data: rows.map((row) => row.count),
            backgroundColor: rows.map(
              (_, index) =>
                chartLanguageFeatureGroupColors[index % chartLanguageFeatureGroupColors.length],
            ),
            borderColor: chartTheme.entryKindPie.border,
            borderWidth: 1,
          },
        ],
      }
    }

    const countByKind = new Map<string, number>()
    for (const row of rows) {
      countByKind.set(row.entry_kind, row.count)
    }

    return {
      labels: ENTRY_KIND_OPTIONS.map((option) => option.label),
      datasets: [
        {
          label: 'Lemmas',
          data: ENTRY_KIND_OPTIONS.map((option) => countByKind.get(option.value) ?? 0),
          backgroundColor: [
            chartTheme.entryKindPie.word,
            chartTheme.entryKindPie.phrase,
            chartTheme.entryKindPie.sentence,
          ],
          borderColor: chartTheme.entryKindPie.border,
          borderWidth: 1,
        },
      ],
    }
  }, [pieQuery.data, scope])

  function toggleEntryKind(kind: EntryKind, checked: boolean) {
    setEntryKinds((current) => {
      if (checked) {
        if (current.includes(kind)) return current
        return [...current, kind]
      }
      return current.filter((value) => value !== kind)
    })
  }

  return (
    <div className="analytics learn-layout">
      <FilterSidebar>
        <div className="learn-filters-stack">
          <div className="learn-filter-field">
            <span>Level</span>
            <div className="scope-toggle" role="group" aria-label="Analytics level">
              <button
                type="button"
                className={scope === 'card' ? 'scope-toggle-btn active' : 'scope-toggle-btn'}
                aria-pressed={scope === 'card'}
                onClick={() => setScope('card')}
              >
                Card
              </button>
              <button
                type="button"
                className={scope === 'lemma' ? 'scope-toggle-btn active' : 'scope-toggle-btn'}
                aria-pressed={scope === 'lemma'}
                onClick={() => setScope('lemma')}
              >
                Lemma
              </button>
            </div>
          </div>
          <div className="learn-filter-field">
            <span>From</span>
            <input type="date" value={from} onChange={(e) => setFrom(e.target.value)} />
          </div>
          <div className="learn-filter-field">
            <span>To</span>
            <input type="date" value={to} onChange={(e) => setTo(e.target.value)} />
          </div>
          <fieldset className="learn-filter-field entry-kind-filter-group">
            <legend>Entry type</legend>
            {ENTRY_KIND_OPTIONS.map((option) => (
              <label key={option.value} className="entry-kind-filter-option">
                <input
                  type="checkbox"
                  checked={entryKinds.includes(option.value)}
                  onChange={(e) => toggleEntryKind(option.value, e.target.checked)}
                />
                {option.label}
              </label>
            ))}
          </fieldset>
        </div>
      </FilterSidebar>

      <div className="learn-charts-main">
        <section className="panel">
          <div className="chart-panel-header">
            <div className="chart-panel-header-text">
              <h2>{scope === 'card' ? 'Cards over time' : 'Lemmas over time'}</h2>
              <p className="muted">
                New {scope === 'card' ? 'cards' : 'lemmas'} per day, or a running total.
              </p>
            </div>
            <button type="button" className="btn" onClick={() => void lineQuery.refetch()}>
              Refresh
            </button>
          </div>
          <div className="chart-panel-controls">
            <label>
              <input
                type="checkbox"
                checked={lineCumulative}
                onChange={(e) => setLineCumulative(e.target.checked)}
              />
              Cumulative
            </label>
          </div>
          <div className="chart-wrap">
            <ChartStatus empty={!hasSelectedEntryKinds ? "Select at least one entry type." : undefined} loading={lineLoading} error={lineErr}>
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
              <h2>{scope === 'card' ? 'Cards by language' : 'Lemmas by language'}</h2>
              <p className="muted">
                {scope === 'card'
                  ? 'Distinct card counts per language.'
                  : 'Lemma counts per language.'}
              </p>
            </div>
            <button type="button" className="btn" onClick={() => void barQuery.refetch()}>
              Refresh
            </button>
          </div>
          <div className="chart-wrap">
            <ChartStatus loading={barLoading} error={barErr}>
              <Bar
                data={barData}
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
              <h2>{scope === 'card' ? 'Word type distribution' : 'Entry kind distribution'}</h2>
              <p className="muted">
                {scope === 'card'
                  ? 'Share of cards by word type for the selected date range (blank word type counts as sentence).'
                  : 'Share of lemmas by entry kind for the selected date range.'}
              </p>
            </div>
            <button type="button" className="btn" onClick={() => void pieQuery.refetch()}>
              Refresh
            </button>
          </div>
          <div className="chart-wrap chart-wrap-half">
            <ChartStatus empty={!hasSelectedEntryKinds ? "Select at least one entry type." : undefined} loading={pieLoading} error={pieErr}>
              <Pie
                data={pieData}
                options={{
                  responsive: true,
                  maintainAspectRatio: false,
                  plugins: {
                    legend: {
                      position: isMobileChart ? 'bottom' : 'right',
                    },
                  },
                }}
              />
            </ChartStatus>
          </div>
        </section>

        <ConceptsTable
          from={from}
          to={to}
          entryKinds={entryKinds}
          cefrLevels={cefrLevels}
          wordTypes={wordTypes}
          languages={languages}
          userId={userId}
          termContains={termContains}
          descriptionContains={descriptionContains}
          dimCefrLevels={conceptDimQuery.data?.cefr_levels ?? []}
          dimWordTypes={conceptDimQuery.data?.word_types ?? []}
          dimTextModels={conceptDimQuery.data?.text_models ?? []}
          dimLanguages={langs.map((r) => ({
            language_code: r.language_code,
            language_name: r.language_name,
          }))}
          dimLoading={conceptDimQuery.isPending || barLoading}
          onCefrChange={setCefrLevels}
          onWordTypesChange={setWordTypes}
          onLanguagesChange={setLanguages}
          onUserIdChange={setUserId}
          onTermContainsChange={setTermContains}
          onDescriptionContainsChange={setDescriptionContains}
        />
      </div>
    </div>
  )
}
