import { useState } from 'react'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { deleteConcept } from '../lib/contracts/adminConceptContract'
import {
  getLevelRows,
  getLevelStats,
  type ConceptRow,
  type ConceptStats,
} from '../lib/contracts/adminCardsContract'
import type { LevelProps } from './CardsTab'
import { ConceptEditModal } from './ConceptEditModal'
import { ConceptImageButton } from './ConceptImageButton'
import { GeneratePanel } from './GeneratePanel'
import { DEFAULT_SETTINGS } from './runs'
import { barsHeight, errMessage, shortDate } from './format'
import { ChartPanel, KpiRow, Pager, SortHeader, StackedBars, StateChip } from './ui'

const IMAGE_STATES = ['current', 'older', 'none'] as const
const LIMIT = 50

export function ConceptsLevel({ filters, dims, ready }: LevelProps) {
  const queryClient = useQueryClient()
  const [settings, setSettings] = useState(DEFAULT_SETTINGS)
  const stats = useQuery({
    queryKey: ['admin', 'cards', 'concepts', 'stats', filters, settings.generationModel],
    queryFn: () => getLevelStats<ConceptStats>('concepts', filters, settings.generationModel),
    enabled: ready,
    placeholderData: keepPreviousData,
  })
  const [sortBy, setSortBy] = useState('pack')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc')
  const [skip, setSkip] = useState(0)
  const [skipFor, setSkipFor] = useState(filters)
  if (skipFor !== filters) {
    setSkipFor(filters)
    setSkip(0)
  }
  const rows = useQuery({
    queryKey: ['admin', 'cards', 'concepts', 'rows', filters, settings.generationModel, sortBy, sortDir, skip],
    queryFn: () => getLevelRows<ConceptRow>('concepts', filters, { sortBy, sortDir, skip, limit: LIMIT }, settings.generationModel),
    enabled: ready,
    placeholderData: keepPreviousData,
  })
  const [editRow, setEditRow] = useState<ConceptRow | null>(null)
  const [message, setMessage] = useState<string | null>(null)
  const refresh = () => queryClient.invalidateQueries({ queryKey: ['admin', 'cards'] })
  const remove = useMutation({
    mutationFn: (id: number) => deleteConcept(id),
    onSuccess: refresh,
    onError: (e) => setMessage(errMessage(e)),
  })

  const s = stats.data
  const loading = !s
  const err = stats.isError ? errMessage(stats.error) : null
  const model = s?.image_model ?? dims?.image_model

  function onSort(column: string) {
    setSkip(0)
    if (column === sortBy) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
    else {
      setSortBy(column)
      setSortDir(column === 'created_at' || column === 'lemma_count' ? 'desc' : 'asc')
    }
  }

  const items = rows.data?.items ?? []
  const header = { sortBy, sortDir, onSort }
  return (
    <>
      <KpiRow
        loading={loading}
        items={[
          { label: 'Concepts', value: s?.total ?? 0 },
          { label: 'Current image', value: s?.image.current ?? 0, total: s?.total, state: 'current' },
          { label: 'Older image only', value: s?.image.older ?? 0, total: s?.total, state: 'older' },
          { label: 'No image', value: s?.image.none ?? 0, total: s?.total, state: 'none' },
        ]}
      />
      <GeneratePanel
        jobType="vocab_image"
        title="Generate images"
        what="concept images"
        candidates={s?.candidates}
        candidatesLoading={stats.isFetching}
        filters={filters}
        model={model}
        settings={settings}
        onSettings={setSettings}
      />
      <div className="cards-chart-grid">
        <ChartPanel title="Images by topic" note="Largest 20 topics under the filters, in level order." height={barsHeight(s?.by_topic.length ?? 1)}>
          <StackedBars rows={s?.by_topic ?? []} states={[...IMAGE_STATES]} model={model} loading={loading} error={err} />
        </ChartPanel>
        <ChartPanel title="Images by CEFR level" height={barsHeight(s?.by_cefr.length ?? 1)}>
          <StackedBars rows={s?.by_cefr ?? []} states={[...IMAGE_STATES]} model={model} loading={loading} error={err} />
        </ChartPanel>
        <ChartPanel title="Images by word type" height={barsHeight(s?.by_word_type.length ?? 1)}>
          <StackedBars rows={s?.by_word_type ?? []} states={[...IMAGE_STATES]} model={model} loading={loading} error={err} />
        </ChartPanel>
      </div>

      <section className="panel">
        <div className="chart-panel-header">
          <div className="chart-panel-header-text">
            <h2>Concepts</h2>
            <p className="muted"># is the concept's number in its pack. Hover Image to preview, regenerate or upload one.</p>
          </div>
        </div>
        {message && <p className="muted">{message}</p>}
        {rows.isError && <p className="error">{errMessage(rows.error)}</p>}
        <div className="table-wrap cards-table-wrap concepts-table-wrap">
          <table className="data-table cards-table concepts-table">
            <colgroup>
              <col className="concepts-col-pack" />
              <col className="concepts-col-id" />
              <col />
              <col className="concepts-col-cefr" />
              <col className="concepts-col-type" />
              <col className="concepts-col-topics" />
              <col className="concepts-col-image" />
              <col className="concepts-col-lemmas" />
              <col className="concepts-col-created" />
              <col className="concepts-col-actions" />
            </colgroup>
            <thead>
              <tr>
                <SortHeader label="#" column="pack" {...header} />
                <SortHeader label="ID" column="id" {...header} />
                <SortHeader label="Term" column="term" {...header} />
                <SortHeader label="CEFR" column="cefr" {...header} />
                <SortHeader label="Type" column="word_type" {...header} />
                <SortHeader label="Topics" {...header} />
                <SortHeader label="Image" {...header} />
                <SortHeader label="Lemmas" column="lemma_count" {...header} />
                <SortHeader label="Created" column="created_at" {...header} />
                <th aria-label="Actions" />
              </tr>
            </thead>
            <tbody>
              {items.map((row) => (
                <tr key={row.id}>
                  <td title="Number in its pack">{row.pack_position ?? '—'}</td>
                  <td>{row.id}</td>
                  <td title={row.description ?? undefined}>
                    <strong>{row.term}</strong>
                    {row.description && <span className="muted concepts-description">{row.description}</span>}
                  </td>
                  <td>{row.cefr ?? '—'}</td>
                  <td>{row.word_type ?? '—'}</td>
                  <td className="concepts-topics" title={row.topics.map((t) => t.name).join(', ') || undefined}>
                    {row.topics.map((t) => t.name).join(', ') || '—'}
                  </td>
                  <td title={row.image_models.join(', ') || undefined}>
                    <StateChip state={row.image_state} />
                  </td>
                  <td title={row.lemma_languages.join(', ')}>{row.lemma_count}</td>
                  <td>{shortDate(row.created_at)}</td>
                  <td className="concepts-actions-cell">
                    <button type="button" className="btn-sm" onClick={() => setEditRow(row)}>
                      Edit
                    </button>
                    <ConceptImageButton conceptId={row.id} imageUrl={row.image_url} onImageUpdated={() => void refresh()} />
                    <button
                      type="button"
                      className="btn-sm btn-danger"
                      disabled={remove.isPending && remove.variables === row.id}
                      onClick={() => {
                        if (window.confirm(`Delete concept #${row.id} "${row.term}"?\n\nThis removes the concept, its lemmas and all user progress on them.`)) {
                          remove.mutate(row.id)
                        }
                      }}
                    >
                      Delete
                    </button>
                  </td>
                </tr>
              ))}
              {rows.isPending && (
                <tr>
                  <td colSpan={10} className="muted">
                    Loading…
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <Pager skip={skip} limit={LIMIT} total={rows.data?.total ?? 0} shown={items.length} onSkip={setSkip} />
      </section>

      {editRow && (
        <ConceptEditModal
          row={editRow}
          onClose={() => setEditRow(null)}
          onSaved={(msg) => {
            setMessage(msg)
            void refresh()
          }}
        />
      )}
    </>
  )
}
