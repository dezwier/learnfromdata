import { useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { adminQueryKeys } from '../lib/adminQueryKeys'
import {
  deleteConcept,
  getConceptAdminTopics,
  listConceptsAdmin,
  regenerateConceptImageAdmin,
  uploadConceptImageAdmin,
  type ConceptAdminLemmaSummary,
  type ConceptAdminListItem,
  type ConceptSortColumn,
  type ConceptSortDir,
} from '../lib/contracts/adminConceptContract'
import type { EntryKind } from '../lib/contracts/adminAnalyticsContract'
import { assetUrl } from '../../../lib/config'
import { MultiSelectDropdown } from '../../../components/MultiSelectDropdown'
import { ConceptEditModal } from './ConceptEditModal'
import { ConceptCronPanel } from './ConceptCronPanel'

const HAS_IMAGE_OPTIONS = [
  { value: '1', label: 'Has image' },
  { value: '0', label: 'No image' },
] as const

const TOPIC_VISIBILITY_OPTIONS = [
  { value: 'public', label: 'Public' },
  { value: 'private', label: 'Private' },
] as const

const SORT_COLUMNS: { key: ConceptSortColumn; label: string }[] = [
  { key: 'id', label: 'ID' },
  { key: 'cefr', label: 'CEFR' },
  { key: 'word_type', label: 'Word type' },
  { key: 'term', label: 'Term' },
  { key: 'description', label: 'Description' },
  { key: 'example_sentence', label: 'Example' },
  { key: 'attribution', label: 'Attribution' },
  { key: 'user_id', label: 'User' },
  { key: 'created_at', label: 'Created' },
  { key: 'lemma_count', label: 'Lemmas' },
]

function errMessage(e: unknown): string {
  return e instanceof Error ? e.message : 'Failed to load'
}

function formatDt(value: string | null): string {
  if (!value) return '—'
  return value.slice(0, 19).replace('T', ' ')
}

function cellText(value: string | number | null | undefined, maxLen = 80): string {
  if (value == null || value === '') return '—'
  const s = String(value)
  return s.length > maxLen ? `${s.slice(0, maxLen)}…` : s
}

function renderConceptCell(row: ConceptAdminListItem, column: ConceptSortColumn): string {
  switch (column) {
    case 'id':
      return String(row.id)
    case 'user_id':
      return row.user_id != null ? String(row.user_id) : '—'
    case 'term':
      return cellText(row.term, 48)
    case 'description':
      return cellText(row.description, 48)
    case 'cefr':
      return row.cefr ?? '—'
    case 'example_sentence':
      return cellText(row.example_sentence, 40)
    case 'word_type':
      return row.word_type ?? '—'
    case 'attribution':
      return cellText(row.attribution, 40)
    case 'created_at':
      return formatDt(row.created_at)
    case 'lemma_count':
      return String(row.lemma_count)
    default:
      return '—'
  }
}

function cellTitle(row: ConceptAdminListItem, column: ConceptSortColumn): string | undefined {
  switch (column) {
    case 'term':
      return row.term
    case 'description':
      return row.description ?? undefined
    case 'example_sentence':
      return row.example_sentence ?? undefined
    case 'attribution':
      return row.attribution ?? undefined
    default:
      return undefined
  }
}

type ConceptsTableProps = {
  from: string
  to: string
  entryKinds: EntryKind[]
  cefrLevels: string[]
  wordTypes: string[]
  languages: string[]
  userId: string
  termContains: string
  descriptionContains: string
  dimCefrLevels: string[]
  dimWordTypes: string[]
  dimTextModels?: string[]
  dimLanguages: { language_code: string; language_name: string }[]
  dimLoading: boolean
  onCefrChange: (values: string[]) => void
  onWordTypesChange: (values: string[]) => void
  onLanguagesChange: (values: string[]) => void
  onUserIdChange: (value: string) => void
  onTermContainsChange: (value: string) => void
  onDescriptionContainsChange: (value: string) => void
}

function computeLemmaPopoverPos(btn: HTMLButtonElement, lemmaCount: number) {
  const rect = btn.getBoundingClientRect()
  const width = 300
  let left = rect.right - width
  left = Math.max(8, Math.min(left, window.innerWidth - width - 8))
  const rowHeight = 26
  const height = Math.max(lemmaCount, 1) * rowHeight + 20
  let top = rect.bottom + 6
  if (top + height > window.innerHeight - 8) {
    top = Math.max(8, rect.top - height - 6)
  }
  return { top, left }
}

function appendQueryParam(url: string, key: string, value: string | number): string {
  const sep = url.includes('?') ? '&' : '?'
  return `${url}${sep}${key}=${value}`
}

function previewImageSrc(imageUrl: string | null, cacheBust: number): string | null {
  if (imageUrl == null || imageUrl === '') return null
  const base =
    imageUrl.startsWith('blob:') || imageUrl.startsWith('http://') || imageUrl.startsWith('https://')
      ? imageUrl
      : assetUrl(imageUrl)
  return cacheBust > 0 ? appendQueryParam(base, 't', cacheBust) : base
}

function ConceptImagePreviewButton({
  conceptId,
  imageUrl: initialImageUrl,
  onImageUpdated,
}: {
  conceptId: number
  imageUrl: string | null
  onImageUpdated: () => void
}) {
  const btnRef = useRef<HTMLButtonElement>(null)
  const popoverRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const hideTimerRef = useRef<number | null>(null)
  const hideSuppressedRef = useRef(false)
  const [open, setOpen] = useState(false)
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null)
  const [imageUrl, setImageUrl] = useState(initialImageUrl)
  const [cacheBust, setCacheBust] = useState(0)
  const [regenerating, setRegenerating] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [actionErr, setActionErr] = useState<string | null>(null)
  const imageBusy = regenerating || uploading

  useEffect(() => {
    setImageUrl(initialImageUrl)
  }, [initialImageUrl, conceptId])

  function clearHideTimer() {
    if (hideTimerRef.current != null) {
      window.clearTimeout(hideTimerRef.current)
      hideTimerRef.current = null
    }
  }

  function scheduleHide() {
    if (hideSuppressedRef.current || uploading || regenerating) return
    clearHideTimer()
    hideTimerRef.current = window.setTimeout(() => {
      if (hideSuppressedRef.current || uploading || regenerating) return
      setOpen(false)
      setPos(null)
    }, 120)
  }

  function showPreview() {
    if (!btnRef.current) return
    clearHideTimer()
    const rect = btnRef.current.getBoundingClientRect()
    const width = 240
    const height = 300
    let left = rect.right - width
    left = Math.max(8, Math.min(left, window.innerWidth - width - 8))
    let top = rect.bottom + 6
    if (top + height > window.innerHeight - 8) {
      top = Math.max(8, rect.top - height - 6)
    }
    setPos({ top, left })
    setOpen(true)
  }

  async function onRegenerate() {
    setRegenerating(true)
    setActionErr(null)
    try {
      const result = await regenerateConceptImageAdmin(conceptId)
      setImageUrl(result.image_url)
      setCacheBust(Date.now())
      onImageUpdated()
    } catch (e: unknown) {
      setActionErr(e instanceof Error ? e.message : 'Regenerate failed')
    } finally {
      setRegenerating(false)
    }
  }

  function openFilePicker() {
    clearHideTimer()
    hideSuppressedRef.current = true
    fileInputRef.current?.click()
  }

  async function onUploadSelected(file: File | undefined) {
    if (!file) {
      hideSuppressedRef.current = false
      return
    }
    if (imageBusy) {
      hideSuppressedRef.current = false
      return
    }
    setUploading(true)
    setActionErr(null)
    clearHideTimer()
    setOpen(true)
    try {
      const blob = await uploadConceptImageAdmin(conceptId, file)
      const localPreview = URL.createObjectURL(blob)
      setImageUrl(localPreview)
      setCacheBust(Date.now())
      onImageUpdated()
    } catch (e: unknown) {
      setActionErr(e instanceof Error ? e.message : 'Upload failed')
    } finally {
      setUploading(false)
      hideSuppressedRef.current = false
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  useEffect(() => {
    function onWindowFocus() {
      if (hideSuppressedRef.current && !uploading && !regenerating) {
        hideSuppressedRef.current = false
      }
    }
    window.addEventListener('focus', onWindowFocus)
    return () => window.removeEventListener('focus', onWindowFocus)
  }, [uploading, regenerating])

  useEffect(() => () => clearHideTimer(), [])

  const previewSrc = previewImageSrc(imageUrl, cacheBust)

  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp,image/*"
        className="concept-image-upload-input"
        onChange={(e) => void onUploadSelected(e.target.files?.[0])}
      />
      <button
        ref={btnRef}
        type="button"
        className="btn-sm"
        title="Hover to preview image"
        onMouseEnter={showPreview}
        onMouseLeave={scheduleHide}
        onFocus={showPreview}
        onBlur={scheduleHide}
      >
        Image
      </button>
      {open && pos &&
        createPortal(
          <div
            ref={popoverRef}
            className="concept-image-preview"
            style={{ top: pos.top, left: pos.left }}
            onMouseEnter={clearHideTimer}
            onMouseLeave={scheduleHide}
          >
            {previewSrc ? (
              <img src={previewSrc} alt="" />
            ) : (
              <p className="concept-image-preview-empty muted">No image</p>
            )}
            <div className="concept-image-preview-actions">
              <button
                type="button"
                className="btn-sm"
                disabled={imageBusy}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void onRegenerate()}
              >
                {regenerating ? 'Regenerating…' : 'Regenerate'}
              </button>
              <button
                type="button"
                className="btn-sm"
                disabled={imageBusy}
                onMouseDown={(e) => e.preventDefault()}
                onClick={openFilePicker}
              >
                {uploading ? 'Uploading…' : 'Upload'}
              </button>
            </div>
            {actionErr && <p className="error concept-image-regen-err">{actionErr}</p>}
          </div>,
          document.body,
        )}
    </>
  )
}

function LemmasPopoverButton({ lemmas }: { lemmas: ConceptAdminLemmaSummary[] }) {
  const [open, setOpen] = useState(false)
  const btnRef = useRef<HTMLButtonElement>(null)
  const popoverRef = useRef<HTMLDivElement>(null)
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null)

  function toggleOpen() {
    if (open) {
      setOpen(false)
      setPos(null)
      return
    }
    if (btnRef.current) {
      setPos(computeLemmaPopoverPos(btnRef.current, lemmas.length))
    }
    setOpen(true)
  }

  useEffect(() => {
    if (!open) return
    function onDocClick(e: MouseEvent) {
      const target = e.target as Node
      if (btnRef.current?.contains(target) || popoverRef.current?.contains(target)) return
      setOpen(false)
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onDocClick)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDocClick)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        className="btn-sm"
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={toggleOpen}
      >
        Lemmas
      </button>
      {open &&
        pos &&
        createPortal(
          <div
            ref={popoverRef}
            className="lemma-popover"
            role="dialog"
            aria-label="Lemmas by language"
            style={{ top: pos.top, left: pos.left }}
          >
            {lemmas.length === 0 ? (
              <p className="lemma-popover-empty muted">No lemmas</p>
            ) : (
              <ul className="lemma-popover-list">
                {lemmas.map((lemma) => (
                  <li key={lemma.language_code}>
                    <strong>{lemma.language_code}</strong> ({lemma.language_name}):{' '}
                    {lemma.text?.trim() || '—'}
                    {lemma.entry_kind ? (
                      <span className="lemma-popover-kind"> [{lemma.entry_kind}]</span>
                    ) : null}
                  </li>
                ))}
              </ul>
            )}
          </div>,
          document.body,
        )}
    </>
  )
}

export function ConceptsTable({
  from,
  to,
  entryKinds,
  cefrLevels,
  wordTypes,
  languages,
  userId,
  termContains,
  descriptionContains,
  dimCefrLevels,
  dimWordTypes,
  dimTextModels = [],
  dimLanguages,
  dimLoading,
  onCefrChange,
  onWordTypesChange,
  onLanguagesChange,
  onUserIdChange,
  onTermContainsChange,
  onDescriptionContainsChange,
}: ConceptsTableProps) {
  const queryClient = useQueryClient()
  const [skip, setSkip] = useState(0)
  const limit = 50
  const [sortBy, setSortBy] = useState<ConceptSortColumn>('created_at')
  const [sortDir, setSortDir] = useState<ConceptSortDir>('desc')
  const [deleteErr, setDeleteErr] = useState<string | null>(null)
  const [deletingId, setDeletingId] = useState<number | null>(null)
  const [editRow, setEditRow] = useState<ConceptAdminListItem | null>(null)
  const [saveMsg, setSaveMsg] = useState<string | null>(null)
  const [topicIds, setTopicIds] = useState<string[]>([])
  const [hasImage, setHasImage] = useState<string[]>([])
  const [topicVisibility, setTopicVisibility] = useState<string[]>([])
  const [lemmaModels, setLemmaModels] = useState<string[]>([])
  const lemmaModelsKey = useMemo(() => [...lemmaModels].sort().join(','), [lemmaModels])
  const lemmaModelOptions = useMemo(
    () =>
      dimTextModels.flatMap((m) => [
        { value: `has:${m}`, label: `Has ${m}` },
        { value: `lacks:${m}`, label: `Lacks ${m}` },
      ]),
    [dimTextModels],
  )

  const topicsQuery = useQuery({
    queryKey: adminQueryKeys.conceptTopics(),
    queryFn: async () => (await getConceptAdminTopics()).items,
  })

  const cefrKey = useMemo(() => [...cefrLevels].sort().join(','), [cefrLevels])
  const wordTypesKey = useMemo(() => [...wordTypes].sort().join(','), [wordTypes])
  const langsKey = useMemo(() => [...languages].sort().join(','), [languages])
  const topicsKey = useMemo(
    () =>
      [...topicIds]
        .map((id) => Number(id))
        .filter((id) => Number.isFinite(id))
        .sort((a, b) => a - b)
        .join(','),
    [topicIds],
  )
  const hasImageKey = useMemo(() => [...hasImage].sort().join(','), [hasImage])
  const topicVisibilityKey = useMemo(
    () => [...topicVisibility].sort().join(','),
    [topicVisibility],
  )
  const userIdTrim = userId.trim()
  const termTrim = termContains.trim()
  const descriptionTrim = descriptionContains.trim()

  const listQuery = useQuery({
    queryKey: adminQueryKeys.conceptList(
      from,
      to,
      skip,
      limit,
      '',
      cefrKey,
      wordTypesKey,
      langsKey,
      userIdTrim,
      termTrim,
      descriptionTrim,
      topicsKey,
      hasImageKey,
      topicVisibilityKey,
      sortBy,
      sortDir,
      lemmaModelsKey,
    ),
    queryFn: () =>
      listConceptsAdmin({
        from,
        to,
        // Keep concept totals independent of lemma existence.
        entryKinds: [],
        cefrLevels,
        wordTypes,
        languages,
        userId,
        termContains,
        descriptionContains,
        topicIds: topicIds.map((id) => Number(id)).filter((id) => Number.isFinite(id)),
        hasImage: hasImage.map((v) => Number(v)).filter((v) => v === 0 || v === 1),
        topicVisibility: topicVisibility.filter((v) => v === 'public' || v === 'private'),
        lemmaModels,
        sortBy,
        sortDir,
        skip,
        limit,
      }),
    placeholderData: keepPreviousData,
  })

  const topicOptions = useMemo(
    () =>
      (topicsQuery.data ?? []).map((topic) => ({
        value: String(topic.id),
        label: `${topic.icon?.trim() || '📁'} ${topic.name}`,
      })),
    [topicsQuery.data],
  )

  const deleteMutation = useMutation({
    mutationFn: (conceptId: number) => deleteConcept(conceptId),
    onSuccess: async () => {
      setDeleteErr(null)
      await queryClient.invalidateQueries({ queryKey: ['admin', 'concepts'] })
      await queryClient.invalidateQueries({ queryKey: ['admin', 'analytics'] })
    },
    onError: (e: unknown) => {
      setDeleteErr(errMessage(e))
    },
    onSettled: () => {
      setDeletingId(null)
    },
  })

  const items = listQuery.data?.items ?? []
  const total = listQuery.data?.total ?? 0
  const initialLoading = listQuery.isPending && items.length === 0
  const listErr = listQuery.isError ? errMessage(listQuery.error) : null
  const displayErr = listErr ?? deleteErr
  const displayMsg = saveMsg

  function toggleSort(column: ConceptSortColumn) {
    setSkip(0)
    if (sortBy === column) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
    } else {
      setSortBy(column)
      setSortDir(column === 'term' || column === 'id' ? 'asc' : 'desc')
    }
  }

  function sortIndicator(column: ConceptSortColumn): string {
    if (sortBy !== column) return ''
    return sortDir === 'asc' ? ' ▲' : ' ▼'
  }

  async function onDeleteRow(row: ConceptAdminListItem) {
    const ok = window.confirm(
      `Delete concept #${row.id} "${row.term}"?\n\nThis permanently removes the concept, its lemmas, and all user progress on those lemmas (same as Delete concept in the app).`,
    )
    if (!ok) return
    setDeleteErr(null)
    setDeletingId(row.id)
    deleteMutation.mutate(row.id)
  }

  return (
    <section className="panel concepts-table-panel">
      <div className="chart-panel-header">
        <div className="chart-panel-header-text">
          <h2>Concepts</h2>
          <p className="muted">
            All concept columns for cards created in the selected date range. Click a column header
            to sort.
          </p>
        </div>
        <button type="button" className="btn" onClick={() => void listQuery.refetch()}>
          Refresh
        </button>
      </div>

      <div className="concepts-table-filters">
        <label className="learn-filter-field">
          <span>Term</span>
          <input
            type="search"
            className="learn-filter-input"
            placeholder="Concept term…"
            value={termContains}
            onChange={(e) => {
              setSkip(0)
              onTermContainsChange(e.target.value)
            }}
          />
        </label>
        <label className="learn-filter-field">
          <span>Description</span>
          <input
            type="search"
            className="learn-filter-input"
            placeholder="Concept description…"
            value={descriptionContains}
            onChange={(e) => {
              setSkip(0)
              onDescriptionContainsChange(e.target.value)
            }}
          />
        </label>
        <label className="learn-filter-field">
          <span>User ID</span>
          <input
            type="text"
            inputMode="numeric"
            className="learn-filter-input"
            placeholder="Owner user_id"
            value={userId}
            onChange={(e) => {
              setSkip(0)
              onUserIdChange(e.target.value)
            }}
          />
        </label>
        <MultiSelectDropdown
          title="CEFR"
          loading={dimLoading}
          emptyText="No levels"
          allSummary="All CEFR"
          options={dimCefrLevels.map((level) => ({ value: level, label: level }))}
          selected={cefrLevels}
          onChange={(v) => {
            setSkip(0)
            onCefrChange(v)
          }}
        />
        <MultiSelectDropdown
          title="Word type"
          loading={dimLoading}
          emptyText="No types"
          allSummary="All types"
          options={dimWordTypes.map((wt) => ({ value: wt, label: wt }))}
          selected={wordTypes}
          onChange={(v) => {
            setSkip(0)
            onWordTypesChange(v)
          }}
        />
        <MultiSelectDropdown
          title="Lemma language"
          loading={dimLoading}
          emptyText="No languages"
          allSummary="All languages"
          options={dimLanguages.map((lang) => ({
            value: lang.language_code,
            label: `${lang.language_name} (${lang.language_code})`,
          }))}
          selected={languages}
          onChange={(v) => {
            setSkip(0)
            onLanguagesChange(v)
          }}
        />
        <MultiSelectDropdown
          title="Topic"
          loading={topicsQuery.isPending}
          emptyText="No topics"
          allSummary="All topics"
          options={topicOptions}
          selected={topicIds}
          onChange={(v) => {
            setSkip(0)
            setTopicIds(v)
          }}
        />
        <MultiSelectDropdown
          title="Image"
          emptyText="No options"
          allSummary="All images"
          options={[...HAS_IMAGE_OPTIONS]}
          selected={hasImage}
          onChange={(v) => {
            setSkip(0)
            setHasImage(v)
          }}
        />
        <MultiSelectDropdown
          title="Topic visibility"
          emptyText="No options"
          allSummary="All visibilities"
          options={[...TOPIC_VISIBILITY_OPTIONS]}
          selected={topicVisibility}
          onChange={(v) => {
            setSkip(0)
            setTopicVisibility(v)
          }}
        />
        <MultiSelectDropdown
          title="Lemma model"
          emptyText="No models"
          allSummary="Any model"
          options={lemmaModelOptions}
          selected={lemmaModels}
          onChange={(v) => {
            setSkip(0)
            setLemmaModels(v)
          }}
        />
      </div>

      {displayErr && <p className="error">{displayErr}</p>}
      {displayMsg && <p className="muted">{displayMsg}</p>}
      {initialLoading ? (
        <p className="muted">Loading…</p>
      ) : (
        <>
          <p className="muted">
            Showing {items.length} of {total}
          </p>
          <div className="table-wrap concepts-table-wrap">
            <table className="data-table concepts-data-table">
              <thead>
                <tr>
                  {SORT_COLUMNS.map((col) => (
                    <th key={col.key} className={`col-${col.key}`}>
                      <button
                        type="button"
                        className="th-sort-btn"
                        onClick={() => toggleSort(col.key)}
                      >
                        {col.label}
                        {sortIndicator(col.key)}
                      </button>
                    </th>
                  ))}
                  <th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {items.map((row) => (
                  <tr key={row.id}>
                    {SORT_COLUMNS.map((col) => (
                      <td
                        key={col.key}
                        className={`col-${col.key}`}
                        title={cellTitle(row, col.key)}
                      >
                        {renderConceptCell(row, col.key)}
                      </td>
                    ))}
                    <td className="concepts-actions-cell">
                      <button
                        type="button"
                        className="btn-sm"
                        onClick={() => {
                          setSaveMsg(null)
                          setEditRow(row)
                        }}
                      >
                        Edit
                      </button>
                      <LemmasPopoverButton lemmas={row.lemmas ?? []} />
                      <ConceptImagePreviewButton
                        conceptId={row.id}
                        imageUrl={row.image_url}
                        onImageUpdated={() => {
                          void queryClient.invalidateQueries({ queryKey: ['admin', 'concepts'] })
                        }}
                      />
                      <button
                        type="button"
                        className="btn-sm btn-danger"
                        disabled={deletingId === row.id}
                        onClick={() => void onDeleteRow(row)}
                      >
                        {deletingId === row.id ? 'Deleting…' : 'Delete'}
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
          <ConceptCronPanel
            filters={{
              from,
              to,
              entryKinds,
              cefrLevels,
              wordTypes,
              languages,
              userId,
              termContains,
              descriptionContains,
              topicIds: topicIds.map((id) => Number(id)).filter((id) => Number.isFinite(id)),
              hasImage: hasImage.map((v) => Number(v)).filter((v) => v === 0 || v === 1),
              topicVisibility: topicVisibility.filter((v) => v === 'public' || v === 'private'),
            }}
            dimLanguages={dimLanguages}
            dimLoading={dimLoading}
          />
        </>
      )}

      {editRow && (
        <ConceptEditModal
          row={editRow}
          onClose={() => setEditRow(null)}
          onSaved={(message) => {
            setSaveMsg(message)
            void queryClient.invalidateQueries({ queryKey: ['admin', 'concepts'] })
            void queryClient.invalidateQueries({ queryKey: ['admin', 'analytics'] })
          }}
        />
      )}
    </section>
  )
}
