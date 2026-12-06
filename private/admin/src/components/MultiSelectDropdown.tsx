import { useEffect, useRef, useState } from 'react'

export type MultiSelectOption = { value: string; label: string }

type Props = {
  title: string
  options: MultiSelectOption[]
  selected: string[]
  onChange: (next: string[]) => void
  disabled?: boolean
  loading?: boolean
  emptyText?: string
  /** Summary when nothing selected (means “all” in analytics filters). */
  allSummary?: string
}

export function MultiSelectDropdown({
  title,
  options,
  selected,
  onChange,
  disabled,
  loading,
  emptyText = 'None',
  allSummary = 'All',
}: Props) {
  const [open, setOpen] = useState(false)
  const rootRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    function onDocMouseDown(e: MouseEvent) {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onDocMouseDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDocMouseDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const busy = disabled || loading
  const noOptions = !loading && options.length === 0

  function toggleValue(v: string) {
    if (selected.includes(v)) {
      onChange(selected.filter((x) => x !== v))
    } else {
      onChange([...selected, v])
    }
  }

  const selectedLabels = options.filter((o) => selected.includes(o.value)).map((o) => o.label)
  const allSelected =
    options.length > 0 &&
    selected.length === options.length &&
    options.every((o) => selected.includes(o.value))

  let summary: string
  if (loading) {
    summary = 'Loading…'
  } else if (noOptions) {
    summary = emptyText
  } else if (allSelected || selected.length === 0) {
    summary = allSummary
  } else if (selected.length <= 2) {
    summary = selectedLabels.join(', ')
  } else {
    summary = `${selected.length} selected`
  }

  return (
    <div className="learn-filter-select-label multi-select-dd" ref={rootRef}>
      <span className="learn-filter-select-title">{title}</span>
      <button
        type="button"
        className="multi-select-dd-trigger"
        disabled={busy || noOptions}
        aria-expanded={open}
        aria-haspopup="listbox"
        onClick={() => !busy && !noOptions && setOpen((o) => !o)}
      >
        <span className="multi-select-dd-summary">{summary}</span>
        <span className="multi-select-dd-caret" aria-hidden />
      </button>
      {open && !noOptions && !loading && (
        <div className="multi-select-dd-panel" role="listbox">
          {options.map((o) => (
            <label key={o.value} className="multi-select-dd-option">
              <input
                type="checkbox"
                checked={selected.includes(o.value)}
                onChange={() => toggleValue(o.value)}
              />
              <span className="multi-select-dd-option-text">{o.label}</span>
            </label>
          ))}
        </div>
      )}
    </div>
  )
}
