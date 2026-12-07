import type { ComponentType } from 'react'

/** One setting as lfd-admin's GET config gives it (learnfromdata shared/config/SPEC.md). */
export type ConfigItem = {
  key: string
  label: string
  description: string
  type: 'int' | 'float' | 'str' | 'bool' | 'json'
  group: string
  default: unknown
  value: unknown
  /** An admin changed it (else it is the default). */
  custom: boolean
  min: number | null
  max: number | null
  updated_at: string | null
  updated_by: string | null
}

export type ConfigChange = {
  key: string
  label: string
  /** null: reset to the default. */
  value: unknown
  changed_at: string
  changed_by: string | null
}

/** An app's own editor for one setting: it edits the value, the page does the rest. */
export type ConfigEditorProps = {
  item: ConfigItem
  value: unknown
  onChange: (next: unknown) => void
}

export type ConfigEditor = {
  component: ComponentType<ConfigEditorProps>
  /** Takes the whole width of the page. */
  wide?: boolean
}

/** Settings by group, groups in the order the app declares them. */
export function groupItems(items: ConfigItem[]): { group: string; items: ConfigItem[] }[] {
  const groups: { group: string; items: ConfigItem[] }[] = []
  for (const item of items) {
    let entry = groups.find((g) => g.group === item.group)
    if (!entry) {
      entry = { group: item.group, items: [] }
      groups.push(entry)
    }
    entry.items.push(item)
  }
  return groups
}

/** The text a field shows for a value. */
export function fieldText(item: ConfigItem, value: unknown): string {
  if (value === null || value === undefined) return item.type === 'json' ? 'null' : ''
  if (item.type === 'json') return JSON.stringify(value, null, 2)
  return String(value)
}

/** The value typed into a field; throws with a message naming the setting. */
export function parseField(item: ConfigItem, text: string): unknown {
  const raw = text.trim()
  if (item.type === 'int' || item.type === 'float') {
    const n = Number(raw.replace(',', '.'))
    if (raw === '' || !Number.isFinite(n)) throw new Error(`${item.label}: not a number`)
    if (item.type === 'int' && !Number.isInteger(n)) throw new Error(`${item.label}: must be a whole number`)
    return n
  }
  if (item.type === 'json') {
    try {
      return JSON.parse(raw)
    } catch {
      throw new Error(`${item.label}: not valid JSON`)
    }
  }
  return raw
}

/** A value in one line, for the list of changes. */
export function describeValue(value: unknown): string {
  if (value === null || value === undefined) return 'reset to default'
  if (typeof value === 'boolean') return value ? 'on' : 'off'
  if (typeof value === 'object') {
    const text = JSON.stringify(value)
    return text.length > 60 ? `${text.slice(0, 57)}…` : text
  }
  return String(value) === '' ? '(empty)' : String(value)
}
