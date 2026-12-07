import { Fragment, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { appFor } from '../apps'
import { ApiError, apiFetch } from '../lib/api'
import { CURRENT } from '../lib/route'
import { adminPath } from './adminApi'
import {
  describeValue,
  fieldText,
  groupItems,
  parseField,
  type ConfigChange,
  type ConfigItem,
} from './configData'

const KEY = ['lfd-admin', 'config']

function when(value: string | null): string {
  return value ? value.slice(0, 16).replace('T', ' ') : ''
}

/** The app's settings (lfd-admin GET/PATCH config): change, save all at once, reset one. */
export function ConfigPage() {
  const queryClient = useQueryClient()
  const editors = appFor(CURRENT.slug)?.configEditors ?? {}
  const config = useQuery({
    queryKey: KEY,
    queryFn: () => apiFetch<{ items: ConfigItem[] }>(adminPath('config')),
    retry: (count, error) => !(error instanceof ApiError && error.status === 404) && count < 2,
  })
  const history = useQuery({
    queryKey: [...KEY, 'history'],
    queryFn: () => apiFetch<{ items: ConfigChange[] }>(adminPath('config/history?limit=10')),
    enabled: config.isSuccess,
  })

  // Typed text of the built-in fields, and values of on/off fields and the app's own editors.
  const [texts, setTexts] = useState<Record<string, string>>({})
  const [values, setValues] = useState<Record<string, unknown>>({})
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null)
  const dirty = Object.keys(texts).length + Object.keys(values).length > 0

  const save = useMutation({
    mutationFn: (updates: Record<string, unknown>) =>
      apiFetch<{ items: ConfigItem[] }>(adminPath('config'), {
        method: 'PATCH',
        body: JSON.stringify({ updates }),
      }),
    onSuccess: (data, updates) => {
      queryClient.setQueryData(KEY, data)
      void queryClient.invalidateQueries({ queryKey: [...KEY, 'history'] })
      const keys = Object.keys(updates)
      setTexts((t) => Object.fromEntries(Object.entries(t).filter(([k]) => !keys.includes(k))))
      setValues((v) => Object.fromEntries(Object.entries(v).filter(([k]) => !keys.includes(k))))
      setMessage({ ok: true, text: keys.every((k) => updates[k] === null) ? 'Reset.' : 'Saved.' })
    },
    onError: (e: Error) => setMessage({ ok: false, text: e.message }),
  })

  if (config.error instanceof ApiError && config.error.status === 404) {
    return (
      <div className="lfd-page">
        <section className="panel">
          <p className="muted">This app has no settings an admin can change.</p>
        </section>
      </div>
    )
  }

  const items = config.data?.items ?? []

  function onSave() {
    const updates: Record<string, unknown> = { ...values }
    try {
      for (const [key, text] of Object.entries(texts)) {
        const item = items.find((i) => i.key === key)
        if (item) updates[key] = parseField(item, text)
      }
    } catch (e) {
      setMessage({ ok: false, text: (e as Error).message })
      return
    }
    save.mutate(updates)
  }

  /** What a field shows: the unsaved change, else the current value (a reset shows the default). */
  function valueOf(item: ConfigItem): unknown {
    if (!(item.key in values)) return item.value
    return values[item.key] === null ? item.default : values[item.key]
  }

  function change(key: string, next: unknown) {
    setValues((v) => ({ ...v, [key]: next }))
    setMessage(null)
  }

  function field(item: ConfigItem) {
    const own = editors[item.key]
    if (own) {
      const Editor = own.component
      return <Editor item={item} value={valueOf(item)} onChange={(next) => change(item.key, next)} />
    }
    if (item.type === 'bool') {
      const on = Boolean(valueOf(item))
      return (
        <button
          type="button"
          id={`cfg-${item.key}`}
          role="switch"
          aria-checked={on}
          className="lfd-switch"
          onClick={() => change(item.key, !on)}
        />
      )
    }
    const text = texts[item.key] ?? fieldText(item, item.value)
    const onText = (next: string) => {
      setTexts((t) => ({ ...t, [item.key]: next }))
      setMessage(null)
    }
    if (item.type === 'json') {
      return (
        <textarea
          id={`cfg-${item.key}`}
          className="config-input config-input--code"
          rows={Math.min(20, text.split('\n').length + 1)}
          value={text}
          spellCheck={false}
          onChange={(e) => onText(e.target.value)}
        />
      )
    }
    const numeric = item.type === 'int' || item.type === 'float'
    return (
      <input
        id={`cfg-${item.key}`}
        className="config-input"
        type={numeric ? 'number' : 'text'}
        inputMode={numeric ? 'decimal' : undefined}
        step={item.type === 'float' ? 'any' : '1'}
        min={item.min ?? undefined}
        max={item.max ?? undefined}
        value={text}
        onChange={(e) => onText(e.target.value)}
      />
    )
  }

  return (
    <div className="lfd-page config-tab">
      <header className="config-hero panel">
        <div className="config-hero-text">
          <h2>Settings</h2>
          <p className="muted">
            Changes reach the app, its worker and its scheduled jobs within a minute. Reset
            returns a setting to its default (from the code or the server&apos;s variables).
          </p>
        </div>
        <div className="config-hero-actions">
          {dirty && <span className="config-unsaved">Unsaved changes</span>}
          <button
            type="button"
            className="btn primary"
            disabled={save.isPending || !dirty}
            onClick={onSave}
          >
            {save.isPending ? 'Saving…' : 'Save changes'}
          </button>
        </div>
      </header>

      {message && (
        <div
          className={`config-alert ${message.ok ? 'config-alert--success' : 'config-alert--error'}`}
          role={message.ok ? 'status' : 'alert'}
        >
          {message.text}
        </div>
      )}
      {config.isLoading && <p className="config-loading muted">Loading settings…</p>}
      {config.error && !(config.error instanceof ApiError && config.error.status === 404) && (
        <div className="config-alert config-alert--error" role="alert">
          {config.error.message}
        </div>
      )}

      <div className="config-cards">
        {groupItems(items).map(({ group, items: groupItems }) => (
          <Fragment key={group}>
            <h3 className="config-group-heading">{group}</h3>
            {groupItems.map((item) => {
              const changed = item.key in texts || item.key in values
              const wide = editors[item.key]?.wide || item.type === 'json'
              return (
                <article
                  key={item.key}
                  className={[
                    'config-field-card',
                    wide ? 'config-field-card--wide' : '',
                    changed ? 'config-field-card--dirty' : '',
                    item.custom ? 'config-field-card--override' : '',
                  ].join(' ')}
                >
                  <header className="config-field-header">
                    <div className="config-field-title">
                      <label className="config-field-label" htmlFor={`cfg-${item.key}`}>
                        {item.label}
                      </label>
                      {item.custom && <span className="config-field-status">Custom</span>}
                    </div>
                    {item.custom && (
                      <button
                        type="button"
                        className="config-reset-link"
                        disabled={save.isPending}
                        onClick={() => save.mutate({ [item.key]: null })}
                      >
                        Reset
                      </button>
                    )}
                  </header>
                  {item.description && (
                    <p className="config-field-description muted">{item.description}</p>
                  )}
                  {field(item)}
                  {item.custom && item.updated_at && (
                    <p className="config-field-description muted">
                      Changed {when(item.updated_at)}
                      {item.updated_by ? ` by ${item.updated_by}` : ''}
                    </p>
                  )}
                </article>
              )
            })}
          </Fragment>
        ))}
      </div>

      {(history.data?.items.length ?? 0) > 0 && (
        <section className="panel">
          <h3 className="lfd-subhead">Latest changes</h3>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>When</th>
                  <th>Setting</th>
                  <th>To</th>
                  <th className="col-hide-mobile">By</th>
                </tr>
              </thead>
              <tbody>
                {history.data?.items.map((c, i) => (
                  <tr key={`${c.key}-${c.changed_at}-${i}`}>
                    <td>{when(c.changed_at)}</td>
                    <td>{c.label}</td>
                    <td>{describeValue(c.value)}</td>
                    <td className="col-hide-mobile">{c.changed_by ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  )
}
