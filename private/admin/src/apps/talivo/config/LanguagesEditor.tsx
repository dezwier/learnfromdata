import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '../../../lib/api'
import type { ConfigEditorProps } from '../../../shared/configData'
import { adminQueryKeys } from '../lib/adminQueryKeys'
import { LanguageFlagImage } from './LanguageFlagImage'

type LanguageCatalog = { languages: { code: string; name: string }[] }

/** Which teaching languages the app offers (`enabled_language_codes`; unset: all of them). */
export function LanguagesEditor({ value, onChange }: ConfigEditorProps) {
  const catalog = useQuery({
    queryKey: adminQueryKeys.languagesCatalog(),
    queryFn: () => apiFetch<LanguageCatalog>('/api/v1/admin/languages/catalog'),
  })
  const languages = catalog.data?.languages ?? []
  const enabled = Array.isArray(value) ? value.filter((c): c is string => typeof c === 'string') : []

  function toggle(code: string) {
    const next = enabled.includes(code) ? enabled.filter((c) => c !== code) : [...enabled, code]
    if (next.length === 0) return // at least one stays on
    const all = languages.length > 0 && languages.every((l) => next.includes(l.code))
    onChange(all ? null : [...next].sort()) // all of them: back to the default
  }

  if (catalog.error) return <p className="error">{catalog.error.message}</p>
  if (catalog.isLoading) return <p className="config-loading muted">Loading languages…</p>
  return (
    <>
      <div className="config-languages-grid" role="group" aria-label="Enabled teaching languages">
        {languages.map((lang) => {
          const on = enabled.includes(lang.code)
          return (
            <button
              key={lang.code}
              type="button"
              className={`config-language-toggle${on ? ' config-language-toggle--on' : ''}`}
              aria-pressed={on}
              title={`${lang.name} (${lang.code})`}
              onClick={() => toggle(lang.code)}
            >
              <LanguageFlagImage code={lang.code} className="config-language-toggle-flag" />
              <span className="config-language-toggle-label">{lang.code.toUpperCase()}</span>
            </button>
          )
        })}
      </div>
      <p className="config-languages-count muted">
        {enabled.length} of {languages.length} enabled. Click a flag to switch it.
      </p>
    </>
  )
}
