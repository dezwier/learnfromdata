import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { LanguageFlagImage } from './LanguageFlagImage'
import { adminQueryKeys } from '../lib/adminQueryKeys'
import { apiFetch } from '../../../lib/api'
import {
  patchPlatformConfig,
  type PlatformConfigItem,
} from '../lib/contracts/adminPlatformConfigContract'

type LanguageCatalogRow = {
  code: string
  name: string
}

type LanguageCatalogResponse = {
  languages: LanguageCatalogRow[]
}

async function fetchLanguagesCatalog(): Promise<LanguageCatalogResponse> {
  return apiFetch<LanguageCatalogResponse>('/api/v1/admin/languages/catalog')
}

function effectiveCodes(item: PlatformConfigItem): string[] {
  if (Array.isArray(item.effective)) {
    return item.effective.filter((code): code is string => typeof code === 'string')
  }
  return []
}

type Props = {
  item: PlatformConfigItem
  draft: string[] | undefined
  onDraftChange: (next: string[] | undefined) => void
  onReset: () => Promise<void>
  onSaveOk: (message: string) => void
  onSaveErr: (message: string) => void
}

export function EnabledLanguagesConfigField({
  item,
  draft,
  onDraftChange,
  onReset,
  onSaveOk,
  onSaveErr,
}: Props) {
  const queryClient = useQueryClient()
  const { data, isLoading, error } = useQuery({
    queryKey: adminQueryKeys.languagesCatalog(),
    queryFn: fetchLanguagesCatalog,
  })

  const saveMutation = useMutation({
    mutationFn: (updates: Record<string, unknown>) => patchPlatformConfig(updates),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: adminQueryKeys.platformConfig() })
      onDraftChange(undefined)
      onSaveOk('Saved enabled languages.')
    },
    onError: (e: unknown) => {
      onSaveErr(e instanceof Error ? e.message : 'Failed to save enabled languages')
    },
  })

  const catalog = data?.languages ?? []
  const catalogCodes = catalog.map((lang) => lang.code)
  const effective = effectiveCodes(item)
  const enabled = draft ?? effective
  const enabledSet = new Set(enabled)
  const changed =
    draft !== undefined &&
    (draft.length !== effective.length ||
      !draft.every((code) => effective.includes(code)))

  function toggleLanguage(code: string) {
    if (saveMutation.isPending || isLoading) return
    const base = draft ?? effective
    const isOn = base.includes(code)
    const next = isOn ? base.filter((c) => c !== code) : [...base, code]
    if (next.length === 0) {
      onSaveErr('At least one language must stay enabled.')
      return
    }
    onSaveErr('')
    onDraftChange(next)
  }

  function onSaveLanguages() {
    const allSelected =
      catalogCodes.length > 0 &&
      catalogCodes.every((code) => enabled.includes(code)) &&
      enabled.length === catalogCodes.length
    saveMutation.mutate({
      enabled_language_codes: allSelected ? null : [...enabled].sort(),
    })
  }

  if (error) {
    return (
      <article className="config-field-card config-field-card--wide">
        <div className="config-alert config-alert--error" role="alert">
          {error instanceof Error ? error.message : 'Failed to load language catalog'}
        </div>
      </article>
    )
  }

  return (
    <article
      className={`config-field-card config-field-card--wide${
        changed ? ' config-field-card--dirty' : ''
      }${item.source === 'override' ? ' config-field-card--override' : ''}`}
    >
      <header className="config-field-header">
        <div className="config-field-title">
          <span className="config-field-label">{item.label}</span>
          {item.source === 'override' && <span className="config-field-status">Custom</span>}
        </div>
        <button type="button" className="config-reset-link" onClick={() => void onReset()}>
          Reset
        </button>
      </header>
      {item.description && <p className="config-field-description muted">{item.description}</p>}
      <p className="config-field-description muted">
        Click a flag to toggle support. Highlighted = enabled in the app.
      </p>
      {isLoading ? (
        <p className="config-loading muted">Loading language catalog…</p>
      ) : (
        <div className="config-languages-grid" role="group" aria-label="Enabled teaching languages">
          {catalog.map((lang) => {
            const isOn = enabledSet.has(lang.code)
            return (
              <button
                key={lang.code}
                type="button"
                className={`config-language-toggle${isOn ? ' config-language-toggle--on' : ''}`}
                aria-pressed={isOn}
                aria-label={`${lang.name} (${lang.code}) — ${isOn ? 'enabled' : 'disabled'}`}
                title={`${lang.name} (${lang.code})`}
                disabled={saveMutation.isPending}
                onClick={() => toggleLanguage(lang.code)}
              >
                <LanguageFlagImage code={lang.code} className="config-language-toggle-flag" />
                <span className="config-language-toggle-label">{lang.code.toUpperCase()}</span>
              </button>
            )
          })}
        </div>
      )}
      <div className="config-languages-actions">
        <span className="config-languages-count muted">
          {enabled.length} of {catalog.length} enabled
        </span>
        <button
          type="button"
          className="btn primary"
          disabled={!changed || saveMutation.isPending || isLoading || catalog.length === 0}
          onClick={onSaveLanguages}
        >
          {saveMutation.isPending ? 'Saving…' : 'Save languages'}
        </button>
      </div>
    </article>
  )
}
