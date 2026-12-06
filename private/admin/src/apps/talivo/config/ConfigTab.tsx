import { Fragment, useMemo, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { adminQueryKeys } from '../lib/adminQueryKeys'
import {
  fetchPlatformConfig,
  patchPlatformConfig,
  type PlatformConfigGroup,
  type PlatformConfigItem,
} from '../lib/contracts/adminPlatformConfigContract'
import { EnabledLanguagesConfigField } from './EnabledLanguagesConfigField'
import { CronJobsConfigField } from './CronJobsConfigField'
import { cronDraftToPayload, type CronJobsDraft } from './cronJobsDraft'
import {
  CefrMilestonesConfigField,
  XpRewardsConfigField,
  type CefrMilestonesDraft,
  type XpRewardsDraft,
} from './ProgressConfigFields'

const GROUP_LABELS: Record<PlatformConfigGroup, string> = {
  quotas: 'Quotas',
  notifications: 'Notifications',
  srs: 'Leitner SRS',
  exercise: 'Exercise flows',
  languages: 'Languages',
  crons: 'Crons',
  app: 'App',
  progress: 'Progress',
}

const GROUP_ORDER: PlatformConfigGroup[] = [
  'app',
  'languages',
  'progress',
  'quotas',
  'notifications',
  'srs',
  'exercise',
  'crons',
]

const EXERCISE_FLOW_KEYS = ['new', 'learned', 'practice_swipe', 'drawer_single'] as const

function errMessage(e: unknown): string {
  return e instanceof Error ? e.message : 'Failed'
}

function scalarToInput(item: PlatformConfigItem): string {
  const v = item.effective
  if (v === null || v === undefined) return ''
  return String(v)
}

export function ConfigTab() {
  const queryClient = useQueryClient()
  const { data, isLoading, error } = useQuery({
    queryKey: adminQueryKeys.platformConfig(),
    queryFn: fetchPlatformConfig,
  })

  const [draft, setDraft] = useState<Record<string, string>>({})
  const [exerciseDraft, setExerciseDraft] = useState<Record<string, string>>({})
  const [languagesDraft, setLanguagesDraft] = useState<string[] | undefined>(undefined)
  const [cronDraft, setCronDraft] = useState<CronJobsDraft | undefined>(undefined)
  const [xpDraft, setXpDraft] = useState<XpRewardsDraft | undefined>(undefined)
  const [cefrDraft, setCefrDraft] = useState<CefrMilestonesDraft | undefined>(undefined)
  const [saveErr, setSaveErr] = useState<string | null>(null)
  const [saveOk, setSaveOk] = useState<string | null>(null)

  const items = data?.items ?? []
  const hasDraft =
    Object.keys(draft).length > 0 ||
    Object.keys(exerciseDraft).length > 0 ||
    languagesDraft !== undefined ||
    cronDraft !== undefined ||
    xpDraft !== undefined ||
    cefrDraft !== undefined

  const byGroup = useMemo(() => {
    const map = new Map<PlatformConfigGroup, PlatformConfigItem[]>()
    for (const item of items) {
      const list = map.get(item.group) ?? []
      list.push(item)
      map.set(item.group, list)
    }
    return map
  }, [items])

  const exerciseItem = items.find((i) => i.key === 'exercise_flows')

  const saveMutation = useMutation({
    mutationFn: (updates: Record<string, unknown>) => patchPlatformConfig(updates),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: adminQueryKeys.platformConfig() })
      setDraft({})
      setExerciseDraft({})
      setLanguagesDraft(undefined)
      setCronDraft(undefined)
      setXpDraft(undefined)
      setCefrDraft(undefined)
      setSaveOk('Saved.')
      setSaveErr(null)
    },
    onError: (e: unknown) => {
      setSaveErr(errMessage(e))
      setSaveOk(null)
    },
  })

  function getDraftValue(item: PlatformConfigItem): string {
    if (item.key in draft) return draft[item.key]
    return scalarToInput(item)
  }

  function onScalarChange(key: string, value: string) {
    setDraft((d) => ({ ...d, [key]: value }))
    setSaveOk(null)
  }

  function getExerciseDraft(flow: string): string {
    if (flow in exerciseDraft) return exerciseDraft[flow]
    if (!exerciseItem || typeof exerciseItem.effective !== 'object') return '[]'
    const flows = exerciseItem.effective as Record<string, unknown>
    return JSON.stringify(flows[flow] ?? [], null, 2)
  }

  function onExerciseChange(flow: string, value: string) {
    setExerciseDraft((d) => ({ ...d, [flow]: value }))
    setSaveOk(null)
  }

  function buildUpdates(): Record<string, unknown> {
    const updates: Record<string, unknown> = {}

    for (const item of items) {
      if (
        item.key === 'exercise_flows' ||
        item.key === 'enabled_language_codes' ||
        item.key === 'cron_jobs' ||
        item.key === 'xp_rewards' ||
        item.key === 'cefr_milestones'
      )
        continue
      if (!(item.key in draft)) continue
      const raw = draft[item.key].trim()
      if (item.type === 'int') {
        updates[item.key] = parseInt(raw, 10)
      } else if (item.type === 'float') {
        updates[item.key] = parseFloat(raw)
      } else {
        updates[item.key] = raw
      }
    }

    if (exerciseItem && Object.keys(exerciseDraft).length > 0) {
      const base =
        typeof exerciseItem.effective === 'object' && exerciseItem.effective !== null
          ? { ...(exerciseItem.effective as Record<string, unknown>) }
          : {}
      for (const flow of EXERCISE_FLOW_KEYS) {
        if (!(flow in exerciseDraft)) continue
        base[flow] = JSON.parse(exerciseDraft[flow])
      }
      updates.exercise_flows = base
    }

    if (cronDraft) {
      updates.cron_jobs = cronDraftToPayload(cronDraft)
    }

    if (xpDraft) updates.xp_rewards = xpDraft
    if (cefrDraft) updates.cefr_milestones = cefrDraft

    return updates
  }

  function onSave() {
    setSaveErr(null)
    setSaveOk(null)
    try {
      const updates = buildUpdates()
      if (Object.keys(updates).length === 0) {
        setSaveErr('No changes to save.')
        return
      }
      saveMutation.mutate(updates)
    } catch (e: unknown) {
      setSaveErr(e instanceof Error ? e.message : 'Invalid JSON in exercise flows or cron params')
    }
  }

  async function onResetKey(key: string) {
    setSaveErr(null)
    setSaveOk(null)
    try {
      await patchPlatformConfig({ [key]: null })
      void queryClient.invalidateQueries({ queryKey: adminQueryKeys.platformConfig() })
      setDraft((d) => {
        const next = { ...d }
        delete next[key]
        return next
      })
      if (key === 'exercise_flows') setExerciseDraft({})
      if (key === 'enabled_language_codes') setLanguagesDraft(undefined)
      if (key === 'cron_jobs') setCronDraft(undefined)
      if (key === 'xp_rewards') setXpDraft(undefined)
      if (key === 'cefr_milestones') setCefrDraft(undefined)
      setSaveOk(`Reset ${key} to default.`)
    } catch (e: unknown) {
      setSaveErr(errMessage(e))
    }
  }

  if (isLoading) {
    return (
      <div className="config-tab">
        <p className="config-loading muted">Loading platform config…</p>
      </div>
    )
  }

  if (error) {
    return (
      <div className="config-tab">
        <div className="config-alert config-alert--error" role="alert">
          {errMessage(error)}
        </div>
      </div>
    )
  }

  return (
    <div className="config-tab">
      <header className="config-hero panel">
        <div className="config-hero-text">
          <h2>Platform config</h2>
          <p className="muted">
            Database overrides for product limits and AI settings. When unset, env and code
            defaults apply. Changes propagate to all API instances within about a minute.
          </p>
        </div>
        <div className="config-hero-actions">
          {hasDraft && <span className="config-unsaved">Unsaved changes</span>}
          <button
            type="button"
            className="btn primary"
            disabled={saveMutation.isPending || !hasDraft}
            onClick={onSave}
          >
            {saveMutation.isPending ? 'Saving…' : 'Save changes'}
          </button>
        </div>
      </header>

      {saveErr && (
        <div className="config-alert config-alert--error" role="alert">
          {saveErr}
        </div>
      )}
      {saveOk && (
        <div className="config-alert config-alert--success" role="status">
          {saveOk}
        </div>
      )}

      <div className="config-cards">
        {GROUP_ORDER.map((group) => {
          const groupItems = byGroup.get(group) ?? []
          if (groupItems.length === 0) return null

          return (
            <Fragment key={group}>
              <h3 className="config-group-heading">{GROUP_LABELS[group]}</h3>
              {groupItems.map((item) => {
                if (item.key === 'enabled_language_codes') {
                  return (
                    <EnabledLanguagesConfigField
                      key={item.key}
                      item={item}
                      draft={languagesDraft}
                      onDraftChange={(next) => {
                        setLanguagesDraft(next)
                        setSaveOk(null)
                      }}
                      onReset={() => onResetKey(item.key)}
                      onSaveOk={setSaveOk}
                      onSaveErr={setSaveErr}
                    />
                  )
                }

                if (item.key === 'xp_rewards') {
                  return (
                    <XpRewardsConfigField
                      key={item.key}
                      item={item}
                      draft={xpDraft}
                      onDraftChange={(next) => {
                        setXpDraft(next)
                        setSaveOk(null)
                      }}
                      onSave={onSave}
                      onReset={() => void onResetKey(item.key)}
                      savePending={saveMutation.isPending}
                    />
                  )
                }

                if (item.key === 'cefr_milestones') {
                  return (
                    <CefrMilestonesConfigField
                      key={item.key}
                      item={item}
                      draft={cefrDraft}
                      onDraftChange={(next) => {
                        setCefrDraft(next)
                        setSaveOk(null)
                      }}
                      onSave={onSave}
                      onReset={() => void onResetKey(item.key)}
                      savePending={saveMutation.isPending}
                    />
                  )
                }

                if (item.key === 'cron_jobs') {
                  return (
                    <CronJobsConfigField
                      key={item.key}
                      item={item}
                      draft={cronDraft}
                      onDraftChange={(next) => {
                        setCronDraft(next)
                        setSaveOk(null)
                      }}
                      onReset={() => onResetKey(item.key)}
                    />
                  )
                }

                if (item.key === 'exercise_flows') {
                  return (
                    <article key={item.key} className="config-field-card config-field-card--wide">
                      <header className="config-field-header">
                        <span className="config-field-label">{item.label}</span>
                        <button
                          type="button"
                          className="config-reset-link"
                          onClick={() => void onResetKey(item.key)}
                        >
                          Reset
                        </button>
                      </header>
                      <div className="config-flow-grid">
                        {EXERCISE_FLOW_KEYS.map((flow) => (
                          <div key={flow} className="config-flow-block">
                            <label className="config-flow-label" htmlFor={`cfg-flow-${flow}`}>
                              <code>{flow}</code>
                            </label>
                            <textarea
                              id={`cfg-flow-${flow}`}
                              className="config-input config-input--code"
                              rows={20}
                              value={getExerciseDraft(flow)}
                              onChange={(e) => onExerciseChange(flow, e.target.value)}
                              spellCheck={false}
                            />
                          </div>
                        ))}
                      </div>
                    </article>
                  )
                }

                const changed = item.key in draft

                return (
                  <article
                    key={item.key}
                    className={`config-field-card${
                      changed ? ' config-field-card--dirty' : ''
                    }${item.source === 'override' ? ' config-field-card--override' : ''}`}
                  >
                    <header className="config-field-header">
                      <div className="config-field-title">
                        <label className="config-field-label" htmlFor={`cfg-${item.key}`}>
                          {item.label}
                        </label>
                        {item.source === 'override' && (
                          <span className="config-field-status">Custom</span>
                        )}
                      </div>
                      <button
                        type="button"
                        className="config-reset-link"
                        onClick={() => void onResetKey(item.key)}
                      >
                        Reset
                      </button>
                    </header>
                    <input
                      id={`cfg-${item.key}`}
                      className="config-input"
                      type={
                        item.type === 'float'
                          ? 'number'
                          : item.type === 'int'
                            ? 'number'
                            : 'text'
                      }
                      step={item.type === 'float' ? '0.1' : '1'}
                      min={item.min_value ?? undefined}
                      max={item.max_value ?? undefined}
                      value={getDraftValue(item)}
                      onChange={(e) => onScalarChange(item.key, e.target.value)}
                    />
                  </article>
                )
              })}
            </Fragment>
          )
        })}
      </div>
    </div>
  )
}
