import type { PlatformConfigItem } from '../lib/contracts/adminPlatformConfigContract'

const CEFR_BANDS = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2'] as const

export type VocabularyXpRewards = {
  learn_word_card: number
  word_bin_advance: number
  graduate_word: number
}

export type XpRewardsDraft = {
  vocabulary: VocabularyXpRewards
  linguistics: {
    complete_lesson: number
    standalone_exercise_success: number
  }
  talks: { word_sent: number }
}

export type CefrBandDraft = {
  complete_all_words: boolean
  complete_all_lessons: boolean
  successful_exercises: number
  talks_words: number
}

export type CefrMilestonesDraft = Record<(typeof CEFR_BANDS)[number], CefrBandDraft>

const VOCAB_FIELDS: { key: keyof VocabularyXpRewards; label: string }[] = [
  { key: 'learn_word_card', label: 'Learn word' },
  { key: 'word_bin_advance', label: 'Word bin +' },
  { key: 'graduate_word', label: 'Graduate word' },
]

function asRecord(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {}
}

function num(value: unknown, fallback: number): number {
  const n = typeof value === 'number' ? value : Number(value)
  return Number.isFinite(n) ? n : fallback
}

export function xpRewardsFromItem(item: PlatformConfigItem): XpRewardsDraft {
  const raw = asRecord(item.effective)
  const vocab = asRecord(raw.vocabulary)
  const ling = asRecord(raw.linguistics)
  const talks = asRecord(raw.talks)
  return {
    vocabulary: {
      learn_word_card: num(vocab.learn_word_card, 20),
      word_bin_advance: num(vocab.word_bin_advance, 5),
      graduate_word: num(vocab.graduate_word, 40),
    },
    linguistics: {
      complete_lesson: num(ling.complete_lesson, 50),
      standalone_exercise_success: num(ling.standalone_exercise_success, 10),
    },
    talks: { word_sent: num(talks.word_sent, 10) },
  }
}

export function cefrMilestonesFromItem(item: PlatformConfigItem): CefrMilestonesDraft {
  const raw = asRecord(item.effective)
  const out = {} as CefrMilestonesDraft
  for (const band of CEFR_BANDS) {
    const row = asRecord(raw[band])
    out[band] = {
      complete_all_words: Boolean(row.complete_all_words ?? true),
      complete_all_lessons: Boolean(row.complete_all_lessons ?? true),
      successful_exercises: num(row.successful_exercises, 1000),
      talks_words: num(row.talks_words, 1000),
    }
  }
  return out
}

function ConfigFieldSaveReset({
  dirty,
  savePending,
  onSave,
  onReset,
}: {
  dirty: boolean
  savePending: boolean
  onSave: () => void
  onReset: () => void
}) {
  return (
    <div className="config-field-actions">
      {dirty && (
        <button
          type="button"
          className="btn primary"
          disabled={savePending}
          onClick={onSave}
        >
          {savePending ? 'Saving…' : 'Save'}
        </button>
      )}
      <button type="button" className="config-reset-link" onClick={onReset}>
        Reset
      </button>
    </div>
  )
}

type XpFieldProps = {
  item: PlatformConfigItem
  draft: XpRewardsDraft | undefined
  onDraftChange: (next: XpRewardsDraft) => void
  onSave: () => void
  onReset: () => void
  savePending?: boolean
}

export function XpRewardsConfigField({
  item,
  draft,
  onDraftChange,
  onSave,
  onReset,
  savePending = false,
}: XpFieldProps) {
  const value = draft ?? xpRewardsFromItem(item)
  const dirty = draft !== undefined

  function setVocab(key: keyof VocabularyXpRewards, n: number) {
    onDraftChange({
      ...value,
      vocabulary: { ...value.vocabulary, [key]: n },
    })
  }

  return (
    <article
      className={`config-field-card config-field-card--wide${
        dirty ? ' config-field-card--dirty' : ''
      }${item.source === 'override' ? ' config-field-card--override' : ''}`}
    >
      <header className="config-field-header">
        <div className="config-field-title">
          <span className="config-field-label">{item.label}</span>
          {item.source === 'override' && <span className="config-field-status">Custom</span>}
        </div>
        <ConfigFieldSaveReset
          dirty={dirty}
          savePending={savePending}
          onSave={onSave}
          onReset={onReset}
        />
      </header>
      <p className="config-progress-hint muted">{item.description}</p>
      <div className="config-xp-grid">
        {VOCAB_FIELDS.map((field) => (
          <label key={field.key} className="config-xp-cell">
            <span>{field.label}</span>
            <input
              className="config-input"
              type="number"
              min={0}
              step={1}
              value={value.vocabulary[field.key]}
              onChange={(e) => setVocab(field.key, parseInt(e.target.value, 10) || 0)}
            />
          </label>
        ))}
        <label className="config-xp-cell">
          <span>Complete lesson</span>
          <input
            className="config-input"
            type="number"
            min={0}
            step={1}
            value={value.linguistics.complete_lesson}
            onChange={(e) =>
              onDraftChange({
                ...value,
                linguistics: {
                  ...value.linguistics,
                  complete_lesson: parseInt(e.target.value, 10) || 0,
                },
              })
            }
          />
        </label>
        <label className="config-xp-cell">
          <span>Standalone exercise</span>
          <input
            className="config-input"
            type="number"
            min={0}
            step={1}
            value={value.linguistics.standalone_exercise_success}
            onChange={(e) =>
              onDraftChange({
                ...value,
                linguistics: {
                  ...value.linguistics,
                  standalone_exercise_success: parseInt(e.target.value, 10) || 0,
                },
              })
            }
          />
        </label>
        <label className="config-xp-cell">
          <span>Talks word sent</span>
          <input
            className="config-input"
            type="number"
            min={0}
            step={1}
            value={value.talks.word_sent}
            onChange={(e) =>
              onDraftChange({
                ...value,
                talks: { word_sent: parseInt(e.target.value, 10) || 0 },
              })
            }
          />
        </label>
      </div>
    </article>
  )
}

type MilestoneProps = {
  item: PlatformConfigItem
  draft: CefrMilestonesDraft | undefined
  onDraftChange: (next: CefrMilestonesDraft) => void
  onSave: () => void
  onReset: () => void
  savePending?: boolean
}

export function CefrMilestonesConfigField({
  item,
  draft,
  onDraftChange,
  onSave,
  onReset,
  savePending = false,
}: MilestoneProps) {
  const value = draft ?? cefrMilestonesFromItem(item)
  const dirty = draft !== undefined

  function patchBand(band: (typeof CEFR_BANDS)[number], next: Partial<CefrBandDraft>) {
    onDraftChange({ ...value, [band]: { ...value[band], ...next } })
  }

  return (
    <article
      className={`config-field-card config-field-card--wide${
        dirty ? ' config-field-card--dirty' : ''
      }${item.source === 'override' ? ' config-field-card--override' : ''}`}
    >
      <header className="config-field-header">
        <div className="config-field-title">
          <span className="config-field-label">{item.label}</span>
          {item.source === 'override' && <span className="config-field-status">Custom</span>}
        </div>
        <ConfigFieldSaveReset
          dirty={dirty}
          savePending={savePending}
          onSave={onSave}
          onReset={onReset}
        />
      </header>
      <p className="config-progress-hint muted">{item.description}</p>
      <div className="config-cefr-table-wrap">
        <table className="config-cefr-table">
          <thead>
            <tr>
              <th>Band</th>
              <th>All words</th>
              <th>All lessons</th>
              <th>Exercises</th>
              <th>Talks words</th>
            </tr>
          </thead>
          <tbody>
            {CEFR_BANDS.map((band) => {
              const row = value[band]
              return (
                <tr key={band}>
                  <th scope="row">{band}</th>
                  <td>
                    <input
                      type="checkbox"
                      checked={row.complete_all_words}
                      onChange={(e) =>
                        patchBand(band, { complete_all_words: e.target.checked })
                      }
                      aria-label={`${band} all words`}
                    />
                  </td>
                  <td>
                    <input
                      type="checkbox"
                      checked={row.complete_all_lessons}
                      onChange={(e) =>
                        patchBand(band, { complete_all_lessons: e.target.checked })
                      }
                      aria-label={`${band} all lessons`}
                    />
                  </td>
                  <td>
                    <input
                      className="config-input config-input--compact"
                      type="number"
                      min={0}
                      step={1}
                      value={row.successful_exercises}
                      onChange={(e) =>
                        patchBand(band, {
                          successful_exercises: parseInt(e.target.value, 10) || 0,
                        })
                      }
                      aria-label={`${band} exercises`}
                    />
                  </td>
                  <td>
                    <input
                      className="config-input config-input--compact"
                      type="number"
                      min={0}
                      step={1}
                      value={row.talks_words}
                      onChange={(e) =>
                        patchBand(band, {
                          talks_words: parseInt(e.target.value, 10) || 0,
                        })
                      }
                      aria-label={`${band} talks words`}
                    />
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </article>
  )
}
