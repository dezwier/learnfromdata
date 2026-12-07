import type { ConfigEditorProps } from '../../../shared/configData'
import {
  CEFR_BANDS,
  VOCAB_FIELDS,
  cefrMilestonesFrom,
  xpRewardsFrom,
  type CefrBandDraft,
  type CefrMilestonesDraft,
  type VocabularyXpRewards,
  type XpRewardsDraft,
} from './progressData'

/** XP per event (Talivo's `xp_rewards`), for the shared Config page. */
export function XpRewardsEditor({ value: current, onChange }: ConfigEditorProps) {
  const value = xpRewardsFrom(current)
  const onDraftChange = (next: XpRewardsDraft) => onChange(next)

  function setVocab(key: keyof VocabularyXpRewards, n: number) {
    onDraftChange({
      ...value,
      vocabulary: { ...value.vocabulary, [key]: n },
    })
  }

  return (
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
  )
}

/** What it takes to leave each CEFR band (Talivo's `cefr_milestones`), for the shared Config page. */
export function CefrMilestonesEditor({ value: current, onChange }: ConfigEditorProps) {
  const value = cefrMilestonesFrom(current)
  const onDraftChange = (next: CefrMilestonesDraft) => onChange(next)

  function patchBand(band: (typeof CEFR_BANDS)[number], next: Partial<CefrBandDraft>) {
    onDraftChange({ ...value, [band]: { ...value[band], ...next } })
  }

  return (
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
  )
}
