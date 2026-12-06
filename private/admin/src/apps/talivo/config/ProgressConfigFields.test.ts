import { describe, expect, it } from 'vitest'
import type { PlatformConfigItem } from '../lib/contracts/adminPlatformConfigContract'
import { cefrMilestonesFromItem, xpRewardsFromItem } from './ProgressConfigFields'

function item(effective: unknown): PlatformConfigItem {
  return {
    key: 'xp_rewards',
    label: 'XP rewards',
    description: '',
    type: 'json',
    group: 'progress',
    default: {},
    effective,
    source: 'default',
    min_value: null,
    max_value: null,
    updated_at: null,
    updated_by_username: null,
  }
}

describe('ProgressConfigFields parsers', () => {
  it('fills XP reward defaults when the payload is empty', () => {
    const draft = xpRewardsFromItem(item({}))
    expect(draft.vocabulary.learn_word_card).toBe(20)
    expect(draft.vocabulary.word_bin_advance).toBe(5)
    expect(draft.vocabulary.graduate_word).toBe(40)
    expect(draft.linguistics.complete_lesson).toBe(50)
    expect(draft.linguistics.standalone_exercise_success).toBe(10)
    expect(draft.talks.word_sent).toBe(10)
  })

  it('keeps stored XP rewards', () => {
    const draft = xpRewardsFromItem(
      item({
        vocabulary: { learn_word_card: 5, graduate_word: 99 },
        linguistics: { complete_lesson: 7 },
        talks: { word_sent: 3 },
      }),
    )
    expect(draft.vocabulary.learn_word_card).toBe(5)
    expect(draft.vocabulary.graduate_word).toBe(99)
    expect(draft.vocabulary.word_bin_advance).toBe(5)
    expect(draft.linguistics.complete_lesson).toBe(7)
    expect(draft.talks.word_sent).toBe(3)
  })

  it('fills CEFR milestone defaults for every band', () => {
    const draft = cefrMilestonesFromItem(item({}))
    expect(Object.keys(draft)).toEqual(['A1', 'A2', 'B1', 'B2', 'C1', 'C2'])
    expect(draft.A1).toEqual({
      complete_all_words: true,
      complete_all_lessons: true,
      successful_exercises: 1000,
      talks_words: 1000,
    })
  })

  it('keeps per-band CEFR overrides', () => {
    const draft = cefrMilestonesFromItem(
      item({
        A1: {
          complete_all_words: false,
          successful_exercises: 12,
          talks_words: 40,
        },
      }),
    )
    expect(draft.A1.complete_all_words).toBe(false)
    expect(draft.A1.complete_all_lessons).toBe(true)
    expect(draft.A1.successful_exercises).toBe(12)
    expect(draft.A1.talks_words).toBe(40)
    expect(draft.B1.successful_exercises).toBe(1000)
  })
})
