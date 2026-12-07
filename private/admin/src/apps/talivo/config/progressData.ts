/** Talivo's progress settings (`xp_rewards`, `cefr_milestones`) as the editors work with them. */
export const CEFR_BANDS = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2'] as const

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

export const VOCAB_FIELDS: { key: keyof VocabularyXpRewards; label: string }[] = [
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

export function xpRewardsFrom(value: unknown): XpRewardsDraft {
  const raw = asRecord(value)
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

export function cefrMilestonesFrom(value: unknown): CefrMilestonesDraft {
  const raw = asRecord(value)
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
