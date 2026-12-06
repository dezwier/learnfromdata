/**
 * Human-readable labels for exercise `exercise_type` API values (snake_case),
 * aligned with app/lib/src/features/learn/domain/exercise_type.dart.
 */
const EXERCISE_TYPE_LABELS: Record<string, string> = {
  discovery: 'Discovery',
  summary: 'Discovery Summary',
  match_info_image: 'Match Info to Image',
  match_audio_image: 'Match Audio to Image',
  match_image_info: 'Match Image to Info',
  match_image_audio: 'Match Image to Audio',
  match_description_phrase: 'Match Description to Phrase',
  match_phrase_description: 'Match Phrase to Description',
  scaffold_from_image: 'Scaffold From Image',
  close_exercise: 'Close Exercise',
  close_free_exercise: 'Cloze Free Exercise',
}

/** Rare one-word variant — same exercise family as `close_free_exercise`, distinct from `close_exercise`. */
const EXERCISE_TYPE_ALIASES: Record<string, string> = {
  closefree: 'Cloze Free Exercise',
}

function titleCaseWords(s: string): string {
  return s
    .split(/[_\s]+/)
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase())
    .join(' ')
}

/**
 * Split camelCase / PascalCase into words for display (unknown types).
 * e.g. `matchInfoImage` → "Match Info Image"
 */
function splitCamelCase(raw: string): string {
  const spaced = raw
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/([A-Z])([A-Z][a-z])/g, '$1 $2')
  return spaced
    .split(/\s+/)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase())
    .join(' ')
}

export function formatExerciseTypeLabel(raw: string): string {
  const k = raw.trim()
  if (!k) return raw
  if (EXERCISE_TYPE_ALIASES[k]) return EXERCISE_TYPE_ALIASES[k]
  if (EXERCISE_TYPE_LABELS[k]) return EXERCISE_TYPE_LABELS[k]
  if (k.includes('_')) return titleCaseWords(k)
  if (/[a-z][A-Z]/.test(k)) return splitCamelCase(k)
  return k.charAt(0).toUpperCase() + k.slice(1).toLowerCase()
}
