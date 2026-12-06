/**
 * Central palette for Chart.js in the admin app.
 * Line charts: dark pastel green. Stacked bars: success / hint / fail (green, orange, red pastels).
 */
export const chartTheme = {
  /** Line / area charts: dark pastel green stroke + soft fill (all admin line charts use this). */
  line: {
    borderColor: '#4d7a62',
    backgroundColor: 'rgba(77, 122, 98, 0.24)',
  },
  /** Single-series vertical bar (e.g. lemmas by language) */
  barGreen: 'rgba(43, 126, 43, 0.92)',
  /** Pie chart colors for lemma entry kind distribution. */
  entryKindPie: {
    word: 'rgba(76, 132, 255, 0.9)',
    phrase: 'rgba(58, 173, 122, 0.9)',
    sentence: 'rgba(245, 174, 76, 0.9)',
    border: 'rgba(18, 26, 34, 0.45)',
  },
  /** Stacked exercise outcomes: Success → Hint → Fail */
  stacked: {
    success: 'rgba(43, 126, 43, 0.92)',
    hint: 'rgba(245, 185, 130, 0.92)',
    fail: 'rgba(183, 53, 53, 0.92)',
  },
} as const

/** Ordered for Chart.js datasets: Success, Hint, Fail. */
export const chartStackedPastel = [
  chartTheme.stacked.success,
  chartTheme.stacked.hint,
  chartTheme.stacked.fail,
] as const

/** Distinct bar fills for language-features chart (one color per CEFR or category group). */
export const chartLanguageFeatureGroupColors = [
  'rgba(43, 126, 43, 0.92)',
  'rgba(70, 130, 180, 0.9)',
  'rgba(147, 112, 219, 0.88)',
  'rgba(205, 133, 63, 0.9)',
  'rgba(60, 179, 163, 0.9)',
  'rgba(220, 80, 120, 0.88)',
  'rgba(120, 144, 156, 0.92)',
  'rgba(255, 167, 38, 0.9)',
  'rgba(100, 181, 246, 0.9)',
  'rgba(171, 71, 188, 0.85)',
  'rgba(255, 193, 7, 0.88)',
  'rgba(38, 166, 154, 0.9)',
] as const
