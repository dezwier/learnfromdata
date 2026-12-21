import { expect, it } from 'vitest'
import { modelColor, modelStyle } from './modelColors'

function luminance(hex: string) {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const n = parseInt(hex.slice(i, i + 2), 16) / 255
    return n <= 0.04045 ? n / 12.92 : ((n + 0.055) / 1.055) ** 2.4
  })
  return r * 0.2126 + g * 0.7152 + b * 0.0722
}

it('darkens stronger models and keeps every label readable', () => {
  for (const names of [['luna', 'terra', 'sol', 'astra'], ['flare', 'sunburst']]) {
    let previous = 1
    for (const name of names) {
      const bg = luminance(modelColor(name))
      const fg = luminance(modelStyle(name).color)
      expect(bg).toBeLessThan(previous)
      expect((Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05)).toBeGreaterThanOrEqual(4.5)
      previous = bg
    }
  }
})
