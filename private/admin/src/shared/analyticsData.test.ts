import { describe, expect, it } from 'vitest'
import { change, percent } from './analyticsData'

describe('analytics figures', () => {
  it('shows shares as whole percentages', () => {
    expect(percent(0.4567)).toBe('46%')
    expect(percent(1)).toBe('100%')
    expect(percent(null)).toBe('—')
  })

  it('compares with the period before', () => {
    expect(change(5, 4)).toEqual({ text: '+25%', cls: 'lfd-up' })
    expect(change(9, 10)).toEqual({ text: '−10%', cls: 'lfd-down' })
    expect(change(3, 0).text).toBe('new')
    expect(change(0, 3).text).toBe('gone')
    expect(change(0, 0).text).toBe('—')
  })
})
