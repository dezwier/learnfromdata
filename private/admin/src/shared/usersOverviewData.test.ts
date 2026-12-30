import { describe, expect, it } from 'vitest'
import { activeQuery, bucketLabel, defaultVisible, lineValues, moment, type Series } from './usersOverviewData'

const line = (key: string, axis: Series['axis']): Series => ({ key, label: key, hint: '', axis, total: 0, data: [] })

describe('defaultVisible', () => {
  it('shows the people and the first figure of the app', () => {
    const series = [line('users', 'count'), line('active', 'people'), line('new', 'people'), line('Cards learned', 'count'), line('Lessons', 'count')]
    expect(defaultVisible(series)).toEqual(['active', 'new', 'Cards learned'])
  })

  it('shows everything when there is little to show', () => {
    expect(defaultVisible([line('users', 'count'), line('new', 'people')])).toEqual(['users', 'new'])
  })
})

describe('lineValues', () => {
  const drawn = (key: string, data: number[]): Series => ({ ...line(key, 'count'), data })

  it('draws each day as it is', () => {
    expect(lineValues(drawn('Cards learned', [2, 0, 3]), false)).toEqual([2, 0, 3])
  })

  it('adds the days up when cumulative', () => {
    expect(lineValues(drawn('Cards learned', [2, 0, 3]), true)).toEqual([2, 2, 5])
  })

  it('leaves all users alone: it is a running total already', () => {
    expect(lineValues(drawn('users', [10, 12, 12]), true)).toEqual([10, 12, 12])
  })
})

describe('labels', () => {
  it('names an hour by its time and leaves a day', () => {
    expect(bucketLabel('2026-12-09T14')).toBe('14:00')
    expect(bucketLabel('2026-12-09')).toBe('2026-12-09')
  })

  it('shows a moment to the minute, and a day or hour as far as it is known', () => {
    expect(moment('2026-12-09T14:03:22.123')).toBe('2026-12-09 14:03')
    expect(moment('2026-12-09T14')).toBe('2026-12-09 14:00')
    expect(moment('2026-12-09')).toBe('2026-12-09')
    expect(moment(null)).toBe('—')
  })
})

describe('activeQuery', () => {
  it('asks for one page of the period', () => {
    expect(activeQuery({ period: '7', sort: 'Cards learned', dir: 'desc', page: 2 })).toBe(
      'period=7&sort=Cards+learned&dir=desc&skip=50&limit=25',
    )
  })
})
