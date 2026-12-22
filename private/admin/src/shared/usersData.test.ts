import { describe, expect, it } from 'vitest'
import { formatCell, runningTotal, usersQuery } from './usersData'

describe('usersQuery', () => {
  it('sends the picked filters, one param each', () => {
    const q = usersQuery({ search: '', sort: 'id', dir: 'asc', page: 0, filters: { Native: 'nl', Learning: '' } })
    expect(new URLSearchParams(q).getAll('filter')).toEqual(['Native=nl'])
  })

  it('builds the list query, leaving out an empty search', () => {
    expect(usersQuery({ search: '  ', sort: 'created_at', dir: 'desc', page: 0 })).toBe(
      'sort=created_at&dir=desc&skip=0&limit=50',
    )
    expect(usersQuery({ search: 'ann lee', sort: 'email', dir: 'asc', page: 2 })).toBe(
      'search=ann+lee&sort=email&dir=asc&skip=100&limit=50',
    )
  })
})

describe('formatCell', () => {
  it('shows app columns readably', () => {
    expect(formatCell(null)).toBe('—')
    expect(formatCell(undefined)).toBe('—')
    expect(formatCell(true)).toBe('Yes')
    expect(formatCell(false)).toBe('No')
    expect(formatCell(12)).toBe('12')
    expect(formatCell(['nl', 'fr'])).toBe('nl, fr')
    expect(formatCell('fr')).toBe('fr')
  })
})

describe('runningTotal', () => {
  it('adds each day to the users before the range', () => {
    expect(runningTotal(10, [0, 2, 1])).toEqual([10, 12, 13])
    expect(runningTotal(0, [])).toEqual([])
  })
})
