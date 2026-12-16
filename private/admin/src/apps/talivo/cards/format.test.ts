import { describe, expect, it } from 'vitest'
import { byUsers, speakersShort } from './format'

describe('speakersShort', () => {
  it('rounds to billions, millions and thousands', () => {
    expect(speakersShort(1_100_000_000)).toBe('1.1B')
    expect(speakersShort(60_000_000)).toBe('60M')
    expect(speakersShort(5_300_000)).toBe('5.3M')
    expect(speakersShort(950_000)).toBe('950K')
    expect(speakersShort(0)).toBe('0')
  })
})

describe('byUsers', () => {
  it('puts more users first, then more speakers', () => {
    const rows = [
      { key: 'bs', users: 1, speakers: 2 },
      { key: 'ar', users: 1, speakers: 330 },
      { key: 'is', users: 2, speakers: 0 },
    ]
    expect(byUsers(rows, (r) => r.users, (r) => r.speakers).map((r) => r.key)).toEqual(['is', 'ar', 'bs'])
  })
})
