import { describe, expect, it } from 'vitest'
import { formatDuration, queueRows, runState } from './opsData'

describe('queueRows', () => {
  it('one row per kind with every status, sorted, plus a total', () => {
    const { rows, total } = queueRows({ survey: { pending: 2, failed: 1 }, ensure: { running: 1, completed: 5 } })
    expect(rows.map((r) => r.kind)).toEqual(['ensure', 'survey'])
    expect(rows[1]).toEqual({ kind: 'survey', pending: 2, running: 0, completed: 0, failed: 1, cancelled: 0 })
    expect(total).toEqual({ kind: 'All', pending: 2, running: 1, completed: 5, failed: 1, cancelled: 0 })
  })
  it('no queue gives no rows', () => {
    expect(queueRows(null)).toEqual({ rows: [], total: null })
    expect(queueRows({})).toEqual({ rows: [], total: null })
  })
})

describe('runState', () => {
  it('reads a run', () => {
    expect(runState({ exit_code: 0, finished_at: 'x' })).toBe('ok')
    expect(runState({ exit_code: 2, finished_at: 'x' })).toBe('failed')
    expect(runState({ exit_code: null, finished_at: null })).toBe('running')
    expect(runState(null)).toBe('never')
  })
})

describe('formatDuration', () => {
  it('seconds, minutes, hours', () => {
    expect(formatDuration(null)).toBe('—')
    expect(formatDuration(3.4)).toBe('3 s')
    expect(formatDuration(125)).toBe('2 min 5 s')
    expect(formatDuration(7260)).toBe('2 h 1 min')
  })
})
