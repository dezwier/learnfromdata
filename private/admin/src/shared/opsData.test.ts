import { describe, expect, it } from 'vitest'
import { formatDuration, queueRows, runState, ago, describeCron, jobLabel, paramField, paramText, paramValue, sameEntry, choicesWith, runLines } from './opsData'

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

describe('scheduled jobs', () => {
  it('describes common schedules in words', () => {
    expect(describeCron('*/15 * * * *')).toBe('Every 15 min')
    expect(describeCron('0 * * * *')).toBe('Hourly')
    expect(describeCron('30 * * * *')).toBe('Hourly at :30')
    expect(describeCron('0 */6 * * *')).toBe('Every 6 h at :00')
    expect(describeCron('15 0 * * *')).toBe('Daily 00:15')
    expect(describeCron('0 9 * * 0')).toBe('Sundays 09:00')
    expect(describeCron('0 9 * * 1-5')).toBe('Weekdays 09:00')
    expect(describeCron('0 4 1 * *')).toBe('Monthly, day 1, 04:00')
    expect(describeCron('0 4 * 2 *')).toBe('0 4 * 2 *')
  })

  it('labels ids and tells how long ago', () => {
    expect(jobLabel('grammar_article_quiz')).toBe('Grammar article quiz')
    const now = Date.parse('2026-12-07T12:00:00Z')
    expect(ago('2026-12-07T11:56:00', now)).toBe('4 min ago')
    expect(ago('2026-12-07T09:00:00+00:00', now)).toBe('3 h ago')
    expect(ago(null, now)).toBe('')
  })

  it('turns params into typed fields and back', () => {
    const topics = paramField('topics', null, ['A1 Vocab'])
    expect(topics).toMatchObject({ kind: 'list', nullable: true })
    expect(paramText(topics, ['A1 Vocab', 'B1'])).toBe('A1 Vocab, B1')
    expect(paramValue(topics, ' A1 Vocab , B1 ,')).toEqual(['A1 Vocab', 'B1'])
    expect(paramValue(topics, '')).toBeNull()
    const max = paramField('max_items', 100, 100)
    expect(max.kind).toBe('number')
    expect(paramValue(max, '250')).toBe(250)
    expect(() => paramValue(max, 'lots')).toThrow('max_items must be a number')
    expect(paramValue(paramField('dry_run', false, true), true)).toBe(true)
    const nested = paramField('limits', { a: 1 }, { a: 1 })
    expect(nested.kind).toBe('json')
    expect(paramValue(nested, '{"a": 2}')).toEqual({ a: 2 })
  })

  it('compares entries ignoring spacing', () => {
    expect(sameEntry({ enabled: true, schedule: '0  1 * * *', params: {} }, { enabled: true, schedule: '0 1 * * *', params: {} })).toBe(true)
    expect(sameEntry({ enabled: true, schedule: '0 1 * * *', params: { a: 1 } }, { enabled: true, schedule: '0 1 * * *', params: {} })).toBe(false)
  })
})

describe('choicesWith', () => {
  it('keeps a current value that is not among the choices', () => {
    const options = [{ value: 'A1.1 Vocab', label: 'A1.1 Vocab' }]
    expect(choicesWith(options, null)).toEqual(options)
    expect(choicesWith(options, ['A1.1 Vocab', '^A1 Vocab$'])).toEqual([...options, { value: '^A1 Vocab$', label: '^A1 Vocab$' }])
  })
})

describe('runLines', () => {
  it('puts when, state and duration first, then the summary lines', () => {
    const run = { started_at: '2026-12-14T01:00:05', duration_s: 75, summary: 'made 3 lemmas · failed 0\nnl: 2 new\n\nfr: 1 newer model' }
    expect(runLines(run, 'OK')).toEqual({
      head: '2026-12-14 01:00 UTC · OK · 1 min 15 s',
      lines: ['made 3 lemmas · failed 0', 'nl: 2 new', 'fr: 1 newer model'],
      table: null,
    })
    expect(runLines({ summary: null }, 'Running').lines).toEqual([])
  })
  it('reads the tab-separated lines as a table, the first its header', () => {
    const summary = 'made 4 lemmas · failed 1\nTopic\tLanguage\tMade\tFailed\tModel\nA1.1 Vocab\tnl\t4\t1\tgpt-x'
    const { lines, table } = runLines({ summary }, 'OK')
    expect(lines).toEqual(['made 4 lemmas · failed 1'])
    expect(table).toEqual({
      header: ['Topic', 'Language', 'Made', 'Failed', 'Model'],
      rows: [['A1.1 Vocab', 'nl', '4', '1', 'gpt-x']],
    })
  })
})
