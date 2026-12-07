import { describe, expect, it } from 'vitest'
import { describeValue, fieldText, groupItems, parseField, type ConfigItem } from './configData'

function item(type: ConfigItem['type'], group = 'App'): ConfigItem {
  return {
    key: 'k', label: 'Limit', description: '', type, group, default: null, value: null,
    custom: false, min: null, max: null, updated_at: null, updated_by: null,
  }
}

describe('groupItems', () => {
  it('keeps the order the app declares', () => {
    const groups = groupItems([item('int', 'App'), item('int', 'Quotas'), item('str', 'App')])
    expect(groups.map((g) => [g.group, g.items.length])).toEqual([['App', 2], ['Quotas', 1]])
  })
})

describe('parseField', () => {
  it('reads numbers, with a comma too, and refuses the rest', () => {
    expect(parseField(item('int'), ' 7 ')).toBe(7)
    expect(parseField(item('float'), '1,5')).toBe(1.5)
    expect(() => parseField(item('int'), '2.5')).toThrow('Limit: must be a whole number')
    expect(() => parseField(item('float'), '')).toThrow('Limit: not a number')
  })
  it('reads JSON and text', () => {
    expect(parseField(item('json'), '{"a": [1]}')).toEqual({ a: [1] })
    expect(() => parseField(item('json'), '{a}')).toThrow('Limit: not valid JSON')
    expect(parseField(item('str'), ' 1.4.0 ')).toBe('1.4.0')
  })
})

describe('fieldText and describeValue', () => {
  it('show values readably', () => {
    expect(fieldText(item('json'), { a: 1 })).toBe('{\n  "a": 1\n}')
    expect(fieldText(item('str'), null)).toBe('')
    expect(describeValue(null)).toBe('reset to default')
    expect(describeValue(false)).toBe('off')
    expect(describeValue('')).toBe('(empty)')
  })
})
