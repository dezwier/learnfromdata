/**
 * JSON responses sometimes deserialize a single value where an array was expected,
 * or proxies alter list shapes. Never iterate a string with Set (that splits into characters).
 */
export function normalizeStringList(value: unknown): string[] {
  if (Array.isArray(value)) {
    return value.filter((x): x is string => typeof x === 'string')
  }
  if (typeof value === 'string') {
    return [value]
  }
  return []
}
