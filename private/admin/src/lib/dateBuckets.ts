/** Default start date for line charts (first day shown / requested). */
export const LINE_CHART_DEFAULT_FROM = '2025-12-01'

export type DailyBucket = { date: string; count: number }

function addDays(d: Date, n: number): Date {
  const x = new Date(d)
  x.setDate(x.getDate() + n)
  return x
}

export function formatISODate(d: Date): string {
  return d.toISOString().slice(0, 10)
}

/** Ensure every calendar day in [from, to] has a bucket (0 if missing). */
export function fillBuckets(
  fromStr: string,
  toStr: string,
  buckets: DailyBucket[],
): DailyBucket[] {
  const byDate = new Map(buckets.map((b) => [b.date, b.count]))
  const start = new Date(fromStr + 'T00:00:00.000Z')
  const end = new Date(toStr + 'T00:00:00.000Z')
  const out: DailyBucket[] = []
  for (let d = new Date(start); d <= end; d = addDays(d, 1)) {
    const key = formatISODate(d)
    out.push({ date: key, count: byDate.get(key) ?? 0 })
  }
  return out
}

/** Running total over the same ordered buckets (cumulative within the selected range). */
export function cumulativeCounts(daily: number[]): number[] {
  let sum = 0
  return daily.map((c) => {
    sum += c
    return sum
  })
}
