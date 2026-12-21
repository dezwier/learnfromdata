import type { CardPair, CardsFilters, LemmaStats, StackRow } from '../lib/contracts/adminCardsContract'
import { byUsers } from './format'

/**
 * The lemma and card charts' rows. With several topics picked the API answers a row per language
 * (pair) and pack, in the order the nightly jobs and the generate buttons take them: languages
 * (pairs) with users first, then pack by pack, then more users. Otherwise (and from an API from
 * before that) a row per language (pair), most users first.
 */

export type ChartRow = StackRow & { topic_id?: number; topic?: string }

const inPack = (row: { topic?: string }, name: string) => (row.topic ? `${row.topic} · ${name}` : name)

export function lemmaChartRows(stats: LemmaStats | undefined): ChartRow[] {
  const packs = stats?.by_language_topic ?? []
  if (packs.length) {
    return packs.map((r) => ({ ...r, language: r.key, key: `${r.topic_id}:${r.key}`, name: inPack(r, String(r.name ?? r.key)) }))
  }
  return byUsers(
    stats?.by_language ?? [],
    (r) => r.users_native + r.users_learning,
    (r) => r.speakers ?? 0,
  ).map((r) => ({ ...r, language: r.key }))
}

/** Only pairs some user has: every lemma in every explanation language is far too many rows. */
export function pairChartRows(
  pairs: CardPair[] | undefined,
  packs: (CardPair & { topic_id: number; topic: string })[] | undefined,
  names: Record<string, string>,
): ChartRow[] {
  const name = (p: CardPair) => `${names[p.native] ?? p.native} → ${names[p.language] ?? p.language}`
  if (packs?.length) {
    return packs
      .filter((p) => p.users > 0)
      .map((p) => ({ ...p, key: `${p.topic_id}:${p.native}>${p.language}`, name: inPack(p, name(p)) }))
  }
  return byUsers(
    (pairs ?? []).filter((p) => p.users > 0).map((p) => ({ ...p, key: `${p.native}>${p.language}`, name: name(p) })),
    (r) => r.users,
  )
}

/** The level's filters narrowed to a chart row: its language (and native), and its pack if any. */
export function rowFilters(filters: CardsFilters, row: ChartRow): CardsFilters {
  return {
    ...filters,
    languages: [String(row.language)],
    ...(row.native == null ? {} : { natives: [String(row.native)] }),
    ...(row.topic_id == null ? {} : { topicIds: [row.topic_id] }),
  }
}
