import { describe, expect, it } from "vitest";
import type { GrammarPairOverviewRow } from "../../lib/contracts/adminLearnAnalyticsContract";
import { sortPairRows } from "./useGuidesAnalytics";

function row(
  pair_key: string,
  partial: Partial<GrammarPairOverviewRow> = {},
): GrammarPairOverviewRow {
  const [native, learning] = pair_key.split("-");
  return {
    pair_key,
    native_language_code: native,
    native_language_name: native.toUpperCase(),
    learning_language_code: learning,
    learning_language_name: learning.toUpperCase(),
    cefr: "A1",
    user_count: 0,
    read_count: 0,
    lesson_count: 0,
    article_count: 0,
    quiz_article_count: 0,
    quiz_question_count: 0,
    ...partial,
  };
}

describe("sortPairRows", () => {
  const enIt = row("en-it", { user_count: 2, read_count: 0, lesson_count: 4 });
  const nlIt = row("nl-it", { user_count: 1, read_count: 4, lesson_count: 4 });
  const frIt = row("fr-it", { user_count: 1, read_count: 1, lesson_count: 4 });
  const rows = [frIt, enIt, nlIt];

  it("orders users then reads then CEFR then pair, matching crons", () => {
    expect(sortPairRows(rows, "user_count", "desc").map((r) => r.pair_key)).toEqual([
      "en-it",
      "nl-it",
      "fr-it",
    ]);
  });

  it("keeps users then pair code when sorting by reads", () => {
    const tiedReads = [
      row("fr-it", { user_count: 1, read_count: 3 }),
      row("nl-it", { user_count: 4, read_count: 3 }),
      row("en-it", { user_count: 2, read_count: 5 }),
    ];
    expect(sortPairRows(tiedReads, "read_count", "desc").map((r) => r.pair_key)).toEqual([
      "en-it",
      "nl-it",
      "fr-it",
    ]);
  });

  it("breaks pair ties with CEFR order", () => {
    const samePair = [
      row("en-lt", { cefr: "A2", user_count: 2, read_count: 18 }),
      row("en-lt", { cefr: "A1", user_count: 2, read_count: 20 }),
      row("en-am", { cefr: "A1", user_count: 2, read_count: 19 }),
    ];
    expect(
      sortPairRows(samePair, "user_count", "desc").map((r) => `${r.pair_key}:${r.cefr}`),
    ).toEqual(["en-lt:A1", "en-am:A1", "en-lt:A2"]);
  });

  it("puts earlier CEFR before pair code when users and reads tie", () => {
    const tied = [
      row("en-aa", { cefr: "A2", user_count: 2, read_count: 10 }),
      row("en-zz", { cefr: "A1", user_count: 2, read_count: 10 }),
    ];
    expect(
      sortPairRows(tied, "user_count", "desc").map((r) => `${r.pair_key}:${r.cefr}`),
    ).toEqual(["en-zz:A1", "en-aa:A2"]);
  });

  it("uses users then reads when another column ties", () => {
    expect(sortPairRows(rows, "lesson_count", "desc").map((r) => r.pair_key)).toEqual([
      "en-it",
      "nl-it",
      "fr-it",
    ]);
  });
});
