import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { adminQueryKeys } from "../../lib/adminQueryKeys";
import {
  getGrammarFeatureLemmaCounts,
  getGrammarFeatureReadStats,
  getGrammarLemmaDimensions,
  getGrammarPairOverview,
} from "../../lib/contracts/adminLearnAnalyticsContract";
import type { GrammarPairOverviewRow } from "../../lib/contracts/adminLearnAnalyticsContract";
import {
  chartLanguageFeatureGroupColors,
  chartTheme,
} from "../../../../lib/chartTheme";
import {
  buildLanguageFeatureBarConfig,
  buildLanguageFeatureReadBarConfig,
  buildLanguageFeatureSortedChartContext,
  errMessage,
  type LanguageFeatureReadMetric,
  type LanguageFeatureXSort,
} from "../../learn/learnTabHelpers";

export type GuidesPairSortKey =
  | "pair"
  | "cefr"
  | "user_count"
  | "read_count"
  | "catalog_state"
  | "lesson_count"
  | "article_count"
  | "quiz_article_count"
  | "quiz_question_count";

export function useGuidesAnalytics(chartForegroundColor: string) {
  const [selectedCefr, setSelectedCefr] = useState<string[]>([]);
  const [selectedNative, setSelectedNative] = useState<string[]>([]);
  const [selectedLearning, setSelectedLearning] = useState<string[]>([]);
  const [selectedModels, setSelectedModels] = useState<string[]>([]);
  // As on the Cards tab: rows of pairs nobody learns are hidden unless asked for.
  const [usersOnly, setUsersOnly] = useState(true);
  const [selectedPairKey, setSelectedPairKey] = useState("");
  const [selectedRowCefr, setSelectedRowCefr] = useState("");
  // Generation order (Talivo guide_queue): earlier CEFR, then most users, then most reads.
  const [pairSortKey, setPairSortKey] = useState<GuidesPairSortKey>("cefr");
  const [pairSortDir, setPairSortDir] = useState<"asc" | "desc">("asc");

  const [languageFeaturePrimaryOnly, setLanguageFeaturePrimaryOnly] = useState(false);
  const [languageFeatureCategory, setLanguageFeatureCategory] = useState("");
  const [languageFeatureXSort, setLanguageFeatureXSort] = useState<LanguageFeatureXSort>("cefr");
  const [languageFeatureReadMetric, setLanguageFeatureReadMetric] =
    useState<LanguageFeatureReadMetric>("total_seconds");

  const cefrKey = useMemo(() => [...selectedCefr].sort().join(","), [selectedCefr]);
  const nativeKey = useMemo(() => [...selectedNative].sort().join(","), [selectedNative]);
  const learningKey = useMemo(() => [...selectedLearning].sort().join(","), [selectedLearning]);
  const modelKey = useMemo(() => [...selectedModels].sort().join(","), [selectedModels]);

  const overviewQuery = useQuery({
    queryKey: adminQueryKeys.grammarPairOverview(cefrKey, nativeKey, learningKey, modelKey),
    queryFn: () =>
      getGrammarPairOverview({
        cefr: selectedCefr,
        nativeLanguages: selectedNative,
        learningLanguages: selectedLearning,
        models: selectedModels,
      }),
  });

  const languageFeatureDimQuery = useQuery({
    queryKey: adminQueryKeys.languageFeatureLemmaDimensions(),
    queryFn: async () => getGrammarLemmaDimensions(),
  });

  const overviewRows = useMemo(() => overviewQuery.data?.rows ?? [], [overviewQuery.data]);
  const resolvedRow = useMemo(() => {
    if (overviewQuery.isPending || !overviewQuery.isSuccess) {
      return null;
    }
    if (overviewRows.length === 0) return null;
    const pair = selectedPairKey.trim();
    const cefr = selectedRowCefr.trim().toUpperCase();
    const exact = overviewRows.find(
      (row) => row.pair_key === pair && row.cefr.toUpperCase() === cefr,
    );
    if (exact) return exact;
    const samePair = overviewRows.find((row) => row.pair_key === pair);
    return samePair ?? overviewRows[0];
  }, [
    overviewQuery.isPending,
    overviewQuery.isSuccess,
    overviewRows,
    selectedPairKey,
    selectedRowCefr,
  ]);

  const resolvedPairKey = resolvedRow?.pair_key ?? "";
  const resolvedCefr = resolvedRow?.cefr ?? "";
  const selectedPair = resolvedRow;

  const chartCefr = useMemo(
    () => (selectedCefr.length ? selectedCefr : resolvedCefr ? [resolvedCefr] : undefined),
    [selectedCefr, resolvedCefr],
  );
  const chartCefrKey = useMemo(
    () => [...(chartCefr ?? [])].sort().join(","),
    [chartCefr],
  );

  const languageFeatureGrammarQueriesEnabled =
    Boolean(resolvedPairKey) && (selectedPair?.lesson_count ?? 0) > 0;

  const languageFeatureCountsQuery = useQuery({
    queryKey: adminQueryKeys.languageFeatureLemmaCounts(
      resolvedPairKey,
      languageFeaturePrimaryOnly,
      chartCefrKey,
      languageFeatureCategory,
      modelKey,
    ),
    enabled: languageFeatureGrammarQueriesEnabled,
    queryFn: async () =>
      getGrammarFeatureLemmaCounts({
        language: resolvedPairKey,
        isPrimary: languageFeaturePrimaryOnly,
        cefr: chartCefr,
        category: languageFeatureCategory.trim() || undefined,
        models: selectedModels,
      }),
  });

  const languageFeatureReadStatsQuery = useQuery({
    queryKey: adminQueryKeys.languageFeatureReadStats(
      resolvedPairKey,
      chartCefrKey,
      languageFeatureCategory,
      modelKey,
    ),
    enabled: languageFeatureGrammarQueriesEnabled,
    queryFn: async () =>
      getGrammarFeatureReadStats({
        language: resolvedPairKey,
        cefr: chartCefr,
        category: languageFeatureCategory.trim() || undefined,
        models: selectedModels,
      }),
  });

  const sortedPairRows = useMemo(
    () =>
      sortPairRows(
        usersOnly ? overviewRows.filter((row) => row.user_count > 0) : overviewRows,
        pairSortKey,
        pairSortDir,
      ),
    [overviewRows, usersOnly, pairSortKey, pairSortDir],
  );

  const languageFeatureCefrLevels = overviewQuery.data?.cefr_levels ?? [];
  const nativeLanguages = overviewQuery.data?.native_languages ?? [];
  const learningLanguages = overviewQuery.data?.learning_languages ?? [];
  const catalogModels = overviewQuery.data?.models ?? [];
  const languageFeatureCategories = languageFeatureDimQuery.data?.categories ?? [];
  const languageFeatureRows = useMemo(
    () => languageFeatureCountsQuery.data?.rows ?? [],
    [languageFeatureCountsQuery.data],
  );

  const languageFeatureCountsLoading =
    overviewQuery.isPending ||
    (languageFeatureGrammarQueriesEnabled && languageFeatureCountsQuery.isPending);
  const languageFeatureCountsErr =
    languageFeatureGrammarQueriesEnabled && languageFeatureCountsQuery.isError
      ? errMessage(languageFeatureCountsQuery.error)
      : null;
  const languageFeatureReadStatsLoading =
    overviewQuery.isPending ||
    (languageFeatureGrammarQueriesEnabled && languageFeatureReadStatsQuery.isPending);
  const languageFeatureReadStatsErr =
    languageFeatureGrammarQueriesEnabled && languageFeatureReadStatsQuery.isError
      ? errMessage(languageFeatureReadStatsQuery.error)
      : null;

  const readStatsByCatalogId = useMemo(() => {
    const m = new Map<
      number,
      { total_read_seconds: number; reader_count: number; favorite_count: number }
    >();
    for (const r of languageFeatureReadStatsQuery.data?.rows ?? []) {
      m.set(Number(r.grammar_catalog_id), {
        total_read_seconds: r.total_read_seconds,
        reader_count: r.reader_count ?? 0,
        favorite_count: r.favorite_count ?? 0,
      });
    }
    return m;
  }, [languageFeatureReadStatsQuery.data?.rows]);

  const languageFeatureSortedChartContext = useMemo(
    () =>
      buildLanguageFeatureSortedChartContext(
        languageFeatureRows,
        languageFeatureXSort,
        [...chartLanguageFeatureGroupColors],
        chartTheme.barGreen,
      ),
    [languageFeatureRows, languageFeatureXSort],
  );

  const { languageFeatureBarData, languageFeatureBarOptions } = useMemo(() => {
    const config = buildLanguageFeatureBarConfig(
      languageFeatureSortedChartContext,
      chartForegroundColor,
    );
    return {
      languageFeatureBarData: config.data,
      languageFeatureBarOptions: config.options,
    };
  }, [languageFeatureSortedChartContext, chartForegroundColor]);

  const { languageFeatureReadBarData, languageFeatureReadBarOptions } = useMemo(() => {
    const config = buildLanguageFeatureReadBarConfig(
      languageFeatureSortedChartContext,
      readStatsByCatalogId,
      languageFeatureReadMetric,
      chartForegroundColor,
    );
    return {
      languageFeatureReadBarData: config.data,
      languageFeatureReadBarOptions: config.options,
    };
  }, [
    languageFeatureSortedChartContext,
    readStatsByCatalogId,
    languageFeatureReadMetric,
    chartForegroundColor,
  ]);

  const languageFeatureGrammarChartHeight = languageFeatureCountsLoading
    ? 380
    : Math.max(380, Math.min(2400, languageFeatureRows.length * 26 + 120));

  function togglePairSort(key: GuidesPairSortKey) {
    if (pairSortKey === key) {
      setPairSortDir((d) => (d === "asc" ? "desc" : "asc"));
      return;
    }
    setPairSortKey(key);
    setPairSortDir(key === "pair" || key === "cefr" ? "asc" : "desc");
  }

  return {
    selectedCefr,
    setSelectedCefr,
    selectedNative,
    setSelectedNative,
    selectedLearning,
    setSelectedLearning,
    selectedModels,
    setSelectedModels,
    usersOnly,
    setUsersOnly,
    resolvedPairKey,
    resolvedCefr,
    selectPairRow: (pairKey: string, cefr: string) => {
      setSelectedPairKey(pairKey);
      setSelectedRowCefr(cefr);
    },
    pairSortKey,
    pairSortDir,
    togglePairSort,
    languageFeaturePrimaryOnly,
    setLanguageFeaturePrimaryOnly,
    languageFeatureCategory,
    setLanguageFeatureCategory,
    languageFeatureXSort,
    setLanguageFeatureXSort,
    languageFeatureReadMetric,
    setLanguageFeatureReadMetric,
    overviewQuery,
    sortedPairRows,
    selectedPair,
    languageFeatureCefrLevels,
    nativeLanguages,
    learningLanguages,
    catalogModels,
    languageFeatureCategories,
    languageFeatureDimLoading: languageFeatureDimQuery.isPending,
    languageFeatureCountsQuery,
    languageFeatureReadStatsQuery,
    languageFeatureCountsLoading,
    languageFeatureCountsErr,
    languageFeatureReadStatsLoading,
    languageFeatureReadStatsErr,
    languageFeatureNoCatalogForPair: Boolean(selectedPair) && (selectedPair?.lesson_count ?? 0) === 0,
    languageFeatureGrammarChartHeight,
    languageFeatureBarData,
    languageFeatureBarOptions,
    languageFeatureReadBarData,
    languageFeatureReadBarOptions,
  };
}

export type GuidesAnalyticsState = ReturnType<typeof useGuidesAnalytics>;

const CEFR_ORDER = ["A1", "A2", "B1", "B2", "C1", "C2"];
const CATALOG_RANK: Record<string, number> = { current: 0, older: 1, missing: 2 };

function cefrRank(cefr: string): number {
  const index = CEFR_ORDER.indexOf(cefr.trim().toUpperCase());
  return index >= 0 ? index : 100;
}

export function pairRowKey(row: GrammarPairOverviewRow): string {
  return `${row.pair_key}:${row.cefr}`;
}

export function sortPairRows(
  rows: GrammarPairOverviewRow[],
  key: GuidesPairSortKey,
  dir: "asc" | "desc",
): GrammarPairOverviewRow[] {
  const sign = dir === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    let cmp = 0;
    if (key === "pair") {
      cmp = a.pair_key.localeCompare(b.pair_key);
    } else if (key === "catalog_state") {
      cmp = (CATALOG_RANK[a.catalog_state] ?? 2) - (CATALOG_RANK[b.catalog_state] ?? 2);
    } else if (key === "cefr") {
      cmp = cefrRank(a.cefr) - cefrRank(b.cefr);
      if (cmp === 0) cmp = a.cefr.localeCompare(b.cefr);
    } else {
      cmp = a[key] - b[key];
    }
    if (cmp !== 0) return cmp * sign;
    return comboTieBreak(a, b, key);
  });
}

function comboTieBreak(
  a: GrammarPairOverviewRow,
  b: GrammarPairOverviewRow,
  key: GuidesPairSortKey,
): number {
  if (key !== "user_count") {
    const users = b.user_count - a.user_count;
    if (users !== 0) return users;
  }
  if (key !== "read_count") {
    const reads = b.read_count - a.read_count;
    if (reads !== 0) return reads;
  }
  if (key !== "cefr") {
    const cefr = cefrRank(a.cefr) - cefrRank(b.cefr);
    if (cefr !== 0) return cefr;
  }
  if (key !== "pair") {
    const pair = a.pair_key.localeCompare(b.pair_key);
    if (pair !== 0) return pair;
  }
  return 0;
}

export function pairLabel(row: GrammarPairOverviewRow): string {
  return `${row.native_language_name} → ${row.learning_language_name}`;
}
