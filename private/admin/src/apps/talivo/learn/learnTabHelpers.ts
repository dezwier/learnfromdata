import type {
  Breakdown,
  ExercisesByHourResponse,
  LanguageFeatureRow,
} from "../lib/contracts/adminLearnAnalyticsContract";

export type LearnLanguageOption = { language_code: string; language_name: string };

export type GrammarDimLang = {
  language_code: string;
  language_name: string;
  tagged_lemma_count: number;
};

export type LanguageFeatureXSort = "cefr" | "category" | "count";
export type LanguageFeatureReadMetric = "total_seconds" | "reader_count" | "favorite_count";

type LanguageFeatureSortedRow = LanguageFeatureRow & {
  step: number | null;
  cefr: string;
  category_key: string;
};

export type LanguageFeatureSortedChartContext = {
  sortedRows: LanguageFeatureSortedRow[];
  uniqueGroups: string[];
  colorByGroup: Map<string, string>;
  rowBackgroundColor: string[];
};

const WEEKDAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] as const;

function slotLabel(slot: number, granularity: "hour" | "half_hour"): string {
  if (granularity === "hour") return `${slot}:00`;
  const h = Math.floor(slot / 2);
  const minute = (slot % 2) * 30;
  return `${h}:${minute === 0 ? "00" : "30"}`;
}

export function bucketAxisLabel(
  breakdown: Breakdown,
  granularity: "hour" | "half_hour" | null,
  slot: number,
): string {
  if (breakdown === "time_of_day") return slotLabel(slot, granularity ?? "hour");
  if (breakdown === "weekday") return WEEKDAY_LABELS[slot] ?? "";
  return String(slot + 1);
}

export function dedupeLanguages(rows: LearnLanguageOption[]): LearnLanguageOption[] {
  const seen = new Set<string>();
  const out: LearnLanguageOption[] = [];
  for (const r of rows) {
    if (seen.has(r.language_code)) continue;
    seen.add(r.language_code);
    out.push(r);
  }
  return out;
}

export function dedupeGrammarLanguages(rows: GrammarDimLang[]): GrammarDimLang[] {
  const byCode = new Map<string, GrammarDimLang>();
  for (const r of rows) {
    const prev = byCode.get(r.language_code);
    const count = r.tagged_lemma_count ?? 0;
    if (!prev) {
      byCode.set(r.language_code, {
        language_code: r.language_code,
        language_name: r.language_name,
        tagged_lemma_count: count,
      });
    } else {
      prev.tagged_lemma_count = Math.max(prev.tagged_lemma_count, count);
    }
  }
  return [...byCode.values()].sort((a, b) => {
    if (b.tagged_lemma_count !== a.tagged_lemma_count) return b.tagged_lemma_count - a.tagged_lemma_count;
    return a.language_code.localeCompare(b.language_code);
  });
}

export function errMessage(e: unknown): string {
  return e instanceof Error ? e.message : "Failed to load";
}

function compareLanguageFeatureStep(
  a: number | null | undefined,
  b: number | null | undefined,
): number {
  const sa = a ?? 1_000_000_000;
  const sb = b ?? 1_000_000_000;
  return sa - sb;
}

export function buildLanguageFeatureSortedChartContext(
  rows: LanguageFeatureRow[],
  xSort: LanguageFeatureXSort,
  groupColors: readonly string[],
  barGreen: string,
): LanguageFeatureSortedChartContext {
  const sortedRows: LanguageFeatureSortedRow[] = rows.map((r) => ({
    ...r,
    step: r.step ?? null,
    cefr: r.cefr ?? "",
    category_key: r.category_key ?? "",
  }));

  if (xSort === "count") {
    sortedRows.sort((a, b) => {
      if (b.lemma_count !== a.lemma_count) return b.lemma_count - a.lemma_count;
      return a.feature_name.localeCompare(b.feature_name);
    });
  } else if (xSort === "cefr") {
    sortedRows.sort((a, b) => {
      const c = a.cefr.localeCompare(b.cefr, undefined, { sensitivity: "base" });
      if (c !== 0) return c;
      const s = compareLanguageFeatureStep(a.step, b.step);
      if (s !== 0) return s;
      return a.feature_name.localeCompare(b.feature_name);
    });
  } else {
    sortedRows.sort((a, b) => {
      const c = a.category_key.localeCompare(b.category_key, undefined, { sensitivity: "base" });
      if (c !== 0) return c;
      const s = compareLanguageFeatureStep(a.step, b.step);
      if (s !== 0) return s;
      return a.feature_name.localeCompare(b.feature_name);
    });
  }

  const groupLabel = (r: LanguageFeatureSortedRow) =>
    xSort === "cefr" ? r.cefr.trim() || "—" : xSort === "category" ? r.category_key.trim() || "—" : "";

  const uniqueGroups =
    xSort === "count"
      ? []
      : [...new Set(sortedRows.map((r) => groupLabel(r)))].sort((a, b) =>
          a.localeCompare(b, undefined, { sensitivity: "base" }),
        );

  const colorByGroup = new Map<string, string>();
  uniqueGroups.forEach((g, i) => {
    colorByGroup.set(g, groupColors[i % groupColors.length]);
  });

  const rowBackgroundColor =
    xSort === "count" ? sortedRows.map(() => barGreen) : sortedRows.map((r) => colorByGroup.get(groupLabel(r))!);

  return { sortedRows, uniqueGroups, colorByGroup, rowBackgroundColor };
}

/** Labels "step. feature" for the language-feature bar charts. */
function languageFeatureLabels(context: LanguageFeatureSortedChartContext) {
  return context.sortedRows.map((r) => (r.step != null ? `${r.step}. ${r.feature_name}` : `—. ${r.feature_name}`));
}

/** Horizontal bars, one per feature, with a legend of the colour groups. */
function languageFeatureBarOptions(
  context: LanguageFeatureSortedChartContext,
  chartForegroundColor: string,
  xTitle?: string,
) {
  const { uniqueGroups, colorByGroup } = context;
  return {
    responsive: true as const,
    maintainAspectRatio: false as const,
    color: chartForegroundColor,
    indexAxis: "y" as const,
    plugins: {
      legend: {
        display: uniqueGroups.length > 0,
        position: "top" as const,
        labels: {
          color: chartForegroundColor,
          generateLabels: () =>
            uniqueGroups.map((g) => ({
              text: g,
              fillStyle: colorByGroup.get(g),
              strokeStyle: colorByGroup.get(g),
              fontColor: chartForegroundColor,
              lineWidth: 0,
              hidden: false,
              datasetIndex: 0,
            })),
        },
      },
    },
    scales: {
      x: {
        beginAtZero: true,
        grid: { display: false },
        ticks: { color: chartForegroundColor },
        ...(xTitle ? { title: { display: true, text: xTitle, color: chartForegroundColor } } : {}),
      },
      y: {
        grid: { display: false },
        ticks: {
          color: chartForegroundColor,
          autoSkip: false,
          crossAlign: "far" as const,
        },
      },
    },
  };
}

export function buildLanguageFeatureBarConfig(
  context: LanguageFeatureSortedChartContext,
  chartForegroundColor: string,
) {
  const { sortedRows, rowBackgroundColor } = context;
  return {
    data: {
      labels: languageFeatureLabels(context),
      datasets: [
        {
          label: "Lemmas",
          data: sortedRows.map((r) => r.lemma_count),
          backgroundColor: rowBackgroundColor,
        },
      ],
    },
    options: languageFeatureBarOptions(context, chartForegroundColor),
  };
}

export function buildLanguageFeatureReadBarConfig(
  context: LanguageFeatureSortedChartContext,
  readStatsByCatalogId: Map<number, { total_read_seconds: number; reader_count: number; favorite_count: number }>,
  readMetric: LanguageFeatureReadMetric,
  chartForegroundColor: string,
) {
  const { sortedRows, rowBackgroundColor } = context;
  const xValues = sortedRows.map((r) => {
    const s = readStatsByCatalogId.get(Number(r.grammar_catalog_id));
    if (!s) return 0;
    if (readMetric === "total_seconds") return s.total_read_seconds;
    if (readMetric === "reader_count") return s.reader_count;
    return s.favorite_count;
  });

  const datasetLabel =
    readMetric === "total_seconds" ? "Total read seconds" : readMetric === "reader_count" ? "Users who read" : "Article favorites";
  const xTitle =
    readMetric === "total_seconds"
      ? "Sum of user_grammar.total_read_seconds (all users, all article locales)"
      : readMetric === "reader_count"
        ? "Distinct users with total_read_seconds > 0 (any article locale for the feature)"
        : "Count of user_grammar rows with is_favorite (per user×article locale; all locales for the feature)";

  return {
    data: {
      labels: languageFeatureLabels(context),
      datasets: [{ label: datasetLabel, data: xValues, backgroundColor: rowBackgroundColor }],
    },
    options: languageFeatureBarOptions(context, chartForegroundColor, xTitle),
  };
}

export function buildExercisesBarData(hourData: ExercisesByHourResponse | null, stackedColors: readonly string[]) {
  if (!hourData) {
    return {
      labels: [] as string[],
      datasets: [] as { label: string; data: number[]; backgroundColor: string }[],
    };
  }
  const rows = hourData.buckets;
  return {
    labels: rows.map((_, i) => `t${i}`),
    datasets: [
      { label: "Success", data: rows.map((row) => row.success_count), backgroundColor: stackedColors[0] },
      { label: "Hint", data: rows.map((row) => row.hint_count), backgroundColor: stackedColors[1] },
      { label: "Fail", data: rows.map((row) => row.fail_count), backgroundColor: stackedColors[2] },
    ],
  };
}

export function buildExercisesBarOptions(hourData: ExercisesByHourResponse | null) {
  if (!hourData) {
    return {
      responsive: true as const,
      maintainAspectRatio: false as const,
      plugins: { legend: { position: "top" as const } },
      scales: {
        x: {
          stacked: true as const,
          grid: { display: false },
          ticks: { maxRotation: 45, minRotation: 0, autoSkip: true, maxTicksLimit: undefined as number | undefined },
        },
        y: { stacked: true as const, beginAtZero: true, grid: { display: false } },
      },
    };
  }

  const rows = hourData.buckets;
  const breakdown = hourData.breakdown;
  const granularity = hourData.granularity;
  const maxTicks =
    breakdown === "time_of_day"
      ? granularity === "half_hour"
        ? 24
        : undefined
      : breakdown === "day_of_year"
        ? 18
        : breakdown === "day_of_month"
          ? 16
          : undefined;
  const tickRotation = breakdown === "day_of_year" ? 65 : 45;

  return {
    responsive: true as const,
    maintainAspectRatio: false as const,
    plugins: { legend: { position: "top" as const } },
    scales: {
      x: {
        stacked: true as const,
        grid: { display: false },
        ticks: {
          maxRotation: tickRotation,
          minRotation: 0,
          autoSkip: true,
          maxTicksLimit: maxTicks,
          callback: (_tickVal: string | number, index: number) => {
            const row = rows[index];
            return row ? bucketAxisLabel(breakdown, granularity, row.slot) : "";
          },
        },
      },
      y: { stacked: true as const, beginAtZero: true, grid: { display: false } },
    },
  };
}
