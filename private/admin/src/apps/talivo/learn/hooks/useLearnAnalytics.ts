import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { adminQueryKeys } from "../../lib/adminQueryKeys";
import {
  getExerciseDimensions,
  getExercisesByHour,
  getExercisesOverTime,
} from "../../lib/contracts/adminLearnAnalyticsContract";
import type { Breakdown } from "../../lib/contracts/adminLearnAnalyticsContract";
import {
  cumulativeCounts,
  fillBuckets,
  formatISODate,
  LINE_CHART_DEFAULT_FROM,
} from "../../../../lib/dateBuckets";
import { chartStackedPastel, chartTheme } from "../../../../lib/chartTheme";
import { formatExerciseTypeLabel } from "../../lib/exerciseTypeLabels";
import { normalizeStringList } from "../../lib/normalizeApiLists";
import {
  buildExercisesBarData,
  buildExercisesBarOptions,
  dedupeLanguages,
  errMessage,
} from "../learnTabHelpers";

export function useLearnAnalytics(chartForegroundColor: string) {
  void chartForegroundColor;
  const defaultTo = useMemo(() => formatISODate(new Date()), []);
  const [from, setFrom] = useState(LINE_CHART_DEFAULT_FROM);
  const [to, setTo] = useState(defaultTo);
  const [cumulative, setCumulative] = useState(true);

  const [breakdown, setBreakdown] = useState<Breakdown>("time_of_day");
  const [granularity, setGranularity] = useState<"hour" | "half_hour">("hour");

  const [selectedTypes, setSelectedTypes] = useState<string[]>([]);
  const [selectedLangs, setSelectedLangs] = useState<string[]>([]);

  const typesKey = useMemo(() => [...selectedTypes].sort().join(","), [selectedTypes]);
  const langsKey = useMemo(() => [...selectedLangs].sort().join(","), [selectedLangs]);

  const dimQuery = useQuery({
    queryKey: adminQueryKeys.exerciseDimensions(),
    queryFn: async () => {
      const d = await getExerciseDimensions();
      const types = normalizeStringList(d.exercise_types);
      const sortedTypes = [...new Set(types)].sort((a, b) =>
        formatExerciseTypeLabel(a).localeCompare(formatExerciseTypeLabel(b), undefined, {
          sensitivity: "base",
        }),
      );
      const langRows = Array.isArray(d.languages) ? d.languages : [];
      const langs = dedupeLanguages(langRows);
      return { exerciseTypes: sortedTypes, languages: langs };
    },
  });

  const lineQuery = useQuery({
    queryKey: adminQueryKeys.exercisesOverTime(from, to, typesKey, langsKey),
    queryFn: async () => {
      const data = await getExercisesOverTime({
        from,
        to,
        exerciseTypes: selectedTypes,
        languages: selectedLangs,
      });
      return fillBuckets(from, to, data.buckets);
    },
  });

  const hourQuery = useQuery({
    queryKey: adminQueryKeys.exercisesByHour(
      from,
      to,
      breakdown,
      breakdown === "time_of_day" ? granularity : "",
      typesKey,
      langsKey,
    ),
    queryFn: async () =>
      getExercisesByHour({
        from,
        to,
        breakdown,
        granularity: breakdown === "time_of_day" ? granularity : undefined,
        exerciseTypes: selectedTypes,
        languages: selectedLangs,
      }),
  });

  const exerciseTypes = dimQuery.data?.exerciseTypes ?? [];
  const languages = dimQuery.data?.languages ?? [];
  const dimLoading = dimQuery.isPending;

  const lineLoading = lineQuery.isPending;
  const lineErr = lineQuery.isError ? errMessage(lineQuery.error) : null;

  const hourData = hourQuery.data ?? null;
  const hourLoading = hourQuery.isPending;
  const hourErr = hourQuery.isError ? errMessage(hourQuery.error) : null;

  const lineData = useMemo(() => {
    const buckets = lineQuery.data ?? [];
    const labels = buckets.map((b) => b.date);
    const daily = buckets.map((b) => b.count);
    const data = cumulative ? cumulativeCounts(daily) : daily;
    return {
      labels,
      datasets: [
        {
          label: cumulative ? "Cumulative exercises" : "Exercises per day",
          data,
          borderColor: chartTheme.line.borderColor,
          backgroundColor: chartTheme.line.backgroundColor,
          tension: 0.15,
          fill: true,
        },
      ],
    };
  }, [lineQuery.data, cumulative]);

  const barData = useMemo(
    () => buildExercisesBarData(hourData, [...chartStackedPastel]),
    [hourData],
  );
  const barOptions = useMemo(() => buildExercisesBarOptions(hourData), [hourData]);

  return {
    from,
    setFrom,
    to,
    setTo,
    cumulative,
    setCumulative,
    breakdown,
    setBreakdown,
    granularity,
    setGranularity,
    selectedTypes,
    setSelectedTypes,
    selectedLangs,
    setSelectedLangs,
    exerciseTypes,
    languages,
    dimLoading,
    lineQuery,
    lineLoading,
    lineErr,
    lineData,
    hourQuery,
    hourData,
    hourLoading,
    hourErr,
    barData,
    barOptions,
  };
}

export type LearnAnalyticsState = ReturnType<typeof useLearnAnalytics>;
