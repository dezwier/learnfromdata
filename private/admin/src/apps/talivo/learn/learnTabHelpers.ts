import type {
  Breakdown,
  ExercisesByHourResponse,
} from "../lib/contracts/adminLearnAnalyticsContract";

export type LearnLanguageOption = { language_code: string; language_name: string };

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

export function errMessage(e: unknown): string {
  return e instanceof Error ? e.message : "Failed to load";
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
