import type { ViewProps } from "../../../sections";
import { useResolvedCssVar } from "../../../lib/theme";
import { useLearnAnalytics } from "./hooks/useLearnAnalytics";
import { LearnTabExerciseCharts } from "./LearnTabExerciseCharts";

/** Analytics → Learning: exercises over time and by local pattern. */
export function LearnTab({ nav }: ViewProps) {
  const chartForegroundColor = useResolvedCssVar("--app-text", "#e8eaef");
  const analytics = useLearnAnalytics(chartForegroundColor);

  return <LearnTabExerciseCharts {...analytics} nav={nav} />;
}
