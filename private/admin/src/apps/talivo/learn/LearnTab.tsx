import { useResolvedCssVar } from "../../../lib/theme";
import { useLearnAnalytics } from "./hooks/useLearnAnalytics";
import { LearnTabExerciseCharts } from "./LearnTabExerciseCharts";

export function LearnTab() {
  const chartForegroundColor = useResolvedCssVar("--app-text", "#e8eaef");
  const analytics = useLearnAnalytics(chartForegroundColor);

  return <LearnTabExerciseCharts {...analytics} />;
}
