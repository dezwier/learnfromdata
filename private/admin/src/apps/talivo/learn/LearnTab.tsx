import type { ReactNode } from "react";
import { useResolvedCssVar } from "../../../lib/theme";
import { useLearnAnalytics } from "./hooks/useLearnAnalytics";
import { LearnTabExerciseCharts } from "./LearnTabExerciseCharts";

/** Talivo's Learning view on Analytics; `switcher` (Users / Learning) tops its sidebar. */
export function LearnTab({ switcher }: { switcher?: ReactNode }) {
  const chartForegroundColor = useResolvedCssVar("--app-text", "#e8eaef");
  const analytics = useLearnAnalytics(chartForegroundColor);

  return <LearnTabExerciseCharts {...analytics} switcher={switcher} />;
}
