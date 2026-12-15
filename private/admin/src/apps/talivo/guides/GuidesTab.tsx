import { FilterSidebar } from "../../../components/FilterSidebar";
import type { ViewProps } from "../../../sections";
import { GuidesFilters } from "./GuidesFilters";
import { useResolvedCssVar } from "../../../lib/theme";
import { GuidesGenerate } from "./GuidesGenerate";
import { NO_LATEST, useGuideSettings } from "./guideRuns";
import { GuidesGrammarCharts } from "./GuidesGrammarCharts";
import { GuidesPairTable } from "./GuidesPairTable";
import { useGuidesAnalytics } from "./hooks/useGuidesAnalytics";

/** Config → Guides: which lessons, quizzes and catalogs exist per pair, and runs to make more. */
export function GuidesTab({ nav }: ViewProps) {
  const chartForegroundColor = useResolvedCssVar("--app-text", "#e8eaef");
  const a = useGuidesAnalytics(chartForegroundColor);
  const overviewLoading = a.overviewQuery.isPending;
  const gen = useGuideSettings();

  return (
    <div className="analytics learn-layout">
      <FilterSidebar nav={nav}>
        <GuidesFilters a={a} />
      </FilterSidebar>

      <div className="learn-charts-main">
        <GuidesGenerate
          rows={a.sortedPairRows}
          loading={overviewLoading || a.overviewQuery.isFetching}
          natives={a.selectedNative}
          learning={a.selectedLearning}
          cefr={a.selectedCefr}
          catalogModels={a.selectedModels}
          textModel={a.overviewQuery.data?.text_model}
          gen={gen}
        />
        <GuidesPairTable {...a} gen={gen} blocked={a.selectedModels.length ? NO_LATEST : undefined} />
        <h2 className="learn-chapter-title">Language Features</h2>
        <GuidesGrammarCharts {...a} only="lemmas" />
      </div>
    </div>
  );
}
