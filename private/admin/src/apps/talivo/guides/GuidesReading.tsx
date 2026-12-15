import { useEffect, useState } from "react";
import { FilterSidebar } from "../../../components/FilterSidebar";
import { useResolvedCssVar } from "../../../lib/theme";
import type { ViewProps } from "../../../sections";
import { GuidesFilters } from "./GuidesFilters";
import { GuidesGrammarCharts } from "./GuidesGrammarCharts";
import { pairLabel, useGuidesAnalytics } from "./hooks/useGuidesAnalytics";

/** Analytics → Reading: how much the guides are read, per language feature of one pair. */
export function GuidesReading({ nav }: ViewProps) {
  const chartForegroundColor = useResolvedCssVar("--app-text", "#e8eaef");
  const a = useGuidesAnalytics(chartForegroundColor);
  // Most read first, and open on the most read pair until one is picked.
  const rows = a.sortedPairRows
    .filter((r) => r.lesson_count > 0)
    .sort((x, y) => y.read_count - x.read_count);
  const key = (r: { pair_key: string; cefr: string }) => `${r.pair_key}|${r.cefr}`;
  const [picked, setPicked] = useState(false);
  const top = rows[0];
  const { selectPairRow } = a;
  useEffect(() => {
    if (!picked && top) selectPairRow(top.pair_key, top.cefr);
  }, [picked, top, selectPairRow]);

  return (
    <div className="analytics learn-layout">
      <FilterSidebar nav={nav}>
        <GuidesFilters a={a}>
          <label className="learn-filter-field learn-filter-select-label">
            <span className="learn-filter-select-title">Pair</span>
            <select
              value={a.selectedPair ? key(a.selectedPair) : ""}
              disabled={rows.length === 0}
              onChange={(e) => {
                const [pair, cefr] = e.target.value.split("|");
                setPicked(true);
                a.selectPairRow(pair, cefr);
              }}
            >
              {rows.map((r) => (
                <option key={key(r)} value={key(r)}>
                  {pairLabel(r)} {r.cefr} · {r.read_count.toLocaleString()} reads
                </option>
              ))}
            </select>
          </label>
        </GuidesFilters>
      </FilterSidebar>
      <div className="learn-charts-main">
        <GuidesGrammarCharts {...a} only="reading" />
      </div>
    </div>
  );
}
