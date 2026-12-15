import { Bar } from "react-chartjs-2";
import type { GuidesAnalyticsState } from "./hooks/useGuidesAnalytics";
import { pairLabel } from "./hooks/useGuidesAnalytics";

/** The Language Features charts: lemmas per feature (Config → Guides) and article reading
 * (Analytics → Reading); `only` picks one. */
export function GuidesGrammarCharts(a: GuidesAnalyticsState & { only?: "lemmas" | "reading" }) {
  const {
    selectedPair,
    languageFeaturePrimaryOnly,
    setLanguageFeaturePrimaryOnly,
    languageFeatureReadMetric,
    setLanguageFeatureReadMetric,
    languageFeatureCountsQuery,
    languageFeatureReadStatsQuery,
    languageFeatureCountsLoading,
    languageFeatureCountsErr,
    languageFeatureReadStatsLoading,
    languageFeatureReadStatsErr,
    languageFeatureNoCatalogForPair,
    languageFeatureGrammarChartHeight,
    languageFeatureBarData,
    languageFeatureBarOptions,
    languageFeatureReadBarData,
    languageFeatureReadBarOptions,
  } = a;

  const pairTitle = selectedPair
    ? `${pairLabel(selectedPair)} ${selectedPair.cefr}`
    : "the selected pair";

  const pickHint = a.only === "reading" ? "Pick a pair in the filters." : "Select a language pair in the table.";

  return (
    <div className="learn-grammar-charts-row">
      {a.only !== "reading" && (
      <section className="panel learn-grammar-chart-panel">
        <div className="chart-panel-header">
          <div className="chart-panel-header-text">
            <div className="chart-panel-header-title-row">
              <h2>Lemmas per language feature</h2>
              <button
                type="button"
                className="btn"
                onClick={() => void languageFeatureCountsQuery.refetch()}
              >
                Refresh
              </button>
            </div>
            <p className="muted">
              Distinct tagged lemmas per catalog feature for {pairTitle} (learning language,
              non-empty term).
            </p>
          </div>
        </div>
        <div className="chart-panel-controls">
          <label className="learn-grammar-primary-label">
            <input
              type="checkbox"
              checked={languageFeaturePrimaryOnly}
              onChange={(e) => setLanguageFeaturePrimaryOnly(e.target.checked)}
            />
            Primary tags only
          </label>
        </div>
        <div
          className="chart-wrap learn-grammar-bar-chart-wrap"
          style={{ height: languageFeatureGrammarChartHeight }}
        >
          {languageFeatureCountsLoading ? (
            <div className="chart-loading">
              <p className="muted">Loading…</p>
            </div>
          ) : !selectedPair ? (
            <div className="chart-loading">
              <p className="muted">{pickHint}</p>
            </div>
          ) : languageFeatureNoCatalogForPair ? (
            <div className="chart-loading">
              <p className="muted">No grammar catalog for this pair at the selected CEFR.</p>
            </div>
          ) : languageFeatureCountsErr ? (
            <div className="chart-loading">
              <p className="error">{languageFeatureCountsErr}</p>
            </div>
          ) : (
            <Bar data={languageFeatureBarData} options={languageFeatureBarOptions} />
          )}
        </div>
      </section>
      )}
      {a.only !== "lemmas" && (
      <section className="panel learn-grammar-chart-panel">
        <div className="chart-panel-header">
          <div className="chart-panel-header-text">
            <div className="chart-panel-header-title-row">
              <h2>Article reading</h2>
              <button
                type="button"
                className="btn"
                onClick={() => void languageFeatureReadStatsQuery.refetch()}
              >
                Refresh
              </button>
            </div>
            <p className="muted">
              From user_grammar (all time): total reading time, readers, or how many user×article
              rows are marked favorite (sum across locales).
            </p>
          </div>
        </div>
        <div className="chart-panel-controls">
          <label className="learn-filter-field learn-filter-select-label">
            <span className="learn-filter-select-title">Reading chart</span>
            <select
              value={languageFeatureReadMetric}
              onChange={(e) => {
                const v = e.target.value;
                if (v === "total_seconds" || v === "reader_count" || v === "favorite_count") {
                  setLanguageFeatureReadMetric(v);
                }
              }}
            >
              <option value="total_seconds">Total reading time</option>
              <option value="reader_count">Number of users that read</option>
              <option value="favorite_count">Times articles favorited</option>
            </select>
          </label>
        </div>
        <div
          className="chart-wrap learn-grammar-bar-chart-wrap"
          style={{ height: languageFeatureGrammarChartHeight }}
        >
          {languageFeatureCountsLoading ? (
            <div className="chart-loading">
              <p className="muted">Loading…</p>
            </div>
          ) : !selectedPair ? (
            <div className="chart-loading">
              <p className="muted">{pickHint}</p>
            </div>
          ) : languageFeatureNoCatalogForPair ? (
            <div className="chart-loading">
              <p className="muted">No grammar catalog for this pair at the selected CEFR.</p>
            </div>
          ) : languageFeatureCountsErr ? (
            <div className="chart-loading">
              <p className="error">{languageFeatureCountsErr}</p>
            </div>
          ) : languageFeatureReadStatsLoading ? (
            <div className="chart-loading">
              <p className="muted">Loading…</p>
            </div>
          ) : languageFeatureReadStatsErr ? (
            <div className="chart-loading">
              <p className="error">{languageFeatureReadStatsErr}</p>
            </div>
          ) : (
            <Bar data={languageFeatureReadBarData} options={languageFeatureReadBarOptions} />
          )}
        </div>
      </section>
      )}
    </div>
  );
}
