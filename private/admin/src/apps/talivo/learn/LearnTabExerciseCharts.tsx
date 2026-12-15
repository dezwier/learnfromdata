import type { ReactNode } from "react";
import { ChartStatus } from "../../../components/ChartStatus";
import { Bar, Line } from "react-chartjs-2";
import type { Breakdown } from "../lib/contracts/adminLearnAnalyticsContract";
import { MultiSelectDropdown } from "../../../components/MultiSelectDropdown";
import { FilterSidebar } from "../../../components/FilterSidebar";
import { formatExerciseTypeLabel } from "../lib/exerciseTypeLabels";
import type { LearnAnalyticsState } from "./hooks/useLearnAnalytics";

export function LearnTabExerciseCharts(a: LearnAnalyticsState & { switcher?: ReactNode }) {
  const {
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
  } = a;

  return (
      <section className="learn-chapter learn-chapter--exercises">
        <div className="analytics learn-layout">
          <FilterSidebar>
            {a.switcher}
            <div className="learn-filters-stack">
              <div className="learn-filter-field">
                <span>From</span>
                <input
                  type="date"
                  value={from}
                  onChange={(e) => setFrom(e.target.value)}
                />
              </div>
              <div className="learn-filter-field">
                <span>To</span>
                <input
                  type="date"
                  value={to}
                  onChange={(e) => setTo(e.target.value)}
                />
              </div>
              <MultiSelectDropdown
                title="Exercise types"
                loading={dimLoading}
                emptyText="No types"
                allSummary="All types"
                options={exerciseTypes.map((t) => ({
                  value: t,
                  label: formatExerciseTypeLabel(t),
                }))}
                selected={selectedTypes}
                onChange={setSelectedTypes}
              />
              <MultiSelectDropdown
                title="Target languages"
                loading={dimLoading}
                emptyText="No languages"
                allSummary="All languages"
                options={languages.map((lang) => ({
                  value: lang.language_code,
                  label: `${lang.language_name} (${lang.language_code})`,
                }))}
                selected={selectedLangs}
                onChange={setSelectedLangs}
              />
            </div>
          </FilterSidebar>

          <div className="learn-charts-main">
            <section className="panel">
              <div className="chart-panel-header">
                <div className="chart-panel-header-text">
                  <h2>Exercises over time</h2>
                  <p className="muted">
                    Exercises completed per day (by end time), or a running
                    total.
                  </p>
                </div>
                <button
                  type="button"
                  className="btn"
                  onClick={() => void lineQuery.refetch()}
                >
                  Refresh
                </button>
              </div>
              <div className="chart-panel-controls">
                <label>
                  <input
                    type="checkbox"
                    checked={cumulative}
                    onChange={(e) => setCumulative(e.target.checked)}
                  />
                  Cumulative
                </label>
              </div>
              <div className="chart-wrap">
                <ChartStatus loading={lineLoading} error={lineErr}>
                  <Line
                    data={lineData}
                    options={{
                      responsive: true,
                      maintainAspectRatio: false,
                      plugins: {
                        legend: { display: false },
                      },
                      scales: {
                        x: { grid: { display: false } },
                        y: { beginAtZero: true, grid: { display: false } },
                      },
                    }}
                  />
                </ChartStatus>
              </div>
            </section>

            <section className="panel learn-hour-panel">
              <div className="chart-panel-header">
                <div className="chart-panel-header-text">
                  <h2>Exercises by local pattern</h2>
                  <p className="muted">
                    Buckets use each learner’s profile timezone (UTC if unset).
                    Choose time of day, weekday, calendar day, or day-of-year.
                  </p>
                </div>
                <button
                  type="button"
                  className="btn"
                  onClick={() => void hourQuery.refetch()}
                >
                  Refresh
                </button>
              </div>
              <div className="chart-panel-controls">
                <label className="learn-filter-select-label">
                  <span className="learn-filter-select-title">Breakdown</span>
                  <select
                    value={breakdown}
                    onChange={(e) => setBreakdown(e.target.value as Breakdown)}
                  >
                    <option value="time_of_day">Time of day</option>
                    <option value="weekday">Weekday</option>
                    <option value="day_of_month">Day of month</option>
                    <option value="day_of_year">Day of year</option>
                  </select>
                </label>
                {breakdown === "time_of_day" ? (
                  <label className="learn-filter-select-label">
                    <span className="learn-filter-select-title">
                      Granularity
                    </span>
                    <select
                      value={granularity}
                      onChange={(e) =>
                        setGranularity(e.target.value as "hour" | "half_hour")
                      }
                    >
                      <option value="hour">Hour</option>
                      <option value="half_hour">Half hour</option>
                    </select>
                  </label>
                ) : null}
              </div>

              <div className="chart-wrap chart-wrap-tall">
                {hourLoading ? (
                  <div className="chart-loading">
                    <p className="muted">Loading…</p>
                  </div>
                ) : hourErr ? (
                  <div className="chart-loading">
                    <p className="error">{hourErr}</p>
                  </div>
                ) : hourData ? (
                  <Bar data={barData} options={barOptions} />
                ) : null}
              </div>
            </section>
          </div>
        </div>
      </section>
  );
}
