import type { GrammarPairOverviewRow } from "../lib/contracts/adminLearnAnalyticsContract";
import type { GuidesAnalyticsState, GuidesPairSortKey } from "./hooks/useGuidesAnalytics";
import { pairLabel, pairRowKey } from "./hooks/useGuidesAnalytics";

const SORT_COLUMNS: { key: GuidesPairSortKey; label: string; className: string }[] = [
  { key: "pair", label: "Language pair", className: "col-pair" },
  { key: "cefr", label: "CEFR", className: "col-cefr" },
  { key: "user_count", label: "Users", className: "col-num" },
  { key: "read_count", label: "Reads", className: "col-num" },
  { key: "lesson_count", label: "Lessons", className: "col-num" },
  { key: "article_count", label: "Articles", className: "col-num" },
  { key: "quiz_article_count", label: "Articles covered", className: "col-num" },
  { key: "quiz_question_count", label: "Quiz questions", className: "col-num" },
];

export function GuidesPairTable(a: GuidesAnalyticsState) {
  const {
    overviewQuery,
    sortedPairRows,
    resolvedPairKey,
    resolvedCefr,
    selectPairRow,
    pairSortKey,
    togglePairSort,
    pairSortDir,
  } = a;

  const err = overviewQuery.isError
    ? overviewQuery.error instanceof Error
      ? overviewQuery.error.message
      : "Failed to load"
    : null;

  return (
    <section className="panel">
      <div className="chart-panel-header">
        <div className="chart-panel-header-text">
          <div className="chart-panel-header-title-row">
            <h2>Language pairs</h2>
            <button type="button" className="btn" onClick={() => void overviewQuery.refetch()}>
              Refresh
            </button>
          </div>
          <p className="muted">
            One row per native–learning pair and CEFR. Users are learners at that
            level or any later band on the pair (an A2 learner also counts for A1);
            reads, lessons, articles, and quizzes are for that same combo.
            Default order matches article and quiz generation: most users, then most
            reads, then earlier CEFR, then pair. Select a row to load language features
            for that pair and level below.
          </p>
        </div>
      </div>
      {err && <p className="error">{err}</p>}
      {overviewQuery.isPending ? (
        <p className="muted">Loading…</p>
      ) : (
        <>
          <p className="muted">
            {sortedPairRows.length} row{sortedPairRows.length === 1 ? "" : "s"}
          </p>
          <div className="table-wrap">
            <table className="data-table guides-pair-table">
              <thead>
                <tr>
                  {SORT_COLUMNS.map((col) => (
                    <th key={col.key} className={col.className}>
                      <button
                        type="button"
                        className="th-sort-btn"
                        onClick={() => togglePairSort(col.key)}
                      >
                        {col.label}
                        {pairSortKey === col.key ? (pairSortDir === "asc" ? " ▲" : " ▼") : ""}
                      </button>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {sortedPairRows.length === 0 ? (
                  <tr>
                    <td colSpan={SORT_COLUMNS.length}>
                      <span className="muted">No pair+level rows match these filters.</span>
                    </td>
                  </tr>
                ) : (
                  sortedPairRows.map((row) => (
                    <PairRow
                      key={pairRowKey(row)}
                      row={row}
                      selected={
                        row.pair_key === resolvedPairKey && row.cefr === resolvedCefr
                      }
                      onSelect={() => selectPairRow(row.pair_key, row.cefr)}
                    />
                  ))
                )}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}

function PairRow({
  row,
  selected,
  onSelect,
}: {
  row: GrammarPairOverviewRow;
  selected: boolean;
  onSelect: () => void;
}) {
  return (
    <tr
      className={selected ? "is-selected" : undefined}
      onClick={onSelect}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onSelect();
        }
      }}
      tabIndex={0}
      aria-selected={selected}
    >
      <td className="col-pair">
        <span className="guides-pair-name">{pairLabel(row)}</span>
        <span className="muted guides-pair-stem"> {row.pair_key}</span>
      </td>
      <td className="col-cefr">{row.cefr}</td>
      <td className="col-num">{row.user_count.toLocaleString()}</td>
      <td className="col-num">{row.read_count.toLocaleString()}</td>
      <td className="col-num">{row.lesson_count.toLocaleString()}</td>
      <td className="col-num">{row.article_count.toLocaleString()}</td>
      <td className="col-num">{row.quiz_article_count.toLocaleString()}</td>
      <td className="col-num">{row.quiz_question_count.toLocaleString()}</td>
    </tr>
  );
}
