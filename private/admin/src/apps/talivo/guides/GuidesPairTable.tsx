import type { GrammarPairOverviewRow } from "../lib/contracts/adminLearnAnalyticsContract";
import { CatalogCell, GuideLegend, GuideRowButton, StateBar } from "./GuidesGenerate";
import type { GuideGenerateState } from "./guideRuns";
import type { GuidesAnalyticsState, GuidesPairSortKey } from "./hooks/useGuidesAnalytics";
import { pairLabel, pairRowKey } from "./hooks/useGuidesAnalytics";

const SORT_COLUMNS: { key: GuidesPairSortKey; label: string; className: string }[] = [
  { key: "pair", label: "Pair", className: "col-pair" },
  { key: "cefr", label: "CEFR", className: "col-cefr" },
  { key: "user_count", label: "Users", className: "col-num" },
  { key: "read_count", label: "Reads", className: "col-num" },
  { key: "catalog_state", label: "Catalog", className: "col-catalog" },
  { key: "lesson_count", label: "Lessons", className: "col-state" },
  { key: "quiz_article_count", label: "Quizzes", className: "col-state" },
  { key: "quiz_question_count", label: "Questions", className: "col-num col-questions" },
];

type GuidesPairTableProps = GuidesAnalyticsState & {
  gen: GuideGenerateState;
  /** Why the row buttons can't run (an older catalog generation is shown). */
  blocked?: string;
};

export function GuidesPairTable(a: GuidesPairTableProps) {
  const {
    overviewQuery,
    sortedPairRows,
    resolvedPairKey,
    resolvedCefr,
    selectPairRow,
    pairSortKey,
    togglePairSort,
    pairSortDir,
    gen,
    blocked,
  } = a;
  const textModel = overviewQuery.data?.text_model;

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
            Per native→learning pair and CEFR. Catalog: the pair&apos;s lesson list (its model on
            hover). ▶ makes a missing one, or remakes an older model&apos;s as a new lesson list:
            learners on the pair keep theirs, new learners get the new one, its lessons start missing. Users: learners at that level or later (an A2
            learner counts for A1). ▶ makes the row&apos;s missing lessons or quizzes, then
            those of an older model, in generation order (earlier CEFR, users, reads). Hover a
            pair for its names; select a row for its language features below.
          </p>
          <GuideLegend model={textModel} />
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
          <div className="table-wrap guides-pair-table-wrap">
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
                      gen={gen}
                      blocked={blocked}
                      textModel={textModel}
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
  gen,
  blocked,
  textModel,
}: {
  row: GrammarPairOverviewRow;
  selected: boolean;
  onSelect: () => void;
  gen: GuideGenerateState;
  blocked?: string;
  textModel?: string;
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
      <td className="col-pair" title={pairLabel(row)}>
        <span className="guides-pair-name">
          {row.native_language_code} → {row.learning_language_code}
        </span>
      </td>
      <td className="col-cefr">{row.cefr}</td>
      <td className="col-num">{row.user_count.toLocaleString()}</td>
      <td className="col-num">{row.read_count.toLocaleString()}</td>
      <td className="col-catalog">
        <CatalogCell row={row} model={textModel} gen={gen} blocked={blocked} />
      </td>
      <td className="col-state">
        <StateBar states={row.lessons} model={textModel} />
        <GuideRowButton row={row} kind="lessons" gen={gen} blocked={blocked} />
      </td>
      <td className="col-state">
        <StateBar states={row.quizzes} model={textModel} />
        <GuideRowButton row={row} kind="quizzes" gen={gen} blocked={blocked} />
      </td>
      <td className="col-num col-questions">{row.quiz_question_count.toLocaleString()}</td>
    </tr>
  );
}
