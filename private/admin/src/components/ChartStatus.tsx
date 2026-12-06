import type { ReactNode } from "react";

/** A chart, or in its place: a hint (`empty`), "Loading…", or the error. Checked in that order. */
export function ChartStatus({
  empty,
  loading,
  error,
  children,
}: {
  empty?: ReactNode;
  loading?: boolean;
  error?: ReactNode;
  children: ReactNode;
}) {
  const message = empty ? (
    <p className="muted">{empty}</p>
  ) : loading ? (
    <p className="muted">Loading…</p>
  ) : error ? (
    <p className="error">{error}</p>
  ) : null;
  return message ? <div className="chart-loading">{message}</div> : <>{children}</>;
}
