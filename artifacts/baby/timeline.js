// The timeline's rows, in days counted from the due date (0). Negative is before it: the last
// period is -280, conception -266. No dates here: the page adds the family's due date.
// A row covers [from, to). Pregnancy week N is days 7(N-1)..7N-1 from the last period.
export const LMP = -280, CONCEPTION = -266, START = CONCEPTION - 91, YEAR = 365;

export const PHASES = [
  ["before", "Before"], ["t1", "Trimester 1"], ["t2", "Trimester 2"], ["t3", "Trimester 3"],
  ["birth", "Birth"], ["m0", "0 to 3 months"], ["m4", "4 to 12 months"],
];

// birth: the day of birth counted from the due date (0 when unknown or on time).
export function buildRows(birth = 0) {
  birth = Math.max(-140, Math.min(14, Math.round(birth || 0)));  // 20 to 42 weeks
  const rows = [];
  [[START, -329, "pre3"], [-329, -301, "pre2"], [-301, LMP, "pre1"]].forEach(([from, to, id], i) =>
    rows.push({ id, kind: "pre", phase: "before", from, to, n: 3 - i }));
  for (let n = 1; n <= 42; n++) {
    const from = LMP + 7 * (n - 1);
    if (from >= birth && n > 1) break;
    rows.push({ id: "w" + n, kind: "preg", phase: n < 14 ? "t1" : n < 28 ? "t2" : "t3", from, to: Math.min(from + 7, birth), n });
  }
  rows.push({ id: "birth", kind: "birth", phase: "birth", from: birth, to: birth, n: 0 });
  for (let n = 1; n <= 12; n++) rows.push({ id: "pw" + n, kind: "post", unit: "week", phase: "m0", from: birth + 7 * (n - 1), to: birth + 7 * n, n });
  const month = (m) => birth + (m === 12 ? YEAR : Math.round(m * 30.4375));
  for (let n = 4; n <= 12; n++) rows.push({ id: "pm" + n, kind: "post", unit: "month", phase: "m4", from: n === 4 ? birth + 84 : month(n - 1), to: month(n), n });
  return rows;
}

// The row a day falls in (never the birth marker itself), or null outside the timeline.
export const rowAt = (rows, day) => rows.find((r) => r.to > r.from && day >= r.from && day < r.to) || null;

// "YYYY-MM-DD" <-> a day number (days since 1970, no time zones involved).
export const toDay = (s) => { const [y, m, d] = s.split("-").map(Number); return Math.round(Date.UTC(y, m - 1, d) / 864e5); };
export const fromDay = (n) => new Date(n * 864e5).toISOString().slice(0, 10);

// Where someone is, in words: weeks + days in pregnancy, weeks then months after birth.
export function ageText(day, birth = 0, born = false) {
  if (day < LMP) return "Before the pregnancy";
  if (!born || day < birth) { const d = day - LMP; return `${Math.floor(d / 7)} weeks${d % 7 ? " + " + (d % 7) + (d % 7 > 1 ? " days" : " day") : ""}`; }
  const d = day - birth;
  if (d === 0) return "Born today";
  if (d < 14) return d + (d > 1 ? " days" : " day") + " old";
  if (d < 84) return Math.floor(d / 7) + " weeks old";
  const m = Math.floor(d / 30.4375);
  return d >= YEAR ? "One year old" : m + " months old";
}
