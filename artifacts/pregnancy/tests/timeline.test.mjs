import assert from "node:assert/strict";
import { test } from "node:test";
import { buildRows, rowAt, toDay, fromDay, ageText, START } from "../timeline.js";

test("generic timeline: three months before conception to the first birthday, no gaps", () => {
  const rows = buildRows();
  assert.equal(rows[0].from, START);
  assert.equal(START, -357);
  assert.equal(rows.at(-1).to, 365);
  assert.equal(rows.filter((r) => r.kind === "preg").length, 40);
  const spans = rows.filter((r) => r.id !== "birth");
  spans.forEach((r, i) => { if (i) assert.equal(r.from, spans[i - 1].to, r.id); assert.ok(r.to > r.from, r.id); });
  assert.deepEqual(rows.map((r) => r.id).slice(0, 4), ["pre3", "pre2", "pre1", "w1"]);
  assert.equal(rows.find((r) => r.id === "pm4").from, 84);
});

test("a day finds its row", () => {
  const rows = buildRows();
  assert.equal(rowAt(rows, -280 + 84).id, "w13");       // 12 weeks + 0 days is the 13th week
  assert.equal(rowAt(rows, -280 + 83).id, "w12");
  assert.equal(rowAt(rows, -1).id, "w40");
  assert.equal(rowAt(rows, 0).id, "pw1");
  assert.equal(rowAt(rows, 100).id, "pm4");
  assert.equal(rowAt(rows, 364).id, "pm12");
  assert.equal(rowAt(rows, 365), null);
  assert.equal(rowAt(rows, -400), null);
});

test("an early birth cuts the pregnancy short and moves the first year with it", () => {
  const rows = buildRows(-17);   // 37 weeks + 4 days
  const preg = rows.filter((r) => r.kind === "preg");
  assert.equal(preg.at(-1).id, "w38");
  assert.equal(preg.at(-1).to, -17);
  assert.equal(rows.find((r) => r.id === "pw1").from, -17);
  assert.equal(rows.at(-1).to, 365 - 17);
});

test("a late birth adds weeks 41 and 42", () => {
  const rows = buildRows(9);
  assert.deepEqual(rows.filter((r) => r.kind === "preg").slice(-2).map((r) => [r.id, r.from, r.to]), [["w41", 0, 7], ["w42", 7, 9]]);
  assert.equal(rowAt(rows, 9).id, "pw1");
  assert.equal(buildRows(40).at(-1).to, 365 + 14);   // never past 42 weeks
});

test("days and words", () => {
  assert.equal(fromDay(toDay("2027-04-27")), "2027-04-27");
  assert.equal(toDay("2027-04-27") - toDay("2026-12-28"), 120);
  assert.equal(ageText(-120), "22 weeks + 6 days");
  assert.equal(ageText(-280 + 84), "12 weeks");
  assert.equal(ageText(3, 0, true), "3 days old");
  assert.equal(ageText(30, 0, true), "4 weeks old");
  assert.equal(ageText(200, 0, true), "6 months old");
  assert.equal(ageText(3, 0, false), "40 weeks + 3 days");
});
