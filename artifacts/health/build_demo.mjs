// Builds demo.json, the page's demo, from an Apple Health export.zip:
//   node build_demo.mjs ~/Downloads/export.zip
// Same parser as the page (health-core.js), so the demo is what an upload would show.
// Only per-day totals and averages end up in demo.json, no raw records.
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const { parse } = createRequire(import.meta.url)("./health-core.js");
const file = process.argv[2];
if (!file) {
  console.error("usage: node build_demo.mjs path/to/export.zip");
  process.exit(1);
}
const blob = await fs.openAsBlob(file);
Object.defineProperty(blob, "name", { value: path.basename(file) });
const t0 = Date.now();
let shown = -1;
const out = await parse(blob, (f, n) => {
  const pct = Math.floor(f * 100);
  if (pct !== shown) {
    shown = pct;
    process.stdout.write(`\r${pct}%  ${n.toLocaleString()} records`);
  }
});
const json = JSON.stringify(out);
fs.writeFileSync(path.join(here, "demo.json"), json);
console.log(`\n${out.first} to ${out.last}, ${out.records.toLocaleString()} records, ${Object.keys(out.series).length} series, ${out.workouts.length} workouts, ${(json.length / 1024).toFixed(0)} KB in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
