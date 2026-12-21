// Copies the standalone artifacts in ../artifacts/<slug>/ into public/artifacts/<slug>/embed/.
// The site page /artifacts/<slug>/ (src/pages/artifacts/[slug].astro) shows it in an iframe
// under the standard top bar.
//
// Each artifact's index.html is a page *fragment* (written for Claude artifacts, which
// add the document skeleton). Here we wrap it into a full document and add a small
// embed bridge: ?embed=1 blends the background into the host card, reports the page
// height to the parent (auto-sizing iframe), and follows the host site's theme.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const srcRoot = path.resolve(here, "../../artifacts");
const outRoot = path.resolve(here, "../public/artifacts");
const ARTIFACTS = ["budget", "neural-net", "llm", "israel-palestine", "dino-tree", "pregnancy", "architecture", "health", "dog-breeds", "brain"];
// Synced to /artifacts/<slug>/embed/ like ARTIFACTS, but with no card or site page until
// they are listed in src/lib/artifacts.ts (the page comes only from there).
const UNLISTED = [];
const ASSETS = [".json", ".csv", ".png", ".svg", ".jpg", ".webp", ".js"];
// Extra file types, only for the slugs that need them (all folder levels).
const EXTRA_ASSETS = { "dog-breeds": [".onnx", ".py", ".ipynb", ".txt"], brain: [".bin"] };
// Subfolders are copied recursively, except tests, caches and dotfiles.
const SKIP_DIRS = ["tests", "__pycache__", ".venv", "runs"];

if (!fs.existsSync(srcRoot)) {
  console.warn(`sync-artifacts: ${srcRoot} not found, skipping`);
  process.exit(0);
}

const bridge = `<style>
:root.lfd-embed{--bg:light-dark(#f3eee6,#07080b);--soft:light-dark(#ebe4d8,#121318);--rule:light-dark(#e0d8cb,#1f2026);--accs:light-dark(#f6e0dc,#2a1416)}
:root.lfd-embed body{background:transparent}
/* Same content width as the site header (.header-inner: max-width 80rem, 1.5rem padding).
   Artifacts lay out their sections as .band > .wrap. */
:root.lfd-embed .band,:root.lfd-embed .bar{padding-left:1.5rem!important;padding-right:1.5rem!important}
:root.lfd-embed .wrap{max-width:77rem!important}
.lfd-back{display:flex;align-items:center;gap:8px;padding:10px max(5vw,16px);font:500 13px/1.4 Inter,system-ui,sans-serif;color:var(--mut);background:var(--bg);border-bottom:1px solid var(--rule);text-decoration:none}
.lfd-back:hover{color:var(--ink)}
.lfd-back b{font-weight:600;color:var(--ink)}
</style>
<script>
(() => {
  const params = new URLSearchParams(location.search);
  const root = document.documentElement;
  let theme = params.get("theme");
  if (!theme) {
    try { theme = localStorage.getItem("lfd-theme"); } catch (e) {}
  }
  if (theme === "light" || theme === "dark") root.dataset.theme = theme;
  if (params.get("embed") !== "1" || window.parent === window) {
    // Full-screen page: a slim way back to the site.
    document.addEventListener("DOMContentLoaded", () => {
      const back = document.createElement("a");
      back.className = "lfd-back";
      back.href = "/#artifacts";
      back.innerHTML = "<span aria-hidden=\\"true\\">←</span><b>Learn from Data</b><span>Artifacts</span>";
      document.body.prepend(back);
    });
    return;
  }
  root.classList.add("lfd-embed");
  const host = location.origin;
  window.addEventListener("message", (e) => {
    if (e.origin !== host || !e.data || e.data.type !== "lfd-theme") return;
    if (e.data.theme === "light" || e.data.theme === "dark") root.dataset.theme = e.data.theme;
  });
  let last = 0;
  const report = () => {
    const h = Math.ceil(document.body.getBoundingClientRect().height);
    if (Math.abs(h - last) < 2) return;
    last = h;
    window.parent.postMessage({ type: "lfd-height", height: h }, host);
  };
  const start = () => {
    new ResizeObserver(report).observe(document.body);
    report();
  };
  if (document.body) start();
  else document.addEventListener("DOMContentLoaded", start);
  window.addEventListener("load", report);
})();
</script>`;

function wrap(fragment) {
  // Newer artifacts are complete documents: only add the favicon and the embed bridge.
  if (/^\s*<!doctype html/i.test(fragment)) {
    return fragment.replace(
      /<\/head>/i,
      `<link rel="icon" href="/favicon.svg" type="image/svg+xml">\n${bridge}\n</head>`,
    );
  }
  // Everything up to the first </style> (title, meta, font links, styles) goes in <head>.
  const cut = fragment.indexOf("</style>");
  const head = cut >= 0 ? fragment.slice(0, cut + 8) : "";
  const body = cut >= 0 ? fragment.slice(cut + 8) : fragment;
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<style>body{margin:0}[hidden]{display:none!important}img{max-width:100%}</style>
${head.trim()}
${bridge}
</head>
<body>
${body.trim()}
</body>
</html>
`;
}

function copyDir(src, out, top, assets) {
  fs.mkdirSync(out, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const name = entry.name;
    if (name.startsWith(".")) continue;
    const from = path.join(src, name);
    if (entry.isDirectory()) {
      if (!SKIP_DIRS.includes(name)) copyDir(from, path.join(out, name), false, assets);
    } else if (top && name === "index.html") {
      fs.writeFileSync(path.join(out, name), wrap(fs.readFileSync(from, "utf8")));
    } else if (assets.includes(path.extname(name))) {
      fs.copyFileSync(from, path.join(out, name));
    }
  }
}

fs.rmSync(outRoot, { recursive: true, force: true });
for (const slug of [...ARTIFACTS, ...UNLISTED]) {
  copyDir(path.join(srcRoot, slug), path.join(outRoot, slug, "embed"), true, [...ASSETS, ...(EXTRA_ASSETS[slug] ?? [])]);
  console.log(`sync-artifacts: ${slug} -> public/artifacts/${slug}/`);
}
