// Copies the standalone artifacts in ../artifacts/<slug>/ into public/artifacts/<slug>/
// so the site serves them at /artifacts/<slug>/ and can embed them in an iframe.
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
const ARTIFACTS = ["budget"];
const ASSETS = [".json", ".csv", ".png", ".svg", ".jpg", ".webp"];

if (!fs.existsSync(srcRoot)) {
  console.warn(`sync-artifacts: ${srcRoot} not found, skipping`);
  process.exit(0);
}

const bridge = `<style>
:root.lfd-embed{--bg:light-dark(#fffaf2,#12110e);--soft:light-dark(#f6efe3,#1b1915);--rule:light-dark(#e9dfcf,#2a2620)}
:root.lfd-embed body{background:transparent}
</style>
<script>
(() => {
  const params = new URLSearchParams(location.search);
  const root = document.documentElement;
  const theme = params.get("theme");
  if (theme === "light" || theme === "dark") root.dataset.theme = theme;
  if (params.get("embed") !== "1" || window.parent === window) return;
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
  // Everything up to the first </style> (title, meta, font links, styles) goes in <head>.
  const cut = fragment.indexOf("</style>");
  const head = cut >= 0 ? fragment.slice(0, cut + 8) : "";
  const body = cut >= 0 ? fragment.slice(cut + 8) : fragment;
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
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

fs.rmSync(outRoot, { recursive: true, force: true });
for (const slug of ARTIFACTS) {
  const src = path.join(srcRoot, slug);
  const out = path.join(outRoot, slug);
  fs.mkdirSync(out, { recursive: true });
  for (const name of fs.readdirSync(src)) {
    const from = path.join(src, name);
    if (name === "index.html") {
      fs.writeFileSync(path.join(out, name), wrap(fs.readFileSync(from, "utf8")));
    } else if (ASSETS.includes(path.extname(name))) {
      fs.copyFileSync(from, path.join(out, name));
    }
  }
  console.log(`sync-artifacts: ${slug} -> public/artifacts/${slug}/`);
}
