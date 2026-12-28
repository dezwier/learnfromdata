# Learn from Data

Home for [learnfromdata.ai](https://learnfromdata.ai) and the data artifacts published from it.

| Folder | What |
| --- | --- |
| [`website/`](website/) | Astro studio site for learnfromdata.ai, including the `/talivo` and `/mesozoica` product and legal pages. Deployed on Railway. |
| [`artifacts/`](artifacts/) | Standalone data pages published as Claude artifacts. |
| [`artifacts/budget/`](artifacts/budget/) | European government budgets explorer (revenue and spending by category, 1995–2026). |
| [`artifacts/neural-net/`](artifacts/neural-net/) | Interactive explainer of how a neural network learns: live training, one neuron, layers as matrix multiplication, backpropagation. |
| [`artifacts/dog-breeds/`](artifacts/dog-breeds/) | Dog Breeds: a conv net names the breed of a dog photo (upload or URL, via the image proxy in `private/platform`) and shows what gave it away as a heatmap. Two networks trained on Stanford Dogs, one from scratch and one fine-tuned EfficientNet-B0, both run in the browser with ONNX Runtime Web; training curves, the architecture, and the training code and Colab notebook to reproduce it (`train/`). |
| [`artifacts/israel-palestine/`](artifacts/israel-palestine/) | Palestine and Israel, 1917–2026: timeline, land shares on real maps, the toll of each war, settlement growth. |
| [`artifacts/dino-tree/`](artifacts/dino-tree/) | Tree of Dinosaurs: Mesozoica's whole catalogue as a family tree through time, a radial overview, the rise and fall by lineage, and Mesozoica's art. Reads Mesozoica's public API live, through a cache in the site's nginx (`/dino-tree/`). |
| [`artifacts/pregnancy/`](artifacts/pregnancy/) | Baby, from planning to the first birthday: one timeline from three months before conception to one year after birth, opening at today, with two tracks (the baby, drawn live as it grows; the preparations: medicines, food, scans, vaccines, things to get, the hospital bag), lists, hormones, measurements, warning signs, labour. Generic for visitors (one date, kept in the browser). The same files are served at `private.learnfromdata.ai/baby/` next to a journal ([`private/baby/`](private/baby/)): signed in, a family keeps photos, notes, to-dos and blood values on the timeline and shares them with a partner. After editing a `.js` file, raise the `?v=` on its imports and in `index.html`. Tests: `node --test artifacts/pregnancy/tests/timeline.test.mjs`. |
| [`artifacts/brain/`](artifacts/brain/) | The Brain: a real human brain in 3D to turn, open up and read. 46 parts with what they do, eight signal journeys played on the brain (see and catch, pain, speech, fear, memory, body clock, sleep, reward), then neurons, messenger chemicals, learning, consciousness and myths. The model (`meshes.bin`, `meshes.json`) is built from FreeSurfer's fsaverage template by `build_meshes.py`; three.js from a CDN. After editing `app.js`, `brain.js` or `content.js`, raise the `?v=` on their imports. |
| [`artifacts/architecture/`](artifacts/architecture/) | Anatomy of an App: the nine questions every app answers, as one system diagram (people's devices, front door, backend, memory, AI, reaching people; then build & ship, watch & steer, trust) with arrows for what passes between them, flows that play on the diagram, what it costs, rules of thumb and a glossary. Logos from Simple Icons (`logos.py`). |
| [`artifacts/health/`](artifacts/health/) | Health Viewer: open your Apple Health `export.zip` and see heart, movement and sleep as charts, read in the browser and never uploaded. Visitors see a demo; opening your own export needs the site login (`private.learnfromdata.ai/session`, like Accounting and Code Analysis), and its daily totals stay in that browser (IndexedDB) until you remove them or visit signed out. The demo is the maker's own data (`demo.json`, rebuilt with `node artifacts/health/build_demo.mjs ~/Downloads/export.zip`). |
| [`apps.json`](apps.json) | The studio's apps, listed once: name, repo, Railway project, API, admin, folders. Read by App Monitoring, Code Analysis, the admin, the site and CI; after editing, `python3 scripts/sync_apps.py` updates the copies. |
| [`shared/`](shared/) | What the apps have in common, and what is shared yet ([`shared/README.md`](shared/README.md)). |
| [`shared/account/`](shared/account/) | The account spec every app follows ([`SPEC.md`](shared/account/SPEC.md)) and `lfd_account`, the shared Flutter package for sign-in, linking, password, email and deletion. |
| [`private/`](private/) | Apps at `private.learnfromdata.ai`, behind Sign in with Google (`private/auth/`). First one: `private/accounting/` (Yuki books). Also the services behind public pages: Usage (`private/platform/`). Two are open to everyone, with a demo for visitors and your own data once signed in: [Accounting](https://private.learnfromdata.ai/accounting/) (`private/accounting/`, your Yuki or Exact Online books) and [Code Analysis](https://private.learnfromdata.ai/code/) (`private/code/`, your GitHub repos). Both have Stripe billing built in, switched off ([`shared/billing/`](shared/billing/SPEC.md)). |

## Website

```bash
cd website
npm ci
npm run dev       # local dev server
npm run build     # static build into website/dist
```

Deployment, domains and the `/talivo/admin` proxy are described in [`website/README.md`](website/README.md).

## Budget artifact

```bash
cd artifacts/budget
python3 fetch_data.py   # refresh data.json from Eurostat + European Commission
```

Then commit and push: the site redeploys with the new data at learnfromdata.ai/artifacts/budget/ and in the homepage Artifacts section. Republish the Claude artifact too if you use it. See [`artifacts/budget/README.md`](artifacts/budget/README.md).
