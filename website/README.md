# Learn from Data studio site

Static Astro site for `learnfromdata.ai`. It showcases Talivo, Mesozoica, the agent architecture infographic and the AI-in-your-organization workshop. It also hosts the `/talivo` and `/mesozoica` product, legal and contact pages. In production, `/talivo/admin` is forwarded to the Talivo admin service (see below).

## Run locally

```bash
cd website
npm ci
npm run dev
```

## Build

```bash
cd website
npm run build
```

## Homepage: apps and artifacts

The homepage has two card grids. Each card links to its own page.

**Apps** are listed in [`src/lib/apps.ts`](src/lib/apps.ts): name, status (`live`, `soon`, `dev`), tint colour, screenshots and store links.
- Talivo and Mesozoica have hand-built pages (`src/pages/talivo`, `src/pages/mesozoica`). Every other app gets a generated detail page from `src/pages/[app].astro`, using its `intro` and `features`.
- Talivo's page (`src/pages/talivo/index.astro`, styles `src/styles/talivo.css`) is the app and its **card shop** (`#shop`, `src/components/talivo/`): the A1.1 set in a walnut box, sold through the Talivo API's `/api/v1/shop` and Stripe Checkout (Talivo `docs/card-shop.md`). The page is static and says sold out; `src/lib/talivoShopClient.ts` asks the API what can be bought and swaps in the buy button. Its pictures (card faces, the walnut box) come from a card export: `python3 website/scripts/make-talivo-box.py <export.pdf>` (macOS).
- To add an app, add an entry and a logo in `public/work/logos/`.
- Apps without real screenshots can use drawn preview screens from `scripts/make-placeholder-screens.py` (`placeholderShots: true`). Real screenshots go through `scripts/make-store-shots.py`, which composes them in the store style (Cycle Travels and Encyclopia are made this way).

**Artifacts** are listed in [`src/lib/artifacts.ts`](src/lib/artifacts.ts). A card opens the artifact full screen at `/artifacts/<slug>/`.
- `npm run dev` and `npm run build` first run `scripts/sync-artifacts.mjs`. It copies `../artifacts/<slug>/` into `public/artifacts/<slug>/embed/` (git-ignored) and wraps the page fragment into a full document.
- `/artifacts/<slug>/` (`src/pages/artifacts/[slug].astro`) keeps the site top bar and fills the rest of the screen with the artifact in an iframe from `/artifacts/<slug>/embed/`. The artifact follows the top bar's theme toggle and scrolls on its own, so its sticky controls still work. It is also set to the header's content width (80rem with 1.5rem padding). For that, an artifact lays out its sections as `.band > .wrap`.
- Web app card pictures are each app's own visuals (paintings, photos, maps, charts) lifted off its page, one dark picture per app: with `npm run dev` running, `python3 scripts/make-webapp-thumbs.py [slug ...]` (needs Playwright with Chrome).
- To add an artifact, add its folder under `artifacts/`, its slug to `ARTIFACTS` in the sync script and to `SHOTS` in the thumbnail script, and an entry in `src/lib/artifacts.ts`.

## Store links

Edit [`src/lib/stores.ts`](src/lib/stores.ts):

- Talivo App Store and Play Store are live.
- Mesozoica App Store: paste the listing URL into `MESOZOICA_APP_STORE_URL`.
- Mesozoica Play Store stays empty until the listing exists (renders as Coming soon).

## Deploy (Railway)

| Path | Served by |
| --- | --- |
| `/` | this site |
| `/talivo`, `/talivo/privacy`, `/terms`, `/community`, `/delete-account`, `/delete-data`, `/shop-terms`, `/talivo/contact`, `/talivo/shop/thanks/` (Stripe returns there) | this site |
| `/mesozoica`, `/mesozoica/privacy`, `/terms`, `/delete-account`, `/delete-data`, `/mesozoica/contact` | this site |
| `/artifacts/<slug>/` | standalone data pages from `../artifacts/<slug>/`, copied in at build time by `scripts/sync-artifacts.mjs` |
| `/dino-tree/api/dinosaurs?offset=`, `/dino-tree/img/<w>/…` | Mesozoica's public catalogue and its art (scaled down by nginx's image filter on a loopback server), for the Tree of Dinosaurs artifact; cached in nginx, `MESOZOICA_API_UPSTREAM` in `start.sh` |
| `/monitoring/...`, `/usage/...`, `/hub/...` | redirect to App Monitoring on `private.learnfromdata.ai/monitoring/<app>/`, behind the login (admins only, hidden from the public for now); there the page is this site and `/monitoring/app/` is proxied to `private-platform` (see `../private/README.md`) |
| `/talivo/admin/` | redirects to the private admin, `private.learnfromdata.ai/admin/talivo/` |
| `/health` | nginx, returns `ok` |

### Service

- Railway project: `learnfromdata` (its own, apart from the apps), service `learnfromdata-web`, next to `private-auth`, `private-platform`, `private-bank`, `private-accounting` and `private-code`.
- Source: GitHub `dezwier/learnfromdata`, branch `main`, **root directory `/`** (repo root), Dockerfile path `website/Dockerfile`.
- Watch patterns `/website/**`, `/artifacts/**`, `/private/admin/**` and `/private/rides/**`, so pushing refreshed artifact data redeploys the site. The healthcheck is `/health`.
- These settings are in [`../.railway/railway.ts`](../.railway/railway.ts), with every other service of the project: change them there and run `railway config plan` / `apply`.

Variables:

- `PRIVATE_GATE_SECRET` (same value on `private-accounting` and `private-platform`), `TALIVO_API_CLIENT_KEY` and `TALIVO_ADMIN_GATEWAY_KEY`: see `private/README.md`.
- Optional: `PUBLIC_API_BASE_URL` (the contact form API, build time; default `https://archipelago-production.up.railway.app`) and the `*_UPSTREAM` overrides in `start.sh`.

The `admin-web` service in the same project builds `talivo/admin-web` (root `/admin-web`) for the admin gateway: `VITE_ADMIN_GATEWAY=1`, `VITE_BASE_PATH=/admin/talivo/app/`, `VITE_API_BASE_URL=/admin/talivo`, `PORT=8080`, and no API key. nginx reaches it at `admin-web.railway.internal:8080`.

### Custom domains

The service has both `learnfromdata.ai` and `www.learnfromdata.ai` attached. DNS lives in Namecheap → Advanced DNS. Keep the MX records and the SPF TXT record.

| Type | Host | Value |
| --- | --- | --- |
| CNAME / ALIAS | `@` | `abckp2yc.up.railway.app` |
| TXT | `_railway-verify` | `railway-verify=d103389ffb8982a1b4c6733783478d502a7c56fea9e15af77c230d92343cbc27` |
| CNAME | `www` | `qxsjg4a4.up.railway.app` |
| TXT | `_railway-verify.www` | `railway-verify=da73fd6f9d11bf5870eed6fceda2e87271d6a13709a0c0bd13ee1a2ed0201499` |

Namecheap cannot put a true CNAME on `@`. Use its ALIAS or CNAME Flattening record for the apex. The service is also reachable at `https://learnfromdata-web-production.up.railway.app`.

Do not attach `talivo.org`, `www.talivo.org` or `admin.talivo.org`. Keep `media.talivo.org` on Cloudflare R2.

### Talivo API settings this site relies on

- `CORS_ORIGINS` on the API service includes `https://learnfromdata.ai,https://www.learnfromdata.ai`. This is needed for admin login and the contact forms.
- Contact form email (`POST /api/v1/feedback`) needs `FEEDBACK_TO_EMAIL` and `FEEDBACK_FROM_EMAIL`, plus either `FEEDBACK_RESEND_API_KEY` or the `FEEDBACK_SMTP_*` settings.

### Local Docker smoke test

```bash
# from the repo root: the build context must include artifacts/
docker build -f website/Dockerfile -t learnfromdata-web .
docker run -p 8080:8080 -e PORT=8080 learnfromdata-web
```

Open `http://localhost:8080`, `/talivo/` and `/mesozoica/`. The admin (`private.learnfromdata.ai/admin/<app>/`) is built from `private/admin` into the image; run `npm run dev` there to work on it.
