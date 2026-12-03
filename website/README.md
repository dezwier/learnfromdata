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

## Artifacts section

The homepage "Artifacts" section embeds each page listed in [`src/lib/artifacts.ts`](src/lib/artifacts.ts) in an iframe. `npm run dev` and `npm run build` first run `scripts/sync-artifacts.mjs`. That script copies `../artifacts/<slug>/` into `public/artifacts/<slug>/` (which is git-ignored) and wraps the page fragment into a full document with a small embed bridge:

- `?embed=1` blends the page background into the card.
- The page reports its height to the host, so the iframe has no inner scrollbar.
- The page follows the site's light/dark toggle through `postMessage`.

To add an artifact, add its folder under `artifacts/`, its slug to `ARTIFACTS` in the sync script, and an entry in `src/lib/artifacts.ts`.

## Store links

Edit [`src/lib/stores.ts`](src/lib/stores.ts):

- Talivo App Store and Play Store are live.
- Mesozoica App Store: paste the listing URL into `MESOZOICA_APP_STORE_URL`.
- Mesozoica Play Store stays empty until the listing exists (renders as Coming soon).

## Deploy (Railway)

| Path | Served by |
| --- | --- |
| `/` | this site |
| `/talivo`, `/talivo/privacy`, `/terms`, `/community`, `/delete-account`, `/delete-data`, `/talivo/contact` | this site |
| `/mesozoica`, `/mesozoica/privacy`, `/terms`, `/delete-account`, `/delete-data`, `/mesozoica/contact` | this site |
| `/artifacts/<slug>/` | standalone data pages from `../artifacts/<slug>/`, copied in at build time by `scripts/sync-artifacts.mjs` |
| `/talivo/admin/` | proxied to the `admin-web` service (code in `dezwier/archipelago/admin-web`) |
| `/health` | nginx, returns `ok` |

### Service

- Railway project: Talivo (`reliable-spontaneity`), service `learnfromdata-web`.
- Source: GitHub `dezwier/learnfromdata`, branch `main`, **root directory `/`** (repo root), Dockerfile path `website/Dockerfile`.
- Watch patterns `/website/**` and `/artifacts/**`, so pushing refreshed artifact data redeploys the site. The healthcheck is `/health`.
- These settings live on the service. `website/railway.toml` only documents them.

Variables:

- `PUBLIC_API_BASE_URL=https://archipelago-production.up.railway.app` is the contact form API. It is set at build time.
- `ADMIN_UPSTREAM=http://admin-web.railway.internal:8080` is where `/talivo/admin/` is forwarded, over Railway private networking. The prefix is stripped. If private networking fails, set it to the admin service's public `https://…up.railway.app` URL.

The `admin-web` service in the same project builds `archipelago/admin-web` with `VITE_BASE_PATH=/talivo/admin/` and `PORT=8080`. Its `VITE_API_BASE_URL` and `VITE_API_CLIENT_KEY` reference this service's variables of the same name, so **keep `VITE_API_BASE_URL` and `VITE_API_CLIENT_KEY` on this service** even though the site doesn't use them.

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

Open `http://localhost:8080`, `/talivo/` and `/mesozoica/`. `/talivo/admin/` returns 502 locally unless `ADMIN_UPSTREAM` points to a reachable admin build.
