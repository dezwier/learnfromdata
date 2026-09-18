# Learn from Data studio site

Static Astro site for `learnfromdata.ai`. Showcases Talivo, Mesozoica, the agent architecture
infographic, and the AI-in-your-organization workshop. Also hosts `/mesozoica` product and legal
pages. Talivo product, legal, and contact pages live in this app at `/talivo`. Production also mounts the admin SPA at `/talivo/admin` and Talivo Flutter web at `/talivo/app/`. Mesozoica Flutter web is proxied at `/mesozoica/app/`.

## Run locally

```bash
cd learnfromdata-web
npm install
npm run dev
```

## Build

```bash
cd learnfromdata-web
npm run build
```

## Store links

Edit [`src/lib/stores.ts`](src/lib/stores.ts):

- Talivo App Store and Play Store are live.
- Mesozoica App Store: paste the listing URL into `MESOZOICA_APP_STORE_URL`.
- Mesozoica Play Store stays empty until the listing exists (renders as Coming soon).

## Deploy

See [`docs/learnfromdata-web-deployment.md`](../docs/learnfromdata-web-deployment.md).
