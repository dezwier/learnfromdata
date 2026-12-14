# Admin

One admin for every studio app, at `private.learnfromdata.ai/admin/<app>/` (spec:
[`shared/admin/SPEC.md`](../../shared/admin/SPEC.md)). React + TypeScript + Vite.

- `src/apps.tsx`: the apps, each with the path of its `lfd-admin` router and its own pages.
- `src/shared/`: the pages every app has: **Users**, **Ops**, **Config** and **Analytics** (they call `lfd-admin`).
- `src/apps/<app>/`: an app's own pages (Talivo: Cards, Learn, Guides, Report, Shop, Config).
- `src/lib/`: API calls, routing, theme, charts.

## How it's served

No service of its own: the website's Docker build (`website/Dockerfile`) builds this folder and
its nginx serves it, after the site's login (`PRIVATE_ADMINS` only):

- `/admin/_app/…`: the built files (Vite `base`).
- `/admin/<app>/app/<page>`: the page, shown in the iframe of the site's admin page (top bar,
  strip of the apps with an admin, `website/src/components/AdminView.astro`). The app comes from the address.
- `/admin/<app>/api/…` and `/admin/<app>/assets/…`: forwarded to that app's API, with its client
  key and admin gateway key added by nginx. The browser never holds a key or token.

So a change here goes live with the next deploy of the website (`learnfromdata-web`): its Railway watch paths are `/website/**`, `/artifacts/**`, `/private/admin/**` and `/private/rides/**`.

## Develop

```bash
npm install
cp .env.example .env   # per app: its API and the two keys nginx adds in production
npm run dev            # http://localhost:5173/admin/talivo/app/
npm test
npm run build
```

The dev server forwards `/admin/<app>/(api|assets)/` to `ADMIN_DEV_<APP>_URL` with that app's
keys, as nginx does in production.
