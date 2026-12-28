# Private apps

Apps only I can open, on their own origin `private.learnfromdata.ai`, so no public page of the
site (artifacts, third-party scripts) ever runs alongside them. Each one runs as its own Railway
service in the website's Railway project (`learnfromdata`, apart from the apps it administers), with **no public domain**: the website's nginx (its second
`server` block, for that host name) reaches it over Railway private networking, and only after
a login check. Old `learnfromdata.ai/private/...` links redirect there.

| Folder | Railway service | URL |
| --- | --- | --- |
| `auth/` | `private-auth` | `private.learnfromdata.ai/login`, `/logout`, `/session`, `/denied` |
| `accounting/` | `private-accounting` | `private.learnfromdata.ai/accounting/`: open to everyone (demo company for visitors, own Yuki once signed in), see `accounting/README.md` |
| `admin/` | none: built into the website image (`learnfromdata-web`) | `private.learnfromdata.ai/admin/<app>/`: Admin, one for every app, see `shared/admin/SPEC.md` |
| `platform/` | `private-platform` | App Monitoring: `private.learnfromdata.ai/monitoring/<app>/`, admins only (hidden from the public for now) |
| `code/` | `private-code` | `private.learnfromdata.ai/code/` (Code Analysis, lines of code over time), admins only for now, see `code/README.md` |
| `bank/` | `private-bank` | `private.learnfromdata.ai/bank/`: your KBC accounts (Enable Banking), admins only, see `bank/README.md` |
| `baby/` | `private-baby` | `private.learnfromdata.ai/baby/`: the Baby timeline (`artifacts/pregnancy/`, the same files as the public artifact), open to everyone; signed in, a family's own journal on it (photos, notes, to-dos, blood values, shared with a partner), see `baby/README.md` |
| `rides/` | none: static files in the website image (`learnfromdata-web`) | `private.learnfromdata.ai/rides/`: Ride Map, open to everyone (an example rider's travels for visitors, their own Cycle Travels rides once signed in), see `rides/README.md` |

## App Monitoring and Admin: two apps

Both switch between the studio's apps with the same strip (`website/src/components/AppStrip.astro`,
list `studioApps` in `website/src/lib/private.ts`), but they are separate apps, each with its own
card on the homepage.

**App Monitoring** (`website/src/components/MonitoringView.astro`): what each app uses and costs,
from `platform/`. First **All apps**, then learnfromdata.ai itself and each app; three views by kind
of cost, each listing only the providers that app uses: **Hosting** (the default, `#hosting`:
Railway, and Google Cloud's non-AI services), **Storage** (`#storage`: Cloudflare R2, the apps' media) and **AI Models** (`#ai`: OpenAI, and Google's AI
services such as Gemini and Vertex AI). Every amount is in euros. Old links (`#railway`,
`#google`, `#openai`) land on the tab that holds them now. The first view, and the default, **Status** (`#status`), shows what
each app runs where: Railway deployments per environment against their branch, whether each service
answers, CI on main, what waits for `make promote`, and the mobile app's version and release tags.

- At `private.learnfromdata.ai/monitoring/<app>/` (and `/monitoring/all/`), behind the login, for
  `PRIVATE_ADMINS` only (it was public; hidden for now): Railway's bill and every service by name,
  no provider ids, always from the platform's cache (no Refresh). Old links
  (`learnfromdata.ai/monitoring/...`, `/usage/...`, `/hub/...`) redirect there. Its homepage card
  shows only when signed in as an admin (`APPS` in `auth/app.py`), like Code Analysis, Admin and Bank.

**Admin** (`website/src/components/AdminView.astro`, page `website/src/pages/private/admin/[app].astro`):
only at `private.learnfromdata.ai/admin/<app>/`, behind the login, for `PRIVATE_ADMINS` only. Its
card on the homepage comes from `private-auth`'s `/session`, so nobody else ever sees it. A strip
over the apps that have an admin (`adminApps`: those with `admin` in `studioApps`), and that
app's admin UI in an iframe. `/admin/` opens Talivo's; old `/admin/all/` and
`/admin/learnfromdata/` links go to App Monitoring, as do old `#hosting` and `#ai` hashes.
One admin UI serves every app ([`admin/`](admin/)): the shared Users and Ops pages,
then the app's own pages.

- No login screen, no token or API key in the bundle, API calls to the same origin, site theme.
- nginx serves it at `/admin/<app>/app/` and forwards `/admin/<app>/api/` (and `/assets/`) to the
  app's API, after the login check, dropping the browser's own credentials and adding the API's
  client key and an **admin gateway key**. Writes must come from the private origin.
- The API trusts that key as one admin user (Talivo: `ADMIN_GATEWAY_KEY` and
  `ADMIN_GATEWAY_USER_EMAIL` on `FastAPI backend`, see `api/app/core/security.py`).
  `learnfromdata-web` references them as `TALIVO_ADMIN_GATEWAY_KEY` / `TALIVO_API_CLIENT_KEY`.

To bring a new app in, follow "Adding an app" in
`shared/admin/SPEC.md`.

## Who gets in

Anyone can sign in with Google (top bar, **Log in**). Only the addresses in `PRIVATE_ADMINS`
(now just `dewaele.desire@gmail.com`) see and open the private apps; everyone else is simply
signed in, with nothing private shown.

1. **Log in** goes to `private.learnfromdata.ai/login?next=<page>`, which sends you to Google.
   Google sends you back to `/auth/google/callback`; the login service swaps the code for an ID
   token and checks it (issuer, audience, expiry, nonce, verified email), with a one-time `state`.
   `next` may only be a page of learnfromdata.ai or of the private origin.
2. It then sets a signed session cookie on the private host only (no `Domain`, so
   learnfromdata.ai never gets it): 12 hours, `HttpOnly`, `Secure`, `SameSite=Lax`.
3. nginx (`website/nginx.conf`) asks `private-auth` at `/_check` (`auth_request`) before
   every request to a private app: 204 for admins, 401 signed out (to the login), 403 for anyone else.
   Accounting is the exception: nginx asks `/_who` instead, which never blocks and only names the
   signed-in user, passed on as `X-User-Email`.
4. nginx then proxies to the app with an `X-Private-Gate` header. The app refuses every
   request without it, so other services on the private network cannot use it either, and
   refuses changes (POST etc.) whose `Origin` is not the private origin.

Every page of the site asks `private.learnfromdata.ai/session` (CORS, only from learnfromdata.ai)
who is signed in; admins get the private apps added to the homepage's web apps, with card images
that `private-auth` serves to admins only. The light/dark choice is a cookie on `learnfromdata.ai`
(`lfd-theme`, not secret), so both origins share it; links carry no `?theme=`.

Secrets live only in Railway variables, never in git:

- `private-auth`: `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `PRIVATE_SESSION_KEY`, `PRIVATE_ADMINS`
- `private-accounting`: `PRIVATE_GATE_SECRET`, `ACCOUNTING_SECRET` (Fernet key for users' Yuki keys), and a volume on `/data` (users connect their own Yuki key in the app)
- `private-baby`: `PRIVATE_GATE_SECRET`, optionally `BABY_SEED`, and a volume on `/data` (journals and photos)
- `private-bank`: `PRIVATE_GATE_SECRET`, `ENABLEBANKING_APP_ID`, `ENABLEBANKING_PRIVATE_KEY`, and a volume on `/data`
- `learnfromdata-web`: `PRIVATE_GATE_SECRET` (same value as on `private-accounting`)

The Google OAuth client lives in Google Cloud project `learnfromdata` (APIs & Services >
Clients), type Web application, with redirect URI
`https://private.learnfromdata.ai/auth/google/callback`. A new `PRIVATE_SESSION_KEY` signs
everyone out; adding an address to `PRIVATE_ADMINS` gives it the private apps.

## Add a private app

1. Put it in `private/<name>/` with a Dockerfile; make it check `X-Private-Gate` like `accounting/app/main.py`.
2. Create a Railway service (root directory `/private/<name>`, watch `/private/<name>/**`,
   no public domain, private endpoint `private-<name>`).
3. Copy the `/accounting/` locations in the private `server` of `website/nginx.conf` and the upstream lines in `website/start.sh`.
4. Add it to `APPS` in `auth/app.py`, and to `website/src/lib/private.ts` for its page under the top bar.

## Run locally

```bash
cd private/accounting && make install && make run   # http://127.0.0.1:8000, no login locally
cd private/auth && pip install -r requirements.txt pytest httpx && pytest -q
```
