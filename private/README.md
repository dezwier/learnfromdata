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
| `admin/` | none: built into the website image (`learnfromdata-web`) | `private.learnfromdata.ai/admin/<app>/`: one admin for every app, see `shared/admin/SPEC.md` |
| `platform/` | `private-platform` | `private.learnfromdata.ai/admin/all/` and each app's Usage; public view at `learnfromdata.ai/usage/` |
| `code/` | `private-code` | public only: `learnfromdata.ai/code/` (Code Analysis, lines of code over time), see `code/README.md` |

## Admin: one switcher over every app

First entry **All apps**: App Monitoring, usage and cost of every app together, from `platform/`.
Then learnfromdata.ai itself and each app. For whichever is picked, two views by kind of cost, each
listing only the providers that app uses: **Hosting** (the default, `#hosting`: Railway, and Google
Cloud's non-AI services) and **AI Models** (`#ai`: OpenAI, and Google's AI services such as
Gemini and Vertex AI); and, for an app with an admin of its own, **Admin** (`#admin`). Every amount
is in euros. Old links (`#railway`, `#google`, `#openai`) land on the tab that holds them now.

**Usage is public** at `learnfromdata.ai/usage/<app>/` (and `/usage/all/`): the same switcher, Usage
only, from the platform's public view (no Railway bill, workspace or plan, no service ids, the
private services as one "Private apps" row, no Refresh). Signed in as an admin, it also shows the
Usage / Admin toggle, whose Admin goes to the private page below. Railway's bill and every app's
own admin stay behind the login.

`private.learnfromdata.ai/admin/<app>/` (page `website/src/pages/private/admin/[app].astro`, list
`adminApps` in `website/src/lib/private.ts`, both pages from `website/src/components/AppsSwitcher.astro`) shows the site's top bar, a switcher over the studio's
apps, and that app's admin UI in an iframe, or a placeholder (what exists, what is planned) while
it has none. One admin UI serves every app ([`admin/`](admin/)): the shared Users and Ops pages,
then the app's own pages.

- No login screen, no token or API key in the bundle, API calls to the same origin, site theme.
- nginx serves it at `/admin/<app>/app/` and forwards `/admin/<app>/api/` (and `/assets/`) to the
  app's API, after the login check, dropping the browser's own credentials and adding the API's
  client key and an **admin gateway key**. Writes must come from the private origin.
- The API trusts that key as one admin user (Talivo: `ADMIN_GATEWAY_KEY` and
  `ADMIN_GATEWAY_USER_EMAIL` on `FastAPI backend`, see `api/app/core/security.py`).
  `learnfromdata-web` references them as `TALIVO_ADMIN_GATEWAY_KEY` / `TALIVO_API_CLIENT_KEY`.

To bring the next app in (Mesozoica, Encyclopia, Cycle Travels), follow "Adding an app" in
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
