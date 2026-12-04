# Private apps

Apps only I can open, at `learnfromdata.ai/private/`. Each one runs as its own Railway
service in the website's project, with **no public domain**: the website's nginx reaches
it over Railway private networking, and only after a login check.

| Folder | Railway service | URL |
| --- | --- | --- |
| `auth/` | `private-auth` | `/private/` (Sign in with Google, logout, list of apps) |
| `accounting/` | `private-accounting` | `/private/accounting/` |

## Who gets in

Anyone can sign in with Google (top bar, **Log in**). Only the addresses in `PRIVATE_ADMINS`
(now just `dewaele.desire@gmail.com`) see and open the private apps; everyone else is simply
signed in, with nothing private shown.

1. **Log in** goes to `/private/login?next=<page>`, which sends you to Google. Google sends you
   back to `/private/auth/google/callback`; the login service swaps the code for an ID token
   and checks it (issuer, audience, expiry, nonce, verified email), with a one-time `state`.
2. It then sets a signed session cookie: 12 hours, `HttpOnly`, `Secure`, `SameSite=Lax`, path `/private`.
3. nginx (`website/nginx.conf`) asks `private-auth` at `/private/_check` (`auth_request`) before
   every request to a private app: 204 for admins, 401 signed out (to the login), 403 for anyone else.
4. nginx then proxies to the app with an `X-Private-Gate` header. The app refuses every
   request without it, so other services on the private network cannot use it either.

The homepage asks `/private/session` who is signed in; admins get the private apps added to
the web apps, with card images that `private-auth` serves to admins only.

Secrets live only in Railway variables, never in git:

- `private-auth`: `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `PRIVATE_SESSION_KEY`, `PRIVATE_ADMINS`
- `private-accounting`: `PRIVATE_GATE_SECRET`, `YUKI_ACCESS_KEY`, `YUKI_REGION`
- `learnfromdata-web`: `PRIVATE_GATE_SECRET` (same value as on `private-accounting`)

The Google OAuth client lives in Google Cloud project `learnfromdata` (APIs & Services >
Clients), type Web application, with redirect URI
`https://learnfromdata.ai/private/auth/google/callback`. A new `PRIVATE_SESSION_KEY` signs
everyone out; adding an address to `PRIVATE_ADMINS` gives it the private apps.

## Add a private app

1. Put it in `private/<name>/` with a Dockerfile; make it check `X-Private-Gate` like `accounting/app/main.py`.
2. Create a Railway service (root directory `/private/<name>`, watch `/private/<name>/**`,
   no public domain, private endpoint `private-<name>`).
3. Copy the `/private/accounting/` block in `website/nginx.conf` and the upstream lines in `website/start.sh`.
4. Add it to `APPS` in `auth/app.py`, and to `website/src/lib/private.ts` for its page under the top bar.

## Run locally

```bash
cd private/accounting && make install && make run   # http://127.0.0.1:8000, no login locally
cd private/auth && pip install -r requirements.txt pytest httpx && pytest -q
```
