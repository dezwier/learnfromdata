# Private apps

Apps only I can open, at `learnfromdata.ai/private/`. Each one runs as its own Railway
service in the website's project, with **no public domain**: the website's nginx reaches
it over Railway private networking, and only after a login check.

| Folder | Railway service | URL |
| --- | --- | --- |
| `auth/` | `private-auth` | `/private/` (login, logout, list of apps) |
| `accounting/` | `private-accounting` | `/private/accounting/` |

## How a request gets through

1. nginx (`website/nginx.conf`) gets `/private/accounting/...` and first asks
   `private-auth` at `/private/_check` (`auth_request`).
2. `private-auth` answers 204 only for a valid session cookie: signed, 12 hours, `HttpOnly`,
   `Secure`, `SameSite=Strict`, path `/private`. Otherwise nginx redirects to `/private/login`.
3. Login needs the password **and** a 6-digit code from an authenticator app (TOTP).
   5 wrong tries per address per 15 minutes, or 20 in total per hour, block further tries.
4. nginx then proxies to the app with an `X-Private-Gate` header. The app refuses every
   request without it, so other services on the private network cannot use it either.

Secrets live only in Railway variables, never in git:

- `private-auth`: `PRIVATE_PASSWORD_HASH`, `PRIVATE_TOTP_SECRET`, `PRIVATE_SESSION_KEY`
- `private-accounting`: `PRIVATE_GATE_SECRET`, `YUKI_ACCESS_KEY`, `YUKI_REGION`
- `learnfromdata-web`: `PRIVATE_GATE_SECRET` (same value as on `private-accounting`)

## Change the password, or sign out everywhere

```bash
python3 private/auth/setup.py                      # new password and new authenticator code
python3 private/auth/setup.py --keep-totp SECRET   # new password, same authenticator entry
```

Set the printed values on `private-auth` in Railway. A new `PRIVATE_SESSION_KEY` signs out
every session.

## Add a private app

1. Put it in `private/<name>/` with a Dockerfile; make it check `X-Private-Gate` like `accounting/app/main.py`.
2. Create a Railway service (root directory `/private/<name>`, watch `/private/<name>/**`,
   no public domain, private endpoint `private-<name>`).
3. Copy the `/private/accounting/` block in `website/nginx.conf` and the upstream lines in `website/start.sh`.
4. Add it to `APPS` in `auth/app.py`.

## Run locally

```bash
cd private/accounting && make install && make run   # http://127.0.0.1:8000, no login locally
cd private/auth && pip install -r requirements.txt pytest httpx && pytest -q
```
