# Code Analysis

Keeping vibe-coded codebases in shape: every app's lines of code over time, and its code health
(dead code, duplication, longest files).
At [private.learnfromdata.ai/code/](https://private.learnfromdata.ai/code/) (short link
[learnfromdata.ai/code](https://learnfromdata.ai/code), page `website/src/pages/private/[slug].astro`),
the app in an iframe at `/code/app/`, served by nginx from the Railway service `private-code` (no
public domain, `X-Private-Gate`), with `X-User-Email` from the login, like Accounting.

## Who sees what

- **Visitors** (not logged in) see the studio's own apps (`app/apps.py`) as a demo, with a banner
  to log in.
- **The owner** (`CODE_OWNERS`, default dewaele.desire@gmail.com) sees those same apps as their own,
  and can add more repos under **Your repos**: they come after the studio's apps.
- **Anyone else signed in** (any Google account) adds GitHub repos under **Your repos**, up to
  `CODE_MAX_REPOS` (10): a public repo by `owner/name` or its link; a private one with a
  [fine-grained token](https://github.com/settings/personal-access-tokens/new) (that repo only,
  Contents read-only). GitHub is asked first with the user's own token, never the studio's, so
  nobody can add a repo they cannot read. Tokens are stored encrypted (`app/repos.py`, Fernet with
  `CODE_SECRET`, SQLite at `CODE_DB`) and never sent back. Each user's repos are cloned under
  `CODE_DIR/users/<user>/`, read every `CODE_USER_POLL_SECONDS` (15 min) while they visit, and
  removing a repo deletes its token and clone. Until a user adds a repo, they see the demo.
- **Your repos** lists every repo connected for the viewer: a link to it on GitHub, how it is read
  (the studio's token on every push, or the user's own), and how its last read went (up to date,
  reading, or the error). The owner sees the studio's apps there and can disconnect one for
  everyone (not read, not shown; `studio_off` in `CODE_DB`) and connect it again; a user removes
  their own repo, token and clone.
- **Billing**: `lfd-billing` ([`shared/billing/`](../../shared/billing/SPEC.md)) is built in but
  off, so everything is free.

- `GET /api/code?range=7d|30d|90d|1y|all`: per app, lines now and at the start of the range, a
  time series per category, lines added and removed, the biggest commits.
- `app/code.py` keeps a bare partial clone of each repo (`app/apps.py`; blobs over 256 kB left on
  GitHub) in `CODE_DIR` and reads `git log --numstat` along the default branch's first parents:
  summed from the first commit, that is the size of the code at any time, no database. Every file
  falls in one category per split: part (folder), language (extension), feature (words in the
  path, the rest "App-specific"). Lines as git counts them, blank lines included; lockfiles,
  generated and vendored files left out.
- `GET /api/health`: code health of each app at its newest commit (`app/health.py`, run once per
  new head after the history is read): dead code candidates (Dart files under `lib/` nothing
  imports; Python functions and classes vulture finds unused, minus routes, validators, framework
  hooks and names that appear in strings; "tests only" when only tests use them), duplicated
  blocks (8+ significant lines repeated in the same language, tests and migrations left out) and
  the longest files.
- New commits come in on GitHub push webhooks (`POST /api/github/webhook`, signed with
  `GITHUB_WEBHOOK_SECRET`; nginx passes `learnfromdata.ai/code/app/api/github/webhook` and the
  first URL the hooks got, `/usage/app/api/github/webhook`), and every 5 minutes as a fallback.

Variables: `GITHUB_TOKEN` (fine-grained, Contents read-only on the studio's private repos, only
ever used for the studio's apps), `GITHUB_WEBHOOK_SECRET`, `PRIVATE_GATE_SECRET` (same as the
website's), `CODE_SECRET` (Fernet key for users' tokens), `CODE_DB=/data/code.db` (volume on
`/data`), `PORT=8080`.

```bash
pip install -r requirements.txt pytest httpx
CODE_SYNC=0 python -m pytest -q
uvicorn app.main:app --reload   # clones into /tmp/lfd-code on first start
```
