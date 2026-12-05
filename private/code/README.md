# Code Analysis

Keeping vibe-coded codebases in shape: every app's lines of code over time, and its code health
(dead code, duplication, longest files).
Public at [learnfromdata.ai/code/](https://learnfromdata.ai/code/all/) (page
`website/src/pages/code/[app].astro`, the same app switcher as Usage), served by nginx at
`/code/app/` from the Railway service `private-code` (no public domain, `X-Private-Gate`).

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

Variables: `GITHUB_TOKEN` (fine-grained, Contents read-only on the private Talivo repo),
`GITHUB_WEBHOOK_SECRET`, `PRIVATE_GATE_SECRET` (same as the website's), `PORT=8080`.

```bash
pip install -r requirements.txt pytest httpx
CODE_SYNC=0 python -m pytest -q
uvicorn app.main:app --reload   # clones into /tmp/lfd-code on first start
```
