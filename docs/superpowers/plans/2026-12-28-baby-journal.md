# Baby Journal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the pregnancy page into a timeline from 3 months before conception to the first birthday, with a shared journal for signed-in users.

**Architecture:** The page (`artifacts/pregnancy/`) is static ES modules, served generic at `learnfromdata.ai/artifacts/pregnancy/` and, with the journal, at `private.learnfromdata.ai/baby/app/`. A new service `private/baby/` (FastAPI, SQLite, photos on `/data`) sits behind nginx's `/_who` and the gate header, like Accounting.

**Tech Stack:** Plain HTML/CSS/JS modules (no build), FastAPI, sqlite3, Pillow, pytest, nginx.

**Spec:** `docs/superpowers/specs/2026-12-28-baby-journal-design.md`

## Global Constraints

- No personal data in git: the seed comes only from the `BABY_SEED` variable.
- The journal API is reachable only on the private origin; writes need `Origin: https://private.learnfromdata.ai`.
- Slug stays `pregnancy`; journal page is `/baby/`.
- Time unit: days relative to the due date (`due - 280` = last period, `due - 266` = conception).
- After editing a `.js` file of the page, raise the `?v=` on its imports.

## Review Focus

- A signed-in user who is in no journal: the page stays generic and offers "Start your journal".
- A second user reading or changing a journal they are not a member of: 404.
- An upload that is not an image, or over 15 MB: 400/413, nothing stored.
- Birth earlier or later than the due date: rows after birth follow the real birth date; pregnancy rows stop at the birth week.
- No date entered, signed out: the timeline shows without calendar dates and without a today marker.

---

### Task 1: Journal service

**Files:** Create `private/baby/{Dockerfile,requirements.txt,README.md}`, `private/baby/app/{__init__.py,main.py,store.py}`, `private/baby/tests/test_baby.py`.

**Interfaces (produces), all under `/api`, JSON, user from `X-User-Email`:**
- `GET /me` → `{email, journal: Journal|null}`; `Journal = {id, due, birth, name, members:[email], entries:[Entry]}`
- `POST /journal {due, birth?, name?}` → Journal (409 if already in one)
- `PATCH /journal {due?, birth?, name?}` → Journal; `DELETE /journal` → 204, removes entries and photo files
- `POST /journal/members {email}` → Journal (409 if that email is in another journal); `DELETE /journal/members/{email}` → Journal (leaving as last member deletes the journal)
- `Entry = {id, kind: note|todo|measure|photo|tick, day: "YYYY-MM-DD", data: object, by, at}`
- `POST /entries {kind, day, data}` → Entry; `PATCH /entries/{id} {day?, data?}` → Entry; `DELETE /entries/{id}` → 204
- `POST /photos` multipart (`file`, `day`, `caption`) → Entry with `data: {caption, w, h}`; `GET /photos/{id}` → JPEG
- `GET /health` → `ok` without the gate

- [ ] Tests first: gate (403 without header when `PRIVATE_GATE_SECRET` set), signed out → `/me` email "" and 401 on writes, create/patch/delete journal, invite then partner sees same entries, stranger gets 404 on entry and photo, entry CRUD, photo upload resized to ≤1600 px and EXIF dropped, non-image 400, cross-origin write 403, `BABY_SEED` creates the journal once, a `tick` for the same `data.key` and journal replaces the earlier one.
- [ ] Implement `store.py` (sqlite, `BABY_DB`, `BABY_PHOTOS`) and `main.py`; run `pytest -q`; commit.

### Task 2: Split the page into modules

**Files:** Create `artifacts/pregnancy/art.js` (helpers + illustration, exports `draw(svg, week, t, still)`, `caption(week)`, `sizeAt(week)`, `bpmAt`, `fmtLen`, `fmtWt`), `artifacts/pregnancy/content.js` (exports existing `W, CHAPTERS, FOOD, CAFF, GAIN, MYTHS, CHECKS, WARN, STAGES, RELIEF, AFTER`).

- [ ] Move the code verbatim; check in a browser that `draw` renders weeks 1, 6, 12, 30; commit.

### Task 3: Generic content for the new stretches

**Files:** Modify `content.js`: add `BEFORE` (3 months), `POST` (weeks 1–12, months 4–12; each `{b, y, d[], k}` like `W`, plus typical length/weight), `PREP` (items `{key, at:[fromDay,toDay], cat, t, s}` with categories medicines, nutrition, scans & tests, vaccines, to buy, to arrange, hospital bag, after birth), `MILESTONES` (`{day, t, kind}`), `MEASURES` (presets with unit and reference range by trimester: haemoglobin, ferritin, glucose fasting and 1 h, TSH, blood pressure, weight, baby weight/length/head).

- [ ] Write the content; a node script asserts every `PREP.key` is unique, every `at` range lies in −370…+365 days and every row has text; commit.

### Task 4: Timeline page

**Files:** Rewrite `artifacts/pregnancy/index.html`; create `app.js` and `timeline.js` (pure: `rows(due, birth) → [{id, kind, from, to, label, …}]`, `rowOf(day)`), `tests/timeline.test.mjs`.

- [ ] Tests for `rows`: count and bounds (first row starts `due−266−~91`, last ends `birth+365`), week 12 row holds day `due−280+84`, early birth cuts pregnancy rows, `rowOf(today)`.
- [ ] Build the page: header with the live baby and date box, phase strip, Baby/Prep/Both switch, Today button, rows with milestones, reference sheets (food, body, warning signs, labour, after birth), scroll to today. Playwright check at 1280 and 390 px, light and dark; commit.

### Task 5: Journal in the page

**Files:** Create `artifacts/pregnancy/journal.js`; modify `app.js`, `index.html`.

- [ ] On the private host (or `?api=` locally) call `/me`; signed out → "Log in" link (`/login?next=/baby/`); no journal → "Start your journal"; else entries render in their rows with Add (note, to-do, measurement, photo), ticks on PREP items, a measurements sheet with charts, a settings sheet (dates, name, partner, delete). On the public host the button links to `private.learnfromdata.ai/baby/`.
- [ ] Playwright against the local service: create journal, add each kind, reload, see them; commit.

### Task 6: Wire into the site

**Files:** Modify `website/nginx.conf`, `website/start.sh`, `website/Dockerfile`, `website/src/lib/private.ts`, `website/src/lib/artifacts.ts`, `README.md`, `private/README.md`.

- [ ] `/baby/` page, `/baby/app/` static from `/usr/share/nginx/baby/`, `/baby/app/api/` → `__BABY_UPSTREAM__` with `/_who`, gate, `client_max_body_size 20m`; `npm run build`; `nginx -t` if available; commit.

### Task 7: Ship

- [ ] Merge to `main`, push; create Railway service `private-baby` with a volume on `/data` and variables; check `/baby/` live.
