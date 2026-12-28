# Baby: from planning to first birthday (design)

Approved in conversation on 2026-12-28 ("Build shared journal").

## Intent

The pregnancy page becomes a guide to the whole stretch around having a baby, and a journal the
maker and their partner use themselves (their baby is due 27 April 2027). Visitors get the generic
guide; anyone signed in can keep their own journal, shared with a partner.

## Goals

- One vertical timeline from 3 months before conception to the baby's first birthday, opening
  scrolled to today once a date is known.
- Two tracks on it: **Baby** (development in pregnancy, then the first year) and **Preparations**
  (medicines, hormones, nutrition, scans, hospital bag, things to get, cot, after birth).
- Milestones on the spine: conception, 12-week scan, 20-week scan, glucose test, full term, birth,
  vaccinations, first smile, solids, crawling, first steps, first birthday.
- Rich but easy to move through: a Today button, a jump-to-phase strip, a Baby / Prep / Both
  switch, warning signs one tap away.
- Signed out: generic, with one date (due date, last period or birth date) kept in the browser.
- Signed in: a journal on the server. Per week or month: photos, notes, to-dos with due dates,
  measurements (blood values with a chart, weight, baby's length and weight), and ticks on the
  generic preparation items. A partner is invited by email and sees the same journal.

## Non-goals

- Medical advice, reminders or notifications, export, more than one baby per journal, an app.

## Anti-goals

- Personal data in git, or readable by a public page of learnfromdata.ai.
- A page that is long to read and hard to find today in.

## Approaches

1. **Journal in the browser only** (like the Health Viewer). No server, most private, but each
   phone has its own journal. Rejected: the point is one journal for two people.
2. **Public page calling a journal API with CORS.** One address, but any script on
   learnfromdata.ai could then read the journal, against how the private host is set up.
3. **Chosen: the same page in two homes.** `learnfromdata.ai/artifacts/pregnancy/` stays generic.
   `private.learnfromdata.ai/baby/` serves the same files next to a small journal service
   (`private-baby`), like Ride Map and Accounting: open to everyone, personal once signed in.
   "Log in" on the public page leads there.

## Design

**Page** (`artifacts/pregnancy/`, slug kept so links hold): `index.html` (shell, styles),
`content.js` (all generic text), `art.js` (the existing drawn baby), `app.js` (timeline, dates),
`journal.js` (signed-in features). Title "Baby: from planning to first birthday".

- Time is measured in days from the due date (40 weeks). Rows: 3 months before conception by
  month, pregnancy by week (the existing 40 weeks), the first 12 weeks after birth by week, then
  months 4 to 12. After the birth date is entered, rows after birth hang from the real birth date.
- Each row: date range, Baby column, Preparations column, milestone chips, and (signed in) the
  journal entries of that period with an Add button. Narrow screens: one column and the switch.
- The drawn baby stays as the header's live picture for the current row during pregnancy.
- Reference chapters (food, body, warning signs, labour, after birth) move into sheets opened
  from the top strip, so the timeline stays the page.

**Service** (`private/baby/`, FastAPI, SQLite and photo files on a volume at `/data`), behind
nginx's `/_who` and the gate header like Accounting; writes only from the private origin.

- A journal has members (emails), a due date, optional birth date and baby name.
- Entries: `note`, `todo`, `measure`, `photo`, `tick`; each belongs to a day.
- Photos are resized to at most 1600 px and re-encoded (drops location data), 15 MB upload cap.
- Anyone signed in can create a journal, invite or remove a partner, and delete the journal with
  everything in it. A user is in one journal.
- `BABY_SEED` (Railway variable, never in git): members and due date of a journal created at
  start if missing, for the maker and their partner.

## Left to the builder

Wording of the new generic content (sources as the current page: NHS, NICE, WHO, Kind en Gezin),
measurement presets and reference ranges, exact visual treatment within the page's current look.
