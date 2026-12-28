# Baby journal

The service behind the personal part of the Baby page (`artifacts/pregnancy/`), shown at
`private.learnfromdata.ai/baby/`. The page itself is static and generic. Anyone signed in to the
site can start one journal and share it with a partner; this service keeps what they add.

- A journal: due date, birth date once known, the baby's name, and its members (emails of site
  logins; one journal per email). Any member can invite or remove a member and delete the journal.
- Entries, each on a day: `note`, `todo`, `measure`, `photo`, and `tick` (a tick on one of the
  page's own preparation items, one per item).
- Photos are turned upright, scaled to at most 1600 px and saved again as JPEG, which drops the
  camera's data (location included). Uploads up to 15 MB.
- Kept in SQLite (`BABY_DB`) and a folder (`BABY_PHOTOS`), both on the volume at `/data`. Not
  encrypted there; the service has no public domain.

## API

All under `/api`, as the website's nginx forwards `/baby/app/api/` (see `app/main.py`):
`GET /me`, `POST|PATCH|DELETE /journal`, `POST /journal/members`, `DELETE /journal/members/{email}`,
`POST /entries`, `PATCH|DELETE /entries/{id}`, `POST /photos`, `GET /photos/{id}`.

nginx names the user in `X-User-Email` (empty for visitors, who get `{"journal": null}` and 401 on
writes) and adds `X-Private-Gate`; the service refuses requests without it and changes whose
`Origin` is not the private origin. What is not yours answers 404.

## Railway

Service `private-baby` in the `learnfromdata` project: root directory `/private/baby`, watch
`/private/baby/**`, no public domain, a volume on `/data`.

- `PRIVATE_GATE_SECRET`: the same value as on `learnfromdata-web`.
- `BABY_SEED` (optional): `{"members": ["a@x.com", "b@y.com"], "due": "YYYY-MM-DD", "name": ""}`.
  A journal made at start for those addresses unless one of them already has one. Never in git.

## Run locally

```bash
cd private/baby
pip install -r requirements.txt
pytest -q
BABY_PAGE=../../artifacts/pregnancy uvicorn app.main:app --port 8010
```

Then open http://127.0.0.1:8010/: the page with the journal, as one user, "local" (no login locally).
