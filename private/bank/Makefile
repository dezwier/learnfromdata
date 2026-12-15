PY := .venv/bin/python

install:
	python3 -m venv .venv
	$(PY) -m pip install -q -r requirements.txt
	@test -f .env || (cp .env.example .env && echo "Created .env")

# Made-up accounts, to work on the page without a bank (BANK_DEMO=1).
demo:
	BANK_DEMO=1 BANK_DB=data/demo.db $(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload

run:
	$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload

test:
	$(PY) -m pytest -q

.PHONY: install demo run test
