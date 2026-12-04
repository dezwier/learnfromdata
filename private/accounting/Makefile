PY := .venv/bin/python

install:
	python3 -m venv .venv
	$(PY) -m pip install -q -r requirements.txt
	@test -f .env || (cp .env.example .env && echo "Created .env — add your YUKI_ACCESS_KEY")

run:
	$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

test:
	$(PY) -m pytest -q

.PHONY: install run test
