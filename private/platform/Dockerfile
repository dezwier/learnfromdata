# Private Railway service: no public domain. The website's nginx reaches it over Railway
# private networking at private.learnfromdata.ai/admin/usage/app/, after the Google login.
FROM python:3.12-slim

WORKDIR /srv
# git: the GitHub view reads each app's history from partial clones (app/code.py).
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ app/

ENV PYTHONUNBUFFERED=1
# "::" listens on IPv6 and IPv4, as Railway private networking needs.
CMD ["sh", "-c", "exec uvicorn app.main:app --host :: --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
