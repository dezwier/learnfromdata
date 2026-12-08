# Code Analysis (Railway service `private-code`): no public domain. The website's nginx shows it
# at private.learnfromdata.ai/code/app/ over Railway private networking.
FROM python:3.12-slim

WORKDIR /srv
# git: each app's history is read from partial clones (app/code.py).
# tini: PID 1 that reaps orphaned processes. Without it uvicorn is PID 1, and every process git
# leaves behind stays as a zombie until the container can't fork any more (git: cannot fork()).
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates tini && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ app/

ENV PYTHONUNBUFFERED=1
# Users' repos (encrypted tokens) and billing: put a Railway volume on /data.
ENV CODE_DB=/data/code.db BILLING_DB=/data/billing.db
# "::" listens on IPv6 and IPv4, as Railway private networking needs.
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["sh", "-c", "exec uvicorn app.main:app --host :: --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
