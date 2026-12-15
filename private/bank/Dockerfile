# Private Railway service: no public domain. The website's nginx reaches it over Railway private
# networking at private.learnfromdata.ai/bank/app/, after the private/auth login (admins only).
FROM python:3.12-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ app/

ENV PYTHONUNBUFFERED=1
# Accounts, balances and transactions: put a Railway volume on /data.
ENV BANK_DB=/data/bank.db
# "::" listens on IPv6 and IPv4, as Railway private networking needs. One worker: the sync
# schedule runs inside it.
CMD ["sh", "-c", "exec uvicorn app.main:app --host :: --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
