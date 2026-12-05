# Private Railway service: no public domain. The website's nginx reaches it over
# Railway private networking at /private/accounting/, after the private/auth login.
FROM python:3.12-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ app/

ENV PYTHONUNBUFFERED=1
# Users' Yuki connections (encrypted keys): put a Railway volume on /data.
ENV ACCOUNTING_DB=/data/accounting.db
# "::" listens on IPv6 and IPv4, as Railway private networking needs.
CMD ["sh", "-c", "exec uvicorn app.main:app --host :: --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
