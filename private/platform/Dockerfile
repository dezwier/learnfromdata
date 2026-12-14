# Private Railway service: no public domain. The website's nginx reaches it over Railway
# private networking at private.learnfromdata.ai/monitoring/app/, after the Google login.
FROM python:3.12-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ app/

ENV PYTHONUNBUFFERED=1
# Status starts pools of 8-16 threads every minute; glibc gives each thread its own malloc arena
# and rarely hands freed memory back. Two arenas keep the process near what it uses.
ENV MALLOC_ARENA_MAX=2
# "::" listens on IPv6 and IPv4, as Railway private networking needs.
CMD ["sh", "-c", "exec uvicorn app.main:app --host :: --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
