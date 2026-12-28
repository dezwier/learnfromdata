# Private Railway service: no public domain. The website's nginx reaches it over Railway
# private networking at private.learnfromdata.ai/baby/app/api/, naming the signed-in user.
FROM python:3.12-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ app/

ENV PYTHONUNBUFFERED=1
# The journals and their photos: put a Railway volume on /data.
ENV BABY_DB=/data/baby.db
ENV BABY_PHOTOS=/data/photos
# "::" listens on IPv6 and IPv4, as Railway private networking needs.
CMD ["sh", "-c", "exec uvicorn app.main:app --host :: --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
