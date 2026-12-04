# Private Railway service: no public domain. The website's nginx proxies /private/ here
# and asks /private/_check before it lets a request through to a private app.
FROM python:3.12-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY thumbs/ thumbs/

ENV PYTHONUNBUFFERED=1
# "::" listens on IPv6 and IPv4, as Railway private networking needs.
CMD ["sh", "-c", "exec uvicorn app:app --host :: --port ${PORT:-8000}"]
