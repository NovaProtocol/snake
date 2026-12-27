FROM node:22-slim AS assets

WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --include=dev --no-audit --no-fund

COPY frontend/ ./
# vite writes to ../static/app, i.e. /build/static/app
RUN npm run build


FROM python:3.14-slim AS builder

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY --from=builder /install /usr/local
COPY shared ./shared
COPY apps ./apps
COPY wsgi.py run.py ./
COPY --from=assets /build/static ./static
COPY static/vendor ./static/vendor

RUN python3 -m compileall -q /app 2>/dev/null || true

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data/models \
    && chown -R appuser:appuser /data

USER appuser

EXPOSE 7091

CMD ["granian", "--interface", "asgi", "--host", "0.0.0.0", "--port", "7091", "--workers", "1", "wsgi:app"]
