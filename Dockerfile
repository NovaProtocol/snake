FROM node:22-slim AS assets

WORKDIR /assets
COPY package.json package-lock.json ./
RUN npm ci --include=dev --no-audit --no-fund

COPY tailwind.config.cjs ./
COPY templates ./templates
COPY static ./static
RUN npx tailwindcss -c tailwind.config.cjs -i ./static/css/src/input.css -o ./static/css/tailwind.css --minify \
    && mkdir -p ./static/vendor/onnxruntime \
    && cp -R node_modules/onnxruntime-web/dist/. ./static/vendor/onnxruntime/

FROM python:3.14-slim AS builder

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY --from=builder /install /usr/local
COPY apps ./apps
COPY templates ./templates
COPY static ./static
COPY --from=assets /assets/static/css/tailwind.css ./static/css/tailwind.css
COPY --from=assets /assets/static/vendor ./static/vendor
COPY wsgi.py run.py ./

RUN python3 -m compileall -q /app 2>/dev/null || true

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data/networks \
    && chown -R appuser:appuser /data

USER appuser

EXPOSE 7091

CMD ["granian", "--interface", "asgi", "--host", "0.0.0.0", "--port", "7091", "--workers", "1", "wsgi:app"]
