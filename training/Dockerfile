FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

WORKDIR /app

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.5,<3"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY snake_env.py train_lib.py ./
COPY notebooks ./notebooks
COPY entrypoint.sh ./

RUN chmod +x entrypoint.sh \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /data/networks /data/notebooks \
    && chown -R appuser:appuser /app /data

USER appuser

EXPOSE 7092

ENTRYPOINT ["/app/entrypoint.sh"]
