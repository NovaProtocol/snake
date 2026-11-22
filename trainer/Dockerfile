FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

WORKDIR /app

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.5,<3"

COPY trainer/requirements.txt ./trainer-requirements.txt
RUN pip install --no-cache-dir -r trainer-requirements.txt

COPY shared ./shared
COPY trainer ./trainer

RUN python3 -m compileall -q /app 2>/dev/null || true

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data/models \
    && chown -R appuser:appuser /data /app

USER appuser

CMD ["python", "-m", "trainer.worker"]
