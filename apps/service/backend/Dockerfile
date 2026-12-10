# Образ FastAPI-бэкенда для Yandex Serverless Containers (linux/amd64, порт 8080).
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=120 \
    UV_HTTP_RETRIES=10 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/app/apps/service/backend/.venv/bin:$PATH" \
    JAX_PLATFORMS=cpu \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app/apps/service/backend

# Зависимости ставятся отдельным слоем: код меняется чаще, чем lock-файл.
COPY apps/service/backend/pyproject.toml apps/service/backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --group ml

COPY apps/service/backend/app ./app
COPY apps/service/backend/certs ./certs
COPY apps/service/*.py /app/apps/service/
COPY apps/service/test/case02.py /app/apps/service/test/
COPY apps/training/case02/model.py /app/apps/training/case02/
COPY docs/case02_reference.py /app/docs/
COPY modules/extract_mq /app/modules/extract_mq

EXPOSE 8080

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
