# Multi-stage NeuroForge image for Render / container hosting (builds UI + Python 3.11 ML engine)
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PORT=8000

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY tests/fixtures/ ./tests/fixtures/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

RUN addgroup --system neuroforge && \
    adduser --system --ingroup neuroforge neuroforge && \
    chown -R neuroforge:neuroforge /app

USER neuroforge

EXPOSE 8000

CMD ["sh", "-c", "neuroforge serve --host 0.0.0.0 --port \"${PORT:-8000}\" --allow-remote"]
