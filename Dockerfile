# syntax=docker/dockerfile:1.6

# ── Render service (Node.js + Satori + resvg-js) ─────────────────────────────
FROM node:20-slim AS render-service

WORKDIR /render-service

COPY render-service/package.json render-service/package-lock.json* ./
RUN npm install --omit=dev --no-fund --no-audit

COPY render-service/ ./


# ── Python build stage ───────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt


# ── Production stage ─────────────────────────────────────────────────────────
FROM python:3.12-slim

# Install runtime dependencies and tini, plus Node.js for the win-card renderer.
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        tini \
        ca-certificates \
        gnupg \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

RUN useradd -m -u 1000 -s /usr/sbin/nologin appuser

WORKDIR /app

# Python deps from builder.
COPY --from=builder --chown=appuser:appuser /root/.local /home/appuser/.local

# Render service (with prebuilt node_modules) for win-card rendering.
COPY --from=render-service --chown=appuser:appuser /render-service /app/render-service

# Application code.
COPY --chown=appuser:appuser flask_app ./flask_app
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser whatsapp ./whatsapp

ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER appuser

EXPOSE 8000

ENTRYPOINT ["/usr/bin/tini", "--"]

CMD ["uvicorn", "flask_app.app:app", "--host", "0.0.0.0", "--port", "8000"]
