# Build stage - install dependencies
FROM python:3.12-slim AS builder

WORKDIR /app


# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt


# Production stage
FROM python:3.12-slim

# Install runtime dependencies and tini
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    tini \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Create non-root user with no shell
RUN useradd -m -u 1000 -s /usr/sbin/nologin appuser

WORKDIR /app

# Copy packages from builder
COPY --from=builder --chown=appuser:appuser /root/.local /home/appuser/.local

# Copy ONLY necessary application files
COPY --chown=appuser:appuser flask_app ./flask_app
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser whatsapp ./whatsapp

# Create data directory for SQLite
RUN mkdir -p /app/data && chown appuser:appuser /app/data

# Environment variables
ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER appuser

EXPOSE 8000

# Use tini as init process
ENTRYPOINT ["/usr/bin/tini", "--"]

# Default command
CMD ["uvicorn", "flask_app.app:app", "--host", "0.0.0.0", "--port", "8000"]
