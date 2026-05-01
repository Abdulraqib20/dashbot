# Workers' Day Giveaway Bot (DashBot)

Production-grade WhatsApp bot for instant airtime and data giveaways via VTPass VTU API. Built for Workers' Day (May 1st) — users send tributes to hardworking people they know, scored by LLM, and unlock airtime/data rewards.

## Core Features
- WhatsApp webhook processing with signature verification.
- Natural-language parsing for airtime/data requests.
- Instant VTU delivery (airtime and data).
- Idempotency protection to prevent duplicate purchases.
- Retry policy for transient provider failures.
- Transaction audit trail (Redis-backed with in-memory fallback).

## Runtime Services
- API app: `flask_app.app:app` on port `8000`
- Webhook app: `whatsapp.webhook:app` on port `8001`
- Redis (optional but recommended): caching, idempotency locks, audit stream

## Environment Variables
Required:
- `VTUNAIJA_API_TOKEN`
- `WHATSAPP_PHONE_NUMBER_ID`
- `WHATSAPP_ACCESS_TOKEN`
- `WHATSAPP_WEBHOOK_VERIFY_TOKEN`

Optional:
- `WHATSAPP_APP_SECRET`
- `ENVIRONMENT` (`local` or `production`)
- `REDIS_URL` (default: `redis://localhost:6379`). Required in production — the
  webhook will refuse to start if Redis is unreachable when `ENVIRONMENT=production`,
  because the spin-wheel CTA, idempotency locks, and active-token map all require it.
- `VTU_LOCK_TTL_SECONDS` (default: `180`)
- `VTU_RESULT_TTL_SECONDS` (default: `21600`)
- `VTU_MAX_ATTEMPTS` (default: `3`)
- `VTU_RETRY_BASE_SECONDS` (default: `0.8`)
- `VTU_RETRY_MAX_SECONDS` (default: `5.0`)

## Local Run
Activate conda environment:
```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate datathon
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Run API:
```bash
python -m uvicorn flask_app.app:app --reload --port 8000
```

Run webhook-only service:
```bash
python -m uvicorn whatsapp.webhook:app --reload --port 8001
```

## Docker Compose
```bash
docker compose up --build
```

Services:
- `app` -> `http://localhost:8000`
- `webhook` -> `http://localhost:8001`
- `redis` -> `localhost:6379`

## API Endpoints
- `GET /health`
- `POST /api/v1/vtu/airtime/purchase`
- `POST /api/v1/vtu/data/purchase`
- `GET /api/v1/vtu/airtime/networks`
- `GET /api/v1/vtu/data/networks`
- `GET /api/v1/vtu/data/plans`
- `GET /api/v1/vtu/data/plans/{network_identifier}`
- `GET /api/v1/vtu/balance`
- `GET /api/v1/vtu/audit/events`

## Idempotency
Pass `Idempotency-Key` header for API purchase endpoints.

If not provided, the service derives one from canonical request payload.

Webhook path also uses WhatsApp `message_id` to prevent duplicate processing.
