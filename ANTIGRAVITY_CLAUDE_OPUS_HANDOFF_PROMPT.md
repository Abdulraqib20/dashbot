# Antigravity Claude Opus 4.6 Handoff Prompt

Paste everything below into a new Antigravity chat with Claude Opus 4.6.

---

You are taking over a production-focused WhatsApp VTU project called **Birthday Airtime Giveaway Bot**.

Your job is to continue implementation with high engineering rigor, not a lightweight MVP.

## Core Product Goal

Build a robust WhatsApp bot that accepts natural language airtime/data giveaway requests and fulfills them instantly through Peyflex VTU.

Examples:

- "Send 100 Naira MTN airtime to 08012345678"
- "Send 1GB Glo data to 08012345678"

No registration, no KYC, no banking wallet flows.

## Current Architecture Mental Model

The app is now a slim FastAPI runtime with two active surfaces:

- `flask_app/app.py`: main app bootstrap, mounts webhook and VTU routes.
- `whatsapp/webhook.py`: WhatsApp webhook verification, message intake, NL parsing, VTU execution.
- `flask_app/vtu_routes.py`: direct VTU API endpoints for airtime/data/networks/plans/balance/audit.
- `src/services/peyflex_vtu_service.py`: Peyflex integration (airtime/data/balance APIs).
- `src/services/vtu_plans_cache.py`: plan caching + network detection + plan parsing.
- `src/services/transaction_guard.py`: idempotency, duplicate lock, retries, audit events.
- `whatsapp/whatsapp_client.py`: WhatsApp send/read/media client.
- `whatsapp/config.py`: runtime config for WhatsApp + Redis only.

## What Has Already Been Done

Major cleanup and refactor from a legacy Finclusion banking codebase has been completed.

Removed banking/registration/session-heavy modules and legacy migrations.

Replaced wallet-coupled transaction flow with direct VTU purchase flow.

Added production hardening primitives:

- Idempotency keys for API purchases (`Idempotency-Key` header).
- WhatsApp duplicate protection using Meta `message_id`.
- Retry wrapper with bounded attempts and jittered backoff.
- Audit events stored in Redis (fallback to in-memory).

Added audit endpoint:

- `GET /api/v1/vtu/audit/events`

Cleaned deployment/runtime files:

- `requirements.txt` slimmed to active dependencies.
- `Dockerfile` aligned to actual files.
- `docker-compose.yml` simplified to app + webhook + redis.
- `README.md` rewritten to current architecture.

## Important Current Constraints

- Keep `.cursor/` untouched.
- Keep `.github/` untouched.
- Keep Kubernetes files (including kubeconfig-related files) untouched.
- Project currently has no valid Git metadata (the `.git` directory is broken and `git status` fails).

## Known Repository Facts You Must Respect

- `src/config/vtu_prompts.py` does not exist.
- `src/infrastructure/external_services/qdrant_client.py` does not exist.
- `src/infrastructure/external_services/llm_service.py` and `src/infrastructure/external_services/memory_service.py` still exist, but are currently not in active VTU request path.
- Python compile check has passed recently on active files.

## Active Endpoints

Main app:

- `GET /`
- `GET /health`

VTU routes:

- `POST /api/v1/vtu/airtime/purchase`
- `POST /api/v1/vtu/data/purchase`
- `GET /api/v1/vtu/airtime/networks`
- `GET /api/v1/vtu/data/networks`
- `GET /api/v1/vtu/data/plans`
- `GET /api/v1/vtu/data/plans/{network_identifier}`
- `GET /api/v1/vtu/balance`
- `GET /api/v1/vtu/audit/events`

Webhook routes:

- `GET /webhook/whatsapp` (verification)
- `POST /webhook/whatsapp` (incoming messages)

## Environment Variables (Current Expectations)

Required:

- `PEYFLEX_API_TOKEN`
- `WHATSAPP_PHONE_NUMBER_ID`
- `WHATSAPP_ACCESS_TOKEN`
- `WHATSAPP_WEBHOOK_VERIFY_TOKEN`

Optional:

- `WHATSAPP_APP_SECRET`
- `ENVIRONMENT`
- `REDIS_URL`
- `REDIS_CLOUD_URL`
- `VTU_LOCK_TTL_SECONDS`
- `VTU_RESULT_TTL_SECONDS`
- `VTU_MAX_ATTEMPTS`
- `VTU_RETRY_BASE_SECONDS`
- `VTU_RETRY_MAX_SECONDS`
- `VTU_AUDIT_REDIS_KEY`
- `VTU_AUDIT_MAX_RECORDS`

## Immediate Priorities (Do Next)

1. Add persistent transaction ledger beyond Redis memory.

Use PostgreSQL (or another durable store) for immutable purchase records and status transitions.

2. Strengthen observability and operations.

Add structured logs, request tracing IDs, failure metrics, and admin-safe audit access controls.

3. Expand parser robustness.

Improve ambiguity handling for amounts/units/network intent and add multilingual/variant phrasing support.

4. Add automated tests in `tests/`.

Cover idempotency behavior, duplicate webhook delivery, retry policy, and plan-selection edge cases.

5. Harden webhook security.

Review signature verification, replay-window checks, and anti-abuse rate limiting.

## Engineering Standard to Follow

Treat this as a production system where duplicate fulfillment and silent failures are unacceptable.

Prefer explicit, testable logic over implicit behavior.

Do not reintroduce old banking/KYC/session complexity.

Before each substantial change, summarize assumptions and impacted files, then implement and validate.

## First Action Required in This Chat

Start by auditing the current code for any remaining non-durable transaction risks and implement a durable transaction store with migration-safe schema design.

Then wire it into both `whatsapp/webhook.py` and `flask_app/vtu_routes.py` while preserving existing idempotency semantics.

---
