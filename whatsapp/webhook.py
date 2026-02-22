from __future__ import annotations

import asyncio
import hmac
import hashlib
import logging
from contextlib import suppress
from datetime import datetime
from typing import Optional, Any

import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from src.services.db import Database
from src.services.intent_classifier import IntentClassifier, ParsedIntent
from src.services.peyflex_vtu_service import (
    PeyflexAPIException,
    PeyflexVTUService,
    normalize_phone_number,
    validate_phone_number,
)
from src.services.transaction_guard import DuplicateInProgressError, TransactionGuard
from src.services.transaction_store import TransactionStore
from src.services.vtu_plans_cache import DataPlan, VTUPlansCache
from whatsapp.config import WhatsAppConfig
from whatsapp.whatsapp_client import WhatsAppClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class HealthCheckFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "/health" in message and "GET" in message and "200" in message:
            return False
        return True


uvicorn_access_logger = logging.getLogger("uvicorn.access")
uvicorn_access_logger.addFilter(HealthCheckFilter())

app = FastAPI(
    title="RaqBlitz",
    version="2.0.0",
    description="WhatsApp bot for Raqib's March 29th birthday airtime & data giveaway",
)

whatsapp_client: Optional[WhatsAppClient] = None
redis_client: Optional[redis.Redis] = None
peyflex_service: Optional[PeyflexVTUService] = None
plans_cache: Optional[VTUPlansCache] = None
transaction_guard: Optional[TransactionGuard] = None
intent_classifier: Optional[IntentClassifier] = None
db: Optional[Database] = None
transaction_store: Optional[TransactionStore] = None

_startup_lock = asyncio.Lock()
_initialized = False


# ── Personality & Response Templates ──────────────────────────────────────────
# RaqBlitz — Raqib's March 29th birthday giveaway bot.
# Tone: warm, conversational Nigerian English. Professional but friendly.
# Emojis: max 1-2 per message, placed meaningfully. Never in error states.

GREETING_RESPONSES = [
    "Hey! Welcome to *RaqBlitz* \u2014 Raqib's birthday giveaway.\n\n"
    "March 29th is the big day, and to celebrate, "
    "I'm giving out free airtime and data to anyone who asks.\n\n"
    "Just tell me what you need, like:\n"
    '\u2022 "Send 200 MTN airtime to 08012345678"\n'
    '\u2022 "1GB Glo data for 07098765432"\n\n'
    "No sign-up, no strings. It's a birthday thing \U0001f382",
]

HELP_TEXT = (
    "*RaqBlitz \u2014 How It Works*\n\n"
    "Raqib is celebrating his birthday (March 29th) by sending free "
    "airtime and data to anyone with a Nigerian number.\n\n"
    "*Airtime*\n"
    '\u2022 "Send 100 MTN airtime to 08012345678"\n'
    '\u2022 "200 naira Airtel credit for 07012345678"\n'
    '\u2022 "Recharge 08181234567 with 500 9mobile"\n\n'
    "*Data*\n"
    '\u2022 "1GB MTN data for 08012345678"\n'
    '\u2022 "Send 500MB Glo to 07098765432"\n'
    '\u2022 "2GB Airtel data 08031234567"\n\n'
    "*Quick tips*\n"
    "\u2022 Include the phone number and network\n"
    "\u2022 Airtime: \u20a650 \u2013 \u20a650,000\n"
    "\u2022 Data: any size (500MB, 1GB, 2GB, etc.)\n"
    "\u2022 Just type naturally \u2014 I'll figure it out\n"
)

CONFUSED_RESPONSE = (
    "I didn't quite catch that. No worries though!\n\n"
    "To get free airtime or data, just tell me:\n"
    "\u2022 The amount (e.g. 200 naira or 1GB)\n"
    "\u2022 The network (MTN, Glo, Airtel, 9mobile)\n"
    "\u2022 The phone number\n\n"
    'Example: "Send 500 MTN airtime to 08012345678"\n\n'
    'Type *help* if you need more examples.'
)

MISSING_PHONE = (
    "I'll need the phone number to send to.\n\n"
    "Try again like this:\n"
    '\u2022 "Send {amount} {network} airtime to 08012345678"\n'
    '\u2022 "{data} {network} data for 07098765432"'
)

MISSING_NETWORK = (
    "Which network should I send to?\n\n"
    "Options: *MTN*, *Glo*, *Airtel*, or *9mobile*\n\n"
    "Just resend your request with the network included."
)

MISSING_AMOUNT = (
    "How much airtime would you like?\n\n"
    "I can send anywhere from \u20a650 to \u20a650,000.\n"
    'Just say something like "200 MTN airtime to 08012345678".'
)

MISSING_DATA_SIZE = (
    "What data size do you need?\n\n"
    "Options like 500MB, 1GB, 2GB, etc.\n"
    'Just say something like "1GB MTN data for 08012345678".'
)

NON_TEXT_MESSAGE = (
    "I can only read text messages for now.\n\n"
    "Type your airtime or data request and I'll sort it out.\n"
    'Example: "Send 100 MTN airtime to 08012345678"'
)


# ── App Lifecycle ─────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event() -> None:
    global whatsapp_client, redis_client, peyflex_service, plans_cache
    global transaction_guard, intent_classifier, db, transaction_store, _initialized

    async with _startup_lock:
        if _initialized:
            return

        if WhatsAppConfig.is_configured():
            whatsapp_client = WhatsAppClient()
            logger.info("WhatsApp client initialized")
        else:
            logger.warning("WhatsApp credentials incomplete; webhook will receive but not send")

        try:
            redis_client = redis.from_url(
                WhatsAppConfig.REDIS_URL,
                encoding="utf-8",
                decode_responses=False,
                socket_connect_timeout=2,
                socket_timeout=2,
                socket_keepalive=True,
                health_check_interval=30,
                retry_on_timeout=True,
                max_connections=10,
            )
            await asyncio.wait_for(redis_client.ping(), timeout=2.0)
            logger.info("Redis connected")
        except Exception as exc:
            logger.warning("Redis unavailable, continuing without: %s", exc)
            redis_client = None

        # Initialize durable transaction store
        db = Database()
        await db.init()
        transaction_store = TransactionStore(db)

        peyflex_service = PeyflexVTUService()
        plans_cache = VTUPlansCache(redis_client=redis_client, peyflex_service=peyflex_service)
        transaction_guard = TransactionGuard(
            redis_client=redis_client,
            redis_url=WhatsAppConfig.REDIS_URL,
            transaction_store=transaction_store,
        )
        intent_classifier = IntentClassifier()

        with suppress(Exception):
            asyncio.create_task(plans_cache.get_all_plans(force_refresh=True))

        _initialized = True
        logger.info("RaqBlitz v2.0 initialized")


@app.on_event("shutdown")
async def shutdown_event() -> None:
    global redis_client, _initialized, db
    if redis_client:
        with suppress(Exception):
            await redis_client.close()
    if db:
        with suppress(Exception):
            await db.close()
    _initialized = False


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def root() -> dict:
    return {
        "service": "RaqBlitz",
        "status": "running",
        "version": "2.0.0",
        "features": ["llm_intent_classification", "airtime", "data", "plan_cache"],
    }


@app.get("/health")
async def health_check() -> dict:
    redis_ok = False
    if redis_client:
        with suppress(Exception):
            redis_ok = bool(await redis_client.ping())

    cache_warmed = bool(plans_cache and plans_cache._cache_timestamp)

    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "checks": {
            "whatsapp_configured": WhatsAppConfig.is_configured(),
            "peyflex_configured": bool(peyflex_service and peyflex_service.api_token),
            "redis_connected": redis_ok,
            "plans_cache_warmed": cache_warmed,
            "llm_available": bool(intent_classifier and intent_classifier.api_key),
        },
    }


@app.get("/webhook/whatsapp")
async def verify_webhook(
    request: Request,
    hub_mode: str = Query(None, alias="hub.mode"),
    hub_verify_token: str = Query(None, alias="hub.verify_token"),
    hub_challenge: str = Query(None, alias="hub.challenge"),
):
    if hub_mode == "subscribe" and hub_verify_token == WhatsAppConfig.WEBHOOK_VERIFY_TOKEN:
        return PlainTextResponse(hub_challenge)
    raise HTTPException(status_code=403, detail="Verification failed")


@app.post("/webhook/whatsapp")
async def receive_webhook(request: Request):
    body_bytes = await request.body()

    if WhatsAppConfig.APP_SECRET:
        signature = request.headers.get("X-Hub-Signature-256", "")
        if not verify_signature(body_bytes, signature):
            raise HTTPException(status_code=403, detail="Invalid signature")

    payload = await request.json()
    entries = payload.get("entry", [])

    for entry in entries:
        for change in entry.get("changes", []):
            value = change.get("value", {})
            messages = value.get("messages", []) or []

            for msg in messages:
                try:
                    await process_incoming_message(msg)
                except Exception as exc:
                    logger.error("Message processing failed: %s", exc, exc_info=True)

    return JSONResponse({"status": "ok"})


# ── Core Message Processing ──────────────────────────────────────────────────

async def process_incoming_message(message: dict[str, Any]) -> None:
    if not whatsapp_client:
        return

    wa_phone = str(message.get("from", "")).strip()
    message_id = str(message.get("id", "")).strip()
    message_type = str(message.get("type", "")).strip().lower()

    if not wa_phone or not message_type:
        return

    if message_id:
        with suppress(Exception):
            await whatsapp_client.mark_message_as_read(message_id)

    if message_type != "text":
        logger.info("\u2709\ufe0f  USER [%s]: <%s message>", wa_phone, message_type)
        await whatsapp_client.send_text_message(wa_phone, NON_TEXT_MESSAGE)
        logger.info("\U0001f916 BOT  \u2192 [%s]: %s", wa_phone, NON_TEXT_MESSAGE[:120])
        return

    text = str((message.get("text") or {}).get("body", "")).strip()
    if not text:
        return

    logger.info("\u2709\ufe0f  USER [%s]: %s", wa_phone, text[:200])
    response = await handle_message(sender_phone=wa_phone, text=text, message_id=message_id)
    await whatsapp_client.send_text_message(wa_phone, response)
    logger.info("\U0001f916 BOT  \u2192 [%s]: %s", wa_phone, response[:200])


async def handle_message(sender_phone: str, text: str, message_id: Optional[str] = None) -> str:
    """Route a text message through the LLM intent classifier and execute the appropriate action."""
    if not intent_classifier:
        return CONFUSED_RESPONSE

    parsed = await intent_classifier.classify(text)
    logger.info("Intent: %s (confidence=%.2f) for message: %s", parsed.intent, parsed.confidence, text[:80])

    if parsed.intent == "greeting":
        return GREETING_RESPONSES[0]

    if parsed.intent == "help":
        return HELP_TEXT

    if parsed.intent == "balance_check":
        return await handle_balance_check()

    if parsed.intent == "airtime_purchase":
        return await handle_airtime_purchase(sender_phone, parsed, message_id=message_id)

    if parsed.intent == "data_purchase":
        return await handle_data_purchase(sender_phone, parsed, message_id=message_id)

    return CONFUSED_RESPONSE


# ── Purchase Handlers ─────────────────────────────────────────────────────────

async def handle_airtime_purchase(
    sender_phone: str, parsed: ParsedIntent, message_id: Optional[str] = None
) -> str:
    if not peyflex_service:
        return "Airtime service is temporarily unavailable. Please try again shortly."

    if parsed.amount is None:
        return MISSING_AMOUNT

    amount = parsed.amount
    if amount < 50 or amount > 50000:
        return "Airtime amount must be between \u20a650 and \u20a650,000."

    phone = parsed.phone or sender_phone
    phone = normalize_phone_number(phone)
    if not validate_phone_number(phone):
        return MISSING_PHONE.format(amount=f"₦{int(amount)}", network=parsed.network or "MTN",
                                     data="1GB")

    network = parsed.network
    if not network and plans_cache:
        network = plans_cache.detect_network_from_phone(phone)
    if not network:
        return MISSING_NETWORK

    try:
        payload_signature = {
            "sender_phone": sender_phone,
            "target_phone": phone,
            "network": network,
            "amount": amount,
        }
        resolved_key = (
            f"whatsapp:airtime:{message_id}"
            if message_id
            else TransactionGuard.build_idempotency_key(
                namespace="whatsapp", operation="airtime", payload=payload_signature
            )
        )

        if transaction_guard:
            result = await transaction_guard.run(
                operation="airtime_purchase",
                idempotency_key=resolved_key,
                context={"channel": "whatsapp", "message_id": message_id, **payload_signature},
                executor=lambda: peyflex_service.purchase_airtime(
                    mobile_number=phone, amount=amount, network=network,
                ),
            )
        else:
            result = await peyflex_service.purchase_airtime(
                mobile_number=phone, amount=amount, network=network,
            )

        from_cache = bool(result.get("_from_idempotency_cache"))
        tx_ref = result.get("transaction_id") or result.get("reference") or "N/A"

        if from_cache:
            return (
                f"This airtime was already sent!\n\n"
                f"Network: {network.upper()}\n"
                f"Phone: {phone}\n"
                f"Amount: \u20a6{amount:,.0f}\n"
                f"Ref: {tx_ref}"
            )

        return (
            f"Done! Airtime sent successfully \U0001f389\n\n"
            f"Network: {network.upper()}\n"
            f"Phone: {phone}\n"
            f"Amount: \u20a6{amount:,.0f}\n"
            f"Ref: {tx_ref}\n\n"
            f"Happy birthday from Raqib!"
        )

    except DuplicateInProgressError:
        return "Your airtime request is already being processed. Hang tight."
    except PeyflexAPIException as exc:
        return f"Airtime request failed: {exc}"
    except Exception:
        logger.exception("Unexpected airtime execution error")
        return "Something went wrong. Please try again in a moment."


async def handle_data_purchase(
    sender_phone: str, parsed: ParsedIntent, message_id: Optional[str] = None
) -> str:
    if not peyflex_service or not plans_cache:
        return "Data service is temporarily unavailable. Please try again shortly."

    if parsed.data_size_mb is None:
        return MISSING_DATA_SIZE

    target_mb = parsed.data_size_mb

    phone = parsed.phone or sender_phone
    phone = normalize_phone_number(phone)
    if not validate_phone_number(phone):
        return MISSING_PHONE.format(amount="", network=parsed.network or "MTN",
                                     data=f"{target_mb}MB")

    network = parsed.network or plans_cache.detect_network_from_phone(phone)
    if not network:
        return MISSING_NETWORK

    plans = await plans_cache.get_all_plans(network=network)
    if not plans:
        identifier = plans_cache.PRIMARY_NETWORK_IDENTIFIER.get(network)
        if identifier:
            with suppress(Exception):
                raw_plans = await peyflex_service.get_data_plans(identifier)
                plans = [
                    p
                    for p in [plans_cache._parse_plan(item, network, identifier) for item in raw_plans]
                    if p is not None
                ]

    selected = select_best_plan(plans, target_mb)
    if not selected:
        return f"No data plan available for {network.upper()} right now. Please try again."

    try:
        payload_signature = {
            "sender_phone": sender_phone,
            "target_phone": phone,
            "network": network,
            "plan_code": selected.plan_code,
            "network_identifier": selected.network_identifier,
        }
        resolved_key = (
            f"whatsapp:data:{message_id}"
            if message_id
            else TransactionGuard.build_idempotency_key(
                namespace="whatsapp", operation="data", payload=payload_signature
            )
        )

        if transaction_guard:
            result = await transaction_guard.run(
                operation="data_purchase",
                idempotency_key=resolved_key,
                context={"channel": "whatsapp", "message_id": message_id, **payload_signature},
                executor=lambda: peyflex_service.purchase_data(
                    mobile_number=phone,
                    plan_code=selected.plan_code,
                    network_identifier=selected.network_identifier,
                ),
            )
        else:
            result = await peyflex_service.purchase_data(
                mobile_number=phone,
                plan_code=selected.plan_code,
                network_identifier=selected.network_identifier,
            )

        from_cache = bool(result.get("_from_idempotency_cache"))
        tx_ref = result.get("transaction_id") or result.get("reference") or "N/A"

        if from_cache:
            return (
                f"This data was already sent!\n\n"
                f"Network: {network.upper()}\n"
                f"Phone: {phone}\n"
                f"Plan: {selected.label}\n"
                f"Cost: \u20a6{selected.amount:,.0f}\n"
                f"Ref: {tx_ref}"
            )

        return (
            f"Done! Data sent successfully \U0001f389\n\n"
            f"Network: {network.upper()}\n"
            f"Phone: {phone}\n"
            f"Plan: {selected.label}\n"
            f"Cost: \u20a6{selected.amount:,.0f}\n"
            f"Ref: {tx_ref}\n\n"
            f"Happy birthday from Raqib!"
        )

    except DuplicateInProgressError:
        return "Your data request is already being processed. Hang tight."
    except PeyflexAPIException as exc:
        return f"Data request failed: {exc}"
    except Exception:
        logger.exception("Unexpected data execution error")
        return "Something went wrong. Please try again in a moment."


async def handle_balance_check() -> str:
    if not peyflex_service:
        return "Balance check unavailable right now."
    try:
        info = await peyflex_service.get_balance()
        balance = info.get("balance", 0)
        return f"RaqBlitz Giveaway Balance: \u20a6{balance:,.2f}"
    except Exception:
        logger.exception("Balance check failed")
        return "Couldn't check balance right now. Try again shortly."


def select_best_plan(plans: list[DataPlan], target_mb: int) -> Optional[DataPlan]:
    candidates = [p for p in plans if p.data_amount_mb > 0]
    if not candidates:
        return None

    candidates.sort(
        key=lambda p: (
            p.data_amount_mb < target_mb,
            abs(p.data_amount_mb - target_mb),
            p.amount,
        )
    )
    return candidates[0]


def verify_signature(payload: bytes, signature: str) -> bool:
    if not WhatsAppConfig.APP_SECRET:
        return True

    expected = hmac.new(
        WhatsAppConfig.APP_SECRET.encode(),
        payload,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(f"sha256={expected}", signature)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("whatsapp.webhook:app", host="0.0.0.0", port=8001, reload=True)
