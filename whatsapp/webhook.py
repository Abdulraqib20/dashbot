from __future__ import annotations

import asyncio
import hmac
import hashlib
import logging
import random
from contextlib import suppress
from datetime import datetime
from typing import Optional, Any

import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from src.services.db import Database
from src.services.giveaway_config_store import GiveawayConfigStore
from src.services.intent_classifier import IntentClassifier, ParsedIntent
from src.services.user_store import UserStore
from src.services.wish_store import WishStore
from src.services.vtunaija_vtu_service import (
    VTUAPIException,
    VTUnaijaVTUService,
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
    version="3.0.0",
    description="WhatsApp bot for Raqib's March 29th birthday airtime & data giveaway",
)

# ── Global Services ──────────────────────────────────────────────────────────

whatsapp_client: Optional[WhatsAppClient] = None
redis_client: Optional[redis.Redis] = None
vtu_service: Optional[VTUnaijaVTUService] = None
plans_cache: Optional[VTUPlansCache] = None
transaction_guard: Optional[TransactionGuard] = None
intent_classifier: Optional[IntentClassifier] = None
db: Optional[Database] = None
transaction_store: Optional[TransactionStore] = None
user_store: Optional[UserStore] = None
wish_store: Optional[WishStore] = None
config_store: Optional[GiveawayConfigStore] = None

_startup_lock = asyncio.Lock()
_initialized = False


# ── Personality & Response Templates ─────────────────────────────────────────
# RaqBlitz v3 — warm, fun, Nigerian-flavoured.  Not a robot.
# Think: your funny friend who's throwing a party and is genuinely excited
# you showed up.

GREETING_NEW_USER = (
    "Yooo, welcome to *RaqBlitz*! \U0001f389\n\n"
    "So here's the deal — my guy *Raqib* is turning a year older on "
    "*March 29th*, and he's celebrating by giving away free airtime and data "
    "to anyone who shows love.\n\n"
    "All you gotta do is send a *birthday wish* for Raqib — something nice, "
    "heartfelt, funny, a prayer, a poem, anything from the heart — and once "
    "your wish vibes right, you unlock a free gift (airtime or data, up to \u20a6500).\n\n"
    "So go ahead, drop that birthday message! \U0001f382"
)

GREETING_QUALIFIED = (
    "Welcome back! \U0001f44b\n\n"
    "You've already sent your wish (and it was \U0001f525). "
    "Now just tell me what you want — airtime or data, up to \u20a6500, "
    "to any Nigerian number.\n\n"
    'Like: "Send 200 MTN airtime to 08012345678"\n'
    'Or: "1GB Glo data for 07098765432"'
)

GREETING_GIFT_CLAIMED = (
    "Hey hey! \U0001f44b You're back!\n\n"
    "You've already collected your gift from Raqib's birthday giveaway "
    "— thanks for celebrating with us!\n\n"
    "Make sure to spread the word so others can get theirs too. "
    "Happy birthday Raqib! \U0001f382"
)

HELP_TEXT = (
    "*RaqBlitz \u2014 How It Works* \U0001f389\n\n"
    "Raqib is celebrating his birthday (March 29th) by giving away "
    "free airtime and data. Here's how to get yours:\n\n"
    "*Step 1:* Send a birthday wish for Raqib\n"
    "Write something nice — \"Happy birthday Raqib!\", a prayer, "
    "a poem, anything heartfelt.\n\n"
    "*Step 2:* Get your free gift\n"
    "Once your wish is accepted, request airtime or data:\n"
    '\u2022 "Send 200 MTN airtime to 08012345678"\n'
    '\u2022 "1GB Glo data for 07098765432"\n'
    '\u2022 "500 naira Airtel credit for 08031234567"\n\n'
    "*Quick tips*\n"
    "\u2022 One gift per person (up to \u20a6500)\n"
    "\u2022 Any Nigerian number, any network\n"
    "\u2022 Just type naturally \u2014 I'll figure it out\n"
)

WISH_PROMPT_FOR_UNQUALIFIED = (
    "Hold up! \u270b Before I can send you anything, you gotta show Raqib "
    "some birthday love first.\n\n"
    "Send a birthday wish \u2014 could be a prayer, a shoutout, \"happy birthday\", "
    "a poem, whatever comes from the heart.\n\n"
    "Once your wish lands, you unlock your free airtime/data! \U0001f381"
)

GIVEAWAY_PAUSED = (
    "The giveaway is taking a quick break right now. \u23f8\ufe0f\n\n"
    "Check back soon \u2014 Raqib's birthday party isn't over yet! \U0001f382"
)

GIFT_ALREADY_CLAIMED = (
    "You've already received your birthday gift from Raqib! \U0001f381\n\n"
    "One gift per person, but hey \u2014 spread the word so your friends "
    "can get theirs too! \U0001f91d"
)

BUDGET_EXHAUSTED = (
    "Oh no \u2014 the giveaway budget is all used up! \U0001f62d\n\n"
    "Raqib went all out this birthday. Thanks for celebrating with us! \U0001f382"
)

CONFUSED_RESPONSE = (
    "Hmm, I didn't quite get that \U0001f914\n\n"
    "If you haven't already, send a *birthday wish for Raqib* to unlock "
    "your free airtime/data.\n\n"
    "Or if you're ready to claim, just tell me what you need:\n"
    '\u2022 "Send 200 MTN airtime to 08012345678"\n'
    '\u2022 "1GB Glo data for 07098765432"\n\n'
    "Type *help* for the full guide."
)

MISSING_PHONE = (
    "I'll need a phone number to send to! \U0001f4f1\n\n"
    "Try again like:\n"
    '\u2022 "Send {amount} {network} airtime to 08012345678"\n'
    '\u2022 "{data} {network} data for 07098765432"'
)

MISSING_NETWORK = (
    "Which network? \U0001f4f6\n\n"
    "Options: *MTN*, *Glo*, *Airtel*, or *9mobile*\n\n"
    "Just resend your request with the network included."
)

MISSING_AMOUNT = (
    "How much airtime do you want? \U0001f4b0\n\n"
    "Anywhere from \u20a650 to \u20a6500 (that's the birthday gift cap).\n"
    'Just say something like "200 MTN airtime to 08012345678".'
)

MISSING_DATA_SIZE = (
    "What data size do you need? \U0001f4e1\n\n"
    "Options like 500MB, 1GB, 2GB, etc.\n"
    'Just say something like "1GB MTN data for 08012345678".'
)

NON_TEXT_MESSAGE = (
    "I can only read text messages for now! \U0001f4dd\n\n"
    "Type out your birthday wish or airtime/data request "
    "and I'll sort it out."
)


# ── App Lifecycle ────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event() -> None:
    global whatsapp_client, redis_client, vtu_service, plans_cache
    global transaction_guard, intent_classifier, db, transaction_store
    global user_store, wish_store, config_store, _initialized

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

        # Database + stores
        db = Database()
        await db.init()
        transaction_store = TransactionStore(db)
        user_store = UserStore(db)
        wish_store = WishStore(db)
        config_store = GiveawayConfigStore(db)

        vtu_service = VTUnaijaVTUService()
        plans_cache = VTUPlansCache(redis_client=redis_client, vtu_service=vtu_service)
        transaction_guard = TransactionGuard(
            redis_client=redis_client,
            redis_url=WhatsAppConfig.REDIS_URL,
            transaction_store=transaction_store,
        )
        intent_classifier = IntentClassifier()

        with suppress(Exception):
            asyncio.create_task(plans_cache.get_all_plans(force_refresh=True))

        _initialized = True
        logger.info("RaqBlitz v3.0 initialized")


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


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
async def root() -> dict:
    return {
        "service": "RaqBlitz",
        "status": "running",
        "version": "3.0.0",
        "features": [
            "llm_intent_classification",
            "birthday_wish_scoring",
            "airtime",
            "data",
            "plan_cache",
        ],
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
            "vtu_configured": bool(vtu_service and vtu_service.api_token),
            "redis_connected": redis_ok,
            "plans_cache_warmed": cache_warmed,
            "llm_available": bool(intent_classifier and intent_classifier.api_key),
            "db_connected": bool(db and db._pool),
        },
    }


@app.get("/whatsapp")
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


@app.post("/whatsapp")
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

            # Build phone→display_name map from contacts
            display_names: dict[str, str] = {}
            for contact in value.get("contacts", []) or []:
                wa_id = contact.get("wa_id", "")
                profile_name = (contact.get("profile") or {}).get("name", "")
                if wa_id and profile_name:
                    display_names[wa_id] = profile_name

            for msg in messages:
                try:
                    sender = str(msg.get("from", "")).strip()
                    msg["_display_name"] = display_names.get(sender)
                    await process_incoming_message(msg)
                except Exception as exc:
                    logger.error("Message processing failed: %s", exc, exc_info=True)

    return JSONResponse({"status": "ok"})


# ── Core Message Processing ─────────────────────────────────────────────────

async def process_incoming_message(message: dict[str, Any]) -> None:
    if not whatsapp_client:
        return

    wa_phone = str(message.get("from", "")).strip()
    message_id = str(message.get("id", "")).strip()
    message_type = str(message.get("type", "")).strip().lower()
    display_name: Optional[str] = message.get("_display_name")

    if not wa_phone or not message_type:
        return

    if message_id:
        with suppress(Exception):
            await whatsapp_client.mark_message_as_read(message_id)

    if message_type != "text":
        logger.info("\u2709\ufe0f  USER [%s]: <%s message>", wa_phone, message_type)
        await whatsapp_client.send_text_message(wa_phone, NON_TEXT_MESSAGE)
        return

    text = str((message.get("text") or {}).get("body", "")).strip()
    if not text:
        return

    logger.info("\u2709\ufe0f  USER [%s] (%s): %s", wa_phone, display_name or "?", text[:200])
    response = await handle_message(
        sender_phone=wa_phone, text=text, message_id=message_id,
        display_name=display_name,
    )
    await whatsapp_client.send_text_message(wa_phone, response)
    logger.info("\U0001f916 BOT  \u2192 [%s]: %s", wa_phone, response[:200])


def _greet(name: Optional[str], template: str) -> str:
    """Occasionally personalize a greeting with the user's display name."""
    if not name:
        return template
    first = name.split()[0]
    # Personalize ~60% of the time for a natural feel
    if random.random() < 0.6:
        # Replace the first line's opening with a personalized version
        if template.startswith("Yooo, welcome"):
            return template.replace("Yooo, welcome to", f"Yooo {first}! Welcome to", 1)
        if template.startswith("Welcome back!"):
            return template.replace("Welcome back!", f"Welcome back {first}!", 1)
        if template.startswith("Hey hey!"):
            return template.replace("Hey hey!", f"Hey {first}!", 1)
    return template


OFF_TOPIC_RESPONSES = [
    "Haha, I appreciate the energy but I'm strictly a birthday bot! \U0001f382\n\n"
    "I'm here to celebrate Raqib's birthday (March 29th) and give away "
    "free airtime and data. That's my whole deal!\n\n"
    "Send a birthday wish to get started, or type *help* for the guide.",

    "Love the curiosity, but I only know one thing: "
    "birthday vibes and free airtime/data! \U0001f389\n\n"
    "Send Raqib a birthday wish and let's get you your gift.\n"
    "Type *help* if you need examples.",

    "I wish I could help with that, but I'm just a birthday bot! \U0001f60a\n\n"
    "My job is simple: you wish Raqib a happy birthday, "
    "and I send you free airtime or data. Fair trade, right?\n\n"
    "Drop that birthday wish and let's go! \U0001f382",
]


async def handle_message(
    sender_phone: str,
    text: str,
    message_id: Optional[str] = None,
    display_name: Optional[str] = None,
) -> str:
    """Main message router — implements the wish-first giveaway flow."""
    if not intent_classifier or not user_store or not config_store:
        return CONFUSED_RESPONSE

    # 1. Get or create user (save display name from WhatsApp profile)
    user = await user_store.get_or_create(sender_phone, display_name=display_name)
    user_id: int = user["id"]
    is_qualified: bool = user["is_qualified"]
    gift_claimed: bool = user["gift_claimed"]
    is_admin: bool = user.get("is_admin", False)
    name: Optional[str] = user.get("display_name") or display_name

    # 2. Check if giveaway is active
    giveaway_active = await config_store.is_active()

    # 3. Classify intent
    parsed = await intent_classifier.classify(text)
    logger.info(
        "Intent: %s (confidence=%.2f) qualified=%s claimed=%s admin=%s | %s",
        parsed.intent, parsed.confidence, is_qualified, gift_claimed, is_admin,
        text[:80],
    )

    # 4. Handle universal intents (work regardless of user state)
    if parsed.intent == "greeting":
        if gift_claimed and not is_admin:
            return _greet(name, GREETING_GIFT_CLAIMED)
        if is_qualified:
            return _greet(name, GREETING_QUALIFIED)
        return _greet(name, GREETING_NEW_USER)

    if parsed.intent == "help":
        return HELP_TEXT

    if parsed.intent == "balance_check":
        return await handle_balance_check()

    if parsed.intent == "off_topic":
        return random.choice(OFF_TOPIC_RESPONSES)

    # 5. Giveaway paused?
    if not giveaway_active:
        return GIVEAWAY_PAUSED

    # 6. User has already claimed their gift (admins bypass this)
    if gift_claimed and not is_admin:
        return GIFT_ALREADY_CLAIMED

    # 7. User NOT yet qualified — must send a birthday wish first
    if not is_qualified:
        if parsed.intent == "birthday_wish":
            return await handle_birthday_wish(user_id, sender_phone, text, message_id, name)

        # They tried to request airtime/data without wishing first
        if parsed.intent in ("airtime_purchase", "data_purchase"):
            return WISH_PROMPT_FOR_UNQUALIFIED

        # Anything else from an unqualified user — nudge toward wishing
        nudge = name and random.random() < 0.5
        prefix = f"{name.split()[0]}, I" if nudge and name else "I"
        return (
            f"{prefix} see you! \U0001f440 But before anything else, send a *birthday wish* "
            "for Raqib to unlock your free airtime/data.\n\n"
            "Just type something from the heart \u2014 \"Happy birthday Raqib!\", "
            "a prayer, a poem, whatever feels right. \U0001f382"
        )

    # 8. User IS qualified — handle their gift request
    if parsed.intent == "airtime_purchase":
        return await handle_airtime_purchase(user_id, sender_phone, parsed, message_id)

    if parsed.intent == "data_purchase":
        return await handle_data_purchase(user_id, sender_phone, parsed, message_id)

    if parsed.intent == "birthday_wish":
        # Already qualified — thank them but remind about claiming
        thanks = f"Aww {name.split()[0]}," if name and random.random() < 0.5 else "Aww,"
        return (
            f"{thanks} another wish! Raqib says thank you! \U0001f970\n\n"
            "You're already qualified \u2014 go ahead and claim your gift!\n"
            'Just tell me like: "Send 200 MTN airtime to 08012345678" '
            'or "1GB Glo data for 07098765432"'
        )

    return CONFUSED_RESPONSE


# ── Birthday Wish Handler ────────────────────────────────────────────────────

async def handle_birthday_wish(
    user_id: int,
    sender_phone: str,
    wish_text: str,
    message_id: Optional[str] = None,
    display_name: Optional[str] = None,
) -> str:
    """Score a birthday wish and qualify the user if it passes."""
    if not intent_classifier or not wish_store or not user_store or not config_store:
        return "Something went wrong. Try again in a moment."

    # Get the threshold
    threshold = await config_store.get_wish_threshold()

    # Score the wish
    wish_result = await intent_classifier.score_wish(wish_text)
    passed = wish_result.score >= threshold

    # Record the attempt
    await wish_store.record_wish(
        user_id=user_id,
        wa_phone=sender_phone,
        message_text=wish_text,
        score=wish_result.score,
        passed=passed,
        llm_feedback=wish_result.feedback,
        message_id=message_id,
    )

    logger.info(
        "Wish scored: %.2f (threshold=%.2f, passed=%s) for user %s",
        wish_result.score, threshold, passed, sender_phone,
    )

    first = display_name.split()[0] if display_name else None

    if passed:
        # Qualify the user!
        await user_store.qualify(user_id)

        feedback = wish_result.feedback or "That was beautiful!"
        opener = f"{first}, you're in!" if first else "You're in!"
        return (
            f"{feedback} \U0001f389\n\n"
            f"{opener} Raqib appreciates the love.\n\n"
            f"Now for your gift \u2014 tell me what you'd like:\n"
            f"\u2022 Airtime (up to \u20a6500) to any Nigerian number\n"
            f"\u2022 Data (up to \u20a6500 worth) to any Nigerian number\n\n"
            f'Just say something like "Send 200 MTN airtime to 08012345678" '
            f'or "1GB Glo data for 07098765432" \U0001f381'
        )

    # Didn't pass — encourage retry
    attempt_count = await wish_store.count_attempts(user_id)
    feedback = wish_result.feedback or "Try something more heartfelt!"

    if attempt_count <= 1:
        return (
            f"{feedback}\n\n"
            f"I need a proper birthday wish for Raqib to let you through! "
            f"A prayer, a shoutout, \"happy birthday\" \u2014 make it real. \U0001f60a"
        )
    elif attempt_count <= 3:
        name_bit = f" {first}" if first else ""
        return (
            f"{feedback}\n\n"
            f"You've tried {attempt_count} times{name_bit} \u2014 you're close! "
            f"Just send Raqib a genuine birthday message and you're in. \U0001f4aa"
        )
    else:
        return (
            f"{feedback}\n\n"
            f"Okay {attempt_count} attempts so far! Here's a tip: just say "
            f"\"Happy birthday Raqib, wishing you the best\" and you'll be golden. \U0001f31f"
        )


# ── Purchase Handlers ────────────────────────────────────────────────────────

async def handle_airtime_purchase(
    user_id: int,
    sender_phone: str,
    parsed: ParsedIntent,
    message_id: Optional[str] = None,
) -> str:
    if not vtu_service or not config_store or not user_store:
        return "Airtime service is temporarily unavailable. Try again shortly."

    if parsed.amount is None:
        return MISSING_AMOUNT

    amount = parsed.amount
    max_gift = await config_store.get_max_gift_amount()
    if amount > max_gift:
        return (
            f"The birthday gift cap is \u20a6{max_gift:,.0f} per person.\n"
            f"Try a smaller amount! \U0001f60a"
        )
    if amount < 50:
        return "Minimum airtime is \u20a650. Try a bit more!"

    phone = parsed.phone or sender_phone
    phone = normalize_phone_number(phone)
    if not validate_phone_number(phone):
        return MISSING_PHONE.format(
            amount=f"\u20a6{int(amount)}", network=parsed.network or "MTN", data="1GB"
        )

    network = parsed.network
    if not network and plans_cache:
        network = plans_cache.detect_network_from_phone(phone)
    if not network:
        return MISSING_NETWORK

    # Budget check
    budget_ok = await config_store.increment_spent(amount)
    if not budget_ok:
        return BUDGET_EXHAUSTED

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
                context={
                    "channel": "whatsapp",
                    "message_id": message_id,
                    "user_id": user_id,
                    **payload_signature,
                },
                executor=lambda: vtu_service.purchase_airtime(
                    mobile_number=phone, amount=amount, network=network,
                ),
            )
        else:
            result = await vtu_service.purchase_airtime(
                mobile_number=phone, amount=amount, network=network,
            )

        from_cache = bool(result.get("_from_idempotency_cache"))
        tx_ref = result.get("transaction_id") or result.get("reference") or "N/A"

        if from_cache:
            return (
                f"This airtime was already sent! \u2705\n\n"
                f"\u2022 Network: {network.upper()}\n"
                f"\u2022 Phone: {phone}\n"
                f"\u2022 Amount: \u20a6{amount:,.0f}\n"
                f"\u2022 Ref: {tx_ref}"
            )

        # Mark gift as claimed
        await user_store.claim_gift(user_id)

        return (
            f"Boom! Airtime sent! \U0001f389\U0001f389\n\n"
            f"\u2022 Network: {network.upper()}\n"
            f"\u2022 Phone: {phone}\n"
            f"\u2022 Amount: \u20a6{amount:,.0f}\n"
            f"\u2022 Ref: {tx_ref}\n\n"
            f"That's your birthday gift from Raqib \u2014 enjoy! \U0001f382\n"
            f"Spread the word so others can get theirs too!"
        )

    except DuplicateInProgressError:
        return "Hold tight \u2014 your airtime request is already being processed! \u23f3"
    except VTUAPIException as exc:
        # Refund the budget since it failed
        with suppress(Exception):
            await config_store.increment_spent(-amount)
        return f"Airtime request failed: {exc}\nTry again in a moment."
    except Exception:
        logger.exception("Unexpected airtime execution error")
        with suppress(Exception):
            await config_store.increment_spent(-amount)
        return "Something went wrong. Try again in a moment."


async def handle_data_purchase(
    user_id: int,
    sender_phone: str,
    parsed: ParsedIntent,
    message_id: Optional[str] = None,
) -> str:
    if not vtu_service or not plans_cache or not config_store or not user_store:
        return "Data service is temporarily unavailable. Try again shortly."

    if parsed.data_size_mb is None:
        return MISSING_DATA_SIZE

    target_mb = parsed.data_size_mb

    phone = parsed.phone or sender_phone
    phone = normalize_phone_number(phone)
    if not validate_phone_number(phone):
        return MISSING_PHONE.format(
            amount="", network=parsed.network or "MTN", data=f"{target_mb}MB"
        )

    network = parsed.network or plans_cache.detect_network_from_phone(phone)
    if not network:
        return MISSING_NETWORK

    plans = await plans_cache.get_all_plans(network=network)
    if not plans:
        identifier = plans_cache.PRIMARY_NETWORK_IDENTIFIER.get(network)
        if identifier:
            with suppress(Exception):
                raw_plans = await vtu_service.get_data_plans(identifier)
                plans = [
                    p
                    for p in [plans_cache._parse_plan(item, network, identifier) for item in raw_plans]
                    if p is not None
                ]

    selected = select_best_plan(plans, target_mb)
    if not selected:
        return f"No data plan available for {network.upper()} right now. Try again."

    # Check gift cap
    max_gift = await config_store.get_max_gift_amount()
    if selected.amount > max_gift:
        return (
            f"That plan costs \u20a6{selected.amount:,.0f} but the birthday gift cap "
            f"is \u20a6{max_gift:,.0f}. Try a smaller data size! \U0001f60a"
        )

    # Budget check
    budget_ok = await config_store.increment_spent(selected.amount)
    if not budget_ok:
        return BUDGET_EXHAUSTED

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
                context={
                    "channel": "whatsapp",
                    "message_id": message_id,
                    "user_id": user_id,
                    **payload_signature,
                },
                executor=lambda: vtu_service.purchase_data(
                    mobile_number=phone,
                    plan_code=selected.plan_code,
                    network_identifier=selected.network_identifier,
                ),
            )
        else:
            result = await vtu_service.purchase_data(
                mobile_number=phone,
                plan_code=selected.plan_code,
                network_identifier=selected.network_identifier,
            )

        from_cache = bool(result.get("_from_idempotency_cache"))
        tx_ref = result.get("transaction_id") or result.get("reference") or "N/A"

        if from_cache:
            return (
                f"This data was already sent! \u2705\n\n"
                f"\u2022 Network: {network.upper()}\n"
                f"\u2022 Phone: {phone}\n"
                f"\u2022 Plan: {selected.label}\n"
                f"\u2022 Cost: \u20a6{selected.amount:,.0f}\n"
                f"\u2022 Ref: {tx_ref}"
            )

        # Mark gift as claimed
        await user_store.claim_gift(user_id)

        return (
            f"Boom! Data sent! \U0001f389\U0001f389\n\n"
            f"\u2022 Network: {network.upper()}\n"
            f"\u2022 Phone: {phone}\n"
            f"\u2022 Plan: {selected.label}\n"
            f"\u2022 Cost: \u20a6{selected.amount:,.0f}\n"
            f"\u2022 Ref: {tx_ref}\n\n"
            f"That's your birthday gift from Raqib \u2014 enjoy! \U0001f382\n"
            f"Spread the word so others can get theirs too!"
        )

    except DuplicateInProgressError:
        return "Hold tight \u2014 your data request is already being processed! \u23f3"
    except VTUAPIException as exc:
        with suppress(Exception):
            await config_store.increment_spent(-selected.amount)
        return f"Data request failed: {exc}\nTry again in a moment."
    except Exception:
        logger.exception("Unexpected data execution error")
        with suppress(Exception):
            await config_store.increment_spent(-selected.amount)
        return "Something went wrong. Try again in a moment."


async def handle_balance_check() -> str:
    if not vtu_service:
        return "Balance check unavailable right now."
    try:
        info = await vtu_service.get_balance()
        balance = info.get("balance", 0)
        return f"RaqBlitz Giveaway Balance: \u20a6{balance:,.2f} \U0001f4b0"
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
