from __future__ import annotations

import asyncio
import hmac
import hashlib
import json
import logging
import os
import random
import re
from contextlib import suppress
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Any

import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from src.services.db import Database
from src.services.giveaway_config_store import GiveawayConfigStore
from src.services.giveaway_engine import GiveawayEngine
from src.services.intent_classifier import IntentClassifier, ParsedIntent
from src.services.message_store import MessageStore
from src.services.user_store import UserStore
from src.services.wish_store import WishStore
from src.services.vtpass_vtu_service import (
    VTUAPIException,
    VTPassVTUService,
    normalize_phone_number,
    validate_phone_number,
)
from src.services.transaction_guard import DuplicateInProgressError, TransactionGuard
from src.services.transaction_store import TransactionStore
from src.services.vtu_plans_cache import DataPlan, VTUPlansCache
from whatsapp.config import WhatsAppConfig
from whatsapp.whatsapp_client import WhatsAppClient

# ── Logging Setup (terminal + file) ────────────────────────────────────────
LOG_DIR = Path(__file__).resolve().parent.parent / "src" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Root logger: console + file
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

_webhook_file_handler = RotatingFileHandler(
    LOG_DIR / "webhook.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8",
)
_webhook_file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
_webhook_file_handler.setLevel(logging.INFO)
logging.getLogger().addHandler(_webhook_file_handler)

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
    title="DashBot",
    version="3.0.0",
    description="WhatsApp bot for Raqib's March 29th birthday airtime & data giveaway",
)

# ── Global Services ──────────────────────────────────────────────────────────

whatsapp_client: Optional[WhatsAppClient] = None
redis_client: Optional[redis.Redis] = None
vtu_service: Optional[VTPassVTUService] = None
plans_cache: Optional[VTUPlansCache] = None
transaction_guard: Optional[TransactionGuard] = None
intent_classifier: Optional[IntentClassifier] = None
db: Optional[Database] = None
transaction_store: Optional[TransactionStore] = None
user_store: Optional[UserStore] = None
wish_store: Optional[WishStore] = None
config_store: Optional[GiveawayConfigStore] = None
giveaway_engine: Optional[GiveawayEngine] = None
message_store: Optional[MessageStore] = None

_startup_lock = asyncio.Lock()
_initialized = False


# ── Personality & Response Templates ─────────────────────────────────────────
# v3.1: short, punchy, street-smart. No walls of text. No em dashes.
# Think: that one friend who talks fast and keeps it real.

GREETING_NEW_USER = (
    "You came for free data abi? I rate the hustle. 😂🙌\n\n"
    "I'm DashBot btw, my guy, *Raqib*, dey do birthday giveaway for *March 29*.\n\n"
    "Drop a 🔥 birthday wish for him and make it *personal*, *warm*, and *sincere*. Let your wish score 85%+ and you unlock free airtime, data and cash!💰"
)

MONEY_REQUEST_RESPONSES = [
    (
        "Ehen? You don already dey smell alert? 😂 My guy, this na *DashBot*, not CBN branch.\n\n"
        "We no dey drop transfer here. Na VTU straight — airtime or data go land for your phone jejely. "
        "If na money you dey find, you don enter wrong WhatsApp channel my brother.\n\n"
        "Do the needful: Wish Raqib happy birthday or ask for airtime/data like others. No dey dull."
    ),
    (
        "Alert request don land 😂\n\n"
        "My friend, this na birthday airtime giveaway, not 'abeg send me credit' group. "
        "If na transfer you dey find, e no dey here. Go meet your sugar mummy or village people 😂"
    ),
    (
        "Money ke? 😂 I love the confidence.\n\n"
        "DashBot dey give *credit on your line*, not currency in your pocket. "
        "Unlock with a wish, then pick airtime or data. That na the game."
    ),
]

GREETING_QUALIFIED = (
    "Yoo you're back! 🛸\n"
    "You've unlocked a reward!\n"
    "Tell me what you want, airtime or data.\n"
    "Just tell me the amount, network, and phone number 😏"
)

HELP_TEXT = (
    "*DashBot* 🎉\n\n"
    "*Step 1:* Send Raqib a birthday wish\n"
    "*Step 2:* Score *85%+* and unlock a reward!\n\n"
    "💡 *What scores high:*\n"
    "• Mention *Raqib* by name\n"
    "• Add a prayer, blessing, or heartfelt message\n"
    "• Make it personal and warm: poems, pidgin, freestyle all count!\n\n"
    "Airtime or data, any network, any Nigerian number. Just type naturally!"
)

WISH_PROMPT_FOR_UNQUALIFIED = (
    "You wan collect without greeting celebrant? Wild 😂\n\n"
    "Drop a *fire* birthday message for my guy, *Raqib*.\n"
    "Score 85%+ and you unlock a reward! 🔥"
)

GIVEAWAY_PAUSED = (
    "Giveaway is on a quick break rn ⏸️\n"
    "Check back soon!"
)

# GIFT_ALREADY_CLAIMED = (
#     "You don collect your gift already nau! 🎁\n\n"
#     "Omo you calm down, no be buffet line 😂\n\n"
#     "One person, one gift. Rest abeg."
# )

GIFT_ALREADY_CLAIMED = (
    "No be Gadus be this?! 👀\n\n"
    "You don collect your gift already nau! 🎁\n\n"
    "One person, one gift. Rest abeg."
)

BUDGET_EXHAUSTED = (
    "Ahh, vault don empty 😭\n"
    "Money don burn finish.\n"
    "Giveaway don finish."
)

CONFUSED_RESPONSE = (
    "I no understand that one o 🤔\n"
    "Type *help* to see how it works!"
)

MISSING_PHONE = (
    "Who I wan send am give? 😂\n\n"
    'Try like: "Send {amount} {network} airtime to 08012345678"'
)

MISSING_NETWORK = (
    "Which network? *MTN*, *Glo*, *Airtel*, or *9mobile*?\n\n"
    "Just add the network to your request."
)

MISSING_AMOUNT = (
    "How much airtime do you need?\n"
    'E.g. "200 MTN airtime to 08012345678"'
)

MISSING_DATA_SIZE = (
    "Be specific abeg 😌\n"
    "How much data?\n"
    "Tell me the size and network"
)

NON_TEXT_MESSAGE = (
    "I only read text for now! 📝\n"
    "Type your birthday wish or airtime/data request."
)

# Fun error messages (randomly picked when VTU fails)
VTU_ERROR_RESPONSES = [
    "Network do us strong thing 😩\nRun am again in a minute.",
    "Server dey form hard guy 😑\nRetry now, e fit work.",
    "Omo the network wahala'd us 😑\nTry again shortly, we go sort am!",
]


# ── App Lifecycle ────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event() -> None:
    global whatsapp_client, redis_client, vtu_service, plans_cache
    global transaction_guard, intent_classifier, db, transaction_store
    global user_store, wish_store, config_store, giveaway_engine
    global message_store, _initialized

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
        giveaway_engine = GiveawayEngine(db)
        message_store = MessageStore(db)

        vtu_service = VTPassVTUService()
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
        logger.info("DashBot v3.0 initialized")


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
        "service": "DashBot",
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
            "vtu_configured": bool(vtu_service and vtu_service.api_key),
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

    # Resolve conversation session for persistent tracking
    session = None
    if message_store:
        with suppress(Exception):
            session = await message_store.get_or_create_session(wa_phone)

    if message_type != "text":
        logger.info("✉️  USER [%s]: <%s message>", wa_phone, message_type)
        if session and message_store:
            with suppress(Exception):
                await message_store.record_inbound(
                    session_id=session["id"], wa_phone=wa_phone,
                    wa_message_id=message_id, message_type=message_type,
                )
        await whatsapp_client.send_text_message(wa_phone, NON_TEXT_MESSAGE)
        if session and message_store:
            with suppress(Exception):
                await message_store.record_outbound(
                    session_id=session["id"], wa_phone=wa_phone,
                    content=NON_TEXT_MESSAGE,
                )
        return

    text = str((message.get("text") or {}).get("body", "")).strip()
    if not text:
        return

    logger.info("✉️  USER [%s] (%s): %s", wa_phone, display_name or "?", text[:200])

    # Load recent conversation context for this user
    convo_history = await _get_convo_context(wa_phone)

    metadata: dict[str, Any] = {}
    response = await handle_message(
        sender_phone=wa_phone, text=text, message_id=message_id,
        display_name=display_name, convo_history=convo_history,
        metadata=metadata,
    )
    await whatsapp_client.send_text_message(wa_phone, response)
    logger.info("🤖 BOT  -> [%s]: %s", wa_phone, response[:200])

    if session and message_store:
        user_id = metadata.get("user_id")
        intent = metadata.get("intent")
        with suppress(Exception):
            await message_store.update_session_user(session["id"], user_id)
        with suppress(Exception):
            await message_store.record_inbound(
                session_id=session["id"], wa_phone=wa_phone,
                content=text, wa_message_id=message_id,
                user_id=user_id, intent=intent,
            )
        with suppress(Exception):
            await message_store.record_outbound(
                session_id=session["id"], wa_phone=wa_phone,
                content=response[:4000], user_id=user_id,
            )

    # Save this exchange for context on next message
    await _save_convo_context(wa_phone, text, response[:200])


def _greet(name: Optional[str], template: str) -> str:
    """Occasionally personalize a greeting with the user's display name."""
    if not name:
        return template
    first = name.split()[0]
    if random.random() < 0.6:
        if template.startswith("*DashBot* on duty!"):
            return template.replace("*DashBot* on duty!", f"{first}, *DashBot* on duty!", 1)
        if template.startswith("Yooo welcome"):
            return template.replace("Yooo welcome", f"Yooo {first}! Welcome", 1)
        if template.startswith("Yoo you're"):
            return template.replace("Yoo you're", f"Yoo {first}! You're", 1)
        if template.startswith("You don collect"):
            return template.replace("You don collect", f"{first}, you don collect", 1)
        if template.startswith("Omo you don"):
            return template.replace("Omo you don", f"{first} you don", 1)
    return template


OFF_TOPIC_RESPONSES = [
    "Lol I'm just a birthday bot o! 😂\n"
    "Send Raqib a birthday wish and grab your free airtime/data.",
    "Haha nice try but I only do birthday vibes + free airtime/data! 🎉\n"
    "Drop a wish for Raqib and let's go!",
    "That's above my pay grade fam 😂\n"
    "I just give out free airtime/data for Raqib's birthday. Wish him happy birthday to start!",
]

BANTER_RECOVERY_RESPONSES = [
    "No catch feelings, na cruise ejeh 😭"
    "No vex. Your unlocked cap na *\u20a6{tier:,}*.\n"
    "Pick airtime or data and send number make I run am.",

    "I just whine you small, na cruise werey 😂\n\n"
    "Your valid tier na *\u20a6{tier:,}*.\n"
    "Which one you want? Airtime or data.",

    "Na play I dey play, no hard feelings 😌\n\n"
    "Your unlocked reward na *\u20a6{tier:,}*.\n"
    "Airtime or data? Which one you want boss make I run am."
]

# Sarcastic responses when someone insults or disrespects Raqib
RAQIB_DEFENSE_RESPONSES = [
    "Omo watch your mouth o! 😤 Raqib is out here giving FREE airtime on his birthday "
    "and you're here catching feelings? Show some respect abeg! 🎉",
    "Hol' up ✋ You're really disrespecting the guy who's literally giving away free "
    "airtime/data?? On HIS birthday?? The audacity 💀😂",
    "Ahn ahn! Na the person wey dey dash free credit you dey abuse? 😭 "
    "You no real oo. Apologize and send him a birthday wish joor!🎂",
    "Bros calm down na 😂 Raqib is literally spending his own money to give you "
    "FREE stuff and this is how you thank him? Drop a wish and be nice! 🎁",
    "You're insulting the birthday boy?? The one giving you FREE airtime?? 😤😂 "
    "Try again with a birthday wish and maybe he'll forgive you!",
]


# ── Conversation Context (Redis-backed, last 3 exchanges) ──────────────────

CONVO_TTL = 600  # 10 minutes
PURCHASE_CONTEXT_TTL = 1800  # 30 minutes

async def _get_convo_context(wa_phone: str) -> list[dict[str, str]]:
    """Retrieve recent conversation history for this user from Redis."""
    if not redis_client:
        return []
    try:
        key = f"convo:{wa_phone}"
        raw = await redis_client.get(key)
        if raw:
            return json.loads(raw)
    except Exception:
        pass
    return []


async def _save_convo_context(
    wa_phone: str, user_msg: str, bot_msg: str,
) -> None:
    """Append this exchange and keep only the last 3 pairs."""
    if not redis_client:
        return
    try:
        key = f"convo:{wa_phone}"
        history = await _get_convo_context(wa_phone)
        history.append({"user": user_msg, "bot": bot_msg})
        history = history[-3:]  # keep last 3 exchanges
        await redis_client.set(key, json.dumps(history), ex=CONVO_TTL)
    except Exception:
        pass


async def _get_purchase_context(wa_phone: str) -> dict[str, Any]:
    if not redis_client:
        return {}
    try:
        key = f"purchase_ctx:{wa_phone}"
        raw = await redis_client.get(key)
        if raw:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


async def _save_purchase_context(wa_phone: str, payload: dict[str, Any]) -> None:
    if not redis_client:
        return
    try:
        key = f"purchase_ctx:{wa_phone}"
        await redis_client.set(key, json.dumps(payload), ex=PURCHASE_CONTEXT_TTL)
    except Exception:
        pass


def _is_reward_banter(text_lower: str) -> bool:
    complaint_terms = {
        "prank", "pranked", "bait", "fraud", "scam", "deceive", "deceived",
        "trick", "tricked", "lie", "lied", "broke",
    }
    reward_terms = {
        "reward", "tier", "amount", "airtime", "data", "plan", "naira", "gb", "mb",
    }
    has_complaint = any(term in text_lower for term in complaint_terms)
    has_reward_context = any(term in text_lower for term in reward_terms)
    return has_complaint and has_reward_context


def _looks_like_phone_correction(text_lower: str, has_phone: bool) -> bool:
    if not has_phone:
        return False
    correction_cues = [
        "sorry send",
        "send am to",
        "send it to",
        "send to",
        "wrong number",
        "change number",
        "use this number",
    ]
    return any(cue in text_lower for cue in correction_cues)


def _apply_airtime_context_hints(
    parsed: ParsedIntent,
    text: str,
    purchase_context: dict[str, Any],
) -> ParsedIntent:
    if purchase_context.get("kind") != "airtime":
        return parsed

    has_phone = bool(parsed.phone)
    is_phone_correction = _looks_like_phone_correction(text.lower(), has_phone)

    if parsed.network is None:
        ctx_network = purchase_context.get("network")
        if isinstance(ctx_network, str):
            parsed.network = ctx_network

    if parsed.amount is None and (is_phone_correction or parsed.phone is None):
        ctx_amount = purchase_context.get("amount")
        if isinstance(ctx_amount, (int, float)) and 50 <= float(ctx_amount) <= 50000:
            parsed.amount = float(ctx_amount)

    return parsed


def _apply_data_context_hints(
    parsed: ParsedIntent,
    text: str,
    purchase_context: dict[str, Any],
) -> ParsedIntent:
    if purchase_context.get("kind") != "data":
        return parsed

    has_phone = bool(parsed.phone)
    is_phone_correction = _looks_like_phone_correction(text.lower(), has_phone)

    if parsed.network is None:
        ctx_network = purchase_context.get("network")
        if isinstance(ctx_network, str):
            parsed.network = ctx_network

    if parsed.data_size_mb is None and (is_phone_correction or parsed.phone is None):
        ctx_size = purchase_context.get("data_size_mb")
        if isinstance(ctx_size, int) and ctx_size > 0:
            parsed.data_size_mb = ctx_size

    return parsed


def _resolve_delivery_phone(phone: str) -> str:
    if not vtu_service or not getattr(vtu_service, "is_sandbox", False):
        return phone

    sandbox_phone = normalize_phone_number(
        os.getenv("VTPASS_SANDBOX_TEST_PHONE", "08011111111").strip()
    )
    if not validate_phone_number(sandbox_phone):
        logger.warning("Invalid VTPASS_SANDBOX_TEST_PHONE=%s; using user phone %s", sandbox_phone, phone)
        return phone

    if phone != sandbox_phone:
        logger.info("Sandbox mode override: target_phone=%s -> %s", phone, sandbox_phone)
    return sandbox_phone


def _should_unlock_on_consistent_near_miss(
    score: float,
    unlock_threshold: float,
    attempt_count: int,
    recent_scores: list[float],
) -> bool:
    return (
        score < unlock_threshold
        and score >= 0.8
        and attempt_count >= 3
        and len(recent_scores) == 3
        and min(recent_scores) >= 0.75
    )


async def handle_message(
    sender_phone: str,
    text: str,
    message_id: Optional[str] = None,
    display_name: Optional[str] = None,
    convo_history: Optional[list[dict[str, str]]] = None,
    metadata: Optional[dict] = None,
) -> str:
    """Main message router -- implements the wish-first giveaway flow."""
    if not intent_classifier or not user_store or not config_store:
        return CONFUSED_RESPONSE

    # 1. Get or create user (save display name from WhatsApp profile)
    user = await user_store.get_or_create(sender_phone, display_name=display_name)
    user_id: int = user["id"]
    if metadata is not None:
        metadata["user_id"] = user_id
    gift_claimed: bool = user["gift_claimed"]
    is_admin: bool = user.get("is_admin", False)
    reward_tier: Optional[int] = user.get("reward_tier")
    name: Optional[str] = user.get("display_name") or display_name
    purchase_context = await _get_purchase_context(sender_phone)

    # ── Admin slash commands (before intent classification) ──
    text_stripped = text.strip().lower()

    if text_stripped == "/delete_user" and is_admin:
        try:
            # 1. Reset user flags (qualified, gift claimed)
            await user_store.reset_user(user_id)

            # 2. Delete birthday wishes
            deleted_wishes = 0
            if wish_store:
                deleted_wishes = await wish_store.delete_wishes(user_id)

            # 3. Clear Redis idempotency keys for this user
            if redis_client:
                pattern = f"whatsapp:*:{sender_phone}*"
                keys = await redis_client.keys(pattern)
                if keys:
                    await redis_client.delete(*keys)

            logger.info(
                "🗑️ Admin reset: user_id=%d phone=%s wishes_deleted=%d",
                user_id, sender_phone, deleted_wishes,
            )
            return (
                f"Your record has been wiped clean!\n\n"
                f"• Qualification: reset\n"
                f"• Gift status: reset\n"
                f"• Reward tier: reset\n"
                f"• Birthday wishes: {deleted_wishes} deleted\n\n"
                f"You're now a fresh user. Send a birthday wish to start over! 🎂"
            )
        except Exception as exc:
            logger.error("Failed to reset user %s: %s", user_id, exc, exc_info=True)
            return "Something went wrong resetting your account. Try again."

    if text_stripped == "/delete_user" and not is_admin:
        return "Nice try 😏 This command is for admins only!"

    # 2. Check if giveaway is active
    giveaway_active = await config_store.is_active()

    # 3. Classify intent (with conversation context for follow-ups)
    parsed = await intent_classifier.classify(text, convo_history=convo_history)
    if metadata is not None:
        metadata["intent"] = parsed.intent
    logger.info(
        "Intent: %s (confidence=%.2f) tier=%s claimed=%s admin=%s | %s",
        parsed.intent, parsed.confidence, reward_tier, gift_claimed, is_admin,
        text[:80],
    )

    # 4. Handle universal intents (work regardless of user state)
    if parsed.intent == "greeting":
        if gift_claimed and not is_admin:
            return _greet(name, GIFT_ALREADY_CLAIMED)
        if reward_tier:
            return _greet(name, GREETING_QUALIFIED)
        return _greet(name, GREETING_NEW_USER)

    if parsed.intent == "help":
        return HELP_TEXT

    if parsed.intent == "balance_check":
        return await handle_balance_check()

    if parsed.intent == "money_request":
        return random.choice(MONEY_REQUEST_RESPONSES)

    if parsed.intent == "off_topic":
        if reward_tier and _is_reward_banter(text.lower()):
            return random.choice(BANTER_RECOVERY_RESPONSES).format(tier=reward_tier)

        # Check if user is insulting/disrespecting Raqib
        text_lower = text.lower()
        insult_words = [
            "craze", "crazy", "mad", "stupid", "fool", "idiot", "mumu",
            "oloshi", "werey", "ode", "dumb", "useless", "rubbish",
            "nonsense", "scam", "fraud", "fake", "thief", "wicked",
            "hate", "suck", "trash", "worst", "terrible", "annoying",
        ]
        mentions_raqib = "raqib" in text_lower or "raqeeb" in text_lower or "birthday boy" in text_lower
        has_insult = any(w in text_lower for w in insult_words)

        if has_insult and mentions_raqib:
            return random.choice(RAQIB_DEFENSE_RESPONSES)
        if has_insult:
            return random.choice(RAQIB_DEFENSE_RESPONSES)

        return random.choice(OFF_TOPIC_RESPONSES)

    # 5. Giveaway paused?
    if not giveaway_active:
        return GIVEAWAY_PAUSED

    # 6. User has already claimed their gift (admins bypass this)
    if gift_claimed and not is_admin:
        return GIFT_ALREADY_CLAIMED

    # 7. User has NOT unlocked a reward tier: must send a fire birthday wish
    if not reward_tier:
        if parsed.intent == "birthday_wish":
            return await handle_birthday_wish(user_id, sender_phone, text, message_id, name)

        if parsed.intent in ("airtime_purchase", "data_purchase"):
            return WISH_PROMPT_FOR_UNQUALIFIED

        first = name.split()[0] if name else None
        prefix = f"{first}, send" if first and random.random() < 0.5 else "Send"
        return (
            f"{prefix} Raqib a *birthday wish* first to unlock your reward! 🎂\n"
            "Score 85%+ and you're in! A prayer, poem, or anything heartfelt 🔥"
        )

    # 8. User HAS a reward tier: handle their gift request (bait-and-roast)
    if parsed.intent == "airtime_purchase":
        return await handle_airtime_purchase(
            user_id, sender_phone, parsed, message_id, text=text,
            reward_tier=reward_tier, purchase_context=purchase_context,
        )

    if parsed.intent == "data_purchase":
        return await handle_data_purchase(
            user_id, sender_phone, parsed, message_id, text=text, reward_tier=reward_tier,
            purchase_context=purchase_context,
        )

    if parsed.intent == "birthday_wish":
        return (
            "Raqib says thanks! 🥰 You already unlocked your reward!\n"
            'Claim it now! E.g. "Send 200 MTN airtime to 08012345678" 😏'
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
    """Score a birthday wish. Only 85%+ unlocks a reward tier."""
    if not intent_classifier or not wish_store or not user_store or not config_store:
        return "Something went wrong. Try again in a moment."
    if not giveaway_engine:
        return "Something went wrong. Try again in a moment."

    config = await config_store.get_config()
    unlock_threshold = float(config.get("reward_unlock_threshold", 0.85))

    wish_result = await intent_classifier.score_wish(wish_text)
    score = wish_result.score
    passed = score >= unlock_threshold

    await wish_store.record_wish(
        user_id=user_id,
        wa_phone=sender_phone,
        message_text=wish_text,
        score=score,
        passed=passed,
        llm_feedback=wish_result.feedback,
        message_id=message_id,
    )

    logger.info(
        "Wish scored: %.2f (gate=%.2f, unlocked=%s) for user %s | feedback=%s",
        score, unlock_threshold, passed, sender_phone,
        wish_result.feedback[:80] if wish_result.feedback else "",
    )

    attempt_count = await wish_store.count_attempts(user_id)
    recent_attempts = await wish_store.get_attempts(user_id, limit=3)
    recent_scores = [float(a.get("score", 0)) for a in recent_attempts]

    consistent_near_miss_unlock = _should_unlock_on_consistent_near_miss(
        score=score,
        unlock_threshold=unlock_threshold,
        attempt_count=attempt_count,
        recent_scores=recent_scores,
    )

    should_unlock = passed or consistent_near_miss_unlock

    if should_unlock:
        try:
            tier = await giveaway_engine.assign_tier(score)
        except RuntimeError:
            logger.exception("Tier assignment failed for user %s", sender_phone)
            return "Something went wrong. Try again in a moment."

        if tier is None:
            return GiveawayEngine.get_all_tiers_gone_response()

        try:
            was_set = await user_store.set_reward_tier(user_id, tier)
            if not was_set:
                await giveaway_engine.release_tier(tier)
                return (
                    "You already unlocked your reward! 🎉\n"
                    'Claim it now! E.g. "Send 200 MTN airtime to 08012345678" 😏'
                )
        except Exception:
            with suppress(Exception):
                await giveaway_engine.release_tier(tier)
            return "Something went wrong. Try again in a moment."

        unlock_reason = "direct_score" if passed else "consistent_near_miss"
        logger.info(
            "User %s unlocked tier ₦%d (reason=%s, score=%.2f, recent_scores=%s)",
            sender_phone, tier, unlock_reason, score, recent_scores[:3],
        )
        return GiveawayEngine.get_reward_unlock_response(score, display_name)

    if score >= 0.50:
        return GiveawayEngine.get_near_miss_response(score, attempt_count)

    feedback = wish_result.feedback or "Try something more heartfelt!"

    if attempt_count <= 1:
        return (
            f"{feedback}\n"
            f"Send Raqib a proper birthday wish! A prayer, shoutout, anything real 😊"
        )
    elif attempt_count <= 3:
        return (
            f"{feedback}\n"
            f"Attempt #{attempt_count}. You're close! Just wish Raqib happy birthday for real 💪"
        )
    else:
        return (
            f"{feedback}\n"
            f'Tip: try "Happy birthday Raqib!" and add something personal: '
            f"a prayer, memory, or creative spin 🌟"
        )


# ── Purchase Handlers ────────────────────────────────────────────────────────

async def handle_airtime_purchase(
    user_id: int,
    sender_phone: str,
    parsed: ParsedIntent,
    message_id: Optional[str] = None,
    text: str = "",
    reward_tier: Optional[int] = None,
    purchase_context: Optional[dict[str, Any]] = None,
) -> str:
    if not vtu_service or not config_store or not user_store:
        return random.choice(VTU_ERROR_RESPONSES)

    if purchase_context:
        parsed = _apply_airtime_context_hints(parsed, text, purchase_context)

    if parsed.amount is None:
        airtime_options = [
            "\u2022 \u20a650", "\u2022 \u20a6100", "\u2022 \u20a6200",
            "\u2022 \u20a6300", "\u2022 \u20a6500",
            "\u2022 \u20a61,000", "\u2022 \u20a62,000", "\u2022 \u20a65,000",
        ]
        options_list = "\n".join(airtime_options)
        return (
            f"How much airtime? 😏\n\n"
            f"{options_list}\n\n"
            f"Tell me the amount, network, and phone number!"
        )

    amount = parsed.amount

    # Bait-and-roast: check against user's hidden reward tier
    if reward_tier and amount > reward_tier:
        return GiveawayEngine.get_overclaim_roast(amount, reward_tier)

    max_gift = await config_store.get_max_gift_amount()
    if amount > max_gift:
        return GiveawayEngine.get_overclaim_roast(amount, reward_tier or int(max_gift))

    if amount < 50:
        return "Minimum airtime is \u20a650 sha!"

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

    delivery_phone = _resolve_delivery_phone(phone)

    await _save_purchase_context(
        sender_phone,
        {
            "kind": "airtime",
            "amount": float(amount),
            "network": network,
            "phone": phone,
            "delivery_phone": delivery_phone,
            "saved_at": datetime.utcnow().isoformat(),
        },
    )

    reservation = await user_store.reserve_gift_claim(user_id)
    if reservation == "already_claimed":
        return GIFT_ALREADY_CLAIMED
    if reservation == "in_progress":
        return "Hold tight, your airtime is already processing! ⏳"
    if reservation != "reserved":
        return random.choice(VTU_ERROR_RESPONSES)

    try:
        wallet = await vtu_service.get_balance()
        wallet_balance = wallet.get("balance", 0)
        logger.info("VTPass wallet: ₦%.2f (need ₦%.2f) for user %s", wallet_balance, amount, sender_phone)
        if wallet_balance < amount:
            with suppress(Exception):
                await user_store.release_gift_claim(user_id)
            return BUDGET_EXHAUSTED
    except Exception:
        logger.exception("VTPass balance check failed for user %s", sender_phone)
        with suppress(Exception):
            await user_store.release_gift_claim(user_id)
        return random.choice(VTU_ERROR_RESPONSES)

    try:
        payload_signature = {
            "sender_phone": sender_phone,
            "target_phone": delivery_phone,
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
                    mobile_number=delivery_phone, amount=amount, network=network,
                ),
            )
        else:
            result = await vtu_service.purchase_airtime(
                mobile_number=delivery_phone, amount=amount, network=network,
            )

        from_cache = bool(result.get("_from_idempotency_cache"))

        if from_cache:
            with suppress(Exception):
                await user_store.finalize_gift_claim(user_id)
            return (
                f"This airtime was already sent! ✅\n"
                f"\u20a6{amount:,.0f} {network.upper()} to {delivery_phone}"
            )

        with suppress(Exception):
            await config_store.increment_spent(amount)
        with suppress(Exception):
            await user_store.finalize_gift_claim(user_id)

        return (
            f"\u20a6{amount:,.0f} {network.upper()} airtime sent to {delivery_phone}! 🎉\n\n"
            f"Enjoy! It's Raqib's birthday treat 🎂 Tell your friends to come get theirs too!"
        )

    except DuplicateInProgressError:
        with suppress(Exception):
            await user_store.release_gift_claim(user_id)
        return "Hold tight, your airtime is already processing! ⏳"
    except VTUAPIException as exc:
        logger.warning("Airtime VTU error: %s", exc)
        with suppress(Exception):
            await user_store.release_gift_claim(user_id)
        return random.choice(VTU_ERROR_RESPONSES)
    except Exception:
        logger.exception("Unexpected airtime execution error")
        with suppress(Exception):
            await user_store.release_gift_claim(user_id)
        return random.choice(VTU_ERROR_RESPONSES)


async def handle_data_purchase(
    user_id: int,
    sender_phone: str,
    parsed: ParsedIntent,
    message_id: Optional[str] = None,
    text: str = "",
    reward_tier: Optional[int] = None,
    purchase_context: Optional[dict[str, Any]] = None,
) -> str:
    if not vtu_service or not plans_cache or not config_store or not user_store:
        return random.choice(VTU_ERROR_RESPONSES)

    if purchase_context:
        parsed = _apply_data_context_hints(parsed, text, purchase_context)

    _bare = text.strip().lower()
    _bare_networks = {"mtn", "glo", "airtel", "9mobile", "etisalat", "9mob"}
    if _bare in _bare_networks:
        parsed.data_size_mb = None

    if parsed.data_size_mb is None:
        inferred_size_mb = _extract_data_size_hint_mb(text)
        if inferred_size_mb is not None:
            parsed.data_size_mb = inferred_size_mb

    if parsed.data_size_mb is None:
        network = parsed.network or (
            plans_cache.detect_network_from_phone(
                normalize_phone_number(parsed.phone or sender_phone)
            )
            if (parsed.phone or sender_phone)
            else None
        )
        if network and plans_cache and config_store:
            try:
                plans = await plans_cache.get_all_plans(network=network)
                display_plans = _get_displayable_data_plans(plans, limit=12)
                if display_plans:
                    plan_lines = []
                    for p in display_plans:
                        validity = f" ({p.validity_days}d)" if p.validity_days else ""
                        plan_lines.append(
                            f"\u2022 {p.data_amount_display} \u2014 \u20a6{p.amount:,.0f}{validity}"
                        )
                    plans_list = "\n".join(plan_lines)
                    return (
                        f"Here are {network.upper()} data plans:\n\n"
                        f"{plans_list}\n\n"
                        f"Tell me which size! 😏"
                    )
            except Exception:
                pass
        return (
            "Which network do you want data for?\n\n"
            "\u2022 *MTN*\n\u2022 *Glo*\n\u2022 *Airtel*\n\u2022 *9mobile*"
        )

    target_mb = parsed.data_size_mb

    phone = parsed.phone or sender_phone
    phone = normalize_phone_number(phone)
    if not validate_phone_number(phone):
        return MISSING_PHONE.format(
            amount="", network=parsed.network or "MTN", data=f"{target_mb}MB"
        )
    delivery_phone = _resolve_delivery_phone(phone)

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

    requested_amount = _extract_data_request_amount_hint(text, parsed.amount)
    requested_validity_days = _extract_data_request_validity_hint_days(text)

    selected = select_best_plan(
        plans,
        target_mb,
        requested_amount=requested_amount,
        requested_validity_days=requested_validity_days,
    )
    if not selected:
        return f"No data plan available for {network.upper()} right now. Try again."

    logger.info(
        "Data plan match for %s: target_mb=%s amount_hint=%s validity_hint_days=%s -> %s @ ₦%.0f (%sd)",
        sender_phone,
        target_mb,
        requested_amount,
        requested_validity_days,
        selected.data_amount_display,
        selected.amount,
        selected.validity_days,
    )

    affordable_plans: list[DataPlan] = []
    if reward_tier:
        affordable_plans = _get_displayable_data_plans(
            [plan for plan in plans if plan.amount <= reward_tier],
            limit=5,
        )

    # Bait-and-roast: check plan cost against user's hidden reward tier
    if reward_tier and selected.amount > reward_tier:
        roast = GiveawayEngine.get_overclaim_roast(
            selected.amount,
            reward_tier,
            requested_item=f"{selected.data_amount_display} for ₦{selected.amount:,.0f}",
        )
        if affordable_plans:
            plan_lines = "\n".join(
                f"• {plan.data_amount_display}: ₦{plan.amount:,.0f} ({plan.validity_days}d)"
                for plan in affordable_plans
            )
            return (
                f"{roast}\n\n"
                f"Data plans within your ₦{reward_tier:,} tier on {network.upper()}:\n"
                f"{plan_lines}"
            )
        return (
            f"{roast}\n\n"
            f"No {network.upper()} data plan currently fits ₦{reward_tier:,}.\n"
            "Take airtime instead and enjoy am 😎"
        )

    max_gift = await config_store.get_max_gift_amount()
    if selected.amount > max_gift:
        return GiveawayEngine.get_overclaim_roast(
            selected.amount,
            reward_tier or int(max_gift),
            requested_item=f"{selected.data_amount_display} for ₦{selected.amount:,.0f}",
        )

    await _save_purchase_context(
        sender_phone,
        {
            "kind": "data",
            "network": network,
            "data_size_mb": selected.data_amount_mb,
            "plan_code": selected.plan_code,
            "network_identifier": selected.network_identifier,
            "amount": float(selected.amount),
            "phone": phone,
            "delivery_phone": delivery_phone,
            "saved_at": datetime.utcnow().isoformat(),
        },
    )

    reservation = await user_store.reserve_gift_claim(user_id)
    if reservation == "already_claimed":
        return GIFT_ALREADY_CLAIMED
    if reservation == "in_progress":
        return "Hold tight, your data is already processing! ⏳"
    if reservation != "reserved":
        return random.choice(VTU_ERROR_RESPONSES)

    try:
        wallet = await vtu_service.get_balance()
        wallet_balance = wallet.get("balance", 0)
        logger.info("VTPass wallet: ₦%.2f (need ₦%.2f) for user %s", wallet_balance, selected.amount, sender_phone)
        if wallet_balance < selected.amount:
            with suppress(Exception):
                await user_store.release_gift_claim(user_id)
            return BUDGET_EXHAUSTED
    except Exception:
        logger.exception("VTPass balance check failed for user %s", sender_phone)
        with suppress(Exception):
            await user_store.release_gift_claim(user_id)
        return random.choice(VTU_ERROR_RESPONSES)

    try:
        payload_signature = {
            "sender_phone": sender_phone,
            "target_phone": delivery_phone,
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
                    mobile_number=delivery_phone,
                    plan_code=selected.plan_code,
                    network_identifier=selected.network_identifier,
                ),
            )
        else:
            result = await vtu_service.purchase_data(
                mobile_number=delivery_phone,
                plan_code=selected.plan_code,
                network_identifier=selected.network_identifier,
            )

        from_cache = bool(result.get("_from_idempotency_cache"))

        if from_cache:
            with suppress(Exception):
                await user_store.finalize_gift_claim(user_id)
            return (
                f"This data was already sent! ✅\n"
                f"{selected.label} {network.upper()} to {delivery_phone}"
            )

        with suppress(Exception):
            await config_store.increment_spent(selected.amount)
        with suppress(Exception):
            await user_store.finalize_gift_claim(user_id)

        return (
            f"{selected.label} {network.upper()} data sent to {delivery_phone}! 🎉\n\n"
            f"Enjoy! It's Raqib's birthday treat 🎂 Tell your friends to come get theirs too!"
        )

    except DuplicateInProgressError:
        with suppress(Exception):
            await user_store.release_gift_claim(user_id)
        return "Hold tight, your data is already processing! ⏳"
    except VTUAPIException as exc:
        logger.warning("Data VTU error: %s", exc)
        with suppress(Exception):
            await user_store.release_gift_claim(user_id)
        return random.choice(VTU_ERROR_RESPONSES)
    except Exception:
        logger.exception("Unexpected data execution error")
        with suppress(Exception):
            await user_store.release_gift_claim(user_id)
        return random.choice(VTU_ERROR_RESPONSES)


async def handle_balance_check() -> str:
    if not vtu_service:
        return "Balance check unavailable right now."
    try:
        info = await vtu_service.get_balance()
        balance = info.get("balance", 0)
        return f"DashBot Giveaway Balance: \u20a6{balance:,.2f} 💰"
    except Exception:
        logger.exception("Balance check failed")
        return "Couldn't check balance right now. Try again shortly."


def _extract_data_size_hint_mb(text: str) -> Optional[int]:
    lowered = text.lower()
    match = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s*(gb|gig|g|mb)\b", lowered)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    if unit in {"gb", "gig", "g"}:
        return int(value * 1024)
    return int(value)


def _extract_data_request_amount_hint(text: str, parsed_amount: Optional[float]) -> Optional[float]:
    lowered = text.lower()
    unit_suffix_pattern = r"\s*(?:gb|gig|g|mb|kb|tb|d|day|days|wk|week|weeks|mo|month|months)\b"

    def has_unit_suffix(start_index: int) -> bool:
        suffix = lowered[start_index: start_index + 12]
        return bool(re.match(unit_suffix_pattern, suffix))

    for match in re.finditer(r"(?<!\d)(\d+(?:\.\d+)?)\s*k\b", lowered):
        amount = float(match.group(1)) * 1000
        if 50 <= amount <= 50000:
            return amount

    explicit_patterns = [
        r"(?:₦|ngn)\s*([0-9][0-9,]*(?:\.\d+)?)",
        r"\bnaira\s*([0-9][0-9,]*(?:\.\d+)?)",
        r"([0-9][0-9,]*(?:\.\d+)?)\s*(?:naira|ngn)\b",
        r"\b(?:for|at)\s*([0-9][0-9,]*(?:\.\d+)?)\b",
    ]
    for pattern in explicit_patterns:
        match = re.search(pattern, lowered)
        if not match:
            continue
        if has_unit_suffix(match.end(1)):
            continue
        amount = float(match.group(1).replace(",", ""))
        if 50 <= amount <= 50000:
            return amount

    for match in re.finditer(r"(?<!\d)([0-9][0-9,]*(?:\.\d+)?)(?!\d)", lowered):
        amount = float(match.group(1).replace(",", ""))
        if not (50 <= amount <= 50000):
            continue
        if has_unit_suffix(match.end()):
            continue
        return amount

    if parsed_amount is not None and 50 <= parsed_amount <= 50000:
        return float(parsed_amount)
    return None


def _extract_data_request_validity_hint_days(text: str) -> Optional[int]:
    lowered = text.lower()

    if "monthly" in lowered:
        return 30
    if "weekly" in lowered:
        return 7
    if "daily" in lowered:
        return 1

    day_match = re.search(r"(?<!\d)(\d{1,3})\s*(?:d|day|days)\b", lowered)
    if day_match:
        return int(day_match.group(1))

    week_match = re.search(r"(?<!\d)(\d{1,2})\s*(?:w|wk|week|weeks)\b", lowered)
    if week_match:
        return int(week_match.group(1)) * 7

    month_match = re.search(r"(?<!\d)(\d{1,2})\s*(?:mo|month|months)\b", lowered)
    if month_match:
        return int(month_match.group(1)) * 30

    return None


def select_best_plan(
    plans: list[DataPlan],
    target_mb: int,
    requested_amount: Optional[float] = None,
    requested_validity_days: Optional[int] = None,
) -> Optional[DataPlan]:
    candidates = [p for p in plans if p.data_amount_mb > 0]
    if not candidates:
        return None

    if requested_amount is not None:
        requested_amount = float(requested_amount)

    if requested_validity_days is not None:
        requested_validity_days = int(requested_validity_days)

    candidates.sort(
        key=lambda p: (
            p.data_amount_mb != target_mb,
            p.data_amount_mb < target_mb,
            abs(p.data_amount_mb - target_mb),
            abs(p.amount - requested_amount) if requested_amount is not None else 0,
            abs(p.validity_days - requested_validity_days) if requested_validity_days is not None else 0,
            p.amount,
        )
    )
    return candidates[0]


def _get_displayable_data_plans(plans: list[DataPlan], limit: int) -> list[DataPlan]:
    cheapest_by_size: dict[tuple[int, int], DataPlan] = {}
    for plan in plans:
        key = (plan.data_amount_mb, plan.validity_days)
        existing = cheapest_by_size.get(key)
        if existing is None or plan.amount < existing.amount:
            cheapest_by_size[key] = plan

    ordered = sorted(
        cheapest_by_size.values(),
        key=lambda plan: (plan.amount, plan.data_amount_mb),
    )
    return ordered[:limit]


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
