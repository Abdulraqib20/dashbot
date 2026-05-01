from __future__ import annotations

import asyncio
import hmac
import hashlib
import json
import logging
import os
import random
import re
import uuid
from contextlib import suppress
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Any

import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from src.services.db import Database
from src.services.giveaway_config_store import GiveawayConfigStore
from src.services.giveaway_engine import GiveawayEngine
from src.services.intent_classifier import IntentClassifier, ParsedIntent
from src.services.message_store import MessageStore
from src.services.user_store import UserStore
from src.services.wish_store import TributeStore  # was WishStore
from src.services.vtpass_vtu_service import (
    VTUAPIException,
    VTPassVTUService,
    normalize_phone_number,
    validate_phone_number,
)
from src.services.transaction_guard import DuplicateInProgressError, TransactionGuard
from src.services.transaction_store import TransactionStore
from src.services.vtu_plans_cache import DataPlan, VTUPlansCache
from src.services.win_card import render_win_card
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
    version="3.1.0",
    description="WhatsApp bot for raffle-based airtime and data giveaways",
)

# CORS — allow the Vercel-hosted spin wheel frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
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
wish_store: Optional[TributeStore] = None
config_store: Optional[GiveawayConfigStore] = None
giveaway_engine: Optional[GiveawayEngine] = None
message_store: Optional[MessageStore] = None

_startup_lock = asyncio.Lock()
_initialized = False


# ── Personality & Response Templates ─────────────────────────────────────────
# v3.1: short, punchy, street-smart. No walls of text. No em dashes.
# Think: that one friend who talks fast and keeps it real.

GREETING_NEW_USER = (
    "You came for giveaway? I respect the hustle. 😂🙌\n\n"
    "I'm DashBot. I run a raffle wheel draw for airtime and data.\n\n"
    "To unlock the wheel, send one funny, honest, or dramatic reason "
    "why you need airtime or data today."
)

MONEY_REQUEST_SETUP_RESPONSES = [
    (
        "Ohooo you wan collect money? 👀\n\n"
        "No problem. Send the *amount*, *bank name*, *account number* and *account name* make I check am 😌"
    ),
    (
        "Money abi? Say less 😏\n\n"
        "Drop your *amount*, *bank*, *account number* and *account name* first."
    ),
]

MONEY_REQUEST_DETAIL_NUDGE = (
    "You never complete am 😏\n\n"
    "Send *amount*, *bank name*, *account number* and *account name*."
)

MONEY_REQUEST_ROAST_RESPONSES = [
    (
        "Catch! You sef drop account details 😭\n\n"
        "I be GehGeh student, I no dey send money.\n\n"
        "I fit reason you airtime and data sha. Drop one solid reason first 😌"
    ),
]

MONEY_REQUEST_ROAST_QUALIFIED_RESPONSES = [
    (
        "Lmaoo, you sef send account details 😂\n\n"
        "I be GehGeh student, I no dey send money.\n\n"
        "Your spin reward is already unlocked sha. Airtime or data? Pick one 😏"
    ),
]

MONEY_REQUEST_BANTER_RECOVERY = [
    (
        "😂 Na small cruise I dey catch.\n\n"
        "No vex. DashBot no dey send money, na airtime and data only.\n\n"
        "Drop one funny or honest reason make I reason your airtime or data 😌"
    ),
    (
        "You know say I whine you small 😂\n\n"
        "I be GehGeh student, I no dey send money.\n\n"
        "Send one solid airtime/data reason make we continue properly 🔥"
    ),
]

MONEY_REQUEST_BANTER_RECOVERY_QUALIFIED = [
    (
        "😂 No vex sey I use you catch cruise.\n\n"
        "But your airtime/data reward is real sha.\n\n"
        "Pick airtime or data and tell me the network and phone number."
    ),
    (
        "You caught me 😂 No money here.\n\n"
        "But you already unlocked airtime/data. Pick one, drop the network and number, and we sort am."
    ),
]

MONEY_REQUEST_COMPLAINT_RECOVERY = [
    (
        "😂 Relax, no court case abeg.\n\n"
        "Na small cruise I dey catch. DashBot no dey send money, only airtime and data.\n\n"
        "Drop one funny or honest reason make we move like serious people 😌"
    ),
    (
        "No call police for me abeg 😂\n\n"
        "I only whine you small. No money here, na airtime and data full ground.\n\n"
        "Send one solid airtime/data reason make I sort your reward 🔥"
    ),
]

MONEY_REQUEST_COMPLAINT_RECOVERY_QUALIFIED = [
    (
        "😂 Relax, no court case abeg.\n\n"
        "Money na cruise, but your airtime/data reward is unlocked.\n\n"
        "Pick airtime or data and send the network and phone number make I process am."
    ),
    (
        "No vex 😂 I only whine you small.\n\n"
        "Your real reward is airtime/data. Pick one and tell me network and number."
    ),
]

MONEY_REQUEST_APOLOGY_RECOVERY = [
    (
        "My bad boss 🙏 I'm sorry I called you a clown, that one no land well.\n\n"
        "Na small cruise I dey catch, no disrespect at all.\n\n"
        "Drop one funny or honest reason you need airtime or data and the wheel will open."
    ),
]

MONEY_REQUEST_APOLOGY_RECOVERY_QUALIFIED = [
    (
        "My bad boss 🙏 I'm sorry, I shouldn't have called you a clown, na cruise gone wrong.\n\n"
        "Your *\u20a6{tier:,}* reward is real and waiting.\n\n"
        "Pick airtime or data and tell me the network and phone number so I can run it."
    ),
]

GREETING_QUALIFIED = (
    "Yoo you're back! 🛸\n\n"
    "You've unlocked a DashBot raffle reward!\n\n"
    "Pick airtime or data and tell me the network and phone number 😏"
)

HELP_TEXT = (
    "To enter the raffle, send one playful reason why you need airtime/data.\n\n"
    "Make it funny, honest, dramatic, or hilariously real. If the pitch lands, "
    "the wheel opens."
)

TRIBUTE_PROMPT_FOR_UNQUALIFIED = (
    "You wan reach the wheel without pitching? Wild 😂\n\n"
    "Send one funny, honest, or dramatic reason why you need airtime/data today."
)

TRIBUTE_HOWTO_RESPONSE = (
    "Right here in this WhatsApp chat 📱\n\n"
    "Just send one funny, honest, or dramatic reason why you need airtime/data.\n\n"
    "If the pitch has small personality, the raffle wheel opens 🎁"
)

READY_TO_START_RESPONSE = (
    "Let's go! 🔥\n\n"
    "Drop your reason now. Funny, honest, dramatic, or hilariously real.\n\n"
    "Why do you need airtime/data today?"
)

TRIBUTE_HOWTO_QUALIFIED_RESPONSE = (
    "You already passed the entry stage boss 😎\n\n"
    "Your reward is unlocked. Pick airtime or data and tell me the network and phone number."
)

LEGIT_REASSURANCE_RESPONSE = (
    "Yes boss, real airtime and data 💯\n\n"
    "Same VTU plug your data vendor uses. Once you unlock, I send straight to "
    "the number you give me.\n\n"
    "First step is to send one funny, honest, or dramatic reason though."
)

LEGIT_REASSURANCE_QUALIFIED_RESPONSE = (
    "Yes boss, real airtime and data 💯\n\n"
    "You already unlocked. Pick airtime or data and tell me the network "
    "and phone number, and I run it now."
)

MONEY_GATE_BEFORE_UNLOCK = (
    "Why body dey pepper you? You go calm down 🌚\n\n"
    "First drop one funny, honest, or dramatic reason. If it lands, the wheel opens.\n\n"
    "Then we fit talk airtime or data 💰"
)

AMBIGUOUS_PRODUCT_PROMPT = (
    "Airtime or data? Pick one 😏\n\n"
    "Tell me which one, then the network and phone number."
)

PRODUCT_CLARIFICATION_RECOVERY = (
    "My bad boss 🙏 You're right, I jumped ahead.\n\n"
    "Airtime or data? Tell me which, and I'll run it with the amount and "
    "network you sent."
)

THANKS_AFTER_CLAIM_RESPONSES = [
    "You're welcome boss 🙌\n\nEnjoy am, DashBot no dey disappoint. Raqib build am well 🎉",
    "No wahala 😎 Na you sef try.\n\nEnjoy your raffle win! 🎊",
]

GIVEAWAY_PAUSED = (
    "Raffle is on a quick break rn ⏸️\n"
    "Check back soon!"
)

GIFT_ALREADY_CLAIMED = (
    "You dey go naaaaaaa\n\n"
    "Na small thing dey vex me abi you never spin? 😏\n\n"
    "One person, one spin. Rest abeg."
)

BUDGET_EXHAUSTED = (
    "Ahh, vault don empty 😭\n"
    "Money don burn finish.\n"
    "Raffle don finish."
)

CONFUSED_RESPONSE = (
    "I no understand that one o 🤔\n"
    "Type *help* to see how the raffle wheel works!"
)

MISSING_PHONE = (
    "What's the number to send to?\n\n"
)

MISSING_NETWORK = (
    "Which network? *MTN*, *Glo*, *Airtel*, or *9mobile*?\n\n"
    "Just add the network to your request."
)

MISSING_AMOUNT = (
    "How much airtime do you need?\n"
)

MISSING_DATA_SIZE = (
    "Be specific abeg 😌\n"
    "How much data?\n"
    "Tell me the size and network"
)

NON_TEXT_MESSAGE = (
    "Hey, I only read text for now!\n"
)

# Fun error messages (randomly picked when VTU fails)
VTU_ERROR_RESPONSES = [
    "My server dey get issue 😩\nRun am again in a minute abeg.",
    # "Omo the network wahala'd us 😑\nTry again shortly, we go sort am!",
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
            redis_client = None
            # In production Redis is not optional: the spin-wheel CTA, idempotency
            # locks, and the active-token map all require it. Silently degrading
            # to the no-CTA fallback is what hid this issue for a full prod day,
            # so refuse to start instead of booting in a broken state.
            if WhatsAppConfig.is_production():
                logger.error(
                    "Redis unreachable in production at %s: %s — refusing to start "
                    "(spin-wheel CTA, idempotency locks, and token store all require Redis)",
                    WhatsAppConfig.REDIS_URL, exc,
                )
                raise RuntimeError(
                    f"Redis is required in production but is unreachable at "
                    f"{WhatsAppConfig.REDIS_URL}: {exc}"
                ) from exc
            logger.warning(
                "Redis unavailable at %s, continuing without (spin-wheel CTA "
                "will fall back to text-only): %s",
                WhatsAppConfig.REDIS_URL, exc,
            )

        # Database + stores
        db = Database()
        await db.init()
        transaction_store = TransactionStore(db)
        user_store = UserStore(db)
        wish_store = TributeStore(db)  # variable name stays for compat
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

        # Sanity-check giveaway inventory shape vs budget. Non-fatal —
        # logs WARNING/ERROR if mis-shaped so ops sees it on boot.
        with suppress(Exception):
            await giveaway_engine.audit_budget_vs_inventory()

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
            "spin_pitch_scoring",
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


# ── Spin Wheel API ───────────────────────────────────────────────────────────

SPIN_TOKEN_TTL = 1800  # 30 minutes
SPIN_RATE_LIMIT_TTL = 60
SPIN_RATE_LIMIT_MAX_ATTEMPTS = 20
SPIN_PAGE_PATH = Path(__file__).resolve().parent / "static" / "spin.html"

# Delay (seconds) before the post-spin celebration text lands in WhatsApp.
# Must be at least as long as the wheel animation in whatsapp/static/spin.html
# (5.5s transition + ~0.2s reveal) so the message arrives AFTER the win is
# revealed, not while the wheel is still spinning.
SPIN_REVEAL_DELAY_SECONDS = 6.0

# Mirror of segment layout in whatsapp/static/spin.html. Keeping this
# server-side means the backend picks the exact segment to land on, so the
# animation always agrees with the authoritative tier.
_SPIN_SEGMENTS: list[int] = [50, 100, 300, 50, 200, 500, 100, 50, 300, 200, 1000]


def _pick_segment_index(tier: int) -> Optional[int]:
    """Pick a random wheel segment index whose amount equals ``tier``."""
    matches = [i for i, amt in enumerate(_SPIN_SEGMENTS) if amt == tier]
    if not matches:
        return None
    return random.choice(matches)


async def _send_delayed_celebration(
    wa_phone: str,
    tier: int,
    display_name: Optional[str],
) -> None:
    """Sleep, then send the post-spin celebration text.

    Scheduled via ``asyncio.create_task`` so the spin endpoint returns
    immediately while the message lands ~6s later, after the wheel
    animation finishes on the user's phone.
    """
    try:
        await asyncio.sleep(SPIN_REVEAL_DELAY_SECONDS)
        client = whatsapp_client
        if client is None:
            return
        await client.send_text_message(
            wa_phone,
            GiveawayEngine.get_post_spin_celebration(
                tier_amount=tier, display_name=display_name,
            ),
        )
    except Exception:
        logger.exception(
            "Delayed spin celebration failed for %s (tier=%d)", wa_phone, tier,
        )


def _load_spin_token(raw: Any) -> Optional[dict[str, Any]]:
    """Parse a Redis spin token payload, tolerating bytes and bad JSON."""
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="replace")
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("Discarding malformed spin token payload")
        return None
    return data if isinstance(data, dict) else None


async def _replace_active_spin_token(
    wa_phone: str,
    token: str,
    token_data: str,
) -> None:
    """Keep only one live spin URL per WhatsApp user."""
    if not redis_client:
        return

    active_key = f"spin_active:{wa_phone}"
    previous = await redis_client.get(active_key)
    if isinstance(previous, bytes):
        previous = previous.decode("utf-8", errors="ignore")

    if previous and previous != token:
        with suppress(Exception):
            await redis_client.delete(f"spin:{previous}")

    await redis_client.set(f"spin:{token}", token_data, ex=SPIN_TOKEN_TTL)
    await redis_client.set(active_key, token, ex=SPIN_TOKEN_TTL)


async def _clear_active_spin_token(wa_phone: str, token: Optional[str] = None) -> None:
    if not redis_client:
        return

    active_key = f"spin_active:{wa_phone}"
    active = await redis_client.get(active_key)
    if isinstance(active, bytes):
        active = active.decode("utf-8", errors="ignore")

    if token is None or active == token:
        await redis_client.delete(active_key)


async def _spin_rate_limited(token: str) -> bool:
    """Basic Redis-backed throttle for repeated spin POST attempts."""
    if not redis_client:
        return False

    key = f"spin_rate:{token}"
    raw = await redis_client.get(key)
    try:
        count = int(raw.decode("utf-8") if isinstance(raw, bytes) else raw or 0)
    except (TypeError, ValueError):
        count = 0

    if count >= SPIN_RATE_LIMIT_MAX_ATTEMPTS:
        return True

    await redis_client.set(key, str(count + 1), ex=SPIN_RATE_LIMIT_TTL)
    return False


@app.get("/spin/{token}")
async def spin_page(token: str):
    """Serve the spinning wheel HTML page for a given token.

    The page itself is static; it parses the token from the URL path and
    calls the spin status/spin endpoints to drive the animation.
    """
    if not SPIN_PAGE_PATH.exists():
        raise HTTPException(status_code=500, detail="Spin page missing")
    return FileResponse(SPIN_PAGE_PATH, media_type="text/html")


@app.get("/api/spin/{token}/status")
async def spin_status(token: str):
    """Validate a spin token and return its state."""
    if not redis_client or not user_store:
        raise HTTPException(status_code=503, detail="Service unavailable")

    raw = await redis_client.get(f"spin:{token}")
    data = _load_spin_token(raw)

    bot_number = WhatsAppConfig.DASHBOT_WHATSAPP_NUMBER

    if data is None:
        # Token missing/expired — without a payload we cannot map to a user,
        # so we report it as invalid. A successful spin returns its tier
        # inline, so the client doesn't need this branch to render the win.
        return JSONResponse({
            "valid": False,
            "already_spun": False,
            "bot_number": bot_number,
        })

    wa_phone = data.get("wa_phone", "")
    user = await user_store.get_by_phone(wa_phone) if wa_phone else None

    if user and user.get("reward_tier"):
        return JSONResponse({
            "valid": False,
            "already_spun": True,
            "tier": user["reward_tier"],
            "bot_number": bot_number,
        })

    return JSONResponse({
        "valid": True,
        "already_spun": False,
        "bot_number": bot_number,
    })


@app.post("/api/spin/{token}")
async def spin_wheel(token: str):
    """Process a spin — assign a tier and return the result."""
    if not redis_client or not user_store or not giveaway_engine:
        raise HTTPException(status_code=503, detail="Service unavailable")

    if await _spin_rate_limited(token):
        raise HTTPException(status_code=429, detail="Too many spin attempts")

    raw = await redis_client.get(f"spin:{token}")
    data = _load_spin_token(raw)
    if data is None:
        raise HTTPException(status_code=404, detail="Token expired or invalid")

    wa_phone = data.get("wa_phone")
    user_id = data.get("user_id")
    if not wa_phone or user_id is None:
        # Corrupt payload — drop the key so the user can request a fresh one.
        with suppress(Exception):
            await redis_client.delete(f"spin:{token}")
        raise HTTPException(status_code=400, detail="Invalid spin token")

    try:
        score = float(data.get("score", 0.85))
    except (TypeError, ValueError):
        score = 0.85

    user = await user_store.get_by_phone(wa_phone)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if user.get("gift_claimed"):
        with suppress(Exception):
            await redis_client.delete(f"spin:{token}")
            await _clear_active_spin_token(wa_phone, token)
        raise HTTPException(status_code=409, detail="Gift already claimed")

    if user.get("reward_tier"):
        existing_tier = user["reward_tier"]
        with suppress(Exception):
            await redis_client.delete(f"spin:{token}")
            await _clear_active_spin_token(wa_phone, token)
        return JSONResponse(
            status_code=409,
            content={
                "detail": "Already spun",
                "tier": existing_tier,
                "segment_index": _pick_segment_index(existing_tier),
                "bot_number": WhatsAppConfig.DASHBOT_WHATSAPP_NUMBER,
            },
        )

    if not user.get("is_qualified"):
        raise HTTPException(status_code=403, detail="Not qualified")

    try:
        tier = await giveaway_engine.assign_tier_to_user(user_id, score)
    except RuntimeError:
        logger.exception("Tier assignment failed for %s (spin API)", wa_phone)
        raise HTTPException(status_code=500, detail="Spin failed, try again")

    if tier is None:
        raise HTTPException(status_code=410, detail="All rewards claimed")

    # Consume the token only after the tier is committed to the user.
    with suppress(Exception):
        await redis_client.delete(f"spin:{token}")
        await _clear_active_spin_token(wa_phone, token)

    logger.info(
        "User %s spun the web wheel and won ₦%d (token=%s)",
        wa_phone, tier, token,
    )

    # Schedule the celebration message to land AFTER the wheel finishes
    # animating in the browser. Without the delay, the WhatsApp text
    # arrives while the user is still watching the wheel spin.
    if whatsapp_client:
        asyncio.create_task(
            _send_delayed_celebration(
                wa_phone=wa_phone,
                tier=tier,
                display_name=user.get("display_name"),
            )
        )

    return JSONResponse({
        "tier": tier,
        "segment_index": _pick_segment_index(tier),
        "bot_number": WhatsAppConfig.DASHBOT_WHATSAPP_NUMBER,
    })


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

    if message_id and redis_client:
        try:
            is_new = await redis_client.set(
                f"whatsapp:seen_message:{message_id}",
                "1",
                ex=24 * 60 * 60,
                nx=True,
            )
            if not is_new:
                logger.info("Skipping duplicate WhatsApp message_id=%s from %s", message_id, wa_phone)
                return
        except Exception:
            logger.debug("Message dedupe check failed for %s (continuing)", message_id, exc_info=True)

    if message_id:
        # Meta ties typing indicators to the inbound message ID and marks it as read.
        with suppress(Exception):
            await whatsapp_client.send_typing_indicator(message_id)

    # Resolve conversation session for persistent tracking
    session = None
    if message_store:
        with suppress(Exception):
            session = await message_store.get_or_create_session(wa_phone)

    # ── WhatsApp Flow (nfm_reply) handler ──
    if message_type == "interactive":
        interactive_data = message.get("interactive", {})
        interactive_type = interactive_data.get("type", "")

        if interactive_type == "nfm_reply":
            logger.info("🎰 Flow reply from %s", wa_phone)
            await _handle_flow_response(wa_phone, interactive_data, message_id)
            if session and message_store:
                with suppress(Exception):
                    await message_store.record_inbound(
                        session_id=session["id"], wa_phone=wa_phone,
                        content="[Flow completed]", wa_message_id=message_id,
                        message_type="interactive",
                    )
            return

    # Emoji reactions on bot messages aren't a request — log/record but
    # don't fire the "I only read text" fallback.
    if message_type == "reaction":
        reaction_emoji = str((message.get("reaction") or {}).get("emoji", "")).strip()
        logger.info("✉️  USER [%s]: <reaction %s>", wa_phone, reaction_emoji or "?")
        if session and message_store:
            with suppress(Exception):
                await message_store.record_inbound(
                    session_id=session["id"], wa_phone=wa_phone,
                    content=reaction_emoji, wa_message_id=message_id,
                    message_type="reaction",
                )
        return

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

    # Empty response means the handler already sent its own reply
    # (e.g. a Flow message). Don't send a blank text.
    if response:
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
        if response:
            with suppress(Exception):
                await message_store.record_outbound(
                    session_id=session["id"], wa_phone=wa_phone,
                    content=response[:4000], user_id=user_id,
                )

    # Save this exchange for context on next message
    if response:
        await _save_convo_context(wa_phone, text, response[:200])


# ── WhatsApp Flow Helpers ────────────────────────────────────────────────────

def _generate_flow_token(wa_phone: str, prefix: str = "spin") -> str:
    """Generate a unique flow token for tracking."""
    phone_last4 = wa_phone[-4:]
    uid = uuid.uuid4().hex[:8]
    return f"{prefix}_{phone_last4}_{uid}"


async def _handle_flow_response(
    wa_phone: str,
    interactive_data: dict,
    message_id: Optional[str] = None,
) -> None:
    """Handle a completed Flow response (nfm_reply).

    When the user taps "SPIN THE WHEEL!" inside the Flow, WhatsApp sends
    the result here. We validate the action, assign a tier, and send the
    celebration message back.
    """
    nfm_reply = interactive_data.get("nfm_reply", {})
    response_json_str = nfm_reply.get("response_json", "{}")
    flow_token = nfm_reply.get("flow_token", "")

    try:
        response_data = json.loads(response_json_str)
    except json.JSONDecodeError:
        logger.warning("Invalid flow response JSON from %s", wa_phone)
        if whatsapp_client:
            await whatsapp_client.send_text_message(
                wa_phone, "Something went wrong with the wheel. Try again!"
            )
        return

    # Only handle spin actions with valid spin tokens
    action = response_data.get("action", "")
    if action != "spin" or not flow_token.startswith("spin_"):
        logger.info("Ignoring non-spin flow response from %s (action=%s)", wa_phone, action)
        return

    if not user_store or not giveaway_engine or not config_store or not whatsapp_client:
        return

    # Get user and check state
    user = await user_store.get_or_create(wa_phone)
    user_id = user["id"]

    # Already claimed their gift entirely?
    if user.get("gift_claimed"):
        await whatsapp_client.send_text_message(wa_phone, GIFT_ALREADY_CLAIMED)
        return

    # Must be qualified to spin (pitch score ≥ threshold or consistent near-miss)
    if not user.get("is_qualified"):
        await whatsapp_client.send_text_message(
            wa_phone,
            "Send one funny, honest, or dramatic airtime/data reason first 🎰"
        )
        return

    # Already has a reward tier — don't allow re-spin
    if user.get("reward_tier"):
        await whatsapp_client.send_text_message(
            wa_phone,
            "You already spun the wheel! 🎰\n"
            f"Your reward is ₦{user['reward_tier']:,}. Airtime or data?"
        )
        return

    # ASSIGN THE TIER — this is where the actual raffle happens
    try:
        tier = await giveaway_engine.assign_tier_to_user(user_id)
    except RuntimeError:
        logger.exception("Tier assignment failed for user %s (spin)", wa_phone)
        await whatsapp_client.send_text_message(
            wa_phone, "Something went wrong with the wheel. Try again!"
        )
        return

    if tier is None:
        await whatsapp_client.send_text_message(
            wa_phone, GiveawayEngine.get_all_tiers_gone_response()
        )
        return

    logger.info(
        "User %s spun the wheel and won ₦%d (flow_token=%s)",
        wa_phone, tier, flow_token,
    )

    await whatsapp_client.send_text_message(
        wa_phone,
        GiveawayEngine.get_post_spin_celebration(
            tier_amount=tier,
            display_name=user.get("display_name"),
        ),
    )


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
    "Lol we don't do that here 😏\n"
    "Drop one funny airtime/data reason and grab your shot.",
    "That one pass my level fam 😂\n"
    "I just run the DashBot raffle wheel. Give me one solid reason you need airtime/data to start!",
]

BANTER_RECOVERY_RESPONSES = [
    "No catch feelings, na cruise ejeh 😭\n\n"
    "No vex. Your unlocked cap na *\u20a6{tier:,}*.\n\n"
    "Pick airtime or data and send number make I run am.",

    "I just whine you small, na cruise werey 😂\n\n"
    "Your valid tier na *\u20a6{tier:,}*.\n\n"
    "Which one you want? Airtime or data.",

    "Na play I dey play, no hard feelings 😌\n\n"
    "Your unlocked reward na *\u20a6{tier:,}*.\n\n"
    "Airtime or data? Which one you want boss make I run am.",
]

# Generic response for disrespectful messages
GENERIC_DEFENSE_RESPONSE = (
    "No wahala! 😂 Make you calm down and drop one solid reason.\n"
    "Na free airtime I dey give, no be fight! 🎁"
)


# ── Conversation Context (Redis-backed, last 3 exchanges) ──────────────────

CONVO_TTL = 600  # 10 minutes
PURCHASE_CONTEXT_TTL = 1800  # 30 minutes
MONEY_REQUEST_CONTEXT_TTL = 300  # 5 minutes
WALLET_EMPTY_CONTEXT_TTL = 3600  # 1 hour — covers the typical top-up window
MONEY_REQUEST_ROASTED_CONTEXT_TTL = 1800  # 30 minutes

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


async def _clear_purchase_context(wa_phone: str) -> None:
    if not redis_client:
        return
    try:
        await redis_client.delete(f"purchase_ctx:{wa_phone}")
    except Exception:
        pass


async def _get_money_request_context(wa_phone: str) -> dict[str, Any]:
    if not redis_client:
        return {}
    try:
        key = f"money_req:{wa_phone}"
        raw = await redis_client.get(key)
        if raw:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


async def _save_money_request_context(
    wa_phone: str, payload: dict[str, Any], ttl: int = MONEY_REQUEST_CONTEXT_TTL,
) -> None:
    if not redis_client:
        return
    try:
        key = f"money_req:{wa_phone}"
        await redis_client.set(key, json.dumps(payload), ex=ttl)
    except Exception:
        pass


async def _clear_money_request_context(wa_phone: str) -> None:
    if not redis_client:
        return
    try:
        await redis_client.delete(f"money_req:{wa_phone}")
    except Exception:
        pass


async def _get_wallet_empty_context(wa_phone: str) -> dict[str, Any]:
    """Recent wallet-shortfall snapshot (kind, amount, wallet, tier, saved_at)."""
    if not redis_client:
        return {}
    try:
        key = f"wallet_empty:{wa_phone}"
        raw = await redis_client.get(key)
        if raw:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


async def _save_wallet_empty_context(wa_phone: str, payload: dict[str, Any]) -> None:
    if not redis_client:
        return
    try:
        key = f"wallet_empty:{wa_phone}"
        await redis_client.set(key, json.dumps(payload), ex=WALLET_EMPTY_CONTEXT_TTL)
    except Exception:
        pass


async def _clear_wallet_empty_context(wa_phone: str) -> None:
    if not redis_client:
        return
    try:
        await redis_client.delete(f"wallet_empty:{wa_phone}")
    except Exception:
        pass


async def _clear_user_session_context(wa_phone: str) -> None:
    if not redis_client:
        return
    with suppress(Exception):
        await redis_client.delete(
            f"purchase_ctx:{wa_phone}",
            f"money_req:{wa_phone}",
            f"convo:{wa_phone}",
            f"wallet_empty:{wa_phone}",
        )


_TRIBUTE_HOWTO_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "where do I send / drop / submit my pitch"
    re.compile(
        r"\bwhere\b.*\b(?:send|drop|submit|post|put|deliver|address|do\s+i\s+send|"
        r"do\s+i\s+drop|do\s+i\s+submit|should\s+i\s+(?:send|drop|submit|put))\b.*"
        r"\b(?:spin\s+pitch|pitch|raffle\s+entry|entry|message|msg|text|wish|wishes|tribute|tributes)\b"
    ),
    # "how do I send/submit/drop the pitch"
    re.compile(
        r"\bhow\b.*\b(?:do\s+i|can\s+i|should\s+i|to)\b.*"
        r"\b(?:send|drop|submit|post|deliver|enter|give|share)\b.*"
        r"\b(?:spin\s+pitch|pitch|raffle\s+entry|entry|message|msg|text|wish|wishes|tribute|tributes)\b"
    ),
    # "where to send pitch" / "how to submit pitch"
    re.compile(
        r"\b(?:where|how)\s+to\s+(?:send|drop|submit|post|put|share|deliver|enter)\b.*"
        r"\b(?:spin\s+pitch|pitch|raffle\s+entry|entry|message|msg|text|wish|wishes|tribute|tributes)\b"
    ),
    # "do i send the pitch here?", "is it here i type the pitch?"
    # Matches either order so trailing "here" works too.
    re.compile(
        r"\b(?:here|this\s+chat|this\s+number|whatsapp)\b.*\b(?:spin\s+pitch|pitch|raffle\s+entry|entry|tribute|tributes)\b"
    ),
    re.compile(
        r"\b(?:spin\s+pitch|pitch|raffle\s+entry|entry|tribute|tributes)\b.*\b(?:here|this\s+chat|this\s+number|whatsapp)\b"
    ),
)


def _is_tribute_howto_question(text: str) -> bool:
    """True when the user is asking *where* or *how* to submit the gate prompt.

    The LLM keeps misclassifying these as ``greeting``. They're a narrow,
    deterministic intent: the user already knows what the pitch is, they
    just need to be told to type it in this chat.
    """
    lowered = text.lower().strip()
    if not lowered or len(lowered) > 200:
        return False
    if any(p.search(lowered) for p in _TRIBUTE_HOWTO_PATTERNS):
        return True
    # Short utility phrasings: "where do i send pitch", "where do i submit"
    if re.search(r"\b(?:where|how)\b", lowered) and re.search(
        r"\b(?:pitch|entry|tribute)\b", lowered,
    ):
        if re.search(
            r"\b(?:send|drop|submit|post|give|share|deliver|enter|type)\b",
            lowered,
        ):
            return True
    return False


_LEGIT_NOUNS = (
    r"airtime|data|credit|recharge|reward|bundle|gift|gifts|giveaway|"
    r"giveaways|prize|prizes"
)

_LEGIT_QUESTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "are you sure you'll send me real data/airtime?"
    re.compile(
        r"\b(?:are\s+you\s+sure|you\s+sure|are\s+u\s+sure|u\s+sure|"
        r"will\s+you\s+(?:really|actually)|will\s+u\s+(?:really|actually)|"
        r"you\s+go\s+really|you\s+sef\s+go|you\s+go\s+actually|"
        r"you\s+go\s+send|you\s+really\s+go)\b.*"
        r"\b(?:send|give|deliver|drop|do|run)\b.*"
        rf"\b(?:real\s+)?(?:{_LEGIT_NOUNS})\b"
    ),
    # "is the data/airtime real?", "is this legit/real?"
    re.compile(
        r"\bis\b.*\b(?:this|the|that|your|una|y'?all)\b.*"
        r"\b(?:real|legit|legitimate|true|fake|scam)\b"
    ),
    re.compile(
        r"\b(?:is\s+(?:it|this|that|the\s+(?:airtime|data|reward))|"
        r"this\s+(?:thing|bot|giveaway))\b.*"
        r"\b(?:real|legit|legitimate|fake|scam|true)\b"
    ),
    # "<airtime/data/reward> is real/legit/fake?" -- noun-first form
    re.compile(
        rf"\b(?:{_LEGIT_NOUNS})\b.*\b(?:is|are)\b.*"
        r"\b(?:real|legit|legitimate|true|fake|scam)\b"
    ),
    # "are you sure this airtime is real?" — sure + noun + is + real
    re.compile(
        r"\b(?:are\s+you\s+sure|you\s+sure|are\s+u\s+sure|u\s+sure)\b.*"
        rf"\b(?:{_LEGIT_NOUNS})\b.*\b(?:is|are)\b.*"
        r"\b(?:real|legit|legitimate|true|fake|scam)\b"
    ),
    # "do you really send airtime/data?"
    re.compile(
        r"\bdo\s+(?:you|u|una)\s+(?:really|actually|truly|sef|even)\b.*"
        r"\b(?:send|give|do|run)\b.*"
        rf"\b(?:{_LEGIT_NOUNS})\b"
    ),
    # "real data/airtime?" or "real reward?" as a standalone short check
    re.compile(
        rf"^\s*(?:so\s+)?(?:real|legit|legitimate)\s+(?:{_LEGIT_NOUNS})\??\s*$"
    ),
)


def _is_legit_question(text: str) -> bool:
    """True when the user is asking whether the airtime/data/reward is real.

    These trust questions keep getting bucketed as ``greeting`` by the LLM,
    so the bot dodges them. We answer them deterministically instead.
    """
    lowered = text.lower().strip()
    if not lowered or len(lowered) > 200:
        return False
    return any(p.search(lowered) for p in _LEGIT_QUESTION_PATTERNS)


_AIRTIME_PRODUCT_KEYWORDS: tuple[str, ...] = (
    "airtime", "credit", "recharge", "topup", "top up", "top-up",
    "load my line", "load my phone", "phone credit",
)

_DATA_PRODUCT_KEYWORDS: tuple[str, ...] = (
    "data", "bundle", "gig", "gigs", "internet", "browsing",
)

_DATA_SIZE_PATTERN = re.compile(r"(?<!\w)\d+(?:\.\d+)?\s*(?:gb|mb)\b")


def _has_explicit_airtime_keyword(text: str) -> bool:
    lowered = text.lower()
    return any(k in lowered for k in _AIRTIME_PRODUCT_KEYWORDS)


def _has_explicit_data_keyword(text: str) -> bool:
    lowered = text.lower()
    if any(k in lowered for k in _DATA_PRODUCT_KEYWORDS):
        return True
    return bool(_DATA_SIZE_PATTERN.search(lowered))


def _has_explicit_product_keyword(text: str) -> bool:
    """True if the user clearly committed to airtime or data."""
    return _has_explicit_airtime_keyword(text) or _has_explicit_data_keyword(text)


def _infer_product_from_history(
    convo_history: Optional[list[dict[str, str]]],
) -> Optional[str]:
    """Walk recent conversation looking for a clear product anchor.

    Returns 'airtime' or 'data' if the most recent unambiguous product
    mention (by either side) commits to one. Returns None if the recent
    context mentions both airtime and data (e.g. the qualified money
    roast says "Your airtime/data reward is unlocked"), since that's the
    case where the user's terse "200 naira, airtel" follow-up is genuinely
    ambiguous and needs clarification.
    """
    if not convo_history:
        return None
    for exchange in reversed(convo_history[-3:]):
        for side in ("bot", "user"):
            msg = str(exchange.get(side, "")).lower()
            if not msg:
                continue
            has_airtime = _has_explicit_airtime_keyword(msg)
            has_data = _has_explicit_data_keyword(msg)
            if has_airtime and not has_data:
                return "airtime"
            if has_data and not has_airtime:
                return "data"
    return None


_PRODUCT_COMPLAINT_PATTERN = re.compile(
    r"\b(?:you|u|una|y'?all)\s+"
    r"(?:never|didn'?t|didnt|did\s+not|no|never\s+even|didn'?t\s+even)\s+"
    r"(?:ask(?:ed)?|say|said|check|confirm|clarify|tell|told)\b"
    r"|"
    r"\b(?:never\s+asked|didn'?t\s+ask|never\s+said|didn'?t\s+say|"
    r"never\s+confirmed|didn'?t\s+confirm)\b"
    r"|"
    r"\byou\s+(?:just\s+)?(?:assumed?|guessed|chose|decided|picked)\b"
    r"|"
    r"\bwhy\s+(?:did\s+)?(?:you|u)\s+(?:assume|guess|pick|choose|decide)\b"
    r"|"
    r"\bwho\s+(?:tell|told)\s+(?:you|u)\s+(?:say\s+)?(?:i|a)\s+(?:want|need)\b",
    re.IGNORECASE,
)


def _is_product_clarification_complaint(text: str) -> bool:
    """User pushing back that the bot assumed airtime vs data without asking.

    Pattern from production: "but you never asked if it was airtime or data
    i want na". The LLM keeps bucketing these as money_request because of the
    "i want" tail. They are NOT money requests, they're feedback that the bot
    must apologize for and ask which product the user wants.

    Match requires both:
      - a complaint phrase about the bot assuming/not asking, and
      - explicit reference to BOTH airtime and data in the same message.
    """
    lowered = text.lower().strip()
    if not lowered or len(lowered) > 280:
        return False
    if not _PRODUCT_COMPLAINT_PATTERN.search(lowered):
        return False
    return _has_explicit_airtime_keyword(lowered) and _has_explicit_data_keyword(lowered)


_PURCHASE_SIGNAL_NETWORK_PATTERN = re.compile(
    r"\b(?:mtn|glo|airtel|9mobile|etisalat|9mob)\b"
)


def _has_purchase_signal(text: str) -> bool:
    """User's current message has at least one concrete purchase token
    (a digit or a network name).

    Used by the airtime/data handlers to refuse trusting LLM-filled
    amounts/sizes when the user only typed something like "data" or
    "airtime" right after unlocking. Without this, the LLM happily
    fills ``amount`` / ``data_size_mb`` from the reward-tier context
    and the bot auto-delivers without ever asking.
    """
    lowered = text.strip().lower()
    if not lowered:
        return False
    if re.search(r"\d", lowered):
        return True
    return bool(_PURCHASE_SIGNAL_NETWORK_PATTERN.search(lowered))


_CLAIM_PHONE_PATTERN = re.compile(r"(?:\+?234|0)[\s.\-]*[7-9](?:[\s.\-]*\d){9}")


def _extract_claim_phone(text: str) -> Optional[str]:
    match = _CLAIM_PHONE_PATTERN.search(text)
    if not match:
        return None
    return normalize_phone_number(match.group(0))


_OWN_NUMBER_PATTERN = re.compile(
    r"\b(?:"
    r"this\s+number|"
    r"my\s+number|"
    r"my\s+own\s+number|"
    r"my\s+line|"
    r"use\s+this|"
    r"use\s+my|"
    r"use\s+the\s+number|"
    r"the\s+(?:number|one)\s+(?:that(?:'s|\s+is)|that)\s+(?:texting|messaging|chatting|writing)|"
    r"number\s+(?:texting|messaging|chatting|writing)\s+you|"
    r"send\s+to\s+(?:me|this)|"
    r"send\s+it\s+to\s+me|"
    r"to\s+me"
    r")\b",
    re.IGNORECASE,
)


def _user_means_own_number(text: str) -> bool:
    """Detect intent to use the WhatsApp sender's own number for claim delivery."""
    if not text:
        return False
    return bool(_OWN_NUMBER_PATTERN.search(text))


def _extract_claim_network(text: str) -> Optional[str]:
    lowered = text.lower()
    for alias, network in (
        ("9mobile", "9mobile"),
        ("9mob", "9mobile"),
        ("etisalat", "9mobile"),
        ("airtel", "airtel"),
        ("mtn", "mtn"),
        ("glo", "glo"),
    ):
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            return network
    return None


def _extract_claim_amount(text: str) -> Optional[float]:
    text_without_phone = _CLAIM_PHONE_PATTERN.sub(" ", text.lower())
    match = re.search(
        r"(?:₦|ngn|n)?\s*(\d{2,5})(?:\s*(?:naira|ngn))?\b",
        text_without_phone,
    )
    if not match:
        return None
    try:
        amount = float(match.group(1))
    except (TypeError, ValueError):
        return None
    return amount if 50 <= amount <= 50000 else None


def _looks_like_reward_claim_details(text: str) -> bool:
    """True for airtime/data claim details, not bank-account prank details."""
    if _looks_like_money_request_details(text):
        return False
    return _has_purchase_signal(text) and (
        _extract_claim_phone(text) is not None
        or _extract_claim_network(text) is not None
        or _has_explicit_product_keyword(text)
        or _extract_data_size_hint_mb(text) is not None
    )


# Short affirmative replies the user sends to confirm a pending action
# we already proposed ("Take ₦50 MTN airtime to 2347025... instead?").
# Kept narrow on purpose: only one-or-two-token affirmatives, no full
# sentences. Anything richer should flow through the normal LLM intent
# classifier so we don't accidentally hijack a real follow-up message.
_AFFIRMATIVE_REPLY_PATTERN = re.compile(
    r"^(?:yes|yeah|yep|yup|ya|yh|yhh|sure|ok|okay|kk|k|go|"
    r"go\s+ahead|go\s+on|do\s+it|run\s+(?:it|am)|send\s+(?:it|am)|"
    r"oya|oya\s+now|oya\s+go|oya\s+nau|oya\s+naw|abeg\s+run|"
    r"abeg\s+go|sharp\s+sharp|proceed|continue)"
    r"(?:\s*[!.?\u2019']*)?\s*$",
    re.IGNORECASE,
)


def _is_short_affirmative(text: str) -> bool:
    """Cheap deterministic check for ``yes``/``oya``/``go`` style replies."""
    if not text:
        return False
    stripped = text.strip()
    if not stripped or len(stripped) > 30:
        return False
    return bool(_AFFIRMATIVE_REPLY_PATTERN.match(stripped))


_PLAN_INQUIRY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwhat\s+(?:data\s+)?plans?\b"),
    re.compile(r"\bwhat\s+(?:options?|sizes?|packages?|bundles?|offers?)\b"),
    re.compile(r"\bwhich\s+(?:plans?|options?|sizes?|packages?|bundles?)\b"),
    re.compile(r"\b(?:show|list|see|view)\s+(?:me\s+)?(?:the\s+)?(?:plans?|options?|sizes?|packages?|bundles?|menu)\b"),
    re.compile(r"\bwhat\s+(?:can|do)\s+(?:i|you)\s+(?:get|have|offer|see|pick|choose)\b"),
    re.compile(r"\bwhat\s+(?:do\s+)?you\s+(?:have|got|offer|sell)\b"),
    re.compile(r"\bwhat'?s\s+(?:available|on\s+offer|on\s+the\s+menu)\b"),
    re.compile(r"\b(?:any|the)\s+(?:options?|plans?|packages?)\s+(?:available|to\s+pick|to\s+choose)\b"),
    re.compile(r"\bgive\s+me\s+(?:the\s+)?(?:plans?|options?|menu)\b"),
)


def _is_plan_inquiry_question(text: str) -> bool:
    """User is asking the bot to enumerate plans / options / packages.

    Catches the post-spin "what plans do you have", "show me the options",
    "which packages can I get" pattern. Without this the data handler
    just re-emits the canned "Which network?" prompt and looks deaf to
    the question (Mum2 ₦300 transcript turn 18:21).
    """
    if not text:
        return False
    stripped = text.strip()
    if not stripped or len(stripped) > 200:
        return False
    lowered = stripped.lower()
    return any(p.search(lowered) for p in _PLAN_INQUIRY_PATTERNS)


def _purchase_context_is_executable(ctx: Optional[dict[str, Any]]) -> bool:
    """True when the saved purchase context has every field needed to fulfil.

    For airtime: needs ``amount`` and ``phone``.
    For data: needs (``plan_code`` or ``data_size_mb``) and ``phone``.

    Used to safely route an affirmative reply (``oya``/``yes``) straight
    into the purchase handler when we already proposed a concrete next
    step (e.g. an airtime fallback after a data plan didn't fit the tier).
    """
    if not isinstance(ctx, dict):
        return False
    kind = ctx.get("kind")
    phone = ctx.get("phone")
    if not isinstance(phone, str) or not phone:
        return False
    if kind == "airtime":
        amount = ctx.get("amount")
        return isinstance(amount, (int, float)) and float(amount) >= 50
    if kind == "data":
        return bool(ctx.get("plan_code")) or bool(ctx.get("data_size_mb"))
    return False


def _looks_like_reward_product_selection(text: str) -> bool:
    """True when user picks airtime/data after money-prank copy."""
    lowered = text.lower()
    if _looks_like_money_request_details(text):
        return False
    money_terms = (
        "money", "cash", "bank", "account", "acct", "opay", "kuda",
        "palmpay", "moniepoint", "transfer", "alert",
    )
    if any(term in lowered for term in money_terms):
        return False
    return _has_explicit_product_keyword(text)


_PITCH_REASON_DETAIL_PATTERN = re.compile(
    r"\b(?:because|cos|cuz|to\s+(?:call|message|chat|browse|work|study|"
    r"submit|attend|reach|contact)|so\s+i\s+(?:can|fit)|finished|finish|"
    r"don\s+finish|vanish|collected|swallowed|sapa|stranded|urgent|"
    r"last\s+week|parents?|mum|mom|mummy|mother|dad|daddy|father|family|"
    r"class|school|work|meeting)\b",
    re.IGNORECASE,
)


def _looks_like_unqualified_pitch_reason(text: str) -> bool:
    """Natural airtime/data reason that should be scored as the entry pitch."""
    words = re.findall(r"\b\w+\b", text.lower())
    if len(words) < 7:
        return False
    if _looks_like_money_request_details(text):
        return False
    if not _has_explicit_product_keyword(text):
        return False
    return bool(_PITCH_REASON_DETAIL_PATTERN.search(text))


def _parse_reward_claim_details(text: str) -> ParsedIntent:
    data_size_mb = _extract_data_size_hint_mb(text)
    intent = (
        "data_purchase"
        if _has_explicit_data_keyword(text) or data_size_mb is not None
        else "airtime_purchase"
    )
    return ParsedIntent(
        intent=intent,
        phone=_extract_claim_phone(text),
        amount=_extract_claim_amount(text),
        data_size_mb=data_size_mb,
        network=_extract_claim_network(text),
        confidence=0.95,
        raw_response="deterministic_reward_claim_details",
    )


def _user_history_has_explicit_data_size(
    text: str,
    convo_history: Optional[list[dict[str, str]]],
) -> bool:
    """True if the current text or any recent USER message mentions a data
    size with a unit (gb/gig/g/mb).

    The LLM occasionally hallucinates ``data_size_mb`` from unrelated numeric
    context. Real example from logs: a qualified user said "200 naira" (an
    airtime amount), the bot routed through the ambiguous-product gate, and
    a few turns later when the user typed only "mtb" the LLM returned
    ``data_size_mb=200`` for the data flow -- producing a 200MB plan match
    and an overclaim roast for a network reply that never had a size.

    Bot messages are intentionally excluded (the bot's plan list always
    contains "100MB / 1GB / ..." which would otherwise greenlight any
    inferred size).
    """
    if _extract_data_size_hint_mb(text) is not None:
        return True
    if not convo_history:
        return False
    for exchange in reversed(convo_history[-3:]):
        user_msg = str(exchange.get("user", ""))
        if user_msg and _extract_data_size_hint_mb(user_msg) is not None:
            return True
    return False


_GRATITUDE_PATTERN = re.compile(
    r"\b(?:thanks?|thank\s*(?:you|u)|tnx|thx|"
    r"ty(?=[\s\.\!\?]|$)|appreciate(?:\s+(?:it|you|u))?|"
    r"cheers|bless\s*(?:you|u)|god\s*bless(?:\s+you|\s+u)?|"
    r"daalu|nagode|jazakallah(?:\s+khairan)?|barakallah|"
    r"more\s+grace|na\s+god\s+go\s+bless\s+you)\b",
    re.IGNORECASE,
)


_GRATITUDE_REQUEST_CUES = (
    " want ", " need ", " send ", " give ", " buy ", " get ",
    "send me", "give me", "i want", "i need",
)


def _is_gratitude_message(text: str) -> bool:
    """User is just saying thank-you, not asking for anything new.

    Tight bound on length so a paragraph that happens to contain "thanks"
    still flows through the LLM. Empty text and very long messages are
    rejected so we don't accidentally swallow a tribute that ends with
    "...thanks for the airtime". Course-correction lines like "no thanks
    i want airtime" are also rejected so they continue down the normal
    purchase path.
    """
    stripped = text.strip()
    if not stripped or len(stripped) > 80:
        return False
    if not _GRATITUDE_PATTERN.search(stripped):
        return False
    padded = f" {stripped.lower()} "
    if any(cue in padded for cue in _GRATITUDE_REQUEST_CUES):
        return False
    return True


_READY_TO_START_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:let'?s|lets)\s+(?:get\s+(?:started|going)|start|begin|"
        r"go|do\s+(?:this|it))\b"
    ),
    re.compile(r"\b(?:i'?m|im|am)\s+(?:ready|in|game|down|set)\b"),
    re.compile(r"\bready\s+(?:to\s+(?:start|begin|go)|when\s+you)\b"),
    re.compile(
        r"^\s*(?:ok(?:ay)?|aight|alright|sure|cool|kk|gotcha|got\s+it|bet|"
        r"oya|na\s+gode|kalau)[\s,!\.]*"
        r"(?:let'?s|lets|i'?m|im|na\s+to|ready|begin|start|go)\b"
    ),
    re.compile(r"^\s*(?:start|begin|let'?s\s+go|lets\s+go)[\s!\.]*$"),
    re.compile(r"\bhow\s+do\s+(?:i|we)\s+(?:start|begin|kick\s+off)\b"),
    re.compile(r"\bna\s+to\s+(?:start|begin)\s+be\s+this\b"),
    re.compile(r"\bmake\s+we\s+(?:start|begin|go|do\s+(?:this|am))\b"),
)


def _is_ready_to_start(text: str) -> bool:
    """User signalling 'okay let's begin' after the welcome screen.

    Catches phrases like "let's get started", "let's go", "I'm ready",
    "ok let's do this", "begin", "ready to start", "how do I start".
    The LLM keeps bucketing these as ``greeting`` and the bot ends up
    repeating its welcome line instead of nudging the user into the
    tribute. Length-bounded so a long sentence containing "let's go"
    still flows through to the LLM.
    """
    stripped = text.strip()
    if not stripped or len(stripped) > 80:
        return False
    lowered = stripped.lower()
    return any(p.search(lowered) for p in _READY_TO_START_PATTERNS)


def _looks_like_money_request_details(text: str) -> bool:
    lowered = text.lower()

    has_account_number = bool(re.search(r"(?<!\d)\d{10}(?!\d)", text))
    has_bank = any(
        bank in lowered for bank in (
            "opay", "palmpay", "moniepoint", "kuda", "gtb", "uba", "zenith",
            "access", "first bank", "fcmb", "sterling", "union bank", "wema",
            "keystone", "fidelity", "ecobank", "stanbic", "providus",
        )
    )
    has_amount = bool(
        re.search(r"(?:₦|ngn)\s*\d", lowered)
        or re.search(r"(?<!\d)\d{2,5}k\b", lowered)
        or re.search(r"(?<!\d)\d{3,6}(?!\d)", lowered)
    )

    return has_account_number or (has_bank and has_amount)


def _is_money_prank_banter(text: str) -> bool:
    lowered = text.lower()
    cues = (
        "whine me", "whyne me", "wine me", "whyning me", "whining me",
        "na whine", "you whine", "you whyne", "you whyning",
        "cruise me", "play me", "prank me", "deceive me", "scam me",
        "so you don", "you don whine", "you don whyne",
    )
    return any(cue in lowered for cue in cues)


def _is_money_prank_complaint(text: str) -> bool:
    lowered = text.lower()
    cues = (
        "lied", "lie", "liar", "report you", "report am", "report to the cops",
        "cops", "police", "fraud", "scam", "deceive", "use me play",
        "you use me play", "waste my time", "court case",
    )
    return any(cue in lowered for cue in cues)


_APOLOGY_DEMAND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bapolog(?:ise|ize|y|ies|ising|izing)\b"),
    re.compile(r"\b(?:say|tell\s+me|tell\s+am)\s+sorry\b"),
    re.compile(r"^\s*sorry\?+\s*$"),
    re.compile(r"\b(?:that\s+was|that's)\s+(?:rude|disrespectful|insulting|offensive|wrong)\b"),
    re.compile(r"\bare\s+we\s+mates?\b"),
    re.compile(r"\byou\s+(?:called|just\s+called|don\s+call)\s+me\b.*\b(?:clown|fool|mumu|idiot|stupid|dumb|joker)\b"),
    re.compile(r"\bwhy\s+(?:did\s+)?you\s+(?:call|now\s+call)\s+me\s+(?:a\s+)?(?:clown|fool|mumu|idiot|joker)\b"),
    re.compile(r"\bno\s+call\s+me\s+(?:a\s+)?(?:clown|fool|mumu|idiot|joker)\b"),
)


_REWARD_UPGRADE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:increase|raise|bump|boost|upgrade|increment)\b.*"
        r"\b(?:to|am|it|the\s+(?:amount|reward|prize|tier))\b"
    ),
    re.compile(r"\b(?:make|change)\s+(?:it|am|the\s+(?:amount|reward|prize))\s+(?:to|like)\b"),
    # Bare "make it 1k" / "make am 2000" (no "to"/"like" connector). Pidgin
    # often drops the connector entirely, so we accept a numeric amount
    # directly after the pronoun.
    re.compile(
        r"\b(?:make|change)\s+(?:it|am|the\s+(?:amount|reward|prize))\s+"
        r"\d+(?:[.,]?\d+)?\s*(?:k|naira|n|ngn|\u20a6)?\b"
    ),
    re.compile(r"\b(?:increase|raise|bump|boost|upgrade|increment)\s+(?:it|am|the\s+(?:amount|reward|prize|tier))\b"),
    re.compile(r"\b(?:too|so)\s+(?:small|tiny|little|low|few)\b"),
    re.compile(r"\b(?:small|low)\s+(?:pass|too\s+much)\b"),
    re.compile(r"\b(?:add|give)\s+(?:me\s+)?(?:more|extra|small\s+small)\b"),
    re.compile(r"\b(?:double|triple|two\s+times|three\s+times)\s+(?:it|am|that)\b"),
    re.compile(r"\bcan\s+you\s+(?:make|give|do|increase|upgrade|raise)\b.*\b\d"),
    # Size-complaint phrasing — implicit upgrade asks that don't use an
    # explicit "increase" verb. Catches the production log: "50 naira cant
    # last to call", "ended up giving me just 50 naira", "this airtime no
    # go reach", "small no go do".
    re.compile(r"\bcan'?t\s+last\b"),
    re.compile(r"\b(?:no|wont|won'?t|can'?t|cannot)\s+(?:go\s+)?reach\b"),
    re.compile(r"\bcan'?t\s+(?:even\s+)?(?:make|do|call|buy|cover|last)\b"),
    re.compile(r"\bended\s+up\s+(?:giving|sending|dashing)\s+(?:me\s+)?(?:just|only)\b"),
    re.compile(r"\b(?:gave|sent|dashed)\s+me\s+(?:just|only)\s+\d"),
    re.compile(r"\b(?:just|only)\s+\d+\s*(?:naira|n|ngn|\u20a6)\b"),
    re.compile(r"\b(?:this|na)\s+small\s+(?:money|airtime|data|reward|prize|change)\b"),
    re.compile(r"\bsmall\s+(?:no\s+go|wont|won'?t|can'?t|cannot)\b"),
)


def _is_reward_upgrade_request(text: str) -> bool:
    """User is asking for a bigger reward than their unlocked tier.

    Catches the post-spin "100 naira is too small, can you increase it to
    1k" pattern. The LLM keeps classifying these as ``money_request``,
    which restarts the bank-prank setup the user already lived through.
    These messages should land in the overclaim flow (which surfaces the
    real tier and the next claim step) instead.

    Returns ``False`` when the message looks like real bank-account
    details so a stale "I want 5k to my opay 0123456789" still goes
    through the proper money-request path.
    """
    if _looks_like_money_request_details(text):
        return False
    stripped = text.strip()
    if not stripped or len(stripped) > 200:
        return False
    lowered = stripped.lower()
    return any(p.search(lowered) for p in _REWARD_UPGRADE_PATTERNS)


def _is_apology_demand(text: str) -> bool:
    """User is asking the bot to apologize, typically after the money roast.

    The money-prank ``roasted`` stage drops "see this clown" copy. When the
    user pushes back ("why did you call me a clown", "apologise first",
    "tell me sorry"), the LLM keeps giving dismissive replies like "no
    need for sorry o". This deterministic catcher routes those messages
    through a real apology + redirect path so we own the repair instead
    of the LLM.
    """
    stripped = text.strip()
    if not stripped or len(stripped) > 200:
        return False
    lowered = stripped.lower()
    return any(p.search(lowered) for p in _APOLOGY_DEMAND_PATTERNS)


def _recent_bot_money_roast(convo_history: Optional[list[dict[str, str]]]) -> bool:
    if not convo_history:
        return False

    # The LLM craft now generates novel phrasings of the roast on top of
    # the static templates, so the markers cover both the original static
    # copy and the patterns the model actually emits in production logs
    # ("see this clown", "I be GehGeh student", "no money here boss",
    # "lmaoo you actually fell for it", etc.).
    roast_markers = (
        "i no dey send money",
        "dashbot no dey send money",
        "no money here",
        "you sef send account details",
        "you sef drop account details",
        "who tell you say bot dey do bank transfer",
        "see this clown",
        "i be gehgeh student",
        "you actually fell for it",
        "na cruise i dey catch",
    )

    for exchange in reversed(convo_history[-3:]):
        bot_msg = str(exchange.get("bot", "")).lower()
        if any(marker in bot_msg for marker in roast_markers):
            return True
    return False


async def _craft_money_reply_or_static(
    *,
    user_message: str,
    stage: str,
    reward_tier: Optional[int],
    static_unqualified: list[str],
    static_qualified: Optional[list[str]] = None,
) -> str:
    """Try the LLM money-prank reply; fall back to the static templates.

    Centralises the LLM-or-template choice so each stage in
    ``_handle_money_request`` stays a single readable line. The LLM gets
    the user's actual message + the stage label and returns a
    tone-matched reply (heartfelt, demanding, joking, etc.). Empty
    string from the LLM = use the original static lists.
    """
    if intent_classifier is not None:
        with suppress(Exception):
            llm_reply = await intent_classifier.craft_money_request_reply(
                user_message,
                stage=stage,
                qualified=bool(reward_tier),
                tier_amount=reward_tier,
            )
            if isinstance(llm_reply, str) and llm_reply.strip():
                return llm_reply

    if reward_tier and static_qualified:
        return random.choice(static_qualified)
    return random.choice(static_unqualified)


async def _craft_overclaim_or_static(
    *,
    user_message: str,
    requested_amount: float,
    actual_tier: int,
    product_type: Optional[str],
    requested_item: Optional[str] = None,
) -> str:
    """Tone-match the bait-and-roast for an over-ask, fall back to the static roast.

    Sends the user's actual ask + their real tier to the LLM so the
    roast intensity matches their tone (demanding gets harder, polite
    gets softer, heartfelt gets solidarity). If the LLM is unavailable
    or returns nothing usable, we fall back to
    ``GiveawayEngine.get_overclaim_roast`` so the user always sees the
    tier reveal and a clear next step.
    """
    if requested_item:
        requested_text = requested_item
    elif product_type == "airtime":
        requested_text = f"\u20a6{requested_amount:,.0f} airtime"
    elif product_type == "data":
        requested_text = f"\u20a6{requested_amount:,.0f} data"
    else:
        requested_text = f"\u20a6{requested_amount:,.0f}"

    if intent_classifier is not None:
        with suppress(Exception):
            llm_reply = await intent_classifier.craft_overclaim_roast(
                user_message,
                requested_text=requested_text,
                actual_tier=int(actual_tier),
                product_type=product_type,
            )
            if isinstance(llm_reply, str) and llm_reply.strip():
                return llm_reply

    return GiveawayEngine.get_overclaim_roast(
        requested_amount,
        int(actual_tier),
        requested_item=requested_item,
        product_type=product_type,
    )


async def _craft_wallet_empty_or_static(
    *,
    sender_phone: str,
    user_message: str,
    requested_amount: float,
    tier_amount: int,
    wallet_balance: float,
    product_type: Optional[str],
    mode: str = "first_attempt",
    requested_item: Optional[str] = None,
    persist_context: bool = True,
) -> str:
    """Tone-match the wallet-empty notice + persist context for follow-ups.

    Replaces the static ``BUDGET_EXHAUSTED`` lines in the airtime/data
    handlers. The LLM crafter reads the user's actual message and the
    claim shape, so the reply lands like the rest of the bot's
    persona (overclaim roast / off-topic crafter) instead of the old
    "Money don burn finish. Raffle don finish." template that read
    like the giveaway was cancelled.

    When ``persist_context`` is true (the default for first attempts)
    we also stash a Redis snapshot so subsequent off-topic chatter
    can be routed back through this crafter in ``followup`` mode and
    avoid the contradiction the live transcript surfaced (the bot
    saying "vault don empty" then 30 seconds later "your reward is
    waiting, drop network and number").
    """
    if requested_item:
        requested_text = requested_item
    elif product_type == "airtime":
        requested_text = f"\u20a6{requested_amount:,.0f} airtime"
    elif product_type == "data":
        requested_text = f"\u20a6{requested_amount:,.0f} data"
    else:
        requested_text = f"\u20a6{requested_amount:,.0f}"

    if persist_context and sender_phone:
        with suppress(Exception):
            await _save_wallet_empty_context(
                sender_phone,
                {
                    "kind": product_type,
                    "amount": float(requested_amount),
                    "requested_text": requested_text,
                    "tier": int(tier_amount),
                    "wallet_balance": float(wallet_balance),
                    "saved_at": datetime.utcnow().isoformat(),
                },
            )

    if intent_classifier is not None:
        with suppress(Exception):
            llm_reply = await intent_classifier.craft_wallet_empty_reply(
                user_message,
                requested_text=requested_text,
                tier_amount=int(tier_amount),
                wallet_balance=float(wallet_balance),
                product_type=product_type,
                mode=mode,
            )
            if isinstance(llm_reply, str) and llm_reply.strip():
                return llm_reply

    return BUDGET_EXHAUSTED


async def _craft_qualified_repitch_or_static(
    *,
    user_message: str,
    reward_tier: int,
) -> str:
    """Tone-match a qualified user re-pitching, with a tier-aware static fallback.

    The previous static branch always responded with a celebratory
    "DashBot loves the pitch! \U0001f970 You already unlocked your reward!"
    plus a hardcoded "Send 200 MTN airtime" example. That misfired in two
    ways: (1) tone-deaf when the user was actually complaining about
    their reward, and (2) misleading the example to \u20a6200 even when the
    user's real tier was \u20a650 or \u20a6500.

    The LLM craft now reads the actual message and uses the real tier
    everywhere. The static fallback keeps the same property by
    interpolating ``reward_tier`` into the example.
    """
    tier_int = int(reward_tier)
    if intent_classifier is not None:
        with suppress(Exception):
            llm_reply = await intent_classifier.craft_qualified_repitch_reply(
                user_message,
                tier_amount=tier_int,
            )
            if isinstance(llm_reply, str) and llm_reply.strip():
                return llm_reply

    return (
        f"You already unlocked your *\u20a6{tier_int}* reward boss \U0001f64c\n\n"
        f'Drop the claim like this: *Send {tier_int} MTN airtime to 08012345678* '
        "and I run it."
    )


async def _handle_money_request(
    sender_phone: str,
    text: str,
    convo_history: Optional[list[dict[str, str]]] = None,
    reward_tier: Optional[int] = None,
) -> str:
    money_ctx = await _get_money_request_context(sender_phone)

    if money_ctx.get("stage") == "awaiting_details":
        if _looks_like_money_request_details(text):
            logger.info("Money prank roast hit for %s", sender_phone)
            await _save_money_request_context(
                sender_phone,
                {
                    "stage": "roasted",
                    "roasted_at": datetime.utcnow().isoformat(),
                },
                ttl=MONEY_REQUEST_ROASTED_CONTEXT_TTL,
            )
            return await _craft_money_reply_or_static(
                user_message=text,
                stage="roasted",
                reward_tier=reward_tier,
                static_unqualified=MONEY_REQUEST_ROAST_RESPONSES,
                static_qualified=MONEY_REQUEST_ROAST_QUALIFIED_RESPONSES,
            )
        logger.info("Money prank awaiting-details nudge hit for %s", sender_phone)
        if intent_classifier is not None:
            with suppress(Exception):
                nudge = await intent_classifier.craft_money_request_reply(
                    text,
                    stage="awaiting_details_nudge",
                    qualified=bool(reward_tier),
                    tier_amount=reward_tier,
                )
                if isinstance(nudge, str) and nudge.strip():
                    return nudge
        return MONEY_REQUEST_DETAIL_NUDGE

    if money_ctx.get("stage") in {"roasted", "complaining"} or _recent_bot_money_roast(convo_history):
        if _is_money_prank_complaint(text):
            logger.info("Money prank complaint recovery hit for %s", sender_phone)
            await _save_money_request_context(
                sender_phone,
                {
                    "stage": "complaining",
                    "complaining_at": datetime.utcnow().isoformat(),
                },
                ttl=MONEY_REQUEST_ROASTED_CONTEXT_TTL,
            )
            return await _craft_money_reply_or_static(
                user_message=text,
                stage="complaint_recovery",
                reward_tier=reward_tier,
                static_unqualified=MONEY_REQUEST_COMPLAINT_RECOVERY,
                static_qualified=MONEY_REQUEST_COMPLAINT_RECOVERY_QUALIFIED,
            )

        if _is_money_prank_banter(text):
            logger.info("Money prank recovery hit for %s", sender_phone)
            await _save_money_request_context(
                sender_phone,
                {
                    "stage": "complaining",
                    "complaining_at": datetime.utcnow().isoformat(),
                },
                ttl=MONEY_REQUEST_ROASTED_CONTEXT_TTL,
            )
            return await _craft_money_reply_or_static(
                user_message=text,
                stage="banter_recovery",
                reward_tier=reward_tier,
                static_unqualified=MONEY_REQUEST_BANTER_RECOVERY,
                static_qualified=MONEY_REQUEST_BANTER_RECOVERY_QUALIFIED,
            )

    logger.info("Money prank setup hit for %s", sender_phone)
    await _save_money_request_context(
        sender_phone,
        {
            "stage": "awaiting_details",
            "started_at": datetime.utcnow().isoformat(),
        },
    )
    return await _craft_money_reply_or_static(
        user_message=text,
        stage="setup",
        reward_tier=reward_tier,
        static_unqualified=MONEY_REQUEST_SETUP_RESPONSES,
    )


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


async def _send_win_card_image(
    *,
    sender_phone: str,
    delivery_phone: str,
    network: str,
    amount: int,
    product_label: str,
) -> None:
    """Render a celebration win card and send it as an image.

    Best-effort: any failure is logged and swallowed so the text confirmation
    flow stays intact. Money rewards never trigger this (DashBot doesn't
    actually disburse money, that flow is a prank).
    """
    if not whatsapp_client:
        return
    try:
        png_bytes = await render_win_card(
            amount=amount,
            phone=delivery_phone,
            network=network,
            product_label=product_label,
        )
        result = await whatsapp_client.upload_and_send_image(
            to_phone_number=sender_phone,
            image_bytes=png_bytes,
            filename=f"dashbot_win_{amount}.png",
        )
        if not result.get("success"):
            logger.warning(
                "Win card image send failed for %s: %s",
                sender_phone, result.get("error"),
            )
    except Exception as exc:
        logger.warning("Win card image render/send error for %s: %s", sender_phone, exc)


def _should_unlock_on_consistent_near_miss(
    score: float,
    unlock_threshold: float,
    attempt_count: int,
    recent_scores: list[float],
) -> bool:
    """Soft-unlock for users who haven't quite hit the gate but are clearly engaged.

    Three paths to mercy:

    1. **Consistency at 3+ attempts**: the original rule. Recent three pitches
       average \u2265 0.66 with no single weak attempt (min \u2265 0.60). Catches
       users who land in the 70% band reliably.

    2. **Persistence at 5+ attempts**: a single early throwaway pitch (e.g. a
       38% one-liner) used to anchor ``min(recent_three)`` low for several
       follow-up turns even after the user produced multiple substantive
       70%+ pitches. After 5 attempts we drop the "min" floor and only
       require that the *current* pitch is substantive (\u2265 0.70) and that
       at least one of the last three attempts is also substantive (\u2265 0.70).
       This rules out trolls (who can't sustain a 70%+ pitch by accident)
       while rewarding users who clearly tried, missed early, and recovered.

    3. **Exhaustion at 4+ attempts**: the recent-three window can lose a
       user's only strong pitch if they peaked early (e.g. Mum2 hit 0.73 on
       attempt 2, then slid into the 60s for five turns and never recovered;
       by attempt 4 the 0.73 is at risk of being out of the recent-three
       window because paths 1 and 2 both demand current \u2265 0.70 even though
       the user is clearly engaged). After 4 attempts, drop the
       "current pitch \u2265 0.70" requirement and look at a 4-attempt window:
       unlock if the user's best pitch in that window is \u2265 0.70 *and* the
       window-average is \u2265 0.55. The window-average gate blocks the
       obvious abuse vector (one lucky 0.70 then spam three throwaway
       0.30s \u2192 average = 0.40, blocked). 4 rounds of typed pitches is
       enough friction to weed out trolls without exhausting real users
       who would otherwise drop off.
    """
    if _meets_unlock_threshold(score, unlock_threshold):
        return False
    if attempt_count < 3 or len(recent_scores) < 3:
        return False

    recent_three = recent_scores[:3]
    average_recent = sum(recent_three) / len(recent_three)
    near_miss_floor = max(0.70, unlock_threshold - 0.15)

    consistency_path = (
        score >= near_miss_floor
        and min(recent_three) >= 0.60
        and average_recent >= 0.66
    )
    persistence_path = (
        attempt_count >= 5
        and score >= near_miss_floor
        and max(recent_three) >= near_miss_floor
    )
    exhaustion_window = recent_scores[:4]
    exhaustion_path = (
        attempt_count >= 4
        and len(exhaustion_window) >= 4
        and max(exhaustion_window) >= near_miss_floor
        and (sum(exhaustion_window) / len(exhaustion_window)) >= 0.55
    )

    return consistency_path or persistence_path or exhaustion_path


def _meets_unlock_threshold(score: float, unlock_threshold: float) -> bool:
    """Compare score/gate values without DB REAL floating-point surprises."""
    return score + 1e-6 >= unlock_threshold


# Maximum drop (in score units, 0..1) we allow between a user's best
# recent pitch and a follow-up turn. Picked so a user who hits 0.70
# can never be slapped below 0.60 by an off-attempt — keeps the gauge
# moving forward visually while still requiring the user to deliver
# a real unlock pitch.
_ANTI_REGRESSION_MAX_DROP = 0.10

# Lower bound on "best prior" before the floor activates. Below this
# the user hasn't actually demonstrated capability yet, so a low
# follow-up score is genuine signal rather than noise to suppress.
_ANTI_REGRESSION_MIN_BASELINE = 0.55


def _apply_anti_regression_floor(
    raw_score: float,
    prior_scores: list[float],
    unlock_threshold: float,
    sender_phone: str,
) -> float:
    """Soften per-message score regression once the user has shown signal.

    The pitch scorer judges each message in isolation (no convo history),
    so a thoughtful elaboration can score lower than the user's earlier
    punchier one — e.g. the Mum2 transcript where a pithy 70% pitch was
    followed by a longer, more earnest 40% one. From the user's seat
    that reads as ``you punished me for adding detail``.

    Rule: once any of the last few attempts cleared
    ``_ANTI_REGRESSION_MIN_BASELINE``, no single follow-up turn may
    fall more than ``_ANTI_REGRESSION_MAX_DROP`` below the user's best
    recent score. Unlocks (raw_score already at or above the gate) are
    never floored — we only smooth the path *up* to the gate.
    """
    if raw_score + 1e-6 >= unlock_threshold:
        return raw_score
    if not prior_scores:
        return raw_score
    best_prior = max(prior_scores)
    if best_prior < _ANTI_REGRESSION_MIN_BASELINE:
        return raw_score
    floor = max(0.0, best_prior - _ANTI_REGRESSION_MAX_DROP)
    if raw_score >= floor:
        return raw_score
    logger.info(
        "Anti-regression floor for %s: raw=%.2f best_prior=%.2f -> floored=%.2f",
        sender_phone, raw_score, best_prior, floor,
    )
    return round(floor, 2)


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
    money_request_context = await _get_money_request_context(sender_phone)

    # ── Admin slash commands (before intent classification) ──
    text_stripped = text.strip().lower()

    if text_stripped == "/delete_user" and is_admin:
        try:
            # 1. Reset user flags (qualified, gift claimed) — also restores
            #    any held tier slot back into tier_inventory atomically.
            restored_tier = await user_store.reset_user(user_id)

            # 2. Delete tributes
            deleted_wishes = 0
            if wish_store:
                deleted_wishes = await wish_store.delete_tributes(user_id)

            # 3. Clear Redis idempotency keys for this user
            if redis_client:
                await _clear_user_session_context(sender_phone)
                pattern = f"whatsapp:*:{sender_phone}*"
                keys = await redis_client.keys(pattern)
                if keys:
                    await redis_client.delete(*keys)

            logger.info(
                "🗑️ Admin reset: user_id=%d phone=%s wishes_deleted=%d restored_tier=%s",
                user_id, sender_phone, deleted_wishes, restored_tier,
            )
            tier_line = (
                f"• Reward tier: reset (₦{restored_tier:,} returned to inventory)"
                if restored_tier is not None
                else "• Reward tier: reset"
            )
            return (
                f"Your record has been wiped clean!\n\n"
                f"• Qualification: reset\n"
                f"• Gift status: reset\n"
                f"{tier_line}\n"
                f"• Tributes: {deleted_wishes} deleted\n\n"
                f"You're now a fresh user. Give me one reason you need airtime/data to start over! 🎉"
            )
        except Exception as exc:
            logger.error("Failed to reset user %s: %s", user_id, exc, exc_info=True)
            return "Something went wrong resetting your account. Try again."

    if text_stripped == "/delete_user" and not is_admin:
        return "Nice try 😏 This command is for admins only!"

    if text_stripped == "/balance" and is_admin:
        if not vtu_service or not vtu_service.api_token:
            return "VTpass is not configured on this environment."
        try:
            wallet = await vtu_service.get_balance()
        except VTUAPIException as exc:
            logger.error("Admin /balance: VTpass call failed: %s", exc)
            return f"VTpass balance check failed: {exc}"
        except Exception as exc:
            logger.exception("Admin /balance: unexpected error")
            return f"Unexpected error checking VTpass: {exc}"

        vtpass_balance = float(wallet.get("balance") or 0.0)
        env_label = "SANDBOX" if getattr(vtu_service, "is_sandbox", False) else "LIVE"

        try:
            async with db.pool.acquire() as conn:
                cfg = await conn.fetchrow(
                    "SELECT total_budget, total_spent FROM giveaway_config WHERE id = 1"
                )
                reserved_row = await conn.fetchrow(
                    "SELECT COALESCE(SUM(reward_tier), 0) AS reserved, "
                    "COUNT(*) AS holders "
                    "FROM users WHERE reward_tier IS NOT NULL AND NOT gift_claimed"
                )
        except Exception as exc:
            logger.exception("Admin /balance: DB read failed")
            return f"VTpass: ₦{vtpass_balance:,.2f} — but DB read failed: {exc}"

        total_budget = float(cfg["total_budget"] or 0) if cfg else 0.0
        total_spent  = float(cfg["total_spent"] or 0)  if cfg else 0.0
        reserved     = float(reserved_row["reserved"] or 0)
        holders      = int(reserved_row["holders"] or 0)
        remaining    = max(0.0, total_budget - total_spent - reserved)
        committed    = total_spent + reserved  # money owed or already paid

        # Drift check: VTpass wallet should hold AT LEAST what we still owe
        # (committed reservations + future budget room). If it's below the
        # remaining-budget figure, we'd promise spins we cannot pay out.
        drift_ok = vtpass_balance + total_spent >= total_budget - 0.01
        drift_line = (
            "VTpass has enough to cover the giveaway."
            if drift_ok
            else f"Funding gap to cover full giveaway: ₦{(total_budget - total_spent - vtpass_balance):,.2f}"
        )

        return (
            f"💰 VTpass wallet ({env_label})\n"
            f"Wallet balance: ₦{vtpass_balance:,.2f}\n\n"
            f"Giveaway accounting\n"
            f"Total budget:       ₦{total_budget:,.0f}\n"
            f"Paid out:           ₦{total_spent:,.0f}\n"
            f"Reserved wins:      ₦{reserved:,.0f} ({holders} unclaimed win{'s' if holders != 1 else ''})\n"
            f"Unallocated budget: ₦{remaining:,.0f}\n\n"
            f"{drift_line}"
        )

    if text_stripped == "/balance" and not is_admin:
        return "Nice try 😏 This command is for admins only!"

    if money_request_context.get("stage") == "awaiting_details":
        if text_stripped in {"cancel", "nevermind", "never mind", "leave am", "forget am"}:
            await _clear_money_request_context(sender_phone)
            return "Sharp. I don drop that money gist 😌"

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

    # Once a gift is claimed, the normal reward flow is over for everyone.
    # Admins can still use /delete_user above to reset themselves explicitly.
    if gift_claimed:
        if _is_gratitude_message(text):
            logger.info("Gratitude guardrail hit for claimed user %s", sender_phone)
            # Match the warmth/energy of the thanks (brief vs. effusive vs.
            # cheeky vs. heartfelt) instead of always firing the same two
            # canned lines. Falls back to THANKS_AFTER_CLAIM_RESPONSES if
            # the LLM is unavailable.
            if intent_classifier is not None:
                with suppress(Exception):
                    thanks_reply = await intent_classifier.craft_thanks_reply(
                        text,
                        claimed=True,
                        tier_amount=reward_tier,
                    )
                    if isinstance(thanks_reply, str) and thanks_reply.strip():
                        return thanks_reply
            return random.choice(THANKS_AFTER_CLAIM_RESPONSES)

        # Tone-match the close-out for a user who has already claimed and
        # is now coming back asking for more, complaining about the tier,
        # or sharing heartfelt context. The static "You dey go naaaaaaa"
        # template stays as the silent fallback.
        if intent_classifier is not None:
            with suppress(Exception):
                claimed_reply = await intent_classifier.craft_already_claimed_reply(text)
                if isinstance(claimed_reply, str) and claimed_reply.strip():
                    return claimed_reply
        return GIFT_ALREADY_CLAIMED

    # 4a. Deterministic guardrails for questions the LLM frequently
    # mis-buckets as "greeting" (see logs around 11:39 and 11:40).
    # These run before the universal greeting branch so the bot answers
    # the actual question instead of repeating the welcome line.
    if _is_tribute_howto_question(text):
        logger.info("Gate how-to guardrail hit for %s", sender_phone)
        if reward_tier:
            return TRIBUTE_HOWTO_QUALIFIED_RESPONSE
        return TRIBUTE_HOWTO_RESPONSE

    if _is_legit_question(text):
        logger.info("Legit-question guardrail hit for %s", sender_phone)
        # Tone-match the "is this real?" reassurance to the user's actual
        # phrasing (skeptical, curious, excited, pidgin). Falls back to
        # the static templates if the LLM is unavailable.
        if intent_classifier is not None:
            with suppress(Exception):
                legit_reply = await intent_classifier.craft_legit_reassurance_reply(
                    text,
                    qualified=bool(reward_tier),
                    tier_amount=reward_tier,
                )
                if isinstance(legit_reply, str) and legit_reply.strip():
                    return legit_reply
        if reward_tier:
            return LEGIT_REASSURANCE_QUALIFIED_RESPONSE
        return LEGIT_REASSURANCE_RESPONSE

    # "Let's get started", "I'm ready", "let's go" — the LLM keeps
    # bucketing these as greeting, which makes the bot repeat its
    # welcome line. Pre-unlock users instead need a punchy nudge to
    # drop the pitch now. Once a tier is unlocked, fall through so
    # the regular flow handles their next message.
    if not reward_tier and _is_ready_to_start(text):
        logger.info("Ready-to-start guardrail hit for %s", sender_phone)
        return READY_TO_START_RESPONSE

    # Pushback like "but you never asked if it was airtime or data i
    # want na" keeps getting bucketed as money_request by the LLM.
    # Apologise and ask which product instead of running the prank.
    if reward_tier and _is_product_clarification_complaint(text):
        logger.info(
            "Product clarification complaint guardrail hit for %s",
            sender_phone,
        )
        with suppress(Exception):
            await _clear_money_request_context(sender_phone)
        return PRODUCT_CLARIFICATION_RECOVERY

    # A simple "thanks" / "thank you" after a successful delivery currently
    # falls into the off_topic bucket and gets the dismissive
    # "Lol we don't do that here" copy. That's a terrible last impression
    # right after the bot just paid out a reward. Acknowledge gratitude
    # warmly when the user has either unlocked a tier or already claimed.
    if reward_tier and _is_gratitude_message(text):
        logger.info("Gratitude guardrail hit for %s", sender_phone)
        # Match the warmth/energy of the thanks. For a user who has
        # unlocked but not yet claimed, the LLM also gently nudges them
        # toward the claim flow (amount, network, phone number).
        if intent_classifier is not None:
            with suppress(Exception):
                thanks_reply = await intent_classifier.craft_thanks_reply(
                    text,
                    claimed=False,
                    tier_amount=reward_tier,
                )
                if isinstance(thanks_reply, str) and thanks_reply.strip():
                    return thanks_reply
        return random.choice(THANKS_AFTER_CLAIM_RESPONSES)

    # 4b. Handle universal intents (work regardless of user state)
    if parsed.intent == "greeting":
        if reward_tier:
            return _greet(name, GREETING_QUALIFIED)
        return _greet(name, GREETING_NEW_USER)

    if parsed.intent == "help":
        return HELP_TEXT

    if parsed.intent == "balance_check":
        return await handle_balance_check()

    if reward_tier and parsed.intent in ("airtime_purchase", "data_purchase"):
        if money_request_context.get("stage") in {"awaiting_details", "roasted", "complaining"}:
            await _clear_money_request_context(sender_phone)

    if (
        reward_tier
        and parsed.intent == "money_request"
        and _looks_like_reward_product_selection(text)
    ):
        logger.info(
            "Reward product selection overrode money_request intent for %s | %s",
            sender_phone, text[:80],
        )
        with suppress(Exception):
            await _clear_money_request_context(sender_phone)
        parsed = _parse_reward_claim_details(text)

    if (
        reward_tier
        and parsed.intent == "money_request"
        and _looks_like_reward_claim_details(text)
    ):
        logger.info(
            "Reward claim details overrode money_request intent for %s | %s",
            sender_phone, text[:80],
        )
        with suppress(Exception):
            await _clear_money_request_context(sender_phone)
        parsed = _parse_reward_claim_details(text)

    # Affirmative confirmation of a pending fully-resolved purchase.
    # When we just proposed a concrete next step (e.g. "Take ₦50 MTN
    # airtime to 2347... instead?") and the user replies with a short
    # "yes"/"oya"/"go", route straight into the matching purchase
    # handler regardless of how the LLM classified the affirmative.
    # Without this the message often lands as off_topic/greeting and
    # the bot loops back to "Send the network and phone number".
    if (
        reward_tier
        and _purchase_context_is_executable(purchase_context)
        and _is_short_affirmative(text)
        and parsed.intent not in ("airtime_purchase", "data_purchase", "money_request")
    ):
        ctx_kind = (purchase_context or {}).get("kind")
        logger.info(
            "Affirmative reply confirmed pending %s purchase for %s | %s",
            ctx_kind, sender_phone, text[:40],
        )
        parsed = ParsedIntent(
            intent="airtime_purchase" if ctx_kind == "airtime" else "data_purchase",
            phone=None,
            amount=None,
            data_size_mb=None,
            network=None,
            confidence=0.95,
            raw_response="deterministic_affirmative_continuation",
        )

    # Reward-size complaint catcher. Originally we only ran this when the
    # intent was NOT a purchase, but the LLM routinely classifies "₦50 too
    # small" as `data_purchase`/`airtime_purchase` whenever the
    # conversation context is product-shaped. That made the bot look deaf
    # — three identical "Which network?" prompts in a row to a user who
    # was openly complaining about the prize size (Mum2 transcript).
    # Now we always honour a detected upgrade ask UNLESS the same message
    # carries concrete fulfillment details (a phone number or specific
    # data plan size), which signals the user is actually moving forward
    # despite the grumble.
    purchase_followthrough = parsed.intent in ("airtime_purchase", "data_purchase") and (
        bool(parsed.phone) or bool(parsed.data_size_mb)
    )
    if (
        reward_tier
        and _is_reward_upgrade_request(text)
        and not purchase_followthrough
    ):
        logger.info(
            "Reward upgrade ask overrode %s intent for %s | %s",
            parsed.intent, sender_phone, text[:80],
        )
        with suppress(Exception):
            await _clear_money_request_context(sender_phone)
        upgrade_amount = float(parsed.amount) if parsed.amount else float(reward_tier) * 10
        upgrade_product = (purchase_context or {}).get("kind") if purchase_context else None
        if upgrade_product not in ("airtime", "data"):
            upgrade_product = _infer_product_from_history(convo_history)
        return await _craft_overclaim_or_static(
            user_message=text,
            requested_amount=upgrade_amount,
            actual_tier=int(reward_tier),
            product_type=upgrade_product,
        )

    if (
        (money_request_context.get("stage") in {"roasted", "complaining"} or _recent_bot_money_roast(convo_history))
        and _is_apology_demand(text)
        and parsed.intent != "airtime_purchase"
        and parsed.intent != "data_purchase"
    ):
        logger.info("Money prank apology repair hit for %s via router", sender_phone)
        await _save_money_request_context(
            sender_phone,
            {
                "stage": "complaining",
                "complaining_at": datetime.utcnow().isoformat(),
            },
            ttl=MONEY_REQUEST_ROASTED_CONTEXT_TTL,
        )
        static_qualified = [
            tpl.format(tier=int(reward_tier))
            for tpl in MONEY_REQUEST_APOLOGY_RECOVERY_QUALIFIED
        ] if reward_tier else None
        return await _craft_money_reply_or_static(
            user_message=text,
            stage="apology_repair",
            reward_tier=reward_tier,
            static_unqualified=MONEY_REQUEST_APOLOGY_RECOVERY,
            static_qualified=static_qualified,
        )

    if (
        (money_request_context.get("stage") in {"roasted", "complaining"} or _recent_bot_money_roast(convo_history))
        and _is_money_prank_complaint(text)
        and not (reward_tier and parsed.intent in ("airtime_purchase", "data_purchase"))
    ):
        logger.info("Money prank complaint recovery hit for %s via router", sender_phone)
        await _save_money_request_context(
            sender_phone,
            {
                "stage": "complaining",
                "complaining_at": datetime.utcnow().isoformat(),
            },
            ttl=MONEY_REQUEST_ROASTED_CONTEXT_TTL,
        )
        return await _craft_money_reply_or_static(
            user_message=text,
            stage="complaint_recovery",
            reward_tier=reward_tier,
            static_unqualified=MONEY_REQUEST_COMPLAINT_RECOVERY,
            static_qualified=MONEY_REQUEST_COMPLAINT_RECOVERY_QUALIFIED,
        )

    if (
        (money_request_context.get("stage") in {"roasted", "complaining"} or _recent_bot_money_roast(convo_history))
        and _is_money_prank_banter(text)
        and not (reward_tier and parsed.intent in ("airtime_purchase", "data_purchase"))
    ):
        logger.info("Money prank recovery hit for %s via router", sender_phone)
        await _save_money_request_context(
            sender_phone,
            {
                "stage": "complaining",
                "complaining_at": datetime.utcnow().isoformat(),
            },
            ttl=MONEY_REQUEST_ROASTED_CONTEXT_TTL,
        )
        return await _craft_money_reply_or_static(
            user_message=text,
            stage="banter_recovery",
            reward_tier=reward_tier,
            static_unqualified=MONEY_REQUEST_BANTER_RECOVERY,
            static_qualified=MONEY_REQUEST_BANTER_RECOVERY_QUALIFIED,
        )

    if parsed.intent == "money_request":
        # Pre-unlock: don't ask for bank details. Money is bait that only
        # makes sense after the user has earned a reward tier; otherwise
        # we'd be coaching strangers to drop account numbers off the bat.
        if not reward_tier:
            logger.info("Money gate (pre-unlock) hit for %s", sender_phone)
            with suppress(Exception):
                await _clear_money_request_context(sender_phone)
            # Tone-match the gate to whatever the user said: heartfelt
            # asks ("my mum is sick") get gentle treatment, demanding
            # asks get a firmer push back, but the gate still holds.
            if intent_classifier is not None:
                with suppress(Exception):
                    gated_reply = await intent_classifier.craft_money_request_reply(
                        text,
                        stage="gate_before_unlock",
                        qualified=False,
                        tier_amount=None,
                    )
                    if isinstance(gated_reply, str) and gated_reply.strip():
                        return gated_reply
            return MONEY_GATE_BEFORE_UNLOCK
        return await _handle_money_request(sender_phone, text, convo_history, reward_tier)

    if money_request_context.get("stage") == "awaiting_details":
        if _looks_like_money_request_details(text) and reward_tier:
            return await _handle_money_request(sender_phone, text, convo_history, reward_tier)
        await _clear_money_request_context(sender_phone)
    elif money_request_context.get("stage") in {"roasted", "complaining"}:
        await _clear_money_request_context(sender_phone)

    if parsed.intent == "off_topic":
        # If the user just hit a wallet shortfall on their claim, route
        # follow-up off-topic chatter through the wallet-empty crafter
        # in `followup` mode. Without this, the off-topic crafter would
        # cheerfully say "your ₦300 reward is waiting, drop network and
        # number", which directly contradicts the wallet-empty reply we
        # just sent (live transcript: "ahah how did the vault empty?"
        # → bot replies "your ₦300 reward is waiting"). The crafter
        # acknowledges the funding gap and reassures the tier is held.
        wallet_empty_ctx = await _get_wallet_empty_context(sender_phone)
        if wallet_empty_ctx and reward_tier:
            with suppress(Exception):
                followup_reply = await _craft_wallet_empty_or_static(
                    sender_phone=sender_phone,
                    user_message=text,
                    requested_amount=float(wallet_empty_ctx.get("amount", reward_tier)),
                    tier_amount=int(wallet_empty_ctx.get("tier", reward_tier)),
                    wallet_balance=float(wallet_empty_ctx.get("wallet_balance", 0.0)),
                    product_type=wallet_empty_ctx.get("kind"),
                    mode="followup",
                    requested_item=wallet_empty_ctx.get("requested_text"),
                    persist_context=False,
                )
                if isinstance(followup_reply, str) and followup_reply.strip():
                    return followup_reply

        # Tone-match the off-topic reply to whatever the user actually said
        # (gym update, "are you real", post-prank vexing, sweet message,
        # abusive line, etc.) instead of always firing the same fixed
        # template. The LLM also handles the qualified-user banter-recovery
        # branch, so we collapse both legacy paths into a single call.
        if intent_classifier is not None:
            with suppress(Exception):
                emotion_reply = await intent_classifier.craft_off_topic_reply(
                    text,
                    qualified=bool(reward_tier),
                    tier_amount=reward_tier,
                )
                if isinstance(emotion_reply, str) and emotion_reply.strip():
                    return emotion_reply

        if reward_tier and _is_reward_banter(text.lower()):
            return random.choice(BANTER_RECOVERY_RESPONSES).format(tier=reward_tier)

        return random.choice(OFF_TOPIC_RESPONSES)

    # 5. Giveaway paused?
    if not giveaway_active:
        return GIVEAWAY_PAUSED

    # 6. User has already claimed their gift
    if gift_claimed:
        return GIFT_ALREADY_CLAIMED

    # 7. User has NOT unlocked a reward tier: must send a spin pitch
    if not reward_tier:
        if parsed.intent in ("spin_pitch", "worker_tribute"):
            return await handle_worker_tribute(user_id, sender_phone, text, message_id, name)

        if parsed.intent in ("airtime_purchase", "data_purchase"):
            if _looks_like_unqualified_pitch_reason(text):
                logger.info(
                    "Unqualified airtime/data reason routed as spin pitch for %s | %s",
                    sender_phone, text[:80],
                )
                return await handle_worker_tribute(
                    user_id, sender_phone, text, message_id, name,
                )
            return TRIBUTE_PROMPT_FOR_UNQUALIFIED

        first = name.split()[0] if name else None
        prefix = f"{first}, send" if first and random.random() < 0.5 else "Send"
        return (
            f"{prefix} one funny, honest, or dramatic reason why you need airtime/data "
            "to unlock the raffle wheel! 🎉"
        )

    # 8. User HAS a reward tier: handle their gift request (bait-and-roast)
    if parsed.intent in ("airtime_purchase", "data_purchase"):
        # Don't trust the LLM when the user message is ambiguous between
        # airtime and data (e.g. "200 naira, airtel" with no airtime/data
        # keyword). The LLM defaults to airtime, which then triggers an
        # overclaim roast for what was actually a data request. Only trust
        # the inference when the user used an explicit product keyword,
        # the previous bot message clearly committed to one product, OR
        # we already saved a purchase context with a kind.
        if (
            not _has_explicit_product_keyword(text)
            and parsed.raw_response != "deterministic_reward_claim_details"
        ):
            ctx_kind = (purchase_context or {}).get("kind")
            inferred_product = _infer_product_from_history(convo_history)
            if ctx_kind not in ("airtime", "data") and inferred_product is None:
                logger.info(
                    "Ambiguous product gate hit for %s (intent=%s, text=%r)",
                    sender_phone, parsed.intent, text[:60],
                )
                return AMBIGUOUS_PRODUCT_PROMPT

    if parsed.intent == "airtime_purchase":
        return await handle_airtime_purchase(
            user_id, sender_phone, parsed, message_id, text=text,
            reward_tier=reward_tier, purchase_context=purchase_context,
        )

    if parsed.intent == "data_purchase":
        return await handle_data_purchase(
            user_id, sender_phone, parsed, message_id, text=text, reward_tier=reward_tier,
            purchase_context=purchase_context, convo_history=convo_history,
        )

    if parsed.intent in ("spin_pitch", "worker_tribute"):
        return await _craft_qualified_repitch_or_static(
            user_message=text,
            reward_tier=int(reward_tier),
        )

    return CONFUSED_RESPONSE


# ── Spin Pitch Handler ───────────────────────────────────────────────────────

async def handle_worker_tribute(
    user_id: int,
    sender_phone: str,
    wish_text: str,
    message_id: Optional[str] = None,
    display_name: Optional[str] = None,
) -> str:
    """Score a spin pitch. Only strong pitches unlock the raffle wheel."""
    if not intent_classifier or not wish_store or not user_store or not config_store:
        return "Something went wrong. Try again in a moment."
    if not giveaway_engine:
        return "Something went wrong. Try again in a moment."

    config = await config_store.get_config()
    unlock_threshold = float(config.get("reward_unlock_threshold", 0.85))

    # Pull prior attempts BEFORE recording this turn so the
    # anti-regression floor compares against the user's established
    # baseline (without leaking the just-scored value into the floor).
    prior_attempts = await wish_store.get_attempts(user_id, limit=3)
    prior_scores = [float(a.get("score", 0)) for a in prior_attempts]

    wish_result = await intent_classifier.score_spin_pitch(wish_text)
    raw_score = wish_result.score
    score = _apply_anti_regression_floor(
        raw_score=raw_score,
        prior_scores=prior_scores,
        unlock_threshold=unlock_threshold,
        sender_phone=sender_phone,
    )
    passed = _meets_unlock_threshold(score, unlock_threshold)

    await wish_store.record_tribute(
        user_id=user_id,
        wa_phone=sender_phone,
        message_text=wish_text,
        score=score,
        passed=passed,
        llm_feedback=wish_result.feedback,
        message_id=message_id,
    )

    logger.info(
        "Spin pitch scored: %.2f (raw=%.2f, gate=%.2f, unlocked=%s) for user %s | feedback=%s",
        score, raw_score, unlock_threshold, passed, sender_phone,
        wish_result.feedback[:80] if wish_result.feedback else "",
    )

    attempt_count = await wish_store.count_attempts(user_id)
    # Limit=4 feeds the exhaustion-path mercy unlock (a 4-attempt window).
    # Existing consistency/persistence paths still slice [:3] internally,
    # so they're unaffected by the widening from the original 3.
    recent_attempts = await wish_store.get_attempts(user_id, limit=4)
    recent_scores = [float(a.get("score", 0)) for a in recent_attempts]

    consistent_near_miss_unlock = _should_unlock_on_consistent_near_miss(
        score=score,
        unlock_threshold=unlock_threshold,
        attempt_count=attempt_count,
        recent_scores=recent_scores,
    )

    should_unlock = passed or consistent_near_miss_unlock

    # Resolve the verdict label first so the emotion-aware reply LLM can
    # match the user's tone to the actual outcome (unlock vs near-miss vs low).
    if should_unlock:
        verdict_label = "unlock_pass" if passed else "unlock_near_miss"
    elif score >= 0.50:
        verdict_label = "near_miss"
    else:
        verdict_label = "low"

    # Try to get an LLM-generated, emotion-aware reply that responds to the
    # user's actual pitch tone (sad/funny/honest/dramatic) instead of
    # firing the same hardcoded "😂 FAIR PITCH!" template at everyone.
    # Falls back to "" on LLM failure; callers handle that case.
    emotion_reply = await intent_classifier.craft_pitch_reply(
        pitch_text=wish_text,
        verdict=verdict_label,
        attempt_count=attempt_count,
    )

    if should_unlock:
        # If the spin wheel frontend URL is configured, send a CTA URL button
        # linking to the web-based spinning wheel. The actual tier assignment
        # happens in the POST /api/spin/{token} endpoint.
        base_url = WhatsAppConfig.DASHBOT_BASE_URL
        if base_url and whatsapp_client and redis_client:
            # Mark user as qualified but don't assign tier yet
            await user_store.qualify(user_id)

            spin_token = _generate_flow_token(sender_phone)
            unlock_reason = "direct_score" if passed else "consistent_near_miss"

            # Store the token in Redis so the spin API can validate it
            token_data = json.dumps({
                "wa_phone": sender_phone,
                "user_id": user_id,
                "score": score,
                "created_at": datetime.utcnow().isoformat(),
            })
            await _replace_active_spin_token(sender_phone, spin_token, token_data)

            spin_url = f"{base_url.rstrip('/')}/spin/{spin_token}"
            logger.info(
                "User %s qualified — sending spin wheel URL (reason=%s, score=%.2f, token=%s)",
                sender_phone, unlock_reason, score, spin_token,
            )
            pitch_ack_message = _compose_pitch_unlock_message(
                emotion_reply=emotion_reply,
                score=score,
                display_name=display_name,
                unlock_reason=unlock_reason,
                unlock_threshold=unlock_threshold,
            )

            # Send the pitch ack as its own text bubble FIRST so the response
            # is prominent, then the CTA focuses purely on the spin action.
            with suppress(Exception):
                await whatsapp_client.send_text_message(
                    sender_phone, pitch_ack_message,
                )

            await whatsapp_client.send_cta_url_message(
                to_phone_number=sender_phone,
                header_text="Time to Spin! 🎡",
                body_text=(
                    "Tap below to spin the raffle wheel and lock in "
                    "your reward.\n\n"
                    "One tap. One spin. Then come back here to claim."
                ),
                button_text="Spin to Win!",
                url=spin_url,
                footer_text="DashBot Raffle",
            )
            # Empty string tells process_incoming_message not to send a text
            return ""

        # Fallback (no DASHBOT_BASE_URL / Redis / WhatsApp client): assign tier
        # directly so the user still gets their reward via the text path.
        try:
            tier = await giveaway_engine.assign_tier_to_user(user_id, score)
        except RuntimeError:
            logger.exception("Tier assignment failed for user %s", sender_phone)
            return "Something went wrong. Try again in a moment."

        if tier is None:
            return GiveawayEngine.get_all_tiers_gone_response()

        unlock_reason = "direct_score" if passed else "consistent_near_miss"
        logger.info(
            "User %s unlocked raffle tier ₦%d (reason=%s, score=%.2f, recent_scores=%s)",
            sender_phone, tier, unlock_reason, score, recent_scores[:3],
        )
        return _compose_pitch_unlock_message(
            emotion_reply=emotion_reply,
            score=score,
            display_name=display_name,
            unlock_reason=unlock_reason,
            unlock_threshold=unlock_threshold,
        )

    if score >= 0.50:
        if emotion_reply:
            return _append_pitch_score_footer(
                emotion_reply, score, unlock_threshold, unlocked=False,
            )
        return GiveawayEngine.get_near_miss_response(score, attempt_count)

    if emotion_reply:
        return _append_pitch_score_footer(
            emotion_reply, score, unlock_threshold, unlocked=False,
        )

    feedback = wish_result.feedback or "Give me one playful reason the wheel should open for you."

    if attempt_count <= 1:
        return (
            f"{feedback}\n"
            "Send one funny, honest, or dramatic reason why you need airtime/data."
        )
    elif attempt_count <= 3:
        return (
            f"{feedback}\n"
            f"Attempt #{attempt_count}. You're close! Make the pitch more specific or funny 💪"
        )
    else:
        return (
            f"{feedback}\n"
            f"I see the persistence! Now give the wheel one real reason 💫"
        )


def _append_pitch_score_footer(
    body: str,
    score: float,
    unlock_threshold: float,
    unlocked: bool,
) -> str:
    """Stamp a deterministic score footer onto a pitch reply.

    Guarantees the user always sees the gauge — the LLM is told NOT to
    embed a numeric score in its reply, so this footer is the single
    source of truth for the percentage and the threshold gap. Keeps the
    raffle gamification visible even when the LLM stays purely
    conversational.
    """
    pct = f"{score:.0%}"
    gate = f"{unlock_threshold:.0%}"
    if unlocked:
        footer = f"_Score: {pct} • the wheel has opened_"
    else:
        footer = f"_Score: {pct} • need {gate} to spin_"
    return f"{body.rstrip()}\n\n{footer}"


def _compose_pitch_unlock_message(
    emotion_reply: str,
    score: float,
    display_name: Optional[str],
    unlock_reason: str,
    unlock_threshold: float = 0.85,
) -> str:
    """Build the unlock acknowledgement, preferring the LLM emotion-aware reply.

    When the LLM emotion reply succeeds we use it verbatim and stamp a
    score footer onto it so the gamification stays visible. When the
    LLM call fails (empty string) we fall back to the static
    ``GiveawayEngine.get_reward_unlock_response`` template, which already
    includes the score, so the user still gets a sensible message during
    outages.
    """
    if emotion_reply:
        return _append_pitch_score_footer(
            emotion_reply, score, unlock_threshold, unlocked=True,
        )
    return GiveawayEngine.get_reward_unlock_response(
        score, display_name, unlock_reason,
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

    current_has_purchase_signal = _has_purchase_signal(text)
    bare_airtime_request = _has_explicit_airtime_keyword(text) and not current_has_purchase_signal
    effective_purchase_context = None if bare_airtime_request else purchase_context

    if effective_purchase_context:
        parsed = _apply_airtime_context_hints(parsed, text, effective_purchase_context)

    # Same bare-product guard as data: if the user only typed "airtime"
    # (or "i want airtime", "send me airtime", etc.) with no digit and no
    # network keyword, drop any LLM-filled amount that came from the
    # reward-tier context so the bot asks instead of auto-delivering.
    ctx_backs_amount = bool(
        effective_purchase_context
        and effective_purchase_context.get("kind") == "airtime"
        and isinstance(effective_purchase_context.get("amount"), (int, float))
        and float(effective_purchase_context["amount"]) == parsed.amount
    )
    if (
        parsed.amount is not None
        and not ctx_backs_amount
        and not current_has_purchase_signal
    ):
        logger.info(
            "Bare-product guard dropped airtime amount=%s for %s (text=%r)",
            parsed.amount, sender_phone, text[:40],
        )
        parsed.amount = None

    # Spin-locked amount: the user already won a fixed tier on the wheel,
    # so we never re-ask for an airtime amount. When the message brings
    # purchase details (network/phone/digits), default the amount to the
    # won tier silently and continue to fulfillment.
    if (
        reward_tier
        and parsed.amount is None
        and current_has_purchase_signal
    ):
        parsed.amount = float(reward_tier)

    if parsed.amount is None:
        if reward_tier:
            await _save_purchase_context(
                sender_phone,
                {
                    "kind": "airtime",
                    "amount": float(reward_tier),
                    "saved_at": datetime.utcnow().isoformat(),
                },
            )
            return (
                f"You won *\u20a6{reward_tier:,} airtime*! 🎉\n\n"
                f"Send the *network* and *phone number* and I'll run it."
            )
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

    # Bait-and-roast: check against user's hidden reward tier. The
    # overclaim roast is now tone-matched to the user's actual ask
    # (demanding gets harder, polite gets softer, heartfelt gets
    # solidarity) with the static templates as a fallback.
    if reward_tier and amount > reward_tier:
        return await _craft_overclaim_or_static(
            user_message=text,
            requested_amount=amount,
            actual_tier=reward_tier,
            product_type="airtime",
        )

    max_gift = await config_store.get_max_gift_amount()
    if amount > max_gift:
        return await _craft_overclaim_or_static(
            user_message=text,
            requested_amount=amount,
            actual_tier=reward_tier or int(max_gift),
            product_type="airtime",
        )

    if amount < 50:
        return "Minimum airtime is \u20a650 sha!"

    phone = parsed.phone
    if (
        not phone
        and effective_purchase_context
        and effective_purchase_context.get("kind") == "airtime"
        and isinstance(effective_purchase_context.get("phone"), str)
    ):
        phone = effective_purchase_context["phone"]
    if not phone and _user_means_own_number(text) and sender_phone:
        phone = sender_phone
        logger.info("Inferred sender's own number for airtime claim from %s", sender_phone)
    if not phone:
        return MISSING_PHONE.format(
            amount=f"\u20a6{int(amount)}", network=parsed.network or "MTN", data="1GB"
        )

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
            return await _craft_wallet_empty_or_static(
                sender_phone=sender_phone,
                user_message=text,
                requested_amount=float(amount),
                tier_amount=int(reward_tier or amount),
                wallet_balance=float(wallet_balance),
                product_type="airtime",
                mode="first_attempt",
            )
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
            with suppress(Exception):
                await _clear_purchase_context(sender_phone)
            with suppress(Exception):
                await _clear_wallet_empty_context(sender_phone)
            return (
                f"This airtime was already sent! ✅\n"
                f"\u20a6{amount:,.0f} {network.upper()} to {delivery_phone}"
            )

        with suppress(Exception):
            await config_store.increment_spent(amount)
        with suppress(Exception):
            await user_store.finalize_gift_claim(user_id)
        with suppress(Exception):
            await _clear_purchase_context(sender_phone)
        with suppress(Exception):
            await _clear_wallet_empty_context(sender_phone)

        await _send_win_card_image(
            sender_phone=sender_phone,
            delivery_phone=delivery_phone,
            network=network,
            amount=int(amount),
            product_label="Airtime",
        )

        return (
            f"\u20a6{amount:,.0f} {network.upper()} airtime sent to {delivery_phone}! 🎉\n\n"
            f"Enjoy! It's a DashBot raffle treat from raqibcodes 🎉 Tell your friends to come get theirs too!"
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
    convo_history: Optional[list[dict[str, str]]] = None,
) -> str:
    if not vtu_service or not plans_cache or not config_store or not user_store:
        return random.choice(VTU_ERROR_RESPONSES)

    current_has_purchase_signal = _has_purchase_signal(text)
    bare_data_request = _has_explicit_data_keyword(text) and not current_has_purchase_signal
    effective_purchase_context = None if bare_data_request else purchase_context

    if effective_purchase_context:
        parsed = _apply_data_context_hints(parsed, text, effective_purchase_context)

    _bare = text.strip().lower()
    _bare_networks = {"mtn", "glo", "airtel", "9mobile", "etisalat", "9mob"}
    if _bare in _bare_networks:
        parsed.data_size_mb = None

    # Drop LLM-hallucinated data sizes that the user never actually specified.
    # Real example #1: prior turn was "200 naira" (an amount, no unit), then a
    # bare "mtb" came in and the LLM happily filled data_size_mb=200, which
    # produced a 200MB plan match and a bogus overclaim roast.
    # Real example #2 (Mum2 screenshot): user said only "data" right after
    # unlocking with reward_tier=100. The LLM filled data_size_mb=100 from
    # the ₦100 tier context and the bot delivered 100MB MTN data
    # immediately, never asking for plan/network/phone.
    # Trust the size only if the user wrote it with a unit somewhere
    # recently, OR the saved purchase_context already locked it in.
    ctx_kind = (effective_purchase_context or {}).get("kind")
    ctx_size = (effective_purchase_context or {}).get("data_size_mb")
    ctx_backs_size = (
        ctx_kind == "data"
        and isinstance(ctx_size, int)
        and ctx_size == parsed.data_size_mb
    )

    if (
        parsed.data_size_mb is not None
        and not ctx_backs_size
        and not _user_history_has_explicit_data_size(text, convo_history)
    ):
        logger.info(
            "Dropping unbacked data_size_mb=%s for %s (text=%r)",
            parsed.data_size_mb, sender_phone, text[:60],
        )
        parsed.data_size_mb = None

    # Belt-and-braces: when the current message has no digit AND no network
    # keyword, the user said something like "data" / "i want data" /
    # "send me data". There's literally nothing concrete in this turn to
    # deliver against. Don't let the LLM bypass the question flow with
    # values it pulled out of the reward-tier context.
    if (
        not current_has_purchase_signal
        and not ctx_backs_size
        and parsed.data_size_mb is not None
    ):
        logger.info(
            "Bare-product guard dropped data_size_mb=%s for %s (text=%r)",
            parsed.data_size_mb, sender_phone, text[:40],
        )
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
                # Spin-locked tier: only show plans the user can actually
                # claim with their won amount.
                source_plans = (
                    [p for p in plans if p.amount <= reward_tier]
                    if reward_tier
                    else plans
                )
                display_plans = _get_displayable_data_plans(source_plans, limit=12)
                if display_plans:
                    if reward_tier:
                        await _save_purchase_context(
                            sender_phone,
                            {
                                "kind": "data",
                                "network": network,
                                "saved_at": datetime.utcnow().isoformat(),
                            },
                        )
                    plan_lines = []
                    for p in display_plans:
                        validity = f" ({p.validity_days}d)" if p.validity_days else ""
                        plan_lines.append(
                            f"\u2022 {p.data_amount_display} \u2014 \u20a6{p.amount:,.0f}{validity}"
                        )
                    plans_list = "\n".join(plan_lines)
                    if reward_tier:
                        return (
                            f"You won *\u20a6{reward_tier:,}*. Here are the "
                            f"{network.upper()} data plans you can claim:\n\n"
                            f"{plans_list}\n\n"
                            f"Pick one and send the *phone number*! 😏"
                        )
                    return (
                        f"Here are {network.upper()} data plans:\n\n"
                        f"{plans_list}\n\n"
                        f"Tell me which size! 😏"
                    )
                if reward_tier and plans:
                    # No data plan fits the tier — pivot the user toward
                    # an airtime claim. Save an airtime fallback context
                    # so a follow-up like "oya"/"yes go" continues the
                    # claim instead of looping back to "send the network
                    # and phone". Carry forward the inferred sender phone
                    # if the user already said "use this number" (in this
                    # turn or a prior one cached on the data context).
                    fallback_phone: Optional[str] = None
                    ctx_phone = (
                        effective_purchase_context.get("phone")
                        if effective_purchase_context else None
                    )
                    if isinstance(ctx_phone, str) and ctx_phone:
                        fallback_phone = ctx_phone
                    elif _user_means_own_number(text) and sender_phone:
                        fallback_phone = sender_phone
                        logger.info(
                            "Inferred sender's own number for airtime fallback from %s",
                            sender_phone,
                        )

                    fallback_ctx: dict[str, Any] = {
                        "kind": "airtime",
                        "amount": float(reward_tier),
                        "network": network,
                        "saved_at": datetime.utcnow().isoformat(),
                    }
                    if fallback_phone:
                        fallback_ctx["phone"] = fallback_phone
                    await _save_purchase_context(sender_phone, fallback_ctx)

                    target_line = (
                        f" to *{fallback_phone}*"
                        if fallback_phone else ""
                    )
                    confirm_hint = (
                        "Reply *yes* / *go* and I'll run it." if fallback_phone
                        else "Reply *yes* and drop the phone number."
                    )
                    return (
                        f"No {network.upper()} data plan currently fits your "
                        f"*\u20a6{reward_tier:,}* reward.\n\n"
                        f"Take *\u20a6{reward_tier:,} {network.upper()} airtime*"
                        f"{target_line} instead? 😎\n"
                        f"{confirm_hint}"
                    )
            except Exception:
                pass
        if reward_tier:
            await _save_purchase_context(
                sender_phone,
                {
                    "kind": "data",
                    "saved_at": datetime.utcnow().isoformat(),
                },
            )
            # The user is asking what plans exist (e.g. "what plans do
            # you have", "show me the options"). Acknowledge the
            # question instead of re-emitting the canned "Which
            # network?" — plans are network-specific so we still need
            # the network, but at least admit we heard them.
            if _is_plan_inquiry_question(text):
                return (
                    f"Plans differ by network sha 😏\n\n"
                    f"Pick *MTN*, *Glo*, *Airtel*, or *9mobile* and "
                    f"I'll list the data plans that fit your "
                    f"*\u20a6{reward_tier:,}* tier."
                )
            return (
                f"You won *\u20a6{reward_tier:,} data*! 🎉\n\n"
                "Which network? *MTN*, *Glo*, *Airtel*, or *9mobile*?"
            )
        if _is_plan_inquiry_question(text):
            return (
                "Plans differ by network sha 😏\n\n"
                "Pick *MTN*, *Glo*, *Airtel*, or *9mobile* and I'll "
                "list what's available."
            )
        return (
            "Which network do you want data for?\n\n"
            "\u2022 *MTN*\n\u2022 *Glo*\n\u2022 *Airtel*\n\u2022 *9mobile*"
        )

    target_mb = parsed.data_size_mb

    phone = parsed.phone
    if (
        not phone
        and effective_purchase_context
        and effective_purchase_context.get("kind") == "data"
        and isinstance(effective_purchase_context.get("phone"), str)
    ):
        phone = effective_purchase_context["phone"]
    if not phone and _user_means_own_number(text) and sender_phone:
        phone = sender_phone
        logger.info("Inferred sender's own number for data claim from %s", sender_phone)
    if not phone:
        return MISSING_PHONE.format(
            amount="", network=parsed.network or "MTN", data=f"{target_mb}MB"
        )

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

    # Bait-and-roast: check plan cost against user's hidden reward tier.
    # The roast itself is tone-matched to the user's actual ask. The
    # affordable-plans block is appended deterministically so the user
    # always sees concrete plans they can take instead.
    if reward_tier and selected.amount > reward_tier:
        roast = await _craft_overclaim_or_static(
            user_message=text,
            requested_amount=selected.amount,
            actual_tier=reward_tier,
            product_type="data",
            requested_item=f"{selected.data_amount_display} for \u20a6{selected.amount:,.0f}",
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
            f"No {network.upper()} data plan currently fits ₦{reward_tier:,}.\n\n"
            "Take airtime instead and enjoy am 😎"
        )

    max_gift = await config_store.get_max_gift_amount()
    if selected.amount > max_gift:
        return await _craft_overclaim_or_static(
            user_message=text,
            requested_amount=selected.amount,
            actual_tier=reward_tier or int(max_gift),
            product_type="data",
            requested_item=f"{selected.data_amount_display} for \u20a6{selected.amount:,.0f}",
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
            requested_item = (
                f"\u20a6{selected.amount:,.0f} for {selected.label} {network.upper()} data"
                if getattr(selected, "label", None)
                else None
            )
            return await _craft_wallet_empty_or_static(
                sender_phone=sender_phone,
                user_message=text,
                requested_amount=float(selected.amount),
                tier_amount=int(reward_tier or selected.amount),
                wallet_balance=float(wallet_balance),
                product_type="data",
                mode="first_attempt",
                requested_item=requested_item,
            )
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
            with suppress(Exception):
                await _clear_purchase_context(sender_phone)
            with suppress(Exception):
                await _clear_wallet_empty_context(sender_phone)
            return (
                f"This data was already sent! ✅\n"
                f"{selected.label} {network.upper()} to {delivery_phone}"
            )

        with suppress(Exception):
            await config_store.increment_spent(selected.amount)
        with suppress(Exception):
            await user_store.finalize_gift_claim(user_id)
        with suppress(Exception):
            await _clear_purchase_context(sender_phone)
        with suppress(Exception):
            await _clear_wallet_empty_context(sender_phone)

        data_label = (
            selected.data_amount_display
            if getattr(selected, "data_amount_display", None)
            else selected.label
        )
        await _send_win_card_image(
            sender_phone=sender_phone,
            delivery_phone=delivery_phone,
            network=network,
            amount=int(selected.amount),
            product_label=f"{data_label} Data",
        )

        return (
            f"{selected.label} {network.upper()} data sent to {delivery_phone}! 🎉\n\n"
            f"Enjoy! It's a DashBot raffle treat from raqibcodes 🎉 Tell your friends to come get theirs too!"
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

