from contextlib import suppress
from datetime import datetime
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

# ── Logging Setup (terminal + file) ────────────────────────────────────────
LOG_DIR = Path(__file__).resolve().parent.parent / "src" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

_app_file_handler = RotatingFileHandler(
    LOG_DIR / "app.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8",
)
_app_file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
_app_file_handler.setLevel(logging.INFO)
logging.getLogger().addHandler(_app_file_handler)

logger = logging.getLogger(__name__)

app = FastAPI(title="Workers' Day Giveaway API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vtuAvailable = False
whatsappAvailable = False
whatsappStartup = None
whatsappShutdown = None
whatsappApp = None

try:
    from flask_app.vtu_routes import router as vtuRouter

    app.include_router(vtuRouter)
    vtuAvailable = True
    logger.info("VTU endpoints registered at /api/v1/vtu")
except Exception as exc:
    logger.error("Failed to register VTU endpoints: %s", exc)

try:
    from flask_app.conversation_routes import (
        router as conversationRouter,
        set_shared_db as setConversationDb,
        close_db as closeConversationDb,
    )

    app.include_router(conversationRouter)
    logger.info("Conversation endpoints registered at /api/v1/conversations")
except Exception as exc:
    setConversationDb = None
    closeConversationDb = None
    logger.error("Failed to register Conversation endpoints: %s", exc)

try:
    from whatsapp.webhook import app as whatsappApp
    from whatsapp.webhook import startup_event as whatsappStartup
    from whatsapp.webhook import shutdown_event as whatsappShutdown

    whatsappAvailable = True
    logger.info("WhatsApp webhook app loaded")
except Exception as exc:
    logger.error("Failed to load WhatsApp webhook app: %s", exc)


@app.on_event("startup")
async def startup_event() -> None:
    if whatsappStartup:
        try:
            await whatsappStartup()
            logger.info("WhatsApp webhook services initialized")
            if setConversationDb:
                from whatsapp.webhook import db as webhookDb
                if webhookDb:
                    setConversationDb(webhookDb)
                    logger.info("Conversation routes sharing webhook DB pool")
        except Exception as exc:
            logger.error("WhatsApp webhook startup failed: %s", exc, exc_info=True)
            raise


@app.on_event("shutdown")
async def shutdown_event() -> None:
    if whatsappShutdown:
        with suppress(Exception):
            await whatsappShutdown()
    if closeConversationDb:
        with suppress(Exception):
            await closeConversationDb()


@app.get("/")
async def root() -> dict:
    return {
        "service": "Workers' Day Giveaway API",
        "status": "running",
        "timestamp": datetime.utcnow().isoformat(),
        "components": {
            "vtu_api": "available" if vtuAvailable else "unavailable",
            "whatsapp_webhook": "available" if whatsappAvailable else "unavailable",
        },
    }


@app.get("/health")
async def health() -> dict:
    healthy = vtuAvailable and whatsappAvailable
    return {
        "status": "healthy" if healthy else "degraded",
        "timestamp": datetime.utcnow().isoformat(),
        "checks": {
            "vtu_router": vtuAvailable,
            "whatsapp_router": whatsappAvailable,
        },
    }


if whatsappApp is not None:
    try:
        app.mount("", whatsappApp)
        logger.info("WhatsApp webhook mounted at /webhook/whatsapp")
    except Exception as exc:
        whatsappAvailable = False
        logger.error("Failed to mount WhatsApp webhook app: %s", exc)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("flask_app.app:app", host="0.0.0.0", port=8000, reload=True)
