"""
REST API endpoints for browsing WhatsApp conversation sessions and messages.

Shares the webhook's DB pool when available, falling back to a lazy-init pool.
"""

import asyncio
import logging
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query

from src.services.db import Database
from src.services.message_store import MessageStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/conversations", tags=["Conversations"])

_db: Optional[Database] = None
_store: Optional[MessageStore] = None
_init_lock = asyncio.Lock()


def set_shared_db(database: Database) -> None:
    """Allow the main app to inject the shared database instance."""
    global _db, _store
    _db = database
    _store = MessageStore(database)


async def _get_store() -> MessageStore:
    global _db, _store
    if _store is not None:
        return _store
    async with _init_lock:
        if _store is not None:
            return _store
        try:
            _db = Database()
            await _db.init()
            _store = MessageStore(_db)
            return _store
        except Exception as exc:
            logger.error("Failed to init message store: %s", exc, exc_info=True)
            raise HTTPException(status_code=503, detail="Message store unavailable")


async def close_db() -> None:
    """Shut down the module-owned DB pool (no-op if using shared pool)."""
    global _db, _store
    if _db:
        try:
            await _db.close()
        except Exception:
            pass
    _db = None
    _store = None


def _serialize(row: dict[str, Any]) -> dict[str, Any]:
    """Convert datetime values to ISO strings for JSON serialization."""
    out = {}
    for k, v in row.items():
        out[k] = v.isoformat() if isinstance(v, datetime) else v
    return out


@router.get("/recent")
async def recent_sessions(
    limit: int = Query(default=20, ge=1, le=100),
) -> list[dict[str, Any]]:
    """Recent conversation sessions across all users, newest first."""
    store = await _get_store()
    sessions = await store.get_recent_sessions(limit=limit)
    return [_serialize(s) for s in sessions]


@router.get("/{wa_phone}")
async def user_sessions(
    wa_phone: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, Any]]:
    """List conversation sessions for a specific user."""
    store = await _get_store()
    sessions = await store.list_user_sessions(wa_phone, limit=limit, offset=offset)
    return [_serialize(s) for s in sessions]


@router.get("/{wa_phone}/messages")
async def user_messages(
    wa_phone: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, Any]]:
    """All messages for a user across sessions, newest first."""
    store = await _get_store()
    messages = await store.get_user_messages(wa_phone, limit=limit, offset=offset)
    return [_serialize(m) for m in messages]


@router.get("/{wa_phone}/sessions/{session_id}")
async def session_messages(
    wa_phone: str,
    session_id: int,
) -> list[dict[str, Any]]:
    """All messages in a specific session, chronologically."""
    store = await _get_store()
    messages = await store.get_session_messages(session_id)
    if not messages:
        raise HTTPException(status_code=404, detail="Session not found or empty")
    if messages[0]["wa_phone"] != wa_phone:
        raise HTTPException(status_code=404, detail="Session not found for this user")
    return [_serialize(m) for m in messages]
