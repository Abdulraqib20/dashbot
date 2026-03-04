"""
Message store backed by PostgreSQL.

Persists every inbound and outbound WhatsApp message with session grouping.
A new session starts when the gap since the last message exceeds 30 minutes.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone, timedelta
from typing import Any, Optional

from src.services.db import Database

logger = logging.getLogger(__name__)

SESSION_GAP_MINUTES = 30


def _phone_lock_id(wa_phone: str) -> int:
    """Derive a stable advisory lock ID from a phone number."""
    return int(hashlib.md5(wa_phone.encode()).hexdigest()[:15], 16)


class MessageStore:
    def __init__(self, database: Database) -> None:
        self.db = database

    async def get_or_create_session(
        self,
        wa_phone: str,
        user_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Return the active session or create a new one.

        A session is 'active' if its last message was within SESSION_GAP_MINUTES.
        Uses an advisory lock to prevent duplicate sessions under concurrency.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=SESSION_GAP_MINUTES)
        lock_id = _phone_lock_id(wa_phone)
        try:
            async with self.db.pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT pg_advisory_xact_lock($1)", lock_id)

                    row = await conn.fetchrow(
                        """
                        SELECT * FROM conversation_sessions
                        WHERE wa_phone = $1
                          AND last_message_at > $2
                          AND is_active = TRUE
                        ORDER BY last_message_at DESC
                        LIMIT 1
                        """,
                        wa_phone,
                        cutoff,
                    )
                    if row:
                        return dict(row)

                    row = await conn.fetchrow(
                        """
                        INSERT INTO conversation_sessions (wa_phone, user_id)
                        VALUES ($1, $2)
                        RETURNING *
                        """,
                        wa_phone,
                        user_id,
                    )
                    return dict(row)
        except Exception as exc:
            logger.error("Failed to get/create session for %s: %s", wa_phone, exc, exc_info=True)
            raise

    async def update_session_user(self, session_id: int, user_id: int) -> None:
        """Backfill user_id on a session once the user is resolved."""
        try:
            async with self.db.pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE conversation_sessions SET user_id = $1
                    WHERE id = $2 AND user_id IS NULL
                    """,
                    user_id,
                    session_id,
                )
        except Exception as exc:
            logger.error("Failed to update session user: %s", exc, exc_info=True)

    async def record_inbound(
        self,
        session_id: int,
        wa_phone: str,
        content: Optional[str] = None,
        wa_message_id: Optional[str] = None,
        user_id: Optional[int] = None,
        message_type: str = "text",
        intent: Optional[str] = None,
    ) -> dict[str, Any]:
        """Store an incoming user message and bump the session counters."""
        try:
            async with self.db.pool.acquire() as conn:
                async with conn.transaction():
                    row = await conn.fetchrow(
                        """
                        INSERT INTO messages
                            (session_id, user_id, wa_phone, wa_message_id,
                             direction, message_type, content, intent)
                        VALUES ($1, $2, $3, $4, 'inbound', $5, $6, $7)
                        RETURNING *
                        """,
                        session_id,
                        user_id,
                        wa_phone,
                        wa_message_id,
                        message_type,
                        content,
                        intent,
                    )
                    await conn.execute(
                        """
                        UPDATE conversation_sessions
                        SET last_message_at = NOW(),
                            message_count = message_count + 1
                        WHERE id = $1
                        """,
                        session_id,
                    )
                    return dict(row)
        except Exception as exc:
            logger.error("Failed to record inbound message: %s", exc, exc_info=True)
            raise

    async def record_outbound(
        self,
        session_id: int,
        wa_phone: str,
        content: Optional[str] = None,
        user_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Store a bot response message and bump the session counters."""
        try:
            async with self.db.pool.acquire() as conn:
                async with conn.transaction():
                    row = await conn.fetchrow(
                        """
                        INSERT INTO messages
                            (session_id, user_id, wa_phone,
                             direction, message_type, content)
                        VALUES ($1, $2, $3, 'outbound', 'text', $4)
                        RETURNING *
                        """,
                        session_id,
                        user_id,
                        wa_phone,
                        content,
                    )
                    await conn.execute(
                        """
                        UPDATE conversation_sessions
                        SET last_message_at = NOW(),
                            message_count = message_count + 1
                        WHERE id = $1
                        """,
                        session_id,
                    )
                    return dict(row)
        except Exception as exc:
            logger.error("Failed to record outbound message: %s", exc, exc_info=True)
            raise

    async def update_intent(self, message_id: int, intent: str) -> None:
        """Backfill the classified intent on an already-stored inbound message."""
        try:
            async with self.db.pool.acquire() as conn:
                await conn.execute(
                    "UPDATE messages SET intent = $1 WHERE id = $2",
                    intent,
                    message_id,
                )
        except Exception as exc:
            logger.error("Failed to update intent for message %s: %s", message_id, exc, exc_info=True)

    async def close_session(self, session_id: int) -> None:
        """Mark a session as inactive."""
        try:
            async with self.db.pool.acquire() as conn:
                await conn.execute(
                    "UPDATE conversation_sessions SET is_active = FALSE WHERE id = $1",
                    session_id,
                )
        except Exception as exc:
            logger.error("Failed to close session %s: %s", session_id, exc, exc_info=True)

    async def get_session_messages(
        self,
        session_id: int,
    ) -> list[dict[str, Any]]:
        """All messages in a session, chronologically."""
        try:
            async with self.db.pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM messages WHERE session_id = $1 ORDER BY created_at",
                    session_id,
                )
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.error("Failed to fetch session messages: %s", exc, exc_info=True)
            return []

    async def list_user_sessions(
        self,
        wa_phone: str,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Paginated list of sessions for a user, newest first."""
        try:
            async with self.db.pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT * FROM conversation_sessions
                    WHERE wa_phone = $1
                    ORDER BY started_at DESC
                    LIMIT $2 OFFSET $3
                    """,
                    wa_phone,
                    limit,
                    offset,
                )
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.error("Failed to list sessions for %s: %s", wa_phone, exc, exc_info=True)
            return []

    async def get_recent_sessions(
        self,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Recent sessions across all users, newest first, with user info."""
        try:
            async with self.db.pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT cs.*, u.display_name
                    FROM conversation_sessions cs
                    LEFT JOIN users u ON cs.user_id = u.id
                    ORDER BY cs.last_message_at DESC
                    LIMIT $1
                    """,
                    limit,
                )
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.error("Failed to fetch recent sessions: %s", exc, exc_info=True)
            return []

    async def get_user_messages(
        self,
        wa_phone: str,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Paginated messages for a user across all sessions, newest first."""
        try:
            async with self.db.pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT * FROM messages
                    WHERE wa_phone = $1
                    ORDER BY created_at DESC
                    LIMIT $2 OFFSET $3
                    """,
                    wa_phone,
                    limit,
                    offset,
                )
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.error("Failed to fetch messages for %s: %s", wa_phone, exc, exc_info=True)
            return []
