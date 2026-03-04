"""
Birthday wish store backed by PostgreSQL.

Manages the `birthday_wishes` table — records every wish attempt with its
LLM-assigned score, pass/fail status, and feedback text.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from src.services.db import Database

logger = logging.getLogger(__name__)


class WishStore:
    def __init__(self, database: Database) -> None:
        self.db = database

    async def record_wish(
        self,
        *,
        user_id: int,
        wa_phone: str,
        message_text: str,
        score: float,
        passed: bool,
        llm_feedback: Optional[str] = None,
        message_id: Optional[str] = None,
    ) -> Optional[int]:
        """Insert a birthday wish attempt. Returns the row ID."""
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    INSERT INTO birthday_wishes (
                        user_id, wa_phone, message_text, score,
                        passed, llm_feedback, message_id
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7)
                    RETURNING id
                    """,
                    user_id,
                    wa_phone,
                    message_text,
                    score,
                    passed,
                    llm_feedback,
                    message_id,
                )
                return row["id"] if row else None
        except Exception as exc:
            logger.error("Failed to record wish for user %s: %s", user_id, exc, exc_info=True)
            return None

    async def get_attempts(
        self,
        user_id: int,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Get a user's wish attempts, most recent first."""
        bounded_limit = max(1, min(limit, 100))
        try:
            async with self.db.pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT * FROM birthday_wishes
                    WHERE user_id = $1
                    ORDER BY created_at DESC
                    LIMIT $2
                    """,
                    user_id,
                    bounded_limit,
                )
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.error("Failed to get wishes for user %s: %s", user_id, exc, exc_info=True)
            return []

    async def count_attempts(self, user_id: int) -> int:
        """Count how many wish attempts a user has made."""
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT COUNT(*) AS count FROM birthday_wishes WHERE user_id = $1",
                    user_id,
                )
                return row["count"] if row else 0
        except Exception as exc:
            logger.error("Failed to count wishes for user %s: %s", user_id, exc, exc_info=True)
            return 0

    async def get_stats(self) -> dict[str, Any]:
        """Aggregate wish statistics."""
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT
                        COUNT(*) AS total_wishes,
                        COUNT(*) FILTER (WHERE passed) AS passed_wishes,
                        ROUND(AVG(score)::numeric, 3) AS avg_score,
                        COUNT(DISTINCT user_id) AS unique_wishers
                    FROM birthday_wishes
                    """
                )
                return dict(row) if row else {}
        except Exception as exc:
            logger.error("Failed to get wish stats: %s", exc, exc_info=True)
            return {}
