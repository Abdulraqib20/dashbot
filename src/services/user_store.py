"""
User store backed by PostgreSQL.

Manages the `users` table — tracks WhatsApp users through their lifecycle:
first contact → birthday wish → qualification → gift claimed.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from src.services.db import Database

logger = logging.getLogger(__name__)


class UserStore:
    def __init__(self, database: Database) -> None:
        self.db = database

    async def get_or_create(
        self,
        wa_phone: str,
        display_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Look up a user by phone, creating one if they don't exist.

        Always updates `last_active_at`. Returns the full user row as a dict.
        """
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    INSERT INTO users (wa_phone, display_name)
                    VALUES ($1, $2)
                    ON CONFLICT (wa_phone) DO UPDATE
                        SET last_active_at = NOW(),
                            display_name = COALESCE(EXCLUDED.display_name, users.display_name)
                    RETURNING *
                    """,
                    wa_phone,
                    display_name,
                )
                return dict(row)
        except Exception as exc:
            logger.error("Failed to get_or_create user %s: %s", wa_phone, exc, exc_info=True)
            raise

    async def get_by_phone(self, wa_phone: str) -> Optional[dict[str, Any]]:
        """Look up a user by WhatsApp phone number."""
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM users WHERE wa_phone = $1",
                    wa_phone,
                )
                return dict(row) if row else None
        except Exception as exc:
            logger.error("Failed to look up user %s: %s", wa_phone, exc, exc_info=True)
            return None

    async def qualify(self, user_id: int) -> None:
        """Mark a user as qualified (birthday wish accepted)."""
        now = datetime.now(timezone.utc)
        try:
            async with self.db.pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE users
                    SET is_qualified = TRUE, qualified_at = $1
                    WHERE id = $2 AND NOT is_qualified
                    """,
                    now,
                    user_id,
                )
        except Exception as exc:
            logger.error("Failed to qualify user %s: %s", user_id, exc, exc_info=True)
            raise

    async def claim_gift(self, user_id: int) -> None:
        """Mark a user's one-time gift as claimed."""
        updated = await self.finalize_gift_claim(user_id)
        if not updated:
            logger.warning("Claim gift called but user was already claimed: %s", user_id)

    async def reserve_gift_claim(self, user_id: int, lock_seconds: int = 300) -> str:
        """Reserve a short claim lock for one in-flight purchase.

        Returns one of: reserved, already_claimed, in_progress, not_found.
        """
        lock_until = datetime.now(timezone.utc) + timedelta(seconds=lock_seconds)
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    UPDATE users
                    SET claim_lock_until = $1
                    WHERE id = $2
                      AND NOT gift_claimed
                      AND (claim_lock_until IS NULL OR claim_lock_until < NOW())
                    RETURNING id
                    """,
                    lock_until,
                    user_id,
                )
                if row:
                    return "reserved"

                state = await conn.fetchrow(
                    "SELECT gift_claimed, claim_lock_until FROM users WHERE id = $1",
                    user_id,
                )
                if not state:
                    return "not_found"
                if bool(state["gift_claimed"]):
                    return "already_claimed"
                return "in_progress"
        except Exception as exc:
            logger.error("Failed to reserve gift claim for user %s: %s", user_id, exc, exc_info=True)
            raise

    async def finalize_gift_claim(self, user_id: int) -> bool:
        """Finalize an in-flight claim as permanently claimed."""
        now = datetime.now(timezone.utc)
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    UPDATE users
                    SET gift_claimed = TRUE,
                        gift_claimed_at = $1,
                        claim_lock_until = NULL
                    WHERE id = $2 AND NOT gift_claimed
                    RETURNING id
                    """,
                    now,
                    user_id,
                )
                return row is not None
        except Exception as exc:
            logger.error("Failed to finalize gift claim for user %s: %s", user_id, exc, exc_info=True)
            raise

    async def release_gift_claim(self, user_id: int) -> None:
        """Release an in-flight claim lock after a failed purchase."""
        try:
            async with self.db.pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE users
                    SET claim_lock_until = NULL
                    WHERE id = $1 AND NOT gift_claimed
                    """,
                    user_id,
                )
        except Exception as exc:
            logger.error("Failed to release claim lock for user %s: %s", user_id, exc, exc_info=True)
            raise

    async def set_reward_tier(self, user_id: int, tier_amount: int) -> bool:
        """Atomically assign reward tier AND qualify user. Returns True if set."""
        now = datetime.now(timezone.utc)
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    "UPDATE users "
                    "SET reward_tier = $1, is_qualified = TRUE, qualified_at = $2 "
                    "WHERE id = $3 AND reward_tier IS NULL "
                    "RETURNING id",
                    tier_amount,
                    now,
                    user_id,
                )
                return row is not None
        except Exception as exc:
            logger.error("Failed to set reward tier for user %s: %s", user_id, exc, exc_info=True)
            raise

    async def reset_gift(self, user_id: int) -> None:
        """Reset a user's gift_claimed flag (for admin/testing)."""
        try:
            async with self.db.pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE users
                    SET gift_claimed = FALSE, gift_claimed_at = NULL
                    WHERE id = $1
                    """,
                    user_id,
                )
        except Exception as exc:
            logger.error("Failed to reset gift for user %s: %s", user_id, exc, exc_info=True)
            raise

    async def reset_user(self, user_id: int) -> None:
        """Reset a user completely for fresh testing.

        Clears qualification, gift, reward tier, and activity flags.
        Does NOT delete the user row or transaction records.
        """
        try:
            async with self.db.pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE users
                    SET is_qualified  = FALSE,
                        qualified_at  = NULL,
                        gift_claimed  = FALSE,
                        gift_claimed_at = NULL,
                        claim_lock_until = NULL,
                        reward_tier   = NULL
                    WHERE id = $1
                    """,
                    user_id,
                )
            logger.info("Reset user %s to fresh state", user_id)
        except Exception as exc:
            logger.error("Failed to reset user %s: %s", user_id, exc, exc_info=True)
            raise

    async def get_stats(self) -> dict[str, Any]:
        """Aggregate user statistics."""
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT
                        COUNT(*) AS total_users,
                        COUNT(*) FILTER (WHERE is_qualified) AS qualified_users,
                        COUNT(*) FILTER (WHERE gift_claimed) AS gifts_claimed
                    FROM users
                    """
                )
                return dict(row) if row else {}
        except Exception as exc:
            logger.error("Failed to get user stats: %s", exc, exc_info=True)
            return {}
