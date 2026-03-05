"""
Giveaway configuration store backed by PostgreSQL.

Manages the `giveaway_config` single-row table — runtime-tunable settings for
the birthday giveaway (kill switch, wish threshold, gift cap, budget tracking).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from src.services.db import Database

logger = logging.getLogger(__name__)


class GiveawayConfigStore:
    def __init__(self, database: Database) -> None:
        self.db = database

    async def get_config(self) -> dict[str, Any]:
        """Read the current giveaway configuration."""
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow("SELECT * FROM giveaway_config WHERE id = 1")
                return dict(row) if row else {}
        except Exception as exc:
            logger.error("Failed to read giveaway config: %s", exc, exc_info=True)
            return {}

    async def is_active(self) -> bool:
        """Check whether the giveaway is currently active."""
        config = await self.get_config()
        return bool(config.get("is_active", False))

    async def get_wish_threshold(self) -> float:
        """Get the minimum LLM score required for a wish to qualify."""
        config = await self.get_config()
        return float(config.get("wish_score_threshold", 0.6))

    async def get_reward_unlock_threshold(self) -> float:
        """Get the score threshold required to unlock a reward tier."""
        config = await self.get_config()
        wish_threshold = float(config.get("wish_score_threshold", 0.6))
        unlock_threshold = float(config.get("reward_unlock_threshold", 0.85))
        return max(wish_threshold, unlock_threshold)

    async def get_max_gift_amount(self) -> float:
        """Get the maximum gift amount per user (₦)."""
        config = await self.get_config()
        return float(config.get("max_gift_amount", 500))

    async def get_budget_remaining(self) -> float:
        """Get the remaining giveaway budget (₦)."""
        config = await self.get_config()
        total = float(config.get("total_budget", 50000))
        spent = float(config.get("total_spent", 0))
        return max(0, total - spent)

    async def increment_spent(self, amount: float) -> bool:
        """Atomically add to total_spent. Returns False if it would exceed the budget."""
        now = datetime.now(timezone.utc)
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    UPDATE giveaway_config
                    SET total_spent = total_spent + $1,
                        updated_at = $2
                    WHERE id = 1
                      AND total_spent + $1 <= total_budget
                    RETURNING total_spent
                    """,
                    amount,
                    now,
                )
                if row is None:
                    logger.warning("Budget exceeded: tried to spend ₦%.2f", amount)
                    return False
                return True
        except Exception as exc:
            logger.error("Failed to increment spent by ₦%.2f: %s", amount, exc, exc_info=True)
            return False

    async def record_successful_spend(self, amount: float) -> bool:
        """Record spend after confirmed VTU success.

        Returns True when spend remains within budget cap. If cap is exceeded due
        to concurrent success events, spend is still recorded and False is returned.
        """
        within_budget = await self.increment_spent(amount)
        if within_budget:
            return True

        now = datetime.now(timezone.utc)
        try:
            async with self.db.pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE giveaway_config
                    SET total_spent = total_spent + $1,
                        updated_at = $2
                    WHERE id = 1
                    """,
                    amount,
                    now,
                )
            logger.warning(
                "Recorded overspend after successful VTU delivery: ₦%.2f", amount,
            )
        except Exception as exc:
            logger.error(
                "Failed to record successful spend of ₦%.2f: %s", amount, exc, exc_info=True,
            )
        return False

    async def update_config(
        self,
        *,
        is_active: Optional[bool] = None,
        wish_score_threshold: Optional[float] = None,
        reward_unlock_threshold: Optional[float] = None,
        max_gift_amount: Optional[float] = None,
        total_budget: Optional[float] = None,
    ) -> dict[str, Any]:
        """Update one or more config fields. Returns the updated config."""
        sets: list[str] = []
        params: list[Any] = []
        idx = 1

        if is_active is not None:
            sets.append(f"is_active = ${idx}")
            params.append(is_active)
            idx += 1
        if wish_score_threshold is not None:
            sets.append(f"wish_score_threshold = ${idx}")
            params.append(wish_score_threshold)
            idx += 1
        if reward_unlock_threshold is not None:
            sets.append(f"reward_unlock_threshold = ${idx}")
            params.append(reward_unlock_threshold)
            idx += 1
        if max_gift_amount is not None:
            sets.append(f"max_gift_amount = ${idx}")
            params.append(max_gift_amount)
            idx += 1
        if total_budget is not None:
            sets.append(f"total_budget = ${idx}")
            params.append(total_budget)
            idx += 1

        if not sets:
            return await self.get_config()

        now = datetime.now(timezone.utc)
        sets.append(f"updated_at = ${idx}")
        params.append(now)

        query = f"UPDATE giveaway_config SET {', '.join(sets)} WHERE id = 1 RETURNING *"

        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(query, *params)
                return dict(row) if row else {}
        except Exception as exc:
            logger.error("Failed to update giveaway config: %s", exc, exc_info=True)
            return {}
