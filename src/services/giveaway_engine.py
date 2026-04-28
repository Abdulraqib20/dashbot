"""
Giveaway engine for the tiered Workers' Day reward game.

Manages tier inventory, weighted random tier assignment, overclaim roast
messages, and near-miss encouragement. Core mechanic: users think they
choose freely, then get roasted when they pick above their hidden tier.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Optional

from src.services.db import Database

logger = logging.getLogger(__name__)

REWARD_SCORE_THRESHOLD = 0.85

SCORE_TIER_BRACKETS: list[tuple[float, list[int]]] = [
    (0.95, [300, 500]),
    (0.90, [200, 300]),
    (0.85, [100, 200]),
]


class GiveawayEngine:
    def __init__(self, database: Database) -> None:
        self.db = database

    def _eligible_tiers_for_score(self, score: float) -> list[int]:
        """Return the tier amounts a given score qualifies for, best bracket first."""
        for threshold, tiers in SCORE_TIER_BRACKETS:
            if score >= threshold:
                return tiers
        return [t for _, t in SCORE_TIER_BRACKETS for t in t]

    async def assign_tier(self, score: float = 0.85) -> Optional[int]:
        """Pick a random tier weighted by remaining inventory, scoped by score bracket.

        Higher scores draw from better tier pools. If the preferred pool is
        exhausted, falls back to lower tiers so no one leaves empty-handed.

        Returns the tier amount (e.g. 200) or None if all tiers are depleted.
        """
        try:
            async with self.db.pool.acquire() as conn:
                all_rows = await conn.fetch(
                    "SELECT tier_amount, remaining_count FROM tier_inventory "
                    "WHERE remaining_count > 0"
                )
                if not all_rows:
                    return None

                available = {r["tier_amount"]: r["remaining_count"] for r in all_rows}
                eligible = self._eligible_tiers_for_score(score)

                # Try preferred bracket first
                pool = [(t, available[t]) for t in eligible if t in available]

                # Fallback: if preferred bracket is empty, draw from any remaining tier
                if not pool:
                    pool = [(r["tier_amount"], r["remaining_count"]) for r in all_rows]

                amounts, weights = zip(*pool)
                chosen = random.choices(amounts, weights=weights, k=1)[0]

                result = await conn.fetchrow(
                    "UPDATE tier_inventory "
                    "SET remaining_count = remaining_count - 1 "
                    "WHERE tier_amount = $1 AND remaining_count > 0 "
                    "RETURNING tier_amount",
                    chosen,
                )
                if result:
                    logger.info("Tier ₦%d assigned (score=%.2f, bracket=%s)", chosen, score, eligible)
                    return chosen

                # Race: someone grabbed it between SELECT and UPDATE — fallback
                fallback = await conn.fetchrow(
                    "UPDATE tier_inventory "
                    "SET remaining_count = remaining_count - 1 "
                    "WHERE tier_amount = ("
                    "  SELECT tier_amount FROM tier_inventory "
                    "  WHERE remaining_count > 0 LIMIT 1 FOR UPDATE SKIP LOCKED"
                    ") "
                    "RETURNING tier_amount",
                )
                if fallback:
                    assigned = fallback["tier_amount"]
                    logger.info("Tier ₦%d assigned (fallback, score=%.2f)", assigned, score)
                    return assigned

                return None
        except Exception as exc:
            logger.error("Failed to assign tier: %s", exc, exc_info=True)
            raise RuntimeError("tier_assignment_failed") from exc

    async def release_tier(self, tier_amount: int) -> None:
        """Return a tier to inventory (e.g. on VTU failure rollback)."""
        try:
            async with self.db.pool.acquire() as conn:
                await conn.execute(
                    "UPDATE tier_inventory "
                    "SET remaining_count = LEAST(remaining_count + 1, total_count) "
                    "WHERE tier_amount = $1",
                    tier_amount,
                )
                logger.info("Tier ₦%d released back to inventory", tier_amount)
        except Exception as exc:
            logger.error("Failed to release tier ₦%d: %s", tier_amount, exc, exc_info=True)

    async def has_available_tiers(self) -> bool:
        """Check if any reward tiers remain."""
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT SUM(remaining_count) AS total FROM tier_inventory"
                )
                return bool(row and row["total"] and row["total"] > 0)
        except Exception:
            return False

    async def get_inventory_status(self) -> list[dict[str, Any]]:
        """Return current tier inventory for admin/debugging."""
        try:
            async with self.db.pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT tier_amount, total_count, remaining_count "
                    "FROM tier_inventory ORDER BY tier_amount"
                )
                return [dict(r) for r in rows]
        except Exception:
            return []

    @staticmethod
    def get_overclaim_roast(
        requested: float,
        actual_tier: int,
        requested_item: Optional[str] = None,
    ) -> str:
        """Return a hilarious roast when user asks above their tier."""
        ask_text = requested_item or f"₦{requested:,.0f}"
        roasts = [
            (
                f"LMAOO {ask_text}?? Who told you that's your reward? 😭\n\n"
                f"DashBot gave you *\u20a6{actual_tier:,}*. Take it or leave it fam! 💀\n\n"
                "Airtime or data? Pick one and tell me the number!"
            ),
            (
                f"Omo see this one 😂😂 You wan carry the whole Workers’ Day!\n\n"
                f"DashBot assigned you *\u20a6{actual_tier:,}*. Still a W though! 🎉\n\n"
                "Airtime or data? Just say the word!"
            ),
            (
                f"Hahaha! The audacity 🙏 You dey request {ask_text} "
                f"like say na you organise Workers' Day 💀\n\n"
                f"DashBot assigned you *\u20a6{actual_tier:,}*. Quick quick, airtime or data? ⚡"
            ),
            (
                f"{ask_text}?! 😂😂😂\n"
                f"No be only you dey chop giveaway ejeh!\n\n"
                f"You got *\u20a6{actual_tier:,}* from DashBot. Airtime or data?"
            ),
            (
                f"Chai! {ask_text} ke? You think say DashBot dey print money for Workers' Day? 🖨️💀\n\n"
                f"Your reward na *\u20a6{actual_tier:,}* from DashBot. Manage am! 😂\n\n"
                "Tell me: airtime or data, and which number?"
            ),
        ]
        return random.choice(roasts)

    @staticmethod
    def get_near_miss_response(score: float, attempt_count: int) -> str:
        """Encourage users who scored 0.50-0.84 to try harder."""
        pct = f"{score:.0%}"
        if attempt_count <= 1:
            responses = [
                (
                    f"Not bad! Score: {pct} 🤔\n"
                    "But DashBot needs at least *85%* to unlock rewards 🔥\n\n"
                    "Name a real person and describe their hard work!"
                ),
                (
                    f"Close close! {pct} is good, but not good ENOUGH 😏\n\n"
                    "Make it more original! Tell a story about someone whose hard work you truly appreciate! 💪"
                ),
            ]
        elif attempt_count <= 3:
            responses = [
                (
                    f"Attempt #{attempt_count}: {pct}. You're getting warm! 🔥\n\n"
                    "I need FIRE not warm water. Make it personal and heartfelt about a real person!"
                ),
                (
                    f"{pct} again! You're sooo close 😫\n\n"
                    "Tip: describe someone’s daily struggle and sacrifice — that’s what Workers’ Day is about! 📸"
                ),
            ]
        else:
            responses = [
                (
                    f"{pct}. You're persistent, I respect it 🙏\n\n"
                    "Think of one person — maybe a parent, teacher, or security guard — "
                    "and write a genuine message about their hard work and what it means to you. "
                    "That's the spirit! 🌟"
                ),
            ]
        return random.choice(responses)

    @staticmethod
    def get_reward_unlock_response(score: float, display_name: Optional[str] = None) -> str:
        """Celebrate when user hits 85%+ and unlocks a reward."""
        pct = f"{score:.0%}"
        first = display_name.split()[0] if display_name else None
        name_bit = f"{first}, you" if first else "You"

        responses = [
            (
                f"🔥🔥🔥 THAT TRIBUTE WAS FIRE! Score: {pct}!\n\n"
                f"{name_bit} just unlocked a Workers’ Day reward!\n"
                "Request airtime, data or even money, any amount 😏🎁"
            ),
            (
                f"YOOO {pct}!! That hardworking person felt that one! 🥰\n\n"
                f"{name_bit} earned a Workers’ Day reward ticket!\n"
                "Go ahead, request airtime, data or even money 💰"
            ),
            (
                f"Score: {pct}! Beautiful! 🎉\n\n"
                f"{name_bit} unlocked a Workers’ Day reward!\n"
                "Tell me what you want, airtime, data or even money? Any amount! 😏"
            ),
        ]
        return random.choice(responses)

    @staticmethod
    def get_all_tiers_gone_response() -> str:
        """Response when all reward tiers are depleted."""
        return (
            "Omo! All Workers' Day rewards have been claimed! 😭\n\n"
            "This Workers' Day giveaway was a MOVIE 🎬\n"
            "Thanks for celebrating with us! ✊"
        )
