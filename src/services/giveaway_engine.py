"""
Giveaway engine for the tiered birthday reward game.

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
                f"LMAOO {ask_text}?? Who told you that's your reward? \U0001f62d\n\n"
                f"DashBot gave you *\u20a6{actual_tier:,}*. Take it or leave it fam! \U0001f480\n\n"
                "Airtime or data? Pick one and tell me the number!"
            ),
            (
                f"Omo see this one \U0001f602\U0001f602 You wan carry the whole birthday!\n\n"
                f"DashBot assigned you *\u20a6{actual_tier:,}*. Still a W though! \U0001f389\n\n"
                "Airtime or data? Just say the word!"
            ),
            (
                f"Hahaha! The audacity \U0001f64f You dey request {ask_text} "
                f"like say na your birthday \U0001f480\n\n"
                f"DashBot assigned you *\u20a6{actual_tier:,}*. Quick quick, airtime or data? \u26a1"
            ),
            # (
            #     f"Bros/Sis you no well o \U0001f602 {ask_text}!!\n\n"
            #     f"If DashBot had that kind money I no go still dey here \U0001f62d\n"
            #     f"Your allocation na *\u20a6{actual_tier:,}*. What you want? \U0001f4b8"
            # ),
            (
                f"{ask_text}?! \U0001f602\U0001f602\U0001f602\n"
                f"No be only you dey chop giveaway ejeh!\n\n"
                f"You got *\u20a6{actual_tier:,}* from DashBot. Airtime or data? \U0001f381"
            ),
            (
                f"Chai! {ask_text} ke? You think say Raqib dey print money? \U0001f5a8\ufe0f\U0001f480\n\n"
                f"Your reward na *\u20a6{actual_tier:,}* from DashBot. Manage am! \U0001f602\n\n"
                "Tell me: airtime or data, and which number?"
            ),
        ]
        return random.choice(roasts)

    @staticmethod
    def get_near_miss_response(score: float, attempt_count: int) -> str:
        """Encourage users who scored 0.60-0.84 to try harder."""
        pct = f"{score:.0%}"
        if attempt_count <= 1:
            responses = [
                (
                    f"Not bad! Score: {pct} \U0001f914\n"
                    "But DashBot needs at least *85%* to unlock rewards \U0001f525\n\n"
                    "Add more spice and try again! \U0001f336\ufe0f"
                ),
                (
                    f"Close close! {pct} is good, but not good ENOUGH \U0001f60f\n\n"
                    "Send a more creative wish! Poem, prayer, freestyle... I believe in you \U0001f4aa"
                ),
            ]
        elif attempt_count <= 3:
            responses = [
                (
                    f"Attempt #{attempt_count}: {pct}. You're getting warm! \U0001f525\n\n"
                    "I need FIRE not warm water. Make it personal! \U0001f3af"
                ),
                (
                    f"{pct} again! You're sooo close \U0001f62b\n\n"
                    "Tip: say something Raqib would screenshot. Go all out! \U0001f4f8"
                ),
            ]
        else:
            responses = [
                (
                    f"{pct}. You're persistent, I respect it \U0001f64f\n\n"
                    'Try something like: "Happy birthday Raqib! Wishing you '
                    'blessings, success, and everything good..." \U0001f31f'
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
                f"\U0001f525\U0001f525\U0001f525 THAT WISH WAS FIRE! Score: {pct}!\n\n"
                f"{name_bit} just unlocked a birthday reward!\n"
                "Request airtime or data, any amount \U0001f60f\U0001f381"
            ),
            (
                f"YOOO {pct}!! Raqib felt that one! \U0001f970\n\n"
                f"{name_bit} earned a reward ticket!\n"
                "Go ahead, request airtime or data \U0001f4b0"
            ),
            (
                f"Score: {pct}! Beautiful! \U0001f389\n\n"
                f"{name_bit} unlocked a reward from Raqib!\n"
                "Tell me what you want, airtime or data? Any amount! \U0001f60f"
            ),
        ]
        return random.choice(responses)

    @staticmethod
    def get_all_tiers_gone_response() -> str:
        """Response when all reward tiers are depleted."""
        return (
            "Omo! All rewards have been claimed! \U0001f62d\n\n"
            "Raqib's giveaway was a MOVIE \U0001f3ac\n"
            "Thanks for celebrating with us! \U0001f382"
        )
