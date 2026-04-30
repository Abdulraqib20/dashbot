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

WHEEL_REWARD_TIERS: list[int] = [50, 100, 200, 300, 500, 1000]

TIER_SELECTION_WEIGHTS: dict[int, int] = {
    50: 28,
    100: 26,
    200: 20,
    300: 14,
    500: 8,
    1000: 1,
}


class GiveawayEngine:
    def __init__(self, database: Database) -> None:
        self.db = database

    def _eligible_tiers_for_score(self, score: float) -> list[int]:
        """Return all wheel tiers.

        The score qualifies a user for the wheel; it no longer restricts
        which prize amounts the wheel can land on.
        """
        return WHEEL_REWARD_TIERS.copy()

    async def _remaining_budget(self, conn: Any, exclude_user_id: Optional[int] = None) -> float:
        config = await conn.fetchrow(
            "SELECT total_budget, total_spent FROM giveaway_config WHERE id = 1 FOR UPDATE"
        )
        if not config:
            return 0.0

        reserved_query = (
            "SELECT COALESCE(SUM(reward_tier), 0) AS reserved "
            "FROM users WHERE reward_tier IS NOT NULL AND NOT gift_claimed"
        )
        args: tuple[Any, ...] = ()
        if exclude_user_id is not None:
            reserved_query += " AND id <> $1"
            args = (exclude_user_id,)

        reserved = await conn.fetchval(reserved_query, *args)
        return max(
            0.0,
            float(config["total_budget"] or 0)
            - float(config["total_spent"] or 0)
            - float(reserved or 0),
        )

    def _weighted_pool(
        self,
        available: dict[int, int],
        remaining_budget: float,
        score: float = REWARD_SCORE_THRESHOLD,
    ) -> list[tuple[int, int]]:
        eligible = self._eligible_tiers_for_score(score)
        return [
            (tier, TIER_SELECTION_WEIGHTS.get(tier, 1))
            for tier in eligible
            if tier in available
            and available[tier] > 0
            and tier <= remaining_budget
        ]

    async def assign_tier(self, score: float = 0.85) -> Optional[int]:
        """Pick a budget-aware random tier.

        Returns the tier amount (e.g. 200) or None if all tiers are depleted.
        """
        try:
            async with self.db.pool.acquire() as conn:
                async with conn.transaction():
                    # Serialize reward assignment so budget reservations do not race.
                    await conn.execute("SELECT pg_advisory_xact_lock(42004200)")

                    remaining_budget = await self._remaining_budget(conn)
                    if remaining_budget < min(WHEEL_REWARD_TIERS):
                        return None

                    all_rows = await conn.fetch(
                        "SELECT tier_amount, remaining_count FROM tier_inventory "
                        "WHERE remaining_count > 0 AND tier_amount <= $1",
                        remaining_budget,
                    )
                    if not all_rows:
                        return None

                    available = {r["tier_amount"]: r["remaining_count"] for r in all_rows}
                    pool = self._weighted_pool(available, remaining_budget, score)
                    if not pool:
                        return None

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
                        logger.info(
                            "Tier ₦%d assigned (score=%.2f, remaining_budget=%.2f)",
                            chosen, score, remaining_budget,
                        )
                        return chosen

                return None
        except Exception as exc:
            logger.error("Failed to assign tier: %s", exc, exc_info=True)
            raise RuntimeError("tier_assignment_failed") from exc

    async def assign_tier_to_user(self, user_id: int, score: float = 0.85) -> Optional[int]:
        """Atomically reserve budget, decrement tier cap, and store user tier."""
        try:
            async with self.db.pool.acquire() as conn:
                async with conn.transaction():
                    # Serialize reward assignment so budget reservations do not race.
                    await conn.execute("SELECT pg_advisory_xact_lock(42004200)")

                    user = await conn.fetchrow(
                        "SELECT id, reward_tier, gift_claimed FROM users WHERE id = $1 FOR UPDATE",
                        user_id,
                    )
                    if not user or user["gift_claimed"]:
                        return None
                    if user["reward_tier"] is not None:
                        return int(user["reward_tier"])

                    remaining_budget = await self._remaining_budget(conn, exclude_user_id=user_id)
                    if remaining_budget < min(WHEEL_REWARD_TIERS):
                        return None

                    rows = await conn.fetch(
                        "SELECT tier_amount, remaining_count FROM tier_inventory "
                        "WHERE remaining_count > 0 AND tier_amount <= $1",
                        remaining_budget,
                    )
                    if not rows:
                        return None

                    available = {r["tier_amount"]: r["remaining_count"] for r in rows}
                    pool = self._weighted_pool(available, remaining_budget, score)
                    if not pool:
                        return None

                    amounts, weights = zip(*pool)
                    chosen = random.choices(amounts, weights=weights, k=1)[0]

                    tier_row = await conn.fetchrow(
                        "UPDATE tier_inventory "
                        "SET remaining_count = remaining_count - 1 "
                        "WHERE tier_amount = $1 AND remaining_count > 0 "
                        "RETURNING tier_amount",
                        chosen,
                    )
                    if not tier_row:
                        return None

                    await conn.execute(
                        "UPDATE users "
                        "SET reward_tier = $1, "
                        "is_qualified = TRUE, "
                        "qualified_at = COALESCE(qualified_at, NOW()) "
                        "WHERE id = $2",
                        chosen,
                        user_id,
                    )

                    logger.info(
                        "Tier ₦%d assigned to user %s (score=%.2f, remaining_budget=%.2f)",
                        chosen, user_id, score, remaining_budget,
                    )
                    return chosen
        except Exception as exc:
            logger.error("Failed to assign tier to user %s: %s", user_id, exc, exc_info=True)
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
                remaining_budget = await self._remaining_budget(conn)
                row = await conn.fetchrow(
                    "SELECT SUM(remaining_count) AS total FROM tier_inventory "
                    "WHERE tier_amount <= $1",
                    remaining_budget,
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
        product_type: Optional[str] = None,
    ) -> str:
        """Return a hilarious roast when user asks above their tier."""
        ask_text = requested_item or f"₦{requested:,.0f}"
        product = (product_type or "").strip().lower()
        if product == "airtime":
            followups = [
                f"DashBot can do *\u20a6{actual_tier:,} airtime*. Send the network and phone number!",
                f"Your cap na *\u20a6{actual_tier:,} airtime*. Drop network and number make I run am.",
                f"I fit send *\u20a6{actual_tier:,} airtime* sha. Tell me network and number.",
            ]
        elif product == "data":
            followups = [
                "Pick a data plan inside your cap and send the phone number!",
                "Choose one data option within your reward and drop the number.",
                "I fit do data within your cap. Pick the plan and send number.",
            ]
        else:
            followups = [
                "Airtime or data? Pick one and tell me the number!",
                "Airtime or data? Just say the word!",
                f"You got *\u20a6{actual_tier:,}* from DashBot. Airtime or data?",
                "Tell me: airtime or data, and which number?",
            ]
        roasts = [
            (
                f"LMAOO {ask_text}?? Who told you that's your reward? 😭\n\n"
                f"DashBot gave you *\u20a6{actual_tier:,}*. Take it or leave it fam! 💀\n\n"
                f"{random.choice(followups)}"
            ),
            (
                f"Omo see this one 😂😂 You wan carry the whole Workers’ Day!\n\n"
                f"DashBot assigned you *\u20a6{actual_tier:,}*. Still a W though! 🎉\n\n"
                f"{random.choice(followups)}"
            ),
            (
                f"Hahaha! The audacity 🙏 You dey request {ask_text} "
                f"like say na you organise Workers' Day 💀\n\n"
                f"DashBot assigned you *\u20a6{actual_tier:,}*. {random.choice(followups)} ⚡"
            ),
            (
                f"{ask_text}?! 😂😂😂\n"
                f"No be only you dey chop giveaway ejeh!\n\n"
                f"{random.choice(followups)}"
            ),
            (
                f"Chai! {ask_text} ke? You think say DashBot dey print money for Workers' Day? 🖨️💀\n\n"
                f"Your reward na *\u20a6{actual_tier:,}* from DashBot. Manage am! 😂\n\n"
                f"{random.choice(followups)}"
            ),
        ]
        return random.choice(roasts)

    @staticmethod
    def get_near_miss_response(score: float, attempt_count: int) -> str:
        """Encourage users who scored 0.50-0.84 to try harder.

        Copy is bracketed by score band so mid-band attempts get actionable
        feedback instead of stale "so close" prompts. Attempt count only
        adjusts the persistence-acknowledgement tone for repeat tries.
        """
        pct = f"{score:.0%}"
        persistence_prefix = ""
        if attempt_count >= 4:
            persistence_prefix = "I see you’re not giving up, respect 🙏\n\n"

        if score >= 0.78:
            responses = [
                (
                    f"{persistence_prefix}{pct}! You’re right at the door 😫\n\n"
                    "One more pass: add a specific detail about their daily grind "
                    "(what time they start, what they sacrifice, a memory you have)."
                ),
                (
                    f"{persistence_prefix}So close! {pct} 🔥\n\n"
                    "Drop one concrete moment that shows their hard work, "
                    "and you’re in."
                ),
            ]
        elif score >= 0.65:
            responses = [
                (
                    f"{persistence_prefix}{pct}. Solid, but DashBot wants *85%+* 🔥\n\n"
                    "Add a specific detail: their name, their job, one thing they "
                    "do that you genuinely respect."
                ),
                (
                    f"{persistence_prefix}Score: {pct}. Decent, but make it personal 😌\n\n"
                    "Tell me a small story: what they sacrifice, how their hustle shows up. "
                    "That’s what unlocks the reward."
                ),
            ]
        else:
            responses = [
                (
                    f"{persistence_prefix}Score: {pct}. Your tributes need more meat\n\n"
                    "Pick ONE real hardworking person you know. Name them, say what "
                    "they do, and why you respect their grind. Two sentences is enough."
                ),
                (
                    f"{persistence_prefix}{pct}. You’re still warming up 🔥\n\n"
                    "Forget being fancy. Just answer: who works hard around you, "
                    "what do they do, and what does it mean to you?"
                ),
            ]
        return random.choice(responses)

    @staticmethod
    def get_reward_unlock_response(
        score: float,
        display_name: Optional[str] = None,
        unlock_reason: str = "direct_score",
    ) -> str:
        """Celebrate a reward unlock with copy that matches the unlock reason."""
        pct = f"{score:.0%}"
        first = display_name.split()[0] if display_name else None
        name_bit = f"{first}, you" if first else "You"

        if unlock_reason == "consistent_near_miss":
            responses = [
                (
                    f"{pct}. DashBot has seen the effort, so I’m letting this one pass 🙏\n\n"
                    f"{name_bit} just unlocked a Workers’ Day reward!\n"
                    "Request airtime, data or even money, any amount 😏🎁"
                ),
                (
                    f"{pct}. You kept improving, and that counts 🔥\n\n"
                    f"{name_bit} earned a Workers’ Day reward ticket!\n"
                    "Go ahead, request airtime, data or even money 💰"
                ),
                (
                    f"Score: {pct}. Not the full 85%, but the effort is real 🎉\n\n"
                    f"{name_bit} unlocked a Workers’ Day reward!\n"
                    "Tell me what you want, airtime, data or even money? Any amount! 😏"
                ),
            ]
            return random.choice(responses)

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
    def get_post_spin_celebration(
        tier_amount: int,
        display_name: Optional[str] = None,
    ) -> str:
        """Celebrate a confirmed tier win after the wheel has landed.

        Distinct from ``get_reward_unlock_response``: that one is the pre-spin
        tribute acknowledgement and doesn't know the tier yet. This one is
        sent *after* the user has seen the wheel land on a specific amount,
        so it must (a) name the tier, (b) keep the tier as the cap, and
        (c) tell the user how to claim.
        """
        first = display_name.split()[0] if display_name else None
        name_bit = f"{first}, your" if first else "Your"
        amount = f"₦{tier_amount:,}"

        responses = [
            (
                f"{amount} LOCKED IN! 🎉\n\n"
                f"{name_bit} raffle came through.\n\n"
                f"Airtime or data? Pick one 🥳"
            ),
            (
                f"The wheel said you won {amount} and the wheel doesn't lie! 🎡\n\n"
                f"Airtime or data? Pick one 🥳"
            ),
        ]
        return random.choice(responses)

    @staticmethod
    def get_all_tiers_gone_response() -> str:
        """Response when all reward tiers are depleted."""
        return (
            "Omo! All Workers' Day rewards have been claimed! 😭\n\n"
        )
