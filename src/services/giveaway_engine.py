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
                f"{name_bit} raffle came through. Pick airtime or data and tell me the network and number to send to 😏"
            ),
            # (
            #     f"You won {amount}! 🔥\n\n"
            #     f"{name_bit} reward is locked in. Pick airtime or data and tell me the network and number to send to 😏"
            # ),
            (
                f"The wheel said {amount} and the wheel doesn't lie! 🎡\n\n"
                f"{name_bit} airtime/data of up to {amount} is ready. Tell me the network and number to send to 😏"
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
