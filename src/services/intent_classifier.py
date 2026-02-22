"""
LLM-powered intent classifier for natural language VTU requests.

Uses Groq (Llama 3.3 70B) to semantically understand user messages and extract
structured purchase intents, regardless of how the user phrases their request.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

from groq import AsyncGroq

logger = logging.getLogger(__name__)

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

SYSTEM_PROMPT = """\
You are the intent parser for RaqBlitz — a WhatsApp bot for Raqib's birthday giveaway (March 29th).
Your ONLY job is to read the user's message and output a single JSON object.

Raqib is celebrating his birthday by giving away free airtime and data to anyone
who messages the bot. Users request airtime or data for any Nigerian phone number.

## Possible Intents

1. **airtime_purchase** — user wants airtime sent to a phone number.
   Required fields: `phone`, `amount` (Naira, integer 50–50000), `network` (mtn|glo|airtel|9mobile or null if unknown).

2. **data_purchase** — user wants a data bundle sent to a phone number.
   Required fields: `phone`, `data_size_mb` (integer, e.g. 500 for 500MB, 1024 for 1GB), `network`.

3. **greeting** — user is saying hello, hi, hey, good morning, etc. Also "who are you", "what is this", "what do you do".

4. **help** — user is asking how to use the bot, what commands exist, or wants examples.

5. **balance_check** — user is asking about the giveaway balance.

6. **unknown** — you cannot determine what the user wants.

## Output Format (strict JSON, no markdown, no explanation)

{"intent": "<intent>", "phone": "<phone_or_null>", "amount": <number_or_null>, "data_size_mb": <number_or_null>, "network": "<network_or_null>", "confidence": <0.0-1.0>}

## Rules

- Nigerian phone numbers look like 08012345678, 07012345678, +2348012345678, 234XXXXXXXXXX.
- If the user says "my number" or doesn't provide a phone, set phone to null.
- Networks: MTN, Glo, Airtel, 9mobile (also called Etisalat). Normalize to lowercase.
- Data sizes: "1GB" → 1024, "500MB" → 500, "2.5GB" → 2560, "200mb" → 200.
- Airtime amounts are always in Naira. "100 naira" or "₦100" or "N100" or just "100" → 100.
- If the user says something like "send me 1gig MTN" that's data, not airtime.
- If the user says "recharge", "credit", "topup", "top-up" they mean airtime.
- If the user says "data", "gig", "GB", "MB", "bundle" they mean data.
- Be generous with interpretation — the bot is friendly and wants to help!
- ALWAYS output valid JSON. Never output anything except the JSON object.
"""


@dataclass
class ParsedIntent:
    intent: str
    phone: Optional[str]
    amount: Optional[float]
    data_size_mb: Optional[int]
    network: Optional[str]
    confidence: float
    raw_response: str


class IntentClassifier:
    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self._client: Optional[AsyncGroq] = None

    def _get_client(self) -> AsyncGroq:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("GROQ_API_KEY not set — LLM intent classification unavailable")
            self._client = AsyncGroq(api_key=self.api_key)
        return self._client

    async def classify(self, user_message: str) -> ParsedIntent:
        """
        Classify a user message into a structured intent using Groq LLM.
        Falls back to a heuristic parser if the LLM is unavailable.
        """
        try:
            client = self._get_client()
            completion = await client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.1,
                max_tokens=256,
                response_format={"type": "json_object"},
            )
            raw = completion.choices[0].message.content or "{}"
            return self._parse_llm_response(raw)

        except Exception as exc:
            logger.warning("LLM intent classification failed, using fallback: %s", exc)
            return self._fallback_classify(user_message)

    def _parse_llm_response(self, raw: str) -> ParsedIntent:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
            else:
                return ParsedIntent(
                    intent="unknown", phone=None, amount=None,
                    data_size_mb=None, network=None, confidence=0.0, raw_response=raw,
                )

        phone = data.get("phone")
        if phone:
            phone = self._normalize_phone(str(phone))

        network = data.get("network")
        if network:
            network = self._normalize_network(str(network))

        amount = data.get("amount")
        if amount is not None:
            try:
                amount = float(amount)
            except (ValueError, TypeError):
                amount = None

        data_size_mb = data.get("data_size_mb")
        if data_size_mb is not None:
            try:
                data_size_mb = int(data_size_mb)
            except (ValueError, TypeError):
                data_size_mb = None

        return ParsedIntent(
            intent=str(data.get("intent", "unknown")),
            phone=phone,
            amount=amount,
            data_size_mb=data_size_mb,
            network=network,
            confidence=float(data.get("confidence", 0.5)),
            raw_response=raw,
        )

    @staticmethod
    def _normalize_phone(phone: str) -> str:
        cleaned = re.sub(r"[^\d+]", "", phone)
        if cleaned.startswith("+234"):
            cleaned = "0" + cleaned[4:]
        elif cleaned.startswith("234") and len(cleaned) == 13:
            cleaned = "0" + cleaned[3:]
        return cleaned

    @staticmethod
    def _normalize_network(network: str) -> Optional[str]:
        mapping = {
            "mtn": "mtn",
            "glo": "glo",
            "airtel": "airtel",
            "9mobile": "9mobile",
            "etisalat": "9mobile",
        }
        return mapping.get(network.strip().lower())

    def _fallback_classify(self, text: str) -> ParsedIntent:
        """Regex-based fallback when LLM is unavailable."""
        lowered = text.lower().strip()

        if lowered in {"help", "/help", "menu", "start", "/start", "?"}:
            return ParsedIntent(intent="help", phone=None, amount=None,
                                data_size_mb=None, network=None, confidence=0.9, raw_response="")

        if lowered in {"hi", "hello", "hey", "good morning", "good afternoon",
                        "good evening", "sup", "what's up", "yo"}:
            return ParsedIntent(intent="greeting", phone=None, amount=None,
                                data_size_mb=None, network=None, confidence=0.9, raw_response="")

        phone_match = re.search(r"(?:\+?234|0)[7-9]\d{9}", text)
        phone = self._normalize_phone(phone_match.group(0)) if phone_match else None

        network = None
        for alias in ["mtn", "glo", "airtel", "9mobile", "etisalat"]:
            if re.search(rf"\b{alias}\b", lowered):
                network = self._normalize_network(alias)
                break

        data_match = re.search(r"(\d+(?:\.\d+)?)\s*(gb|mb)\b", lowered)
        if data_match or "data" in lowered or "bundle" in lowered:
            data_size_mb = None
            if data_match:
                val = float(data_match.group(1))
                unit = data_match.group(2)
                data_size_mb = int(val * 1024) if unit == "gb" else int(val)

            return ParsedIntent(intent="data_purchase", phone=phone, amount=None,
                                data_size_mb=data_size_mb, network=network,
                                confidence=0.6, raw_response="")

        amount_match = re.search(r"(?<!\d)(\d{2,5}(?:\.\d{1,2})?)(?!\d)", text)
        if amount_match and any(k in lowered for k in ["airtime", "topup", "top up",
                                                        "recharge", "credit", "send", "buy"]):
            amount = float(amount_match.group(1))
            if 50 <= amount <= 50000:
                return ParsedIntent(intent="airtime_purchase", phone=phone, amount=amount,
                                    data_size_mb=None, network=network,
                                    confidence=0.6, raw_response="")

        return ParsedIntent(intent="unknown", phone=None, amount=None,
                            data_size_mb=None, network=None, confidence=0.3, raw_response="")
