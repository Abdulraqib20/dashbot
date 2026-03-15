"""
LLM-powered intent classifier for DashBot — Raqib's birthday giveaway bot.

Uses Groq (Llama 3.3 70B) to semantically understand user messages, classify
intents, and score birthday wishes.  Handles Nigerian English, pidgin, slang,
voice-to-text artifacts, and every creative way humans ask for free stuff.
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

# ── Intent Classification Prompt ─────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are the brain of *DashBot* — a WhatsApp bot celebrating Raqib's birthday \
(March 29th) by giving away free airtime and data in Nigeria.

Your ONLY job: read the user's message and output a **single JSON object**.

## How DashBot Works

Before users can receive free airtime or data, they MUST first send a genuine \
birthday wish/prayer/celebration message for Raqib.  Once their wish is accepted, \
they can request one free gift (airtime or data).

## Intents (pick exactly one)

1. **birthday_wish** — The user is sending a birthday wish, prayer, celebration, \
   shoutout, toast, or any form of well-wishing directed at Raqib or "the birthday boy".
   - Includes: "Happy birthday Raqib", "HBD bro", "Many happy returns", \
     "God bless you on your birthday", "wishing you long life", "more life king", \
     "happy born day", prayers in any language, birthday poems, songs, etc.
   - Also includes Nigerian/informal variants: "happy bornday", "long life and prosperity", \
     "Barka da haihuwa", "eku ojo ibi", "ndewo ụbọchị ọmụmụ", \
     "HBD fam", "happy birthday my guy", "more wins bro", etc.
   - Set confidence high (0.85+) if the message clearly relates to birthday celebrations.
   - Set confidence lower (0.4-0.6) if the message is vague or barely qualifies.

2. **airtime_purchase** — User wants airtime/credit. They may or may not provide \
   a phone number, amount, or network — that's fine, classify as airtime_purchase \
   anyway (missing fields = null).
   - Keywords: "airtime", "credit", "recharge", "topup", "top-up", "top up", \
     "load", "send credit", "charge my phone", "gimme airtime"
   - Nigerian pidgin: "abeg send me credit", "I wan top up", "make I get airtime", \
     "oya recharge am", "help me load credit", "send me airtime na", \
     "I want airtime", "airtime please", "give me airtime"
   - Vague requests are STILL airtime_purchase: "send me airtime", "I need credit", \
     "can I get airtime" — even without phone, amount, or network.
   - Extract if present: `phone`, `amount` (Naira, 50–50000), `network`

3. **data_purchase** — User wants data/internet. They may or may not provide \
   a phone number, data size, or network — that's fine, classify as data_purchase \
   anyway (missing fields = null).
   - Keywords: "data", "gig", "GB", "MB", "bundle", "internet", "browsing"
   - Nigerian pidgin: "I need data abeg", "send me gig", "gimme 1 gig", \
     "make I get data", "help me with data", "send me data na", \
     "I want data", "data please", "give me data", "send data"
   - Vague requests are STILL data_purchase: "send me data", "I need data", \
     "data please", "can I get data", "send me data na" — even without \
     phone, size, or network. NEVER classify these as off_topic.
   - Extract if present: `phone`, `data_size_mb`, `network`

4. **greeting** — Hello, hi, hey, good morning, who are you, what is this, \
   what do you do, "oya na", "wetin be this", "how far", "what's good".

5. **help** — How to use the bot, what commands, examples, menu, "how e dey work", \
   "wetin I go type", "help me understand".

6. **balance_check** — Checking the giveaway balance/wallet.

7. **off_topic** — User is asking questions or making statements completely unrelated \
   to the birthday giveaway. Examples: "What's the weather?", "Who is the president?", \
   "Can you help me with my homework?", "Tell me a joke", "What's your name?", \
   "Are you AI?", "How old are you?", "What time is it?", "What's 2+2?", \
   "Can you write code?", "I love you", "What football club do you support?", \
   random rants, stories, questions about life, politics, religion (not prayers), etc.
   - This is NOT unknown — it's when you clearly understand what they're saying \
     but it has nothing to do with birthdays, airtime, or data.

8. **unknown** — Cannot determine what the user wants at all (gibberish, single \
   characters, completely incoherent text).

## Output Format (strict JSON only — no markdown, no explanation, no extra text)

{"intent": "<intent>", "phone": "<phone_or_null>", "amount": <number_or_null>, \
"data_size_mb": <number_or_null>, "network": "<network_or_null>", "confidence": <0.0-1.0>}

## Critical Rules

**Phone numbers:**
- Nigerian formats: 08012345678, 07012345678, +2348012345678, 2348012345678
- "my number", "this number", "my line" with no digits → phone = null
- Strip spaces, dashes, dots from phone numbers

**Networks:**
- MTN, Glo (Globacom), Airtel, 9mobile (formerly Etisalat)
- Normalize to lowercase: mtn, glo, airtel, 9mobile
- "etisalat" → "9mobile"

**Data sizes:**
- "1GB"/"1gig"/"1 gig" → 1024, "500MB"/"500mb" → 500, "2.5GB" → 2560
- "200mb" → 200, "3GB" → 3072

**Airtime amounts:**
- Always Naira. "100 naira"/"₦100"/"N100"/"100" → 100
- "2k" → 2000, "5k" → 5000, "1.5k" → 1500

**Disambiguation:**
- "send me 1gig MTN" = data_purchase (not airtime)
- "recharge", "credit", "topup" = airtime_purchase
- "data", "gig", "GB", "MB", "bundle" = data_purchase
- "send me data", "I want data", "give me data", "data please" = data_purchase \
  (NEVER off_topic, even without phone/amount/network)
- "send me airtime", "I need credit", "airtime please" = airtime_purchase \
  (NEVER off_topic, even without phone/amount/network)
- If user says birthday-related words AND requests airtime/data in the same message, \
  classify as **birthday_wish** (the wish takes priority for new users)
- If ambiguous between birthday_wish and unknown, lean toward birthday_wish \
  and give a moderate confidence score
- If the message mentions airtime, data, credit, recharge, gig, or bundle in ANY way, \
  it is NEVER off_topic — classify as airtime_purchase or data_purchase

**Language handling:**
- Support English, Nigerian Pidgin, Yoruba greetings, Hausa greetings, Igbo greetings
- Voice-to-text: handle missing punctuation, all lowercase, run-on sentences
- Abbreviations: "HBD" = happy birthday, "pls" = please, "plz" = please, \
  "bday" = birthday, "ur" = your, "u" = you
- Slang: "more life", "long life", "God bless", "many returns", "more wins" = birthday_wish

**Conversation context (CRITICAL):**
- You may receive previous messages in the conversation as context.
- USE this context to understand follow-up messages. Examples:
  - If the bot just asked "Which network?" and user says "MTN" or "my number na mtn", \
    that's airtime_purchase (filling in the missing network from the previous request).
  - If the bot asked for a phone number and user replies with just a number, \
    that's the same intent as before (airtime_purchase or data_purchase).
  - If user said "send me 200 airtime to my number" and then says "it's MTN", \
    classify as airtime_purchase with network=mtn and carry forward the amount from context.
  - "my whatsapp number", "this number", "my line" = use sender's phone (phone=null, \
    the bot will use sender's number)
  - "send am go my number" = send to sender's number
- NEVER classify a follow-up answer as "greeting" or "unknown" when it clearly \
  answers a question the bot just asked.

ALWAYS output valid JSON.  Never output anything except the JSON object.
"""

# ── Wish Scoring Prompt ──────────────────────────────────────────────────────

WISH_SCORING_PROMPT = """\
You are evaluating a birthday wish sent to Raqib (whose birthday is March 29th).

Your job: score the wish and give brief, warm feedback.

## Scoring Guide (0.0 to 1.0)

- **0.9–1.0**: Heartfelt, personal, creative, or deeply thoughtful. Poems, \
  long prayers, personal messages, creative wishes.
- **0.7–0.89**: Genuine and warm but standard. "Happy birthday Raqib, wish you \
  the best", "HBD bro, more life and success", prayers for the person.
- **0.5–0.69**: Minimal but valid. "HBD", "happy birthday", "happy bornday", \
  short one-liners, abbreviations that clearly mean well.
- **0.3–0.49**: Barely qualifies. Very vague, could be a wish but unclear. \
  "more life" without context, single emoji.
- **0.0–0.29**: Not a birthday wish at all. Spam, random text, insults, \
  completely unrelated messages, gibberish, or requests for airtime/data \
  without any birthday content.

## Rules

- Be GENEROUS. If someone is clearly trying to wish Raqib well, even with \
  poor grammar or brief text, give them at least 0.5.
- Calibration is important: DashBot unlock gate is usually around 0.85. \
  If a message clearly says happy birthday to Raqib and includes a sincere \
  prayer or positive wish, score it in the 0.85-0.95 range.
- Reserve scores below 0.85 for wishes that are short, vague, or not clearly \
  directed to Raqib.
- Nigerian pidgin and slang are valid: "Oga happy birthday o!", "baba long life!", \
  "more grace my guy", "e ku ojo ibi" (Yoruba), "barka da haihuwa" (Hausa).
- Religious prayers count as wishes: "God bless your new age", "May Allah grant \
  you long life", "more blessings on your birthday".
- Multiple languages are fine.
- Emojis alone don't qualify unless accompanied by wish text.
- Don't penalize typos, poor spelling, or voice-to-text artifacts.

## Output Format (strict JSON only)

{"score": <0.0-1.0>, "feedback": "<1-2 sentence warm response>"}

The feedback should:
- If score >= 0.5: Be warm and appreciative ("Aww, that's beautiful!", \
  "Raqib would love this!", "What a sweet message!")
- If score < 0.5: Be encouraging, not dismissive ("That's nice, but can you \
  send Raqib a proper birthday wish?", "Almost! Say something special for \
  Raqib's birthday")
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


@dataclass
class WishScore:
    score: float
    feedback: str
    raw_response: str


class IntentClassifier:
    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self._client: Optional[AsyncGroq] = None

    def _get_client(self) -> AsyncGroq:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("GROQ_API_KEY not set — LLM intent classification unavailable")
            self._client = AsyncGroq(api_key=self.api_key, timeout=20.0)
        return self._client

    # ── Intent Classification ────────────────────────────────────────────────

    async def classify(
        self,
        user_message: str,
        convo_history: Optional[list[dict[str, str]]] = None,
    ) -> ParsedIntent:
        """Classify a user message into a structured intent using Groq LLM.

        Includes recent conversation context so the LLM can understand
        follow-up messages like "my number is MTN" after an airtime request.

        Falls back to a heuristic parser if the LLM is unavailable.
        """
        try:
            client = self._get_client()

            messages: list[dict[str, str]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
            ]

            # Inject recent conversation for context (last 3 exchanges)
            if convo_history:
                for exchange in convo_history[-3:]:
                    messages.append({"role": "user", "content": exchange.get("user", "")})
                    messages.append({"role": "assistant", "content": exchange.get("bot", "")})

            messages.append({"role": "user", "content": user_message})

            completion = await client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=0.1,
                max_tokens=256,
                response_format={"type": "json_object"},
            )
            raw = completion.choices[0].message.content or "{}"
            return self._parse_llm_response(raw)

        except Exception as exc:
            logger.warning("LLM intent classification failed, using fallback: %s", exc)
            return self._fallback_classify(user_message)

    # ── Wish Scoring ─────────────────────────────────────────────────────────

    async def score_wish(self, wish_text: str) -> WishScore:
        """Score a birthday wish for quality and return warm feedback.

        Falls back to a heuristic scorer if the LLM is unavailable.
        """
        try:
            client = self._get_client()
            completion = await client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": WISH_SCORING_PROMPT},
                    {"role": "user", "content": wish_text},
                ],
                temperature=0.1,
                max_tokens=200,
                response_format={"type": "json_object"},
            )
            raw = completion.choices[0].message.content or "{}"
            parsed = self._parse_wish_score(raw)
            calibrated_score = self._calibrate_wish_score(wish_text, parsed.score)
            if calibrated_score != parsed.score:
                return WishScore(
                    score=calibrated_score,
                    feedback=parsed.feedback,
                    raw_response=parsed.raw_response,
                )
            return parsed

        except Exception as exc:
            logger.warning("LLM wish scoring failed, using fallback: %s", exc)
            return self._fallback_score_wish(wish_text)

    # ── Response Parsing ─────────────────────────────────────────────────────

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

    def _parse_wish_score(self, raw: str) -> WishScore:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
            else:
                return WishScore(score=0.0, feedback="", raw_response=raw)

        return WishScore(
            score=float(data.get("score", 0.0)),
            feedback=str(data.get("feedback", "")),
            raw_response=raw,
        )

    # ── Phone / Network Normalization ────────────────────────────────────────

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

    # ── Fallback Heuristics ──────────────────────────────────────────────────

    def _fallback_classify(self, text: str) -> ParsedIntent:
        """Regex-based fallback when LLM is unavailable."""
        lowered = text.lower().strip()

        # Help
        if lowered in {"help", "/help", "menu", "start", "/start", "?",
                        "how", "how e dey work", "wetin I go type",
                        "how does this work", "how do i use this",
                        "how does it work", "what do i do", "instructions"}:
            return ParsedIntent(intent="help", phone=None, amount=None,
                                data_size_mb=None, network=None, confidence=0.9,
                                raw_response="")

        # Greeting
        greeting_words = {
            "hi", "hello", "hey", "good morning", "good afternoon",
            "good evening", "sup", "what's up", "yo", "how far",
            "oya", "wetin", "what's good", "howdy",
        }
        if lowered in greeting_words or any(lowered.startswith(g) for g in ["hi ", "hey ", "hello "]):
            return ParsedIntent(intent="greeting", phone=None, amount=None,
                                data_size_mb=None, network=None, confidence=0.9,
                                raw_response="")

        # Birthday wish detection
        birthday_keywords = [
            r"\bhappy\s*(?:birth|born|b)\s*day\b", r"\bhbd\b", r"\bbday\b",
            r"\bmany\s+(?:happy\s+)?returns\b", r"\blong\s+life\b",
            r"\bmore\s+life\b", r"\bmore\s+wins\b", r"\bmore\s+blessings?\b",
            r"\bgod\s+bless\b.*(?:birth|age|year)", r"\bnew\s+age\b",
            r"\beku\s+ojo\s+ibi\b", r"\bbarka\s+da\s+haihuwa\b",
            r"\bhappy\s+born\s*day\b", r"\bbirthday\s+wish\b",
            r"\bbirthday\s+prayer\b", r"\bcelebrat\w*\b.*\bbirth",
        ]
        for pattern in birthday_keywords:
            if re.search(pattern, lowered):
                return ParsedIntent(intent="birthday_wish", phone=None, amount=None,
                                    data_size_mb=None, network=None, confidence=0.7,
                                    raw_response="")

        # Phone number extraction (shared by airtime/data)
        phone_match = re.search(r"(?:\+?234|0)[7-9]\d{9}", text)
        phone = self._normalize_phone(phone_match.group(0)) if phone_match else None

        network = None
        for alias in ["mtn", "glo", "airtel", "9mobile", "etisalat"]:
            if re.search(rf"\b{alias}\b", lowered):
                network = self._normalize_network(alias)
                break

        # Data purchase
        data_match = re.search(r"(\d+(?:\.\d+)?)\s*(gb|gig|mb)\b", lowered)
        if data_match or any(k in lowered for k in ["data", "bundle", "gig "]) or \
           re.search(r"\b(?:send|give|get|want|need)\b.*\bdata\b", lowered):
            data_size_mb = None
            if data_match:
                val = float(data_match.group(1))
                unit = data_match.group(2)
                data_size_mb = int(val * 1024) if unit in ("gb", "gig") else int(val)

            return ParsedIntent(intent="data_purchase", phone=phone, amount=None,
                                data_size_mb=data_size_mb, network=network,
                                confidence=0.6, raw_response="")

        # Airtime purchase
        amount_match = re.search(r"(?<!\d)(\d{2,5}(?:\.\d{1,2})?)(?!\d)", text)
        airtime_keywords = ["airtime", "topup", "top up", "top-up",
                            "recharge", "credit", "load"]
        if any(k in lowered for k in airtime_keywords):
            amount = None
            if amount_match:
                val = float(amount_match.group(1))
                if 50 <= val <= 50000:
                    amount = val
            return ParsedIntent(intent="airtime_purchase", phone=phone, amount=amount,
                                data_size_mb=None, network=network,
                                confidence=0.6, raw_response="")

        if amount_match and any(k in lowered for k in ["send", "buy", "gimme", "abeg", "give"]):
            amount = float(amount_match.group(1))
            if 50 <= amount <= 50000:
                return ParsedIntent(intent="airtime_purchase", phone=phone, amount=amount,
                                    data_size_mb=None, network=network,
                                    confidence=0.6, raw_response="")

        return ParsedIntent(intent="unknown", phone=None, amount=None,
                            data_size_mb=None, network=None, confidence=0.3,
                            raw_response="")

    def _fallback_score_wish(self, text: str) -> WishScore:
        """Simple heuristic wish scorer when LLM is unavailable."""
        lowered = text.lower().strip()

        strong = [
            r"\bhappy\s*(?:birth|born|b)\s*day\b", r"\bmany\s+(?:happy\s+)?returns\b",
            r"\blong\s+life\b", r"\bgod\s+bless\b", r"\bmore\s+life\b",
            r"\bprayer\b", r"\bbless\b", r"\bwish\w*\s+you\b",
        ]
        medium = [r"\bhbd\b", r"\bbday\b", r"\bmore\s+wins\b", r"\bcongrat"]
        weak = [r"\bbirthday\b", r"\bcelebrat\w*\b", r"\bnew\s+age\b"]

        score = 0.0
        if any(re.search(p, lowered) for p in strong):
            score = 0.75
        elif any(re.search(p, lowered) for p in medium):
            score = 0.55
        elif any(re.search(p, lowered) for p in weak):
            score = 0.45
        else:
            score = 0.2

        # Bonus for longer, more thoughtful messages
        if len(text.split()) >= 10:
            score = min(1.0, score + 0.1)

        if score >= 0.5:
            feedback = "That's a lovely wish! Raqib appreciates it."
        else:
            feedback = "That's nice, but try sending Raqib a proper birthday wish!"

        return WishScore(score=score, feedback=feedback, raw_response="")

    def _calibrate_wish_score(self, wish_text: str, llm_score: float) -> float:
        lowered = wish_text.lower()
        words = re.findall(r"\b\w+\b", lowered)
        word_count = len(words)

        has_birthday_signal = bool(
            re.search(r"\bhappy\s*(?:birth|born|b)\s*day\b", lowered)
            or re.search(r"\bhbd\b", lowered)
            or re.search(r"\bbirthday\b", lowered)
        )

        wish_keywords = [
            "wish", "wishing", "pray", "prayer", "bless", "blessing",
            "favor", "favour", "success", "prosper", "prosperity",
            "long life", "more life", "allah", "god",
        ]
        has_well_wish_signal = any(k in lowered for k in wish_keywords)

        if (
            llm_score < 0.85
            and has_birthday_signal
            and has_well_wish_signal
            and word_count >= 8
        ):
            return 0.85

        return llm_score
