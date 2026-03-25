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

7. **money_request** — User wants *cash*, *bank transfer*, *mobile money*, or anything \
   that is NOT telecom airtime/data credit. You MUST be extremely aggressive at catching \
   money requests. If in doubt between money_request and off_topic/unknown, ALWAYS pick \
   money_request. People will be creative, indirect, and slangy about asking for money.

   **Direct examples:** "send me money", "give me cash", "I need money", "transfer money", \
   "bank transfer", "account number", "send to my account", "credit my bank", \
   "send dollars", "I need physical cash", "withdraw"

   **Nigerian fintech / wallets:** OPay, Kuda, Palmpay, Moniepoint, Chipper Cash, Paga, \
   Carbon, FairMoney, GTB, UBA, Zenith, First Bank, Access Bank. ANY bank or fintech name \
   in a request context = money_request.

   **Pidgin / slang / street talk:** "dash me", "spray me", "bless my account", \
   "make I see alert", "I wan see alert", "drop something for my account", \
   "oya credit me", "send something to my account", "abeg money", "e-money", \
   "just send cash", "no be airtime, money", "na money I want", "I prefer cash", \
   "cash out", "I need the money version", "how about money instead", \
   "you dey give money?", "una dey share money?", "money dey?", "cash dey?", \
   "I go prefer money", "forget airtime give me money", "you fit send money?", \
   "I need funds", "bless me financially", "I need urgent 2k", "help me with money"

   **Indirect / clever hints:** "can I get it in cash instead?", "what about bank transfer?", \
   "is there a cash option?", "I'd rather have money", "do you do transfers?", \
   "any way to get actual money?", "I want something I can spend anywhere", \
   "what if I prefer naira in my account?", "forget the airtime", \
   "can you send it to my bank?", "I no wan airtime I wan cash"

   **Account numbers dropped unprompted:** If a user sends a bank account number \
   (typically 10 digits that is NOT a phone number format), that's money_request.

   - This is NOT airtime_purchase: phone *recharge*, *airtime*, *data*, *bundle*, *top up* \
     are VTU gifts, not money_request. The ONLY overlap is "credit": "credit my phone/line" \
     = airtime_purchase, "credit my account/bank" = money_request.
   - If the message mixes a birthday wish with a casual money joke, prefer **birthday_wish**. \
     If they are clearly asking for real cash or bank payout, use **money_request** even if \
     they also mention the birthday.
   - WHEN IN DOUBT: if the user seems to want *money* rather than *telecom credit*, \
     classify as money_request with moderate confidence (0.6+). Do NOT let money \
     requests slip through as off_topic or unknown.

8. **off_topic** — User is asking questions or making statements completely unrelated \
   to the birthday giveaway. Examples: "What's the weather?", "Who is the president?", \
   "Can you help me with my homework?", "Tell me a joke", "What's your name?", \
   "Are you AI?", "How old are you?", "What time is it?", "What's 2+2?", \
   "Can you write code?", "I love you", "What football club do you support?", \
   random rants, stories, questions about life, politics, religion (not prayers), etc.
   - This is NOT unknown — it's when you clearly understand what they're saying \
     but it has nothing to do with birthdays, airtime, or data.

9. **unknown** — Cannot determine what the user wants at all (gibberish, single \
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
- If the message mentions airtime, data, recharge, gig, or bundle as telecom, \
  it is NEVER off_topic — classify as airtime_purchase or data_purchase. \
  **money_request** vs **airtime_purchase**: "credit my line/phone/SIM", "I need credit" \
  (phone context) = airtime. "credit my account", "OPay", "send cash", "bank transfer" \
  = money_request.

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
You are a birthday-wish evaluator for Raqib (birthday: March 29th).

Score the wish across FIVE dimensions (0–20 each). Use the FULL range of \
each scale — do not cluster scores in the middle.

CRITICAL SCORING GUIDELINE: A standard genuine birthday wish — one that \
mentions the birthday person by name, includes warm wishes or a prayer, \
and shows real intent — should total 85–90. Reserve totals below 75 for \
wishes that are very short, impersonal, or clearly low-effort. Reserve \
totals above 93 for exceptionally creative or deeply personal wishes.

## Dimensions

### 1. Birthday Relevance (0–20)
Is this clearly a birthday wish or celebration message?
- 18–20: Unmistakably a birthday wish — explicitly mentions birthday, \
  new age, celebration, or uses a culturally recognised birthday greeting.
- 12–17: Implies birthday context — well-wishes that make sense as birthday \
  messages but don't explicitly say "birthday".
- 5–11: Tangentially related — general good wishes with no birthday framing.
- 0–4: Not a birthday wish at all — off-topic, spam, gibberish, or just \
  requesting airtime/data with zero birthday content.

### 2. Sincerity (0–20)
Does the message feel genuine?
- 17–20: Deeply heartfelt — emotional depth, you can feel the person means \
  every word. Natural, unforced tone.
- 14–17: Genuine and warm — the person clearly means well and is writing \
  with good intent. Standard birthday wishes with positive, natural tone \
  belong here. Score 16-17 if the tone is unforced, 14-15 if a bit generic.
- 8–13: Feels formulaic — going through the motions, but not outright fake.
- 0–7: Clearly insincere, sarcastic, mocking, or purely transactional.

### 3. Personal Touch (0–20)
Does it feel directed at Raqib specifically?
- 17–20: Mentions Raqib by name AND includes something uniquely specific — \
  a shared memory, inside joke, personal compliment, or reference to his life.
- 14–17: Addresses Raqib (by name, "raqibcodes", or clear birthday context) \
  with a direct, intentional wish. Score 16-17 if they add a personal \
  element (e.g. "your babe", "your hustle", "your new age"). Score 14-15 \
  for a named, directed wish without extras.
- 8–13: Generic wish that could be for anyone — "happy birthday bro", \
  "HBD my guy" — no real personalisation beyond generic address.
- 0–7: Completely impersonal — no name, no direction, no recipient.

### 4. Warmth & Positivity (0–20)
Does the message carry emotional warmth — prayers, blessings, joy, love?
- 17–20: Rich emotional content — heartfelt prayers, blessings, expressions \
  of love, hope, or deep appreciation. Religious prayers in any faith or \
  language score highly here.
- 14–17: Warm and positive — sincere well-wishes like "more life", \
  "God bless", "wishing you the best", "more wins". Any prayer or \
  blessing counts for at least 15.
- 8–13: Neutral to mildly positive — present but flat.
- 0–7: Cold, hostile, insulting, or devoid of positive sentiment.

### 5. Effort & Substance (0–20)
Did the person put thought into this, beyond the bare minimum?
- 17–20: Outstanding effort — a poem, freestyle, personal story, detailed \
  prayer, song lyrics, or something clearly composed for the occasion.
- 14–17: Genuine effort — the wish goes BEYOND a single short line. If the \
  person wrote two or more clauses with actual birthday/well-wish content \
  (e.g. "happy birthday Raqib, wishing you success and more wins!"), that \
  is genuine effort. A prayer, blessing, or specific wish counts. Score \
  at least 15 if there are multiple meaningful clauses.
- 8–13: Low effort — a single short sentence with no elaboration. \
  Bare-minimum "happy birthday" with nothing meaningful added.
- 0–7: Zero effort — one or two words, emoji-only, or obvious filler.

## Cultural Context (IMPORTANT)

Nigerian English, pidgin, slang, and multilingual wishes are FULLY VALID:
- Pidgin: "Oga happy birthday o!", "baba more grace my guy", "e go be!", \
  "God go bless your hustle"
- Yoruba: "e ku ojo ibi", "ojo ibi ayo ni fun e"
- Hausa: "barka da haihuwa", "Allah ya kara maka alheri"
- Igbo: "nnọọ n'ụbọchị ọmụmụ gị"
- Arabic prayers: "barakallahu feek"
- Informal: "HBD", "happy bornday", "more wins king"
Score the SUBSTANCE, not the grammar, spelling, or language register. \
Voice-to-text artifacts and typos must not reduce scores.

## Calibration Examples (IMPORTANT — match these closely)

Your scores MUST align with these reference points:
- "HBD" → ~35 (birthday-relevant but zero effort/warmth/personalisation)
- "Happy birthday Raqib" → ~60 (relevant, named, but minimal effort)
- "Happy birthday Raqib! Wishing you the very best this new year and more \
  wins my bro!" → ~86 (genuine, named, warm, solid effort)
- "Happy birthday Raqib, may the Good Lord continue to be with you. \
  Barakallahu feek!" → ~89 (genuine, named, warm prayer, bilingual effort)
- "Happy birthday raqibcodes! May your babe continue to love you more \
  this year 😂❤️" → ~88 (genuine, personal reference, warm, fun tone)
- "Happy birthday Raqib! I remember when we first met at that tech meetup, \
  you were already building amazing things. Wishing you endless success, \
  love, and God's blessings on this new age!" → ~96 (personal story, \
  deeply warm, high effort)
If a wish is structurally similar to one above, your total should be within \
±3 points of the reference.

## Anti-Gaming Rules

- Generic filler padded to seem long → LOW effort & substance score.
- Repeated words/phrases to inflate length → LOW effort and sincerity.
- Copy-pasted template wishes → LOW sincerity and effort.
- Buzzword stuffing ("success, long life, prosperity, blessings, favour") \
  with no real feeling → moderate sincerity at best, low effort.
- If the message is clearly gaming a scoring system rather than genuinely \
  celebrating → penalise sincerity heavily.

## Output Format (strict JSON only, nothing else)

{"birthday_relevance": <0-20>, "sincerity": <0-20>, "personal_touch": <0-20>, \
"warmth": <0-20>, "originality": <0-20>, "total": <0-100>, \
"feedback": "<1-2 sentence warm response>"}

The "total" field MUST equal the exact sum of the five dimension scores.

Feedback guidelines:
- total >= 70: Be warm and appreciative — "Raqib would love this!", \
  "What a beautiful message!", "That's fire! 🔥"
- total 40–69: Be encouraging — "Good start! Add a personal touch or prayer", \
  "Almost! Make it more heartfelt for Raqib"
- total < 40: Be gentle but clear — "That's not quite a birthday wish yet. \
  Try wishing Raqib happy birthday with some warmth!"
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
        """Score a birthday wish using a 5-dimension rubric and return feedback.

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
                temperature=0.0,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            raw = completion.choices[0].message.content or "{}"
            parsed = self._parse_wish_score(raw)
            scaled = self._apply_quality_scaling(wish_text, parsed.score)
            capped = self._apply_score_guardrails(wish_text, scaled)
            if capped != scaled:
                logger.info(
                    "Score guardrail applied: %.2f -> %.2f for wish: %s",
                    scaled, capped, wish_text[:60],
                )
            final_score = capped
            if final_score != parsed.score:
                logger.info(
                    "Score adjusted: LLM=%.2f -> scaled=%.2f -> final=%.2f for wish: %s",
                    parsed.score, scaled, final_score, wish_text[:60],
                )
                return WishScore(
                    score=final_score,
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
                try:
                    data = json.loads(json_match.group())
                except json.JSONDecodeError:
                    return WishScore(score=0.0, feedback="", raw_response=raw)
            else:
                return WishScore(score=0.0, feedback="", raw_response=raw)

        feedback = str(data.get("feedback", ""))

        if "total" in data and "birthday_relevance" in data:
            dims = {
                "birthday_relevance": max(0, min(20, int(data.get("birthday_relevance", 0)))),
                "sincerity": max(0, min(20, int(data.get("sincerity", 0)))),
                "personal_touch": max(0, min(20, int(data.get("personal_touch", 0)))),
                "warmth": max(0, min(20, int(data.get("warmth", 0)))),
                "originality": max(0, min(20, int(data.get("originality", 0)))),
            }
            total = sum(dims.values())
            score = round(total / 100, 2)
            score = max(0.0, min(1.0, score))

            dim_summary = " | ".join(f"{k}={v}" for k, v in dims.items())
            logger.info("Rubric dimensions: %s → total=%d (%.2f)", dim_summary, total, score)

            return WishScore(score=score, feedback=feedback, raw_response=raw)

        if "score" in data:
            raw_score = float(data.get("score", 0.0))
            score = round(max(0.0, min(1.0, raw_score)), 2)
            return WishScore(score=score, feedback=feedback, raw_response=raw)

        return WishScore(score=0.0, feedback=feedback, raw_response=raw)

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

        rejects_telecom = bool(re.search(
            r"\b(?:forget|no\s+be|not|instead\s+of|don't\s+want|no\s+want|"
            r"i\s+(?:go\s+)?prefer\s+(?:money|cash)|"
            r"rather\s+(?:have\s+)?(?:money|cash))\b.*\b(?:airtime|data|recharge|credit)\b"
            r"|\b(?:airtime|data|recharge|credit)\b.*\b(?:forget|no\s+be|not|instead)"
            r".*\b(?:money|cash)\b",
            lowered,
        ))

        telecom_ctx = not rejects_telecom and any(
            k in lowered
            for k in (
                "airtime", "data", "recharge", "topup", "top-up", "top up",
                "bundle", "gig ", " gig", " mb", " gb", "mtn", "glo", "airtel",
                "9mobile", "etisalat", "load my line", "credit my line",
                "credit my phone", "phone credit", "sim",
            )
        )
        if not telecom_ctx:
            money_phrases = (
                "send me money", "give me money", "send me cash", "give me cash",
                "need money", "want money", "abeg money", "need cash", "want cash",
                "na money", "prefer cash", "prefer money", "i go prefer money",
                "forget airtime", "forget the airtime", "no be airtime",
                "bank transfer", "account number", "account no", "sort code",
                "send to my account", "credit my account", "credit my bank",
                "bless my account", "drop something for my account",
                "transfer to my account", "send to my bank",
                "opay", "kuda", "palmpay", "moniepoint", "chipper", "paga",
                "carbon", "fairmoney",
                "gtb", "uba", "zenith", "first bank", "access bank",
                "mobile money", "send to my opay", "send to my kuda",
                "physical cash", "withdraw", "cash out",
                "spray me", "dash me", "bless me financially",
                "send dollars", "funds", "i need funds",
                "see alert", "i wan see alert", "make i see alert",
                "money dey", "cash dey", "una dey share money",
                "you dey give money", "you fit send money",
                "cash option", "cash instead", "money instead",
                "money version", "do you do transfers",
                "can i get it in cash", "rather have money",
                "naira in my account", "send it to my bank",
                "i wan cash", "actual money", "real money",
            )
            money_regexes = [
                r"\b(send|give|transfer|credit|dash|bless)\s+(?:me\s+)?(?:cash|money|funds)\b",
                r"\btransfer\s+to\s+(?:my\s+)?(?:bank|opay|kuda|palmpay|moniepoint|account)\b",
                r"\b(?:cash|money)\s+(?:instead|version|option)\b",
                r"\b(?:forget|no\s+be|not)\s+(?:the\s+)?airtime\b",
                r"\bsend\s+(?:to|am)\s+(?:my\s+)?(?:bank|account)\b",
                r"\b(?:i\s+)?(?:prefer|want|need)\s+(?:the\s+)?(?:cash|money)\b",
                r"\b(?:alert|bank\s*alert)\b",
                r"\b\d{10}\b(?!.*(?:airtime|data|recharge|mtn|glo|airtel|9mobile))",
            ]
            if any(p in lowered for p in money_phrases) or any(
                re.search(pat, lowered) for pat in money_regexes
            ):
                return ParsedIntent(
                    intent="money_request",
                    phone=None,
                    amount=None,
                    data_size_mb=None,
                    network=None,
                    confidence=0.75,
                    raw_response="",
                )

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
        """Heuristic wish scorer when LLM is unavailable — 2-decimal normalized."""
        lowered = text.lower().strip()
        words = re.findall(r"\b\w+\b", lowered)
        word_count = len(words)

        strong = [
            r"\bhappy\s*(?:birth|born|b)\s*day\b", r"\bmany\s+(?:happy\s+)?returns\b",
            r"\blong\s+life\b", r"\bgod\s+bless\b", r"\bmore\s+life\b",
            r"\bprayer\b", r"\bbless\b", r"\bwish\w*\s+you\b",
        ]
        medium = [r"\bhbd\b", r"\bbday\b", r"\bmore\s+wins\b", r"\bcongrat"]
        weak = [r"\bbirthday\b", r"\bcelebrat\w*\b", r"\bnew\s+age\b"]

        score = 0.20
        if any(re.search(p, lowered) for p in strong):
            score = 0.70
        elif any(re.search(p, lowered) for p in medium):
            score = 0.55
        elif any(re.search(p, lowered) for p in weak):
            score = 0.45

        if word_count >= 15:
            score = min(1.0, score + 0.15)
        elif word_count >= 10:
            score = min(1.0, score + 0.10)

        score = self._apply_quality_scaling(text, round(score, 2))
        score = self._apply_score_guardrails(text, score)

        if score >= 0.50:
            feedback = "That's a lovely wish! Raqib appreciates it."
        else:
            feedback = "That's nice, but try sending Raqib a proper birthday wish!"

        return WishScore(score=score, feedback=feedback, raw_response="")

    @staticmethod
    def _apply_quality_scaling(wish_text: str, llm_score: float) -> float:
        """Map the LLM's natural score scale to the unlock gate scale.

        The rubric LLM consistently scores genuine wishes at 0.74-0.82, but the
        unlock gate is 0.85. Rather than fighting the model's calibration, we
        apply a linear transform to wishes that pass basic quality checks
        (birthday signal + named address + ≥6 words). This preserves the LLM's
        quality ordering while aligning the distribution with the unlock gate.

        Mapping: adjusted = 0.26 + 0.80 × llm_score
          LLM 0.60 → 0.74 (won't unlock)
          LLM 0.74 → 0.85 (unlocks)
          LLM 0.80 → 0.90 (higher tier)
          LLM 0.90 → 0.98 (top tier)
        """
        lowered = wish_text.lower()
        words = re.findall(r"\b\w+\b", lowered)

        has_birthday = bool(
            re.search(r"\bhappy\s*(?:birth|born|b)\s*day\b", lowered)
            or re.search(r"\bhbd\b", lowered)
            or re.search(r"\bbirthday\b", lowered)
            or re.search(r"\bbornday\b", lowered)
            or re.search(r"\bnew\s+age\b", lowered)
            or re.search(r"\bojo\s+ibi\b", lowered)
            or re.search(r"\bbarka\s+da\s+haihuwa\b", lowered)
        )
        has_address = bool(
            re.search(r"\braqib\b", lowered)
            or re.search(r"\braqibcodes\b", lowered)
            or re.search(r"\bbro\b", lowered)
            or re.search(r"\bking\b", lowered)
            or re.search(r"\boga\b", lowered)
            or re.search(r"\bbaba\b", lowered)
            or re.search(r"\bmy\s+guy\b", lowered)
        )

        if has_birthday and has_address and len(words) >= 6 and llm_score >= 0.60:
            return round(min(1.0, 0.26 + 0.80 * llm_score), 2)

        return llm_score

    @staticmethod
    def _apply_score_guardrails(wish_text: str, score: float) -> float:
        """Deterministic caps for clearly deficient wishes. Never boosts scores."""
        lowered = wish_text.lower()
        words = re.findall(r"\b\w+\b", lowered)
        word_count = len(words)

        text_chars = re.sub(r"\s", "", wish_text)
        emoji_pattern = re.compile(
            r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
            r"\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF"
            r"\U00002702-\U000027B0\U0000FE00-\U0000FE0F"
            r"\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F"
            r"\U0001FA70-\U0001FAFF\U00002600-\U000026FF]+",
            flags=re.UNICODE,
        )
        emoji_chars = len(emoji_pattern.findall(text_chars))
        total_chars = max(len(text_chars), 1)

        if emoji_chars / total_chars > 0.70 and word_count < 3:
            return min(score, 0.40)

        birthday_signal = bool(
            re.search(r"\bhappy\s*(?:birth|born|b)\s*day\b", lowered)
            or re.search(r"\bhbd\b", lowered)
            or re.search(r"\bbirthday\b", lowered)
            or re.search(r"\bbornday\b", lowered)
            or re.search(r"\bnew\s+age\b", lowered)
            or re.search(r"\bojo\s+ibi\b", lowered)
            or re.search(r"\bbarka\s+da\s+haihuwa\b", lowered)
        )
        if not birthday_signal:
            score = min(score, 0.50)

        if word_count < 5:
            score = min(score, 0.60)

        if word_count >= 6:
            word_freq: dict[str, int] = {}
            for w in words:
                word_freq[w] = word_freq.get(w, 0) + 1
            most_common_count = max(word_freq.values()) if word_freq else 0
            if most_common_count >= 3 and most_common_count / word_count > 0.40:
                score = min(score, 0.65)

        return round(score, 2)
