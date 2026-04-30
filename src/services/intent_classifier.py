"""
LLM-powered intent classifier for DashBot — Workers' Day tribute giveaway bot.

Uses Groq (Llama 3.3 70B) to semantically understand user messages, classify
intents, and score tributes to hardworking people.  Handles Nigerian English,
pidgin, slang, voice-to-text artifacts, and every creative way humans ask for free stuff.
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
You are the brain of *DashBot* — a WhatsApp bot celebrating Workers' Day \
 by giving away free airtime and data to honour hardworking Nigerians.

Your ONLY job: read the user's message and output a **single JSON object**.

## How DashBot Works

Before users can receive free airtime or data, they MUST first send a genuine \
tribute to a hardworking person they know or admire — a parent, teacher, street \
vendor, security guard, colleague, market woman, mama put, mechanic, driver, \
cleaner, nurse, or anyone whose daily grind they respect. Once their tribute \
is accepted, they can request one free gift (airtime or data).

## Intents (pick exactly one)

1. **worker_tribute** — The user is sending a tribute to a hardworking person. \
   This is a heartfelt message honouring someone's labour, dedication, or \
   sacrifice. It names or describes a specific person (or group) and expresses \
   appreciation for their hard work.
   - Includes: "thank you to my mother for waking up at 5am to sell at the \
     market", "shout out to all Nigerian workers", "I appreciate my dad who \
     works two jobs", "respect to every street vendor out there", \
     "happy Workers' Day to every hustler", "my security guard never sleeps \
     on duty, I see you", "God bless the hands of every teacher", \
     "to the cleaners who keep our offices clean, thank you".
   - Nigerian pidgin: "my mama wey dey hustle tireless", "baba na real worker", \
     "oga wey dey work from morning till night", "respect to every naija worker", \
     "I dey hail all the workers for this country", "shout out to my colleagues \
     wey dey grind everyday", "every market woman wey dey carry load for head".
   - Set confidence high (0.85+) if the tribute clearly names a specific \
     person AND describes their work or sacrifice.
   - Set confidence lower (0.4-0.6) if the message is vague (e.g. "I appreciate \
     workers" with no specific person or detail).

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
   "wetin I go type", "help me understand". \
   Also includes "ready to start" type messages that come right after the welcome \
   screen and are asking the bot to nudge them into the next step. \
   - English: "let's get started", "let's go", "I'm ready", "I'm in", "let's do this", \
     "okay let's begin", "ready when you are", "how do I start", "where do I begin". \
   - Pidgin: "oya na", "make we start", "I dey ready", "na to start be this", \
     "how we go take start". \
   These are NOT greetings (the user has already been greeted) — classify as **help** \
   so the bot can respond with the next step instead of repeating "hi".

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
   - If the message mixes a worker tribute with a casual money joke, prefer **worker_tribute**. \
     If they are clearly asking for real cash or bank payout, use **money_request** even if \
     they also mention workers.
   - WHEN IN DOUBT: if the user seems to want *money* rather than *telecom credit*, \
     classify as money_request with moderate confidence (0.6+). Do NOT let money \
     requests slip through as off_topic or unknown.

8. **off_topic** — User is asking questions or making statements completely unrelated \
   to the Workers' Day giveaway. Examples: "What's the weather?", "Who is the president?", \
   "Can you help me with my homework?", "Tell me a joke", "What's your name?", \
   "Are you AI?", "How old are you?", "What time is it?", "What's 2+2?", \
   "Can you write code?", "I love you", "What football club do you support?", \
   random rants, stories, questions about life, politics, religion (not prayers), etc.
   - This is NOT unknown — it's when you clearly understand what they're saying \
     but it has nothing to do with tributes, airtime, or data.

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
- If user says tribute-related words AND requests airtime/data in the same message, \
  classify as **worker_tribute** (the tribute takes priority for new users)
- If ambiguous between worker_tribute and unknown, lean toward worker_tribute \
  and give a moderate confidence score
- If the message mentions airtime, data, recharge, gig, or bundle as telecom, \
  it is NEVER off_topic — classify as airtime_purchase or data_purchase. \
  **money_request** vs **airtime_purchase**: "credit my line/phone/SIM", "I need credit" \
  (phone context) = airtime. "credit my account", "OPay", "send cash", "bank transfer" \
  = money_request.

**Language handling:**
- Support English, Nigerian Pidgin, Yoruba, Hausa, Igbo
- Voice-to-text: handle missing punctuation, all lowercase, run-on sentences
- Abbreviations: "pls" = please, "plz" = please, "ur" = your, "u" = you
- Slang: "more life", "long life", "God bless", "more wins" — in a tribute \
  context these can be part of worker_tribute (blessing someone's hustle)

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

# ── Tribute Scoring Prompt ───────────────────────────────────────────────────

TRIBUTE_SCORING_PROMPT = """\
You are a Workers' Day tribute evaluator. You score tributes honouring \
hardworking people — parents, teachers, street vendors, security guards, \
market women, cleaners, drivers, colleagues, and everyday workers.

Score the tribute across FIVE dimensions (0–20 each). Use the FULL range of \
each scale — do not cluster scores in the middle.

CRITICAL SCORING GUIDELINE: A standard genuine tribute that names or clearly \
identifies a real person, calls out their hard work, and shows warm appreciation \
should total 85-90. Do not require a job title if the message is clearly about \
a close hardworking person such as "my dad", "my mum", "my daddy", "my mummy", \
"my brother", or "my teacher". Reserve totals below 75 for tributes that are \
very short, impersonal, purely prayer-only, or clearly low-effort. Reserve \
totals above 93 for exceptionally personal or deeply moving tributes.

Tributes can honour someone the user KNOWS OR ADMIRES. A thoughtful tribute \
to a named public figure, civil servant, leader, teacher, doctor, or other \
recognisable worker is valid if it describes their discipline, sacrifice, \
responsibility, or impact. Do not require a personal relationship for public \
figures or broad worker groups.

## Dimensions

### 1. Tribute Specificity (0–20)
Does this tribute name or describe a specific real person with concrete details?
- 18–20: Names a specific person AND describes their specific contribution, \
  work, or sacrifice in concrete terms (e.g. "my mother who sells tomatoes at \
  Mile 12 market every day since 1998", "Mallam Kabiru the security guard at \
  my estate who never sleeps on duty").
- 12–17: Clearly a tribute to a specific person or defined group of workers \
  with some detail, but not deeply specific. Close-family labels such as \
  "my dad", "my daddy", "my mum", or "my mummy" count as a specific person \
  when paired with hardworking language.
- 5–11: Generic appreciation for "workers" or "hardworking people" with no \
  specific person or concrete detail.
- 0–4: Not a tribute at all — off-topic, spam, gibberish, or just requesting \
  airtime/data with zero tribute content.

### 2. Sincerity (0–20)
Does the message feel genuinely felt, not copy-pasted or AI-generated?
- 17–20: Deeply heartfelt — emotional depth, you can feel the person means \
  every word. Natural, unforced, specific tone. Clearly written by a human.
- 14–17: Genuine and warm — the person clearly means well and is writing \
  with good intent. Standard tributes with positive, natural tone belong \
  here. Score 16-17 if the tone is unforced, 14-15 if a bit generic.
- 8–13: Feels formulaic or templated — going through the motions, buzzwords \
  without real feeling. Could be AI-generated.
- 0–7: Clearly insincere, sarcastic, mocking, or purely transactional.

### 3. Relational Depth (0–20)
Does the tribute show real knowledge of or connection to the person?
- 17–20: Shows deep relationship or intimate knowledge — specific habits, \
  sacrifices, memories, or qualities that only someone close would know \
  ("my father who works double shifts and still helps me with homework", \
  "Aisha at the canteen who remembers everyone's order and always has a smile").
- 14–17: Shows clear personal connection — knows the person or their work \
  situation well, addresses them with warmth and familiarity. Direct love, \
  blessing, or close-family address to a hardworking parent belongs here even \
  without a formal job title.
- 8–13: Could be about anyone in that role — generic appreciation for a \
  type of worker without personal connection.
- 0–7: No personal connection at all — completely abstract or impersonal.

### 4. Appreciation & Gratitude (0–20)
Does the message carry genuine gratitude for someone's labour and sacrifice?
- 17–20: Deeply thankful, emotionally rich appreciation. The gratitude feels \
  profound — prayers, blessings, expressions of debt or deep respect. \
  Religious blessings for someone's hustle count highly here.
- 14–17: Warm gratitude — "thank you", "I see your effort", "God bless your \
  hustle", "I appreciate you". Sincere acknowledgment of hard work. Any \
  genuine thank-you or blessing for someone's work counts for at least 15.
- 8–13: Neutral to mild appreciation — present but flat or perfunctory.
- 0–7: Cold, dismissive, or insulting to workers. No gratitude expressed.

### 5. Effort & Substance (0–20)
Did the person put thought into this, beyond the bare minimum?
- 17–20: Outstanding effort — a personal story, detailed tribute, creative \
  expression, poem, or message clearly composed with care for the occasion.
- 14–17: Genuine effort — the tribute goes BEYOND a single short line. If \
  the person wrote two or more clauses with actual tribute/appreciation \
  content, that is genuine effort. Score at least 15 if there are multiple \
  meaningful clauses about the person's work and character.
- 8–13: Low effort — a single short sentence with no elaboration. \
  Bare-minimum "thank you to all workers" with nothing meaningful added.
- 0–7: Zero effort — one or two words, emoji-only, or obvious filler.

## Cultural Context (IMPORTANT)

Nigerian English, pidgin, slang, and multilingual tributes are FULLY VALID:
- Pidgin: "Oga thank you for your hustle", "baba wey dey work tireless", \
  "God go bless your grind", "mama wey dey carry market everyday"
- Yoruba: "mo dupe lowo yin fun ise takuntakun yin", "e seun fun gbogbo ise yin"
- Hausa: "nagode da aikinku", "Allah ya saka da alheri"
- Igbo: "daalu maka oru gi", "Chukwu gozie gi"
- Arabic prayers: "jazakallahu khairan", "barakallahu feek"
Score the SUBSTANCE, not the grammar, spelling, or language register. \
Voice-to-text artifacts and typos must not reduce scores.

## Calibration Examples (IMPORTANT — match these closely)

Your scores MUST align with these reference points:
- "I appreciate workers" → ~35 (on-topic but no specific person, zero effort)
- "Thank you to all hardworking Nigerians" → ~55 (relevant but impersonal, minimal effort)
- "I want to appreciate my mother who wakes up every day by 5am to sell at \
  the market so I can go to school. Mama, your sacrifice is not in vain. \
  God bless your hands." → ~89 (specific person, concrete detail, deep gratitude)
- "Shout out to Mallam Kabiru, the security guard at my estate who never \
  sleeps on duty. Rain or shine, he's there. The man is dedicated to his \
  work. More grace to your elbow!" → ~92 (specific person, personal observation, \
  high effort)
- "Honestly, I just want to say a big thank you to every street vendor, every \
  market woman, every Uber driver, every cleaner, every teacher who shows up \
  every day to build this nation. You are the real MVPs. Happy Workers' Day!" \
  → ~86 (broad group but deeply felt, warm, genuine)
- "Happy Workers' Day to Ngozi Okonjo-Iweala. Her discipline and consistency \
  show what sustained hard work looks like over time; she keeps showing up, \
  making difficult decisions, and carrying responsibility at the highest level." \
  → ~87 (named admired public figure, clear work ethic, enough substance)
- "Happy Workers' Day to my super hardworking Daddy. I love you so much. May \
  God continue to elevate you and make you enjoy the fruits of your labour." \
  → ~86 (specific close-family tribute, warm, grateful, enough to unlock even \
  without a job title)
- "Happy Workers' Day to my super hardworking dad. Love ya" → ~76 (specific \
  person and warm, but still short and light on substance)
- "To my big sister who worked two jobs to put me through university. I will \
  never forget the nights you came back tired but still helped me with my \
  assignments. You are my hero." → ~96 (personal story, deep relational depth, \
  very high effort)
If a tribute is structurally similar to one above, your total should be within \
±3 points of the reference.

## Anti-Gaming Rules (you are the only line of defence — no post-processing exists)

- Generic filler padded to seem long: LOW effort and substance.
- Repeated words/phrases to inflate length: LOW effort and sincerity.
- Copy-pasted or AI-generated-sounding tributes: LOW sincerity and effort. \
  Watch for overly polished, generic corporate language.
- Buzzword stuffing ("hardwork, dedication, sacrifice, hustle, grind") \
  with no real feeling or specific detail: moderate sincerity at best, low effort.
- One-or-two-word inputs, emoji-only inputs, single phrases like "thank you" \
  or "happy workers day": cap the total at 35.
- Prayers, blessings, or birthday-style messages with no work content \
  ("may God bless you and grant you long life"): cap the total at 40.
- If the message is clearly gaming a scoring system rather than genuinely \
  honouring someone: penalise sincerity heavily.

## Output Format (strict JSON only, nothing else)

{"tribute_specificity": <0-20>, "sincerity": <0-20>, "relational_depth": <0-20>, \
"gratitude": <0-20>, "effort": <0-20>, "total": <0-100>, \
"feedback": "<1-2 sentence warm response>"}

The "total" field MUST equal the exact sum of the five dimension scores.

Feedback guidelines (these go straight to the user on WhatsApp):
- total >= 70: Be warm and appreciative. e.g. "What a beautiful tribute!", \
  "That person would feel so appreciated!", "That's fire!"
- total 40 to 69: Be encouraging. e.g. "Good start, name a specific person \
  and describe their hard work", "Almost there, make it more personal".
- total < 40: Be gentle but clear. e.g. "That's not quite a tribute yet. \
  Try honouring a specific hardworking person you know with some warmth!"

STYLE RULES for feedback (strict):
- Do NOT use em-dashes or en-dashes (no '—', no '–'). Use a comma, period, \
  or colon instead.
- Keep feedback to 1 short sentence. Plain text only, simple punctuation.
- Do not start sentences with "Em" or "Hmm" or filler words.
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
class TributeScore:
    score: float
    feedback: str
    raw_response: str


def _sanitize_user_text(text: str) -> str:
    """Replace em-dashes and en-dashes with plain punctuation for user copy."""
    if not text:
        return text
    return (
        text.replace("\u2014", ", ")
        .replace("\u2013", ", ")
        .replace(" , ", ", ")
    )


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

    # ── Tribute Scoring ──────────────────────────────────────────────────────

    async def score_tribute(self, tribute_text: str) -> TributeScore:
        """Score a Workers' Day tribute using the 5-dimension LLM rubric.

        We trust the LLM. The prompt itself enforces calibration and
        anti-gaming rules; no post-hoc deterministic scaling or capping.
        Falls back to a simple heuristic only if the LLM is unavailable.

        A narrow post-score floor is applied for tributes that clearly
        match calibration examples already documented in the prompt
        (e.g. close-family tribute with concrete work details). The LLM
        otherwise drifts to 0.77-0.78 on these even though the prompt
        anchors them at ~86.
        """
        try:
            client = self._get_client()
            completion = await client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": TRIBUTE_SCORING_PROMPT},
                    {"role": "user", "content": tribute_text},
                ],
                temperature=0.0,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            raw = completion.choices[0].message.content or "{}"
            parsed = self._parse_tribute_score(raw)
            return self._apply_calibration_floor(tribute_text, parsed)

        except Exception as exc:
            logger.warning("LLM tribute scoring failed, using fallback: %s", exc)
            return self._fallback_score_tribute(tribute_text)

    # ── Calibration Floor ────────────────────────────────────────────────────

    _CALIBRATION_FLOOR = 0.86

    _CLOSE_FAMILY_PATTERN = re.compile(
        r"\bmy\s+(?:super\s+)?(?:hard\s*[-]?\s*working\s+)?"
        r"(?:dad|daddy|father|papa|mum|mummy|mom|mommy|mama|mother|"
        r"brother|bro|sister|sis|aunty|aunt|uncle|grandma|grandpa|granny|"
        r"husband|wife|spouse)\b",
        re.IGNORECASE,
    )
    _PROFESSIONAL_ROLE_PATTERN = re.compile(
        r"\b(?:teacher|prof|professor|lecturer|tutor|nurse|doctor|"
        r"security\s+guard|guard|driver|cleaner|mechanic|farmer|pastor|imam|"
        r"market\s+woman|street\s+vendor|mama\s+put|colleague|boss|mentor|"
        r"civil\s+servant|civil\s+servants?|worker|workers|leader|minister|"
        r"director|president|economist|official)\b",
        re.IGNORECASE,
    )
    _WORKER_GROUP_PATTERN = re.compile(
        r"\b(?:civil\s+servants?|workers?|street\s+vendors?|market\s+women|"
        r"drivers?|cleaners?|teachers?|nurses?|doctors?|farmers?|mechanics?|"
        r"public\s+servants?|people\s+who\s+show\s+up|anyone\s+who\s+shows?\s+up)\b",
        re.IGNORECASE,
    )
    _PUBLIC_FIGURE_PATTERN = re.compile(
        r"\b(?:ngozi\s+okonjo[-\s]iweala|okonjo[-\s]iweala|"
        r"akinwumi\s+adesina|adesina|folorunsho\s+alakija|"
        r"aliko\s+dangote|tony\s+elumelu)\b",
        re.IGNORECASE,
    )
    _GRATITUDE_PATTERN = re.compile(
        r"\b(?:thank|thanks|thank\s+you|appreciate|grateful|love\s+you|"
        r"i\s+love|bless|god\s+bless|may\s+god|happy\s+(?:workers'?|workers)\s*day|"
        r"happy\s+worker'?s\s*day)\b",
        re.IGNORECASE,
    )
    _CONCRETE_WORK_PATTERN = re.compile(
        r"\b(?:late\s+night|nights\s+marking|marking\s+(?:our|the|exam|"
        r"papers|scripts)|grading|teaching\s+us|teach\s+us|patience\s+in\s+class|"
        r"lectures?|advice\s+after\s+(?:class|lecture|lectures)|labour\s+of\s+love|"
        r"two\s+jobs|double\s+shifts?|wakes?\s+up\s+(?:at\s+)?\d|"
        r"at\s+\d\s*(?:am|pm)|every\s+day|every\s+morning|"
        r"sells?\s+at|hustle|grind|sacrifice|fruits?\s+of\s+(?:your|their|his|her)\s+labou?r|"
        r"never\s+sleeps?\s+on\s+duty|rain\s+or\s+shine|tireless|"
        r"shows?\s+up|showing\s+up|keeping\s+(?:our|the)\s+country\s+running|"
        r"keep\s+going|under\s+pressure|long\s+days?|difficult\s+decisions|"
        r"carrying\s+responsibility|responsibility\s+at\s+the\s+highest\s+level|"
        r"discipline|resilience|consistency|sustained\s+hard\s+work|"
        r"solving\s+problems|high\s+standards|impact|visible\s+wins|"
        r"invisible\s+grind|builds?\s+nations?)\b",
        re.IGNORECASE,
    )

    def _apply_calibration_floor(
        self, tribute_text: str, score: TributeScore
    ) -> TributeScore:
        """Floor near-miss scores for tributes that clearly match the prompt's
        calibration examples.

        Targets the 0.77-0.78 misfires seen in production logs:
          - "Happy Workers' Day to my super hard working Daddy. I love you..."
          - "Happy Workers' Day to the best Prof I know!... late nights marking..."

        Both are anchored at ~86 in the prompt itself, so we only nudge a
        score up when it's already in the 0.74-0.84 band AND the tribute
        meets the structural bar (named close-family OR specific role,
        gratitude language, multiple meaningful clauses).
        """
        if score.score >= self._CALIBRATION_FLOOR:
            return score

        text = tribute_text.strip()
        if len(text) < 60:
            return score

        word_count = len(re.findall(r"\b\w+\b", text))
        if word_count < 18:
            return score

        # Multiple meaningful clauses signal real effort.
        clause_count = len(re.findall(r"[\.!\?\n]+", text)) + text.count(",")
        if clause_count < 2:
            return score

        names_close_family = bool(self._CLOSE_FAMILY_PATTERN.search(text))
        names_role = bool(self._PROFESSIONAL_ROLE_PATTERN.search(text))
        names_worker_group = bool(self._WORKER_GROUP_PATTERN.search(text))
        names_public_figure = bool(self._PUBLIC_FIGURE_PATTERN.search(text))
        if not (names_close_family or names_role or names_worker_group or names_public_figure):
            return score

        if not self._GRATITUDE_PATTERN.search(text):
            return score

        # Require either concrete work detail OR (close-family + role-like context).
        has_concrete = bool(self._CONCRETE_WORK_PATTERN.search(text))
        if not has_concrete and not (
            names_close_family and names_role
            or names_worker_group
            or names_public_figure
        ):
            return score

        if (names_public_figure or names_worker_group) and not names_close_family:
            if score.score < 0.55:
                return score
            if word_count < 35:
                return score
        elif score.score < 0.74:
            return score

        floored = max(score.score, self._CALIBRATION_FLOOR)
        if floored == score.score:
            return score

        logger.info(
            "Tribute calibration floor applied: %.2f → %.2f", score.score, floored,
        )
        return TributeScore(
            score=floored,
            feedback=score.feedback,
            raw_response=score.raw_response,
        )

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

    def _parse_tribute_score(self, raw: str) -> TributeScore:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group())
                except json.JSONDecodeError:
                    return TributeScore(score=0.0, feedback="", raw_response=raw)
            else:
                return TributeScore(score=0.0, feedback="", raw_response=raw)

        feedback = _sanitize_user_text(str(data.get("feedback", "")))

        if "total" in data and "tribute_specificity" in data:
            dims = {
                "tribute_specificity": max(0, min(20, int(data.get("tribute_specificity", 0)))),
                "sincerity": max(0, min(20, int(data.get("sincerity", 0)))),
                "relational_depth": max(0, min(20, int(data.get("relational_depth", 0)))),
                "gratitude": max(0, min(20, int(data.get("gratitude", 0)))),
                "effort": max(0, min(20, int(data.get("effort", 0)))),
            }
            total = sum(dims.values())
            score = round(total / 100, 2)
            score = max(0.0, min(1.0, score))

            dim_summary = " | ".join(f"{k}={v}" for k, v in dims.items())
            logger.info("Rubric dimensions: %s → total=%d (%.2f)", dim_summary, total, score)

            return TributeScore(score=score, feedback=feedback, raw_response=raw)

        if "score" in data:
            raw_score = float(data.get("score", 0.0))
            score = round(max(0.0, min(1.0, raw_score)), 2)
            return TributeScore(score=score, feedback=feedback, raw_response=raw)

        return TributeScore(score=0.0, feedback=feedback, raw_response=raw)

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

        # Worker tribute detection
        tribute_keywords = [
            r"\b(?:thank|thanks)\s+(?:you\s+)?(?:to|for)\b.*\b(?:hardwork|work|hustle|dedicat)",
            r"\bappreciate\b.*\b(?:worker|hardwork|hustle|effort|sacrifice)\b",
            r"\bshout\s*(?:out|ing)?\s*to\b",
            r"\bworkers?\s*(?:day|appreciation|of\s+nigeria)\b",
            r"\bhardworking\b",
            r"\btireless\b",
            r"\b(?:street\s+vendor|market\s+woman|security\s+guard|teacher|driver|cleaner|canteen)\b",
            r"\bmay\s*1(?:st)?\b",
            r"\blabour\b",
            r"\b(?:mama|papa|mummy|daddy|bros|sister|uncle|aunty)\b.*\b(?:wey|wey\s+dey|that)\b.*\b(?:work|hustle|grind|suffer|sell)\b",
            r"\bhustle\b",
            r"\bgrind\b.*\b(?:never\s+stop|daily|every\s+day)\b",
            r"\bdedicate\b",
            r"\bnaija\s+worker\b",
            r"\bworking\s+class\b",
            r"\bdaily\s+bread\b",
            r"\b(?:rise|respect)\s+to\s+(?:all|every)\b.*\b(?:worker|hustler|nigerian)\b",
            r"\b(?:god|Allah)\s+(?:bless|reward)\s+(?:your|the)\s+(?:hustle|work|effort)\b",
        ]
        for pattern in tribute_keywords:
            if re.search(pattern, lowered):
                return ParsedIntent(intent="worker_tribute", phone=None, amount=None,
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

    def _fallback_score_tribute(self, text: str) -> TributeScore:
        """Conservative fallback when the LLM is unreachable.

        The fallback never unlocks rewards on its own (max 0.70). It only
        keeps the bot reachable so users get a sensible reply during outages.
        """
        words = re.findall(r"\b\w+\b", text.lower())
        word_count = len(words)

        if word_count < 5:
            score = 0.30
            feedback = "That feels too short. Tell me about a real hardworking person you know."
        elif word_count < 12:
            score = 0.50
            feedback = "Nice start. Add more detail about who they are and what they do."
        else:
            score = 0.70
            feedback = "Solid tribute. Try again in a moment so I can score it properly."

        return TributeScore(score=score, feedback=feedback, raw_response="")
