"""Tests for IntentClassifier fallback (regex-based) parsing."""

import pytest

from src.services.intent_classifier import IntentClassifier
from src.services.intent_classifier import ParsedIntent
from whatsapp import webhook


@pytest.fixture
def classifier():
    # No API key = will use fallback classifier for all tests
    return IntentClassifier(api_key="")


def test_greeting_detection(classifier: IntentClassifier):
    result = classifier._fallback_classify("hello")
    assert result.intent == "greeting"

    result = classifier._fallback_classify("hi")
    assert result.intent == "greeting"

    result = classifier._fallback_classify("good morning")
    assert result.intent == "greeting"


def test_help_detection(classifier: IntentClassifier):
    result = classifier._fallback_classify("help")
    assert result.intent == "help"

    result = classifier._fallback_classify("/help")
    assert result.intent == "help"

    result = classifier._fallback_classify("menu")
    assert result.intent == "help"


def test_airtime_request_with_all_fields(classifier: IntentClassifier):
    result = classifier._fallback_classify("send 200 MTN airtime to 08012345678")
    assert result.intent == "airtime_purchase"
    assert result.amount == 200.0
    assert result.phone == "08012345678"
    assert result.network == "mtn"


def test_airtime_request_topup(classifier: IntentClassifier):
    result = classifier._fallback_classify("topup 08098765432 with 500 glo")
    assert result.intent == "airtime_purchase"
    assert result.amount == 500.0
    assert result.phone == "08098765432"
    assert result.network == "glo"


def test_data_request_gb(classifier: IntentClassifier):
    result = classifier._fallback_classify("send 1GB MTN data to 07012345678")
    assert result.intent == "data_purchase"
    assert result.data_size_mb == 1024
    assert result.phone == "07012345678"
    assert result.network == "mtn"


def test_data_request_mb(classifier: IntentClassifier):
    result = classifier._fallback_classify("500MB glo data for 08098765432")
    assert result.intent == "data_purchase"
    assert result.data_size_mb == 500
    assert result.phone == "08098765432"
    assert result.network == "glo"


def test_data_request_keyword_only(classifier: IntentClassifier):
    result = classifier._fallback_classify("I need data for 08012345678")
    assert result.intent == "data_purchase"
    assert result.phone == "08012345678"


def test_phone_normalization_234_format(classifier: IntentClassifier):
    result = classifier._fallback_classify("send 100 airtime to +2348012345678")
    assert result.phone == "08012345678"


def test_phone_normalization_no_plus(classifier: IntentClassifier):
    result = classifier._fallback_classify("send 100 airtime to 2348012345678")
    assert result.phone == "08012345678"


def test_network_etisalat_alias(classifier: IntentClassifier):
    result = classifier._fallback_classify("send 100 etisalat airtime to 08012345678")
    assert result.network == "9mobile"


def test_unknown_intent(classifier: IntentClassifier):
    result = classifier._fallback_classify("what is the weather today?")
    assert result.intent == "unknown"


def test_airtime_amount_validation_too_low(classifier: IntentClassifier):
    result = classifier._fallback_classify("send 10 MTN airtime to 08012345678")
    # 10 is below 50 minimum, shouldn't match as airtime
    assert result.intent != "airtime_purchase" or result.amount is None


def test_data_size_fractional_gb(classifier: IntentClassifier):
    result = classifier._fallback_classify("2.5GB airtel data for 08031234567")
    assert result.intent == "data_purchase"
    assert result.data_size_mb == 2560
    assert result.network == "airtel"


def test_reward_banter_detection():
    text = "you pranked me, you guys are a fraud after thinking I could choose any amount I want"
    assert webhook._is_reward_banter(text.lower()) is True


def test_apply_data_context_hints_on_phone_correction():
    parsed = ParsedIntent(
        intent="data_purchase",
        phone="08011111111",
        amount=None,
        data_size_mb=None,
        network=None,
        confidence=0.9,
        raw_response="",
    )
    context = {
        "kind": "data",
        "network": "mtn",
        "data_size_mb": 200,
    }
    updated = webhook._apply_data_context_hints(parsed, "sorry send am to 08011111111", context)
    assert updated.network == "mtn"
    assert updated.data_size_mb == 200


def test_apply_airtime_context_hints_on_phone_correction():
    parsed = ParsedIntent(
        intent="airtime_purchase",
        phone="08011111111",
        amount=None,
        data_size_mb=None,
        network=None,
        confidence=0.9,
        raw_response="",
    )
    context = {
        "kind": "airtime",
        "network": "mtn",
        "amount": 200,
    }
    updated = webhook._apply_airtime_context_hints(parsed, "sorry send am to 08011111111", context)
    assert updated.network == "mtn"
    assert updated.amount == 200


def test_resolve_delivery_phone_in_sandbox(monkeypatch):
    class DummyVTUService:
        is_sandbox = True

    monkeypatch.setattr(webhook, "vtu_service", DummyVTUService())
    monkeypatch.setenv("VTPASS_SANDBOX_TEST_PHONE", "08011111111")

    resolved = webhook._resolve_delivery_phone("07025965922")
    assert resolved == "08011111111"


def test_apply_score_guardrails_caps_no_birthday_signal(classifier: IntentClassifier):
    score = IntentClassifier._apply_score_guardrails(
        "I pray Allah bless you with success and long life this year", 0.90,
    )
    assert score <= 0.50


def test_apply_score_guardrails_no_cap_for_valid_wish(classifier: IntentClassifier):
    score = IntentClassifier._apply_score_guardrails(
        "Happy birthday Raqib, I pray Allah bless you with success and long life this year",
        0.90,
    )
    assert score == 0.90


def test_apply_score_guardrails_caps_short_wish(classifier: IntentClassifier):
    score = IntentClassifier._apply_score_guardrails("happy birthday", 0.85)
    assert score <= 0.60


def test_quality_scaling_boosts_genuine_wish(classifier: IntentClassifier):
    scaled = IntentClassifier._apply_quality_scaling(
        "Happy birthday Raqib! Wishing you the very best my bro!", 0.78,
    )
    assert scaled >= 0.85


def test_quality_scaling_no_boost_without_name(classifier: IntentClassifier):
    scaled = IntentClassifier._apply_quality_scaling(
        "Happy birthday! Wishing you the very best this year!", 0.78,
    )
    assert scaled == 0.78


def test_quality_scaling_no_boost_below_threshold(classifier: IntentClassifier):
    scaled = IntentClassifier._apply_quality_scaling(
        "Happy birthday Raqib bro!", 0.55,
    )
    assert scaled == 0.55


def test_consistent_near_miss_unlock_rule():
    assert webhook._should_unlock_on_consistent_near_miss(
        score=0.8,
        unlock_threshold=0.85,
        attempt_count=5,
        recent_scores=[0.8, 0.8, 0.8],
    )
    assert not webhook._should_unlock_on_consistent_near_miss(
        score=0.8,
        unlock_threshold=0.85,
        attempt_count=5,
        recent_scores=[0.8, 0.7, 0.8],
    )
