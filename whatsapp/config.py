import os
import logging

logger = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv
    if not os.getenv("K_SERVICE"):
        load_dotenv(override=False)
except ImportError:
    pass


class WhatsAppConfig:
    """WhatsApp and runtime configuration for giveaway bot."""

    @classmethod
    def get_environment(cls) -> str:
        return os.getenv("ENVIRONMENT", "local").strip()

    @classmethod
    def is_production(cls) -> bool:
        return cls.get_environment() == "production"

    PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    BUSINESS_ACCOUNT_ID = os.getenv("WHATSAPP_BUSINESS_ACCOUNT_ID", "").strip()
    ACCESS_TOKEN = os.getenv("WHATSAPP_ACCESS_TOKEN", "").strip()
    WEBHOOK_VERIFY_TOKEN = os.getenv("WHATSAPP_WEBHOOK_VERIFY_TOKEN", "birthday_giveaway_verify").strip()
    API_VERSION = os.getenv("WHATSAPP_API_VERSION", "v24.0").strip()
    APP_SECRET = os.getenv("WHATSAPP_APP_SECRET", "").strip()
    SPIN_WHEEL_FLOW_ID = os.getenv("WHATSAPP_SPIN_WHEEL_FLOW_ID", "").strip()
    DASHBOT_BASE_URL = os.getenv("DASHBOT_BASE_URL", "").strip()
    # Bot's WhatsApp display number (E.164, no '+'), 2349014555427
    # Used to render wa.me deep-links from the spin-wheel result page.
    DASHBOT_WHATSAPP_NUMBER = os.getenv("DASHBOT_WHATSAPP_NUMBER", "").strip().lstrip("+")

    META_API_BASE_URL = f"https://graph.facebook.com/{API_VERSION}"

    # Single source of truth for Redis. Set REDIS_URL per environment
    # (Infisical / docker-compose / .env). The legacy REDIS_CLOUD_URL split
    # was a footgun that silently degraded the spin-wheel CTA in prod when
    # only one of the two was set.
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

    @classmethod
    def get_redis_url(cls) -> str:
        return cls.REDIS_URL

    @classmethod
    def validate(cls) -> None:
        required_fields = [
            ("WHATSAPP_PHONE_NUMBER_ID", cls.PHONE_NUMBER_ID),
            ("WHATSAPP_ACCESS_TOKEN", cls.ACCESS_TOKEN),
        ]

        missing = [name for name, value in required_fields if not value]

        if missing:
            raise ValueError(f"Missing required WhatsApp config: {', '.join(missing)}")

    @classmethod
    def is_configured(cls) -> bool:
        try:
            cls.validate()
            return True
        except ValueError:
            return False


try:
    WhatsAppConfig.validate()
except ValueError as e:
    logger.warning("WhatsApp configuration incomplete: %s", e)
