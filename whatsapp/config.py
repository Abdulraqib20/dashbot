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

    META_API_BASE_URL = f"https://graph.facebook.com/{API_VERSION}"

    @classmethod
    def get_redis_url(cls) -> str:
        if cls.is_production():
            return os.getenv("REDIS_CLOUD_URL", "redis://localhost:6379")
        return os.getenv("REDIS_URL", "redis://localhost:6379")

    REDIS_URL = (
        os.getenv("REDIS_CLOUD_URL", "redis://localhost:6379")
        if os.getenv("ENVIRONMENT", "local").strip() == "production"
        else os.getenv("REDIS_URL", "redis://localhost:6379")
    )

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
