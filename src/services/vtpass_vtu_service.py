"""
VTPass VTU Integration Service - Airtime, Data, and Balance

Enables users to purchase airtime, data bundles, and check wallet balance
through VTPass API integration.

Uses httpx async HTTP client for all API calls.

Features:
- Airtime purchase (MTN, GLO, Airtel, 9mobile)
- Data bundle purchase via variation codes
- Account balance checking
- Data plan fetching via variation codes API
- Transaction requery for status verification
- Sandbox support for testing
"""

import logging
import os
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, List

import httpx

logger = logging.getLogger(__name__)


class VTUAPIException(Exception):
    """Exception raised for VTU API errors"""


class VTPassVTUService:
    """VTPass API integration for airtime, data, and balance services.

    Manages:
    - Airtime purchases (MTN, GLO, Airtel, 9mobile)
    - Data bundle purchases via variation codes
    - Account balance checks
    - Data plan fetching
    - Transaction requery

    VTPass API docs: https://www.vtpass.com/documentation/
    """

    SANDBOX_BASE_URL = "https://sandbox.vtpass.com"
    LIVE_BASE_URL = "https://vtpass.com"

    # VTPass service IDs for each network
    AIRTIME_SERVICE_IDS = {
        "mtn": "mtn",
        "glo": "glo",
        "airtel": "airtel",
        "9mobile": "etisalat",
        "etisalat": "etisalat",
    }

    DATA_SERVICE_IDS = {
        "mtn": "mtn-data",
        "glo": "glo-data",
        "airtel": "airtel-data",
        "9mobile": "etisalat-data",
        "etisalat": "etisalat-data",
    }

    # Network codes (for compatibility with existing code)
    NETWORK_CODES = {
        "mtn": 1,
        "glo": 2,
        "airtel": 3,
        "9mobile": 4,
        "etisalat": 4,
    }

    NETWORK_NAMES = {
        1: "MTN",
        2: "GLO",
        3: "AIRTEL",
        4: "9MOBILE",
    }

    ERROR_MESSAGES = {
        "UNAUTHORIZED": "Authentication failed. Check VTPass API credentials.",
        "INSUFFICIENT_BALANCE": "Service provider balance is low. Please contact support.",
        "SERVICE_UNAVAILABLE": "VTU service is temporarily unavailable. Try again later.",
        "UNKNOWN": "Something went wrong. Your money has been refunded.",
    }

    def __init__(self):
        """Initialize VTPass service with API credentials."""
        self.api_key = os.getenv("VTPASS_API_KEY")
        self.secret_key = os.getenv("VTPASS_SECRET_KEY")
        self.public_key = os.getenv("VTPASS_PUBLIC_KEY")

        # Auto-select sandbox or live based on environment
        env = os.getenv("ENVIRONMENT", "local").strip().lower()
        is_prod = env == "production"

        # Expose api_token for compatibility checks (webhook.py checks vtu_service.api_token)
        self.api_token = self.api_key

        if not self.api_key:
            logger.warning("VTPASS_API_KEY not set - VTU features disabled")

        default_url = self.LIVE_BASE_URL if is_prod else self.SANDBOX_BASE_URL

        self.base_url = os.getenv("VTPASS_BASE_URL", default_url).rstrip("/")
        self.is_sandbox = "sandbox" in self.base_url

        self.timeout = 30.0

        if self.is_sandbox:
            logger.info("VTPass: using SANDBOX environment (%s)", self.base_url)
        else:
            logger.info("VTPass: using LIVE environment (%s)", self.base_url)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_request_id(self) -> str:
        """Generate a unique request ID for VTPass.

        VTPass requires request IDs in format: YYYYMMDDHHmmSS + random digits
        """
        now = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        rand = str(uuid.uuid4().int)[:12]
        return f"{now}{rand}"

    def _get_headers(self) -> Dict[str, str]:
        """Get POST request headers (api-key + secret-key)."""
        return {
            "api-key": self.api_key or "",
            "secret-key": self.secret_key or "",
            "Content-Type": "application/json",
        }

    def _get_headers_get(self) -> Dict[str, str]:
        """Get GET request headers (api-key + public-key)."""
        return {
            "api-key": self.api_key or "",
            "public-key": self.public_key or "",
        }

    def _handle_status_code(self, status_code: int, data: dict) -> None:
        """Raise appropriate exception for non-200 status codes."""
        if status_code == 400:
            error_msg = data.get("response_description", data.get("message", "Invalid request"))
            raise VTUAPIException(self._handle_api_error(error_msg, data))
        elif status_code == 401:
            raise VTUAPIException(self.ERROR_MESSAGES["UNAUTHORIZED"])
        elif status_code == 403:
            error_msg = data.get("response_description", data.get("message", ""))
            raise VTUAPIException(error_msg or self.ERROR_MESSAGES["INSUFFICIENT_BALANCE"])
        elif status_code in (500, 502, 503):
            raise VTUAPIException(self.ERROR_MESSAGES["SERVICE_UNAVAILABLE"])
        else:
            error_msg = data.get("response_description", data.get("message", "Unknown error"))
            logger.error("Unexpected VTPass response: %s - %s", status_code, error_msg)
            raise VTUAPIException(self.ERROR_MESSAGES["UNKNOWN"])

    async def _http_get(self, url: str) -> Dict[str, Any]:
        """Async GET request via httpx."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(url, headers=self._get_headers_get())
            try:
                data = response.json()
            except Exception:
                data = {}
            return {
                "status_code": response.status_code,
                "json": data,
                "ok": 200 <= response.status_code < 300,
            }

    async def _http_post(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Async POST request via httpx."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, headers=self._get_headers(), json=payload)
            try:
                data = response.json()
            except Exception:
                data = {}
            return {
                "status_code": response.status_code,
                "json": data,
                "ok": 200 <= response.status_code < 300,
            }

    # ------------------------------------------------------------------
    # Balance
    # ------------------------------------------------------------------

    async def get_balance(self) -> Dict[str, Any]:
        """
        Get VTPass wallet balance.

        Returns:
            {
                "success": bool,
                "balance": float,
                "currency": str,
                "message": str
            }

        Raises:
            VTUAPIException: If API call fails
        """
        if not self.api_key:
            raise VTUAPIException("VTPass API key not configured")

        endpoint = f"{self.base_url}/api/balance"

        try:
            logger.info("Fetching VTPass balance: GET %s", endpoint)

            result = await self._http_get(endpoint)
            status_code = result["status_code"]
            data = result["json"] or {}

            logger.info(
                "VTPass balance response: status=%s", status_code
            )

            if status_code == 200:
                contents = data.get("contents", {})
                balance = float(contents.get("balance", 0))

                return {
                    "success": True,
                    "balance": balance,
                    "currency": "NGN",
                    "message": f"Balance: ₦{balance:,.2f}",
                }

            self._handle_status_code(status_code, data)

        except VTUAPIException:
            raise
        except httpx.TimeoutException:
            logger.error("VTPass balance request timed out")
            raise VTUAPIException(self.ERROR_MESSAGES["SERVICE_UNAVAILABLE"])
        except Exception as exc:
            logger.error("VTPass balance error: %s", exc, exc_info=True)
            raise VTUAPIException(self.ERROR_MESSAGES["UNKNOWN"])

    async def check_sufficient_balance(self, required_amount: float) -> bool:
        """
        Check if VTPass account has sufficient balance for a transaction.

        Args:
            required_amount: Amount needed in Naira

        Returns:
            True if sufficient balance, False otherwise

        Raises:
            VTUAPIException: If balance check fails
        """
        result = await self.get_balance()
        if result["success"]:
            return result["balance"] >= required_amount
        return False

    # ------------------------------------------------------------------
    # Networks
    # ------------------------------------------------------------------

    def get_airtime_networks(self) -> List[Dict[str, Any]]:
        """
        Get list of available airtime networks.

        Returns:
            List of networks with codes and names
        """
        return [
            {"code": 1, "name": "MTN", "identifier": "mtn"},
            {"code": 2, "name": "GLO", "identifier": "glo"},
            {"code": 3, "name": "AIRTEL", "identifier": "airtel"},
            {"code": 4, "name": "9MOBILE", "identifier": "9mobile"},
        ]

    def get_data_networks(self) -> List[Dict[str, Any]]:
        """
        Get list of available data networks.

        Returns:
            List of networks with identifiers and names
        """
        return self.get_airtime_networks()

    def get_network_code(self, network_name: str) -> Optional[int]:
        """
        Get network code from network name.

        Args:
            network_name: Network name (case-insensitive)

        Returns:
            Network code (int) or None if not found
        """
        return self.NETWORK_CODES.get(network_name.lower().strip())

    # ------------------------------------------------------------------
    # Data Plans (Variation Codes)
    # ------------------------------------------------------------------

    async def get_data_plans(self, network_identifier: str) -> List[Dict[str, Any]]:
        """
        Get available data plans for a network via VTPass variation codes.

        Args:
            network_identifier: Network name (e.g., "mtn", "glo") or
                                network code as string (e.g., "1", "2")

        Returns:
            List of data plans with plan_code, amount, and label
        """
        if not self.api_key:
            raise VTUAPIException("VTPass API key not configured")

        # Resolve network identifier to VTPass service ID
        network_key = network_identifier.lower().strip()

        # Handle numeric network codes
        code_to_name = {
            "1": "mtn", "2": "glo", "3": "airtel", "4": "9mobile",
        }
        if network_key in code_to_name:
            network_key = code_to_name[network_key]

        service_id = self.DATA_SERVICE_IDS.get(network_key)
        if not service_id:
            logger.warning("Unknown network for data plans: %s", network_identifier)
            return []

        endpoint = f"{self.base_url}/api/service-variations?serviceID={service_id}"

        try:
            logger.info("📡 Fetching data plans: GET %s", endpoint)

            result = await self._http_get(endpoint)
            status_code = result["status_code"]
            data = result["json"] or {}

            logger.info(
                "📡 VTPass variation codes response: status=%s, keys=%s",
                status_code,
                list(data.keys()) if isinstance(data, dict) else type(data).__name__,
            )

            if status_code != 200:
                logger.error("VTPass data plans request failed: %s", status_code)
                return []

            content = data.get("content", {})
            variations = content.get("variations", [])

            if not variations:
                logger.warning("No variation codes returned for %s", service_id)
                return []

            # Convert VTPass variation format to our standard format
            # Filter out non-data plans (Xtratalk voice bundles, etc.)
            NON_DATA_KEYWORDS = {"xtratalk", "xtradata"}

            plans = []
            for v in variations:
                variation_code = v.get("variation_code", "")
                name = v.get("name", "")
                amount_str = v.get("variation_amount", "0")

                try:
                    amount = float(amount_str)
                except (ValueError, TypeError):
                    amount = 0

                if not (variation_code and name and amount > 0):
                    continue

                # Skip voice/talk bundles that aren't actual data plans
                name_lower = name.lower()
                code_lower = variation_code.lower()
                if any(kw in name_lower or kw in code_lower for kw in NON_DATA_KEYWORDS):
                    continue

                # Only include plans with recognizable data amounts (MB/GB)
                name_upper = name.upper()
                if "MB" not in name_upper and "GB" not in name_upper and "TB" not in name_upper:
                    continue

                plans.append({
                    "plan_code": variation_code,
                    "amount": amount,
                    "label": name,
                })

            logger.info(
                "✅ Got %d plans for %s (service=%s)",
                len(plans), network_key, service_id,
            )
            return plans

        except VTUAPIException:
            raise
        except httpx.TimeoutException:
            logger.error("VTPass data plans request timed out for %s", service_id)
            return []
        except Exception as exc:
            logger.error("VTPass data plans error: %s", exc, exc_info=True)
            return []

    # ------------------------------------------------------------------
    # Airtime Purchase
    # ------------------------------------------------------------------

    async def purchase_airtime(
        self,
        mobile_number: str,
        amount: float,
        network: str,
    ) -> Dict[str, Any]:
        """
        Purchase airtime for a phone number.

        Args:
            mobile_number: Phone number (e.g., "08012345678")
            amount: Amount in Naira (minimum 50, maximum 50000)
            network: Network name ("MTN", "GLO", "AIRTEL", "9MOBILE")

        Returns:
            {
                "success": bool,
                "transaction_id": str,
                "message": str
            }

        Raises:
            VTUAPIException: If API call fails
        """
        if not self.api_key:
            raise VTUAPIException("VTPass API key not configured")

        network_key = network.lower().strip()
        service_id = self.AIRTIME_SERVICE_IDS.get(network_key)

        if not service_id:
            raise VTUAPIException(f"Unsupported network: {network}")

        request_id = self._make_request_id()
        endpoint = f"{self.base_url}/api/pay"

        payload = {
            "request_id": request_id,
            "serviceID": service_id,
            "amount": int(amount),
            "phone": mobile_number,
        }

        try:
            logger.info(
                "VTPass API call: POST %s (network=%s, amount=%s, request_id=%s)",
                endpoint, network, amount, request_id,
            )

            result = await self._http_post(endpoint, payload)
            status_code = result["status_code"]
            data = result["json"] or {}

            logger.info(
                "VTPass response: status_code=%s, data=%s",
                status_code, self._redact_sensitive_data(data),
            )

            if status_code == 200:
                response_desc = str(data.get("response_description", "")).upper()
                code = str(data.get("code", ""))
                tx_data = data.get("content", {}).get("transactions", {})
                tx_status = str(tx_data.get("status", "")).lower()

                # VTPass success: code "000" and status "delivered"
                if code == "000" or response_desc == "TRANSACTION SUCCESSFUL" or tx_status == "delivered":
                    tx_id = str(
                        tx_data.get("transactionId")
                        or data.get("requestId")
                        or request_id
                    )

                    return {
                        "success": True,
                        "transaction_id": tx_id,
                        "request_id": request_id,
                        "message": f"₦{amount:,.0f} {network.upper()} airtime sent to {mobile_number}",
                    }

                # Pending transaction
                if tx_status == "pending" or code == "099":
                    return {
                        "success": True,
                        "transaction_id": data.get("requestId", request_id),
                        "request_id": request_id,
                        "message": f"₦{amount:,.0f} airtime is processing. Check back shortly.",
                        "pending": True,
                    }

                # Failed
                error_msg = (
                    data.get("response_description")
                    or tx_data.get("response_description")
                    or "Transaction failed"
                )
                raise VTUAPIException(
                    self._handle_api_error(error_msg, data)
                )

            self._handle_status_code(status_code, data)

        except VTUAPIException:
            raise
        except httpx.TimeoutException:
            logger.error("VTPass airtime request timed out")
            raise VTUAPIException(self.ERROR_MESSAGES["SERVICE_UNAVAILABLE"])
        except Exception as exc:
            logger.error("Unhandled API error: %s | Data: %s", exc, data if 'data' in dir() else 'N/A')
            raise VTUAPIException(self.ERROR_MESSAGES["UNKNOWN"])

    # ------------------------------------------------------------------
    # Data Purchase
    # ------------------------------------------------------------------

    async def purchase_data(
        self,
        mobile_number: str,
        plan_code: str,
        network_identifier: str,
    ) -> Dict[str, Any]:
        """
        Purchase data bundle for a phone number.

        Args:
            mobile_number: Phone number (e.g., "08012345678")
            plan_code: VTPass variation code (e.g., "mtn-10mb-100")
            network_identifier: Network name (e.g., "mtn", "glo")

        Returns:
            {
                "success": bool,
                "transaction_id": str,
                "message": str
            }

        Raises:
            VTUAPIException: If API call fails
        """
        if not self.api_key:
            raise VTUAPIException("VTPass API key not configured")

        network_key = network_identifier.lower().strip()

        # Handle numeric network codes
        code_to_name = {
            "1": "mtn", "2": "glo", "3": "airtel", "4": "9mobile",
        }
        if network_key in code_to_name:
            network_key = code_to_name[network_key]

        service_id = self.DATA_SERVICE_IDS.get(network_key)
        if not service_id:
            raise VTUAPIException(f"Unsupported network: {network_identifier}")

        request_id = self._make_request_id()
        endpoint = f"{self.base_url}/api/pay"

        payload = {
            "request_id": request_id,
            "serviceID": service_id,
            "billersCode": mobile_number,
            "variation_code": plan_code,
            "amount": 0,  # Amount is determined by the variation code
            "phone": mobile_number,
        }

        try:
            logger.info(
                "VTPass data API call: POST %s (network=%s, plan=%s, phone=%s, request_id=%s)",
                endpoint, service_id, plan_code, mobile_number, request_id,
            )

            result = await self._http_post(endpoint, payload)
            status_code = result["status_code"]
            data = result["json"] or {}

            logger.info(
                "VTPass data response: status_code=%s, data=%s",
                status_code, self._redact_sensitive_data(data),
            )

            if status_code == 200:
                response_desc = str(data.get("response_description", "")).upper()
                code = str(data.get("code", ""))
                tx_data = data.get("content", {}).get("transactions", {})
                tx_status = str(tx_data.get("status", "")).lower()

                # VTPass success
                if code == "000" or response_desc == "TRANSACTION SUCCESSFUL" or tx_status == "delivered":
                    tx_id = str(
                        tx_data.get("transactionId")
                        or data.get("requestId")
                        or request_id
                    )

                    return {
                        "success": True,
                        "transaction_id": tx_id,
                        "request_id": request_id,
                        "message": f"Data plan {plan_code} sent to {mobile_number}",
                    }

                # Pending
                if tx_status == "pending" or code == "099":
                    return {
                        "success": True,
                        "transaction_id": data.get("requestId", request_id),
                        "request_id": request_id,
                        "message": f"Data purchase is processing. Check back shortly.",
                        "pending": True,
                    }

                # Failed
                error_msg = (
                    data.get("response_description")
                    or tx_data.get("response_description")
                    or "Transaction failed"
                )
                raise VTUAPIException(
                    self._handle_api_error(error_msg, data)
                )

            self._handle_status_code(status_code, data)

        except VTUAPIException:
            raise
        except httpx.TimeoutException:
            logger.error("VTPass data request timed out")
            raise VTUAPIException(self.ERROR_MESSAGES["SERVICE_UNAVAILABLE"])
        except Exception as exc:
            logger.error("Unhandled data API error: %s | Data: %s", exc, data if 'data' in dir() else 'N/A')
            raise VTUAPIException(self.ERROR_MESSAGES["UNKNOWN"])

    # ------------------------------------------------------------------
    # Transaction Requery
    # ------------------------------------------------------------------

    async def requery(self, request_id: str) -> Dict[str, Any]:
        """
        Requery a transaction to check its current status.

        This is a VTPass-exclusive feature not available on VTUnaija.

        Args:
            request_id: The request_id used when making the purchase

        Returns:
            {
                "success": bool,
                "status": str,  # "delivered", "pending", "failed"
                "transaction_id": str,
                "message": str
            }
        """
        if not self.api_key:
            raise VTUAPIException("VTPass API key not configured")

        endpoint = f"{self.base_url}/api/requery"

        try:
            logger.info("VTPass requery: POST %s (request_id=%s)", endpoint, request_id)

            result = await self._http_post(endpoint, {"request_id": request_id})
            status_code = result["status_code"]
            data = result["json"] or {}

            if status_code == 200:
                tx_data = data.get("content", {}).get("transactions", {})
                tx_status = str(tx_data.get("status", "unknown")).lower()
                tx_id = str(tx_data.get("transactionId", ""))

                return {
                    "success": tx_status == "delivered",
                    "status": tx_status,
                    "transaction_id": tx_id,
                    "request_id": request_id,
                    "message": data.get("response_description", ""),
                }

            self._handle_status_code(status_code, data)

        except VTUAPIException:
            raise
        except Exception as exc:
            logger.error("VTPass requery error: %s", exc, exc_info=True)
            raise VTUAPIException(self.ERROR_MESSAGES["UNKNOWN"])

    # ------------------------------------------------------------------
    # Error Handling
    # ------------------------------------------------------------------

    def _handle_api_error(self, error_message: str, response_data: Dict) -> str:
        """
        Convert API error to user-friendly message.

        Args:
            error_message: Raw error message from API
            response_data: Full response data for context

        Returns:
            User-friendly error message
        """
        error_lower = error_message.lower() if error_message else ""

        if "insufficient" in error_lower or "low balance" in error_lower:
            return self.ERROR_MESSAGES["INSUFFICIENT_BALANCE"]
        elif "invalid" in error_lower and "phone" in error_lower:
            return "Invalid phone number. Please check and try again."
        elif "invalid" in error_lower and "amount" in error_lower:
            return "Invalid amount. Airtime must be between ₦50 and ₦50,000."
        elif "sandbox" in error_lower:
            return error_message  # Pass sandbox-specific messages through
        elif "not found" in error_lower or "variation" in error_lower:
            return "Selected plan is no longer available. Please try another."
        elif "duplicate" in error_lower:
            return "This transaction was already processed."
        else:
            logger.warning("Unmapped VTPass error: %s", error_message)
            return self.ERROR_MESSAGES["UNKNOWN"]

    def _redact_sensitive_data(self, data: Dict) -> Dict:
        """
        Remove sensitive fields before logging.

        Args:
            data: Response or request data

        Returns:
            Redacted copy of data
        """
        if not isinstance(data, dict):
            return data

        redacted = data.copy()
        sensitive_keys = {"api_key", "secret_key", "public_key", "token", "password"}

        for key in sensitive_keys:
            if key in redacted:
                redacted[key] = "***REDACTED***"

        return redacted

    async def close(self):
        """Clean up resources (no persistent client to close)."""
        pass


# ── Phone number utilities ───────────────────────────────────────────────────

def validate_phone_number(phone: str) -> bool:
    """
    Validate Nigerian phone number format.

    Args:
        phone: Phone number to validate

    Returns:
        True if valid, False otherwise
    """
    cleaned = phone.replace(" ", "").replace("-", "").replace("+", "")

    if cleaned.startswith("234"):
        return len(cleaned) == 13 and cleaned.isdigit()
    elif cleaned.startswith("0"):
        return len(cleaned) == 11 and cleaned.isdigit()
    else:
        return False


def normalize_phone_number(phone: str) -> str:
    """
    Normalize phone number to standard format (08012345678).

    Args:
        phone: Phone number in any format

    Returns:
        Normalized phone number
    """
    cleaned = phone.replace(" ", "").replace("-", "").replace("+", "")

    if cleaned.startswith("234"):
        return "0" + cleaned[3:]

    return cleaned
