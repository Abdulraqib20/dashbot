"""
VTUnaija VTU Integration Service - Airtime, Data, and Electricity

Enables users to purchase airtime, data bundles, and pay electricity bills
through VTUnaija API integration.

Uses httpx async HTTP client for all API calls.

Features:
- Airtime purchase (MTN, GLO, Airtel, 9mobile)
- Data bundle purchase
- Account balance checking
- Network and plan management
- Sandbox support for testing
"""

import logging
import os
import uuid
from typing import Dict, Any, Optional, List

import httpx

logger = logging.getLogger(__name__)


class VTUAPIException(Exception):
    """Exception raised for VTU API errors"""
    pass


class VTUnaijaVTUService:
    """
    VTUnaija API integration for airtime, data, and electricity services.

    Manages:
    - Airtime purchases
    - Data bundle purchases
    - Account balance checks
    - Service validation and verification

    Env vars:
    - VTUNAIJA_API_TOKEN: API token from VTUnaija dashboard
    - VTUNAIJA_BASE_URL: Override base URL (auto-selects sandbox in non-production)
    - ENVIRONMENT: "production" for live, anything else for sandbox
    """

    # VTUnaija uses integer network IDs
    NETWORK_CODES: Dict[str, int] = {
        "mtn": 1,
        "glo": 2,
        "9mobile": 3,
        "airtel": 4,
        "etisalat": 3,  # Alias for 9mobile
    }

    # Reverse mapping: integer ID → network name
    NETWORK_NAMES: Dict[int, str] = {
        1: "mtn",
        2: "glo",
        3: "9mobile",
        4: "airtel",
    }

    SANDBOX_BASE_URL = "https://sandbox.vtunaija.com.ng"
    LIVE_BASE_URL = "https://vtunaija.com.ng"

    # User-friendly error messages
    ERROR_MESSAGES = {
        "INSUFFICIENT_BALANCE": "Service provider balance is low. Please contact support.",
        "INVALID_PHONE": "Invalid phone number. Please check and try again.",
        "INVALID_AMOUNT": "Invalid amount. Please enter a valid amount.",
        "NETWORK_ERROR": "Network temporarily unavailable. Please try again in a few minutes.",
        "INVALID_METER": "Invalid meter number. Please check and try again.",
        "SERVICE_UNAVAILABLE": "Service temporarily unavailable. We'll refund your money immediately.",
        "TIMEOUT": "Request timed out. Checking transaction status...",
        "UNKNOWN": "Something went wrong. Your money has been refunded.",
        "UNAUTHORIZED": "Service authentication failed. Please contact support.",
        "DUPLICATE_TRANSACTION": "Duplicate transaction detected. Please wait a moment before trying again.",
    }

    def __init__(self):
        """Initialize VTUnaija service with API credentials."""
        self.api_token = os.getenv("VTUNAIJA_API_TOKEN")

        if not self.api_token:
            logger.warning("VTUNAIJA_API_TOKEN not set - VTU features disabled")

        # Auto-select sandbox or live based on environment
        env = os.getenv("ENVIRONMENT", "local").strip().lower()
        default_url = self.LIVE_BASE_URL if env == "production" else self.SANDBOX_BASE_URL

        self.base_url = os.getenv("VTUNAIJA_BASE_URL", default_url).rstrip("/")
        self.is_sandbox = "sandbox" in self.base_url

        self.headers = {
            "Authorization": f"Token {self.api_token}",
            "Content-Type": "application/json",
        }
        self.timeout = 30.0

        if self.is_sandbox:
            logger.info("VTUnaija: using SANDBOX environment (%s)", self.base_url)
        else:
            logger.info("VTUnaija: using LIVE environment (%s)", self.base_url)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_request_id(self) -> str:
        """Generate a unique request ID for idempotency."""
        return str(uuid.uuid4())

    @staticmethod
    def _parse_balance(raw: Any) -> float:
        """Parse a balance value that may be a formatted string like '₦100,000.00'."""
        if isinstance(raw, (int, float)):
            return float(raw)
        s = str(raw).replace("₦", "").replace(",", "").replace(" ", "").strip()
        try:
            return float(s)
        except ValueError:
            return 0.0

    def _handle_status_code(self, status_code: int, data: dict) -> None:
        """Raise appropriate exception for non-200 status codes."""
        if status_code == 400:
            error_msg = data.get("message", data.get("error", "Invalid request"))
            raise VTUAPIException(self._handle_api_error(error_msg, data))
        elif status_code == 401:
            raise VTUAPIException(self.ERROR_MESSAGES["UNAUTHORIZED"])
        elif status_code == 403:
            raise VTUAPIException(self.ERROR_MESSAGES["INSUFFICIENT_BALANCE"])
        elif status_code in (500, 502, 503):
            raise VTUAPIException(self.ERROR_MESSAGES["SERVICE_UNAVAILABLE"])
        else:
            error_msg = data.get("message", data.get("error", "Unknown error"))
            logger.error(
                "Unexpected VTUnaija response: %s - %s", status_code, error_msg
            )
            raise VTUAPIException(self.ERROR_MESSAGES["UNKNOWN"])

    async def _http_get(self, url: str) -> Dict[str, Any]:
        """Async GET request via httpx."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(url, headers=self.headers)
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
            response = await client.post(url, headers=self.headers, json=payload)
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
    # Airtime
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
                "amount": float,
                "mobile_number": str,
                "network": str,
                "message": str
            }

        Raises:
            VTUAPIException: If API call fails
        """
        if not self.api_token:
            raise VTUAPIException("VTUnaija API token not configured")

        if amount < 50 or amount > 50000:
            raise VTUAPIException(self.ERROR_MESSAGES["INVALID_AMOUNT"])

        network_code = self.get_network_code(network)
        if network_code is None:
            raise VTUAPIException(f"Unsupported network: {network}")

        network_upper = network.upper()
        endpoint = f"{self.base_url}/api/topup/"
        request_id = self._make_request_id()
        payload = {
            "network": network_code,
            "amount": int(amount),
            "mobile_number": mobile_number,
            "Ported_number": True,
            "airtime_type": "VTU",
            "request-id": request_id,
        }

        try:
            logger.info(
                "VTUnaija API call: POST %s (network=%s, amount=%s, request_id=%s)",
                endpoint, network, amount, request_id,
            )

            result = await self._http_post(endpoint, payload)
            status_code = result["status_code"]
            data = result["json"] or {}

            logger.info(
                "VTUnaija response: status_code=%s, data=%s",
                status_code, self._redact_sensitive_data(data),
            )

            if status_code == 200:
                api_status = str(data.get("Status", data.get("status", ""))).upper()
                if api_status in ("SUCCESS", "SUCCESSFUL"):
                    return {
                        "success": True,
                        "transaction_id": str(
                            data.get("transaction_id")
                            or data.get("ident")
                            or data.get("request-id")
                            or request_id
                        ),
                        "amount": amount,
                        "mobile_number": mobile_number,
                        "network": network_upper,
                        "message": data.get(
                            "api_response", data.get("message", "Airtime purchase successful")
                        ),
                        "balance": data.get("balance_after"),
                        "charged": data.get("amount_charged"),
                        "reference": data.get("ident", request_id),
                    }
                else:
                    error_msg = data.get(
                        "api_response", data.get("message", data.get("response_description", "Unknown error"))
                    )
                    raise VTUAPIException(self._handle_api_error(error_msg, data))

            self._handle_status_code(status_code, data)

        except VTUAPIException:
            raise

        except httpx.TimeoutException:
            logger.error("VTUnaija API timeout for airtime purchase: %s", mobile_number)
            raise VTUAPIException(self.ERROR_MESSAGES["TIMEOUT"])

        except httpx.HTTPError as e:
            logger.error("VTUnaija API request failed: %s", e)
            raise VTUAPIException(self.ERROR_MESSAGES["NETWORK_ERROR"])

        except Exception as e:
            logger.error("Unexpected error in VTUnaija API call: %s", e, exc_info=True)
            raise VTUAPIException(self.ERROR_MESSAGES["UNKNOWN"])

    # ------------------------------------------------------------------
    # Balance
    # ------------------------------------------------------------------

    async def get_balance(self) -> Dict[str, Any]:
        """
        Get VTUnaija account balance.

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
        if not self.api_token:
            raise VTUAPIException("VTUnaija API token not configured")

        endpoint = f"{self.base_url}/api/user/"

        try:
            logger.info("Fetching VTUnaija balance: POST %s", endpoint)

            result = await self._http_post(endpoint, {})
            status_code = result["status_code"]
            data = result["json"] or {}

            logger.info(
                "VTUnaija balance response: status_code=%s, data=%s",
                status_code, data,
            )

            if status_code == 200:
                # VTUnaija returns balance inside "user" object as formatted string
                user_data = data.get("user", data)
                raw_balance = (
                    user_data.get("wallet_balance")
                    or user_data.get("wallet_credit")
                    or user_data.get("balance")
                    or "0"
                )
                # Parse formatted balance like "₦100,000.00" to float
                balance = self._parse_balance(raw_balance)
                return {
                    "success": True,
                    "balance": balance,
                    "currency": "NGN",
                    "message": f"Balance: ₦{balance:,.2f}",
                }
            else:
                error_msg = data.get("message", "Failed to fetch balance")
                logger.error("VTUnaija balance check failed: %s", error_msg)
                raise VTUAPIException(error_msg)

        except VTUAPIException:
            raise

        except httpx.TimeoutException:
            logger.error("VTUnaija balance check timed out")
            raise VTUAPIException("Network error while checking balance")

        except Exception as e:
            logger.error(
                "Unexpected error checking VTUnaija balance: %s", e, exc_info=True
            )
            raise VTUAPIException("Failed to check balance")

    async def check_sufficient_balance(self, required_amount: float) -> bool:
        """
        Check if VTUnaija account has sufficient balance for a transaction.

        Args:
            required_amount: Amount needed in Naira

        Returns:
            True if sufficient balance, False otherwise

        Raises:
            VTUAPIException: If balance check fails
        """
        balance_info = await self.get_balance()
        current_balance = balance_info.get("balance", 0)

        logger.info(
            "Balance check: Required=₦%s, Available=₦%s",
            f"{required_amount:,.2f}", f"{current_balance:,.2f}",
        )

        return current_balance >= required_amount

    # ------------------------------------------------------------------
    # Airtime / Data network listing
    # ------------------------------------------------------------------

    async def get_airtime_networks(self) -> List[Dict[str, Any]]:
        """
        Get list of available airtime networks.

        Returns:
            List of networks with codes and names
        """
        # VTUnaija uses fixed network IDs; return them directly
        return [
            {"code": code, "name": name.upper(), "identifier": name}
            for name, code in self.NETWORK_CODES.items()
            if name != "etisalat"  # Skip alias
        ]

    async def get_data_networks(self) -> List[Dict[str, Any]]:
        """
        Get list of available data networks.

        Returns:
            List of networks with identifiers and names
        """
        # Same as airtime networks for VTUnaija
        return await self.get_airtime_networks()

    async def get_data_plans(self, network_identifier: str) -> List[Dict[str, Any]]:
        """
        Get available data plans for a network.

        Args:
            network_identifier: Network identifier (e.g., "mtn", "glo") or
                                VTUnaija network ID as string

        Returns:
            List of data plans with plan_code, amount, and label
        """
        if not self.api_token:
            logger.error("VTUNAIJA_API_TOKEN not set - cannot fetch data plans")
            raise VTUAPIException("VTUnaija API token not configured")

        url = f"{self.base_url}/api/listdataplans/"
        logger.info("📡 Fetching data plans: POST %s", url)

        try:
            result = await self._http_post(url, {})
            status_code = result["status_code"]
            data = result["json"]

            logger.info("📡 VTUnaija response: status=%s, keys=%s", status_code,
                        list(data.keys()) if isinstance(data, dict) else f"list[{len(data)}]" if isinstance(data, list) else type(data).__name__)

            if data is None:
                logger.error("Failed to parse JSON response")
                return []

            if status_code == 200:
                # VTUnaija returns all plans under "dataplans" key
                all_plans = (
                    data.get("dataplans")
                    or data.get("plans")
                    or data.get("data")
                    or (data if isinstance(data, list) else [])
                )
                if not isinstance(all_plans, list):
                    return []

                # Resolve the target network name for filtering
                if network_identifier.isdigit():
                    target_network_name = (self.NETWORK_NAMES.get(int(network_identifier)) or "").upper()
                else:
                    target_network_name = network_identifier.split("_")[0].upper()

                # Filter plans for the requested network
                filtered = []
                for p in all_plans:
                    plan_network_name = str(
                        p.get("the_network_name", p.get("network_name", p.get("network", "")))
                    ).upper()

                    if target_network_name and plan_network_name == target_network_name:
                        # Normalize field names for compatibility with VTUPlansCache._parse_plan
                        plan_price = float(
                            p.get("price_for_basicuser")
                            or p.get("plan_amount")
                            or p.get("amount")
                            or 0
                        )
                        plan_label = (
                            p.get("size")
                            or p.get("plan_name")
                            or p.get("plan")
                            or p.get("plan_size")
                            or ""
                        )
                        data_type = p.get("the_datatype_name", "")
                        duration = p.get("duration", "")
                        if data_type or duration:
                            plan_label = f"{plan_label} {data_type} ({duration} Days)".strip()

                        filtered.append({
                            "plan_code": str(p.get("data_plan_id", p.get("id", p.get("dataplan_id", "")))),
                            "amount": plan_price,
                            "label": plan_label,
                            "network": plan_network_name,
                            "network_name": plan_network_name,
                        })

                logger.info(
                    "✅ Got %d plans for network %s (from %d total)",
                    len(filtered), network_identifier, len(all_plans),
                )
                return filtered
            elif status_code == 403:
                logger.error("❌ 403 Forbidden - Check VTUNAIJA_API_TOKEN")
                return []
            else:
                logger.warning(
                    "❌ Failed to fetch data plans for %s: status=%s, data=%s",
                    network_identifier, status_code, data,
                )
                return []

        except Exception as e:
            logger.error(
                "❌ Exception fetching data plans for %s: %s",
                network_identifier, e, exc_info=True,
            )
            return []

    # ------------------------------------------------------------------
    # Data purchase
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
            plan_code: Data plan code/ID
            network_identifier: Network identifier (e.g., "mtn", "glo")

        Returns:
            {
                "success": bool,
                "transaction_id": str,
                "mobile_number": str,
                "network": str,
                "plan": str,
                "message": str
            }

        Raises:
            VTUAPIException: If API call fails
        """
        if not self.api_token:
            raise VTUAPIException("VTUnaija API token not configured")

        # Resolve network ID
        if network_identifier.isdigit():
            network_id = int(network_identifier)
        else:
            base_name = network_identifier.split("_")[0].lower()
            network_id = self.NETWORK_CODES.get(base_name)
            if network_id is None:
                raise VTUAPIException(f"Unsupported network: {network_identifier}")

        endpoint = f"{self.base_url}/api/data/"
        request_id = self._make_request_id()
        payload = {
            "network": network_id,
            "mobile_number": mobile_number,
            "plan": plan_code,
            "Ported_number": True,
            "request-id": request_id,
        }

        try:
            logger.info(
                "VTUnaija data purchase: POST %s (network=%s, plan=%s, request_id=%s)",
                endpoint, network_identifier, plan_code, request_id,
            )

            result = await self._http_post(endpoint, payload)
            status_code = result["status_code"]
            data = result["json"]

            if data is None:
                raise VTUAPIException(
                    f"Invalid API response format. Status: {status_code}"
                )

            logger.info(
                "VTUnaija data response: status_code=%s, data=%s",
                status_code, self._redact_sensitive_data(data),
            )

            if status_code == 200:
                api_status = str(data.get("Status", data.get("status", ""))).upper()
                if api_status in ("SUCCESS", "SUCCESSFUL"):
                    return {
                        "success": True,
                        "transaction_id": str(
                            data.get("transaction_id")
                            or data.get("ident")
                            or data.get("request-id")
                            or request_id
                        ),
                        "mobile_number": mobile_number,
                        "network": network_identifier,
                        "plan": data.get("plan_name", plan_code),
                        "message": data.get(
                            "api_response", data.get("message", "Data purchase successful")
                        ),
                        "balance": data.get("balance_after"),
                        "charged": data.get("amount_charged"),
                        "reference": data.get("ident", request_id),
                    }
                else:
                    error_msg = data.get(
                        "api_response", data.get("message", data.get("response_description", "Unknown error"))
                    )
                    raise VTUAPIException(self._handle_api_error(error_msg, data))

            self._handle_status_code(status_code, data)

        except VTUAPIException:
            raise

        except httpx.TimeoutException:
            logger.error(
                "VTUnaija API timeout for data purchase: %s", mobile_number
            )
            raise VTUAPIException(self.ERROR_MESSAGES["TIMEOUT"])

        except httpx.HTTPError as e:
            logger.error("VTUnaija API request failed: %s", e)
            raise VTUAPIException(self.ERROR_MESSAGES["NETWORK_ERROR"])

        except Exception as e:
            logger.error(
                "Unexpected error in VTUnaija data API call: %s", e, exc_info=True
            )
            raise VTUAPIException(self.ERROR_MESSAGES["UNKNOWN"])

    # ------------------------------------------------------------------
    # Error handling helpers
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
        error_lower = error_message.lower()

        if "insufficient" in error_lower or "balance" in error_lower:
            return self.ERROR_MESSAGES["INSUFFICIENT_BALANCE"]
        elif "invalid" in error_lower and "phone" in error_lower:
            return self.ERROR_MESSAGES["INVALID_PHONE"]
        elif "invalid" in error_lower and "amount" in error_lower:
            return self.ERROR_MESSAGES["INVALID_AMOUNT"]
        elif "network" in error_lower or "unavailable" in error_lower:
            return self.ERROR_MESSAGES["NETWORK_ERROR"]
        elif "duplicate" in error_lower:
            return self.ERROR_MESSAGES["DUPLICATE_TRANSACTION"]
        else:
            logger.error(
                "Unhandled API error: %s | Data: %s", error_message, response_data
            )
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
        sensitive_keys = ["Authorization", "token", "api_key", "secret"]

        for key in sensitive_keys:
            if key in redacted:
                redacted[key] = "***REDACTED***"

        return redacted

    def get_network_code(self, network_name: str) -> Optional[int]:
        """
        Get network code from network name.

        Args:
            network_name: Network name (case-insensitive)

        Returns:
            Network code (int) or None if not found
        """
        return self.NETWORK_CODES.get(network_name.lower())

    def get_network_name(self, network_code: int) -> Optional[str]:
        """
        Get network name from network code.

        Args:
            network_code: Network code (int)

        Returns:
            Network name or None if not found
        """
        return self.NETWORK_NAMES.get(network_code)


# Validation helper function
def validate_phone_number(phone: str) -> bool:
    """
    Validate Nigerian phone number format.

    Args:
        phone: Phone number to validate

    Returns:
        True if valid, False otherwise
    """
    # Remove spaces and special characters
    cleaned = phone.replace(" ", "").replace("-", "").replace("+", "")

    # Nigerian numbers: 11 digits starting with 0, or 13 digits starting with 234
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
    # Remove spaces and special characters
    cleaned = phone.replace(" ", "").replace("-", "").replace("+", "")

    # Convert 234... format to 0... format
    if cleaned.startswith("234"):
        return "0" + cleaned[3:]

    return cleaned
