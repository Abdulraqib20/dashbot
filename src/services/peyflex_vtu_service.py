"""
Peyflex VTU Integration Service - Airtime, Data, and Electricity

Enables users to purchase airtime, data bundles, and pay electricity bills
through Peyflex VTU API integration.

Features:
- Airtime purchase (MTN, GLO, Airtel, 9mobile)
- Data bundle purchase
- Electricity bill payment
- Meter number validation
- Network and plan management
"""

import logging
import os
from typing import Dict, Any, Optional, List
import httpx

logger = logging.getLogger(__name__)


class PeyflexAPIException(Exception):
    """Exception raised for Peyflex API errors"""
    pass


class PeyflexVTUService:
    """
    Peyflex VTU API integration for airtime, data, and electricity services.

    Manages:
    - Airtime purchases
    - Data bundle purchases
    - Electricity bill payments
    - Service validation and verification
    """

    # Network provider IDs (used as-is in API, not integers)
    NETWORK_CODES = {
        "mtn": "mtn",
        "glo": "glo",
        "airtel": "airtel",
        "9mobile": "9mobile",
        "etisalat": "9mobile"  # Alias for 9mobile
    }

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
        "DUPLICATE_TRANSACTION": "Duplicate transaction detected. Please wait a moment before trying again."
    }

    def __init__(self):
        """Initialize Peyflex service with API credentials"""
        self.api_token = os.getenv("PEYFLEX_API_TOKEN")

        if not self.api_token:
            logger.warning("PEYFLEX_API_TOKEN not set - VTU features disabled")

        self.base_url = "https://client.peyflex.com.ng"
        self.headers = {
            "Authorization": f"Token {self.api_token}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        self.timeout = 30.0

    async def purchase_airtime(
        self,
        mobile_number: str,
        amount: float,
        network: str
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
            PeyflexAPIException: If API call fails
        """
        if not self.api_token:
            raise PeyflexAPIException("Peyflex API token not configured")

        # Validate inputs
        if amount < 50 or amount > 50000:
            raise PeyflexAPIException(self.ERROR_MESSAGES["INVALID_AMOUNT"])

        # Validate and get network code
        network_code = self.get_network_code(network)
        if network_code is None:
            raise PeyflexAPIException(f"Unsupported network: {network}")

        network_upper = network.upper()

        # Peyflex API endpoint (correct endpoint from API documentation)
        endpoint = f"{self.base_url}/api/airtime/topup/"
        payload = {
            "network": network_code,  # String format: "mtn", "glo", etc.
            "amount": int(amount),
            "mobile_number": mobile_number
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                logger.info(
                    f"Peyflex API call: POST {endpoint} "
                    f"(network={network}, amount={amount})"
                )

                response = await client.post(
                    endpoint,
                    headers=self.headers,
                    json=payload
                )

                # Log raw response first
                logger.info(
                    f"Peyflex response: status_code={response.status_code}, "
                    f"content_type={response.headers.get('content-type')}, "
                    f"text={response.text[:200]}"  # First 200 chars
                )

                # Try to parse JSON
                try:
                    data = response.json()
                except Exception as e:
                    logger.error(f"Failed to parse JSON response: {e}")
                    logger.error(f"Raw response: {response.text}")
                    raise PeyflexAPIException(
                        f"Invalid API response format. Status: {response.status_code}"
                    )

                # Log response (redact sensitive data)
                logger.info(
                    f"Peyflex parsed data: {self._redact_sensitive_data(data)}"
                )

                # Success response (Peyflex returns 200 with status="SUCCESS")
                if response.status_code == 200:
                    status = data.get("status", "").upper()
                    if status == "SUCCESS":
                        return {
                            "success": True,
                            "transaction_id": str(data.get("transaction_id", data.get("reference"))),
                            "amount": amount,
                            "mobile_number": mobile_number,
                            "network": network_upper,
                            "message": data.get("message", "Airtime purchase successful"),
                            "balance": data.get("balance"),  # Remaining balance
                            "charged": data.get("charged"),  # Amount charged
                            "reference": data.get("reference")  # Peyflex reference
                        }
                    else:
                        # API returned 200 but status is not SUCCESS
                        error_msg = data.get("message", "Unknown error")
                        raise PeyflexAPIException(self._handle_api_error(error_msg, data))

                # Error responses
                elif response.status_code == 400:
                    error_msg = data.get("message", "Invalid request")
                    raise PeyflexAPIException(self._handle_api_error(error_msg, data))

                elif response.status_code == 401:
                    raise PeyflexAPIException(self.ERROR_MESSAGES["UNAUTHORIZED"])

                elif response.status_code == 403:
                    raise PeyflexAPIException(self.ERROR_MESSAGES["INSUFFICIENT_BALANCE"])

                elif response.status_code == 503:
                    raise PeyflexAPIException(self.ERROR_MESSAGES["SERVICE_UNAVAILABLE"])

                else:
                    error_msg = data.get("message", "Unknown error")
                    logger.error(
                        f"Unexpected Peyflex response: {response.status_code} - {error_msg}"
                    )
                    raise PeyflexAPIException(self.ERROR_MESSAGES["UNKNOWN"])

        except httpx.TimeoutException:
            logger.error(f"Peyflex API timeout for airtime purchase: {mobile_number}")
            raise PeyflexAPIException(self.ERROR_MESSAGES["TIMEOUT"])

        except httpx.RequestError as e:
            logger.error(f"Peyflex API request failed: {e}")
            raise PeyflexAPIException(self.ERROR_MESSAGES["NETWORK_ERROR"])

        except PeyflexAPIException:
            # Re-raise our custom exceptions
            raise

        except Exception as e:
            logger.error(f"Unexpected error in Peyflex API call: {e}", exc_info=True)
            raise PeyflexAPIException(self.ERROR_MESSAGES["UNKNOWN"])

    async def get_balance(self) -> Dict[str, Any]:
        """
        Get Peyflex account balance.

        Returns:
            {
                "success": bool,
                "balance": float,
                "currency": str,
                "message": str
            }

        Raises:
            PeyflexAPIException: If API call fails
        """
        if not self.api_token:
            raise PeyflexAPIException("Peyflex API token not configured")

        endpoint = f"{self.base_url}/api/wallet/balance/"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                logger.info(f"Fetching Peyflex balance: GET {endpoint}")

                response = await client.get(endpoint, headers=self.headers)

                # Log response
                logger.info(
                    f"Peyflex balance response: status_code={response.status_code}, "
                    f"text={response.text[:200]}"
                )

                # Parse JSON
                try:
                    data = response.json()
                except Exception as e:
                    logger.error(f"Failed to parse balance response: {e}")
                    raise PeyflexAPIException("Failed to fetch balance")

                if response.status_code == 200:
                    # Peyflex returns "wallet_credit" not "balance"
                    balance = float(data.get("wallet_credit", data.get("balance", 0)))
                    return {
                        "success": True,
                        "balance": balance,
                        "currency": "NGN",
                        "message": f"Balance: ₦{balance:,.2f}"
                    }
                else:
                    error_msg = data.get("message", "Failed to fetch balance")
                    logger.error(f"Peyflex balance check failed: {error_msg}")
                    raise PeyflexAPIException(error_msg)

        except httpx.TimeoutException:
            logger.error("Peyflex balance check timed out")
            raise PeyflexAPIException("Balance check timed out")

        except httpx.RequestError as e:
            logger.error(f"Peyflex balance check request failed: {e}")
            raise PeyflexAPIException("Network error while checking balance")

        except PeyflexAPIException:
            raise

        except Exception as e:
            logger.error(f"Unexpected error checking Peyflex balance: {e}", exc_info=True)
            raise PeyflexAPIException("Failed to check balance")

    async def check_sufficient_balance(self, required_amount: float) -> bool:
        """
        Check if Peyflex account has sufficient balance for a transaction.

        Args:
            required_amount: Amount needed in Naira

        Returns:
            True if sufficient balance, False otherwise

        Raises:
            PeyflexAPIException: If balance check fails
        """
        balance_info = await self.get_balance()
        current_balance = balance_info.get("balance", 0)

        logger.info(
            f"Balance check: Required=₦{required_amount:,.2f}, "
            f"Available=₦{current_balance:,.2f}"
        )

        return current_balance >= required_amount

    async def get_airtime_networks(self) -> List[Dict[str, Any]]:
        """
        Get list of available airtime networks.

        Returns:
            List of networks with codes and names
        """
        if not self.api_token:
            raise PeyflexAPIException("Peyflex API token not configured")

        endpoint = f"{self.base_url}/api/airtime/networks/"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(endpoint, headers=self.headers)
                data = response.json()

                if response.status_code == 200:
                    return data.get("networks", [])
                else:
                    logger.warning(f"Failed to fetch airtime networks: {data}")
                    return []

        except Exception as e:
            logger.error(f"Error fetching airtime networks: {e}")
            return []

    async def get_data_networks(self) -> List[Dict[str, Any]]:
        """
        Get list of available data networks.

        Returns:
            List of networks with identifiers and names
        """
        if not self.api_token:
            raise PeyflexAPIException("Peyflex API token not configured")

        endpoint = f"{self.base_url}/api/data/networks/"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(endpoint, headers=self.headers)
                data = response.json()

                if response.status_code == 200:
                    return data.get("networks", [])
                else:
                    logger.warning(f"Failed to fetch data networks: {data}")
                    return []

        except Exception as e:
            logger.error(f"Error fetching data networks: {e}")
            return []

    async def get_data_plans(self, network_identifier: str) -> List[Dict[str, Any]]:
        """
        Get available data plans for a network.

        Args:
            network_identifier: Network identifier (e.g., "mtn_gifting_data", "glo_data")

        Returns:
            List of data plans with plan_code, amount, and label
        """
        if not self.api_token:
            logger.error("PEYFLEX_API_TOKEN not set - cannot fetch data plans")
            raise PeyflexAPIException("Peyflex API token not configured")

        endpoint = f"{self.base_url}/api/data/plans/"
        logger.info(f"📡 Fetching data plans: {endpoint}?network={network_identifier}")

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(
                    endpoint,
                    headers=self.headers,
                    params={"network": network_identifier}
                )

                logger.info(f"📡 Peyflex response: status={response.status_code}")

                try:
                    data = response.json()
                except Exception as e:
                    logger.error(f"Failed to parse JSON response: {e}")
                    logger.error(f"Raw response: {response.text[:500]}")
                    return []

                if response.status_code == 200:
                    plans = data.get("plans", [])
                    logger.info(f"✅ Got {len(plans)} plans for {network_identifier}")
                    return plans
                elif response.status_code == 403:
                    logger.error(f"❌ 403 Forbidden - Check PEYFLEX_API_TOKEN")
                    logger.error(f"Response: {data}")
                    return []
                else:
                    logger.warning(f"❌ Failed to fetch data plans for {network_identifier}: status={response.status_code}, data={data}")
                    return []

        except Exception as e:
            logger.error(f"❌ Exception fetching data plans for {network_identifier}: {e}", exc_info=True)
            return []


    async def purchase_data(
        self,
        mobile_number: str,
        plan_code: str,
        network_identifier: str
    ) -> Dict[str, Any]:
        """
        Purchase data bundle for a phone number.

        Args:
            mobile_number: Phone number (e.g., "08012345678")
            plan_code: Data plan code (e.g., "M2GBS")
            network_identifier: Network identifier (e.g., "mtn_gifting_data")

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
            PeyflexAPIException: If API call fails
        """
        if not self.api_token:
            raise PeyflexAPIException("Peyflex API token not configured")

        # Peyflex data purchase endpoint
        endpoint = f"{self.base_url}/api/data/purchase/"
        payload = {
            "network": network_identifier,
            "plan_code": plan_code,
            "mobile_number": mobile_number
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                logger.info(
                    f"Peyflex data purchase: POST {endpoint} "
                    f"(network={network_identifier}, plan={plan_code})"
                )

                response = await client.post(
                    endpoint,
                    headers=self.headers,
                    json=payload
                )

                # Log raw response
                logger.info(
                    f"Peyflex data response: status_code={response.status_code}, "
                    f"text={response.text[:200]}"
                )

                # Parse JSON
                try:
                    data = response.json()
                except Exception as e:
                    logger.error(f"Failed to parse JSON response: {e}")
                    logger.error(f"Raw response: {response.text}")
                    raise PeyflexAPIException(
                        f"Invalid API response format. Status: {response.status_code}"
                    )

                # Log response (redact sensitive data)
                logger.info(
                    f"Peyflex parsed data: {self._redact_sensitive_data(data)}"
                )

                # Success response
                if response.status_code == 200:
                    status = data.get("status", "").upper()
                    if status == "SUCCESS":
                        return {
                            "success": True,
                            "transaction_id": str(data.get("transaction_id", data.get("reference"))),
                            "mobile_number": mobile_number,
                            "network": network_identifier,
                            "plan": data.get("plan", plan_code),
                            "message": data.get("message", "Data purchase successful"),
                            "balance": data.get("balance"),
                            "charged": data.get("charged"),
                            "reference": data.get("reference")
                        }
                    else:
                        error_msg = data.get("message", "Unknown error")
                        raise PeyflexAPIException(self._handle_api_error(error_msg, data))

                # Error responses
                elif response.status_code == 400:
                    error_msg = data.get("message", data.get("error", "Invalid request"))
                    raise PeyflexAPIException(self._handle_api_error(error_msg, data))

                elif response.status_code == 401:
                    raise PeyflexAPIException(self.ERROR_MESSAGES["UNAUTHORIZED"])

                elif response.status_code == 403:
                    raise PeyflexAPIException(self.ERROR_MESSAGES["INSUFFICIENT_BALANCE"])

                elif response.status_code == 503:
                    raise PeyflexAPIException(self.ERROR_MESSAGES["SERVICE_UNAVAILABLE"])

                else:
                    error_msg = data.get("message", data.get("error", "Unknown error"))
                    logger.error(
                        f"Unexpected Peyflex response: {response.status_code} - {error_msg}"
                    )
                    raise PeyflexAPIException(self.ERROR_MESSAGES["UNKNOWN"])

        except httpx.TimeoutException:
            logger.error(f"Peyflex API timeout for data purchase: {mobile_number}")
            raise PeyflexAPIException(self.ERROR_MESSAGES["TIMEOUT"])

        except httpx.RequestError as e:
            logger.error(f"Peyflex API request failed: {e}")
            raise PeyflexAPIException(self.ERROR_MESSAGES["NETWORK_ERROR"])

        except PeyflexAPIException:
            raise

        except Exception as e:
            logger.error(f"Unexpected error in Peyflex data API call: {e}", exc_info=True)
            raise PeyflexAPIException(self.ERROR_MESSAGES["UNKNOWN"])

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

        # Map common error patterns to user-friendly messages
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
            # Return generic error but log the actual error for debugging
            logger.error(f"Unhandled API error: {error_message} | Data: {response_data}")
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

    def get_network_code(self, network_name: str) -> Optional[str]:
        """
        Get network code from network name.

        Args:
            network_name: Network name (case-insensitive)

        Returns:
            Network code or None if not found
        """
        return self.NETWORK_CODES.get(network_name.lower())

    def get_network_name(self, network_code: str) -> Optional[str]:
        """
        Get network name from network code.

        Args:
            network_code: Network code

        Returns:
            Network name or None if not found
        """
        for name, code in self.NETWORK_CODES.items():
            if code == network_code:
                return name
        return None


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
