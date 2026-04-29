import aiohttp
import os
import io
from typing import Dict, Any, Optional
from whatsapp.config import WhatsAppConfig
import logging

logger = logging.getLogger(__name__)

class WhatsAppClient:

    def __init__(self):
        self.phone_number_id = WhatsAppConfig.PHONE_NUMBER_ID
        self.access_token = WhatsAppConfig.ACCESS_TOKEN
        self.api_base_url = WhatsAppConfig.META_API_BASE_URL
        self.send_url = f"{self.api_base_url}/{self.phone_number_id}/messages"
        self.media_url = f"{self.api_base_url}"

    async def send_text_message(
        self,
        to_phone_number: str,
        message_text: str
    ) -> Dict[str, Any]:
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to_phone_number,
            "type": "text",
            "text": {
                "preview_url": False,
                "body": message_text
            }
        }

        return await self._send_message(payload)

    async def send_interactive_buttons(
        self,
        to_phone_number: str,
        body_text: str,
        buttons: list
    ) -> Dict[str, Any]:
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to_phone_number,
            "type": "interactive",
            "interactive": {
                "type": "button",
                "body": {"text": body_text},
                "action": {
                    "buttons": buttons
                }
            }
        }

        return await self._send_message(payload)

    async def send_flow_message(
        self,
        to_phone_number: str,
        flow_id: str,
        flow_token: str,
        header_text: str,
        body_text: str,
        flow_cta: str,
        screen: str = "SPIN",
    ) -> Dict[str, Any]:
        """Send a WhatsApp Flow message to a user.

        The user sees a button (``flow_cta``) that opens a Flow screen.
        When the user completes the Flow, WhatsApp sends the result back
        to the webhook as an ``nfm_reply`` interactive message.
        """
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to_phone_number,
            "type": "interactive",
            "interactive": {
                "type": "flow",
                "header": {"type": "text", "text": header_text},
                "body": {"text": body_text},
                "action": {
                    "name": "flow",
                    "parameters": {
                        "flow_message_version": "3",
                        "flow_token": flow_token,
                        "flow_id": flow_id,
                        "flow_cta": flow_cta,
                        "flow_action": "navigate",
                        "flow_action_payload": {"screen": screen},
                    },
                },
            },
        }
        return await self._send_message(payload)

    # WhatsApp Cloud API limits for cta_url interactive messages.
    # Source: Meta Cloud API "interactive object" reference.
    CTA_DISPLAY_TEXT_MAX = 20    # button label
    CTA_HEADER_TEXT_MAX = 60
    CTA_BODY_TEXT_MAX = 1024
    CTA_FOOTER_TEXT_MAX = 60

    async def send_cta_url_message(
        self,
        to_phone_number: str,
        header_text: str,
        body_text: str,
        button_text: str,
        url: str,
        footer_text: str = "",
    ) -> Dict[str, Any]:
        """Send a WhatsApp interactive CTA URL button message.

        The user sees a tappable button that opens ``url`` in their browser.
        Field lengths are enforced client-side so we fail loudly in dev/CI
        instead of getting a (#131009) "Parameter value is not valid" error
        from Meta at runtime.
        """
        # Meta counts the button label in UTF-8 bytes (a slot emoji is 4
        # bytes), so the byte length is what actually trips the validator.
        if len(button_text.encode("utf-8")) > self.CTA_DISPLAY_TEXT_MAX:
            raise ValueError(
                f"CTA button_text exceeds {self.CTA_DISPLAY_TEXT_MAX}-byte "
                f"WhatsApp limit: {button_text!r}"
            )
        if len(header_text) > self.CTA_HEADER_TEXT_MAX:
            raise ValueError(
                f"CTA header_text exceeds {self.CTA_HEADER_TEXT_MAX}-char "
                "WhatsApp limit"
            )
        if len(body_text) > self.CTA_BODY_TEXT_MAX:
            raise ValueError(
                f"CTA body_text exceeds {self.CTA_BODY_TEXT_MAX}-char "
                "WhatsApp limit"
            )
        if footer_text and len(footer_text) > self.CTA_FOOTER_TEXT_MAX:
            raise ValueError(
                f"CTA footer_text exceeds {self.CTA_FOOTER_TEXT_MAX}-char "
                "WhatsApp limit"
            )

        interactive: Dict[str, Any] = {
            "type": "cta_url",
            "header": {"type": "text", "text": header_text},
            "body": {"text": body_text},
            "action": {
                "name": "cta_url",
                "parameters": {
                    "display_text": button_text,
                    "url": url,
                },
            },
        }
        if footer_text:
            interactive["footer"] = {"text": footer_text}

        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to_phone_number,
            "type": "interactive",
            "interactive": interactive,
        }
        return await self._send_message(payload)

    async def send_audio_message(
        self,
        to_phone_number: str,
        audio_url: str
    ) -> Dict[str, Any]:
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to_phone_number,
            "type": "audio",
            "audio": {
                "link": audio_url
            }
        }

        return await self._send_message(payload)

    async def upload_and_send_audio(
        self,
        to_phone_number: str,
        audio_bytes: bytes,
        caption: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Upload audio to WhatsApp Media API and send as audio message.

        Args:
            to_phone_number: Recipient phone number
            audio_bytes: Audio file bytes (MP3, OGG, AMR, etc.)
            caption: Optional caption (not typically used for audio)

        Returns:
            {"success": True/False, "media_id": str, "message_id": str}
        """
        try:
            # Step 1: Upload audio to WhatsApp Media API
            logger.info(f"📤 Uploading audio ({len(audio_bytes)} bytes) to WhatsApp Media API...")

            upload_url = f"{self.media_url}/{self.phone_number_id}/media"
            headers = {
                "Authorization": f"Bearer {self.access_token}"
            }

            form_data = aiohttp.FormData()
            form_data.add_field(
                'file',
                audio_bytes,
                filename='voice_response.mp3',
                content_type='audio/mpeg'
            )
            form_data.add_field('messaging_product', 'whatsapp')
            form_data.add_field('type', 'audio/mpeg')

            async with aiohttp.ClientSession() as session:
                # Upload media
                async with session.post(
                    upload_url,
                    data=form_data,
                    headers=headers
                ) as upload_resp:
                    if upload_resp.status != 200:
                        error_text = await upload_resp.text()
                        logger.error(f"❌ Audio upload failed: {upload_resp.status} - {error_text}")
                        return {"success": False, "error": f"Upload failed: {upload_resp.status}"}

                    upload_data = await upload_resp.json()
                    media_id = upload_data.get("id")

                    if not media_id:
                        logger.error(f"❌ No media_id in upload response: {upload_data}")
                        return {"success": False, "error": "No media ID returned"}

                    logger.info(f"✅ Audio uploaded successfully: media_id={media_id}")

            # Step 2: Send audio message using media_id
            payload = {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": to_phone_number,
                "type": "audio",
                "audio": {
                    "id": media_id
                }
            }

            send_result = await self._send_message(payload)

            if send_result.get("success"):
                message_id = send_result.get("data", {}).get("messages", [{}])[0].get("id")
                logger.info(f"✅ Audio message sent: message_id={message_id}")
                return {
                    "success": True,
                    "media_id": media_id,
                    "message_id": message_id
                }
            else:
                logger.error(f"❌ Failed to send audio message: {send_result.get('error')}")
                return {"success": False, "error": send_result.get("error")}

        except Exception as e:
            logger.error(f"❌ Error uploading/sending audio: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    async def upload_and_send_image(
        self,
        to_phone_number: str,
        image_bytes: bytes,
        caption: Optional[str] = None,
        filename: str = "win_card.png",
        mime_type: str = "image/png",
    ) -> Dict[str, Any]:
        """Upload an image to WhatsApp Media API and send it as an image message.

        Args:
            to_phone_number: Recipient phone number.
            image_bytes: PNG/JPEG bytes for the image.
            caption: Optional caption shown beneath the image.
            filename: Filename hint for the upload (cosmetic).
            mime_type: MIME type, defaults to image/png.

        Returns:
            {"success": bool, "media_id": str, "message_id": str} on success,
            otherwise {"success": False, "error": str}.
        """
        try:
            logger.info(
                "Uploading image (%d bytes, %s) to WhatsApp Media API",
                len(image_bytes), mime_type,
            )

            upload_url = f"{self.media_url}/{self.phone_number_id}/media"
            headers = {"Authorization": f"Bearer {self.access_token}"}

            form_data = aiohttp.FormData()
            form_data.add_field(
                "file",
                image_bytes,
                filename=filename,
                content_type=mime_type,
            )
            form_data.add_field("messaging_product", "whatsapp")
            form_data.add_field("type", mime_type)

            async with aiohttp.ClientSession() as session:
                async with session.post(upload_url, data=form_data, headers=headers) as upload_resp:
                    if upload_resp.status != 200:
                        error_text = await upload_resp.text()
                        logger.error("Image upload failed: %s - %s", upload_resp.status, error_text)
                        return {"success": False, "error": f"Upload failed: {upload_resp.status}"}

                    upload_data = await upload_resp.json()
                    media_id = upload_data.get("id")
                    if not media_id:
                        logger.error("No media_id in upload response: %s", upload_data)
                        return {"success": False, "error": "No media ID returned"}

                    logger.info("Image uploaded successfully: media_id=%s", media_id)

            image_payload: Dict[str, Any] = {"id": media_id}
            if caption:
                image_payload["caption"] = caption

            payload = {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": to_phone_number,
                "type": "image",
                "image": image_payload,
            }

            send_result = await self._send_message(payload)
            if send_result.get("success"):
                message_id = (
                    send_result.get("data", {}).get("messages", [{}])[0].get("id")
                )
                return {"success": True, "media_id": media_id, "message_id": message_id}

            logger.error("Failed to send image message: %s", send_result.get("error"))
            return {"success": False, "error": send_result.get("error")}

        except Exception as exc:
            logger.error("Error uploading/sending image: %s", exc, exc_info=True)
            return {"success": False, "error": str(exc)}

    async def download_media(self, media_id: str) -> Optional[bytes]:
        try:
            media_info_url = f"{self.media_url}/{media_id}"

            headers = {
                "Authorization": f"Bearer {self.access_token}"
            }

            async with aiohttp.ClientSession() as session:
                async with session.get(media_info_url, headers=headers) as resp:
                    if resp.status != 200:
                        logger.error(f"Failed to get media info: {resp.status}")
                        return None

                    media_info = await resp.json()
                    media_url = media_info.get("url")

                    if not media_url:
                        logger.error("No media URL in response")
                        return None

                async with session.get(media_url, headers=headers) as resp:
                    if resp.status != 200:
                        logger.error(f"Failed to download media: {resp.status}")
                        return None

                    media_bytes = await resp.read()
                    logger.info(f"Downloaded media: {len(media_bytes)} bytes")
                    return media_bytes

        except Exception as e:
            logger.error(f"Error downloading media: {e}", exc_info=True)
            return None

    async def _send_message(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json"
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.send_url,
                    json=payload,
                    headers=headers
                ) as response:
                    response_data = await response.json()

                    if response.status == 200:
                        logger.info(f"Message sent successfully: {response_data}")
                        return {"success": True, "data": response_data}
                    else:
                        logger.error(f"Failed to send message: {response_data}")
                        return {"success": False, "error": response_data}

        except Exception as e:
            logger.error(f"Error sending WhatsApp message: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    async def send_typing_indicator(self, message_id: str) -> Dict[str, Any]:
        """Mark an inbound message as read and show the typing indicator.

        Meta's current Cloud API expects typing indicators to be sent as a
        read-status update tied to the inbound `message_id`.
        WhatsApp dismisses the indicator after ~25 seconds or when the next
        reply is delivered, whichever comes first.
        """
        payload = {
            "messaging_product": "whatsapp",
            "status": "read",
            "message_id": message_id,
            "typing_indicator": {"type": "text"},
        }
        try:
            return await self._send_message(payload)
        except Exception:
            logger.debug("Typing indicator failed for %s (non-critical)", message_id)
            return {"success": False}

    async def mark_message_as_read(
        self,
        message_id: str
    ) -> Dict[str, Any]:
        payload = {
            "messaging_product": "whatsapp",
            "status": "read",
            "message_id": message_id
        }

        return await self._send_message(payload)

    async def transcribe_audio(self, audio_bytes: bytes) -> str:
        """
        Transcribe audio using Groq Whisper API.

        Args:
            audio_bytes: Audio file bytes (ogg, mp3, wav, etc.)

        Returns:
            Transcribed text
        """
        try:
            from groq import AsyncGroq

            groq_api_key = os.getenv("GROQ_API_KEY")
            if not groq_api_key:
                raise ValueError("GROQ_API_KEY not set")

            client = AsyncGroq(api_key=groq_api_key)

            # Create file-like object from bytes
            audio_file = io.BytesIO(audio_bytes)
            audio_file.name = "audio.ogg"  # Groq needs a filename

            # Call Groq Whisper API
            transcription = await client.audio.transcriptions.create(
                file=audio_file,
                model="whisper-large-v3",
                response_format="text",
                language="en",  # Can detect automatically, but explicit is better
                temperature=0.0  # Deterministic output
            )

            # Response is already a string with whisper-large-v3
            if isinstance(transcription, str):
                return transcription.strip()
            else:
                return transcription.text.strip()

        except Exception as e:
            logger.error(f"Audio transcription failed: {e}", exc_info=True)
            raise
