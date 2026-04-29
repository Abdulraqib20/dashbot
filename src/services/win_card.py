"""Win-card image renderer for DashBot Workers' Day giveaway.

Generates a celebratory PNG image to attach to WhatsApp when a user
receives airtime or data. Uses Pillow only, no external assets required.

The design mirrors a "You Won!" modal: confetti, heading, big amount in
green, phone number in an input-style box, and a delivered badge.
"""

from __future__ import annotations

import logging
import random
from io import BytesIO
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


# ── Layout constants ────────────────────────────────────────────────────────

CARD_WIDTH = 900
CARD_HEIGHT = 980
CARD_MARGIN = 60
CARD_RADIUS = 48

BG_COLOR = (15, 18, 22)            # dark backdrop
CARD_COLOR = (255, 255, 255)
SHADOW_COLOR = (0, 0, 0, 70)

TEXT_PRIMARY = (20, 24, 28)
TEXT_MUTED = (110, 118, 128)
ACCENT_GREEN = (34, 168, 95)        # the bright green from the reference
ACCENT_GREEN_DARK = (24, 134, 73)
INPUT_BORDER = (220, 224, 230)
INPUT_BG = (250, 251, 252)

CONFETTI_PALETTE = [
    (255, 188, 66),
    (236, 72, 86),
    (66, 165, 245),
    (66, 200, 130),
    (174, 122, 255),
    (255, 130, 92),
]


# ── Fonts ───────────────────────────────────────────────────────────────────

_FONT_CANDIDATES = [
    # macOS
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    # Linux (DejaVu ships with matplotlib + most distros)
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    # Windows
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    """Load a TrueType font, falling back through known system paths."""
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ── Public API ──────────────────────────────────────────────────────────────

def render_win_card(
    *,
    amount: int,
    phone: str,
    network: str,
    product_label: str,
    headline: str = "You Won!",
    subtitle: Optional[str] = None,
) -> bytes:
    """Render a Workers' Day win card and return PNG bytes.

    Args:
        amount: Reward value in Naira (e.g. 200).
        phone: Delivery phone number, shown in full as a confirmation.
        network: Telco name (mtn, glo, airtel, 9mobile).
        product_label: Short label for the badge ("Airtime" or "1.5GB Data").
        headline: Top headline text. Defaults to "You Won!".
        subtitle: Subtitle text under the headline. If None, we generate one
            that fits the post-delivery context.
    """
    if subtitle is None:
        subtitle = f"Sent straight to your {network.upper()} line"

    canvas = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), BG_COLOR)
    draw = ImageDraw.Draw(canvas, "RGBA")

    _draw_card_surface(draw)
    _draw_confetti(draw)

    cursor_y = CARD_MARGIN + 180

    cursor_y = _draw_centered_text(
        draw, headline, cursor_y, font=_load_font(78), color=TEXT_PRIMARY,
    )
    cursor_y += 14
    cursor_y = _draw_centered_text(
        draw, subtitle, cursor_y, font=_load_font(28), color=TEXT_MUTED,
    )

    cursor_y += 50
    cursor_y = _draw_centered_text(
        draw,
        f"\u20a6{amount:,}",
        cursor_y,
        font=_load_font(140),
        color=ACCENT_GREEN,
    )

    cursor_y += 60
    _draw_phone_input(draw, phone, cursor_y)

    cursor_y += 140
    _draw_delivered_badge(draw, product_label, cursor_y)

    cursor_y += 130
    _draw_centered_text(
        draw,
        "DashBot Workers' Day giveaway",
        cursor_y,
        font=_load_font(22),
        color=TEXT_MUTED,
    )

    buffer = BytesIO()
    canvas.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


# ── Drawing helpers ─────────────────────────────────────────────────────────

def _draw_card_surface(draw: ImageDraw.ImageDraw) -> None:
    """Draw the white rounded card with a subtle shadow."""
    shadow_offset = 12
    draw.rounded_rectangle(
        (
            CARD_MARGIN - 4 + shadow_offset,
            CARD_MARGIN - 4 + shadow_offset,
            CARD_WIDTH - CARD_MARGIN + 4 + shadow_offset,
            CARD_HEIGHT - CARD_MARGIN + 4 + shadow_offset,
        ),
        radius=CARD_RADIUS,
        fill=SHADOW_COLOR,
    )
    draw.rounded_rectangle(
        (
            CARD_MARGIN,
            CARD_MARGIN,
            CARD_WIDTH - CARD_MARGIN,
            CARD_HEIGHT - CARD_MARGIN,
        ),
        radius=CARD_RADIUS,
        fill=CARD_COLOR,
    )


def _draw_confetti(draw: ImageDraw.ImageDraw) -> None:
    """Scatter colourful confetti shapes at the top of the card."""
    rng = random.Random(0xC0FFEE)
    top = CARD_MARGIN + 40
    bottom = CARD_MARGIN + 170
    left = CARD_MARGIN + 60
    right = CARD_WIDTH - CARD_MARGIN - 60

    for _ in range(38):
        x = rng.randint(left, right)
        y = rng.randint(top, bottom)
        size = rng.randint(8, 18)
        color = rng.choice(CONFETTI_PALETTE)
        shape = rng.choice(("circle", "rect", "triangle"))

        if shape == "circle":
            draw.ellipse((x, y, x + size, y + size), fill=color)
        elif shape == "rect":
            draw.rectangle((x, y, x + size, y + size // 2), fill=color)
        else:
            draw.polygon(
                [(x, y + size), (x + size // 2, y), (x + size, y + size)],
                fill=color,
            )


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    y: int,
    *,
    font: ImageFont.FreeTypeFont,
    color: tuple,
) -> int:
    """Draw text horizontally centred. Returns the y position after the text."""
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (CARD_WIDTH - text_width) // 2
    draw.text((x, y), text, font=font, fill=color)
    return y + text_height


def _draw_phone_input(draw: ImageDraw.ImageDraw, phone: str, y: int) -> None:
    """Draw the phone number inside a rounded input-style box."""
    box_width = 540
    box_height = 96
    x0 = (CARD_WIDTH - box_width) // 2
    y0 = y
    x1 = x0 + box_width
    y1 = y0 + box_height

    draw.rounded_rectangle((x0, y0, x1, y1), radius=20, fill=INPUT_BG, outline=INPUT_BORDER, width=2)

    font = _load_font(40)
    bbox = draw.textbbox((0, 0), phone, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    text_x = x0 + (box_width - text_width) // 2
    text_y = y0 + (box_height - text_height) // 2 - 4
    draw.text((text_x, text_y), phone, font=font, fill=TEXT_PRIMARY)


def _draw_delivered_badge(draw: ImageDraw.ImageDraw, product_label: str, y: int) -> None:
    """Draw a green pill-shaped badge that confirms delivery.

    The checkmark is drawn as line segments (not a glyph) so we never get
    tofu boxes from fonts that lack U+2713.
    """
    label = f"{product_label} Delivered"
    font = _load_font(34)
    bbox = draw.textbbox((0, 0), label, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    check_size = 30
    check_gap = 18
    pad_x = 48
    pad_y = 22

    inner_width = text_width + check_size + check_gap
    box_width = inner_width + pad_x * 2
    box_height = text_height + pad_y * 2
    x0 = (CARD_WIDTH - box_width) // 2
    y0 = y
    x1 = x0 + box_width
    y1 = y0 + box_height

    draw.rounded_rectangle((x0, y0, x1, y1), radius=box_height // 2, fill=ACCENT_GREEN)

    text_x = x0 + pad_x
    text_y = y0 + pad_y - 4
    draw.text((text_x, text_y), label, font=font, fill=(255, 255, 255))

    cx = text_x + text_width + check_gap
    cy = y0 + box_height // 2
    half = check_size // 2
    draw.line(
        [
            (cx - half, cy),
            (cx - half // 3, cy + half),
            (cx + half, cy - half),
        ],
        fill=(255, 255, 255),
        width=6,
        joint="curve",
    )
