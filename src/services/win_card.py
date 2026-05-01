"""Win-card image renderer for DashBot Workers' Day giveaway.

Rendering happens in a Node.js sidecar (`render-service/render.mjs`) using
Satori (Vercel's JSX-to-SVG engine, the same one that powers @vercel/og)
and resvg-js (Rust SVG-to-PNG). We use a real frontend stack instead of
Pillow so the card matches modern UI design — exact CSS, real Inter
typography, antialiasing, soft shadows, and Twemoji glyphs.

The Python side stays tiny: it spawns ``node render.mjs``, pipes the JSON
payload into stdin, and reads the PNG bytes off stdout.

Public API
----------
- ``render_win_card(...)`` -> ``bytes``: async, returns PNG bytes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


REPO_ROOT = Path(__file__).resolve().parents[2]
RENDER_SERVICE_DIR = REPO_ROOT / "render-service"
RENDER_SCRIPT = RENDER_SERVICE_DIR / "render.mjs"

NODE_BIN = os.environ.get("DASHBOT_NODE_BIN") or shutil.which("node") or "node"
# Each render spawns a fresh `node` process which has to import satori + resvg
# + load Inter fonts before drawing. On a small/shared-CPU VPS this can take
# 10-20s on a cold spawn, so default to 30s. Override via DASHBOT_RENDER_TIMEOUT
# if the box is faster (smaller value catches regressions sooner).
RENDER_TIMEOUT_SECONDS = float(os.environ.get("DASHBOT_RENDER_TIMEOUT", "30"))


class WinCardRenderError(RuntimeError):
    """Raised when the Node renderer fails to produce a PNG."""


def _build_payload(
    *,
    amount: int,
    phone: str,
    network: str,
    product_label: str,
    headline: str,
    subtitle: Optional[str],
    footer: str,
) -> dict:
    return {
        "amount": f"{amount:,}",
        "phone": phone,
        "headline": headline,
        "subtitle": subtitle or f"Sent straight to your {network.upper()} line",
        "ctaLabel": f"{product_label} Delivered",
        "footer": footer,
    }


async def render_win_card(
    *,
    amount: int,
    phone: str,
    network: str,
    product_label: str,
    headline: str = "You Won!",
    subtitle: Optional[str] = None,
    footer: str = "DashBot Giveaway",
) -> bytes:
    """Render a Workers' Day win card and return PNG bytes.

    Args:
        amount: Reward value in Naira (e.g. 200).
        phone: Delivery phone number, shown in full as a confirmation.
        network: Telco name (mtn, glo, airtel, 9mobile).
        product_label: Short label for the badge ("Airtime" or "1.5GB Data").
        headline: Top headline text. Defaults to "You Won!".
        subtitle: Subtitle text under the headline. Defaults to a phrase
            derived from the network name.
        footer: Small footer copy at the bottom of the card.

    Raises:
        WinCardRenderError: if the Node renderer returns a non-zero status,
            times out, or produces non-PNG output.
    """
    if not RENDER_SCRIPT.exists():
        raise WinCardRenderError(
            f"Renderer script not found at {RENDER_SCRIPT}. "
            "Run `npm install` inside render-service/."
        )

    payload = _build_payload(
        amount=amount,
        phone=phone,
        network=network,
        product_label=product_label,
        headline=headline,
        subtitle=subtitle,
        footer=footer,
    )
    payload_json = json.dumps(payload).encode("utf-8")

    proc = await asyncio.create_subprocess_exec(
        NODE_BIN,
        str(RENDER_SCRIPT),
        cwd=str(RENDER_SERVICE_DIR),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(input=payload_json),
            timeout=RENDER_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        with _suppress():
            proc.kill()
            await proc.wait()
        raise WinCardRenderError(
            f"Win card renderer timed out after {RENDER_TIMEOUT_SECONDS}s. "
            "On slow/shared-CPU hosts the cold node spawn + satori + font "
            "load can exceed this. Bump DASHBOT_RENDER_TIMEOUT (env var) "
            "if needed."
        ) from exc

    if proc.returncode != 0:
        err = stderr.decode("utf-8", errors="replace").strip()
        raise WinCardRenderError(
            f"Win card renderer exited with code {proc.returncode}: {err or '(no stderr)'}"
        )

    if not stdout.startswith(b"\x89PNG\r\n\x1a\n"):
        err = stderr.decode("utf-8", errors="replace").strip()
        raise WinCardRenderError(
            "Win card renderer did not return a PNG. "
            f"stderr: {err or '(no stderr)'}"
        )

    return stdout


class _suppress:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc, tb) -> bool:
        return True
