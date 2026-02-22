"""
Async HTTP client for Peyflex API using curl subprocess.

Why curl?
---------
Python's OpenSSL 3.6.0 (common in conda envs) is incompatible with the
Peyflex server's TLS configuration — connections are reset during the TLS
handshake.  macOS curl uses LibreSSL / SecureTransport which works fine.

This module wraps curl in asyncio.subprocess so the rest of the codebase
stays fully async.  In production (Docker / Linux), httpx typically works;
this fallback is auto-selected when httpx fails on the first request.
"""

import asyncio
import json
import logging
import shutil
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_CURL_PATH: Optional[str] = shutil.which("curl")


async def curl_request(
    method: str,
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """
    Make an HTTP request via curl subprocess.

    Returns:
        {
            "status_code": int,
            "body": str,            # raw response text
            "json": dict | list,    # parsed JSON (or None if not JSON)
            "ok": bool,             # True if 2xx
        }

    Raises:
        RuntimeError: if curl is not installed or the command fails
    """
    if not _CURL_PATH:
        raise RuntimeError("curl not found on system PATH")

    cmd = [
        _CURL_PATH,
        "-4",                       # force IPv4
        "-sS",                      # silent but show errors
        "--max-time", str(int(timeout)),
        "-w", "\n__HTTP_CODE__%{http_code}",
        "-X", method.upper(),
    ]

    if headers:
        for k, v in headers.items():
            cmd.extend(["-H", f"{k}: {v}"])

    if json_body is not None:
        cmd.extend(["-d", json.dumps(json_body)])
        # Ensure Content-Type is set
        if not any(h.lower() == "content-type" for h in (headers or {})):
            cmd.extend(["-H", "Content-Type: application/json"])

    cmd.append(url)

    logger.debug(f"curl → {method.upper()} {url}")

    # Build a clean environment: strip conda DYLD / library overrides so
    # /usr/bin/curl loads macOS's SecureTransport (LibreSSL) instead of
    # conda's OpenSSL, which is incompatible with the Peyflex server.
    import os

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("DYLD_", "CONDA_"))
        and k not in ("LD_LIBRARY_PATH",)
    }

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=clean_env,
    )
    stdout, stderr = await asyncio.wait_for(
        proc.communicate(), timeout=timeout + 5
    )

    if proc.returncode != 0:
        err_msg = stderr.decode(errors="replace").strip()
        logger.error(f"curl failed (rc={proc.returncode}): {err_msg}")
        raise RuntimeError(f"curl failed: {err_msg}")

    raw = stdout.decode(errors="replace")

    # Parse HTTP status code from the footer we appended
    status_code = 0
    body = raw
    if "__HTTP_CODE__" in raw:
        parts = raw.rsplit("\n__HTTP_CODE__", 1)
        body = parts[0]
        try:
            status_code = int(parts[1].strip())
        except ValueError:
            pass

    # Try to parse JSON
    parsed_json = None
    try:
        parsed_json = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        pass

    return {
        "status_code": status_code,
        "body": body,
        "json": parsed_json,
        "ok": 200 <= status_code < 300,
    }


async def curl_get(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """Convenience GET wrapper."""
    return await curl_request("GET", url, headers=headers, timeout=timeout)


async def curl_post(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """Convenience POST wrapper."""
    return await curl_request(
        "POST", url, headers=headers, json_body=json_body, timeout=timeout
    )
