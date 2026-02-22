"""
Immutable transaction ledger backed by SQLite.

Every VTU purchase (airtime or data) gets a durable record with full state
transitions: pending → success | failed. This ensures no transaction is lost
even if Redis restarts or the in-memory cache is cleared.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from src.services.db import Database

logger = logging.getLogger(__name__)


class TransactionStore:
    def __init__(self, database: Database) -> None:
        self.db = database

    async def record_pending(
        self,
        *,
        idempotency_key: str,
        operation: str,
        channel: str,
        sender_phone: Optional[str] = None,
        target_phone: str,
        network: str,
        amount: Optional[float] = None,
        plan_code: Optional[str] = None,
        network_identifier: Optional[str] = None,
        plan_label: Optional[str] = None,
        message_id: Optional[str] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> Optional[int]:
        """Insert a pending transaction. Returns row ID, or None if duplicate key."""
        try:
            async with self.db.conn.execute(
                """
                INSERT INTO transactions (
                    idempotency_key, operation, channel, status,
                    sender_phone, target_phone, network, amount,
                    plan_code, network_identifier, plan_label,
                    message_id, request_payload
                ) VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    idempotency_key, operation, channel,
                    sender_phone, target_phone, network, amount,
                    plan_code, network_identifier, plan_label,
                    message_id,
                    json.dumps(context, ensure_ascii=True) if context else None,
                ),
            ) as cursor:
                await self.db.conn.commit()
                return cursor.lastrowid
        except Exception as exc:
            if "UNIQUE constraint" in str(exc):
                logger.debug("Duplicate idempotency_key: %s", idempotency_key)
                return None
            logger.error("Failed to record pending transaction: %s", exc, exc_info=True)
            return None

    async def record_success(
        self,
        idempotency_key: str,
        result: dict[str, Any],
    ) -> None:
        """Mark a transaction as successful and store the provider response."""
        provider_ref = result.get("transaction_id") or result.get("reference")
        now = datetime.now(timezone.utc).isoformat()
        try:
            await self.db.conn.execute(
                """
                UPDATE transactions
                SET status = 'success',
                    provider_reference = ?,
                    response_payload = ?,
                    completed_at = ?
                WHERE idempotency_key = ? AND status = 'pending'
                """,
                (
                    str(provider_ref) if provider_ref else None,
                    json.dumps(result, ensure_ascii=True),
                    now,
                    idempotency_key,
                ),
            )
            await self.db.conn.commit()
        except Exception as exc:
            logger.error("Failed to record success for %s: %s", idempotency_key, exc, exc_info=True)

    async def record_failure(
        self,
        idempotency_key: str,
        error: str,
    ) -> None:
        """Mark a transaction as failed and store the error message."""
        now = datetime.now(timezone.utc).isoformat()
        try:
            await self.db.conn.execute(
                """
                UPDATE transactions
                SET status = 'failed',
                    error_message = ?,
                    completed_at = ?
                WHERE idempotency_key = ? AND status = 'pending'
                """,
                (error, now, idempotency_key),
            )
            await self.db.conn.commit()
        except Exception as exc:
            logger.error("Failed to record failure for %s: %s", idempotency_key, exc, exc_info=True)

    async def get_by_idempotency_key(self, key: str) -> Optional[dict[str, Any]]:
        """Look up a transaction by its idempotency key."""
        try:
            async with self.db.conn.execute(
                "SELECT * FROM transactions WHERE idempotency_key = ?", (key,)
            ) as cursor:
                row = await cursor.fetchone()
                return dict(row) if row else None
        except Exception as exc:
            logger.error("Failed to look up transaction %s: %s", key, exc, exc_info=True)
            return None

    async def get_recent(
        self,
        limit: int = 50,
        offset: int = 0,
        status_filter: Optional[str] = None,
        channel_filter: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Get recent transactions with optional filtering."""
        conditions = []
        params: list[Any] = []

        if status_filter:
            conditions.append("status = ?")
            params.append(status_filter)
        if channel_filter:
            conditions.append("channel = ?")
            params.append(channel_filter)

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        bounded_limit = max(1, min(limit, 500))

        try:
            async with self.db.conn.execute(
                f"SELECT * FROM transactions {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (*params, bounded_limit, offset),
            ) as cursor:
                rows = await cursor.fetchall()
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.error("Failed to get recent transactions: %s", exc, exc_info=True)
            return []

    async def get_by_phone(self, phone: str, limit: int = 20) -> list[dict[str, Any]]:
        """Get transactions for a specific phone number."""
        bounded_limit = max(1, min(limit, 100))
        try:
            async with self.db.conn.execute(
                "SELECT * FROM transactions WHERE target_phone = ? ORDER BY created_at DESC LIMIT ?",
                (phone, bounded_limit),
            ) as cursor:
                rows = await cursor.fetchall()
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.error("Failed to get transactions for %s: %s", phone, exc, exc_info=True)
            return []

    async def get_stats(self) -> dict[str, Any]:
        """Get aggregate transaction statistics."""
        try:
            stats: dict[str, Any] = {}
            async with self.db.conn.execute(
                "SELECT status, COUNT(*) as count FROM transactions GROUP BY status"
            ) as cursor:
                rows = await cursor.fetchall()
                stats["by_status"] = {row["status"]: row["count"] for row in rows}

            async with self.db.conn.execute(
                "SELECT COUNT(*) as total, COALESCE(SUM(amount), 0) as total_amount "
                "FROM transactions WHERE status = 'success'"
            ) as cursor:
                row = await cursor.fetchone()
                if row:
                    stats["successful_count"] = row["total"]
                    stats["total_amount_spent"] = row["total_amount"]

            return stats
        except Exception as exc:
            logger.error("Failed to get stats: %s", exc, exc_info=True)
            return {}
