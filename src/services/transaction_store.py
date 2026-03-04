"""
Immutable transaction ledger backed by PostgreSQL.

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
        data_amount_mb: Optional[int] = None,
        plan_code: Optional[str] = None,
        network_identifier: Optional[str] = None,
        plan_label: Optional[str] = None,
        message_id: Optional[str] = None,
        user_id: Optional[int] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> Optional[int]:
        """Insert a pending transaction. Returns row ID, or None if duplicate key."""
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    INSERT INTO transactions (
                        user_id, idempotency_key, operation, channel, status,
                        sender_phone, target_phone, network, amount,
                        data_amount_mb, plan_code, network_identifier, plan_label,
                        message_id, request_payload
                    ) VALUES ($1, $2, $3, $4, 'pending', $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
                    ON CONFLICT (idempotency_key) DO NOTHING
                    RETURNING id
                    """,
                    user_id, idempotency_key, operation, channel,
                    sender_phone, target_phone, network, amount,
                    data_amount_mb, plan_code, network_identifier, plan_label,
                    message_id,
                    json.dumps(context, ensure_ascii=True) if context else None,
                )
                return row["id"] if row else None
        except Exception as exc:
            logger.error("Failed to record pending transaction: %s", exc, exc_info=True)
            return None

    async def record_success(
        self,
        idempotency_key: str,
        result: dict[str, Any],
    ) -> None:
        """Mark a transaction as successful and store the provider response."""
        provider_ref = result.get("transaction_id") or result.get("reference")
        now = datetime.now(timezone.utc)
        try:
            async with self.db.pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE transactions
                    SET status = 'success',
                        provider_reference = $1,
                        response_payload = $2,
                        completed_at = $3
                    WHERE idempotency_key = $4 AND status = 'pending'
                    """,
                    str(provider_ref) if provider_ref else None,
                    json.dumps(result, ensure_ascii=True),
                    now,
                    idempotency_key,
                )
        except Exception as exc:
            logger.error("Failed to record success for %s: %s", idempotency_key, exc, exc_info=True)

    async def record_failure(
        self,
        idempotency_key: str,
        error: str,
    ) -> None:
        """Mark a transaction as failed and store the error message."""
        now = datetime.now(timezone.utc)
        try:
            async with self.db.pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE transactions
                    SET status = 'failed',
                        error_message = $1,
                        completed_at = $2
                    WHERE idempotency_key = $3 AND status = 'pending'
                    """,
                    error, now, idempotency_key,
                )
        except Exception as exc:
            logger.error("Failed to record failure for %s: %s", idempotency_key, exc, exc_info=True)

    async def get_by_idempotency_key(self, key: str) -> Optional[dict[str, Any]]:
        """Look up a transaction by its idempotency key."""
        try:
            async with self.db.pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM transactions WHERE idempotency_key = $1", key
                )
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
        idx = 1

        if status_filter:
            conditions.append(f"status = ${idx}")
            params.append(status_filter)
            idx += 1
        if channel_filter:
            conditions.append(f"channel = ${idx}")
            params.append(channel_filter)
            idx += 1

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        bounded_limit = max(1, min(limit, 500))

        try:
            async with self.db.pool.acquire() as conn:
                rows = await conn.fetch(
                    f"SELECT * FROM transactions {where} ORDER BY created_at DESC LIMIT ${idx} OFFSET ${idx + 1}",
                    *params, bounded_limit, offset,
                )
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.error("Failed to get recent transactions: %s", exc, exc_info=True)
            return []

    async def get_by_phone(self, phone: str, limit: int = 20) -> list[dict[str, Any]]:
        """Get transactions for a specific phone number."""
        bounded_limit = max(1, min(limit, 100))
        try:
            async with self.db.pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM transactions WHERE target_phone = $1 ORDER BY created_at DESC LIMIT $2",
                    phone, bounded_limit,
                )
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.error("Failed to get transactions for %s: %s", phone, exc, exc_info=True)
            return []

    async def get_stats(self) -> dict[str, Any]:
        """Get aggregate transaction statistics."""
        try:
            stats: dict[str, Any] = {}
            async with self.db.pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT status, COUNT(*) as count FROM transactions GROUP BY status"
                )
                stats["by_status"] = {row["status"]: row["count"] for row in rows}

                row = await conn.fetchrow(
                    "SELECT COUNT(*) as total, COALESCE(SUM(amount), 0) as total_amount "
                    "FROM transactions WHERE status = 'success'"
                )
                if row:
                    stats["successful_count"] = row["total"]
                    stats["total_amount_spent"] = float(row["total_amount"])

            return stats
        except Exception as exc:
            logger.error("Failed to get stats: %s", exc, exc_info=True)
            return {}
