from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

import redis.asyncio as redis

if TYPE_CHECKING:
    from src.services.transaction_store import TransactionStore

logger = logging.getLogger(__name__)


class DuplicateInProgressError(Exception):
    pass


class TransactionGuard:
    def __init__(
        self,
        redis_client: Optional[redis.Redis] = None,
        redis_url: Optional[str] = None,
        transaction_store: Optional[TransactionStore] = None,
    ) -> None:
        self.redis_client = redis_client
        self.redis_url = redis_url
        self.store = transaction_store
        self._redis_ready = redis_client is not None
        self._redis_failed = False
        self._redis_init_lock = asyncio.Lock()
        self._memory_lock = asyncio.Lock()
        self._memory_locks: dict[str, float] = {}
        self._memory_results: dict[str, tuple[float, dict[str, Any]]] = {}
        self._memory_audits: list[dict[str, Any]] = []
        self.audit_key = os.getenv("VTU_AUDIT_REDIS_KEY", "vtu:audit:events")
        self.lock_ttl_seconds = int(os.getenv("VTU_LOCK_TTL_SECONDS", "180"))
        self.result_ttl_seconds = int(os.getenv("VTU_RESULT_TTL_SECONDS", "21600"))
        self.max_attempts = int(os.getenv("VTU_MAX_ATTEMPTS", "3"))
        self.base_backoff_seconds = float(os.getenv("VTU_RETRY_BASE_SECONDS", "0.8"))
        self.max_backoff_seconds = float(os.getenv("VTU_RETRY_MAX_SECONDS", "5.0"))
        self.audit_max_records = int(os.getenv("VTU_AUDIT_MAX_RECORDS", "10000"))

    async def _ensure_redis(self) -> Optional[redis.Redis]:
        if self._redis_failed:
            return None
        if self._redis_ready and self.redis_client:
            return self.redis_client
        if not self.redis_url:
            return None

        async with self._redis_init_lock:
            if self._redis_ready and self.redis_client:
                return self.redis_client
            try:
                client = redis.from_url(
                    self.redis_url,
                    encoding="utf-8",
                    decode_responses=True,
                    socket_connect_timeout=2,
                    socket_timeout=2,
                    health_check_interval=30,
                )
                await asyncio.wait_for(client.ping(), timeout=2.0)
                self.redis_client = client
                self._redis_ready = True
                logger.info("TransactionGuard connected to Redis")
                return self.redis_client
            except Exception as exc:
                self._redis_failed = True
                logger.warning("TransactionGuard Redis disabled: %s", exc)
                return None

    @staticmethod
    def build_idempotency_key(namespace: str, operation: str, payload: dict[str, Any]) -> str:
        canonical_payload = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        digest = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
        return f"{namespace}:{operation}:{digest}"

    @staticmethod
    def utc_now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _is_retryable_error(self, exc: Exception) -> bool:
        message = str(exc).lower()
        retry_tokens = [
            "timeout",
            "temporarily",
            "network",
            "service unavailable",
            "connection",
            "try again",
            "503",
        ]
        return any(token in message for token in retry_tokens)

    async def _acquire_lock(self, key: str) -> bool:
        lock_key = f"idem:lock:{key}"
        client = await self._ensure_redis()
        if client:
            result = await client.set(lock_key, "1", ex=self.lock_ttl_seconds, nx=True)
            return bool(result)

        now = asyncio.get_running_loop().time()
        async with self._memory_lock:
            expiry = self._memory_locks.get(lock_key)
            if expiry and expiry > now:
                return False
            self._memory_locks[lock_key] = now + self.lock_ttl_seconds
            return True

    async def _release_lock(self, key: str) -> None:
        lock_key = f"idem:lock:{key}"
        client = await self._ensure_redis()
        if client:
            try:
                await client.delete(lock_key)
            except Exception:
                logger.warning("Failed to release Redis lock for key=%s", key, exc_info=True)
            return

        async with self._memory_lock:
            self._memory_locks.pop(lock_key, None)

    async def get_cached_result(self, key: str) -> Optional[dict[str, Any]]:
        result_key = f"idem:result:{key}"
        client = await self._ensure_redis()
        if client:
            try:
                raw = await client.get(result_key)
                if not raw:
                    return None
                data = json.loads(raw)
                if isinstance(data, dict):
                    data["_from_idempotency_cache"] = True
                return data
            except Exception:
                logger.warning("Failed to get Redis cached result for key=%s", key, exc_info=True)
                return None

        now = asyncio.get_running_loop().time()
        async with self._memory_lock:
            item = self._memory_results.get(result_key)
            if not item:
                return None
            expiry, data = item
            if expiry <= now:
                self._memory_results.pop(result_key, None)
                return None
            result = dict(data)
            result["_from_idempotency_cache"] = True
            return result

    async def cache_result(self, key: str, result: dict[str, Any]) -> None:
        result_key = f"idem:result:{key}"
        client = await self._ensure_redis()
        payload = dict(result)
        payload["_cached_at"] = self.utc_now_iso()
        serialized = json.dumps(payload, ensure_ascii=True)
        if client:
            try:
                await client.set(result_key, serialized, ex=self.result_ttl_seconds)
                return
            except Exception:
                logger.warning("Failed to cache Redis result for key=%s", key, exc_info=True)

        now = asyncio.get_running_loop().time()
        async with self._memory_lock:
            self._memory_results[result_key] = (now + self.result_ttl_seconds, payload)

    async def audit(self, event: str, operation: str, idempotency_key: str, details: dict[str, Any]) -> None:
        record = {
            "timestamp": self.utc_now_iso(),
            "event": event,
            "operation": operation,
            "idempotency_key": idempotency_key,
            "details": details,
        }
        logger.info("vtu_audit=%s", json.dumps(record, ensure_ascii=True))

        client = await self._ensure_redis()
        if client:
            try:
                await client.rpush(self.audit_key, json.dumps(record, ensure_ascii=True))
                await client.ltrim(self.audit_key, -self.audit_max_records, -1)
                return
            except Exception:
                logger.warning("Failed to write audit event to Redis", exc_info=True)

        async with self._memory_lock:
            self._memory_audits.append(record)
            if len(self._memory_audits) > self.audit_max_records:
                self._memory_audits = self._memory_audits[-self.audit_max_records :]

    async def get_recent_audit_events(self, limit: int = 50) -> list[dict[str, Any]]:
        bounded_limit = max(1, min(limit, 500))
        client = await self._ensure_redis()
        if client:
            try:
                rows = await client.lrange(self.audit_key, -bounded_limit, -1)
                parsed: list[dict[str, Any]] = []
                for row in rows:
                    try:
                        data = json.loads(row)
                        if isinstance(data, dict):
                            parsed.append(data)
                    except Exception:
                        continue
                return parsed
            except Exception:
                logger.warning("Failed to read audit events from Redis", exc_info=True)

        async with self._memory_lock:
            return list(self._memory_audits[-bounded_limit:])

    async def run(
        self,
        *,
        operation: str,
        idempotency_key: str,
        context: dict[str, Any],
        executor: Callable[[], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        cached = await self.get_cached_result(idempotency_key)
        if cached:
            await self.audit(
                event="duplicate_cache_hit",
                operation=operation,
                idempotency_key=idempotency_key,
                details={"context": context},
            )
            return cached

        lock_acquired = await self._acquire_lock(idempotency_key)
        if not lock_acquired:
            await self.audit(
                event="duplicate_in_progress",
                operation=operation,
                idempotency_key=idempotency_key,
                details={"context": context},
            )
            raise DuplicateInProgressError("A similar transaction is currently being processed")

        try:
            await self.audit(
                event="received",
                operation=operation,
                idempotency_key=idempotency_key,
                details={"context": context},
            )

            # Dual-write: record pending in durable store
            if self.store:
                await self.store.record_pending(
                    idempotency_key=idempotency_key,
                    operation=operation,
                    channel=context.get("channel", "unknown"),
                    sender_phone=context.get("sender_phone"),
                    target_phone=context.get("target_phone", ""),
                    network=context.get("network", ""),
                    amount=context.get("amount"),
                    plan_code=context.get("plan_code"),
                    network_identifier=context.get("network_identifier"),
                    message_id=context.get("message_id"),
                    context=context,
                )

            for attempt in range(1, self.max_attempts + 1):
                await self.audit(
                    event="attempt",
                    operation=operation,
                    idempotency_key=idempotency_key,
                    details={"attempt": attempt, "max_attempts": self.max_attempts},
                )
                try:
                    result = await executor()
                    await self.cache_result(idempotency_key, result)

                    # Dual-write: record success in durable store
                    if self.store:
                        await self.store.record_success(idempotency_key, result)

                    await self.audit(
                        event="success",
                        operation=operation,
                        idempotency_key=idempotency_key,
                        details={"attempt": attempt},
                    )
                    return result
                except Exception as exc:
                    retryable = self._is_retryable_error(exc)
                    await self.audit(
                        event="failed_attempt",
                        operation=operation,
                        idempotency_key=idempotency_key,
                        details={
                            "attempt": attempt,
                            "retryable": retryable,
                            "error": str(exc),
                        },
                    )
                    if not retryable or attempt >= self.max_attempts:
                        # Dual-write: record failure in durable store
                        if self.store:
                            await self.store.record_failure(idempotency_key, str(exc))
                        raise

                    delay = min(self.base_backoff_seconds * (2 ** (attempt - 1)), self.max_backoff_seconds)
                    delay += random.uniform(0.0, 0.25)
                    await asyncio.sleep(delay)
        finally:
            await self._release_lock(idempotency_key)
