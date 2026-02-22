"""
Async SQLite database manager for the VTU transaction ledger.

Provides connection management and schema initialization.
Database file path is configurable via VTU_DB_PATH environment variable.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import aiosqlite

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "vtu_ledger.db")

SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,
    operation TEXT NOT NULL,
    channel TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    sender_phone TEXT,
    target_phone TEXT NOT NULL,
    network TEXT NOT NULL,
    amount REAL,
    plan_code TEXT,
    network_identifier TEXT,
    plan_label TEXT,
    provider_reference TEXT,
    error_message TEXT,
    request_payload TEXT,
    response_payload TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    completed_at TEXT,
    message_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_transactions_status ON transactions(status);
CREATE INDEX IF NOT EXISTS idx_transactions_target_phone ON transactions(target_phone);
CREATE INDEX IF NOT EXISTS idx_transactions_created_at ON transactions(created_at);
CREATE INDEX IF NOT EXISTS idx_transactions_idempotency ON transactions(idempotency_key);
"""


class Database:
    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or os.getenv("VTU_DB_PATH", DEFAULT_DB_PATH)
        self._connection: Optional[aiosqlite.Connection] = None

    async def init(self) -> None:
        """Initialize the database: create directory, open connection, run migrations."""
        db_dir = os.path.dirname(os.path.abspath(self.db_path))
        Path(db_dir).mkdir(parents=True, exist_ok=True)

        self._connection = await aiosqlite.connect(self.db_path)
        self._connection.row_factory = aiosqlite.Row
        await self._connection.execute("PRAGMA journal_mode=WAL")
        await self._connection.execute("PRAGMA foreign_keys=ON")
        await self._connection.executescript(SCHEMA_SQL)
        await self._connection.commit()
        logger.info("Database initialized at %s", self.db_path)

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._connection is None:
            raise RuntimeError("Database not initialized — call init() first")
        return self._connection

    async def close(self) -> None:
        if self._connection:
            await self._connection.close()
            self._connection = None
            logger.info("Database connection closed")
