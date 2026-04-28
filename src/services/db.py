"""
Async PostgreSQL database manager for the VTU transaction ledger.

Uses asyncpg with connection pooling.  Connection parameters are read
from the standard DB_* environment variables defined in .env.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import asyncpg

logger = logging.getLogger(__name__)

SCHEMA_SQL = """\
-- ── Users ────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    id              SERIAL PRIMARY KEY,
    wa_phone        TEXT NOT NULL UNIQUE,
    display_name    TEXT,
    is_qualified    BOOLEAN NOT NULL DEFAULT FALSE,
    qualified_at    TIMESTAMPTZ,
    reward_tier     INTEGER,
    gift_claimed    BOOLEAN NOT NULL DEFAULT FALSE,
    gift_claimed_at TIMESTAMPTZ,
    claim_lock_until TIMESTAMPTZ,
    first_seen_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_active_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_users_wa_phone ON users(wa_phone);
CREATE INDEX IF NOT EXISTS idx_users_qualified ON users(is_qualified);

-- ── Worker Tributes (was birthday_wishes, repurposed) ──────────────────────
CREATE TABLE IF NOT EXISTS birthday_wishes (
    id              SERIAL PRIMARY KEY,
    user_id         INTEGER NOT NULL REFERENCES users(id),
    wa_phone        TEXT NOT NULL,
    message_text    TEXT NOT NULL,
    score           REAL NOT NULL,
    passed          BOOLEAN NOT NULL,
    llm_feedback    TEXT,
    message_id      TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_wishes_user_id ON birthday_wishes(user_id);
CREATE INDEX IF NOT EXISTS idx_wishes_wa_phone ON birthday_wishes(wa_phone);

-- ── Transactions ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS transactions (
    id                  SERIAL PRIMARY KEY,
    user_id             INTEGER REFERENCES users(id),
    idempotency_key     TEXT NOT NULL UNIQUE,
    operation           TEXT NOT NULL,
    channel             TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'pending',
    sender_phone        TEXT,
    target_phone        TEXT NOT NULL,
    network             TEXT NOT NULL,
    amount              REAL,
    data_amount_mb      INTEGER,
    plan_code           TEXT,
    network_identifier  TEXT,
    plan_label          TEXT,
    provider_reference  TEXT,
    error_message       TEXT,
    request_payload     TEXT,
    response_payload    TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at        TIMESTAMPTZ,
    message_id          TEXT
);

CREATE INDEX IF NOT EXISTS idx_transactions_status ON transactions(status);
CREATE INDEX IF NOT EXISTS idx_transactions_target_phone ON transactions(target_phone);
CREATE INDEX IF NOT EXISTS idx_transactions_created_at ON transactions(created_at);
CREATE INDEX IF NOT EXISTS idx_transactions_idempotency ON transactions(idempotency_key);

-- ── Giveaway Config (single-row) ────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS giveaway_config (
    id                      INTEGER PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    is_active               BOOLEAN NOT NULL DEFAULT TRUE,
    wish_score_threshold    REAL NOT NULL DEFAULT 0.6,
    reward_unlock_threshold REAL NOT NULL DEFAULT 0.85,
    max_gift_amount         REAL NOT NULL DEFAULT 500,
    total_budget            REAL NOT NULL DEFAULT 50000,
    total_spent             REAL NOT NULL DEFAULT 0,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO giveaway_config (id) VALUES (1) ON CONFLICT (id) DO NOTHING;

-- ── Conversation Sessions ────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS conversation_sessions (
    id              SERIAL PRIMARY KEY,
    user_id         INTEGER REFERENCES users(id),
    wa_phone        TEXT NOT NULL,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_message_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    message_count   INTEGER NOT NULL DEFAULT 0,
    is_active       BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE INDEX IF NOT EXISTS idx_sessions_wa_phone ON conversation_sessions(wa_phone);
CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON conversation_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_last_message ON conversation_sessions(last_message_at);

-- ── Messages ─────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS messages (
    id              SERIAL PRIMARY KEY,
    session_id      INTEGER NOT NULL REFERENCES conversation_sessions(id),
    user_id         INTEGER REFERENCES users(id),
    wa_phone        TEXT NOT NULL,
    wa_message_id   TEXT,
    direction       TEXT NOT NULL CHECK (direction IN ('inbound', 'outbound')),
    message_type    TEXT NOT NULL DEFAULT 'text',
    content         TEXT,
    intent          TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id);
CREATE INDEX IF NOT EXISTS idx_messages_wa_phone ON messages(wa_phone);
CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages(created_at);
CREATE INDEX IF NOT EXISTS idx_messages_direction ON messages(direction);

-- ── Tier Inventory (reward tiers for the Workers' Day game) ─────────────────────
CREATE TABLE IF NOT EXISTS tier_inventory (
    tier_amount      INTEGER PRIMARY KEY,
    total_count      INTEGER NOT NULL,
    remaining_count  INTEGER NOT NULL CHECK (remaining_count >= 0)
);

INSERT INTO tier_inventory (tier_amount, total_count, remaining_count) VALUES
    (100,  6,  6),
    (200, 10, 10),
    (300, 10, 10),
    (500,  8,  8)
ON CONFLICT (tier_amount) DO NOTHING;
"""

# Migrations for existing databases that already have the old transactions table.
# ADD COLUMN IF NOT EXISTS is safe to run repeatedly (PostgreSQL 9.6+).
MIGRATIONS_SQL = """\
ALTER TABLE transactions ADD COLUMN IF NOT EXISTS user_id INTEGER REFERENCES users(id);
ALTER TABLE transactions ADD COLUMN IF NOT EXISTS data_amount_mb INTEGER;
CREATE INDEX IF NOT EXISTS idx_transactions_user_id ON transactions(user_id);
ALTER TABLE users ADD COLUMN IF NOT EXISTS is_admin BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE users ADD COLUMN IF NOT EXISTS reward_tier INTEGER;
ALTER TABLE users ADD COLUMN IF NOT EXISTS claim_lock_until TIMESTAMPTZ;
ALTER TABLE giveaway_config ADD COLUMN IF NOT EXISTS reward_unlock_threshold REAL NOT NULL DEFAULT 0.85;
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM tier_inventory WHERE tier_amount = 50) THEN
        DELETE FROM tier_inventory WHERE tier_amount = 50;
        INSERT INTO tier_inventory (tier_amount, total_count, remaining_count) VALUES
            (100,  6,  6),
            (200, 10, 10),
            (300, 10, 10),
            (500,  8,  8)
        ON CONFLICT (tier_amount) DO UPDATE
            SET total_count = EXCLUDED.total_count,
                remaining_count = EXCLUDED.remaining_count;
    END IF;
END $$;
"""


def _build_dsn() -> str:
    """Build a PostgreSQL DSN from individual DB_* env vars."""
    user = os.getenv("DB_USER", "postgres")
    password = os.getenv("DB_PASSWORD", "")
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5432")
    name = os.getenv("DB_NAME", "raqib_birthday")
    return f"postgresql://{user}:{password}@{host}:{port}/{name}"


class Database:
    def __init__(self, dsn: Optional[str] = None) -> None:
        self.dsn = dsn or os.getenv("DATABASE_URL") or _build_dsn()
        self._pool: Optional[asyncpg.Pool] = None

    async def init(self) -> None:
        """Create the connection pool, run schema creation, then migrations."""
        self._pool = await asyncpg.create_pool(
            self.dsn,
            min_size=2,
            max_size=10,
            command_timeout=10,
        )
        async with self._pool.acquire() as conn:
            await conn.execute(SCHEMA_SQL)
            await conn.execute(MIGRATIONS_SQL)
        logger.info("Database initialized (%s)", self.dsn.split("@")[-1])

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("Database not initialized — call init() first")
        return self._pool

    async def close(self) -> None:
        if self._pool:
            await self._pool.close()
            self._pool = None
            logger.info("Database connection pool closed")
