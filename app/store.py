"""SQLite store for licenses and monthly line counters.

Stores no chat content, no player names, no personas: counters and license state only.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import threading
from datetime import datetime, timezone

_ALPHABET = "abcdefghijklmnopqrstuvwxyz234567"


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def period_start(dt: datetime) -> str:
    return dt.strftime("%Y-%m-01T00:00:00Z")


def next_reset(dt: datetime) -> str:
    if dt.month == 12:
        return f"{dt.year + 1:04d}-01-01T00:00:00Z"
    return f"{dt.year:04d}-{dt.month + 1:02d}-01T00:00:00Z"


def generate_license_key() -> str:
    """npc_ + 24 chars of lowercase base32 (a-z, 2-7)."""
    return "npc_" + "".join(secrets.choice(_ALPHABET) for _ in range(24))


class Store:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS licenses (
                key_hash TEXT PRIMARY KEY,
                tier TEXT NOT NULL,
                lines_used INTEGER NOT NULL DEFAULT 0,
                summaries_used INTEGER NOT NULL DEFAULT 0,
                lines_limit INTEGER,
                period_start TEXT NOT NULL,
                created_at TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT ''
            )"""
        )
        cols = {row["name"] for row in self._db.execute("PRAGMA table_info(licenses)").fetchall()}
        if "summaries_used" not in cols:
            self._db.execute("ALTER TABLE licenses ADD COLUMN summaries_used INTEGER NOT NULL DEFAULT 0")
        if "lines_limit" not in cols:
            self._db.execute("ALTER TABLE licenses ADD COLUMN lines_limit INTEGER")
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- licenses ---------------------------------------------------------

    def add_license(self, key: str, tier: str = "pro_hosted", note: str = "",
                    now: datetime | None = None, lines_limit: int | None = None) -> None:
        now = now or now_utc()
        with self._lock:
            self._db.execute(
                "INSERT INTO licenses(key_hash, tier, lines_used, summaries_used, lines_limit,"
                " period_start, created_at, note) VALUES (?, ?, 0, 0, ?, ?, ?, ?)",
                (hash_key(key), tier, lines_limit, period_start(now), now.isoformat(), note),
            )
            self._db.commit()

    def _row(self, key_hash: str):
        return self._db.execute(
            "SELECT * FROM licenses WHERE key_hash = ?", (key_hash,)
        ).fetchone()

    def _roll_period(self, key_hash: str, now: datetime) -> None:
        row = self._row(key_hash)
        if row is not None and row["period_start"][:7] != now.strftime("%Y-%m"):
            self._db.execute(
                "UPDATE licenses SET lines_used = 0, summaries_used = 0, period_start = ?"
                " WHERE key_hash = ?",
                (period_start(now), key_hash),
            )
            self._db.commit()

    def license_state(self, key_hash: str, limit: int,
                      now: datetime | None = None) -> dict | None:
        now = now or now_utc()
        with self._lock:
            row = self._row(key_hash)
            if row is None:
                return None
            self._roll_period(key_hash, now)
            row = self._row(key_hash)
            effective_limit = row["lines_limit"] if row["lines_limit"] is not None else limit
            return {
                "tier": row["tier"],
                "lines_used": row["lines_used"],
                "lines_limit": effective_limit,
                "reset_at": next_reset(now),
            }

    def meter(self, key_hash: str, limit: int, now: datetime | None = None) -> bool:
        """Reserve one line. False when the monthly cap is reached."""
        now = now or now_utc()
        with self._lock:
            row = self._row(key_hash)
            if row is None:
                return False
            self._roll_period(key_hash, now)
            row = self._row(key_hash)
            effective_limit = row["lines_limit"] if row["lines_limit"] is not None else limit
            if row["lines_used"] >= effective_limit:
                return False
            self._db.execute(
                "UPDATE licenses SET lines_used = lines_used + 1 WHERE key_hash = ?",
                (key_hash,),
            )
            self._db.commit()
            return True

    def unmeter(self, key_hash: str) -> None:
        """Give a reserved line back after a failed upstream call."""
        with self._lock:
            self._db.execute(
                "UPDATE licenses SET lines_used = MAX(lines_used - 1, 0) WHERE key_hash = ?",
                (key_hash,),
            )
            self._db.commit()

    def meter_summary(self, key_hash: str, limit: int, now: datetime | None = None) -> bool:
        """Reserve one summary call against the separate monthly summary budget."""
        now = now or now_utc()
        with self._lock:
            row = self._row(key_hash)
            if row is None:
                return False
            self._roll_period(key_hash, now)
            row = self._row(key_hash)
            if row["summaries_used"] >= limit:
                return False
            self._db.execute(
                "UPDATE licenses SET summaries_used = summaries_used + 1 WHERE key_hash = ?",
                (key_hash,),
            )
            self._db.commit()
            return True

    def unmeter_summary(self, key_hash: str) -> None:
        """Give a reserved summary call back after a failed upstream call."""
        with self._lock:
            self._db.execute(
                "UPDATE licenses SET summaries_used = MAX(summaries_used - 1, 0) WHERE key_hash = ?",
                (key_hash,),
            )
            self._db.commit()

    def delete_license(self, key_hash: str) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM licenses WHERE key_hash = ?", (key_hash,))
            self._db.commit()
            return cur.rowcount > 0

    def list_licenses(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT key_hash, tier, lines_used, summaries_used, lines_limit,"
                " period_start, created_at, note FROM licenses ORDER BY created_at"
            ).fetchall()
            return [dict(r) for r in rows]
