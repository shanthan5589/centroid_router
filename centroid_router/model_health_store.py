from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Iterable

logger = logging.getLogger("centroid_router.model_health_store")

HEALTH_TABLE = "model_health_status"
HEALTH_STATUS_MAX_AGE = timedelta(days=14)
CHECKING_STATUS_MAX_AGE = timedelta(hours=1)
READ_CACHE_TTL_S = 2.0
VALID_STATUSES = {"active", "inactive", "checking"}


class PostgresModelHealthStore:
    """Persists the latest scheduled model health checks in PostgreSQL."""

    def __init__(
        self,
        database_url: str | None = None,
        *,
        cache_ttl_s: float = READ_CACHE_TTL_S,
    ) -> None:
        self._database_url = database_url or os.getenv("DATABASE_URL")
        self._cache_ttl_s = cache_ttl_s
        self._cache_lock = threading.Lock()
        self._cache_loaded_at = 0.0
        self._cache_model_ids: tuple[str, ...] = ()
        self._cache: dict[str, str] = {}
        self._cache_updated_at: dict[str, datetime] = {}

    @property
    def configured(self) -> bool:
        return bool(self._database_url)

    def _connect(self):
        if not self._database_url:
            raise RuntimeError("DATABASE_URL is not configured")
        import psycopg

        return psycopg.connect(self._database_url, connect_timeout=5)

    def ensure_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {HEALTH_TABLE} (
                    model_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL CHECK (status IN ('active', 'inactive', 'checking')),
                    checked_at TIMESTAMPTZ,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def write_statuses(self, statuses: dict[str, str]) -> None:
        if not statuses:
            return
        invalid = set(statuses.values()) - VALID_STATUSES
        if invalid:
            raise ValueError(f"Invalid model health status: {sorted(invalid)}")

        checked_at = datetime.now(timezone.utc)
        rows = [
            (model_id, status, None if status == "checking" else checked_at)
            for model_id, status in statuses.items()
        ]
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(
                    f"""
                    INSERT INTO {HEALTH_TABLE} (model_id, status, checked_at, updated_at)
                    VALUES (%s, %s, %s, CURRENT_TIMESTAMP)
                    ON CONFLICT (model_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        checked_at = EXCLUDED.checked_at,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    rows,
                )
        with self._cache_lock:
            self._cache_loaded_at = 0.0
            self._cache_updated_at = {}

    def read_statuses(self, model_ids: Iterable[str]) -> dict[str, str]:
        requested = tuple(model_ids)
        if not requested:
            return {}
        if not self._database_url:
            return {model_id: "unavailable" for model_id in requested}

        now = time.monotonic()
        with self._cache_lock:
            if (
                requested == self._cache_model_ids
                and now - self._cache_loaded_at < self._cache_ttl_s
            ):
                return {model_id: self._cache.get(model_id, "unavailable") for model_id in requested}

            try:
                with self._connect() as connection:
                    with connection.cursor() as cursor:
                        cursor.execute(
                            f"""
                            SELECT model_id, status, checked_at, updated_at
                            FROM {HEALTH_TABLE}
                            WHERE model_id = ANY(%s)
                            """,
                            (list(requested),),
                        )
                        rows = cursor.fetchall()
            except Exception as exc:
                logger.warning(
                    "Could not read model health statuses from PostgreSQL (%s)",
                    type(exc).__name__,
                )
                statuses = {model_id: "unavailable" for model_id in requested}
                updated_at_by_model: dict[str, datetime] = {}
            else:
                current_time = datetime.now(timezone.utc)
                statuses = {model_id: "unavailable" for model_id in requested}
                updated_at_by_model = {}
                for model_id, status, checked_at, updated_at in rows:
                    if status not in VALID_STATUSES:
                        continue
                    updated_at_by_model[model_id] = updated_at
                    if status == "checking":
                        age = current_time - updated_at
                        statuses[model_id] = (
                            "checking" if age <= CHECKING_STATUS_MAX_AGE else "unavailable"
                        )
                    elif checked_at is not None:
                        age = current_time - checked_at
                        statuses[model_id] = (
                            status if age <= HEALTH_STATUS_MAX_AGE else "inactive"
                        )

            self._cache = statuses
            self._cache_updated_at = updated_at_by_model
            self._cache_model_ids = requested
            self._cache_loaded_at = now
            return dict(statuses)

    def read_snapshot(
        self,
        model_ids: Iterable[str],
    ) -> tuple[dict[str, str], str | None]:
        requested = tuple(model_ids)
        statuses = self.read_statuses(requested)
        if not self._database_url:
            return statuses, None

        with self._cache_lock:
            if requested != self._cache_model_ids or not self._cache_updated_at:
                return statuses, None
            last_updated = max(self._cache_updated_at.values()).isoformat()
        return statuses, last_updated
