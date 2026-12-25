from __future__ import annotations

import asyncio
import logging

from .config import load_settings
from .inference import CentroidInferenceRouter
from .model_health import HEALTH_CHECK_INTERVAL_S, ModelHealthMonitor
from .model_health_store import PostgresModelHealthStore

logger = logging.getLogger("centroid_router.model_health_job")


async def run_health_check_job() -> None:
    settings = load_settings()
    router = CentroidInferenceRouter.load(settings.artifact_path)
    candidates = list(router.models)

    store = PostgresModelHealthStore()
    if not store.configured:
        raise RuntimeError("DATABASE_URL must be configured for the model health job")

    store.ensure_schema()
    store.write_statuses({model: "checking" for model in candidates})

    monitor = ModelHealthMonitor(
        candidates,
        settings.registry,
        interval_s=HEALTH_CHECK_INTERVAL_S,
    )
    write_lock = asyncio.Lock()

    async def persist_model_status(model: str, status: str) -> None:
        async with write_lock:
            await asyncio.to_thread(store.write_statuses, {model: status})

    statuses = await monitor.check_once(on_model_complete=persist_model_status)
    active_count = sum(status == "active" for status in statuses.values())
    inactive_count = sum(status == "inactive" for status in statuses.values())
    logger.info(
        "Weekly model health checks completed: %d active, %d inactive",
        active_count,
        inactive_count,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_health_check_job())


if __name__ == "__main__":
    main()
