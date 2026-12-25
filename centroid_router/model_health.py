from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from .config import ModelEntry, ModelTarget, get_active_targets
from .llm_client import probe_model_target

logger = logging.getLogger("centroid_router.model_health")

HEALTH_CHECK_INTERVAL_S = 7 * 24 * 60 * 60
HEALTH_CHECK_TIMEOUT_S = 15.0
HEALTH_CHECK_CONCURRENCY = 4
FAILURES_BEFORE_INACTIVE = 2
MAX_SUCCESS_AGE_INTERVALS = 2

Probe = Callable[[ModelTarget, float], Awaitable[bool]]
StatusUpdate = Callable[[str, str], Awaitable[None]]


@dataclass
class _TargetHealth:
    checked: bool = False
    consecutive_failures: int = 0
    last_success_at: float | None = None


class ModelHealthMonitor:
    """Periodically probes configured model/provider pairs and aggregates health."""

    def __init__(
        self,
        candidate_models: list[str],
        registry: dict[str, ModelEntry],
        *,
        interval_s: float = HEALTH_CHECK_INTERVAL_S,
        timeout_s: float = HEALTH_CHECK_TIMEOUT_S,
        concurrency: int = HEALTH_CHECK_CONCURRENCY,
        probe: Probe = probe_model_target,
    ) -> None:
        self._candidate_models = tuple(candidate_models)
        self._registry = registry
        self.interval_s = interval_s
        self.timeout_s = timeout_s
        self._concurrency = max(1, concurrency)
        self._probe = probe
        self._target_health: dict[tuple[str, ModelTarget], _TargetHealth] = {}

    @staticmethod
    def _key(model: str, target: ModelTarget) -> tuple[str, ModelTarget]:
        return (model, target)

    async def check_once(
        self,
        on_model_complete: StatusUpdate | None = None,
    ) -> dict[str, str]:
        """Checks targets concurrently and reports each model as its checks finish."""
        semaphore = asyncio.Semaphore(self._concurrency)
        targets_by_model: dict[str, list[ModelTarget]] = {}
        for model in self._candidate_models:
            entry = self._registry.get(model)
            targets_by_model[model] = get_active_targets(entry) if entry else []

        remaining_targets = {
            model: len(targets) for model, targets in targets_by_model.items()
        }

        if on_model_complete is not None:
            for model, targets in targets_by_model.items():
                if not targets:
                    await on_model_complete(model, "inactive")

        async def check_target(model: str, target: ModelTarget) -> None:
            key = self._key(model, target)
            state = self._target_health.setdefault(key, _TargetHealth())
            try:
                async with semaphore:
                    succeeded = await asyncio.wait_for(
                        self._probe(target, self.timeout_s), timeout=self.timeout_s
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                succeeded = False
                logger.debug(
                    "Model probe failed for %s via %s (%s)",
                    model,
                    target.provider,
                    type(exc).__name__,
                )

            state.checked = True
            if succeeded:
                state.consecutive_failures = 0
                state.last_success_at = time.monotonic()
            else:
                state.consecutive_failures += 1

            remaining_targets[model] -= 1
            if remaining_targets[model] == 0 and on_model_complete is not None:
                await on_model_complete(model, self.model_status(model))

        await asyncio.gather(
            *(
                check_target(model, target)
                for model, targets in targets_by_model.items()
                for target in targets
            )
        )
        return {
            model: self.model_status(model) for model in self._candidate_models
        }

    def _target_status(self, key: tuple[str, ModelTarget], now: float) -> str:
        state = self._target_health.get(key)
        if state is None or not state.checked:
            return "checking"
        if (
            state.last_success_at is not None
            and state.consecutive_failures < FAILURES_BEFORE_INACTIVE
            and now - state.last_success_at <= self.interval_s * MAX_SUCCESS_AGE_INTERVALS
        ):
            return "active"
        if (
            state.consecutive_failures >= FAILURES_BEFORE_INACTIVE
            or state.last_success_at is None
            or now - state.last_success_at > self.interval_s * MAX_SUCCESS_AGE_INTERVALS
        ):
            return "inactive"
        return "checking"

    def model_status(self, model: str) -> str:
        """Returns active, inactive, or checking for a candidate model."""
        entry = self._registry.get(model)
        targets = get_active_targets(entry) if entry is not None else []
        if not targets:
            return "inactive"

        now = time.monotonic()
        target_statuses = [
            self._target_status(self._key(model, target), now) for target in targets
        ]
        if "active" in target_statuses:
            return "active"
        if all(status == "inactive" for status in target_statuses):
            return "inactive"
        return "checking"
