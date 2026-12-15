from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

from .inference import CostNormMode

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
DEFAULT_ARTIFACT_PATH = PACKAGE_DIR / "artifacts" / "flagship_k32.npz"
DEFAULT_REGISTRY_PATH = PACKAGE_DIR / "models_registry.yaml"

# Hand-chosen gateway defaults; these are not selected from benchmark validation.
ROUTING_PRESETS: dict[str, float] = {
    "auto-accurate": 0.002121,
    # "auto-balanced": 0.10,
    "auto-frugal": 0.075431,
}


@dataclass(frozen=True)
class ModelTarget:
    """Single live provider endpoint for a benchmark candidate model."""

    provider: str
    litellm_model: str
    env_key: str
    api_base: str | None = None


@dataclass(frozen=True)
class ModelEntry:
    """Registry configuration for one candidate model."""

    name: str
    enabled: bool
    targets: tuple[ModelTarget, ...]


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for the CentroidRouter FastAPI service."""

    artifact_path: Path
    registry_path: Path
    embed_model: str | None
    default_lam: float
    default_cost_norm: CostNormMode
    max_fallbacks: int
    request_timeout_s: float
    cors_origins: tuple[str, ...]
    registry: dict[str, ModelEntry]


def load_env_files() -> None:
    """Loads .env files from package, repo, or workspace root without overwriting shell vars."""
    for candidate in (
        PACKAGE_DIR / ".env",
        REPO_DIR / ".env",
        REPO_DIR.parent / ".env",
    ):
        if candidate.is_file():
            load_dotenv(candidate, override=False)


def is_configured_key(value: str | None) -> bool:
    """Checks that an environment variable contains a non-placeholder key."""
    if not value:
        return False
    stripped = value.strip()
    return bool(stripped) and not stripped.startswith("your-")


def has_api_key(env_key: str) -> bool:
    return is_configured_key(os.getenv(env_key))


def load_model_registry(registry_path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, ModelEntry]:
    """Parses models_registry.yaml into typed ModelEntry objects."""
    with open(registry_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    entries: dict[str, ModelEntry] = {}
    for model_name, cfg in (raw.get("models") or {}).items():
        targets = tuple(
            ModelTarget(
                provider=str(item["provider"]),
                litellm_model=str(item["litellm_model"]),
                env_key=str(item["env_key"]),
                api_base=str(item["api_base"]) if item.get("api_base") else None,
            )
            for item in (cfg.get("targets") or [])
        )
        entries[str(model_name)] = ModelEntry(
            name=str(model_name),
            enabled=bool(cfg.get("enabled", True)),
            targets=targets,
        )
    return entries


def get_active_targets(entry: ModelEntry) -> list[ModelTarget]:
    """Returns enabled provider targets whose API keys exist in the environment."""
    if not entry.enabled:
        return []
    return [target for target in entry.targets if has_api_key(target.env_key)]


def get_available_models(
    candidate_models: list[str], registry: dict[str, ModelEntry]
) -> tuple[list[str], list[str]]:
    """Splits candidate models into callable models and unconfigured/disabled models."""
    active: list[str] = []
    inactive: list[str] = []
    for name in candidate_models:
        entry = registry.get(name)
        if entry is not None and get_active_targets(entry):
            active.append(name)
        else:
            inactive.append(name)
    return active, inactive


def resolve_routing_mode(
    requested_model: str | None,
    explicit_lam: float | None,
    default_lam: float,
) -> tuple[float, str | None, str]:
    """Resolves (lam, pinned_model, mode_label) from OpenAI model string and optional lam."""
    raw_model = (requested_model or "auto").strip()
    lowered = raw_model.lower()

    if lowered in ("auto", "centroid-router"):
        lam = default_lam if explicit_lam is None else float(explicit_lam)
        return lam, None, raw_model

    if lowered in ROUTING_PRESETS:
        lam = ROUTING_PRESETS[lowered] if explicit_lam is None else float(explicit_lam)
        return lam, None, lowered

    lam = default_lam if explicit_lam is None else float(explicit_lam)
    return lam, raw_model, "pinned"


def load_settings() -> Settings:
    """Builds runtime Settings from environment variables and YAML registry."""
    load_env_files()

    artifact_env = os.getenv("CENTROID_ARTIFACT_PATH", "").strip()
    artifact_path = Path(artifact_env) if artifact_env else DEFAULT_ARTIFACT_PATH

    registry_env = os.getenv("CENTROID_REGISTRY_PATH", "").strip()
    registry_path = Path(registry_env) if registry_env else DEFAULT_REGISTRY_PATH

    raw_cost_norm = os.getenv("CENTROID_DEFAULT_COST_NORM", "global").strip().lower()
    if raw_cost_norm not in ("global", "cluster"):
        raise ValueError(
            f"Invalid CENTROID_DEFAULT_COST_NORM='{raw_cost_norm}'. Expected 'global' or 'cluster'."
        )
    default_cost_norm: CostNormMode = raw_cost_norm  # type: ignore[assignment]

    cors_raw = os.getenv(
        "CENTROID_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    )
    cors_origins = tuple(origin.strip() for origin in cors_raw.split(",") if origin.strip())

    return Settings(
        artifact_path=artifact_path,
        registry_path=registry_path,
        embed_model=os.getenv("CENTROID_EMBED_MODEL", "").strip() or None,
        default_lam=float(os.getenv("CENTROID_DEFAULT_LAM", "0.10")),
        default_cost_norm=default_cost_norm,
        max_fallbacks=max(1, int(os.getenv("CENTROID_MAX_FALLBACKS", "3"))),
        request_timeout_s=float(os.getenv("CENTROID_REQUEST_TIMEOUT_S", "120")),
        cors_origins=cors_origins,
        registry=load_model_registry(registry_path),
    )
