from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

CostNormMode = Literal["global", "cluster"]


@dataclass(frozen=True)
class ModelCandidate:
    """Scored candidate model within a matched cluster."""

    model: str
    net_score: float
    avg_acc: float
    avg_cost: float


@dataclass(frozen=True)
class RouteDecision:
    """Result of routing one prompt embedding through CentroidRouter."""

    selected_model: str
    cluster_id: int
    cluster_similarity: float
    lam: float
    cost_norm: CostNormMode
    embed_ms: float
    route_ms: float
    ranked_candidates: list[ModelCandidate]


class CentroidInferenceRouter:
    """Standalone NumPy inference runtime for a fitted CentroidRouter .npz artifact."""

    def __init__(
        self,
        centroids: np.ndarray,
        cluster_stats: dict[int, dict[str, tuple[float, float]]],
        max_cost_by_cluster: dict[int, float],
        global_cost_scale: float,
        models: list[str],
        embed_model: str = "BAAI/bge-small-en-v1.5",
        cost_norm: CostNormMode = "global",
        extra: dict[str, Any] | None = None,
    ) -> None:
        if centroids.ndim != 2 or centroids.shape[0] == 0:
            raise ValueError(f"Expected 2D non-empty centroids array, got shape {centroids.shape}.")
        if cost_norm not in ("global", "cluster"):
            raise ValueError(f"Unsupported cost_norm='{cost_norm}'. Use 'global' or 'cluster'.")

        norms = np.clip(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12, None)
        self.centroids = np.asarray(centroids, dtype=np.float64) / norms
        self.num_centroids = int(self.centroids.shape[0])
        self.embedding_dim = int(self.centroids.shape[1])
        self.cluster_stats = cluster_stats
        self.max_cost_by_cluster = max_cost_by_cluster
        self.global_cost_scale = float(global_cost_scale) or 1.0
        self.models = list(models)
        self.embed_model = embed_model
        self.cost_norm: CostNormMode = cost_norm
        self.extra = dict(extra or {})

    @classmethod
    def load(cls, path: str | Path) -> CentroidInferenceRouter:
        """Loads a saved CentroidRouter .npz artifact without sklearn or training data."""
        artifact_path = Path(path)
        if not artifact_path.exists():
            raise FileNotFoundError(f"Router artifact not found: {artifact_path}")

        with np.load(artifact_path, allow_pickle=False) as data:
            centroids = np.asarray(data["centroids"], dtype=np.float64)
            metadata = json.loads(str(data["metadata_json"].item()))

        cluster_stats = {
            int(k): {str(m): (float(vals[0]), float(vals[1])) for m, vals in stats.items()}
            for k, stats in metadata["cluster_stats"].items()
        }
        max_cost_by_cluster = {
            int(k): float(v) for k, v in metadata["max_cost_by_cluster"].items()
        }
        return cls(
            centroids=centroids,
            cluster_stats=cluster_stats,
            max_cost_by_cluster=max_cost_by_cluster,
            global_cost_scale=float(metadata["global_cost_scale"]),
            models=[str(m) for m in metadata["models"]],
            embed_model=str(metadata.get("embed_model", "BAAI/bge-small-en-v1.5")),
            cost_norm=metadata.get("cost_norm", "global"),
            extra=metadata.get("extra"),
        )

    def rank_cluster(
        self,
        cluster_id: int,
        lam: float,
        cost_norm: CostNormMode | None = None,
        allowed_models: Sequence[str] | None = None,
    ) -> list[ModelCandidate]:
        """Ranks candidate models in a cluster using accuracy - lambda * normalized_cost."""
        if cluster_id not in self.cluster_stats:
            raise KeyError(f"Unknown cluster_id={cluster_id}; expected 0..{self.num_centroids - 1}.")

        mode: CostNormMode = self.cost_norm if cost_norm is None else cost_norm
        if mode not in ("global", "cluster"):
            raise ValueError(f"Unsupported cost_norm='{mode}'. Use 'global' or 'cluster'.")

        stats = self.cluster_stats[cluster_id]
        if allowed_models is not None:
            allowed_set = set(allowed_models)
            items = [(m, sc) for m, sc in stats.items() if m in allowed_set]
            if not items:
                raise ValueError("None of the allowed_models exist in the loaded router artifact.")
        else:
            items = list(stats.items())

        denom = self.global_cost_scale if mode == "global" else self.max_cost_by_cluster[cluster_id]
        denom = denom if denom > 0 else 1.0

        ranked = [
            ModelCandidate(
                model=model,
                net_score=float(avg_acc - lam * (avg_cost / denom)),
                avg_acc=float(avg_acc),
                avg_cost=float(avg_cost),
            )
            for model, (avg_acc, avg_cost) in items
        ]
        ranked.sort(key=lambda item: -item.net_score)
        return ranked

    def route_embedding(
        self,
        query_embedding: np.ndarray,
        lam: float,
        cost_norm: CostNormMode | None = None,
        allowed_models: Sequence[str] | None = None,
        embed_ms: float = 0.0,
    ) -> RouteDecision:
        """Routes a single query vector to its nearest centroid and ranks candidates."""
        vec = np.asarray(query_embedding, dtype=np.float64).reshape(-1)
        if vec.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, got {vec.shape[0]}."
            )
        norm = float(np.linalg.norm(vec))
        if norm > 0.0 and abs(norm - 1.0) > 1e-4:
            vec = vec / norm

        mode: CostNormMode = self.cost_norm if cost_norm is None else cost_norm
        t0 = time.perf_counter()
        sims = self.centroids @ vec
        cluster_id = int(np.argmax(sims))
        cluster_sim = float(sims[cluster_id])
        ranked = self.rank_cluster(
            cluster_id, lam=lam, cost_norm=mode, allowed_models=allowed_models
        )
        route_ms = (time.perf_counter() - t0) * 1000.0

        return RouteDecision(
            selected_model=ranked[0].model,
            cluster_id=cluster_id,
            cluster_similarity=cluster_sim,
            lam=float(lam),
            cost_norm=mode,
            embed_ms=float(embed_ms),
            route_ms=float(route_ms),
            ranked_candidates=ranked,
        )

    def encode_and_route(
        self,
        prompt: str,
        embedder: Any,
        lam: float,
        cost_norm: CostNormMode | None = None,
        allowed_models: Sequence[str] | None = None,
    ) -> RouteDecision:
        """Embeds a single prompt and runs nearest-centroid routing."""
        t0 = time.perf_counter()
        q_emb = embedder.encode(prompt, normalize_embeddings=True, show_progress_bar=False)
        embed_ms = (time.perf_counter() - t0) * 1000.0
        return self.route_embedding(
            q_emb,
            lam=lam,
            cost_norm=cost_norm,
            allowed_models=allowed_models,
            embed_ms=embed_ms,
        )
