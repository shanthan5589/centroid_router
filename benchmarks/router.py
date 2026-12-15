from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from sklearn.cluster import KMeans

from .data_loader import QueryItem, SplitData

CostNormMode = Literal["global", "cluster"]


class CentroidRouter:
    """K-Means centroid router with Lagrangian performance-cost model selection."""

    def __init__(
        self,
        num_centroids: int = 32,
        seed: int = 42,
        cost_norm: CostNormMode = "global",
    ) -> None:
        if cost_norm not in ("global", "cluster"):
            raise ValueError(f"Unsupported cost_norm='{cost_norm}'. Use 'global' or 'cluster'.")
        self.num_centroids = num_centroids
        self.seed = seed
        self.cost_norm: CostNormMode = cost_norm

        self.centroids: np.ndarray | None = None
        self.cluster_stats: dict[int, dict[str, tuple[float, float]]] = {}
        self.max_cost_by_cluster: dict[int, float] = {}
        self.global_cost_scale: float = 1.0
        self.models: list[str] = []
        self.embed_model: str = "BAAI/bge-small-en-v1.5"
        self.costs_enabled: bool = True

    def fit(
        self,
        split: SplitData,
        train_embs: np.ndarray,
        items: Sequence[QueryItem] | None = None,
        require_valid_costs: bool = True,
    ) -> CentroidRouter:
        """Fits K-Means on normalized training embeddings and aggregates per-cluster model stats."""
        fit_items = split.train_items if items is None else list(items)
        embs = np.asarray(train_embs, dtype=np.float64)
        if len(embs) != len(fit_items):
            raise ValueError(
                f"Expected len(train_embs)==len(fit_items), got {len(embs)} vs {len(fit_items)}."
            )
        print(f"Fitting KMeans (K={self.num_centroids}, queries={len(fit_items)})...")
        kmeans = KMeans(n_clusters=self.num_centroids, random_state=self.seed, n_init=10)
        labels = kmeans.fit_predict(embs)

        raw_centers = kmeans.cluster_centers_
        norms = np.clip(np.linalg.norm(raw_centers, axis=1, keepdims=True), 1e-12, None)
        self.centroids = raw_centers / norms

        global_stats = self._aggregate_stats(
            fit_items, split, require_valid_costs=require_valid_costs
        )
        self.cluster_stats = {}
        for k in range(self.num_centroids):
            member_positions = np.where(labels == k)[0]
            if len(member_positions) == 0:
                self.cluster_stats[k] = global_stats
                continue
            members = [fit_items[int(pos)] for pos in member_positions]
            self.cluster_stats[k] = self._aggregate_stats(
                members, split, require_valid_costs=require_valid_costs
            )

        self.max_cost_by_cluster = {
            k: (max(cost for _, cost in stats.values()) or 1.0)
            for k, stats in self.cluster_stats.items()
        }
        self.global_cost_scale = max(cost for _, cost in global_stats.values()) or 1.0
        self.models = list(split.models)
        self.costs_enabled = bool(require_valid_costs)
        return self

    @staticmethod
    def _aggregate_stats(
        items: Sequence[tuple[str, int, str]],
        split: SplitData,
        require_valid_costs: bool = True,
    ) -> dict[str, tuple[float, float]]:
        stats: dict[str, tuple[float, float]] = {}
        for model in split.models:
            sc_vals: list[float] = []
            co_vals: list[float] = []
            for ds, uid, _ in items:
                if split.score_valid and not split.score_valid[ds][model].get(uid, False):
                    raise ValueError(f"Invalid/missing training score for ({ds}, {model}, uid={uid}).")
                sc = float(split.scores[ds][model][uid])
                if not math.isfinite(sc):
                    raise ValueError(f"Non-finite training score for ({ds}, {model}, uid={uid}).")
                sc_vals.append(sc)

                if not require_valid_costs:
                    co_vals.append(0.0)
                    continue

                co_is_valid = (
                    split.cost_valid[ds][model].get(uid, False)
                    if split.cost_valid
                    else True
                )
                co = float(split.costs[ds][model][uid])
                if co_is_valid and math.isfinite(co) and co >= 0.0:
                    co_vals.append(co)
                else:
                    raise ValueError(f"Invalid/missing training cost for ({ds}, {model}, uid={uid}).")
            stats[model] = (float(np.mean(sc_vals)), float(np.mean(co_vals)))
        return stats

    def predict_clusters(self, test_embs: np.ndarray) -> np.ndarray:
        """Assigns each test embedding to its highest-cosine-similarity centroid."""
        if self.centroids is None:
            raise RuntimeError("CentroidRouter must be fitted before calling predict_clusters().")
        embs = np.asarray(test_embs, dtype=np.float64)
        return np.argmax(embs @ self.centroids.T, axis=1)

    def rank_cluster_models(self, cluster_id: int, lam: float) -> list[dict[str, Any]]:
        """Ranks candidate models in a cluster by net score (accuracy - lambda * norm_cost)."""
        if not self.cluster_stats:
            raise RuntimeError("CentroidRouter must be fitted before ranking models.")
        if cluster_id not in self.cluster_stats:
            raise KeyError(f"Invalid cluster_id={cluster_id}; expected 0..{self.num_centroids - 1}.")
        if lam != 0.0 and not self.costs_enabled:
            raise RuntimeError(
                "Cannot route with nonzero lambda when CentroidRouter was fitted with require_valid_costs=False."
            )

        stats = self.cluster_stats[cluster_id]
        denom = self.global_cost_scale if self.cost_norm == "global" else self.max_cost_by_cluster[cluster_id]
        denom = denom if denom > 0 else 1.0

        ranked = [
            {
                "model": model,
                "net_score": float(avg_acc - lam * (avg_cost / denom)),
                "avg_acc": float(avg_acc),
                "avg_cost": float(avg_cost),
            }
            for model, (avg_acc, avg_cost) in stats.items()
        ]
        ranked.sort(key=lambda item: -item["net_score"])
        return ranked

    def select_models(self, lam: float) -> dict[int, str]:
        """Selects the optimal model per cluster for cost penalty weight lambda."""
        if not self.cluster_stats:
            raise RuntimeError("CentroidRouter must be fitted before calling select_models().")
        return {
            k: self.rank_cluster_models(k, lam=lam)[0]["model"]
            for k in self.cluster_stats
        }

    def save(
        self,
        path: str | Path,
        embed_model: str | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Saves fitted centroids and cluster statistics into a portable .npz artifact."""
        if self.centroids is None or not self.cluster_stats:
            raise RuntimeError("CentroidRouter must be fitted before calling save().")

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_embed = embed_model or self.embed_model
        self.embed_model = resolved_embed

        metadata = {
            "version": 1,
            "embed_model": resolved_embed,
            "num_centroids": int(self.num_centroids),
            "seed": int(self.seed),
            "cost_norm": self.cost_norm,
            "global_cost_scale": float(self.global_cost_scale),
            "max_cost_by_cluster": {str(k): float(v) for k, v in self.max_cost_by_cluster.items()},
            "models": list(self.models or next(iter(self.cluster_stats.values())).keys()),
            "cluster_stats": {
                str(k): {m: [float(acc), float(cost)] for m, (acc, cost) in stats.items()}
                for k, stats in self.cluster_stats.items()
            },
        }
        if extra_meta:
            metadata["extra"] = extra_meta

        np.savez_compressed(
            out_path,
            centroids=np.asarray(self.centroids, dtype=np.float64),
            metadata_json=np.array(json.dumps(metadata)),
        )
        return out_path

    def route_from_clusters(self, pred_clusters: np.ndarray, lam: float) -> list[str]:
        """Maps precomputed cluster assignments to model choices for a given lambda."""
        cluster_to_model = self.select_models(lam)
        return [cluster_to_model[int(cluster_id)] for cluster_id in pred_clusters]
