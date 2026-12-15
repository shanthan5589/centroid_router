from __future__ import annotations

import gc
import sys
import types
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import Normalizer
from torch import nn

from .data_loader import QueryItem, SplitData, compute_texts_hash
from .evaluation import _checked_cost, _checked_score, compute_baselines

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_POOLS = ("flagship", "small")
DENSE_LAMBDAS = [0.0] + np.geomspace(1e-3, 10.0, 50).tolist()
DENSE_WEIGHTS = [(round(1.0 - i / 50.0, 4), round(i / 50.0, 4)) for i in range(51)]
DENSE_THRESHOLDS = np.linspace(0.0, 1.0, 51).tolist()


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _avengers_norm_acc(acc_mat: np.ndarray) -> np.ndarray:
    acc_min = acc_mat.min(axis=1, keepdims=True)
    acc_max = acc_mat.max(axis=1, keepdims=True)
    acc_range = acc_max - acc_min
    return np.where(acc_range > 0, (acc_mat - acc_min) / np.where(acc_range > 0, acc_range, 1.0), 1.0)


def _avengers_cost_score(cost_mat: np.ndarray) -> np.ndarray:
    cost_max = cost_mat.max(axis=1, keepdims=True)
    return np.where(cost_max > 0, 1.0 - (cost_mat / np.where(cost_max > 0, cost_max, 1.0)), 1.0)


def _import_text_mf() -> type:
    try:
        import wandb  # noqa: F401
    except ImportError:
        sys.modules["wandb"] = types.ModuleType("wandb")
    from baselines.EmbedLLM.algorithm.mf import TextMF

    return TextMF


def load_or_build_pool_embeddings(
    pool: str,
    all_records: Sequence[Any],
    embed_model_name: str,
    cache_dir: Path,
) -> dict[str, np.ndarray]:
    """Embeds every unique prompt in the pool once and caches by SHA-256 hash."""
    unique_prompts = sorted({
        r.prompt if isinstance(r.prompt, str) else str(r.prompt) for r in all_records
    })
    prompts_hash = compute_texts_hash(unique_prompts)
    cache_file = cache_dir / f"pool_embs_{pool}.npz"

    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as data:
            cached_model = str(data["embed_model"]) if "embed_model" in data else ""
            cached_hash = str(data["prompts_hash"]) if "prompts_hash" in data else ""
            if cached_model == embed_model_name and cached_hash == prompts_hash:
                embs = data["embs"]
                print(f"[{pool}] Loaded verified pool embeddings from {cache_file} ({embs.shape})")
                return {prompt: embs[i] for i, prompt in enumerate(unique_prompts)}
        print(f"[{pool}] Cache mismatch at {cache_file}; recomputing embeddings...")

    from sentence_transformers import SentenceTransformer

    print(f"[{pool}] Embedding {len(unique_prompts)} unique prompts with {embed_model_name}...")
    embedder = SentenceTransformer(embed_model_name)
    embs = embedder.encode(
        unique_prompts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
    )
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_file,
        embed_model=np.array(embed_model_name),
        prompts_hash=np.array(prompts_hash),
        embs=embs,
    )
    print(f"[{pool}] Saved pool embeddings cache to {cache_file}")
    del embedder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {prompt: embs[i] for i, prompt in enumerate(unique_prompts)}


def _fit_avengers_stats(
    split: SplitData,
    train_embs: np.ndarray,
    num_centroids: int,
    seed: int,
    items: Sequence[QueryItem] | None = None,
    require_valid_costs: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fits SimpleClusterRouter/BalanceClusterRouter KMeans + per-cluster stats.

    When ``require_valid_costs=False``, ``cost_mat`` stays all zeros so missing or
    unpriced ``$0.00`` records cannot leak into accuracy-only routing decisions.
    """
    fit_items = split.train_items if items is None else items
    normalizer = Normalizer(norm="l2")
    tr_norm = normalizer.fit_transform(np.asarray(train_embs, dtype=np.float64))
    if len(tr_norm) != len(fit_items):
        raise ValueError(f"Expected {len(fit_items)} embeddings, got {len(tr_norm)}.")
    kmeans = KMeans(n_clusters=num_centroids, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(tr_norm)

    num_models = len(split.models)
    acc_mat = np.zeros((num_centroids, num_models), dtype=np.float64)
    cost_mat = np.zeros((num_centroids, num_models), dtype=np.float64)
    has_data = np.zeros(num_centroids, dtype=bool)

    for k in range(num_centroids):
        member_pos = np.where(labels == k)[0]
        if len(member_pos) == 0:
            continue
        has_data[k] = True
        members = [fit_items[int(p)] for p in member_pos]
        for m_idx, model in enumerate(split.models):
            acc_mat[k, m_idx] = float(
                np.mean([_checked_score(split, d, model, u) for d, u, _ in members])
            )
            if require_valid_costs:
                cost_mat[k, m_idx] = float(
                    np.mean([_checked_cost(split, d, model, u) for d, u, _ in members])
                )

    return kmeans.cluster_centers_, acc_mat, cost_mat, has_data


def _route_avengers_top_k(
    test_embs: np.ndarray,
    centers: np.ndarray,
    cluster_scores: np.ndarray,
    has_data: np.ndarray,
    models: Sequence[str],
    top_k: int = 3,
    beta: float = 9.0,
) -> list[str]:
    """Vectorized implementation of SimpleClusterRouter.route_queries_batch."""
    te_norm = Normalizer(norm="l2").transform(np.asarray(test_embs, dtype=np.float64))
    distances = 1.0 - te_norm @ centers.T

    top_idx = np.argsort(distances, axis=1)[:, :top_k]
    top_dist = np.take_along_axis(distances, top_idx, axis=1)
    logits = -beta * top_dist
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    num_clusters, num_models = cluster_scores.shape
    rank_scores = np.zeros((num_clusters, num_models), dtype=np.float64)
    for k in range(num_clusters):
        if not has_data[k]:
            continue
        order = sorted(range(num_models), key=lambda m: cluster_scores[k, m], reverse=True)
        for rank, m_idx in enumerate(order):
            rank_scores[k, m_idx] = 1.0 / (rank + 1)

    expert_scores = np.einsum("ij,ijk->ik", probs, rank_scores[top_idx])
    best_model_ids = np.argmax(expert_scores, axis=1)
    return [models[int(idx)] for idx in best_model_ids]


class _PairwiseMF(nn.Module):
    """RouteLLM pairwise Bradley-Terry MF router."""

    def __init__(self, text_dim: int, dim: int = 128) -> None:
        super().__init__()
        self.P = nn.Embedding(2, dim)
        self.text_proj = nn.Linear(text_dim, dim, bias=False)
        self.classifier = nn.Linear(dim, 1, bias=False)

    def forward(self, win_id: torch.Tensor, loss_id: torch.Tensor, q_emb: torch.Tensor) -> torch.Tensor:
        p_win = nn.functional.normalize(self.P(win_id), p=2, dim=1)
        p_loss = nn.functional.normalize(self.P(loss_id), p=2, dim=1)
        q_proj = self.text_proj(q_emb)
        return self.classifier((p_win - p_loss) * q_proj).squeeze(-1)


def _select_routellm_pair(
    split: SplitData,
    items: Sequence[QueryItem] | None = None,
    datasets: Sequence[str] | None = None,
) -> tuple[str, str]:
    """Selects (strong_model, weak_model) strictly from training items."""
    if len(split.models) < 2:
        raise ValueError(
            f"RouteLLM requires at least 2 candidate models to form a strong/weak pair; got {len(split.models)}."
        )
    fit_items = split.train_items if items is None else items
    fit_datasets = (
        sorted({ds for ds, _, _ in fit_items}) if datasets is None else list(datasets)
    )
    train_base = compute_baselines(
        split, items=fit_items, datasets=fit_datasets, require_valid_costs=True
    )
    strong = train_base["best_single_model"]
    strong_cost = train_base["model_total_cost"][strong]

    cheap_candidates = [
        m for m in split.models if m != strong and train_base["model_total_cost"][m] <= 0.20 * strong_cost
    ]
    if not cheap_candidates:
        cheap_candidates = [m for m in split.models if m != strong]

    weak = max(
        cheap_candidates,
        key=lambda m: float(np.mean([train_base["model_acc_by_ds"][m][d] for d in fit_datasets])),
    )
    return strong, weak
