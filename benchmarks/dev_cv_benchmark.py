from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from .baselines import (
    DEFAULT_EMBED_MODEL,
    DENSE_LAMBDAS,
    DENSE_THRESHOLDS,
    DENSE_WEIGHTS,
    _PairwiseMF,
    _avengers_cost_score,
    _avengers_norm_acc,
    _fit_avengers_stats,
    _import_text_mf,
    _route_avengers_top_k,
    _seed_everything,
    _select_routellm_pair,
    load_or_build_pool_embeddings,
)
from .data_loader import (
    ObservationRecord,
    SplitData,
    _build_split_from_grouped_rows,
    _group_observations_by_prompt,
    _split_prompt_rows_by_dataset,
    audit_pool_coverage,
    load_pool_observations,
    select_complete_coverage_observations,
    validate_split_invariants,
)
from .evaluation import (
    _checked_score,
    build_val_referenced_test_baselines,
    compute_baselines,
    evaluate_model_choices,
)
from .router import CentroidRouter


def _mean_std_ddof1(vals: Sequence[float | None]) -> tuple[float | None, float | None, int]:
    valid = [float(v) for v in vals if v is not None]
    if not valid:
        return None, None, 0
    mean = float(np.mean(valid))
    std = float(np.std(valid, ddof=1)) if len(valid) >= 2 else None
    return mean, std, len(valid)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "outputs"


@dataclass
class DevCVSetup:
    pool: str
    models: list[str]
    cohort_report: dict[str, Any]
    duplicate_summary: dict[str, Any]
    dev_test_split: SplitData
    cv_folds: list[SplitData]
    split_manifest: dict[str, Any]


def _prompt_keys_and_texts(items: Sequence[tuple[str, int, str]]) -> tuple[set[tuple[str, str]], set[str]]:
    keys = {(ds, q) for ds, _, q in items}
    texts = {q for _, _, q in items}
    return keys, texts


def build_dev_test_and_cv_splits(
    observations: Sequence[ObservationRecord],
    models: Sequence[str],
    pool: str = "flagship",
    split_seed: int = 42,
    cv_seed: int = 42,
    outer_ratio: float = 0.8,
    n_folds: int = 5,
    require_valid_costs: bool = True,
    cohort_report: dict[str, Any] | None = None,
    duplicate_summary: dict[str, Any] | None = None,
) -> DevCVSetup:
    """Builds one shared stratified 80% Dev / 20% Untouched Test split and 5 stratified CV folds inside Dev."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    grouped_rows = sorted(
        _group_observations_by_prompt(observations).values(),
        key=lambda r: (r[0], r[1], r[2]),
    )
    dev_rows, test_rows, split_warnings = _split_prompt_rows_by_dataset(
        grouped_rows, train_ratio=outer_ratio, seed=split_seed
    )

    dev_test_split = _build_split_from_grouped_rows(
        train_rows=dev_rows,
        val_rows=[],
        test_rows=test_rows,
        models=models,
        cohort_name=f"{pool}_shared_80_20",
        require_valid_costs=require_valid_costs,
        warnings=split_warnings,
    )

    dev_keys, dev_texts = _prompt_keys_and_texts(dev_test_split.train_items)
    test_keys, test_texts = _prompt_keys_and_texts(dev_test_split.test_items)
    if dev_keys & test_keys:
        raise ValueError(f"Dev/Test key overlap detected: {len(dev_keys & test_keys)}")
    if dev_texts & test_texts:
        raise ValueError(f"Dev/Test raw prompt text overlap detected: {len(dev_texts & test_texts)}")

    # Stratify the 80% Dev rows evenly into n_folds by dataset.
    by_ds: dict[str, list[tuple[str, int, str, list[ObservationRecord]]]] = defaultdict(list)
    for row in dev_rows:
        by_ds[row[0]].append(row)

    rng = random.Random(cv_seed)
    fold_buckets: list[list[tuple[str, int, str, list[ObservationRecord]]]] = [[] for _ in range(n_folds)]
    for ds_key in sorted(by_ds):
        ds_rows = sorted(by_ds[ds_key], key=lambda r: (r[1], r[2]))
        if len(ds_rows) < n_folds:
            raise ValueError(
                f"Dataset '{ds_key}' only has {len(ds_rows)} Dev prompts (< {n_folds} folds)."
            )
        indices = list(range(len(ds_rows)))
        rng.shuffle(indices)
        for pos, idx in enumerate(indices):
            fold_buckets[pos % n_folds].append(ds_rows[idx])

    cv_folds: list[SplitData] = []
    seen_val_keys: set[tuple[str, str]] = set()
    seen_val_texts: set[str] = set()
    fold_counts_summary: list[dict[str, Any]] = []

    for fold_idx in range(n_folds):
        val_rows = sorted(fold_buckets[fold_idx], key=lambda r: (r[0], r[1], r[2]))
        train_rows = sorted(
            [row for j in range(n_folds) if j != fold_idx for row in fold_buckets[j]],
            key=lambda r: (r[0], r[1], r[2]),
        )
        fold_split = _build_split_from_grouped_rows(
            train_rows=train_rows,
            val_rows=val_rows,
            test_rows=[],
            models=models,
            cohort_name=f"{pool}_dev_cv_fold{fold_idx}",
            require_valid_costs=require_valid_costs,
            warnings=split_warnings,
        )
        validate_split_invariants(fold_split, require_valid_costs=require_valid_costs)

        f_tr_keys, f_tr_texts = _prompt_keys_and_texts(fold_split.train_items)
        f_va_keys, f_va_texts = _prompt_keys_and_texts(fold_split.val_items)
        if f_tr_keys & f_va_keys or f_tr_texts & f_va_texts:
            raise ValueError(f"Prompt leakage inside CV fold {fold_idx}.")
        if (f_tr_keys | f_va_keys) != dev_keys:
            raise ValueError(f"CV fold {fold_idx} does not match exact Dev keys.")
        if f_va_keys & test_keys or f_va_texts & test_texts:
            raise ValueError(f"CV fold {fold_idx} overlaps untouched Test split.")
        if f_va_keys & seen_val_keys or f_va_texts & seen_val_texts:
            raise ValueError(f"CV fold {fold_idx} overlaps an earlier validation fold.")

        seen_val_keys |= f_va_keys
        seen_val_texts |= f_va_texts
        cv_folds.append(fold_split)

        fold_counts_summary.append({
            "fold": fold_idx,
            "n_train": len(fold_split.train_items),
            "n_val": len(fold_split.val_items),
            "val_by_dataset": {
                ds: int(fold_split.dataset_split_counts[ds]["val"])
                for ds in sorted(fold_split.dataset_split_counts)
            },
        })

    if seen_val_keys != dev_keys:
        raise ValueError("Union of 5 CV validation folds does not match Dev set.")

    manifest = {
        "pool": pool,
        "split_seed": int(split_seed),
        "cv_seed": int(cv_seed),
        "outer_ratio": float(outer_ratio),
        "n_folds": int(n_folds),
        "n_total_prompts": len(grouped_rows),
        "n_dev_prompts": len(dev_test_split.train_items),
        "n_test_prompts": len(dev_test_split.test_items),
        "n_unique_prompt_texts_total": len({r[2] for r in grouped_rows}),
        "zero_dev_test_key_overlap": True,
        "zero_dev_test_text_overlap": True,
        "zero_cv_fold_overlap": True,
        "models": list(models),
        "datasets": sorted(dev_test_split.dataset_split_counts),
        "dataset_dev_test_counts": {
            ds: {
                "total": int(dev_test_split.dataset_split_counts[ds]["total"]),
                "dev": int(dev_test_split.dataset_split_counts[ds]["train"]),
                "test": int(dev_test_split.dataset_split_counts[ds]["test"]),
            }
            for ds in sorted(dev_test_split.dataset_split_counts)
        },
        "cv_folds": fold_counts_summary,
        "test_prompt_keys": [[ds, q] for ds, _, q in dev_test_split.test_items],
        "dev_fold_assignments": [
            [[ds, q] for ds, _, q in fold.val_items] for fold in cv_folds
        ],
    }

    return DevCVSetup(
        pool=pool,
        models=list(models),
        cohort_report=cohort_report or {},
        duplicate_summary=duplicate_summary or {},
        dev_test_split=dev_test_split,
        cv_folds=cv_folds,
        split_manifest=manifest,
    )


def _embs_for_items(items: Sequence[tuple[str, int, str]], emb_by_prompt: dict[str, np.ndarray]) -> np.ndarray:
    if not items:
        any_emb = next(iter(emb_by_prompt.values()))
        return np.zeros((0, len(any_emb)), dtype=np.float32)
    return np.asarray([emb_by_prompt[q] for _, _, q in items], dtype=np.float32)


def _summarize_cv_sweep(
    param_values: Sequence[float],
    per_fold_evals: Sequence[dict[float, dict[str, Any]]],
    val_baselines_by_fold: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregates validation metrics across CV folds for each swept parameter value."""
    total_best_single_cost = sum(
        float(vb["best_single_total_cost"]) for vb in val_baselines_by_fold if vb.get("best_single_total_cost") is not None
    )

    rows: list[dict[str, Any]] = []
    for p in param_values:
        pf = float(p)
        fold_entries: list[dict[str, Any]] = []
        accs: list[float] = []
        sample_accs: list[float] = []
        costs: list[float] = []
        cost_saves: list[float] = []
        gain_bs: list[float] = []
        chosen_totals: Counter[str] = Counter()

        for f_idx, f_map in enumerate(per_fold_evals):
            res = f_map[pf]
            acc = float(res["acc"])
            s_acc = float(res["sample_acc"])
            tc = float(res["total_cost"])
            cs = float(res["cost_save"])
            gb = float(res["gain_b"])
            accs.append(acc)
            sample_accs.append(s_acc)
            costs.append(tc)
            cost_saves.append(cs)
            gain_bs.append(gb)
            chosen_totals.update(res.get("chosen_counts", {}))
            fold_entries.append({
                "fold": f_idx,
                "acc": acc,
                "sample_acc": s_acc,
                "total_cost": tc,
                "cost_save": cs,
                "gain_b": gb,
            })

        acc_m, acc_s, _ = _mean_std_ddof1(accs)
        sa_m, _, _ = _mean_std_ddof1(sample_accs)
        cs_m, cs_s, _ = _mean_std_ddof1(cost_saves)
        gb_m, gb_s, _ = _mean_std_ddof1(gain_bs)
        tc_m, tc_s, _ = _mean_std_ddof1(costs)
        total_cost = float(sum(costs))
        pooled_cost_save = (
            float(1.0 - total_cost / total_best_single_cost)
            if total_best_single_cost > 0.0
            else None
        )

        rows.append({
            "param": pf,
            "mean_val_acc": float(acc_m),
            "std_val_acc": float(acc_s) if acc_s is not None else 0.0,
            "mean_val_sample_acc": float(sa_m),
            "total_val_cost": total_cost,
            "mean_val_fold_cost": float(tc_m),
            "std_val_fold_cost": float(tc_s) if tc_s is not None else 0.0,
            "mean_val_cost_save": float(cs_m),
            "std_val_cost_save": float(cs_s) if cs_s is not None else 0.0,
            "pooled_val_cost_save": pooled_cost_save,
            "mean_val_gain_b": float(gb_m),
            "std_val_gain_b": float(gb_s) if gb_s is not None else 0.0,
            "chosen_counts": dict(chosen_totals),
            "per_fold": fold_entries,
        })
    return rows


def _run_centroid_cv(
    cv_folds: Sequence[SplitData],
    fold_embs: Sequence[tuple[np.ndarray, np.ndarray]],
    val_baselines_by_fold: Sequence[dict[str, Any]],
    lambdas: Sequence[float],
    num_centroids: int,
    seed: int,
) -> list[dict[str, Any]]:
    per_fold_evals: list[dict[float, dict[str, Any]]] = []
    for f_idx, (fold, (tr_e, va_e)) in enumerate(zip(cv_folds, fold_embs)):
        router = CentroidRouter(num_centroids=num_centroids, cost_norm="global", seed=seed).fit(
            fold,
            tr_e,
            items=fold.train_items,
            require_valid_costs=True,
        )
        val_clusters = router.predict_clusters(va_e)
        f_map: dict[float, dict[str, Any]] = {}
        for lam in lambdas:
            lam_f = float(lam)
            choices = router.route_from_clusters(val_clusters, lam=lam_f)
            f_map[lam_f] = evaluate_model_choices(
                choices,
                fold,
                val_baselines_by_fold[f_idx],
                items=fold.val_items,
                datasets=fold.val_datasets,
                require_valid_costs=True,
            )
        per_fold_evals.append(f_map)
    return _summarize_cv_sweep(lambdas, per_fold_evals, val_baselines_by_fold)


def _run_avengers_cv(
    cv_folds: Sequence[SplitData],
    fold_embs: Sequence[tuple[np.ndarray, np.ndarray]],
    val_baselines_by_fold: Sequence[dict[str, Any]],
    weights: Sequence[tuple[float, float]],
    num_centroids: int,
    seed: int,
) -> dict[str, Any]:
    w_perf_grid = [float(wp) for wp, _ in weights]
    evals_raw: list[dict[float, dict[str, Any]]] = []
    evals_norm: list[dict[float, dict[str, Any]]] = []
    evals_fixed: list[dict[float, dict[str, Any]]] = []

    for f_idx, (fold, (tr_e, va_e)) in enumerate(zip(cv_folds, fold_embs)):
        c_raw, acc_tr, cost_tr, has_tr = _fit_avengers_stats(
            fold, tr_e, num_centroids, seed, items=fold.train_items, require_valid_costs=True
        )
        c_norm = c_raw / np.clip(np.linalg.norm(c_raw, axis=1, keepdims=True), 1e-12, None)
        norm_acc = _avengers_norm_acc(acc_tr)
        cost_score = _avengers_cost_score(cost_tr)

        fixed_ch = _route_avengers_top_k(va_e, c_raw, acc_tr, has_tr, fold.models, top_k=3, beta=9.0)
        fixed_res = evaluate_model_choices(
            fixed_ch,
            fold,
            val_baselines_by_fold[f_idx],
            items=fold.val_items,
            datasets=fold.val_datasets,
            require_valid_costs=True,
        )
        evals_fixed.append({1.0: fixed_res})

        m_raw: dict[float, dict[str, Any]] = {}
        m_norm: dict[float, dict[str, Any]] = {}
        for wp, wc in weights:
            wp_f = float(wp)
            bal = wp * norm_acc + wc * cost_score
            ch_r = _route_avengers_top_k(va_e, c_raw, bal, has_tr, fold.models, top_k=3, beta=9.0)
            ch_n = _route_avengers_top_k(va_e, c_norm, bal, has_tr, fold.models, top_k=3, beta=9.0)
            m_raw[wp_f] = evaluate_model_choices(
                ch_r,
                fold,
                val_baselines_by_fold[f_idx],
                items=fold.val_items,
                datasets=fold.val_datasets,
                require_valid_costs=True,
            )
            m_norm[wp_f] = evaluate_model_choices(
                ch_n,
                fold,
                val_baselines_by_fold[f_idx],
                items=fold.val_items,
                datasets=fold.val_datasets,
                require_valid_costs=True,
            )
        evals_raw.append(m_raw)
        evals_norm.append(m_norm)

    return {
        "AvengersPro": _summarize_cv_sweep(w_perf_grid, evals_raw, val_baselines_by_fold),
        "AvengersPro (norm)": _summarize_cv_sweep(w_perf_grid, evals_norm, val_baselines_by_fold),
        "Avengers (top_k=3)": _summarize_cv_sweep([1.0], evals_fixed, val_baselines_by_fold)[0],
    }


def _run_embedllm_knn_cv(
    cv_folds: Sequence[SplitData],
    fold_embs: Sequence[tuple[np.ndarray, np.ndarray]],
    val_baselines_by_fold: Sequence[dict[str, Any]],
    n_neighbors: int = 131,
) -> dict[str, Any]:
    evals: list[dict[float, dict[str, Any]]] = []
    for f_idx, (fold, (tr_e, va_e)) in enumerate(zip(cv_folds, fold_embs)):
        k = min(n_neighbors, len(fold.train_items))
        score_mat = np.array(
            [[_checked_score(fold, ds, m, uid) for m in fold.models] for ds, uid, _ in fold.train_items],
            dtype=np.float32,
        )
        sims = np.asarray(va_e, dtype=np.float32) @ np.asarray(tr_e, dtype=np.float32).T
        top_k_idx = np.argpartition(sims, -k, axis=1)[:, -k:]
        pred_scores = score_mat[top_k_idx].mean(axis=1)
        ch = [fold.models[int(idx)] for idx in np.argmax(pred_scores, axis=1)]
        res = evaluate_model_choices(
            ch,
            fold,
            val_baselines_by_fold[f_idx],
            items=fold.val_items,
            datasets=fold.val_datasets,
            require_valid_costs=True,
        )
        evals.append({float(n_neighbors): res})
    return _summarize_cv_sweep([float(n_neighbors)], evals, val_baselines_by_fold)[0]


def _run_routellm_epochs_cv(
    cv_folds: Sequence[SplitData],
    fold_embs: Sequence[tuple[np.ndarray, np.ndarray]],
    max_epochs: int = 60,
    dim: int = 128,
    lr: float = 3e-4,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Trains RouteLLM (MF) across 5 folds for epochs 1..max_epochs and caches val probabilities per epoch."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = nn.BCEWithLogitsLoss()

    def _build_pairs(
        fold: SplitData, items: Sequence[tuple[str, int, str]], emb_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wins, losses, idxs = [], [], []
        strong, weak = pair_models
        for pos, (ds_key, uid, _) in enumerate(items):
            s_strong = _checked_score(fold, ds_key, strong, uid)
            s_weak = _checked_score(fold, ds_key, weak, uid)
            if s_strong > s_weak:
                wins.append(0)
                losses.append(1)
                idxs.append(pos)
            elif s_weak > s_strong:
                wins.append(1)
                losses.append(0)
                idxs.append(pos)
        return (
            torch.tensor(wins, dtype=torch.long),
            torch.tensor(losses, dtype=torch.long),
            emb_t[idxs],
        )

    fold_pairs: list[tuple[str, str]] = []
    val_loss_by_epoch: list[list[float]] = [[] for _ in range(max_epochs)]
    val_pair_acc_by_epoch: list[list[float]] = [[] for _ in range(max_epochs)]
    cached_probs: dict[str, np.ndarray] = {}

    for f_idx, (fold, (tr_e, va_e)) in enumerate(zip(cv_folds, fold_embs)):
        pair_models = _select_routellm_pair(fold, items=fold.train_items, datasets=fold.train_datasets)
        fold_pairs.append(pair_models)

        tr_t = torch.from_numpy(np.asarray(tr_e, dtype=np.float32))
        va_t = torch.from_numpy(np.asarray(va_e, dtype=np.float32))
        w_tr, l_tr, q_tr = _build_pairs(fold, fold.train_items, tr_t)
        w_va, l_va, q_va = _build_pairs(fold, fold.val_items, va_t)

        _seed_everything(seed)
        net = _PairwiseMF(text_dim=int(tr_t.shape[1]), dim=dim).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)

        w_dev, l_dev, q_dev = w_tr.to(device), l_tr.to(device), q_tr.to(device)
        wv_dev, lv_dev, qv_dev = w_va.to(device), l_va.to(device), q_va.to(device)
        va_dev = va_t.to(device)
        s_va_ids = torch.zeros(len(fold.val_items), dtype=torch.long, device=device)
        w_va_ids = torch.ones(len(fold.val_items), dtype=torch.long, device=device)

        probs_mat = np.zeros((max_epochs, len(fold.val_items)), dtype=np.float32)
        n = w_dev.shape[0]
        batch_size = 256

        for ep in range(1, max_epochs + 1):
            net.train()
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                logits = net(w_dev[idx], l_dev[idx], q_dev[idx])
                loss_fn(logits, torch.ones_like(logits)).backward()
                opt.step()

            net.eval()
            with torch.no_grad():
                v_logits = net(wv_dev, lv_dev, qv_dev)
                v_loss = float(loss_fn(v_logits, torch.ones_like(v_logits)).item())
                v_pacc = float((v_logits > 0.0).float().mean().item())
                p_all = torch.sigmoid(net(s_va_ids, w_va_ids, va_dev)).cpu().numpy()

            val_loss_by_epoch[ep - 1].append(v_loss)
            val_pair_acc_by_epoch[ep - 1].append(v_pacc)
            probs_mat[ep - 1] = p_all

        cached_probs[f"routellm_probs_fold{f_idx}"] = probs_mat
        del net, opt, w_dev, l_dev, q_dev, wv_dev, lv_dev, qv_dev, va_dev
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    epoch_rows: list[dict[str, Any]] = []
    for ep in range(1, max_epochs + 1):
        losses = val_loss_by_epoch[ep - 1]
        paccs = val_pair_acc_by_epoch[ep - 1]
        l_m, l_s, _ = _mean_std_ddof1(losses)
        a_m, a_s, _ = _mean_std_ddof1(paccs)
        epoch_rows.append({
            "epoch": ep,
            "mean_val_bce_loss": float(l_m),
            "std_val_bce_loss": float(l_s) if l_s is not None else 0.0,
            "mean_val_pairwise_acc": float(a_m),
            "std_val_pairwise_acc": float(a_s) if a_s is not None else 0.0,
            "per_fold_val_bce_loss": [float(x) for x in losses],
            "per_fold_val_pairwise_acc": [float(x) for x in paccs],
        })

    best_loss_row = min(epoch_rows, key=lambda r: (r["mean_val_bce_loss"], -r["mean_val_pairwise_acc"], r["epoch"]))
    summary = {
        "device_used": str(device),
        "max_epochs": int(max_epochs),
        "dim": int(dim),
        "lr": float(lr),
        "seed": int(seed),
        "fold_pairs": [{"fold": i, "strong": s, "weak": w} for i, (s, w) in enumerate(fold_pairs)],
        "recommended_epoch_min_bce_loss": int(best_loss_row["epoch"]),
        "epochs": epoch_rows,
    }
    cache_payload = {
        "fold_strong_models": np.array([s for s, _ in fold_pairs]),
        "fold_weak_models": np.array([w for _, w in fold_pairs]),
        **cached_probs,
    }
    return summary, cache_payload


def _run_embedllm_textmf_epochs_cv(
    cv_folds: Sequence[SplitData],
    fold_embs: Sequence[tuple[np.ndarray, np.ndarray]],
    val_baselines_by_fold: Sequence[dict[str, Any]],
    max_epochs: int = 60,
    mf_dim: int = 512,
    lr: float = 3e-4,
    rel_noise: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Trains EmbedLLM (TextMF) across 5 folds for epochs 1..max_epochs and records full CV curve."""
    TextMF = _import_text_mf()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = nn.BCEWithLogitsLoss()

    val_acc_by_ep: list[list[float]] = [[] for _ in range(max_epochs)]
    val_cost_by_ep: list[list[float]] = [[] for _ in range(max_epochs)]
    val_loss_by_ep: list[list[float]] = [[] for _ in range(max_epochs)]

    for f_idx, (fold, (tr_e, va_e)) in enumerate(zip(cv_folds, fold_embs)):
        num_models = len(fold.models)
        text_dim = int(tr_e.shape[1])
        noise_std = rel_noise / math.sqrt(text_dim)

        def _make_tensors(items: Sequence[tuple[str, int, str]], offset: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            m_ids, p_ids, ys = [], [], []
            for pos, (ds_key, uid, _) in enumerate(items):
                for m_idx, model in enumerate(fold.models):
                    m_ids.append(m_idx)
                    p_ids.append(pos + offset)
                    ys.append(_checked_score(fold, ds_key, model, uid))
            return (
                torch.tensor(m_ids, dtype=torch.long, device=device),
                torch.tensor(p_ids, dtype=torch.long, device=device),
                torch.tensor(ys, dtype=torch.float32, device=device).clamp_(0.0, 1.0),
            )

        n_train = len(fold.train_items)
        p1_embs = torch.from_numpy(np.vstack([tr_e, va_e])).float()
        _seed_everything(seed)
        net = TextMF(
            question_embeddings=p1_embs,
            model_embedding_dim=mf_dim,
            alpha=noise_std,
            num_models=num_models,
            num_prompts=p1_embs.shape[0],
            text_dim=text_dim,
            num_classes=2,
        ).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)

        tr_m, tr_p, tr_y = _make_tensors(fold.train_items, offset=0)
        va_m, va_p, va_y = _make_tensors(fold.val_items, offset=n_train)
        val_prompt_ids = list(range(n_train, n_train + len(fold.val_items)))
        batch_size = 4096
        n = tr_m.shape[0]

        for ep in range(1, max_epochs + 1):
            net.train()
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                logits = net(tr_m[idx], tr_p[idx], test_mode=False)
                loss_fn(logits[:, 1] - logits[:, 0], tr_y[idx]).backward()
                opt.step()

            net.eval()
            with torch.no_grad():
                v_logits = net(va_m, va_p, test_mode=True)
                v_loss = float(loss_fn(v_logits[:, 1] - v_logits[:, 0], va_y).item())
                p_t = torch.tensor(val_prompt_ids, dtype=torch.long, device=device).repeat_interleave(num_models)
                m_t = torch.arange(num_models, dtype=torch.long, device=device).repeat(len(val_prompt_ids))
                pred_logits = net(m_t, p_t, test_mode=True)
                diff = (pred_logits[:, 1] - pred_logits[:, 0]).view(len(val_prompt_ids), num_models)
                best_ids = torch.argmax(diff, dim=1).cpu().tolist()
            val_ch = [fold.models[int(i)] for i in best_ids]
            v_res = evaluate_model_choices(
                val_ch,
                fold,
                val_baselines_by_fold[f_idx],
                items=fold.val_items,
                datasets=fold.val_datasets,
                require_valid_costs=True,
            )
            val_acc_by_ep[ep - 1].append(float(v_res["acc"]))
            val_cost_by_ep[ep - 1].append(float(v_res["total_cost"]))
            val_loss_by_ep[ep - 1].append(v_loss)

        del net, opt, p1_embs, tr_m, tr_p, tr_y, va_m, va_p, va_y
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    epoch_rows: list[dict[str, Any]] = []
    for ep in range(1, max_epochs + 1):
        accs = val_acc_by_ep[ep - 1]
        costs = val_cost_by_ep[ep - 1]
        losses = val_loss_by_ep[ep - 1]
        a_m, a_s, _ = _mean_std_ddof1(accs)
        l_m, l_s, _ = _mean_std_ddof1(losses)
        c_m, _, _ = _mean_std_ddof1(costs)
        epoch_rows.append({
            "epoch": ep,
            "mean_val_acc": float(a_m),
            "std_val_acc": float(a_s) if a_s is not None else 0.0,
            "mean_val_bce_loss": float(l_m),
            "std_val_bce_loss": float(l_s) if l_s is not None else 0.0,
            "total_val_cost": float(sum(costs)),
            "mean_val_fold_cost": float(c_m),
            "per_fold_val_acc": [float(x) for x in accs],
            "per_fold_val_bce_loss": [float(x) for x in losses],
        })

    best_acc_row = max(epoch_rows, key=lambda r: (r["mean_val_acc"], -r["mean_val_bce_loss"], -r["epoch"]))
    best_loss_row = min(epoch_rows, key=lambda r: (r["mean_val_bce_loss"], -r["mean_val_acc"], r["epoch"]))
    return {
        "device_used": str(device),
        "max_epochs": int(max_epochs),
        "mf_dim": int(mf_dim),
        "lr": float(lr),
        "rel_noise": float(rel_noise),
        "seed": int(seed),
        "recommended_epoch_max_val_acc": int(best_acc_row["epoch"]),
        "recommended_epoch_min_bce_loss": int(best_loss_row["epoch"]),
        "epochs": epoch_rows,
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def run_stage1(
    pool: str = "flagship",
    split_seed: int = 42,
    cv_seed: int = 42,
    model_seed: int = 42,
    num_centroids: int = 32,
    max_epochs: int = 60,
    embed_model: str = DEFAULT_EMBED_MODEL,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Stage 1: Shared 80/20 split + 5-fold Dev CV sweeps (Centroid/Avengers) + 60-epoch neural curves (stops before tau sweep)."""
    if pool != "flagship":
        raise ValueError("Stage 1 cost-aware CV requires Flagship valid per-query costs.")
    target_out = DEFAULT_OUT_DIR if out_dir is None else Path(out_dir)
    target_out.mkdir(parents=True, exist_ok=True)

    observations, candidate_models, load_meta = load_pool_observations(pool)
    audit = audit_pool_coverage(observations, candidate_models, pool=pool, load_meta=load_meta)
    cohort_obs, cohort_models, cohort_report = select_complete_coverage_observations(
        observations,
        candidate_models,
        mode="cost",
        duplicate_policy="exclude_all",
    )
    dup_summary = dict(audit.get("duplicate_summary", {}))
    del audit

    emb_by_prompt = load_or_build_pool_embeddings(pool, cohort_obs, embed_model, target_out)
    setup = build_dev_test_and_cv_splits(
        cohort_obs,
        cohort_models,
        pool=pool,
        split_seed=split_seed,
        cv_seed=cv_seed,
        outer_ratio=0.8,
        n_folds=5,
        require_valid_costs=True,
        cohort_report=cohort_report,
        duplicate_summary=dup_summary,
    )

    fold_embs = [
        (_embs_for_items(fold.train_items, emb_by_prompt), _embs_for_items(fold.val_items, emb_by_prompt))
        for fold in setup.cv_folds
    ]
    val_baselines_by_fold = [
        compute_baselines(
            fold,
            items=fold.val_items,
            datasets=fold.val_datasets,
            require_valid_costs=True,
        )
        for fold in setup.cv_folds
    ]

    # Single-model & oracle baselines across the 5 Dev CV validation folds.
    single_model_summary: dict[str, Any] = {}
    for m in setup.models:
        f_accs = [
            float(np.mean([vb["model_acc_by_ds"][m][ds] for ds in setup.cv_folds[i].val_datasets]))
            for i, vb in enumerate(val_baselines_by_fold)
        ]
        f_costs = [float(vb["model_total_cost"][m]) for vb in val_baselines_by_fold]
        a_m, a_s, _ = _mean_std_ddof1(f_accs)
        single_model_summary[m] = {
            "mean_val_acc": float(a_m),
            "std_val_acc": float(a_s) if a_s is not None else 0.0,
            "total_val_cost": float(sum(f_costs)),
            "mean_val_fold_cost": float(np.mean(f_costs)),
        }

    best_single_accs = [float(vb["best_single_avg"]) for vb in val_baselines_by_fold]
    best_single_costs = [float(vb["best_single_total_cost"]) for vb in val_baselines_by_fold]
    oracle_accs = [float(vb["oracle_avg"]) for vb in val_baselines_by_fold]
    ds_oracle_accs = [float(vb["dataset_oracle_avg"]) for vb in val_baselines_by_fold]
    random_accs = [float(vb["random_avg"]) for vb in val_baselines_by_fold]

    cv_baselines_summary = {
        "best_single_models_by_fold": [vb["best_single_model"] for vb in val_baselines_by_fold],
        "mean_val_best_single_acc": float(np.mean(best_single_accs)),
        "std_val_best_single_acc": float(np.std(best_single_accs, ddof=1)),
        "total_val_best_single_cost": float(sum(best_single_costs)),
        "mean_val_best_single_fold_cost": float(np.mean(best_single_costs)),
        "mean_val_oracle_acc": float(np.mean(oracle_accs)),
        "mean_val_dataset_oracle_acc": float(np.mean(ds_oracle_accs)),
        "mean_val_random_acc": float(np.mean(random_accs)),
        "candidate_models": single_model_summary,
    }

    centroid_rows = _run_centroid_cv(
        setup.cv_folds, fold_embs, val_baselines_by_fold, DENSE_LAMBDAS, num_centroids, model_seed
    )
    avengers_out = _run_avengers_cv(
        setup.cv_folds, fold_embs, val_baselines_by_fold, DENSE_WEIGHTS, num_centroids, model_seed
    )
    knn_row = _run_embedllm_knn_cv(setup.cv_folds, fold_embs, val_baselines_by_fold, n_neighbors=131)
    routellm_summary, neural_cache = _run_routellm_epochs_cv(
        setup.cv_folds, fold_embs, max_epochs=max_epochs, seed=model_seed
    )
    textmf_summary = _run_embedllm_textmf_epochs_cv(
        setup.cv_folds, fold_embs, val_baselines_by_fold, max_epochs=max_epochs, seed=model_seed
    )

    manifest_path = target_out / f"split_manifest_{pool}.json"
    cache_path = target_out / f"stage1_neural_cache_{pool}.npz"
    json_path = target_out / f"stage1_dev_cv_{pool}.json"

    manifest_path.write_text(json.dumps(setup.split_manifest, indent=2), encoding="utf-8")
    np.savez_compressed(cache_path, **neural_cache)

    payload = {
        "stage": "stage1_dev_5fold_cv_pre_epoch_lock",
        "pool": pool,
        "embed_model": embed_model,
        "num_centroids": int(num_centroids),
        "split_seed": int(split_seed),
        "cv_seed": int(cv_seed),
        "model_seed": int(model_seed),
        "test_set_touched": False,
        "routellm_tau_sweep_executed": False,
        "artifacts": {
            "split_manifest": str(manifest_path),
            "neural_cache": str(cache_path),
            "stage1_json": str(json_path),
        },
        "cohort_summary": setup.cohort_report,
        "duplicate_summary": setup.duplicate_summary,
        "split_summary": {
            "n_total_prompts": setup.split_manifest["n_total_prompts"],
            "n_dev_prompts": setup.split_manifest["n_dev_prompts"],
            "n_test_prompts_untouched": setup.split_manifest["n_test_prompts"],
            "dataset_dev_test_counts": setup.split_manifest["dataset_dev_test_counts"],
            "cv_folds": setup.split_manifest["cv_folds"],
        },
        "cv_baselines": cv_baselines_summary,
        "sweeps_5fold_dev_cv": {
            "CentroidRouter": {
                "hyperparameter": "lambda",
                "n_values": len(centroid_rows),
                "rows": centroid_rows,
            },
            "AvengersPro": {
                "hyperparameter": "w_perf",
                "n_values": len(avengers_out["AvengersPro"]),
                "rows": avengers_out["AvengersPro"],
            },
            "AvengersPro (norm)": {
                "hyperparameter": "w_perf",
                "n_values": len(avengers_out["AvengersPro (norm)"]),
                "rows": avengers_out["AvengersPro (norm)"],
            },
        },
        "fixed_baselines_5fold_dev_cv": {
            "Avengers (top_k=3)": avengers_out["Avengers (top_k=3)"],
            "EmbedLLM (kNN-131)": knn_row,
        },
        "neural_epochs_5fold_dev_cv": {
            "RouteLLM (MF)": routellm_summary,
            "EmbedLLM (TextMF)": textmf_summary,
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    sweep_cols = [
        "param",
        "mean_val_acc",
        "std_val_acc",
        "mean_val_sample_acc",
        "total_val_cost",
        "mean_val_fold_cost",
        "mean_val_cost_save",
        "pooled_val_cost_save",
        "mean_val_gain_b",
    ]
    _write_csv(target_out / f"stage1_cv_centroid_{pool}.csv", centroid_rows, sweep_cols)
    traffic_rows = [
        {
            "lambda": r["param"],
            "n_total": sum(r["chosen_counts"].values()),
            **{m: r["chosen_counts"].get(m, 0) for m in setup.models},
        }
        for r in centroid_rows
    ]
    _write_csv(target_out / f"stage1_centroid_lambda_traffic_{pool}.csv", traffic_rows, ["lambda", "n_total", *setup.models])
    _write_csv(target_out / f"stage1_cv_avengerspro_{pool}.csv", avengers_out["AvengersPro"], sweep_cols)
    _write_csv(target_out / f"stage1_cv_avengerspro_norm_{pool}.csv", avengers_out["AvengersPro (norm)"], sweep_cols)
    _write_csv(
        target_out / f"stage1_cv_routellm_epochs_{pool}.csv",
        routellm_summary["epochs"],
        ["epoch", "mean_val_bce_loss", "std_val_bce_loss", "mean_val_pairwise_acc", "std_val_pairwise_acc"],
    )
    _write_csv(
        target_out / f"stage1_cv_embedllm_textmf_epochs_{pool}.csv",
        textmf_summary["epochs"],
        ["epoch", "mean_val_acc", "std_val_acc", "mean_val_bce_loss", "std_val_bce_loss", "total_val_cost", "mean_val_fold_cost"],
    )
    return payload


def run_stage2_routellm_tau(
    routellm_epoch: int,
    pool: str = "flagship",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Stage 2: Sweeps 51 RouteLLM tau thresholds across the 5 CV folds using cached Stage 1 probs at approved epoch."""
    target_out = DEFAULT_OUT_DIR if out_dir is None else Path(out_dir)
    manifest_path = target_out / f"split_manifest_{pool}.json"
    cache_path = target_out / f"stage1_neural_cache_{pool}.npz"
    stage1_path = target_out / f"stage1_dev_cv_{pool}.json"
    if not (manifest_path.exists() and cache_path.exists() and stage1_path.exists()):
        raise FileNotFoundError("Stage 1 outputs missing; run Stage 1 before Stage 2.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stage1 = json.loads(stage1_path.read_text(encoding="utf-8"))
    max_epochs = int(stage1["neural_epochs_5fold_dev_cv"]["RouteLLM (MF)"]["max_epochs"])
    if not 1 <= routellm_epoch <= max_epochs:
        raise ValueError(f"routellm_epoch must be in [1, {max_epochs}], got {routellm_epoch}")

    observations, candidate_models, _ = load_pool_observations(pool)
    cohort_obs, cohort_models, _ = select_complete_coverage_observations(
        observations,
        candidate_models,
        mode="cost",
        duplicate_policy="exclude_all",
    )
    setup = build_dev_test_and_cv_splits(
        cohort_obs,
        cohort_models,
        pool=pool,
        split_seed=int(manifest["split_seed"]),
        cv_seed=int(manifest["cv_seed"]),
        outer_ratio=float(manifest["outer_ratio"]),
        n_folds=int(manifest["n_folds"]),
        require_valid_costs=True,
    )

    val_baselines_by_fold = [
        compute_baselines(fold, items=fold.val_items, datasets=fold.val_datasets, require_valid_costs=True)
        for fold in setup.cv_folds
    ]

    per_fold_evals: list[dict[float, dict[str, Any]]] = []
    with np.load(cache_path, allow_pickle=False) as cache:
        strong_models = [str(x) for x in cache["fold_strong_models"]]
        weak_models = [str(x) for x in cache["fold_weak_models"]]
        for f_idx, fold in enumerate(setup.cv_folds):
            probs = cache[f"routellm_probs_fold{f_idx}"][routellm_epoch - 1]
            strong, weak = strong_models[f_idx], weak_models[f_idx]
            f_map: dict[float, dict[str, Any]] = {}
            for thr in DENSE_THRESHOLDS:
                thr_f = float(thr)
                ch = [strong if float(p) >= thr_f else weak for p in probs]
                f_map[thr_f] = evaluate_model_choices(
                    ch,
                    fold,
                    val_baselines_by_fold[f_idx],
                    items=fold.val_items,
                    datasets=fold.val_datasets,
                    require_valid_costs=True,
                )
            per_fold_evals.append(f_map)

    tau_rows = _summarize_cv_sweep(DENSE_THRESHOLDS, per_fold_evals, val_baselines_by_fold)
    out_json = target_out / f"stage2_routellm_tau_cv_{pool}.json"
    out_csv = target_out / f"stage2_cv_routellm_tau_{pool}.csv"
    payload = {
        "stage": "stage2_routellm_51tau_5fold_dev_cv",
        "pool": pool,
        "approved_routellm_epoch": int(routellm_epoch),
        "n_values": len(tau_rows),
        "test_set_touched": False,
        "fold_pairs": [{"fold": i, "strong": s, "weak": w} for i, (s, w) in enumerate(zip(strong_models, weak_models))],
        "rows": tau_rows,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_csv(
        out_csv,
        tau_rows,
        [
            "param",
            "mean_val_acc",
            "std_val_acc",
            "mean_val_sample_acc",
            "total_val_cost",
            "mean_val_fold_cost",
            "mean_val_cost_save",
            "pooled_val_cost_save",
            "mean_val_gain_b",
        ],
    )
    return payload


def _compact_test_entry(res: dict[str, Any], param: Any) -> dict[str, Any]:
    return {
        "param": param,
        "acc": float(res["acc"]),
        "sample_acc": float(res["sample_acc"]),
        "total_cost": float(res["total_cost"]),
        "avg_cost": float(res["cost"]),
        "gain_r": float(res["gain_r"]),
        "gain_b": float(res["gain_b"]),
        "gap_o": float(res["gap_o"]),
        "cost_save": float(res["cost_save"]),
        "acc_by_ds": {k: float(v) for k, v in res["acc_by_ds"].items()},
        "chosen_counts": dict(res["chosen_counts"]),
    }


def evaluate_dev_to_test_all_routers(
    split: SplitData,
    dev_embs: np.ndarray,
    test_embs: np.ndarray,
    *,
    centroid_lam_acc: float = 0.0021209508879201904,
    centroid_lam_save: float = 0.07543120063354615,
    avengers_norm_w_acc: float = 0.94,
    avengers_norm_w_save: float = 0.58,
    avengers_w_acc: float = 0.94,
    avengers_w_save: float = 0.58,
    routellm_epoch: int = 38,
    routellm_tau_acc: float = 0.46,
    routellm_tau_save: float = 0.68,
    embedllm_epoch: int = 7,
    knn_neighbors: int = 131,
    num_centroids: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Trains each router once on the full 80% Dev split and evaluates once on the untouched 20% Test split."""
    if not split.train_items or not split.test_items:
        raise ValueError("Stage 3 requires non-empty Dev (train_items) and Test (test_items) splits.")

    dev_baselines = compute_baselines(
        split, items=split.train_items, datasets=split.train_datasets, require_valid_costs=True
    )
    raw_test_baselines = compute_baselines(
        split, items=split.test_items, datasets=split.datasets, require_valid_costs=True
    )
    dev_best_single = str(dev_baselines["best_single_model"])
    test_baselines = build_val_referenced_test_baselines(
        raw_test_baselines, val_best_single_model=dev_best_single, eval_datasets=split.datasets
    )

    def _eval_test(ch: Sequence[str], param: Any) -> dict[str, Any]:
        res = evaluate_model_choices(
            ch,
            split,
            test_baselines,
            items=split.test_items,
            datasets=split.datasets,
            require_valid_costs=True,
        )
        return _compact_test_entry(res, param)

    routers_out: dict[str, dict[str, Any]] = {}

    # 1. CentroidRouter
    c_router = CentroidRouter(num_centroids=num_centroids, cost_norm="global", seed=seed).fit(
        split, dev_embs, items=split.train_items, require_valid_costs=True
    )
    te_clusters = c_router.predict_clusters(test_embs)
    routers_out["CentroidRouter"] = {
        "op_acc": _eval_test(
            c_router.route_from_clusters(te_clusters, lam=centroid_lam_acc),
            param=float(centroid_lam_acc),
        ),
        "op_save": _eval_test(
            c_router.route_from_clusters(te_clusters, lam=centroid_lam_save),
            param=float(centroid_lam_save),
        ),
    }

    # 2. Avengers family (AvengersPro norm, AvengersPro raw, Avengers top_k=3)
    c_raw, acc_dev, cost_dev, has_dev = _fit_avengers_stats(
        split, dev_embs, num_centroids, seed, items=split.train_items, require_valid_costs=True
    )
    c_norm = c_raw / np.clip(np.linalg.norm(c_raw, axis=1, keepdims=True), 1e-12, None)
    norm_acc = _avengers_norm_acc(acc_dev)
    cost_score = _avengers_cost_score(cost_dev)

    routers_out["AvengersPro (norm)"] = {
        "op_acc": _eval_test(
            _route_avengers_top_k(
                test_embs,
                c_norm,
                avengers_norm_w_acc * norm_acc + (1.0 - avengers_norm_w_acc) * cost_score,
                has_dev,
                split.models,
                top_k=3,
                beta=9.0,
            ),
            param=float(avengers_norm_w_acc),
        ),
        "op_save": _eval_test(
            _route_avengers_top_k(
                test_embs,
                c_norm,
                avengers_norm_w_save * norm_acc + (1.0 - avengers_norm_w_save) * cost_score,
                has_dev,
                split.models,
                top_k=3,
                beta=9.0,
            ),
            param=float(avengers_norm_w_save),
        ),
    }
    routers_out["AvengersPro"] = {
        "op_acc": _eval_test(
            _route_avengers_top_k(
                test_embs,
                c_raw,
                avengers_w_acc * norm_acc + (1.0 - avengers_w_acc) * cost_score,
                has_dev,
                split.models,
                top_k=3,
                beta=9.0,
            ),
            param=float(avengers_w_acc),
        ),
        "op_save": _eval_test(
            _route_avengers_top_k(
                test_embs,
                c_raw,
                avengers_w_save * norm_acc + (1.0 - avengers_w_save) * cost_score,
                has_dev,
                split.models,
                top_k=3,
                beta=9.0,
            ),
            param=float(avengers_w_save),
        ),
    }
    routers_out["Avengers (top_k=3)"] = {
        "op_acc": _eval_test(
            _route_avengers_top_k(test_embs, c_raw, acc_dev, has_dev, split.models, top_k=3, beta=9.0),
            param="top_k=3",
        ),
        "op_save": None,
    }

    # 3. RouteLLM (MF) trained on full 80% Dev for routellm_epoch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    strong, weak = _select_routellm_pair(split, items=split.train_items, datasets=split.train_datasets)
    dev_t = torch.from_numpy(np.asarray(dev_embs, dtype=np.float32))
    test_t = torch.from_numpy(np.asarray(test_embs, dtype=np.float32))
    wins, losses, idxs = [], [], []
    for pos, (ds_key, uid, _) in enumerate(split.train_items):
        s_s = _checked_score(split, ds_key, strong, uid)
        s_w = _checked_score(split, ds_key, weak, uid)
        if s_s > s_w:
            wins.append(0)
            losses.append(1)
            idxs.append(pos)
        elif s_w > s_s:
            wins.append(1)
            losses.append(0)
            idxs.append(pos)

    if not wins:
        te_probs = np.ones(len(split.test_items), dtype=np.float32)
    else:
        _seed_everything(seed)
        rl_net = _PairwiseMF(text_dim=int(dev_t.shape[1]), dim=128).to(device)
        rl_opt = torch.optim.Adam(rl_net.parameters(), lr=3e-4, weight_decay=1e-5)
        rl_loss = nn.BCEWithLogitsLoss()
        w_dev = torch.tensor(wins, dtype=torch.long, device=device)
        l_dev = torch.tensor(losses, dtype=torch.long, device=device)
        q_dev = dev_t[idxs].to(device)
        n_pairs = w_dev.shape[0]
        for _ in range(routellm_epoch):
            rl_net.train()
            perm = torch.randperm(n_pairs, device=device)
            for start in range(0, n_pairs, 256):
                idx = perm[start : start + 256]
                rl_opt.zero_grad()
                logits = rl_net(w_dev[idx], l_dev[idx], q_dev[idx])
                rl_loss(logits, torch.ones_like(logits)).backward()
                rl_opt.step()
        rl_net.eval()
        with torch.no_grad():
            s_ids = torch.zeros(len(split.test_items), dtype=torch.long, device=device)
            w_ids = torch.ones(len(split.test_items), dtype=torch.long, device=device)
            te_probs = torch.sigmoid(rl_net(s_ids, w_ids, test_t.to(device))).cpu().numpy()
        del rl_net, rl_opt, w_dev, l_dev, q_dev
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rl_acc_entry = _eval_test(
        [strong if float(p) >= routellm_tau_acc else weak for p in te_probs],
        param=float(routellm_tau_acc),
    )
    rl_acc_entry["epoch"] = int(routellm_epoch)
    rl_acc_entry["pair"] = [strong, weak]
    rl_save_entry = _eval_test(
        [strong if float(p) >= routellm_tau_save else weak for p in te_probs],
        param=float(routellm_tau_save),
    )
    rl_save_entry["epoch"] = int(routellm_epoch)
    rl_save_entry["pair"] = [strong, weak]
    routers_out["RouteLLM (MF)"] = {"op_acc": rl_acc_entry, "op_save": rl_save_entry}

    # 4. EmbedLLM (TextMF) trained on full 80% Dev for embedllm_epoch (accuracy-only)
    TextMF = _import_text_mf()
    num_models = len(split.models)
    text_dim = int(dev_embs.shape[1])
    noise_std = 0.05 / math.sqrt(text_dim)
    n_dev = len(split.train_items)
    all_embs = torch.from_numpy(np.vstack([dev_embs, test_embs])).float()
    _seed_everything(seed)
    tm_net = TextMF(
        question_embeddings=all_embs,
        model_embedding_dim=512,
        alpha=noise_std,
        num_models=num_models,
        num_prompts=all_embs.shape[0],
        text_dim=text_dim,
        num_classes=2,
    ).to(device)
    tm_opt = torch.optim.Adam(tm_net.parameters(), lr=3e-4, weight_decay=1e-5)
    tm_loss = nn.BCEWithLogitsLoss()

    m_ids, p_ids, ys = [], [], []
    for pos, (ds_key, uid, _) in enumerate(split.train_items):
        for m_idx, model in enumerate(split.models):
            m_ids.append(m_idx)
            p_ids.append(pos)
            ys.append(_checked_score(split, ds_key, model, uid))
    m_t = torch.tensor(m_ids, dtype=torch.long, device=device)
    p_t = torch.tensor(p_ids, dtype=torch.long, device=device)
    y_t = torch.tensor(ys, dtype=torch.float32, device=device).clamp_(0.0, 1.0)
    n_obs = m_t.shape[0]
    for _ in range(embedllm_epoch):
        tm_net.train()
        perm = torch.randperm(n_obs, device=device)
        for start in range(0, n_obs, 4096):
            idx = perm[start : start + 4096]
            tm_opt.zero_grad()
            logits = tm_net(m_t[idx], p_t[idx], test_mode=False)
            tm_loss(logits[:, 1] - logits[:, 0], y_t[idx]).backward()
            tm_opt.step()

    tm_net.eval()
    test_prompt_ids = list(range(n_dev, n_dev + len(split.test_items)))
    with torch.no_grad():
        tp_t = torch.tensor(test_prompt_ids, dtype=torch.long, device=device).repeat_interleave(num_models)
        tm_m = torch.arange(num_models, dtype=torch.long, device=device).repeat(len(test_prompt_ids))
        t_logits = tm_net(tm_m, tp_t, test_mode=True)
        diff = (t_logits[:, 1] - t_logits[:, 0]).view(len(test_prompt_ids), num_models)
        best_ids = torch.argmax(diff, dim=1).cpu().tolist()
    routers_out["EmbedLLM (TextMF)"] = {
        "op_acc": _eval_test([split.models[int(i)] for i in best_ids], param=f"ep={embedllm_epoch}"),
        "op_save": None,
    }
    del tm_net, tm_opt, all_embs, m_t, p_t, y_t
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. EmbedLLM (kNN-131) fitted on full 80% Dev (accuracy-only)
    k_used = min(knn_neighbors, len(split.train_items))
    score_mat = np.array(
        [[_checked_score(split, ds, m, uid) for m in split.models] for ds, uid, _ in split.train_items],
        dtype=np.float32,
    )
    sims = np.asarray(test_embs, dtype=np.float32) @ np.asarray(dev_embs, dtype=np.float32).T
    top_k_idx = np.argpartition(sims, -k_used, axis=1)[:, -k_used:]
    pred_scores = score_mat[top_k_idx].mean(axis=1)
    knn_ch = [split.models[int(i)] for i in np.argmax(pred_scores, axis=1)]
    routers_out["EmbedLLM (kNN-131)"] = {
        "op_acc": _eval_test(knn_ch, param=f"k={k_used}"),
        "op_save": None,
    }

    candidate_models_test = {
        m: {
            "test_acc": float(np.mean([raw_test_baselines["model_acc_by_ds"][m][ds] for ds in split.datasets])),
            "test_total_cost": float(raw_test_baselines["model_total_cost"][m]),
            "test_acc_by_ds": {ds: float(raw_test_baselines["model_acc_by_ds"][m][ds]) for ds in split.datasets},
        }
        for m in split.models
    }

    return {
        "device_used": str(device),
        "dev_baselines": {
            "n_dev_prompts": len(split.train_items),
            "dev_best_single_model": dev_best_single,
            "dev_best_single_acc": float(dev_baselines["best_single_avg"]),
            "dev_best_single_cost": float(dev_baselines["best_single_total_cost"]),
        },
        "test_baselines": {
            "n_test_prompts": len(split.test_items),
            "dev_best_single_model": dev_best_single,
            "dev_best_single_test_acc": float(test_baselines["best_single_avg"]),
            "dev_best_single_test_cost": float(test_baselines["best_single_total_cost"]),
            "test_oracle_single_model": str(test_baselines["test_oracle_best_single_model"]),
            "test_oracle_single_acc": float(test_baselines["test_oracle_best_single_avg"]),
            "test_oracle_single_cost": float(test_baselines["test_oracle_best_single_total_cost"]),
            "test_random_acc": float(test_baselines["random_avg"]),
            "test_dataset_oracle_acc": float(test_baselines["dataset_oracle_avg"]),
            "test_instance_oracle_acc": float(test_baselines["oracle_avg"]),
            "candidate_models": candidate_models_test,
        },
        "routers": routers_out,
    }


def run_stage3_final_test(
    *,
    pool: str = "flagship",
    centroid_lam_acc: float = 0.0021209508879201904,
    centroid_lam_save: float = 0.07543120063354615,
    avengers_norm_w_acc: float = 0.94,
    avengers_norm_w_save: float = 0.58,
    avengers_w_acc: float = 0.94,
    avengers_w_save: float = 0.58,
    routellm_epoch: int = 38,
    routellm_tau_acc: float = 0.46,
    routellm_tau_save: float = 0.68,
    embedllm_epoch: int = 7,
    knn_neighbors: int = 131,
    num_centroids: int = 32,
    model_seed: int = 42,
    embed_model: str = DEFAULT_EMBED_MODEL,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Stage 3: Trains final models on full locked 80% Dev split and evaluates once on untouched 20% Test split."""
    target_out = DEFAULT_OUT_DIR if out_dir is None else Path(out_dir)
    manifest_path = target_out / f"split_manifest_{pool}.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing locked split manifest at {manifest_path}; run Stage 1 first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    observations, candidate_models, load_meta = load_pool_observations(pool)
    audit = audit_pool_coverage(observations, candidate_models, pool=pool, load_meta=load_meta)
    del audit
    cohort_obs, cohort_models, cohort_report = select_complete_coverage_observations(
        observations,
        candidate_models,
        mode="cost",
        duplicate_policy="exclude_all",
    )
    emb_by_prompt = load_or_build_pool_embeddings(pool, cohort_obs, embed_model, target_out)
    setup = build_dev_test_and_cv_splits(
        cohort_obs,
        cohort_models,
        pool=pool,
        split_seed=int(manifest["split_seed"]),
        cv_seed=int(manifest["cv_seed"]),
        outer_ratio=float(manifest["outer_ratio"]),
        n_folds=int(manifest["n_folds"]),
        require_valid_costs=True,
        cohort_report=cohort_report,
    )

    actual_test_keys = [[ds, q] for ds, _, q in setup.dev_test_split.test_items]
    if actual_test_keys != manifest["test_prompt_keys"]:
        raise RuntimeError("Reconstructed test split does not match locked split_manifest.")

    dev_embs = _embs_for_items(setup.dev_test_split.train_items, emb_by_prompt)
    test_embs = _embs_for_items(setup.dev_test_split.test_items, emb_by_prompt)

    eval_out = evaluate_dev_to_test_all_routers(
        setup.dev_test_split,
        dev_embs,
        test_embs,
        centroid_lam_acc=centroid_lam_acc,
        centroid_lam_save=centroid_lam_save,
        avengers_norm_w_acc=avengers_norm_w_acc,
        avengers_norm_w_save=avengers_norm_w_save,
        avengers_w_acc=avengers_w_acc,
        avengers_w_save=avengers_w_save,
        routellm_epoch=routellm_epoch,
        routellm_tau_acc=routellm_tau_acc,
        routellm_tau_save=routellm_tau_save,
        embedllm_epoch=embedllm_epoch,
        knn_neighbors=knn_neighbors,
        num_centroids=num_centroids,
        seed=model_seed,
    )

    payload = {
        "stage": "stage3_final_80dev_train_20test_eval",
        "pool": pool,
        "embed_model": embed_model,
        "num_centroids": int(num_centroids),
        "split_seed": int(manifest["split_seed"]),
        "cv_seed": int(manifest["cv_seed"]),
        "model_seed": int(model_seed),
        "test_set_evaluated_once": True,
        "selected_hyperparameters": {
            "CentroidRouter": {"op_acc": centroid_lam_acc, "op_save": centroid_lam_save},
            "AvengersPro (norm)": {"op_acc": avengers_norm_w_acc, "op_save": avengers_norm_w_save},
            "AvengersPro": {"op_acc": avengers_w_acc, "op_save": avengers_w_save},
            "RouteLLM (MF)": {"epoch": routellm_epoch, "op_acc": routellm_tau_acc, "op_save": routellm_tau_save},
            "EmbedLLM (TextMF)": {"epoch": embedllm_epoch},
            "EmbedLLM (kNN-131)": {"k": knn_neighbors},
            "Avengers (top_k=3)": {"top_k": 3, "beta": 9.0},
        },
        **eval_out,
    }

    out_json = target_out / f"stage3_final_test_{pool}.json"
    out_csv = target_out / f"stage3_final_test_{pool}.csv"
    out_ds_csv = target_out / f"stage3_test_per_dataset_{pool}.csv"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary_rows: list[dict[str, Any]] = []
    for router_name, modes in eval_out["routers"].items():
        for mode_name in ("op_acc", "op_save"):
            entry = modes.get(mode_name)
            if entry is None:
                continue
            summary_rows.append({
                "router": router_name,
                "mode": mode_name,
                "param": entry["param"],
                "test_acc": entry["acc"],
                "test_sample_acc": entry["sample_acc"],
                "test_total_cost": entry["total_cost"],
                "test_avg_cost": entry["avg_cost"],
                "gain_b": entry["gain_b"],
                "cost_save": entry["cost_save"],
                "gain_r": entry["gain_r"],
                "gap_o": entry["gap_o"],
            })
    _write_csv(
        out_csv,
        summary_rows,
        [
            "router",
            "mode",
            "param",
            "test_acc",
            "test_sample_acc",
            "test_total_cost",
            "test_avg_cost",
            "gain_b",
            "cost_save",
            "gain_r",
            "gap_o",
        ],
    )

    datasets = setup.dev_test_split.datasets
    ds_rows: list[dict[str, Any]] = []
    for router_name, modes in eval_out["routers"].items():
        for mode_name in ("op_acc", "op_save"):
            entry = modes.get(mode_name)
            if entry is None:
                continue
            ds_row: dict[str, Any] = {"router": router_name, "mode": mode_name, "param": entry["param"]}
            for ds in datasets:
                ds_row[ds] = entry["acc_by_ds"][ds]
            ds_rows.append(ds_row)
    _write_csv(out_ds_csv, ds_rows, ["router", "mode", "param", *datasets])
    return payload


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Shared 80/20 + 5-fold Dev CV reproducible benchmark runner.")
    p.add_argument("--stage", type=int, choices=(1, 2, 3), required=True, help="1: Dev 5-fold CV; 2: RouteLLM 51-tau CV sweep; 3: Final 80-20 Dev train -> Test eval.")
    p.add_argument("--pool", default="flagship")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--cv-seed", type=int, default=42)
    p.add_argument("--model-seed", type=int, default=42)
    p.add_argument("--num-centroids", type=int, default=32)
    p.add_argument("--max-epochs", type=int, default=60)
    p.add_argument("--routellm-epoch", type=int, default=None, help="Approved RouteLLM epoch for stages 2 and 3.")
    p.add_argument("--centroid-lam-acc", type=float, default=0.0021209508879201904)
    p.add_argument("--centroid-lam-save", type=float, default=0.07543120063354615)
    p.add_argument("--avengers-norm-w-acc", type=float, default=0.94)
    p.add_argument("--avengers-norm-w-save", type=float, default=0.58)
    p.add_argument("--avengers-w-acc", type=float, default=0.94)
    p.add_argument("--avengers-w-save", type=float, default=0.58)
    p.add_argument("--routellm-tau-acc", type=float, default=0.46)
    p.add_argument("--routellm-tau-save", type=float, default=0.68)
    p.add_argument("--embedllm-epoch", type=int, default=7)
    p.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    p.add_argument("--out-dir", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.stage == 1:
        res = run_stage1(
            pool=args.pool,
            split_seed=args.split_seed,
            cv_seed=args.cv_seed,
            model_seed=args.model_seed,
            num_centroids=args.num_centroids,
            max_epochs=args.max_epochs,
            embed_model=args.embed_model,
            out_dir=args.out_dir,
        )
        print(
            f"[Stage 1 complete] dev={res['split_summary']['n_dev_prompts']} "
            f"test_untouched={res['split_summary']['n_test_prompts_untouched']} "
            f"recommended_routellm_epoch={res['neural_epochs_5fold_dev_cv']['RouteLLM (MF)']['recommended_epoch_min_bce_loss']} "
            f"recommended_embedllm_epoch={res['neural_epochs_5fold_dev_cv']['EmbedLLM (TextMF)']['recommended_epoch_max_val_acc']}"
        )
    elif args.stage == 2:
        if args.routellm_epoch is None:
            raise SystemExit("--routellm-epoch is required for --stage 2.")
        res = run_stage2_routellm_tau(
            routellm_epoch=args.routellm_epoch,
            pool=args.pool,
            out_dir=args.out_dir,
        )
        print(f"[Stage 2 complete] epoch={res['approved_routellm_epoch']} thresholds={res['n_values']}")
    elif args.stage == 3:
        rl_epoch = 38 if args.routellm_epoch is None else args.routellm_epoch
        res = run_stage3_final_test(
            pool=args.pool,
            centroid_lam_acc=args.centroid_lam_acc,
            centroid_lam_save=args.centroid_lam_save,
            avengers_norm_w_acc=args.avengers_norm_w_acc,
            avengers_norm_w_save=args.avengers_norm_w_save,
            avengers_w_acc=args.avengers_w_acc,
            avengers_w_save=args.avengers_w_save,
            routellm_epoch=rl_epoch,
            routellm_tau_acc=args.routellm_tau_acc,
            routellm_tau_save=args.routellm_tau_save,
            embedllm_epoch=args.embedllm_epoch,
            num_centroids=args.num_centroids,
            model_seed=args.model_seed,
            embed_model=args.embed_model,
            out_dir=args.out_dir,
        )
        print(
            f"[Stage 3 complete] n_test={res['test_baselines']['n_test_prompts']} "
            f"dev_best_single={res['test_baselines']['dev_best_single_model']} "
            f"({res['test_baselines']['dev_best_single_test_acc']:.4%}, "
            f"${res['test_baselines']['dev_best_single_test_cost']:.2f})"
        )


if __name__ == "__main__":
    main()
