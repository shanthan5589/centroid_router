from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np

from .data_loader import QueryItem, SplitData


def _checked_score(split: SplitData, ds_key: str, model: str, uid: int) -> float:
    if split.score_valid and not split.score_valid[ds_key][model].get(uid, False):
        raise ValueError(f"Missing/invalid score accessed for ({ds_key}, {model}, uid={uid}).")
    val = float(split.scores[ds_key][model][uid])
    if not math.isfinite(val):
        raise ValueError(f"Non-finite score for ({ds_key}, {model}, uid={uid}): {val}.")
    return val


def _checked_cost(split: SplitData, ds_key: str, model: str, uid: int) -> float:
    if split.cost_valid and not split.cost_valid[ds_key][model].get(uid, False):
        raise ValueError(f"Missing/invalid cost accessed for ({ds_key}, {model}, uid={uid}).")
    val = float(split.costs[ds_key][model][uid])
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Invalid cost for ({ds_key}, {model}, uid={uid}): {val}.")
    return val


def compute_baselines(
    split: SplitData,
    items: Sequence[QueryItem] | None = None,
    datasets: Sequence[str] | None = None,
    require_valid_costs: bool = True,
) -> dict[str, Any]:
    """Computes Random, Best Single, Dataset Oracle, and Instance Oracle baselines."""
    eval_items = split.test_items if items is None else items
    eval_datasets = (
        sorted({ds for ds, _, _ in eval_items})
        if datasets is None
        else [ds for ds in datasets if any(d == ds for d, _, _ in eval_items)]
    )
    if not eval_datasets:
        raise ValueError("Cannot compute baselines on empty evaluation items/datasets.")

    random_acc_by_ds: dict[str, float] = {}
    oracle_acc_by_ds: dict[str, float] = {}
    model_acc_by_ds: dict[str, dict[str, float]] = defaultdict(dict)

    for ds_key in eval_datasets:
        ds_uids = [uid for ds, uid, _ in eval_items if ds == ds_key]
        random_acc_by_ds[ds_key] = float(
            np.mean([np.mean([_checked_score(split, ds_key, m, uid) for m in split.models]) for uid in ds_uids])
        )
        oracle_acc_by_ds[ds_key] = float(
            np.mean([max(_checked_score(split, ds_key, m, uid) for m in split.models) for uid in ds_uids])
        )
        for model in split.models:
            model_acc_by_ds[model][ds_key] = float(
                np.mean([_checked_score(split, ds_key, model, uid) for uid in ds_uids])
            )

    model_total_cost = (
        {
            model: float(sum(_checked_cost(split, ds, model, uid) for ds, uid, _ in eval_items))
            for model in split.models
        }
        if require_valid_costs
        else None
    )

    best_single_model = max(
        split.models,
        key=lambda m: (
            float(np.mean([model_acc_by_ds[m][ds] for ds in eval_datasets])),
            -float(model_total_cost[m]) if model_total_cost is not None else 0.0,
        ),
    )
    best_single_avg = float(
        np.mean([model_acc_by_ds[best_single_model][ds] for ds in eval_datasets])
    )
    best_single_total_cost = model_total_cost[best_single_model] if model_total_cost is not None else None

    return {
        "random_acc_by_ds": random_acc_by_ds,
        "oracle_acc_by_ds": oracle_acc_by_ds,
        "model_acc_by_ds": dict(model_acc_by_ds),
        "model_total_cost": model_total_cost,
        "random_avg": float(np.mean(list(random_acc_by_ds.values()))),
        "best_single_model": best_single_model,
        "best_single_avg": best_single_avg,
        "best_single_total_cost": best_single_total_cost,
        "dataset_oracle_avg": float(
            np.mean([max(model_acc_by_ds[m][ds] for m in split.models) for ds in eval_datasets])
        ),
        "oracle_avg": float(np.mean(list(oracle_acc_by_ds.values()))),
        "cost_evaluation_valid": require_valid_costs,
    }


def evaluate_model_choices(
    choices: Sequence[str],
    split: SplitData,
    baselines: dict[str, Any],
    items: Sequence[QueryItem] | None = None,
    datasets: Sequence[str] | None = None,
    require_valid_costs: bool = True,
) -> dict[str, Any]:
    """Evaluates per-query model choices using dataset macro-averaged accuracy and recorded cost."""
    eval_items = split.test_items if items is None else items
    eval_datasets = (
        sorted({ds for ds, _, _ in eval_items})
        if datasets is None
        else [ds for ds in datasets if any(d == ds for d, _, _ in eval_items)]
    )

    if len(choices) != len(eval_items):
        raise ValueError(f"Expected {len(eval_items)} router predictions, got {len(choices)}.")
    if not eval_datasets:
        raise ValueError("Cannot evaluate model choices on empty datasets.")

    scores_by_ds: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    total_cost: float | None = 0.0 if require_valid_costs else None
    chosen_counts: Counter[str] = Counter()

    for (ds_key, uid, _), model in zip(eval_items, choices):
        chosen_counts[model] += 1
        score = _checked_score(split, ds_key, model, uid)
        scores_by_ds[ds_key].append(score)
        all_scores.append(score)
        if require_valid_costs and total_cost is not None:
            total_cost += _checked_cost(split, ds_key, model, uid)

    acc_by_ds = {ds: float(np.mean(scores_by_ds[ds])) for ds in eval_datasets}
    acc = float(np.mean(list(acc_by_ds.values())))
    sample_acc = float(np.mean(all_scores)) if all_scores else 0.0
    avg_cost = (total_cost / len(eval_items) if eval_items else 0.0) if total_cost is not None else None

    random_avg = baselines["random_avg"]
    best_single_avg = baselines["best_single_avg"]
    best_single_total_cost = baselines.get("best_single_total_cost")
    oracle_avg = baselines["oracle_avg"]

    if require_valid_costs and total_cost is not None and best_single_total_cost is not None and best_single_total_cost > 0.0:
        cost_save: float | None = float(1.0 - (total_cost / best_single_total_cost))
    else:
        cost_save = None

    return {
        "acc": acc,
        "sample_acc": sample_acc,
        "cost": avg_cost,
        "total_cost": float(total_cost) if total_cost is not None else None,
        "gain_r": float((acc / random_avg) - 1.0) if random_avg > 0 else 0.0,
        "gain_b": float((acc / best_single_avg) - 1.0) if best_single_avg > 0 else 0.0,
        "gap_o": float(1.0 - (acc / oracle_avg)) if oracle_avg > 0 else 0.0,
        "cost_save": cost_save,
        "acc_by_ds": acc_by_ds,
        "chosen_counts": chosen_counts,
    }


def select_op_acc(
    records: Sequence[dict[str, Any]],
    require_valid_costs: bool = True,
    prefer_larger_param: bool = False,
) -> dict[str, Any]:
    """Selects OP-Acc using strict deterministic tuple ordering:
    (1) highest validation AvgAcc, (2) lowest validation total cost (when valid),
    (3) smallest penalty / most conservative parameter.
    """
    if not records:
        raise ValueError("Cannot select OP-Acc from empty validation sweep.")

    def _key(rec: dict[str, Any]) -> tuple[float, ...]:
        param_tie = float(rec["param"]) if prefer_larger_param else -float(rec["param"])
        if require_valid_costs:
            return (float(rec["acc"]), -float(rec["total_cost"]), param_tie)
        return (float(rec["acc"]), param_tie)

    return max(records, key=_key)


def select_op_save(
    records: Sequence[dict[str, Any]],
    val_best_single_avg: float,
    require_valid_costs: bool = True,
    prefer_larger_param: bool = False,
) -> dict[str, Any] | None:
    """Selects OP-Save subject to val AvgAcc >= val_best_single_avg using strict ordering:
    (1) highest CostSave, (2) highest validation AvgAcc, (3) most conservative parameter.
    """
    if not require_valid_costs:
        return None
    feasible = [
        rec
        for rec in records
        if float(rec["acc"]) >= float(val_best_single_avg) and rec.get("cost_save") is not None
    ]
    if not feasible:
        return None

    def _key(rec: dict[str, Any]) -> tuple[float, float, float]:
        param_tie = float(rec["param"]) if prefer_larger_param else -float(rec["param"])
        return (float(rec["cost_save"]), float(rec["acc"]), param_tie)

    return max(feasible, key=_key)


def compute_oof_macro_metrics(
    fold_entries: Sequence[dict[str, Any]],
    require_valid_costs: bool = True,
) -> dict[str, Any]:
    """Computes pooled out-of-fold metrics by averaging within each dataset first, then across datasets.

    Each element of fold_entries must contain:
      - 'split': SplitData for that outer fold
      - 'choices': list[str] of predicted models matching split.test_items
      - 'val_best_single_model': str chosen strictly on that fold's validation split
    """
    seen_prompt_keys: set[tuple[str, str]] = set()
    router_scores_by_ds: dict[str, list[float]] = defaultdict(list)
    val_best_scores_by_ds: dict[str, list[float]] = defaultdict(list)
    oracle_scores_by_ds: dict[str, list[float]] = defaultdict(list)
    random_scores_by_ds: dict[str, list[float]] = defaultdict(list)
    model_scores_by_ds: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    router_cost_sum = 0.0
    val_best_cost_sum = 0.0
    model_cost_sums: dict[str, float] = defaultdict(float)
    total_prompts = 0

    for entry in fold_entries:
        split: SplitData = entry["split"]
        choices: Sequence[str] = entry["choices"]
        val_best_model: str = entry["val_best_single_model"]
        if len(choices) != len(split.test_items):
            raise ValueError(
                f"Fold prediction count mismatch: expected {len(split.test_items)}, got {len(choices)}."
            )

        for (ds_key, uid, prompt), chosen_model in zip(split.test_items, choices):
            pkey = (ds_key, prompt)
            if pkey in seen_prompt_keys:
                raise ValueError(f"Duplicate out-of-fold prompt encountered: {pkey}")
            seen_prompt_keys.add(pkey)
            total_prompts += 1

            r_score = _checked_score(split, ds_key, chosen_model, uid)
            vb_score = _checked_score(split, ds_key, val_best_model, uid)
            fold_model_scores = [_checked_score(split, ds_key, m, uid) for m in split.models]

            router_scores_by_ds[ds_key].append(r_score)
            val_best_scores_by_ds[ds_key].append(vb_score)
            oracle_scores_by_ds[ds_key].append(max(fold_model_scores))
            random_scores_by_ds[ds_key].append(float(np.mean(fold_model_scores)))

            for m, m_sc in zip(split.models, fold_model_scores):
                model_scores_by_ds[m][ds_key].append(m_sc)

            if require_valid_costs:
                router_cost_sum += _checked_cost(split, ds_key, chosen_model, uid)
                val_best_cost_sum += _checked_cost(split, ds_key, val_best_model, uid)
                for m in split.models:
                    model_cost_sums[m] += _checked_cost(split, ds_key, m, uid)

    datasets = sorted(router_scores_by_ds)
    if not datasets:
        raise ValueError("Cannot compute OOF metrics on empty fold entries.")

    acc_by_ds = {ds: float(np.mean(router_scores_by_ds[ds])) for ds in datasets}
    val_best_acc_by_ds = {ds: float(np.mean(val_best_scores_by_ds[ds])) for ds in datasets}
    oracle_acc_by_ds = {ds: float(np.mean(oracle_scores_by_ds[ds])) for ds in datasets}
    random_acc_by_ds = {ds: float(np.mean(random_scores_by_ds[ds])) for ds in datasets}

    oof_acc = float(np.mean([acc_by_ds[ds] for ds in datasets]))
    oof_val_best_acc = float(np.mean([val_best_acc_by_ds[ds] for ds in datasets]))
    oof_oracle_acc = float(np.mean([oracle_acc_by_ds[ds] for ds in datasets]))
    oof_random_acc = float(np.mean([random_acc_by_ds[ds] for ds in datasets]))
    oof_dataset_oracle_acc = float(
        np.mean([max(float(np.mean(model_scores_by_ds[m][ds])) for m in model_scores_by_ds) for ds in datasets])
    )
    all_router_scores = [sc for ds in datasets for sc in router_scores_by_ds[ds]]
    oof_sample_acc = float(np.mean(all_router_scores)) if all_router_scores else 0.0

    oof_cost_save: float | None = None
    if require_valid_costs and val_best_cost_sum > 0.0:
        oof_cost_save = float(1.0 - (router_cost_sum / val_best_cost_sum))

    oracle_single_oof_model = max(
        model_scores_by_ds,
        key=lambda m: (
            float(np.mean([np.mean(model_scores_by_ds[m][ds]) for ds in datasets])),
            -float(model_cost_sums[m]) if require_valid_costs else 0.0,
        ),
    )
    oracle_single_oof_acc = float(
        np.mean([np.mean(model_scores_by_ds[oracle_single_oof_model][ds]) for ds in datasets])
    )
    oracle_single_oof_cost = (
        float(model_cost_sums[oracle_single_oof_model]) if require_valid_costs else None
    )

    return {
        "total_prompts": total_prompts,
        "datasets": datasets,
        "acc": oof_acc,
        "sample_acc": oof_sample_acc,
        "acc_by_ds": acc_by_ds,
        "val_best_single_oof_acc": oof_val_best_acc,
        "val_best_single_oof_acc_by_ds": val_best_acc_by_ds,
        "val_best_single_oof_cost": float(val_best_cost_sum) if require_valid_costs else None,
        "total_cost": float(router_cost_sum) if require_valid_costs else None,
        "avg_cost": (router_cost_sum / total_prompts) if (require_valid_costs and total_prompts > 0) else None,
        "cost_save_vs_val_best": oof_cost_save,
        "gain_r": float((oof_acc / oof_random_acc) - 1.0) if oof_random_acc > 0 else 0.0,
        "gain_b_vs_val_best": (
            float((oof_acc / oof_val_best_acc) - 1.0) if oof_val_best_acc > 0 else 0.0
        ),
        "gap_o": float(1.0 - (oof_acc / oof_oracle_acc)) if oof_oracle_acc > 0 else 0.0,
        "random_oof_acc": oof_random_acc,
        "test_oracle_single_oof_model": oracle_single_oof_model,
        "test_oracle_single_oof_acc": oracle_single_oof_acc,
        "test_oracle_single_oof_cost": oracle_single_oof_cost,
        "dataset_oracle_oof_acc": oof_dataset_oracle_acc,
        "instance_oracle_oof_acc": oof_oracle_acc,
        "cost_evaluation_valid": require_valid_costs,
    }


def build_val_referenced_test_baselines(
    test_baselines: dict[str, Any],
    val_best_single_model: str,
    eval_datasets: Sequence[str],
) -> dict[str, Any]:
    """Re-anchors test Gain@B and CostSave to the validation-selected Best Single model."""
    ref = dict(test_baselines)
    ref["test_oracle_best_single_model"] = test_baselines["best_single_model"]
    ref["test_oracle_best_single_avg"] = test_baselines["best_single_avg"]
    ref["test_oracle_best_single_total_cost"] = test_baselines["best_single_total_cost"]

    val_on_test_acc = float(
        np.mean([test_baselines["model_acc_by_ds"][val_best_single_model][ds] for ds in eval_datasets])
    )
    model_costs = test_baselines.get("model_total_cost")
    val_on_test_cost = (
        float(model_costs[val_best_single_model]) if model_costs is not None else None
    )
    ref["best_single_model"] = val_best_single_model
    ref["best_single_avg"] = val_on_test_acc
    ref["best_single_total_cost"] = val_on_test_cost
    return ref
