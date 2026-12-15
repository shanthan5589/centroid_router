from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
POOL_CONFIG_FILES = {
    "small": REPO_ROOT / "config" / "baseline_config.yaml",
    "flagship": REPO_ROOT / "config" / "baseline_config_performance_cost.yaml",
}

QueryItem = tuple[str, int, str]  # (dataset_key, uid, query_text)
MetricTable = dict[str, dict[str, dict[int, float]]]
BoolTable = dict[str, dict[str, dict[int, bool]]]
CohortMode = Literal["accuracy", "cost"]
DuplicatePolicy = Literal["exclude_conflicting", "exclude_all", "error"]


@dataclass
class ObservationRecord:
    """Single source-verified benchmark observation retaining score/cost validity and status."""

    dataset_id: str
    split: str
    model_name: str
    record_index: int
    prompt: str
    score: float
    cost: float
    score_valid: bool
    cost_valid: bool
    response_status: Literal["empty_response", "nonempty"]
    ground_truth_hash: str = ""


@dataclass(frozen=True)
class SplitData:
    """Container for a train/(val)/test routing split with explicit validity metadata."""

    datasets: list[str]
    models: list[str]
    train_items: list[QueryItem]
    test_items: list[QueryItem]
    scores: MetricTable
    costs: MetricTable
    val_items: list[QueryItem] = field(default_factory=list)
    train_datasets: list[str] = field(default_factory=list)
    val_datasets: list[str] = field(default_factory=list)
    record_present: BoolTable = field(default_factory=dict)
    score_valid: BoolTable = field(default_factory=dict)
    cost_valid: BoolTable = field(default_factory=dict)
    dataset_split_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    split_warnings: list[str] = field(default_factory=list)
    cohort_name: str = "unspecified"

    @property
    def train_texts(self) -> list[str]:
        return [query for _, _, query in self.train_items]

    @property
    def val_texts(self) -> list[str]:
        return [query for _, _, query in self.val_items]

    @property
    def test_texts(self) -> list[str]:
        return [query for _, _, query in self.test_items]

    @property
    def train_val_items(self) -> list[QueryItem]:
        return list(self.train_items) + list(self.val_items)

    @property
    def train_val_texts(self) -> list[str]:
        return [query for _, _, query in self.train_val_items]


def compute_texts_hash(texts: Sequence[str]) -> str:
    """Computes a deterministic SHA-256 digest over an ordered sequence of texts."""
    digest = hashlib.sha256()
    digest.update(str(len(texts)).encode("utf-8"))
    for text in texts:
        encoded = text.encode("utf-8", errors="replace")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _normalize_to_string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value)
    return str(value)


def parse_raw_score(val: Any) -> tuple[float, bool]:
    """Parses a raw score field while preserving explicit 0.0 values and rejecting null/NaN."""
    if val is None:
        return math.nan, False
    if isinstance(val, bool):
        return (1.0 if val else 0.0), True
    if isinstance(val, (int, float)):
        parsed = float(val)
        return (parsed, True) if math.isfinite(parsed) else (math.nan, False)
    return math.nan, False


def parse_raw_cost(record_data: dict[str, Any]) -> tuple[float, bool]:
    """Parses a raw cost field, distinguishing present 0.0 from absent key or null."""
    if "cost" not in record_data:
        return math.nan, False
    val = record_data["cost"]
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return math.nan, False
    parsed = float(val)
    if not math.isfinite(parsed) or parsed < 0.0:
        return math.nan, False
    return parsed, True


def classify_response_status(record_data: dict[str, Any]) -> tuple[Literal["empty_response", "nonempty"], int]:
    """Classifies whether a recorded benchmark attempt produced output tokens/text."""
    ct_raw = record_data.get("completion_tokens", 0)
    completion_tokens = (
        int(ct_raw)
        if isinstance(ct_raw, (int, float)) and not isinstance(ct_raw, bool)
        else 0
    )
    pred_str = _normalize_to_string(record_data.get("prediction", ""))
    status: Literal["empty_response", "nonempty"] = (
        "empty_response" if completion_tokens == 0 and pred_str.strip() == "" else "nonempty"
    )
    return status, completion_tokens


def _ensure_repo_on_path() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.append(str(REPO_ROOT))


def load_pool_observations(
    pool: str = "flagship",
) -> tuple[list[ObservationRecord], list[str], dict[str, Any]]:
    """Loads source-verified observations for a benchmark pool without modifying upstream files."""
    if pool not in POOL_CONFIG_FILES:
        raise ValueError(f"Unknown pool '{pool}'. Expected one of {sorted(POOL_CONFIG_FILES)}.")

    _ensure_repo_on_path()
    from baselines.data_loader import BaselineDataLoader

    config_path = POOL_CONFIG_FILES[pool]
    loader = BaselineDataLoader(config_path=str(config_path))
    if not loader.results_dir.is_absolute():
        loader.results_dir = REPO_ROOT / loader.results_dir

    result_files = loader._find_result_files()
    observations: list[ObservationRecord] = []
    splits_by_dataset: dict[str, set[str]] = defaultdict(set)
    seen_prompt_model: set[tuple[str, str, str]] = set()
    duplicate_prompt_model_records = 0

    for file_path in result_files:
        with open(file_path, "r", encoding="utf-8") as fp:
            data = json.load(fp)

        dataset_id = str(data["dataset_name"])
        split_name = str(data["split"])
        model_name = str(data["model_name"])
        splits_by_dataset[dataset_id].add(split_name)

        for record_data in data.get("records", []):
            prompt = _normalize_to_string(record_data.get("prompt", ""))
            score_val, is_score_valid = parse_raw_score(record_data.get("score"))
            cost_val, is_cost_valid = parse_raw_cost(record_data)
            resp_status, _ = classify_response_status(record_data)
            gt_norm = _normalize_to_string(record_data.get("ground_truth", ""))
            gt_hash = hashlib.sha256(gt_norm.encode("utf-8", errors="replace")).hexdigest()[:16]

            key = (dataset_id, prompt, model_name)
            if key in seen_prompt_model:
                duplicate_prompt_model_records += 1
            seen_prompt_model.add(key)

            observations.append(
                ObservationRecord(
                    dataset_id=dataset_id,
                    split=split_name,
                    model_name=model_name,
                    record_index=int(record_data["index"]),
                    prompt=prompt,
                    score=score_val,
                    cost=cost_val,
                    score_valid=is_score_valid,
                    cost_valid=is_cost_valid,
                    response_status=resp_status,
                    ground_truth_hash=gt_hash,
                )
            )

    if not observations:
        raise RuntimeError(f"No records loaded for pool='{pool}' using {config_path}")

    configured_models = [str(m) for m in (loader.filters.get("models") or [])]
    observed_models = sorted({obs.model_name for obs in observations})
    candidate_models = sorted(set(configured_models) | set(observed_models))
    load_meta = {
        "pool": pool,
        "config_path": str(config_path),
        "result_files": len(result_files),
        "configured_models": sorted(configured_models),
        "observed_models": observed_models,
        "splits_by_dataset": {ds: sorted(sps) for ds, sps in sorted(splits_by_dataset.items())},
        "duplicate_prompt_model_records": duplicate_prompt_model_records,
    }
    return observations, candidate_models, load_meta


def _empty_bool_table() -> BoolTable:
    return defaultdict(lambda: defaultdict(dict))


def _inspect_prompt_group_records(
    recs: Sequence[ObservationRecord],
) -> tuple[dict[str, ObservationRecord], dict[str, Any]]:
    """Inspects a prompt group for duplicate model entries and score/cost/status/ground-truth conflicts."""
    by_model: dict[str, list[ObservationRecord]] = defaultdict(list)
    for rec in recs:
        by_model[rec.model_name].append(rec)

    gt_hashes = {r.ground_truth_hash for r in recs if r.ground_truth_hash}
    gt_conflict = len(gt_hashes) > 1
    dup_models: dict[str, list[ObservationRecord]] = {
        m: m_recs for m, m_recs in by_model.items() if len(m_recs) > 1
    }

    score_conflict_models: dict[str, list[dict[str, Any]]] = {}
    cost_conflict_models: dict[str, list[dict[str, Any]]] = {}
    status_conflict_models: dict[str, list[dict[str, Any]]] = {}

    def _entry_tuple(r: ObservationRecord) -> dict[str, Any]:
        return {
            "record_index": r.record_index,
            "split": r.split,
            "score": r.score if r.score_valid else None,
            "cost": r.cost if r.cost_valid else None,
            "score_valid": r.score_valid,
            "cost_valid": r.cost_valid,
            "response_status": r.response_status,
            "ground_truth_hash": r.ground_truth_hash,
        }

    for model, m_recs in sorted(dup_models.items()):
        sc_vals = {(r.score_valid, r.score if r.score_valid else None) for r in m_recs}
        co_vals = {(r.cost_valid, r.cost if r.cost_valid else None) for r in m_recs}
        st_vals = {r.response_status for r in m_recs}
        entries = [_entry_tuple(r) for r in sorted(m_recs, key=lambda x: (x.record_index, x.split))]
        if len(sc_vals) > 1:
            score_conflict_models[model] = entries
        if len(co_vals) > 1:
            cost_conflict_models[model] = entries
        if len(st_vals) > 1:
            status_conflict_models[model] = entries

    has_duplicates = bool(dup_models)
    has_conflict = bool(
        gt_conflict or score_conflict_models or cost_conflict_models or status_conflict_models
    )
    canonical_by_model = {
        m: min(m_recs, key=lambda r: (r.record_index, r.split))
        for m, m_recs in by_model.items()
    }
    meta = {
        "has_duplicates": has_duplicates,
        "has_conflict": has_conflict,
        "ground_truth_conflict": gt_conflict,
        "ground_truth_hashes": sorted(gt_hashes),
        "duplicate_models": sorted(dup_models),
        "duplicate_extra_records": sum(len(v) - 1 for v in dup_models.values()),
        "record_indices": sorted({r.record_index for m_recs in dup_models.values() for r in m_recs}),
        "splits": sorted({r.split for m_recs in dup_models.values() for r in m_recs}),
        "score_conflict_models": score_conflict_models,
        "cost_conflict_models": cost_conflict_models,
        "status_conflict_models": status_conflict_models,
    }
    return canonical_by_model, meta


def analyze_duplicate_prompt_groups(
    observations: Sequence[ObservationRecord],
) -> list[dict[str, Any]]:
    """Returns detailed conflict metadata for every (dataset, prompt) having duplicate model records."""
    grouped = _group_observations_by_prompt(observations)
    report: list[dict[str, Any]] = []
    for key in sorted(grouped):
        ds_key, _, prompt, recs = grouped[key]
        _, meta = _inspect_prompt_group_records(recs)
        if not meta["has_duplicates"]:
            continue
        prompt_hash = hashlib.sha256(prompt.encode("utf-8", errors="replace")).hexdigest()[:16]
        report.append(
            {
                "dataset_id": ds_key,
                "prompt_sha256": prompt_hash,
                "prompt_preview": prompt[:90],
                "record_indices": meta["record_indices"],
                "splits": meta["splits"],
                "models_affected": meta["duplicate_models"],
                "duplicate_extra_records": meta["duplicate_extra_records"],
                "ground_truth_conflict": meta["ground_truth_conflict"],
                "ground_truth_hashes": meta["ground_truth_hashes"],
                "score_conflict_count": len(meta["score_conflict_models"]),
                "cost_conflict_count": len(meta["cost_conflict_models"]),
                "status_conflict_count": len(meta["status_conflict_models"]),
                "is_exact_identical": not meta["has_conflict"],
                "score_conflict_models": meta["score_conflict_models"],
                "cost_conflict_models": meta["cost_conflict_models"],
                "status_conflict_models": meta["status_conflict_models"],
            }
        )
    return report


def _pack_observations_explicit(
    records_by_prompt: Sequence[tuple[str, int, str, list[ObservationRecord]]],
    models: Sequence[str],
    start_uid: int,
    scores: MetricTable,
    costs: MetricTable,
    record_present: BoolTable,
    score_valid: BoolTable,
    cost_valid: BoolTable,
) -> tuple[list[QueryItem], set[str], int]:
    items: list[QueryItem] = []
    datasets_seen: set[str] = set()
    uid = start_uid

    for ds_key, _, prompt, recs in records_by_prompt:
        datasets_seen.add(ds_key)
        rec_by_model, dup_meta = _inspect_prompt_group_records(recs)
        if dup_meta["has_conflict"]:
            raise ValueError(
                f"Conflicting duplicate records reached packer for dataset='{ds_key}', "
                f"indices={dup_meta['record_indices']} (score_conflicts={len(dup_meta['score_conflict_models'])}, "
                f"cost_conflicts={len(dup_meta['cost_conflict_models'])}, gt_conflict={dup_meta['ground_truth_conflict']})."
            )
        for model in models:
            rec = rec_by_model.get(model)
            if rec is None:
                record_present[ds_key][model][uid] = False
                score_valid[ds_key][model][uid] = False
                cost_valid[ds_key][model][uid] = False
                scores[ds_key][model][uid] = math.nan
                costs[ds_key][model][uid] = math.nan
            else:
                record_present[ds_key][model][uid] = True
                score_valid[ds_key][model][uid] = rec.score_valid
                cost_valid[ds_key][model][uid] = rec.cost_valid
                scores[ds_key][model][uid] = rec.score if rec.score_valid else math.nan
                costs[ds_key][model][uid] = rec.cost if rec.cost_valid else math.nan
        items.append((ds_key, uid, prompt))
        uid += 1

    return items, datasets_seen, uid


def _group_observations_by_prompt(
    observations: Sequence[ObservationRecord],
) -> dict[tuple[str, str], tuple[str, int, str, list[ObservationRecord]]]:
    grouped_list: dict[tuple[str, str], list[ObservationRecord]] = defaultdict(list)
    for obs in observations:
        grouped_list[(obs.dataset_id, obs.prompt)].append(obs)
    return {
        (ds, prompt): (ds, min(r.record_index for r in recs), prompt, recs)
        for (ds, prompt), recs in grouped_list.items()
    }


def audit_pool_coverage(
    observations: Sequence[ObservationRecord],
    candidate_models: Sequence[str],
    pool: str,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds a comprehensive record-validity, missingness, and cohort coverage audit."""
    grouped = _group_observations_by_prompt(observations)
    datasets = sorted({ds for ds, _ in grouped})
    prompts_by_ds: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key in grouped:
        prompts_by_ds[key[0]].append(key)

    per_model: dict[str, dict[str, Any]] = {
        m: {
            "present_records": 0,
            "missing_records": 0,
            "score_valid_records": 0,
            "score_invalid_records": 0,
            "cost_valid_records": 0,
            "cost_missing_or_invalid_records": 0,
            "confirmed_zero_cost_records": 0,
            "confirmed_zero_cost_empty_records": 0,
            "confirmed_zero_cost_nonempty_records": 0,
            "empty_response_records": 0,
            "nonempty_zero_score_records": 0,
            "total_valid_cost": 0.0,
            "datasets_with_any_score_valid": set(),
            "datasets_with_any_cost_valid": set(),
            "datasets_incomplete_score": [],
            "datasets_incomplete_cost": [],
        }
        for m in candidate_models
    }

    per_dataset: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        ds_keys = prompts_by_ds[ds]
        n_prompts = len(ds_keys)
        incomplete_score_models: dict[str, int] = {}
        incomplete_cost_models: dict[str, int] = {}
        complete_score_models: list[str] = []
        complete_cost_models: list[str] = []
        acc_all_complete = 0
        cost_all_complete = 0
        sc_ok_by_model: dict[str, int] = {m: 0 for m in candidate_models}
        co_ok_by_model: dict[str, int] = {m: 0 for m in candidate_models}

        for key in ds_keys:
            _, _, _, recs = grouped[key]
            rec_by_model, dup_meta = _inspect_prompt_group_records(recs)
            all_sc_ok = not dup_meta["has_conflict"]
            all_co_ok = not dup_meta["has_conflict"]
            for m in candidate_models:
                rec = rec_by_model.get(m)
                pm = per_model[m]
                if rec is None:
                    pm["missing_records"] += 1
                    all_sc_ok = False
                    all_co_ok = False
                    continue

                pm["present_records"] += 1
                if rec.response_status == "empty_response":
                    pm["empty_response_records"] += 1
                if rec.score_valid:
                    pm["score_valid_records"] += 1
                    pm["datasets_with_any_score_valid"].add(ds)
                    sc_ok_by_model[m] += 1
                    if rec.response_status == "nonempty" and rec.score == 0.0:
                        pm["nonempty_zero_score_records"] += 1
                else:
                    pm["score_invalid_records"] += 1
                    all_sc_ok = False

                if rec.cost_valid:
                    pm["cost_valid_records"] += 1
                    pm["datasets_with_any_cost_valid"].add(ds)
                    pm["total_valid_cost"] += rec.cost
                    if rec.score_valid:
                        co_ok_by_model[m] += 1
                    if rec.cost == 0.0:
                        pm["confirmed_zero_cost_records"] += 1
                        if rec.response_status == "empty_response":
                            pm["confirmed_zero_cost_empty_records"] += 1
                        else:
                            pm["confirmed_zero_cost_nonempty_records"] += 1
                else:
                    pm["cost_missing_or_invalid_records"] += 1
                    all_co_ok = False

            if all_sc_ok:
                acc_all_complete += 1
            if all_sc_ok and all_co_ok:
                cost_all_complete += 1

        for m in candidate_models:
            sc_ok = sc_ok_by_model[m]
            co_ok = co_ok_by_model[m]
            if sc_ok == n_prompts:
                complete_score_models.append(m)
            else:
                incomplete_score_models[m] = n_prompts - sc_ok
                per_model[m]["datasets_incomplete_score"].append(ds)
            if co_ok == n_prompts:
                complete_cost_models.append(m)
            else:
                incomplete_cost_models[m] = n_prompts - co_ok
                per_model[m]["datasets_incomplete_cost"].append(ds)

        per_dataset[ds] = {
            "unique_prompts": n_prompts,
            "complete_score_models": complete_score_models,
            "incomplete_score_models": incomplete_score_models,
            "complete_cost_models": complete_cost_models,
            "incomplete_cost_models": incomplete_cost_models,
            "prompts_complete_score_all_models": acc_all_complete,
            "prompts_complete_cost_all_models": cost_all_complete,
        }

    for m, stats in per_model.items():
        stats["datasets_with_any_score_valid"] = sorted(stats["datasets_with_any_score_valid"])
        stats["datasets_with_any_cost_valid"] = sorted(stats["datasets_with_any_cost_valid"])
        stats["datasets_missing_entirely_score"] = sorted(
            set(datasets) - set(stats["datasets_with_any_score_valid"])
        )
        stats["datasets_missing_entirely_cost"] = sorted(
            set(datasets) - set(stats["datasets_with_any_cost_valid"])
        )

    duplicate_groups = analyze_duplicate_prompt_groups(observations)
    _, acc_models, acc_report = select_complete_coverage_observations(
        observations, candidate_models, mode="accuracy", duplicate_policy="exclude_conflicting"
    )
    _, cost_models, cost_report = select_complete_coverage_observations(
        observations, candidate_models, mode="cost", duplicate_policy="exclude_conflicting"
    )
    _, _, acc_all_report = select_complete_coverage_observations(
        observations,
        candidate_models,
        mode="accuracy",
        require_all_candidate_models=True,
        duplicate_policy="exclude_conflicting",
    )

    return {
        "pool": pool,
        "total_unique_prompts": len(grouped),
        "total_datasets": len(datasets),
        "datasets": datasets,
        "candidate_models": list(candidate_models),
        "load_meta": load_meta or {},
        "per_dataset": per_dataset,
        "per_model": per_model,
        "duplicate_groups": duplicate_groups,
        "duplicate_summary": {
            "total_duplicate_prompt_groups": len(duplicate_groups),
            "conflicting_prompt_groups": sum(1 for g in duplicate_groups if not g["is_exact_identical"]),
            "exact_identical_prompt_groups": sum(1 for g in duplicate_groups if g["is_exact_identical"]),
            "total_extra_duplicate_records": sum(g["duplicate_extra_records"] for g in duplicate_groups),
        },
        "cohorts": {
            "accuracy_cohort": acc_report,
            "cost_cohort": cost_report,
            "all_models_complete_prompts_accuracy": acc_all_report,
            "cohort_models_accuracy": acc_models,
            "cohort_models_cost": cost_models,
            "all_models_kept_prompt_count": acc_all_report["prompts_retained"],
        },
    }


def select_complete_coverage_observations(
    observations: Sequence[ObservationRecord],
    candidate_models: Sequence[str],
    mode: CohortMode = "accuracy",
    require_all_candidate_models: bool = False,
    duplicate_policy: DuplicatePolicy = "exclude_conflicting",
) -> tuple[list[ObservationRecord], list[str], dict[str, Any]]:
    """Selects a complete-coverage cohort without inventing missing values or silent duplicate overwrites."""
    if duplicate_policy not in ("exclude_conflicting", "exclude_all", "error"):
        raise ValueError(f"Unsupported duplicate_policy='{duplicate_policy}'.")

    grouped = _group_observations_by_prompt(observations)
    datasets = sorted({ds for ds, _ in grouped})

    def _is_entry_valid(rec: ObservationRecord | None) -> bool:
        if rec is None or not rec.score_valid:
            return False
        return True if mode == "accuracy" else rec.cost_valid

    inspected_by_key = {
        key: _inspect_prompt_group_records(recs) for key, (_, _, _, recs) in grouped.items()
    }
    if duplicate_policy == "error":
        dups = [k for k, (_, meta) in inspected_by_key.items() if meta["has_duplicates"]]
        if dups:
            raise ValueError(f"Duplicate (dataset, prompt) records forbidden by duplicate_policy='error': {len(dups)} groups.")

    if require_all_candidate_models:
        cohort_models = sorted(candidate_models)
        excluded_models: dict[str, list[str]] = {}
    else:
        ds_coverage_by_model: dict[str, set[str]] = defaultdict(set)
        for key, (ds_key, _, _, _) in grouped.items():
            rec_by_model, meta = inspected_by_key[key]
            if duplicate_policy == "exclude_all" and meta["has_duplicates"]:
                continue
            if duplicate_policy == "exclude_conflicting" and meta["has_conflict"]:
                continue
            for m, obs in rec_by_model.items():
                if _is_entry_valid(obs):
                    ds_coverage_by_model[m].add(ds_key)

        dataset_set = set(datasets)
        cohort_models = []
        excluded_models = {}
        for model in sorted(candidate_models):
            missing_ds = sorted(dataset_set - ds_coverage_by_model.get(model, set()))
            if not missing_ds:
                cohort_models.append(model)
            else:
                excluded_models[model] = missing_ds

    kept_prompt_keys: list[tuple[str, str]] = []
    filtered: list[ObservationRecord] = []
    excluded_prompts_by_ds: dict[str, int] = defaultdict(int)
    excluded_dup_prompts_by_ds: dict[str, int] = defaultdict(int)
    collapsed_exact_dup_prompts_by_ds: dict[str, int] = defaultdict(int)

    for key in sorted(grouped):
        ds_key, _, _, _ = grouped[key]
        if not cohort_models:
            excluded_prompts_by_ds[ds_key] += 1
            continue
        rec_by_model, meta = inspected_by_key[key]
        if meta["has_duplicates"]:
            if duplicate_policy == "exclude_all" or (
                duplicate_policy == "exclude_conflicting" and meta["has_conflict"]
            ):
                excluded_prompts_by_ds[ds_key] += 1
                excluded_dup_prompts_by_ds[ds_key] += 1
                continue
            collapsed_exact_dup_prompts_by_ds[ds_key] += 1

        if all(_is_entry_valid(rec_by_model.get(m)) for m in cohort_models):
            kept_prompt_keys.append(key)
            for m in cohort_models:
                filtered.append(rec_by_model[m])
        else:
            excluded_prompts_by_ds[ds_key] += 1

    kept_counts_by_ds = Counter(ds for ds, _ in kept_prompt_keys)
    kept_datasets = sorted(kept_counts_by_ds)

    report = {
        "mode": mode,
        "duplicate_policy": duplicate_policy,
        "require_all_candidate_models": require_all_candidate_models,
        "cohort_models": cohort_models,
        "num_cohort_models": len(cohort_models),
        "excluded_models_missing_datasets": excluded_models,
        "datasets_retained": kept_datasets,
        "datasets_dropped": sorted(set(datasets) - set(kept_datasets)),
        "prompts_retained": len(kept_prompt_keys),
        "prompts_excluded": len(grouped) - len(kept_prompt_keys),
        "kept_prompts_by_dataset": dict(sorted(kept_counts_by_ds.items())),
        "excluded_prompts_by_dataset": dict(sorted(excluded_prompts_by_ds.items())),
        "excluded_duplicate_prompts_by_dataset": dict(sorted(excluded_dup_prompts_by_ds.items())),
        "collapsed_identical_duplicates_by_dataset": dict(sorted(collapsed_exact_dup_prompts_by_ds.items())),
    }
    return filtered, cohort_models, report


def _split_prompt_rows_by_dataset(
    prompt_rows: Sequence[tuple[str, int, str, list[ObservationRecord]]],
    train_ratio: float,
    seed: int,
) -> tuple[
    list[tuple[str, int, str, list[ObservationRecord]]],
    list[tuple[str, int, str, list[ObservationRecord]]],
    list[str],
]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")

    by_ds: dict[str, list[tuple[str, int, str, list[ObservationRecord]]]] = defaultdict(list)
    for row in prompt_rows:
        by_ds[row[0]].append(row)

    rng = random.Random(seed)
    train_rows: list[tuple[str, int, str, list[ObservationRecord]]] = []
    val_rows: list[tuple[str, int, str, list[ObservationRecord]]] = []
    warnings: list[str] = []

    for ds_key in sorted(by_ds):
        ds_rows = sorted(by_ds[ds_key], key=lambda r: (r[1], r[2]))
        n = len(ds_rows)
        n_left = int(n * train_ratio)
        indices = list(range(n))
        rng.shuffle(indices)
        left_idx = set(indices[:n_left])
        ds_left = [ds_rows[i] for i in range(n) if i in left_idx]
        ds_right = [ds_rows[i] for i in range(n) if i not in left_idx]
        if not ds_left or not ds_right:
            warnings.append(
                f"Dataset '{ds_key}' has {n} prompts at ratio={train_ratio:.2f}: "
                f"left={len(ds_left)}, right={len(ds_right)}."
            )
        train_rows.extend(ds_left)
        val_rows.extend(ds_right)

    train_rows.sort(key=lambda r: (r[0], r[1], r[2]))
    val_rows.sort(key=lambda r: (r[0], r[1], r[2]))
    return train_rows, val_rows, warnings


def _build_split_from_grouped_rows(
    train_rows: Sequence[tuple[str, int, str, list[ObservationRecord]]],
    val_rows: Sequence[tuple[str, int, str, list[ObservationRecord]]],
    test_rows: Sequence[tuple[str, int, str, list[ObservationRecord]]],
    models: Sequence[str],
    cohort_name: str,
    require_valid_costs: bool,
    warnings: Sequence[str] = (),
) -> SplitData:
    scores: MetricTable = defaultdict(lambda: defaultdict(dict))
    costs: MetricTable = defaultdict(lambda: defaultdict(dict))
    record_present = _empty_bool_table()
    score_valid = _empty_bool_table()
    cost_valid = _empty_bool_table()

    train_items, train_ds, next_uid = _pack_observations_explicit(
        train_rows, models, 0, scores, costs, record_present, score_valid, cost_valid
    )
    val_items, val_ds, next_uid = _pack_observations_explicit(
        val_rows, models, next_uid, scores, costs, record_present, score_valid, cost_valid
    )
    test_items, test_ds, _ = _pack_observations_explicit(
        test_rows, models, next_uid, scores, costs, record_present, score_valid, cost_valid
    )

    all_ds = sorted(train_ds | val_ds | test_ds)
    tr_cnt = Counter(ds for ds, _, _ in train_items)
    va_cnt = Counter(ds for ds, _, _ in val_items)
    te_cnt = Counter(ds for ds, _, _ in test_items)
    dataset_split_counts = {
        ds: {
            "total": tr_cnt[ds] + va_cnt[ds] + te_cnt[ds],
            "train": tr_cnt[ds],
            "val": va_cnt[ds],
            "test": te_cnt[ds],
        }
        for ds in all_ds
    }

    split_warnings = list(warnings)
    for ds, cnt in dataset_split_counts.items():
        if cnt["train"] == 0 or cnt["val"] == 0 or cnt["test"] == 0:
            msg = (
                f"Dataset '{ds}' does not populate all 3 splits "
                f"(train={cnt['train']}, val={cnt['val']}, test={cnt['test']})."
            )
            if msg not in split_warnings:
                split_warnings.append(msg)

    split = SplitData(
        datasets=sorted(test_ds),
        models=list(models),
        train_items=train_items,
        val_items=val_items,
        test_items=test_items,
        train_datasets=sorted(train_ds),
        val_datasets=sorted(val_ds),
        scores=scores,
        costs=costs,
        record_present=record_present,
        score_valid=score_valid,
        cost_valid=cost_valid,
        dataset_split_counts=dataset_split_counts,
        split_warnings=split_warnings,
        cohort_name=cohort_name,
    )
    validate_split_invariants(split, require_valid_costs=require_valid_costs)
    return split


def validate_split_invariants(
    split: SplitData,
    require_valid_costs: bool = False,
    require_complete_coverage: bool = True,
) -> None:
    """Enforces zero prompt overlap across train/val/test and valid score/cost invariants."""
    tr_keys = {(ds, q) for ds, _, q in split.train_items}
    va_keys = {(ds, q) for ds, _, q in split.val_items}
    te_keys = {(ds, q) for ds, _, q in split.test_items}

    if len(tr_keys) != len(split.train_items):
        raise ValueError("Duplicate (dataset, prompt) entries inside train_items.")
    if len(va_keys) != len(split.val_items):
        raise ValueError("Duplicate (dataset, prompt) entries inside val_items.")
    if len(te_keys) != len(split.test_items):
        raise ValueError("Duplicate (dataset, prompt) entries inside test_items.")
    if tr_keys & va_keys:
        raise ValueError(f"Prompt leakage between train and val: {len(tr_keys & va_keys)} overlaps.")
    if tr_keys & te_keys:
        raise ValueError(f"Prompt leakage between train and test: {len(tr_keys & te_keys)} overlaps.")
    if va_keys & te_keys:
        raise ValueError(f"Prompt leakage between val and test: {len(va_keys & te_keys)} overlaps.")

    all_uids = [uid for _, uid, _ in (split.train_items + split.val_items + split.test_items)]
    if len(set(all_uids)) != len(all_uids):
        raise ValueError("Duplicate uid detected across split partitions.")

    if split.record_present and require_complete_coverage:
        for part_name, items in (
            ("train", split.train_items),
            ("val", split.val_items),
            ("test", split.test_items),
        ):
            for ds, uid, _ in items:
                for model in split.models:
                    if not split.record_present[ds][model].get(uid, False):
                        raise ValueError(
                            f"Incomplete coverage in {part_name}: missing ({ds}, {model}, uid={uid})."
                        )
                    if not split.score_valid[ds][model].get(uid, False):
                        raise ValueError(
                            f"Invalid score in {part_name}: ({ds}, {model}, uid={uid})."
                        )
                    if require_valid_costs and not split.cost_valid[ds][model].get(uid, False):
                        raise ValueError(
                            f"Invalid cost in {part_name}: ({ds}, {model}, uid={uid})."
                        )


def build_three_way_split(
    observations: Sequence[ObservationRecord],
    models: Sequence[str],
    seed: int = 42,
    outer_ratio: float = 0.8,
    val_ratio_within_dev: float = 0.2,
    require_valid_costs: bool = True,
    cohort_name: str = "complete_coverage",
) -> SplitData:
    """Builds a prompt-grouped, dataset-stratified 3-way split (e.g. 64/16/20 train/val/test)."""
    grouped = list(_group_observations_by_prompt(observations).values())
    dev_rows, test_rows, w1 = _split_prompt_rows_by_dataset(
        grouped, train_ratio=outer_ratio, seed=seed
    )
    train_rows, val_rows, w2 = _split_prompt_rows_by_dataset(
        dev_rows, train_ratio=1.0 - val_ratio_within_dev, seed=seed + 10_000
    )
    return _build_split_from_grouped_rows(
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        models=models,
        cohort_name=cohort_name,
        require_valid_costs=require_valid_costs,
        warnings=[*w1, *w2],
    )


def build_nested_cv_splits(
    observations: Sequence[ObservationRecord],
    models: Sequence[str],
    n_folds: int = 5,
    fold_seed: int = 42,
    val_ratio_within_dev: float = 0.2,
    require_valid_costs: bool = True,
    cohort_name: str = "complete_coverage_nested_cv",
) -> list[SplitData]:
    """Builds 1 repetition of n-fold prompt-grouped stratified nested CV splits."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    grouped = list(_group_observations_by_prompt(observations).values())
    by_ds: dict[str, list[tuple[str, int, str, list[ObservationRecord]]]] = defaultdict(list)
    for row in grouped:
        by_ds[row[0]].append(row)

    rng = random.Random(fold_seed)
    fold_buckets: list[list[tuple[str, int, str, list[ObservationRecord]]]] = [
        [] for _ in range(n_folds)
    ]
    base_warnings: list[str] = []

    for ds_key in sorted(by_ds):
        ds_rows = sorted(by_ds[ds_key], key=lambda r: (r[1], r[2]))
        if len(ds_rows) < n_folds:
            base_warnings.append(
                f"Dataset '{ds_key}' has {len(ds_rows)} prompts (< {n_folds} folds); "
                "some outer test folds will not contain this dataset."
            )
        indices = list(range(len(ds_rows)))
        rng.shuffle(indices)
        for pos, idx in enumerate(indices):
            fold_buckets[pos % n_folds].append(ds_rows[idx])

    folds: list[SplitData] = []
    for fold_idx in range(n_folds):
        test_rows = sorted(fold_buckets[fold_idx], key=lambda r: (r[0], r[1], r[2]))
        dev_rows = sorted(
            [row for j in range(n_folds) if j != fold_idx for row in fold_buckets[j]],
            key=lambda r: (r[0], r[1], r[2]),
        )
        train_rows, val_rows, w_inner = _split_prompt_rows_by_dataset(
            dev_rows, train_ratio=1.0 - val_ratio_within_dev, seed=fold_seed + 10_000 + fold_idx
        )
        folds.append(
            _build_split_from_grouped_rows(
                train_rows=train_rows,
                val_rows=val_rows,
                test_rows=test_rows,
                models=models,
                cohort_name=f"{cohort_name}_fold{fold_idx}",
                require_valid_costs=require_valid_costs,
                warnings=[*base_warnings, *w_inner],
            )
        )

    validate_nested_cv_folds(folds, expected_prompt_keys={(r[0], r[2]) for r in grouped})
    return folds


def validate_nested_cv_folds(
    folds: Sequence[SplitData],
    expected_prompt_keys: set[tuple[str, str]] | None = None,
) -> None:
    """Verifies that outer test folds partition all prompts without overlap across folds."""
    seen_test_keys: set[tuple[str, str]] = set()
    for fold_idx, split in enumerate(folds):
        fold_test = {(ds, q) for ds, _, q in split.test_items}
        overlap = seen_test_keys & fold_test
        if overlap:
            raise ValueError(
                f"Outer test overlap in fold {fold_idx}: {len(overlap)} prompts repeated."
            )
        seen_test_keys |= fold_test
    if expected_prompt_keys is not None and seen_test_keys != expected_prompt_keys:
        raise ValueError(
            f"Nested CV outer test union mismatch: got {len(seen_test_keys)}, "
            f"expected {len(expected_prompt_keys)}."
        )
