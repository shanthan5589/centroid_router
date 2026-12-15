from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from .baselines import DEFAULT_EMBED_MODEL, load_or_build_pool_embeddings
from .data_loader import MetricTable, POOL_CONFIG_FILES, QueryItem, SplitData
from .router import CentroidRouter, CostNormMode


DEFAULT_ARTIFACT_PATH = (
    PROJECT_DIR / "centroid_router" / "artifacts" / "flagship_k32.npz"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit CentroidRouter on LLMRouterBench data and export a standalone .npz artifact."
    )
    parser.add_argument("--pool", choices=["flagship", "small"], default="flagship")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--num-centroids", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cost-norm", choices=["global", "cluster"], default="global")
    parser.add_argument(
        "--split-ratio",
        type=float,
        default=1.0,
        help="Fraction of prompts to fit on (default 1.0 = full pool; use <1.0 to match a held-out split).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_DIR / "outputs",
        help="Directory holding pool_embs_<pool>.npz caches.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ARTIFACT_PATH,
        help="Destination path for the standalone .npz router artifact.",
    )
    return parser.parse_args()


def _coerce_score(val: Any) -> float:
    if val is None:
        return 0.0
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return 0.0
    return parsed if math.isfinite(parsed) else 0.0


def _coerce_cost(val: Any) -> float:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0.0
    parsed = float(val)
    if not math.isfinite(parsed) or parsed < 0.0:
        return 0.0
    return parsed


def _load_raw_pool_records(pool: str) -> tuple[Any, list[Any], list[str]]:
    from baselines.data_loader import BaselineDataLoader

    config_path = POOL_CONFIG_FILES[pool]
    loader = BaselineDataLoader(config_path=str(config_path))
    if not loader.results_dir.is_absolute():
        loader.results_dir = REPO_ROOT / loader.results_dir

    all_records = []
    for rec in loader.load_records_iter():
        rec.raw_output = None
        rec.prediction = ""
        rec.ground_truth = ""
        rec.origin_query = ""
        all_records.append(rec)
    if not all_records:
        raise RuntimeError(f"No records loaded for pool='{pool}' using {config_path}")

    models = sorted({r.model_name for r in all_records})
    return loader, all_records, models


def _pack_raw_records(
    records: Sequence[Any],
    models: Sequence[str],
    start_uid: int,
    scores: MetricTable,
    costs: MetricTable,
) -> tuple[list[QueryItem], set[str], int]:
    grouped: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for rec in records:
        grouped[(rec.dataset_id, rec.prompt)].append(rec)

    rows = [
        (ds_key, min(r.record_index for r in recs), prompt, recs)
        for (ds_key, prompt), recs in grouped.items()
    ]
    rows.sort(key=lambda row: (row[0], row[1]))

    items: list[QueryItem] = []
    datasets_seen: set[str] = set()
    uid = start_uid
    for ds_key, _, prompt, recs in rows:
        datasets_seen.add(ds_key)
        rec_by_model = {r.model_name: r for r in recs}
        for model in models:
            rec = rec_by_model.get(model)
            scores[ds_key][model][uid] = _coerce_score(rec.score) if rec is not None else 0.0
            costs[ds_key][model][uid] = _coerce_cost(rec.cost) if rec is not None else 0.0
        items.append((ds_key, uid, prompt if isinstance(prompt, str) else str(prompt)))
        uid += 1

    return items, datasets_seen, uid


def _build_raw_split(
    loader: Any, all_records: list[Any], models: list[str], split_ratio: float, seed: int
) -> SplitData:
    scores: MetricTable = defaultdict(lambda: defaultdict(dict))
    costs: MetricTable = defaultdict(lambda: defaultdict(dict))
    if split_ratio >= 1.0:
        items, datasets_seen, _ = _pack_raw_records(all_records, models, 0, scores, costs)
        return SplitData(
            datasets=sorted(datasets_seen),
            models=models,
            train_items=items,
            test_items=[],
            scores=scores,
            costs=costs,
        )

    train_records, test_records = loader.split_by_dataset_then_prompt(
        list(all_records), train_ratio=split_ratio, random_seed=seed, ood_datasets=[]
    )
    train_items, _, next_uid = _pack_raw_records(train_records, models, 0, scores, costs)
    test_items, test_ds, _ = _pack_raw_records(test_records, models, next_uid, scores, costs)
    return SplitData(
        datasets=sorted(test_ds),
        models=models,
        train_items=train_items,
        test_items=test_items,
        scores=scores,
        costs=costs,
    )


def main() -> None:
    args = parse_args()
    loader, all_records, models = _load_raw_pool_records(args.pool)
    split = _build_raw_split(loader, all_records, models, args.split_ratio, args.seed)

    prompt_to_emb = load_or_build_pool_embeddings(
        args.pool, all_records, args.embed_model, args.cache_dir
    )
    train_embs = np.asarray([prompt_to_emb[text] for text in split.train_texts], dtype=np.float64)

    cost_norm: CostNormMode = args.cost_norm
    router = CentroidRouter(
        num_centroids=args.num_centroids, seed=args.seed, cost_norm=cost_norm
    ).fit(split, train_embs)

    out_path = router.save(
        args.output,
        embed_model=args.embed_model,
        extra_meta={
            "pool": args.pool,
            "split_ratio": float(args.split_ratio),
            "train_queries": len(split.train_items),
            "datasets": split.datasets,
        },
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"Exported standalone artifact to {out_path} ({size_kb:.1f} KiB) "
        f"| pool={args.pool} | queries={len(split.train_items)} | models={len(models)}"
    )


if __name__ == "__main__":
    main()
