"""Generate clean routing-focused paper figures from recorded Stage 1-3 outputs.

Run from the LLMRouterBench root:
    python -m centroid_router.benchmarks.plot_results
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_DIR / "outputs"
ASSETS_DIR = PROJECT_DIR / "assets"

C_CENTROID = "#0072B2"
C_AV_NORM = "#009E73"
C_AV_RAW = "#CC79A7"
C_ROUTELLM = "#D55E00"
C_TEXTMF = "#56B4E9"
C_KNN = "#E69F00"
C_AV_FIXED = "#7F7F7F"
C_HULL = "#4D5660"

MODEL_SHORT = {
    "gpt-5": "GPT-5",
    "gemini-2.5-pro": "Gemini 2.5 Pro",
    "claude-sonnet-4": "Claude Sonnet 4",
    "glm-4.6": "GLM-4.6",
    "deepseek-r1-0528": "DeepSeek R1",
    "qwen3-235b-a22b-thinking-2507": "Qwen3 235B Thinking",
    "gemini-2.5-flash": "Gemini 2.5 Flash",
    "kimi-k2-0905": "Kimi K2",
    "intern-s1": "Intern-S1",
    "deepseek-v3.1-terminus": "DeepSeek V3.1",
    "qwen3-235b-a22b-2507": "Qwen3 235B",
    "deepseek-v3-0324": "DeepSeek V3",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "grid.color": "#e0e0e0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})


def _setup_axes(ax: plt.Axes, *, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, alpha=0.85)
    ax.set_axisbelow(True)


def _read_csv_floats(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def _upper_convex_hull(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Computes upper monotone convex hull (non-dominated + convex envelope) over (cost, acc) pairs."""
    pts = sorted(set(points), key=lambda p: (p[0], -p[1]))
    # Keep running strict upper Pareto points first
    frontier: list[tuple[float, float]] = []
    best_y = -1e18
    for x, y in pts:
        if y > best_y:
            frontier.append((x, y))
            best_y = y

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    hull: list[tuple[float, float]] = []
    for p in frontier:
        while len(hull) >= 2 and _cross(hull[-2], hull[-1], p) >= 0:
            hull.pop()
        hull.append(p)
    return hull


def _pareto_frontier(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    pts = sorted(points, key=lambda p: (p[0], -p[1]))
    out: list[tuple[float, float]] = []
    best_y = -1e18
    for x, y in pts:
        if y > best_y:
            out.append((x, y))
            best_y = y
    return out


def plot_pareto_frontier(out_dir: Path = OUTPUTS_DIR, assets_dir: Path = ASSETS_DIR) -> Path:
    """RouterBench-style Pareto frontier on untouched 20% Test vs all 12 single LLMs & Zero-Router hull."""
    s3 = json.loads((out_dir / "stage3_final_test_flagship.json").read_text(encoding="utf-8"))
    cm = s3["test_baselines"]["candidate_models"]
    single_pts = {m: (v["test_total_cost"], 100.0 * v["test_acc"]) for m, v in cm.items()}
    hull = _upper_convex_hull(list(single_pts.values()))

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    _setup_axes(ax)

    # Zero-Router hull + gain fill above it
    hx = [p[0] for p in hull]
    hy = [p[1] for p in hull]
    ax.plot(hx, hy, color=C_HULL, linestyle="--", linewidth=1.3, label="Zero-Router (single-LLM hull)", zorder=3)
    ax.fill_between(hx, hy, 72.0, color="#eef5fb", alpha=0.55, zorder=1)

    # 12 individual candidate models
    sx = [p[0] for p in single_pts.values()]
    sy = [p[1] for p in single_pts.values()]
    ax.scatter(sx, sy, color="#9aa4b2", edgecolor="#4d5660", linewidth=0.7, s=36, zorder=4, label="Individual LLMs (12)")

    single_offsets = {
        "deepseek-v3-0324": (-2, 8),
        "intern-s1": (5, -8),
        "qwen3-235b-a22b-2507": (-6, 11),
        "deepseek-v3.1-terminus": (5, -5),
        "kimi-k2-0905": (5, -4),
        "qwen3-235b-a22b-thinking-2507": (5, 3),
        "deepseek-r1-0528": (-26, 7),
        "claude-sonnet-4": (5, -5),
        "gpt-5": (5, -10),
        "gemini-2.5-pro": (-72, 6),
    }
    for m, (dx, dy) in single_offsets.items():
        x, y = single_pts[m]
        ax.annotate(MODEL_SHORT[m], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color="#404852")

    # Evaluated routers on untouched 20% test
    r = s3["routers"]
    cost_routers = [
        ("CentroidRouter", C_CENTROID, "o"),
        ("AvengersPro (norm)", C_AV_NORM, "s"),
        ("AvengersPro", C_AV_RAW, "P"),
        ("RouteLLM (MF)", C_ROUTELLM, "D"),
    ]
    all_router_pts: list[tuple[float, float]] = []
    for name, color, marker in cost_routers:
        pa = (r[name]["op_acc"]["total_cost"], 100.0 * r[name]["op_acc"]["acc"])
        ps = (r[name]["op_save"]["total_cost"], 100.0 * r[name]["op_save"]["acc"])
        all_router_pts.extend([pa, ps])
        ax.scatter([pa[0]], [pa[1]], color=color, marker=marker, s=62, zorder=6, label=name)
        ax.scatter([ps[0]], [ps[1]], facecolors="white", edgecolors=color, linewidth=1.7, marker=marker, s=62, zorder=6)

    acc_only = [
        ("EmbedLLM (TextMF)", C_TEXTMF, "^"),
        ("EmbedLLM (kNN-131)", C_KNN, "v"),
        ("Avengers (top_k=3)", C_AV_FIXED, "X"),
    ]
    for name, color, marker in acc_only:
        pt = (r[name]["op_acc"]["total_cost"], 100.0 * r[name]["op_acc"]["acc"])
        all_router_pts.append(pt)
        ax.scatter([pt[0]], [pt[1]], color=color, marker=marker, s=56, zorder=6, label=name)

    # Empirical Pareto envelope across all evaluated routers
    p_front = _pareto_frontier(all_router_pts)
    ax.plot(
        [p[0] for p in p_front],
        [p[1] for p in p_front],
        color=C_CENTROID,
        linestyle="-",
        linewidth=1.5,
        alpha=0.85,
        zorder=5,
        label="Router Pareto frontier",
    )

    # Dataset Oracle ceiling
    ds_oracle = 100.0 * s3["test_baselines"]["test_dataset_oracle_acc"]
    ax.axhline(ds_oracle, color="#8a8f98", linestyle=":", linewidth=1.0, zorder=2, label=f"Dataset Oracle ({ds_oracle:.2f}%)")

    # Operating-point marker legend cue
    ax.scatter([], [], color="#555555", marker="o", s=42, label="Max-Acc (filled)")
    ax.scatter([], [], facecolors="white", edgecolors="#555555", linewidth=1.5, marker="o", s=42, label="Cost-Save (hollow)")

    ax.set_xlim(-2.0, 162.0)
    ax.set_ylim(40.0, 72.2)
    ax.set_xlabel("Total Cost ($)")
    ax.set_ylabel("Macro Accuracy (%)")
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.94, edgecolor="#dddddd")

    fig.tight_layout()
    out_path = assets_dir / "pareto_frontier.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cv_pareto_comparison(out_dir: Path = OUTPUTS_DIR, assets_dir: Path = ASSETS_DIR) -> Path:
    """Normalized cost (% of GPT-5) Pareto curves across 51 sweeps on 5-fold Dev CV."""
    s1 = json.loads((out_dir / "stage1_dev_cv_flagship.json").read_text(encoding="utf-8"))
    cm = s1["cv_baselines"]["candidate_models"]
    gpt5_acc = 100.0 * s1["cv_baselines"]["mean_val_best_single_acc"]
    gpt5_cost = s1["cv_baselines"]["total_val_best_single_cost"]

    hull = _upper_convex_hull([
        (100.0 * v["total_val_cost"] / gpt5_cost, 100.0 * v["mean_val_acc"])
        for v in cm.values()
        if v["total_val_cost"] <= gpt5_cost * 1.05
    ])

    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    _setup_axes(ax)

    # Pareto win quadrant: cheaper than GPT-5 & better accuracy than GPT-5
    ax.axvspan(0.0, 100.0, ymin=(gpt5_acc - 51.0) / (70.0 - 51.0), ymax=1.0, color="#eef8f2", alpha=0.8, zorder=1)
    ax.axvline(100.0, color="#777777", linestyle=":", linewidth=0.9, zorder=2)
    ax.axhline(gpt5_acc, color="#777777", linestyle=":", linewidth=0.9, zorder=2)
    ax.text(4.0, 68.7, "Cheaper & more accurate than GPT-5", fontsize=8.3, color="#236b4b")

    ax.plot(
        [p[0] for p in hull],
        [p[1] for p in hull],
        color=C_HULL,
        linestyle="--",
        linewidth=1.3,
        label="Zero-Router (single-LLM hull)",
        zorder=3,
    )

    series = [
        ("CentroidRouter (51 λ)", "stage1_cv_centroid_flagship.csv", C_CENTROID, 2.0, 0.0021209508879201904, 0.07543120063354615, "o"),
        ("AvengersPro (norm) (51 w)", "stage1_cv_avengerspro_norm_flagship.csv", C_AV_NORM, 1.7, 0.94, 0.58, "s"),
        ("AvengersPro (51 w)", "stage1_cv_avengerspro_flagship.csv", C_AV_RAW, 1.5, 0.94, 0.58, "P"),
        ("RouteLLM (MF, ep=38) (51 τ)", "stage2_cv_routellm_tau_flagship.csv", C_ROUTELLM, 1.7, 0.46, 0.68, "D"),
    ]

    for label, fname, color, lw, p_acc, p_save, marker in series:
        rows = _read_csv_floats(out_dir / fname)
        front = _pareto_frontier([
            (100.0 * r["total_val_cost"] / gpt5_cost, 100.0 * r["mean_val_acc"])
            for r in rows
        ])
        ax.plot([p[0] for p in front], [p[1] for p in front], color=color, linewidth=lw, label=label, zorder=4)

        ra = min(rows, key=lambda r: abs(r["param"] - p_acc))
        rs = min(rows, key=lambda r: abs(r["param"] - p_save))
        ax.scatter(
            [100.0 * ra["total_val_cost"] / gpt5_cost],
            [100.0 * ra["mean_val_acc"]],
            color=color,
            marker=marker,
            s=46,
            zorder=6,
        )
        ax.scatter(
            [100.0 * rs["total_val_cost"] / gpt5_cost],
            [100.0 * rs["mean_val_acc"]],
            facecolors="white",
            edgecolors=color,
            linewidth=1.5,
            marker=marker,
            s=46,
            zorder=6,
        )

    ax.scatter([100.0], [gpt5_acc], color="#222222", marker="*", s=120, zorder=7, label="GPT-5 (100% cost baseline)")
    ax.scatter([], [], color="#555555", marker="o", s=40, label="Max-Acc (filled)")
    ax.scatter([], [], facecolors="white", edgecolors="#555555", linewidth=1.4, marker="o", s=40, label="Cost-Save (hollow)")

    ax.set_xlim(0.0, 118.0)
    ax.set_ylim(51.0, 70.0)
    ax.set_xlabel("Cost Relative to GPT-5 (%)")
    ax.set_ylabel("Macro Accuracy (%)")
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.94, edgecolor="#dddddd")

    fig.tight_layout()
    out_path = assets_dir / "cv_pareto_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_lambda_traffic_distribution(out_dir: Path = OUTPUTS_DIR, assets_dir: Path = ASSETS_DIR) -> Path:
    """100% stacked area chart showing how CentroidRouter traffic shifts across models with lambda."""
    rows = _read_csv_floats(out_dir / "stage1_centroid_lambda_traffic_flagship.csv")
    lam_zero_x = 5e-4
    xs = np.array([lam_zero_x if r["lambda"] == 0.0 else r["lambda"] for r in rows])
    totals = np.array([r["n_total"] for r in rows])

    # Stack bottom -> top from costliest frontier models to cheapest open-weight models
    ordered_bands = [
        ("gpt-5", "GPT-5 ($0.033/q)", "#1b4965"),
        ("gemini-2.5-pro", "Gemini 2.5 Pro ($0.062/q)", "#457b9d"),
        ("deepseek-r1-0528", "DeepSeek R1 ($0.016/q)", "#e76f51"),
        ("qwen3-235b-a22b-thinking-2507", "Qwen3 235B Thinking ($0.010/q)", "#e9c46a"),
        ("kimi-k2-0905", "Kimi K2 ($0.004/q)", "#9b5de5"),
        ("deepseek-v3.1-terminus", "DeepSeek V3.1 ($0.002/q)", "#2a9d8f"),
        ("qwen3-235b-a22b-2507", "Qwen3 235B ($0.002/q)", "#52b788"),
        ("deepseek-v3-0324", "DeepSeek V3 ($0.001/q)", "#b7e4c7"),
    ]
    major_keys = {m for m, _, _ in ordered_bands}
    minor_keys = [k for k in rows[0] if k not in ("lambda", "n_total") and k not in major_keys]

    ys = [100.0 * np.array([r[m] for r in rows]) / totals for m, _, _ in ordered_bands]
    labels = [lbl for _, lbl, _ in ordered_bands]
    colors = [col for _, _, col in ordered_bands]

    minor_pct = 100.0 * np.array([sum(r[m] for m in minor_keys) for r in rows]) / totals
    ys.append(minor_pct)
    labels.append("Other mid/budget (Claude/GLM/Flash/Intern)")
    colors.append("#ced4da")

    fig, ax = plt.subplots(figsize=(9.4, 4.7))
    ax.stackplot(xs, ys, labels=labels, colors=colors, edgecolor="white", linewidth=0.35, alpha=0.95)

    lam_acc = 0.0021209508879201904
    lam_save = 0.07543120063354615
    ax.axvline(lam_acc, color="#111111", linestyle="--", linewidth=1.2)
    ax.axvline(lam_save, color="#111111", linestyle="-.", linewidth=1.2)
    ax.text(lam_acc * 1.15, 90.0, "Max-Acc\n(λ=0.0021)", fontsize=8.0, color="#111111", bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.78})
    ax.text(lam_save * 1.15, 90.0, "Cost-Save\n(λ=0.0754)", fontsize=8.0, color="#111111", bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.78})

    ax.set_xscale("log")
    ax.set_xlim(lam_zero_x, 10.0)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks([lam_zero_x, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
    ax.set_xticklabels(["0", "1e-3", "1e-2", "1e-1", "1", "10"])
    ax.set_xlabel("Cost Penalty λ")
    ax.set_ylabel("Query Traffic Share (%)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Reverse legend order to match top-to-bottom visual stacking
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8.0)

    fig.tight_layout()
    out_path = assets_dir / "lambda_traffic_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_router_model_utilization(out_dir: Path = OUTPUTS_DIR, assets_dir: Path = ASSETS_DIR) -> Path:
    """Bubble utilization matrix comparing model shares across routers in Max-Acc vs Cost-Save on Test."""
    s3 = json.loads((out_dir / "stage3_final_test_flagship.json").read_text(encoding="utf-8"))
    cm = s3["test_baselines"]["candidate_models"]
    n_test = s3["test_baselines"]["n_test_prompts"]
    r = s3["routers"]

    strategies = [
        ("Centroid\nMax-Acc", r["CentroidRouter"]["op_acc"]["chosen_counts"], C_CENTROID),
        ("AvengersPro(n)\nMax-Acc", r["AvengersPro (norm)"]["op_acc"]["chosen_counts"], C_AV_NORM),
        ("EmbedLLM\nTextMF", r["EmbedLLM (TextMF)"]["op_acc"]["chosen_counts"], C_TEXTMF),
        ("RouteLLM\nMax-Acc", r["RouteLLM (MF)"]["op_acc"]["chosen_counts"], C_ROUTELLM),
        ("Centroid\nCost-Save", r["CentroidRouter"]["op_save"]["chosen_counts"], C_CENTROID),
        ("AvengersPro(n)\nCost-Save", r["AvengersPro (norm)"]["op_save"]["chosen_counts"], C_AV_NORM),
        ("RouteLLM\nCost-Save", r["RouteLLM (MF)"]["op_save"]["chosen_counts"], C_ROUTELLM),
    ]

    # Sort models by standalone test total cost (descending: costliest at top)
    active_models = [
        m
        for m, _ in sorted(cm.items(), key=lambda x: x[1]["test_total_cost"], reverse=True)
        if any(counts.get(m, 0) / n_test >= 0.004 for _, counts, _ in strategies)
    ]

    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    _setup_axes(ax, grid_axis="both")

    for col_idx, (_, counts, color) in enumerate(strategies):
        for row_idx, model in enumerate(active_models):
            y_pos = len(active_models) - 1 - row_idx
            pct = 100.0 * counts.get(model, 0) / n_test
            if pct < 0.2:
                continue
            size = 24.0 + pct * 11.5
            ax.scatter([col_idx], [y_pos], s=size, color=color, alpha=0.88, edgecolors="#222222", linewidth=0.5, zorder=4)
            txt = f"{pct:.0f}%" if pct >= 9.5 else f"{pct:.1f}%"
            if pct >= 28.0:
                ax.text(col_idx, y_pos, txt, va="center", ha="center", fontsize=7.6, color="white", fontweight="bold", zorder=5)
            else:
                dx = 0.14 + 0.0022 * pct
                ax.text(col_idx + dx, y_pos, txt, va="center", ha="left", fontsize=7.5, color="#222222", zorder=5)

    # Clean divider separating Max-Acc strategies from Cost-Save strategies
    ax.axvline(3.5, color="#555555", linestyle="--", linewidth=1.0, zorder=3)
    ax.text(1.5, len(active_models) - 0.15, "Max-Accuracy Mode", ha="center", va="bottom", fontsize=9.0, style="italic", color="#333333")
    ax.text(5.0, len(active_models) - 0.15, "Cost-Saving Mode", ha="center", va="bottom", fontsize=9.0, style="italic", color="#333333")

    y_labels = [
        f"{MODEL_SHORT[m]} (${cm[m]['test_total_cost']:.1f})" for m in reversed(active_models)
    ]
    ax.set_yticks(np.arange(len(active_models)))
    ax.set_yticklabels(y_labels)
    ax.set_xticks(np.arange(len(strategies)))
    ax.set_xticklabels([s[0] for s in strategies])
    ax.set_xlim(-0.5, len(strategies) - 0.15)
    ax.set_ylim(-0.6, len(active_models) + 0.25)

    fig.tight_layout()
    out_path = assets_dir / "router_model_utilization.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_charts(out_dir: Path = OUTPUTS_DIR, assets_dir: Path = ASSETS_DIR) -> list[Path]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_pareto_frontier(out_dir, assets_dir),
        plot_cv_pareto_comparison(out_dir, assets_dir),
        plot_lambda_traffic_distribution(out_dir, assets_dir),
        plot_router_model_utilization(out_dir, assets_dir),
    ]


def main() -> None:
    for path in generate_all_charts():
        print(f"Generated {path}")


if __name__ == "__main__":
    main()
