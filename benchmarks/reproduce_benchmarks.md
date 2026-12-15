## Reproducing the Benchmark

Run from the parent `LLMRouterBench` directory (embeddings cache automatically on first run; neural routers use CUDA when available):

```bash
# Stage 1: Build shared 80/20 split and run 5-fold Dev CV (stops before RouteLLM threshold sweep)
python -m centroid_router.benchmarks.dev_cv_benchmark --stage 1 --pool flagship

# Stage 2: Sweep 51 RouteLLM thresholds on cached Stage 1 predictions at epoch 38
python -m centroid_router.benchmarks.dev_cv_benchmark --stage 2 --pool flagship --routellm-epoch 38

# Stage 3: Train on full 80% Dev split and evaluate once on untouched 20% Test split
python -m centroid_router.benchmarks.dev_cv_benchmark --stage 3 --pool flagship \
  --routellm-epoch 38 --routellm-tau-acc 0.46 --routellm-tau-save 0.68 --embedllm-epoch 7 \
  --centroid-lam-acc 0.0021209508879201904 --centroid-lam-save 0.07543120063354615 \
  --avengers-norm-w-acc 0.94 --avengers-norm-w-save 0.58 \
  --avengers-w-acc 0.94 --avengers-w-save 0.58

# Regenerate the 4 figures in assets/
python -m centroid_router.benchmarks.plot_results

# Run unit tests
python -m unittest discover -s centroid_router/tests -t . -v
```

Saved CSV/JSON tables live in [outputs](../outputs/), generated plots live in [assets](../assets/), and [`export_artifact.py`](export_artifact.py) builds the live serving router artifact separately.