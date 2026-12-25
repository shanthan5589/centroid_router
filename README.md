# CentroidRouter

CentroidRouter routes each prompt to an LLM by balancing answer quality and cost. It uses K-Means clustering algorithm and cosine similarity to route incoming prompts to the most suitable model while optimizing for both performance and cost. Uses [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench) for evaluation and benchmarking.

## Results at a glance

Evaluated on the flagship performance-and-cost pool (12 models, 10 datasets, 12,444 prompts) using a dataset-stratified 80% Development / 20% Test split, 5-fold cross-validation inside Development to evaluate different hyperparameters, and a single final evaluation on the untouched 20% Test set (2,492 prompts). Each cost-aware router is evaluated on the untouched 20% Test set in two modes (max-accuracy and cost-saving).

- **Tuned for Accuracy ($\lambda = 0.002121$):** CentroidRouter reaches **70.37%** dataset-macro accuracy (highest among all 7 routers, +5.91% over `gpt-5` alone at 66.44%, and close to the 70.66% Dataset Oracle ceiling).
- **Tuned for Cost Saving ($\lambda = 0.075431$):** CentroidRouter achieves **67.35%** accuracy (achieved more accuracy than `gpt-5`) and reducing total recorded cost by **34.23%**.

<p align="center">
  <img src="assets/pareto_frontier.png" width="800" alt="Cost-accuracy Pareto frontier on the untouched 20% Flagship Test set showing all 12 standalone models, the Zero-Router convex hull, and all 7 evaluated routers.">
</p>

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Router</th>
      <th colspan="2" align="center">Tuned for Accuracy</th>
      <th colspan="3" align="center">Tuned for Cost Saving</th>
    </tr>
    <tr>
      <th align="center">Accuracy</th>
      <th align="center">Cost</th>
      <th align="center">Accuracy</th>
      <th align="center">Cost</th>
      <th align="center">Cost Saved vs gpt-5</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>CentroidRouter</td>
      <td align="center"><strong>70.37%</strong></td>
      <td align="center">$92.67</td>
      <td align="center">67.35%</td>
      <td align="center">$54.48</td>
      <td align="center">34.23%</td>
    </tr>
    <tr>
      <td>AvengersPro (norm)</td>
      <td align="center">70.01%</td>
      <td align="center">$85.31</td>
      <td align="center">66.76%</td>
      <td align="center"><strong>$52.47</strong></td>
      <td align="center"><strong>36.65%</strong></td>
    </tr>
    <tr>
      <td>AvengersPro</td>
      <td align="center">69.65%</td>
      <td align="center">$84.41</td>
      <td align="center">67.03%</td>
      <td align="center">$57.21</td>
      <td align="center">30.93%</td>
    </tr>
    <tr>
      <td>Avengers (top-3)</td>
      <td align="center">69.60%</td>
      <td align="center">$89.80</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td>EmbedLLM (TextMF)</td>
      <td align="center">69.41%</td>
      <td align="center">$87.89</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td>EmbedLLM (kNN-131)</td>
      <td align="center">68.45%</td>
      <td align="center">$90.65</td>
      <td align="center">-</td>
      <td align="center">-</td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td>RouteLLM (MF)</td>
      <td align="center">67.39%</td>
      <td align="center">$74.86</td>
      <td align="center"><strong>67.87%</strong></td>
      <td align="center">$63.57</td>
      <td align="center">23.25%</td>
    </tr>
    <tr>
      <td>gpt-5 (best single)</td>
      <td align="center">66.44%</td>
      <td align="center">$82.83</td>
      <td align="center">66.44%</td>
      <td align="center">$82.83</td>
      <td align="center">baseline</td>
    </tr>
  </tbody>
</table>

Increasing the cost penalty $\lambda$ smoothly shifts CentroidRouter traffic away from `gpt-5` and `gemini-2.5-pro` into mid-tier reasoning and budget models.

<p align="center">
  <img src="assets/lambda_traffic_distribution.png" width="800" alt="100% stacked area chart showing how CentroidRouter shifts query share across candidate models as lambda increases from 0 to 10.">
</p>

On the held-out Test set, routers tuned for accuracy rely mostly on `gpt-5`, `gemini-2.5-pro`, and `qwen3-235b-a22b-2507`, while cost-saving configurations spread queries across mid-tier and budget models:

<p align="center">
  <img src="assets/router_model_utilization.png" width="800" alt="Bubble utilization matrix showing the share of held-out Test queries sent to each candidate model in Max-Accuracy mode versus Cost-Saving mode.">
</p>

<!-- For the full methodology, evaluation framework, and reproduction steps, see [the benchmark guide](benchmarks/README.md). -->

## How it works

1. **Fit:** Encode all $n$ training prompts into L2-normalized vectors using `BAAI/bge-small-en-v1.5`, and run K-Means ($K=32$ by default). L2-normalize the resulting cluster centroids so dot products equal cosine similarity. For each cluster $k$, compute each candidate model's average training score $\bar{s}_{k,m}$ and average training cost $\bar{c}_{k,m}$ across the prompts assigned to that cluster (falling back to global training averages if any cluster is empty).
2. **Assign:** At inference time, encode the incoming query into a unit vector and route it to the single centroid with the highest cosine similarity (argmax, with no similarity threshold rejection).
3. **Select:** Within that winning cluster $k$, pick the model with the highest net score after subtracting a normalized cost penalty scaled by $\lambda$:

   ```math
   m^*(k;\lambda) = \arg\max_m \left[\bar{s}_{k,m} - \lambda \frac{\bar{c}_{k,m}}{\text{denom}}\right]
   ```

   Higher accuracy adds to the score and higher cost subtracts from it, so argmax picks the strongest accuracy-for-the-price model in that cluster. At $\lambda=0$, selection uses accuracy alone; larger $\lambda$ penalizes cost more heavily. Because cluster statistics are stored once during `fit()`, tuning $\lambda$ only updates a $K \times M$ lookup table ($O(KM)$) without refitting K-Means.


Cost normalization (global vs. cluster): Accuracy lies in $[0, 1]$, whereas raw query costs are small dollar amounts (often fractions of a cent). Dividing $\bar{c}_{k,m}$ by a reference scale `denom` brings cost onto a scale comparable to accuracy so $\lambda$ behaves consistently. You can switch between two modes via `cost_norm` without refitting K-Means:

- **Global (default):** Divides every cluster's cost by the same constant (`global_cost_scale`, the highest model-level mean cost across the entire training split). Because all 32 clusters share the same denominator, a given $\lambda$ penalizes each dollar equally everywhere.
- **Cluster:** Divides by that specific cluster's highest model cost (`max_cost_by_cluster[k]`). This scales costs to $[0, 1]$ relative to the most expensive model in that cluster, so $\lambda$ penalizes relative cost within each cluster rather than uniform dollar cost across clusters.


## Quickstart

Requires Python 3.12+, Node.js 18+ with npm. Live chat needs a provider API key; the `/route` dry-run works without one.

### Install

```bash
git clone https://github.com/shanthan5589/centroid_router.git
cd centroid_router
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
npm install --prefix centroid_router/frontend
cp centroid_router/.env.example .env
```

Add a provider key to `.env`. The enabled routes and their key names are listed in [`models_registry.yaml`](centroid_router/models_registry.yaml).

### Start

```bash
./dev.sh
```

Open the [chat UI](http://localhost:5173) or the [API guide](http://localhost:5173/docs).

### Send a request

In a second terminal, run:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto-accurate",
    "messages": [
      {"role": "user", "content": "Explain K-Means routing in one sentence."}
    ]
  }'
```

The provider key stays on the server; this request needs no bearer token.

<details>
<summary>Windows PowerShell</summary>

From the repository root, install the dependencies and copy the example environment file:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
npm install --prefix centroid_router/frontend
Copy-Item centroid_router\.env.example .env
```

Add a provider key to `.env`, then start the backend:

```powershell
.venv\Scripts\python.exe -m uvicorn centroid_router.app:app --host 127.0.0.1 --port 8000
```

To run the web UI, start the frontend in a second terminal:

```powershell
npm --prefix centroid_router/frontend run dev -- --host 0.0.0.0
```

Use `curl.exe` from another terminal to test the API:

```powershell
curl.exe http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"auto-accurate","messages":[{"role":"user","content":"Explain K-Means routing in one sentence."}]}'
```

</details>

## License

This project is licensed under the [MIT](LICENSE). Benchmark data and third-party datasets and baselines retain their respective licenses.
