# Welcome to `scale-forecasting` in Google Cloud Shell

This interactive tutorial walks you through **`scale-forecasting`**, a declarative, multi-runtime time-series forecasting platform for Google Cloud. From a single `RunConfig` JSON file, the platform orchestrates **37 models** across **5 model families**, **21 evaluation metrics**, and **7 compute runtimes**.

You will complete three steps in about 5 minutes:
1. **Step 1 (No Google Cloud Account Required):** Install the pure offline core, probe your environment, and run a local backtest in the playground.
2. **Step 2 (No Google Cloud Account Required):** Validate a multi-family `RunConfig`, inspect its deterministic content-addressed `run_id` and per-family Directed Acyclic Graph (DAG), and test the built-in Model Context Protocol (MCP) server.
3. **Step 3 (Optional Cloud Run):** Connect your Google Cloud project to run preflight health and feasibility checks against BigQuery.

---

## Step 1: Install & Run the Offline Model Playground

Before touching any cloud resources, you can fit models and verify metrics in local memory. Create a virtual environment and install the core package:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

Next, run the built-in environment probe to see which Python extras and model libraries are active in Cloud Shell:

```bash
python -m scale_forecasting.agent_surfaces --probe-env
```

Now fit a real forecasting model (`holtwinters`) on deterministic synthetic data with a 3-fold expanding-window backtest. This runs entirely on your local CPU with zero cloud credentials:

```bash
python -m scale_forecasting.playground --model holtwinters --horizon 14 --backtest
```

**What good looks like:** The command prints `status: ok`, a 14-step forecast window, and all 21 evaluation metrics (including Weighted Absolute Percentage Error (WAPE) and prediction interval coverage).

You can also list all 37 registered models and see which ones are installed in your active environment:

```bash
python -m scale_forecasting.playground --list
```

---

## Step 2: Dry-Run a Multi-Family `RunConfig` & Test the Built-In MCP Server

Every cloud or local pipeline starts with a declarative `RunConfig` JSON file validated against [`docs/schemas/run_config.schema.json`](./docs/schemas/run_config.schema.json). Previewing a config offline lets you verify the deterministic `run_id`, model-family split, and estimated cell count before spending any cloud compute.

Run an offline dry-run of [`configs/ensemble_demo.json`](./configs/ensemble_demo.json):

```bash
python -m scale_forecasting.main --config configs/ensemble_demo.json --dry-run
```

**What good looks like:** The output displays a deterministic `<slug>-<12hex>` `run_id`, each parallel family node in the Directed Acyclic Graph (DAG), and the total `(series, model)` cell fan-out.

You can also emit a self-contained Cloud Composer 3 / Apache Airflow DAG (`dag_<run_id>.py`) offline with surgical cell-repair (`--with-retry`) wired in:

```bash
python -m scale_forecasting.main --config configs/ensemble_demo.json --emit-airflow --with-retry
```

### Connect Google Antigravity (`agy` CLI & IDE), Claude Code, or Any MCP Agent

This repository ships ready-to-use Model Context Protocol (MCP) and agent skill manifests ([`.agents/skills.json`](./.agents/skills.json), [`plugin.json`](./plugin.json), [`mcp_config.json`](./mcp_config.json), [`.mcp.json`](./.mcp.json), and [`skills/scale-forecasting/SKILL.md`](./skills/scale-forecasting/SKILL.md)). Probe the built-in MCP server (`scale_forecasting.mcp`, 14 tools) directly from Cloud Shell:

```bash
python -m scale_forecasting.mcp --probe-env
```

You can also launch Google Antigravity (`agy` CLI) or register the MCP server in Claude Code:

```bash
# Google Antigravity CLI (auto-discovers .agents/skills/ & AGENTS.md):
agy

# Claude Code (auto-discovers .mcp.json at repo root, or register globally):
claude mcp add scale-forecasting -- python3 -m scale_forecasting.mcp
```

---

## Step 3: Optional — Connect Google Cloud & Run Live Preflight Checks

When you are ready to run forecasts against BigQuery and Google Cloud compute runtimes (`spark`, `ray`, `vertex`, `gce`, `gke`, `vertex_automl`, `bigquery`), install the `[gcp]` extra. It adds all Google Cloud client libraries in one step:

```bash
pip install -e ".[gcp]"
```

If you have already provisioned the demo infrastructure via [`terraform/`](./terraform/README.md) (or have an existing `.env.infra` file), load your `SF_*` environment variables and run two read-only checks: `doctor` verifies BigQuery and Cloud Storage access, and `--feasibility` checks whether your source series have enough history for the configured backtest folds.

```bash
# Load SF_PROJECT_ID, SF_CONNECTION, SF_WAREHOUSE_URI from .env.infra if present:
if [ -f .env.infra ]; then
  set -a && source .env.infra && set +a
  python -m scale_forecasting.registry.ops doctor
  python -m scale_forecasting.main --config configs/ensemble_demo.json --dry-run --feasibility
else
  echo "No .env.infra found yet. See docs/getting_started.md or terraform/README.md to provision a demo project."
fi
```

**What good looks like:** `doctor` reports `OK` for dataset, connection, and bucket checks, and `--feasibility` prints fold-survival percentages and an approximate duration and cost band before any job launches.

---

## Next Steps

<walkthrough-conclusion-trophy></walkthrough-conclusion-trophy>

- **Full Documentation Site:** <https://statmike.github.io/scale-forecasting/>
- **AI Agents, Skills & MCP Guide:** [`docs/agent_and_mcp_guide.md`](./docs/agent_and_mcp_guide.md)
- **Interactive Notebooks (`00`–`12`):** [`notebooks/README.md`](./notebooks/README.md)
- **Choosing a Runtime:** [`docs/choosing_a_runtime.md`](./docs/choosing_a_runtime.md)
