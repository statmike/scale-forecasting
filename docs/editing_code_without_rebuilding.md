# Editing code without rebuilding the image

Slow container rebuilds are the most common drag on forecasting iteration. In `scale-forecasting`, you never rebuild or re-push a container image just to test a Python code change.

> **The runtime image holds dependencies, not your code.** Edit a model, an engine, or the worker under `src/` and the *next run picks it up* automatically.

This separation is an explicit contract guarded by `tests/unit/test_code_delivery.py` so it cannot silently regress. The diagram below shows how the frozen dependency layer and the live code layer meet at runtime.

```mermaid
flowchart TD
    subgraph Frozen["1. Frozen Dependency Layer (Built per Lock Change)"]
        direction TB
        Lock["pyproject.toml + uv.lock"]
        Img["Shared Runtime Container (/opt/venv)<br/>+ Packed Venv Archive"]
        Lock --> Img
    end

    subgraph Live["2. Live Code Layer (Shipped on Every Submit)"]
        direction TB
        Src["Local src/scale_forecasting/"]
        Del["code_delivery.py<br/>(Zips & stages current src/)"]
        Src --> Del
    end

    subgraph Targets["3. Cloud Workers (Dependencies + Live Code)"]
        DP["Dataproc Serverless / Cluster<br/>(python_file_uris .zip)"]
        Ray["Ray on Vertex &amp; Ray on GKE<br/>(runtime_env.working_dir)"]
        Vtx["Vertex CustomJob · GCE Single-VM<br/>GKE Indexed Job · Vertex AutoML<br/>(--code-uri / SF_CODE_ZIP_URI)"]
    end

    Img --> DP & Ray & Vtx
    Del --> DP & Ray & Vtx
```

## Why the image doesn't carry your code

The shared runtime image (`docker/Dockerfile`) has one job: install the locked dependencies from `requirements.txt`. It never copies `src/` and never runs `pip install` on this package.

Because the image only contains Python, Spark/Ray, and the modeling libraries, it stays frozen until you add, remove, or bump a dependency. Your code is packaged fresh at submit time on every run. The table below maps how each runtime delivers `src/` to workers.

| Runtime | How your `src/` reaches the workers |
| :--- | :--- |
| **Dataproc (Spark)** | `submit_batch` zips `src/`, uploads it to the code bucket, and passes it on the batch's `python_file_uris`. A tiny Cloud Storage shim acts as `__main__` and imports your code from the zip. |
| **Ray on Vertex & Ray on GKE** | `code_delivery.build_runtime_env` ships `src/` as the job's `runtime_env.working_dir`, so every Ray worker imports the code you just submitted. |
| **Vertex AI CustomJob & Compute Engine (GCE) Single-VM** | `vertex_submit.submit_vertex_job` and `submit_gce_job` zip `src/` and upload both `scale_forecasting.zip` and `vertex_entry.py` to the code bucket. Each container starts `/opt/venv/bin/python`, downloads both files from Cloud Storage, prepends the zip to `sys.path`, and imports `scale_forecasting` live. |
| **Google Kubernetes Engine (GKE) Indexed Job (`gke_mode="job"`)** | `gke_submit.submit_gke_job` stages `scale_forecasting.zip` and `vertex_entry.py` to the code bucket. Each indexed pod downloads them on startup and imports `scale_forecasting` live without an image rebuild. |
| **Vertex AI AutoML (`vertex_automl`)** | `automl_submit.submit_automl_job` runs the `automl_engine` orchestrator straight from `src/` (or via `--code-uri` when dispatched in a container) to compile and submit the managed Vertex AI Tabular Workflow or AutoML Training Job. |
| **The seed job** | Uses the same pattern: Terraform's `seed` module zips `src/` and passes it on `python_file_uris`. |

Across every runtime, the container image is the *environment* and `src/` is the *cargo*. Keeping those two layers separate keeps iteration fast.

## The loop you actually use

To test a model or worker edit on cloud compute, edit the file and submit immediately — no container build step sits in between:

```bash
# 1. Edit any file under src/ — a model, the worker, or an engine. No build step.
$EDITOR src/scale_forecasting/models/theta.py

# 2. Run it. The submit helper zips your current src/ and ships it.
python -m scale_forecasting.submit --config configs/explode_demo.json

# 3. Inspect the leaderboard in BigQuery, iterate, and repeat.
```

Notebooks follow the same rule. Because the bootstrap cell skips installation when `scale_forecasting` already imports from your working tree, restarting the kernel is all it takes after a local edit.

**Verify it yourself:** Change a default in `models/theta.py` and submit a run. Your metrics move without running `docker build`, Cloud Build, or pushing a new image.

## When you *do* rebuild the image

You only rebuild the runtime container when **dependencies** change:

- Add or remove a library, or bump a version constraint in `pyproject.toml`, re-lock `docker/requirements.txt` (`make lock`), and trigger a rebuild. Cloud Build is content-addressed on `docker/`, so it only builds when `Dockerfile` or the exported lockfile actually changes.

A pure Python edit under `src/` never needs a rebuild. If you ever find yourself rebuilding the image to pick up a code change, verify that `src/` has not been baked into the image — `tests/unit/test_code_delivery.py` is specifically designed to catch that regression.

## Why this matters

Decoupling code from dependencies pays off in three ways:

- **Fast iteration:** Testing a code change costs a quick submit rather than a multi-minute image build and push.
- **One image, many code revisions:** The entire team shares a single cached dependency image, and no per-experiment container tags pile up in Artifact Registry.
- **Intact reproducibility:** Every `RunConfig` is staged verbatim to Cloud Storage (`--config-uri`) and logged to BigQuery, so the exact configuration that produced each run stays recorded independently of the image.
