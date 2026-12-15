# Version matrix — one Python everywhere, and why

Mismatched Python or Ray versions between a client and a remote cluster are the #1 cause of serialization failures and stalled job handshakes. This page is the single source of truth for **which Python, Spark, and Ray versions run on each surface**, and **why the cloud stack stays pinned to Python 3.11**.

If you hit a `PYTHON_VERSION_MISMATCH`, a hung Ray `JobSubmissionClient` handshake, or a Dataproc runtime-version choice, start here.

## TL;DR

**Python 3.11 is the single supported version across every cloud surface** — the local `uv` kernel, the shared container image, every Dataproc batch, every Ray cluster and client, the Spark Connect session, and the Colab Enterprise template. Keeping every surface on Python 3.11 preserves four independent driver↔worker serialization boundaries.

The pin is enforced down to the **patch** level wherever `uv` builds the environment. `.python-version` locks **3.11.15** for local development, Continuous Integration (CI), the runtime container, and the Dataproc packed virtual environment. Managed services such as Colab Enterprise and Dataproc base images bring their own 3.11 patch, which is fine because pickle compatibility depends on the minor version (`3.11`).

The diagram below traces how the single `.python-version` pin flows through all four parity boundaries.

```mermaid
flowchart TD
    Pin[".python-version (3.11.15)<br/>pyproject.toml (>=3.11,<3.13 package)"]
    Pin --> Kernel["Local uv Kernel &amp;<br/>Colab Enterprise sf-main (py311)"]
    Pin --> Container["Custom Container (/opt/venv)<br/>&amp; Packed Venv Archive (3.11.15)"]
    Kernel <-->|"1. applyInPandas<br/>Pickle Parity"| Connect["Dataproc Spark Connect 2.3<br/>(Python 3.11 Workers)"]
    Kernel <-->|"2. JobSubmissionClient REST<br/>(Client >=2.52 -> Cluster 2.47.1)"| VertexRay["Vertex AI Ray Cluster<br/>(Python 3.11 / Ray 2.47.1)"]
    Container <-->|"3. Driver ↔ Executor<br/>/ Pod Parity"| Batch["Dataproc · Vertex CustomJob<br/>GCE Single-VM · GKE (Job &amp; Ray)"]
```

## The matrix

The table below lists every execution surface, its base runtime version, the **effective Python** interpreter that actually runs your code, and where that pin is set.

| Surface | Where it runs | Runtime version | Base runtime Python | **Effective Python** | Spark / Ray | How Python is set |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Project / kernel** | local `uv`, Colab `sf-main` | — | — | **3.11.15** | Ray `>=2.52` (client) | `.python-version` (`3.11.15`); Colab template PATCHed to `py311`. (`pyproject.toml` `requires-python = ">=3.11,<3.13"` is the *package's* install range, see below) |
| **Custom container** | attached to batch, Spark Connect, Vertex AI, Compute Engine (GCE) & Google Kubernetes Engine (GKE) | — | — | **3.11.15** | Spark `3.5.x` / Ray `2.61.0` | `docker/Dockerfile` — `uv` installs `3.11.15` (from `.python-version`) into `/opt/venv` on `debian:12-slim` |
| **Dataproc batch** (`explode`) | Serverless | **2.2** (default) | 3.12 | **3.11** ← *container wins* | Spark `3.5.3` | container image attached on **every** submit (`submit.py`), overriding base |
| **Vertex CustomJob · GCE Single-VM · GKE (`job` & `ray`)** | Vertex AI, GCE Container-Optimized OS (COS), GKE Autopilot/Standard | — | — | **3.11.15** | Ray `2.61.0` (when `gke_mode="ray"`) | runs `/opt/venv/bin/python` directly inside the shared runtime container image |
| **Spark Connect** (`03_spark_serverless_and_connect`, interactive) | Serverless session | **2.3** | 3.11 | **3.11** | Spark `3.5.3` | runtime `2.3` base is already `3.11` **and** container attached |
| **Ray on Vertex** (`ray_mode="vertex"`) | Vertex AI Ray cluster | Ray **2.47** | 3.11 | **3.11** | Ray `2.47.1` (cluster) | `ray_infra.py` pins `python_version="3.11"`, `ray_version="2.47"`; client uses `ray>=2.52` over REST Jobs API |
| **Vertex AI AutoML** (`vertex_automl`) | Vertex AI Pipelines & Training | Managed | Managed | **3.11.15** (launcher) / Managed (pipeline) | — | launcher runs in `3.11.15`; remote AutoML stages execute inside Google-managed Kubeflow / AutoML containers |
| **BigQuery-native** (`arima_plus`, `timesfm`) | BigQuery engine | — | — | n/a (SQL) | — | no client Python on the compute path |

> **"Effective Python" is what your code actually runs on.** For Dataproc batch jobs, the attached container replaces the base runtime's interpreter on both the driver and executors. That is why Dataproc runtime `2.2` (base `3.12`) runs Python `3.11` cleanly.

## Why 3.11 everywhere — the four parity boundaries

Whenever two Python processes exchange pickled closures or objects across a network boundary, they must share the same Python **minor** version (Python `3.11` and `3.12` bytecode are not interchangeable for `pickle`, `cloudpickle`, or `applyInPandas`). Four boundaries enforce this rule:

1. **Dataproc batch (container ↔ itself):** The attached container supplies Python for both the driver and every executor, so parity holds by construction. The base runtime's Python (`3.12` on runtime `2.2`) never executes user code.
2. **Spark Connect (Colab kernel ↔ session executors):** `applyInPandas` pickles the group-runner closure on the `sf-main` notebook kernel (`3.11`) and unpickles it on remote executors. Dataproc runtime **2.3** ships Python `3.11` workers, whereas runtime **3.0** ships Python `3.12` workers and fails with `PYTHON_VERSION_MISMATCH`. That is why `03_spark_serverless_and_connect` pins runtime `2.3`.
3. **Ray on Vertex AI (Python 3.11 cluster image + REST Jobs API):** Vertex AI offers prebuilt Ray cluster images only for a fixed catalog (`2.9.3`, `2.33.0`, `2.42.0`, `2.47.1`), and Python `3.11` is the ceiling. `ray_infra.py` defaults to `ray_version="2.47"` and `python_version="3.11"` on the cluster, while the client-side `[ray]` extra installs `ray[default]>=2.52` and submits jobs through the HTTP REST `JobSubmissionClient` over Private Service Connect Interface (PSC-I) (excluding `ray` from the remote `uv` `runtime_env` via `code_delivery._CLUSTER_PROVIDED`).
4. **Local development, Continuous Integration (CI), and Cloud Composer:** `.python-version` pins `uv` to `3.11.15`, so a developer workstation, CI runners, and Cloud Composer all resolve the same interpreter and locked dependency graph.

## The package installs on 3.11–3.12; the cloud stack runs 3.11

These are two separate contracts kept apart deliberately. `requires-python = ">=3.11,<3.13"` defines what **the Python package** supports: the pure offline layer (models, metrics, backtests, and playground) and client libraries install and run on both `3.11` and `3.12`. Every dependency in `uv.lock` resolves for both minors, and CI's `core-install` job verifies a bare install on each. (Python `3.13` waits on the `numpy<2` pin required by `neuralprophet`, since NumPy `1.26` ships no `cp313` wheel.)

This split lets a Python `3.12` user run `pip install scale-forecasting`, explore the playground, or validate a `RunConfig` with `--dry-run` without switching toolchains. Meanwhile, `.python-version` defines what **the cloud compute stack** runs (`3.11.15`) to preserve the four parity boundaries above. Use Python `3.11` when submitting interactive Spark Connect or Vertex AI Ray jobs; use `3.11` or `3.12` for offline and pure client workflows.

## The Spark Connect 2.x vs 3.x decision (the "Connect 2 / Connect 3" question)

Both Dataproc runtime **2.3** and **3.0** support Spark Connect, and `scale-forecasting` deliberately stays on **2.3**. The table below compares the two options.

| Criterion | Runtime **2.3** ✅ (chosen) | Runtime **3.0** ❌ |
| :--- | :--- | :--- |
| Spark | `3.5.3` | `4.0.x` |
| Base worker Python | **3.11** | `3.12` |
| Parity with `sf-main` kernel (`py311`) | ✅ holds | ❌ `PYTHON_VERSION_MISMATCH` on `applyInPandas` |
| Parity with custom container (`py311`) | ✅ | ❌ |
| Needs a second `py312` container + `py312` kernel? | no | **yes** — a whole second toolchain |

Runtime `3.0` (Spark 4) moves to Python `3.12`, which would split the platform because Vertex AI Ray still caps at Python `3.11` (with no `3.12` cluster image). Supporting `3.0` would require maintaining a second container image and a second Colab Enterprise template just for Spark Connect. Keeping every surface on Python `3.11` unifies all runtimes under one container and one template.

Revisit runtime `3.0` once Vertex AI ships a Python `3.12` Ray cluster image; until then, `3.11` and Dataproc `2.3` remain load-bearing.

## Where these numbers live in the code

The table below points to the exact file where each version pin is enforced.

| Value | File |
| :--- | :--- |
| `requires-python = ">=3.11,<3.13"` (the package's install range) | `pyproject.toml` |
| exact interpreter `3.11.15` (`uv` installs it) | `.python-version` |
| `uv`-installed `3.11.15` into `/opt/venv`, `debian:12-slim` | `docker/Dockerfile` |
| Batch default runtime `"2.2"` | `src/scale_forecasting/batch_infra.py` |
| Container attached on submit | `src/scale_forecasting/submit.py` |
| Spark Connect session `version = "2.3"` + container | `notebooks/03_spark_serverless_and_connect.ipynb` (Act 5) |
| Ray `python_version="3.11"`, `ray_version="2.47"` | `src/scale_forecasting/ray_infra.py` |
| Colab template pinned to `py311` (REST `PATCH`) | `terraform/main/modules/colab/main.tf` |

## Sources

- [Dataproc Serverless runtime 2.2](https://docs.cloud.google.com/dataproc-serverless/docs/concepts/versions/spark-runtime-2.2) — Spark 3.5.3, Python 3.12
- [Dataproc Serverless runtime 2.3](https://docs.cloud.google.com/dataproc-serverless/docs/concepts/versions/spark-runtime-2.3) — Spark 3.5.3, **Python 3.11**
- [Dataproc Serverless runtime 3.0](https://docs.cloud.google.com/dataproc-serverless/docs/concepts/versions/spark-runtime-3.0) — Spark 4.0.x, Python 3.12
- [Vertex AI: Ray on Vertex setup](https://cloud.google.com/vertex-ai/docs/open-source/ray-on-vertex-ai/set-up) — supported Ray versions / Python 3.11 cap
- [Colab Enterprise runtimes](https://cloud.google.com/colab/docs/runtimes) — template Python versions

---

See also: [notebook_runtimes.md](./notebook_runtimes.md) (per-notebook Python + template mapping) · [architecture.md](./architecture.md) (system architecture) · [deploying_on_gcp.md](./deploying_on_gcp.md) (the Terraform stack).
