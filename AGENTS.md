# `AGENTS.md` — Engineering Charter, Style Guide & Verification Gates

Authoritative engineering charter and review checklist for AI coding agents and human contributors in `scale-forecasting`. Automatically loaded from the repository root at session start.

---

## 1. Public-Repository Hygiene & Zero-Leakage Charter

`scale-forecasting` (`github.com/statmike/scale-forecasting`) is a **public, generic, reusable enterprise forecasting platform** for Google Cloud.

1. **Zero Customer or Proprietary Leakage:** Never include customer names, engagement identifiers, internal corporate hostnames, internal shortlinks, or third-party vendor migration notes in code, comments, commit messages, configs, or documentation.
2. **Sanitized Identity in Validation Records:** In [`docs/validation.md`](./docs/validation.md) and commit messages, never record personal or corporate email addresses; use the literal placeholder `<the launching user email>` for `user_id` lineage examples.
3. **No Secret or Credential Artifacts:** Never commit service account keys (`*.json.key`, `service-account*.json`), `.env` files, or `.tfvars` files. Authenticate via Application Default Credentials (ADC) locally and least-privilege attached service accounts in cloud runtimes.
4. **Persisted Notebook Outputs — Allowed vs. Forbidden:** Committed notebook outputs let GitHub and MkDocs render results without execution. The demo project ID and bucket names (which enforce public access prevention) may appear in outputs. **Never** allow email addresses, internal hostnames, personal/corporate home paths (`/usr/local/google/home/...`, `/Users/<name>/...`, `/home/<name>/...`), OS usernames, access tokens, or key material in persisted outputs. [`tests/unit/test_notebook_hygiene.py`](./tests/unit/test_notebook_hygiene.py) enforces this split; silence or clear the offending cell instead of widening the allowlist.

---

## 2. Core Architectural Invariants

```mermaid
flowchart TD
    subgraph Pure["Pure Offline Layer (Zero GCP Imports)"]
        P1["config*.py · registry/ids.py<br/>models/* (37 Models · BaseModel)<br/>metrics/* (21 Metrics · BaseMetric)"]
        P2["features/ · backtest/ · calibration.py<br/>reconciliation/ · ensembler/ · hpo.py<br/>worker/ (run_cell · run_panel_model)"]
        P3["profiling/ · resources/ · workbench/<br/>surfaces/ · mcp_server/ · sdk/"]
        P1 --> P2 --> P3
    end

    subgraph Cloud["Thin Cloud Engine & Registry Wrappers"]
        C1["spark_engine.py · ray_engine.py<br/>vertex_engine.py (Vertex · GCE · GKE)"]
        C2["automl_engine.py · bigquery_engine.py"]
        C3["registry/* · storage.py · ops.py<br/>bq_agent/* (Knowledge Catalog · DataAgent)"]
        C1 --> C2 --> C3
    end

    subgraph Tripwires["Automated Pre-Commit & CI Tripwires"]
        T1["test_validation_ledger · test_config_coverage<br/>test_docs_integrity · test_api_docs_coverage"]
        T2["test_source_conventions · test_core_install<br/>test_notebook_hygiene · test_packaging_extras<br/>test_agent_surfaces · test_test_dependencies_declared"]
    end

    P2 -->|"Shared execution contract"| C1
    P3 --> T1
    C3 --> T2
```

1. **Declarative Config-Driven Execution (`config.py`):**
   - Behavior changes come from [`RunConfig`](./src/scale_forecasting/config.py) JSON/dict declarations, never environment-specific code forks.
   - [`main.run`](./src/scale_forecasting/main.py) executes identically across all 5 launch surfaces: Local CLI, Python SDK (`Forecaster`), Notebooks, Cloud Composer 3 DAGs, and Headless Cloud Batch containers.
2. **Deterministic Content-Addressed `run_id` (`registry/ids.py`):**
   - `run_id` (`<slug>-<12hex>`) hashes only semantic `RunConfig` inputs (`_RUN_ID_EXCLUDED` strips operational plumbing such as `compute.project_id`, `compute.region`, `compute.machine_type`, `compute.workers`, and `"auto"`/default `compute.families.*` overrides).
   - Never alter `run_id` hashing without verifying [`tests/unit/test_ids.py`](./tests/unit/test_ids.py) and [`tests/unit/test_prebreak_snapshots.py`](./tests/unit/test_prebreak_snapshots.py). When freezing nested identity tables with `MappingProxyType`, keep inner `list` literals as `list` so JSON-dumped comparisons stay bit-for-bit identical.
3. **One-File Plugin Contracts (`models/` and `metrics/`):**
   - Each model lives in its own module under `src/scale_forecasting/models/` inheriting from [`BaseModel`](./src/scale_forecasting/models/base_model.py), declares `package`, `package_url`, `family`, covariate flags (`supports_future_covariates`, `supports_past_covariates`, `supports_static_covariates`), `supported_training_modes`, `gpu_usefulness`, and `supports_explainability`, and guards optional third-party imports gracefully.
   - Each metric lives in its own module under `src/scale_forecasting/metrics/` inheriting from [`BaseMetric`](./src/scale_forecasting/metrics/base_metric.py).
4. **Zero-Idle Per-Family Compute & Scaling:**
   - [`dag.py`](./src/scale_forecasting/dag.py) dispatches **1 independent job per active model family in parallel** (`statistical`, `ml`, `deep_learning`, `automl`, `native`) so fast CPU families tear down without waiting for GPU trainers.
   - Unified compute vocabulary across `compute` and `compute.families.<family>`: `runtime` (`"spark"` | `"ray"` | `"vertex"` | `"gce"` | `"gke"` | `"vertex_automl"`), `gke_mode` (`"job"` | `"ray"`), `ray_mode` (`"vertex"` | `"gke"`), `automl_mode` (`"tabular_workflow"` | `"training_job"`), `machine_type` (`"auto"` or explicit shape validated in `resources/catalog.py`), `workers` (`1` default CPU; auto-expands `1 -> len(models)` for multi-model `deep_learning` on `vertex`/`gke`; `1` on single-VM `gce`), `use_gpu` / `hardware`, `gpu_type` (`"T4"`, `"L4"`, `"A100"`, `"A100_80GB"`), and `accelerator_count`.
   - Multi-worker `vertex`/`gke` sharding pushes each worker's `[start_id, end_id]` into BigQuery Storage Read API `row_restriction` (`build_worker_series_range`) and schedules chunks longest-first (`order_chunks_lpt`). GCE Single-VM enforces triple-redundant cleanup (`maxRunDuration` + `DELETE`, guest COS `trap cleanup EXIT`, launcher `try ... finally`).
5. **Single-File-Per-Capability, Acyclic Graph, Wheel-Safe Paths & AI Governance:**
   - Every executable logic module under `src/scale_forecasting/` stays **`< 1,000` lines** with **`0` circular imports** (Tarjan SCC across top-level and lazy imports), descriptive capability names (never `utils.py`, `helpers.py`, `common.py`, `misc.py`, or `*_partN.py`), zero stdlib-name shadowing, and immutable `UPPER_CASE` module constants via stdlib `types.MappingProxyType`, `tuple`, and `frozenset` (never `immutabledict` in core `src/`). Enforced by [`tests/unit/test_source_conventions.py`](./tests/unit/test_source_conventions.py).
   - **Wheel-safe paths:** Never derive a workspace/repo root via bare `Path(__file__).resolve().parents[N]` (wheel installs place code under `site-packages/`). Detect an editable checkout explicitly (`(candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir()`) and fall back to `Path.cwd().resolve()`, or read packaged files via `importlib.resources`.
   - **AI/LLM prompt & output hygiene:** Pass system instructions via dedicated SDK/REST `system_instruction` fields (never concatenated into user turns), isolate untrusted inputs with Sandwich Defense delimiters and bounded escaping, fail closed on `RECITATION` finish reasons without retrying fallback models, and sanitize LLM Markdown, DataFrame previews, SQL fences, and Vega-Lite chart specs before rendering.

---

## 3. Canonical Inventories & Mandatory Co-Update Matrix

When adding or modifying any surface below, **update all co-listed files and tripwires in the same work unit**:

| System Surface | Source of Truth | Current Count / Set | Files That MUST Be Updated Together |
| :--- | :--- | :--- | :--- |
| **Forecasting Models** | `models/__init__.py` (`list_models()`) | **37 models** (`31` Python + `4` Vertex AI AutoML + `2` BQ SQL: `18` `statistical`, `5` `ml`, `8` `deep_learning`, `4` `automl`, `2` `native`) | `README.md`, `docs/overview.md`, `docs/visual_architecture.md` (`make agent-surfaces`), `docs/models_reference.md`, `docs/adding_a_model.md`, `docs/assets/social_card.html` (`make social-card`), `src/scale_forecasting/README.md`, `src/scale_forecasting/models/README.md`, `notebooks/README.md`, `tests/README.md`, `docs/workshop.md` |
| **Evaluation Metrics** | `metrics/__init__.py` (`METRIC_NAMES`) | **21 metrics** (`16` point + `5` interval) | `README.md`, `docs/overview.md`, `docs/visual_architecture.md` (`make agent-surfaces`), `docs/metrics_reference.md`, `docs/adding_a_metric.md`, `docs/assets/social_card.html` (`make social-card`), `src/scale_forecasting/README.md`, `src/scale_forecasting/metrics/README.md`, `src/scale_forecasting/engines/README.md`, `src/scale_forecasting/registry/README.md`, `tests/README.md` |
| **Compute Runtimes & Hardware** | `config.py` & `resources/catalog.py` | **7 runtimes** (`spark`, `ray`, `vertex`, `gce`, `gke`, `vertex_automl`, `bigquery`) · **4 GPU types** (`T4`, `L4`, `A100`, `A100_80GB`) | `README.md`, `docs/overview.md`, `docs/visual_architecture.md` (`make agent-surfaces`), `docs/runtimes_reference.md`, `docs/configuration_reference.md`, `docs/architecture.md`, `docs/quota_and_scale.md`, `src/scale_forecasting/engines/README.md`, `src/scale_forecasting/resources/README.md`, `src/scale_forecasting/probes/README.md`, `tests/unit/test_config_coverage.py` |
| **Registry Tables & Views** | `registry/ddl.py` & `registry/views.py` | **4 source tables** · **5 registry tables** · **11 analytical SQL views** (`v_model_leaderboard`, `v_model_leaderboard_comparable`, `v_backtest_coverage`, `v_run_summary`, `v_run_jobs`, `v_fva_waterfall`, `v_horizon_decay`, `v_bias_and_exceptions`, `v_anomalies`, `v_feature_attributions`, `v_executive_sop_summary`) | `README.md`, `docs/overview.md`, `docs/visual_architecture.md` (`make agent-surfaces`), `docs/output_schemas.md`, `docs/writing_results.md`, `docs/reading_source_data.md`, `src/scale_forecasting/registry/README.md`, `docs/workshop.md` |
| **Smoke & Demo Configs** | `configs/smokes/*.json` & `configs/*.json` | **42 smoke configs** (`01`–`42`) · **21 root demo configs** | `configs/smokes/README.md`, `configs/README.md`, `docs/smoke_testing.md`, `docs/validation.md`, `docs/visual_architecture.md` (`make agent-surfaces`), `tests/README.md`, `tests/smokes/test_smoke_configs.py` |
| **Dependency Extras** | `pyproject.toml` (`[project.optional-dependencies]`) | **13 extras** (`gcp`, `notebook`, `spark`, `ray`, `submit`, `models-stats`, `models-trees`, `models-prophet`, `models-dl`, `models-foundation`, `models-automl`, `models`, `all`); pure offline core, `[gcp]` owns all Google clients | `README.md`, `docs/overview.md`, `docs/visual_architecture.md`, `docs/getting_started.md`, `docs/runtime_dependencies.md`, `docs/models_reference.md`, `docs/running_and_reviewing.md`, `docs/notebook_runtimes.md`, `docs/troubleshooting.md`, `docker/Dockerfile`, `Makefile` (`EXPORT_ARGS`), `.github/workflows/ci.yml`, notebook bootstrap `EXTRAS`, `errors.py` (`EXTRA_MODULES`), then `UV_NO_CONFIG=1 make lock` (`test_packaging_extras.py`, `test_core_install.py`) |
| **AI Agent Surfaces & MCP** | `agent_surfaces.py`, `mcp.py`, `bq_agent/` | **6 generated agent files** (`docs/schemas/run_config.schema.json`, `docs/llms.txt`, `docs/llms-full.txt`, `skills/scale-forecasting/references/*.md`) + synced `docs/visual_architecture.md` · **1 skill** (`skills/scale-forecasting/SKILL.md`) · **1 MCP server** (`7` resources, `14` tools) · **BQ `DataAgent`** (`44` glossary terms, `32` golden SQL queries) | Run `make agent-surfaces` after changing `RunConfig`, models, metrics, runtimes, views, glossary/golden queries, MCP tools, Auto-Forecaster tiers/benchmarks, or docs nav (`test_agent_surfaces.py`, `test_mcp_server.py`, `test_bq_agent.py`) |
| **Package Version & Release Metadata** | `pyproject.toml` (`[project].version`) | Semantic Versioning (`MAJOR.MINOR.PATCH`) | Run `UV_NO_CONFIG=1 make bump VERSION=X.Y.Z` (syncs `pyproject.toml`, `src/scale_forecasting/__init__.py`, `plugin.json`, `skills/scale-forecasting/SKILL.md`, `CITATION.cff`, `docker/cloudbuild.yaml`, `uv.lock`, `docker/requirements.txt`, editable `.venv`, and `agent-surfaces`) + update `CHANGELOG.md` (`test_smoke.py`, `test_agent_surfaces.py`, `test_docs_integrity.py`) |
| **Hero Diagram & Social Card** | `README.md` (hero Mermaid block) | **1280×640 PNG** (`docs/assets/social_card.png` + `sf-source-sha256` chunk) | Run `make social-card` after editing hero Mermaid or `docs/assets/social_card.html`; syncs `docs/overview.md`, `docs/visual_architecture.md`, and `social_card.html`, renders PNG, and stamps SHA-256 (`test_docs_integrity.py`) |
| **Public Python Modules & Subpackages** | `src/scale_forecasting/**/*.py` | All non-private modules (`500` modules, `46` subpackages) | `docs/api/*.md`, `mkdocs.yml`, directory `README.md`, and `subpackages` allowlist in `tests/unit/test_api_docs_coverage.py` |

---

## 4. Writing Style, Markdown Tables & Mermaid Rendering Rules

### 4.1. Prose, Notebooks & Code Examples
1. **Plain-English, Present-Tense Prose:** Short 1–3 sentence paragraphs explaining *what* a component does and *why* before flags or code. Never leave internal build-phase labels (`Phase A`–`G`, `Track J`–`S`, `Wave 1`–`5`) in reader-facing docs or notebooks (keep build history in `CHANGELOG.md` and `docs/validation.md`).
2. **Calibrated Acronym Expansion:** Expand genuine domain/ML/S&OP/cloud-ops acronyms (`FVA`, `WAPE`, `MASE`, `ACI`, `MILP`, `CVaR`, `ADC`, `S&OP`) on first use per page/notebook and major section. Never over-expand product names (`BigQuery`, `BigQuery ML`, `Vertex AI`, `Google Cloud`, `Cloud Storage`) or universal tech terms (`SQL`, `CPU`, `GPU`, `API`, `JSON`, `PNG`).
3. **Notebook Narration Rhythm:** Start each notebook with problem, audience, and expected outputs; frame *why* in 1–2 sentences *before* code and interpret results in 1–2 sentences *after* key outputs. When editing cloud notebooks (`01`–`08`, `10`, `12`), edit only `markdown` cells via `nbformat` so verified live outputs and Colab `EXTRAS` lines remain untouched.
4. **Directory `README.md` Architecture Maps:** Every directory (`src/scale_forecasting/**`, `configs/**`, `notebooks/`, `tests/`, `docker/`, `terraform/**`) maintains a `README.md` with a portrait Mermaid diagram and a concise file-responsibility table.
5. **Executable JSON & CLI Snippets:** Every full `RunConfig` JSON example must pass `RunConfig.model_validate()` cleanly (e.g., learned stackers `nnls`/`ridge`/`xgb` require `"backtest": {"enabled": true, ...}`), and every `python -m scale_forecasting.<module>` command and `configs/<name>.json` path must exist on disk.
6. **Link Rules:** In `notebooks/README.md`, link to `docs/` pages via `../<page>.md` (symlink-safe for MkDocs). In root `README.md` (`< 300` lines), every repo file link must use an absolute `https://github.com/statmike/scale-forecasting/blob/main/<path>` URL for PyPI rendering (`test_docs_integrity.py`).

### 4.2. Mermaid Diagram Standards
1. **Portrait-First Orientation (`flowchart TD`):** Use vertical `flowchart TD` (`<= 3` nodes per rank, labels wrapped at ~35–45 chars with `<br/>`) for multi-stage or branching diagrams. Reserve `flowchart LR` for compact 2–3 node linear flows and the `1280×640` root `README.md` hero (`make social-card`). Supported types: `flowchart TD/LR`, `sequenceDiagram`, `stateDiagram-v2`, `classDiagram`, `erDiagram`.
2. **Mandatory Quoting, Balanced Subgraphs & Clean HTML:** Quote node/subgraph labels containing `()`, `[]`, `{}`, `:`, `;`, `&`, math symbols, or `<br/>`; balance every `subgraph` with `end`; use no raw HTML beyond `<br/>`.

### 4.3. Markdown Table & LaTeX Math Standards
1. **Strict Table Parity & Escaped Pipes:** Match unescaped `|` counts across every row; escape literal pipes inside cells as `\|`.
2. **LaTeX / Dollar-Sign Hygiene:** Escape literal currency signs as `\$` (or wrap shell variables like `$PROJECT_ID` in backticks) so two `$` signs in a paragraph never trigger accidental math mode.

---

## 5. Automated Review & Verification Protocol ("Definition of Done")

Never declare a feature, bugfix, doc update, or phase complete until **all applicable verification gates below pass**.

### Gate 1: Fast Consistency, Source-Convention & Documentation Tripwires (runs in `.githooks/pre-commit`)
```bash
.venv/bin/pytest \
  tests/unit/test_validation_ledger.py \
  tests/unit/test_config_coverage.py \
  tests/unit/test_docs_integrity.py \
  tests/unit/test_api_docs_coverage.py \
  tests/unit/test_source_conventions.py \
  tests/unit/test_core_install.py \
  tests/unit/test_test_dependencies_declared.py \
  tests/unit/test_notebook_hygiene.py \
  tests/unit/test_packaging_extras.py \
  tests/unit/test_agent_surfaces.py \
  tests/smokes/test_smoke_configs.py -q
```
- Checks validation ledger parity (`42` smokes, `21` demos, `13` notebooks), `RunConfig` field coverage, Markdown/JSON/Mermaid/link/exception-name/count integrity across all docs, API docs + `subpackages` coverage, AST invariants (`0` SCCs, `< 1,000`-line logic cap, immutable `UPPER_CASE` constants, no stdlib shadowing), pure-core install isolation, declared test dependencies (`uv.lock`), persisted notebook hygiene (§1.4), extras parity, and generated agent surfaces (`make agent-surfaces`).
- When touching path resolution, MCP server roots, or packaged data (`_data/`), also test in a bare non-editable wheel venv (`uv pip install . pytest` + `pytest tests/unit/test_core_install.py`) to mirror CI's `core-install-matrix`.

### Gate 2: Formatting, Linting, Type-Checking, Lock Drift & Strict Docs Build
```bash
.venv/bin/ruff format --check src/ tests/
.venv/bin/ruff check src/ tests/
.venv/bin/mypy src/scale_forecasting
UV_NO_CONFIG=1 make lock-check
.venv/bin/mkdocs build --strict
```
- The first four run in `.githooks/pre-push` (`make hooks`).
- **ruff** enforces `E`, `F`, `I`, `B`, `UP`, `SIM`, `C4`, `PIE`, `PERF`, `RUF`, and `BLE` (`except Exception` requires `# noqa: BLE001 - <reason>` unless re-raising or logging with `exc_info`).
- **mypy** is zero-error on `src/` (`py.typed` ships in the wheel); prefer narrowing (`isinstance`, `Protocol`, typed helpers) over `cast`/`Any`/`# type: ignore`.
- After changing `pyproject.toml` or test imports, run `UV_NO_CONFIG=1 make ci-offline` (mirrors CI's `.venv-ci` exact lock sync).

### Gate 3: Offline Unit & Contract Test Suite (`>= 85%` Coverage Ratchet)
```bash
.venv/bin/pytest tests/unit/ -q
```
- CI's `offline` job, `make test`, and `make ci-offline` enforce `[tool.coverage.report].fail_under = 85` over `src/scale_forecasting`. Never lower the floor, add `omit`, or pass `--cov` in pytest `addopts` (which breaks bare `core-install`).

### Gate 4: Live Cloud & BigQuery Verification (When Touching Runtimes, Engines, Views, or Smokes)
1. Confirm `status = 'SUCCESS'` in `run_registry` with `n_failed = 0`, and query BigQuery (`run_jobs`, `forecast_metadata`, `forecast_predictions`, `backtest_oof`, `v_model_leaderboard`) for non-null forecasts, finite metrics, and `$.sizing` / `$.sizing_executed` telemetry.
2. **Live SQL View Verification:** Whenever editing view DDL (`registry/views*.py`), deploy and query all 11 views live via `Registry.init()` (or BigQuery dry-run); offline SQL snapshots cannot catch BigQuery built-in signature rules (e.g., positional-only `JSON_KEYS(expr, 1)` rather than named `max_depth => 1`).
3. Confirm zero orphaned compute resources (`gcloud compute instances list`, `gcloud dataproc batches list`, `gcloud ai custom-jobs list`, `gcloud container clusters list`), record the live run in `docs/validation.md`, and re-run Gate 1.

---

## 6. Release & Versioning Protocol (`TestPyPI` → `PyPI` & GitHub Releases)

`scale-forecasting` follows Semantic Versioning (`MAJOR.MINOR.PATCH`) and publishes via [`.github/workflows/release.yml`](./.github/workflows/release.yml) using OIDC Trusted Publishing (`testpypi` for `vX.Y.Zrc1`, protected `pypi` approval gate for `vX.Y.Z`). See [`CONTRIBUTING.md`](./CONTRIBUTING.md#releasing) for the full release recipe.

- **`run_id` compatibility by bump level:** `PATCH` (`1.x.Y`) = 100% drop-in (`0` config/schema/`run_id` changes); `MINOR` (`1.X.0`) = backward-compatible additions elided in `_DEFAULT_ELIDED`/`_NOT_IDENTITY` so existing configs keep identical `run_id`s; `MAJOR` (`X.0.0`) = breaking schema/CLI/SDK/DDL or intentional `run_id` changes.
- **Atomic release prep:** Run `UV_NO_CONFIG=1 make bump VERSION=X.Y.Z` (keeps `uv.lock` on public PyPI on Cloudtop workstations and syncs all version-locked files + agent surfaces), add `## [X.Y.Z] - YYYY-MM-DD` to `CHANGELOG.md`, and pass `make ci-offline` + `make docs` before merging to `main`.
- **Tag sequence (exact same `main` commit):** Push `vX.Y.Zrc1` → verify TestPyPI metadata → push `vX.Y.Z` → pause at the protected GitHub `pypi` environment approval gate → verify live PyPI and GitHub Release after approval.
