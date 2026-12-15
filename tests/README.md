# Test Suite (`tests/`)

This directory holds the three-tier verification suite for `scale-forecasting`. Every core invariant, model contract, SQL snapshot, sizing formula, and documentation claim is verified offline in minutes (`make test`), while live Google Cloud integration and multi-runtime smoke runs use dedicated, reproducible harnesses.

```mermaid
flowchart TD
    subgraph offline["Tier 1: Offline Gate (tests/unit/ & smokes)"]
        unit["Pure Unit & Seam Tests<br/>~4,800+ offline tests<br/>(make test)"]
        contracts["Catalog Contract Suites<br/>37 models · 21 metrics<br/>full run_cell matrix"]
        snaps["Pinned Golden Snapshots<br/>SQL DDL · views · BQML<br/>run_id & golden panel"]
        trips["Pre-Commit Tripwires<br/>ledger · config · docs · API<br/>extras · hygiene · surfaces"]
        guards["Architectural Guards<br/>code_delivery · lean imports<br/>source conventions"]
        push["Pre-Push CI Half<br/>ruff · mypy · uv lock<br/>requirements drift"]
        unit --> trips
        contracts --> guards
        snaps --> push
    end

    subgraph integ["Tier 2: Live Integration (tests/integration/)"]
        it["@gcp · @spark · @ray Suites<br/>Registry round-trips · Engine smokes<br/>Headless notebook acceptance"]
    end

    subgraph smokes["Tier 3: Live System Smokes (tests/smokes/)"]
        sh["smoke_harness.py & airflow_smoke.py<br/>Runs configs/smokes/01..42 on live GCP<br/>Checks BigQuery rows & teardown"]
    end

    trips & guards & push --> it --> sh
```

---

## Running the Tests

### 1. Fast Consistency Tripwires (pre-commit hook, seconds)

Two tracked Git hooks in [`.githooks/`](../.githooks/) run automatically once enabled via `make hooks` (one-time per clone):

- **`pre-commit`** runs the `AGENTS.md` Gate 1 tripwires: validation ledger, config coverage, docs integrity, API-docs coverage, test-dependency declaration, notebook hygiene, packaging extras, agent-surface sync, and smoke-config validity.
- **`pre-push`** runs the deterministic half of CI before a commit leaves your machine: `ruff format --check`, `ruff check`, `mypy src/scale_forecasting` (zero errors; the package ships `py.typed`), `uv lock --check`, and a `docker/requirements.txt` export-drift check.

```bash
make hooks  # one-time setup per clone
uv run pytest tests/unit/test_validation_ledger.py tests/unit/test_config_coverage.py tests/unit/test_docs_integrity.py tests/unit/test_api_docs_coverage.py tests/unit/test_test_dependencies_declared.py tests/unit/test_notebook_hygiene.py tests/unit/test_packaging_extras.py tests/unit/test_agent_surfaces.py tests/smokes/test_smoke_configs.py -q
```

To mirror the CI `offline` job exactly in a clean `.venv-ci` (`uv sync --frozen --all-extras` with no `docs` group or ad-hoc installs), run `make ci-offline`.

### 2. Full Offline Gate (`make test`)

Runs `ruff format --check`, `ruff check`, `mypy` over `src/` (`make typecheck`), and all offline unit, contract, and snapshot tests (deselecting `@gcp`, `@spark`, and `@ray` markers) under the coverage floor in `pyproject.toml` (`fail_under = 85` %, ratcheting upward only):

```bash
make test
# Or directly with pytest (the exact command is the Makefile's OFFLINE_PYTEST):
uv run pytest -m "not gcp and not spark and not ray" -q --cov --cov-report=term-missing
```

### 3. Live Cloud Integration & Smoke Suites

Requires an active Google Cloud deployment with `SF_*` environment variables exported:

```bash
# Run live BigQuery/Google Cloud integration tests
uv run pytest -m gcp tests/integration/

# Run headless Colab Enterprise acceptance across all 13 notebooks
uv run pytest -m gcp tests/integration/test_notebook_acceptance.py

# Run a numbered end-to-end smoke config from configs/smokes/
uv run python -m tests.smokes.smoke_harness --only 01_serverless_cpu
```

---

## Directory Structure

The four areas below separate fast offline tests and snapshots from live cloud integration and smoke drivers:

| Directory / File | Purpose |
| :--- | :--- |
| [`conftest.py`](./conftest.py) | Shared pytest fixtures, marker registrations (`gcp`, `spark`, `ray`, `airflow`), and autouse guards that keep offline unit tests isolated from ambient `SF_*` variables and cloud calls. |
| **[`unit/`](./unit/)** | 80+ offline test modules covering every package surface: all **37 models** and **21 metrics**, Forecaster Workbench diagnostics, causal guardrails, cross-temporal reconciliation, retail Mixed-Integer Linear Program (MILP) solvers, Model Context Protocol (MCP) tools, and repo-wide consistency tripwires. |
| **[`unit/snapshots/`](./unit/snapshots/README.md)** | Golden snapshots locking BigQuery Data Definition Language (DDL), analytical views, BigQuery ML SQL, deterministic `run_id` digests, and numerical forecast outputs (`golden_panel.json`). |
| **[`integration/`](./integration/)** | Live integration tests against BigQuery, Dataproc Spark Connect/Serverless, Vertex AI Ray, `Registry` operations (`test_registry_ops_live.py`), and headless notebook execution (`test_notebook_acceptance.py`). |
| **[`smokes/`](./smokes/)** | Live end-to-end smoke driver (`smoke_harness.py`), Cloud Composer Directed Acyclic Graph (DAG) smoke driver, and offline tests covering all **42 smoke configs**. |

---

## Key Architectural Tripwires

Several unit test modules enforce structural, numerical, and documentation guarantees across the repository:

- **[`test_validation_ledger.py`](./unit/test_validation_ledger.py):** Verifies that every shipped config (**21** demo configs and **42** smoke configs) and all **13** notebooks are recorded in [`docs/validation.md`](../docs/validation.md), that `CURRENT` rows match current architecture axes, and that `run_id` citations in [`docs/quota_and_scale.md`](../docs/quota_and_scale.md) resolve to ledger entries.
- **[`test_config_coverage.py`](./unit/test_config_coverage.py):** Joins every enumerable value reachable from `RunConfig` against shipped configs and `CURRENT` ledger rows so 100% of config options are proven live or backed by verified offline tests.
- **[`test_docs_integrity.py`](./unit/test_docs_integrity.py):** Audits every `.md` file for Markdown table parity, Mermaid syntax and aspect balance, valid `RunConfig` JSON examples, valid links and `configs/*.json` paths, valid `python -m` modules, real exception names from [`errors.py`](../src/scale_forecasting/errors.py), and model/metric/view/smoke count parity.
- **[`test_prebreak_snapshots.py`](./unit/test_prebreak_snapshots.py):** Locks deterministic `<slug>-<12hex>` `run_id` digests and golden-panel numerical outputs so refactoring never alters run identity or model math silently.
- **[`test_code_delivery.py`](./unit/test_code_delivery.py):** Ensures `docker/Dockerfile` and `docker/cloudbuild.yaml` never bake `src/scale_forecasting` into the runtime container image.
- **[`test_launch_point_lean.py`](./unit/test_launch_point_lean.py):** Ensures importing model classes and planning DAGs never eagerly imports heavy compute libraries (`torch`, `statsmodels`, `xgboost`, `lightgbm`, `prophet`, `neuralprophet`), keeping submit environments lean.
- **[`test_source_conventions.py`](./unit/test_source_conventions.py):** Verifies relative imports resolve, no module shadows the Python standard library, terminal-status sets stay aligned, and cross-module imports of private helpers ratchet downward only.
- **[`test_api_docs_coverage.py`](./unit/test_api_docs_coverage.py):** Ensures every public module and subpackage has a `docs/api/*.md` page wired into `mkdocs.yml`, and every directory `README.md` includes a Mermaid diagram.
- **[`test_test_dependencies_declared.py`](./unit/test_test_dependencies_declared.py):** Computes from `uv.lock` the exact distribution closure installed by CI (`uv sync --frozen --all-extras`) and fails if any test imports a third-party module outside that closure.
- **[`test_notebook_hygiene.py`](./unit/test_notebook_hygiene.py):** Scans notebook sources and persisted outputs for email addresses, personal home paths, internal hostnames, or credentials while allowing public demo project, bucket, and dataset names.
- **[`test_packaging_extras.py`](./unit/test_packaging_extras.py):** Enforces the `pyproject.toml` extras layout (pure offline core, single `[gcp]` home for Google clients, composed family extras) and validates every extra named across Makefiles, CI, Docker, Markdown, notebooks, and [`errors.EXTRA_MODULES`](../src/scale_forecasting/errors.py).
- **[`test_core_install.py`](./unit/test_core_install.py):** Proves pure-core execution in an isolated subprocess blocking all optional packages, confirming offline catalog listing, playground forecasts, and `--dry-run` succeed while cloud entry points raise `MissingExtraError`.
- **[`test_agent_surfaces.py`](./unit/test_agent_surfaces.py), [`test_mcp_server.py`](./unit/test_mcp_server.py) & [`test_bq_agent.py`](./unit/test_bq_agent.py):** Verifies zero drift across all 6 generated agent files, validates all 63 shipped configs against the JSON Schema, tests all 7 MCP resources and **14 MCP tools**, and guards Knowledge Catalog glossary caps, scope isolation, Golden SQL templates, and stateful `DataAgent` parsing.
- **[`test_clearance_optimizer.py`](./unit/test_clearance_optimizer.py):** Verifies lifecycle markdown clearance, perishable expiry, warehouse space reclamation (`optimize_clearance_df`, `plot_clearance_schedule`), and multi-Stock Keeping Unit (SKU) vendor contract volume MILP optimization (`optimize_contract_volume_df`) across Out-of-Fold (OOF) champion selection, Hyperparameter Optimization (HPO), Adaptive Conformal Inference (ACI), and Conditional Value at Risk (CVaR) shortfall constraints.
- **[`test_auto_forecaster.py`](./unit/test_auto_forecaster.py):** Verifies the 20-panel Synthetic Data-Generating Process (DGP) Benchmark Bank and 9-dataset Public Benchmark Suite, the 7-runtime duration/cost predictor, Glass-Box Auto-Forecaster (`Forecaster.build_config()` and `Forecaster.auto()`), 4-anchor baseline ladder, and release-notes rendering.
- **[`test_evolve.py`](./unit/test_evolve.py):** Verifies the opt-in AlphaEvolve harness (`Forecaster.evolve()`), Abstract Syntax Tree (AST) sandbox, `+1e6` future-perturbation causality check (`verify_no_future_leakage`), all five `# EVOLVE-BLOCK` targets, the 3-Gate Anti-Overfitting Ratchet, and the `vertex_gemini` mutation loop.
- **[`test_monotonicity.py`](./unit/test_monotonicity.py), [`test_holiday_window.py`](./unit/test_holiday_window.py), [`test_elasticity.py`](./unit/test_elasticity.py), [`test_scenarios.py`](./unit/test_scenarios.py) & [`test_track_j_e2e.py`](./unit/test_track_j_e2e.py):** Verifies causal and econometric guardrails — `@monotone` sign constraints, Double Machine Learning (DML) `promo_elasticity_df`, moving-holiday `holiday_window` kernels, and 5-stage `simulate_scenarios()` margin and inventory simulations.
- **[`test_temporal_reconciliation.py`](./unit/test_temporal_reconciliation.py), [`test_simplex.py`](./unit/test_simplex.py), [`test_goal_seek.py`](./unit/test_goal_seek.py) & [`test_track_k_e2e.py`](./unit/test_track_k_e2e.py):** Verifies spatial, Temporal Hierarchies (THieF), and joint `cross_temporal_mint` reconciliation, Aitchison market-share simplex closure (`@transform_ilr`, `@transform_clr`), and constrained Goal-Seek Quadratic Program (QP) target allocation (`allocate_target`).
- **[`test_similarity.py`](./unit/test_similarity.py) & [`test_track_p2_cross_industry.py`](./unit/test_track_p2_cross_industry.py):** Verifies 7-lens multi-modal similarity (`hybrid`, `physics_attractor`, `spectral_phase`, `elastic_dtw`, `minirocket`, `structural_signature`, `foundation_latent`), stockout substitution, emerging trend sensing, complementary halos, ad-stock decay, weather degree-day splines, Arps Expected Ultimate Recovery (EUR) decline curves, and product supersession.
- **[`test_pathological_torture_suite.py`](./unit/test_pathological_torture_suite.py) & [`test_sql_injection_safety.py`](./unit/test_sql_injection_safety.py):** Verifies 12-case pathological input resilience (all-zero, $T=1$/$T=2$, interior `NaN`/`±inf`, constant series, wide dynamic ranges, gapped timestamps, collinear covariates, infeasible Goal-Seek bounds, and 100k-series canopy scaling in $< 30\text{s}$ and $< 250\text{ MB}$) plus BigQuery SQL identifier and `row_restriction` injection guards.
- **[`test_cross_version_resilience.py`](./unit/test_cross_version_resilience.py):** Verifies backward compatibility across historical `v1.0.0`, `v1.1.0`, and `v1.2.x` registry payloads for `Forecaster.from_run_id()`, cross-version model borrowing, `review_run()`, and diagnostic frame builders.
