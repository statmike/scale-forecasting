# Opt-In AlphaEvolve & Vertex AI Gemini Evolutionary Harness (`src/scale_forecasting/evolve/`)

While `Forecaster.auto()` ships pre-calibrated, zero-license pure-Python policies, this subpackage provides an opt-in runtime evolutionary harness (`Forecaster.evolve()` and `python -m scale_forecasting.evolve`). Teams can synthesize custom features, Out-of-Fold (OOF) ensemble weights, `BaseModel` plugins, policy thresholds, or multi-lens similarity kernels directly on their panels with zero base-model re-fitting.

Every candidate runs inside an Abstract Syntax Tree (AST) security sandbox, passes a $+10^6$ future-leakage perturbation probe, and must clear a **3-Gate Anti-Overfitting Ratchet** against the reigning `#1` model or built-in ensemble before promotion.

```mermaid
flowchart TD
    input["1. Panel or Prior Run Pool<br/>(from_runs / from_run_ids)<br/>Baseline & Lockdown Split"]

    subgraph transport["2. Dual-Backend Transport (client.py)"]
        ae["alphaevolve (Default)<br/>Discovery Engine REST API<br/>(Gemini Enterprise)"]
        vg["vertex_gemini (Backup)<br/>Vertex AI Gemini +<br/>IslandPopulationBuffer"]
        mk["mock (Offline CI)<br/>Deterministic replay"]
    end

    subgraph sandbox["3. Security & Causality (sandbox*.py)"]
        ast["validate_candidate_ast()<br/>Allowlisted imports + zero-RCE wire"]
        leak["verify_no_future_leakage()<br/>y[T-H:] += 1e6 probe"]
    end

    subgraph ratchet["4. 3-Gate Anti-Overfitting Ratchet"]
        g1["Gate 1: Inner CV Lift<br/>(beats reigning #1 baseline)"]
        g2["Gate 2: Diebold-Mariano<br/>& worst-decile FVA guard"]
        g3["Gate 3: Held-Out Lockdown<br/>(strictly beats baseline)"]
    end

    out["5. EvolveResult<br/>Promoted code + predictions_df<br/>or Ratcheted Baseline + DAG"]

    input --> ae & vg & mk
    ae & vg & mk --> ast & leak
    ast & leak --> g1 & g2 & g3
    g1 & g2 & g3 --> out
```

---

## Modules in This Subpackage

The 19 modules below isolate mutation transport, `# EVOLVE-BLOCK` templates, zero-Remote Code Execution (RCE) sandboxing, Cross-Validation (CV) scoring, and orchestration:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting `EvolveConfig`, `EvolveResult`, `run_evolution`, pool validators, clients, and sandbox guards. |
| [`__main__.py`](./__main__.py) | Package launcher delegating `python -m scale_forecasting.evolve` to `cli.py`. |
| [`cli.py`](./cli.py) | CLI flag parser supporting `--target`, `--backend`, `--from-run-ids`, `--max-evaluations`, `--dry-run`, `--export-path`, and `--emit-dag`. |
| [`client.py`](./client.py) | Dual-backend transport (`AlphaEvolveClient` with `probe_alphaevolve_access()`, `VertexGeminiEvolutionClient` with `IslandPopulationBuffer`, and `MockEvolutionClient`). |
| [`runner.py`](./runner.py) | End-to-end evolutionary controller (`EvolveConfig`, `EvolveResult`, `run_evolution`) and Cloud Composer Directed Acyclic Graph (DAG) emitter. |
| [`targets.py`](./targets.py) | Backward-compatible facade combining `block_markers.py`, `policy_weights.py`, and `seed_implementations.py`. |
| [`block_markers.py`](./block_markers.py) | Extracts `# EVOLVE-BLOCK` regions, injects mutations with indentation safety, and builds structured LLM prompts. |
| [`seed_implementations.py`](./seed_implementations.py) | Defines `EVOLVE_TARGETS`, `TargetSpec`, and reference seeds for all 5 targets (`features`, `ensemble`, `model`, `policy`, `similarity_kernel`). |
| [`policy_weights.py`](./policy_weights.py) | Layer-1 `AutoPolicyWeights` schema controlling evolvable Auto-Forecaster thresholds and similarity gating. |
| [`mock_candidates.py`](./mock_candidates.py) | Deterministic offline candidate mutations and lockdown-overfit stress fixtures for unit testing. |
| [`sandbox_policy.py`](./sandbox_policy.py) | Immutable allowlists of safe scientific modules/symbols and deny lists for I/O, reflection, and private attributes. |
| [`sandbox_ast.py`](./sandbox_ast.py) | Static AST validator (`validate_candidate_ast`), read-only module proxies, guarded class builders, and restricted builtins. |
| [`_sandbox_wire.py`](./_sandbox_wire.py) | Zero-RCE passive primitive wire codec (`dumps_safe_wire`, `loads_safe_wire`) restricting sandbox Inter-Process Communication (IPC) opcodes. |
| [`sandbox.py`](./sandbox.py) | Isolated subprocess timeout executor enforcing audit hooks, Resource Limits (`RLIMIT`), and the `+1e6` future-leakage probe. |
| [`oof_pooling.py`](./oof_pooling.py) | Extracts, aligns, disambiguates, and validates multi-run OOF and prediction pools (`verify_oof_pool_compatibility`). |
| [`ensemble_blending.py`](./ensemble_blending.py) | Resolves global or per-series evolved ensemble weights and projects blended forecasts onto hierarchy or simplex constraints. |
| [`ratchet_metrics.py`](./ratchet_metrics.py) | Computes inner-CV vs. held-out lockdown splits, Diebold–Mariano significance statistics, and worst-decile Forecast Value Added (FVA) guards. |
| [`target_scorers.py`](./target_scorers.py) | Evaluates inner-CV and held-out lockdown lift independently for each of the 5 evolvable targets. |
| [`evaluator.py`](./evaluator.py) | Orchestrates the 3-Gate Anti-Overfitting Ratchet (`EvolutionEvaluator`) and materializes forward forecasts (`materialize_ensemble_predictions`). |
