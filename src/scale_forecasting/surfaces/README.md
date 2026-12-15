# `surfaces` (`src/scale_forecasting/surfaces/`)

This subpackage deterministically generates and drift-checks all machine-readable AI-agent discovery files (`docs/schemas/run_config.schema.json`, `docs/llms.txt`, `docs/llms-full.txt`, and `skills/scale-forecasting/references/*.md`) from live Python reflection. It also syncs dynamic inventory counts inside `docs/visual_architecture.md` and provides the local environment readiness probe (`probe_environment`).

```mermaid
flowchart TD
    subgraph Probe["1. Reflection, Schema & Readiness"]
        S1["catalogs.py · release.py<br/>(live catalogs & version metadata)"]
        S2["env_probe.py<br/>(local environment probe)"]
        S3["json_schema.py<br/>(RunConfig JSON Schema)"]
    end

    subgraph Docs["2. Generated Bundles & Refs"]
        D1["llms_bundle.py<br/>(llms.txt · llms-full.txt)"]
        D2["skill_refs.py<br/>(skills/.../references/*.md)"]
        D3["visual_sync.py<br/>(visual_architecture.md sync)"]
    end

    subgraph Entry["3. Orchestration & CLI"]
        V1["orchestrator.py"]
        V2["cli.py"]
        V3["__init__.py (Public Facade)"]
        V1 --> V2 & V3
    end

    S1 & S2 & S3 --> D1 & D2 & D3
    D1 & D2 & D3 --> V1
```

## Modules in This Subpackage

These ten modules separate live Python reflection from each generated artifact and the `--write`/`--check` CLI orchestrator:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting agent-surface generators, schema compilation, release helpers, and `probe_environment`. |
| [`catalogs.py`](./catalogs.py) | Reflects live catalogs across all **37 models**, **21 metrics**, **7 runtimes**, **11 SQL views**, and variant tags. |
| [`cli.py`](./cli.py) | CLI entrypoint powering `python -m scale_forecasting.agent_surfaces --write` and `--check`. |
| [`env_probe.py`](./env_probe.py) | Inspects installed extras, Python version, and active Google Cloud settings without failing offline. |
| [`json_schema.py`](./json_schema.py) | Compiles `docs/schemas/run_config.schema.json` directly from the `RunConfig` Pydantic model. |
| [`llms_bundle.py`](./llms_bundle.py) | Generates `docs/llms.txt` and `docs/llms-full.txt` bundles for AI coding assistants. |
| [`orchestrator.py`](./orchestrator.py) | Coordinates write and zero-drift verification across all six generated agent surface files. |
| [`release.py`](./release.py) | Reads package version metadata and renders human-first release notes. |
| [`skill_refs.py`](./skill_refs.py) | Generates the three drift-locked reference files under `skills/scale-forecasting/references/`. |
| [`visual_sync.py`](./visual_sync.py) | Synchronizes dynamic inventory tables and Mermaid counts in `docs/visual_architecture.md`. |
