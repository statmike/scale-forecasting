# `surfaces` (`src/scale_forecasting/surfaces/`)

Generated AI-agent discovery surfaces, JSON Schema compilation, and environment readiness probes.

```mermaid
flowchart TD
    subgraph Probe["Catalogs, Schema & Readiness"]
        S1["catalogs.py"]
        S2["env_probe.py"]
        S3["json_schema.py"]
        S4["release.py"]
    end
    subgraph Docs["Generated Bundles & Refs"]
        D1["llms_bundle.py"]
        D2["skill_refs.py"]
        D3["visual_sync.py"]
    end
    subgraph Entry["Orchestration & CLI"]
        V1["orchestrator.py"]
        V2["cli.py"]
        V3["__init__.py (Public Facade)"]
    end
    Probe --> Docs --> Entry
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade for agent surface generators, schema export, and environment probe. |
| [`catalogs.py`](./catalogs.py) | Live model, metric, runtime, view, and variant-tag reflection helpers. |
| [`cli.py`](./cli.py) | CLI entrypoint (`python -m scale_forecasting.agent_surfaces --write/--check`). |
| [`env_probe.py`](./env_probe.py) | Local environment readiness probe (`probe_environment`). |
| [`json_schema.py`](./json_schema.py) | Compiles `docs/schemas/run_config.schema.json` from `RunConfig`. |
| [`llms_bundle.py`](./llms_bundle.py) | Generates `docs/llms.txt` and `docs/llms-full.txt`. |
| [`orchestrator.py`](./orchestrator.py) | Coordinates write/check synchronization across all generated agent surfaces. |
| [`release.py`](./release.py) | Package version and release-metadata helpers. |
| [`skill_refs.py`](./skill_refs.py) | Generates `skills/scale-forecasting/references/*.md` reference sheets. |
| [`visual_sync.py`](./visual_sync.py) | Auto-syncs dynamic inventory counts in `docs/visual_architecture.md`. |
