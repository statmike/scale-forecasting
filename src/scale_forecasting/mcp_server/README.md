# `mcp_server` (`src/scale_forecasting/mcp_server/`)

This subpackage implements the built-in Model Context Protocol (MCP) JSON-RPC 2.0 `stdio` server (`python -m scale_forecasting.mcp`). It exposes **7 read-only resources** and **14 tools** so AI coding assistants can inspect catalogs, dry-run plans, query BigQuery registries, run offline sandboxes, and optionally launch cloud jobs behind an explicit `--allow-launch` safety lock.

```mermaid
flowchart TD
    subgraph Specs["1. Protocol Framing, Validation & Specs"]
        FRM["framing.py<br/>(RFC 8259 JSON & stdio)"]
        VAL["validation.py<br/>(workspace paths & RunConfig)"]
        SPC["tool_specs*.py · catalogs.py<br/>(7 resources & 14 tool schemas)"]
    end

    subgraph Handlers["2. Domain Tool Handlers"]
        H1["Catalog & Planning<br/>handlers_catalog.py<br/>handlers_planning.py"]
        H2["Playground & Workbench<br/>handlers_playground.py<br/>handlers_workbench.py<br/>handlers_similarity.py"]
        H3["Auto, Registry & Agent<br/>handlers_auto.py<br/>handlers_registry.py<br/>handlers_bq_agent.py"]
    end

    SRV["3. server.py<br/>JSON-RPC 2.0 dispatcher & CLI"]
    INIT["4. __init__.py (Public Facade)"]

    FRM & VAL & SPC --> H1 & H2 & H3
    H1 & H2 & H3 --> SRV --> INIT
```

## Modules in This Subpackage

The 16 modules below separate protocol framing and declarative tool schemas from individual domain handlers:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting the MCP server loop, tool dispatcher, and resource readers. |
| [`catalogs.py`](./catalogs.py) | Builds the 7 read-only MCP resource payloads and routes `resources/read` requests. |
| [`framing.py`](./framing.py) | Enforces strict RFC 8259 JSON serialization, bounded `stdio` framing, and `stderr` log isolation. |
| [`handlers_auto.py`](./handlers_auto.py) | Tool handlers for `build_auto_config` and `run_auto_forecast`. |
| [`handlers_bq_agent.py`](./handlers_bq_agent.py) | Tool handler for `ask_forecast_registry` enforcing `--allow-launch` gating on live agent mutations. |
| [`handlers_catalog.py`](./handlers_catalog.py) | Tool handlers for environment probing, model/metric catalogs, JSON Schema lookup, and config validation. |
| [`handlers_planning.py`](./handlers_planning.py) | Tool handler for `plan_execution` covering dry-run plans, Airflow Directed Acyclic Graph (DAG) emission, feasibility, quotas, and staging. |
| [`handlers_playground.py`](./handlers_playground.py) | Tool handler for offline `run_playground` model evaluation and workbench enrichments. |
| [`handlers_registry.py`](./handlers_registry.py) | Tool handlers for `inspect_registry`, `review_run`, and confirmation-gated `launch_or_repair_run`. |
| [`handlers_similarity.py`](./handlers_similarity.py) | Tool handler for multi-modal `compute_time_series_similarity` analog search and clustering. |
| [`handlers_workbench.py`](./handlers_workbench.py) | Tool handlers for standalone diagnostic, reconciliation, and prescriptive optimization tools. |
| [`server.py`](./server.py) | Core JSON-RPC 2.0 MCP server event loop and `stdio` CLI entrypoint. |
| [`tool_specs.py`](./tool_specs.py) | Layer-0 zero-dependency registry assembling all 7 resource and **14 tool** descriptors. |
| [`tool_specs_auto.py`](./tool_specs_auto.py) | Declarative JSON Schema definitions for Auto-Forecaster, similarity, and BigQuery agent tools. |
| [`tool_specs_workbench.py`](./tool_specs_workbench.py) | Declarative JSON Schema definitions for playground, review, and commercial/inventory optimization tools. |
| [`validation.py`](./validation.py) | Workspace-confined path sanitizer and `RunConfig` input parser shared across handlers. |
