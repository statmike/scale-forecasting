# `bq_agent` (`src/scale_forecasting/bq_agent/`)

This isolated subpackage turns any `scale-forecasting` BigQuery Registry dataset (**5 registry tables**, **11 analytical SQL views**, and allowlisted source tables) into a governed conversational forecasting workbench. It integrates Google Cloud's Knowledge Catalog (`dataplex.googleapis.com/v1`) and BigQuery Conversational Analytics API (`geminidataanalytics.googleapis.com/v1`), plus a zero-cloud offline router for local frames.

---

## Architecture & Module Flow

```mermaid
flowchart TD
    subgraph Metadata["1. Self-Documenting Registry & Knowledge Catalog"]
        M1["registry/metadata.py · ddl.py · views.py<br/>5 Registry Tables + 11 Analytical Views<br/>100% OPTIONS(description=...) coverage"]
        M2["glossary_terms.py · glossary_sync.py · scans.py<br/>44 Glossary Terms (<=8/table)<br/>& DataProfile Scans"]
        M1 --> M2
    end

    subgraph Context["2. Strict Scope & Published Context"]
        C1["identifiers.py · context.py<br/>Allowlists 5 Tables + 11 Views<br/>+ Verified source_table Inputs"]
        C2["golden_queries.py<br/>32 Parameterized NL-to-SQL Pairs<br/>Defaulting to Latest Completed Run"]
        C1 --> C2
    end

    subgraph Agent["3. Stateful DataAgent, Console Links & Chat"]
        A1["agent_lifecycle.py · conversation.py<br/>chat_parser.py · rest.py · contracts.py<br/>CRUD, Multi-Turn Chat & Stream Parsing"]
        A2["console_urls.py · probe.py · offline.py<br/>7-Runtime Links · Pre-Flight Probe<br/>Offline Router · CLI & 14th MCP Tool"]
        A1 --> A2
    end

    Metadata --> Context --> Agent

    classDef data fill:#E8F0FE,stroke:#4285F4,stroke-width:2px,color:#174EA6
    classDef config fill:#FEF7E0,stroke:#F9AB00,stroke-width:2px,color:#7A5A00
    classDef compute fill:#E6F4EA,stroke:#34A853,stroke-width:2px,color:#0D652D
    class M1,M2 data
    class C1,C2 config
    class A1,A2 compute
```

---

## File Responsibilities

The 18 modules below separate pure contracts, glossary catalogs, and offline routing from authenticated Knowledge Catalog and Conversational Analytics REST calls:

| File | Responsibility |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public subpackage exports (`ensure_registry_agent`, `ask_registry`, `BQChatSession`, `BQAgentResponse`, `ConsoleLinkSet`, `GLOSSARY_TERMS`, `build_golden_queries`). |
| [`__main__.py`](./__main__.py) | CLI entrypoint for `python -m scale_forecasting.bq_agent` supporting `--probe`, `--links`, `--chat`, `--ensure-agent`, `--ask`, and `--list-golden-queries`. |
| [`contracts.py`](./contracts.py) | Layer-1 leaf defining immutable data contracts (`BQAgentScope`, `BQAgentRegistration`, `BQAgentResponse`, `ConsoleLink`, `ConsoleLinkSet`). |
| [`identifiers.py`](./identifiers.py) | Strict BigQuery and Google Cloud resource identifier validators and deterministic slug builders. |
| [`context.py`](./context.py) | Allowlisted BigQuery scope discovery (`discover_registry_scope`, never sweeping unrelated tables), join relationships, and system-instruction assembly. |
| [`golden_queries.py`](./golden_queries.py) | **32 verified natural-language-to-SQL** `ExampleQuery` templates parameterized to `{project_id}.{dataset_id}` across all **11 analytical SQL views**. |
| [`glossary_terms.py`](./glossary_terms.py) | Pure catalog of **44 canonical forecasting domain terms** — including Weighted Absolute Percentage Error (WAPE), Mean Absolute Scaled Error (MASE), Symmetric MAPE (sMAPE), Forecast Value Added (FVA), and Syntetos–Boylan Classification (SBC) regimes. |
| [`glossary_sync.py`](./glossary_sync.py) | Syncs `GLOSSARY_TERMS` to Knowledge Catalog glossaries, terms, and `@dataplex/entryLinks` (capped at $\le 8$ links per table). |
| [`glossary.py`](./glossary.py) | Backward-compatible facade combining `glossary_terms.py` and `glossary_sync.py`. |
| [`scans.py`](./scans.py) | Provisions and triggers Knowledge Catalog `DataScan` (`DATA_PROFILE` and optional `DATA_DOCUMENTATION`) jobs over scoped physical and Iceberg tables. |
| [`rest.py`](./rest.py) | Lightweight `AuthorizedSession` HTTP and Long-Running Operation (LRO) client with `x-goog-user-project` billing and zero extra gRPC packages. |
| [`agent_lifecycle.py`](./agent_lifecycle.py) | BigQuery `DataAgent` Create, Read, Update, and Delete (CRUD) lifecycle helpers (`ensure_registry_agent`, `get_registry_agent`, `delete_registry_agent`). |
| [`chat_parser.py`](./chat_parser.py) | Parses streaming `:chat` responses into structured text, SQL, DataFrames, and chart specs, and resolves `"latest"`, `"all"`, or prefix `run_id` scopes. |
| [`conversation.py`](./conversation.py) | Executes stateful multi-turn conversations (`ask_registry`, `BQChatSession`) against a provisioned `DataAgent`. |
| [`client.py`](./client.py) | Backward-compatible facade re-exporting `agent_lifecycle.py`, `conversation.py`, and `chat_parser.py`. |
| [`console_urls.py`](./console_urls.py) | Pure Google Cloud Console deep-link builders covering all **7 runtimes**, BigQuery Registry views, Knowledge Catalog glossaries, and BigQuery Studio Agents. |
| [`probe.py`](./probe.py) | Non-raising pre-flight readiness probe verifying Conversational Analytics and Knowledge Catalog API and Identity and Access Management (IAM) access. |
| [`offline.py`](./offline.py) | Zero-cloud natural-language router (`ask_offline`, `match_golden_query`) over in-memory frames paired with Golden SQL templates for offline and Model Context Protocol (MCP) parity. |
