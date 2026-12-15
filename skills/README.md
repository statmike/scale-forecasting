# Portable AI Agent Skills (`skills/`)

This directory holds the portable `SKILL.md` package for `scale-forecasting` following the open [Agent Skills specification](https://agentskills.io). Compatible AI coding assistants — including Google Antigravity (`agy`), Claude Code, Cursor, VS Code GitHub Copilot, Windsurf, and OpenAI Codex CLI — auto-discover [`scale-forecasting/SKILL.md`](./scale-forecasting/SKILL.md) via [`.agents/skills.json`](../.agents/skills.json) and `.agents/skills/scale-forecasting` to configure, validate, dry-run, execute, review, and repair pipelines across all **7 runtimes** and **5 launch surfaces**.

To prevent skill guidance from drifting away from Python code, the three reference files under [`scale-forecasting/references/`](./scale-forecasting/references/) are generated deterministically from [`src/scale_forecasting/agent_surfaces.py`](../src/scale_forecasting/agent_surfaces.py) (`make agent-surfaces`) and checked in pre-commit and CI by [`tests/unit/test_agent_surfaces.py`](../tests/unit/test_agent_surfaces.py).

---

## Architecture & Progressive Disclosure Flow

```mermaid
flowchart TD
    subgraph Code["1. Canonical Python Sources"]
        C1["config.py (RunConfig)<br/>agent_surfaces.py · mcp.py"]
        C2["models/* (37 Models)<br/>metrics/* (21 Metrics)"]
        C3["resources/catalog.py<br/>registry/views.py"]
    end

    subgraph Skill["2. Portable Skill (skills/scale-forecasting/)"]
        S1["SKILL.md<br/>(Probe → Configure → Run → Review)"]
        R1["references/config_reference.md<br/>(15 RunConfig sections & rules)"]
        R2["references/catalog_reference.md<br/>(37 models · 21 metrics · 63 configs)"]
        R3["references/execution_paths_and_ops.md<br/>(5 paths · pre-flight · repair)"]
        S1 -->|"On-demand context"| R1 & R2 & R3
    end

    subgraph Clients["3. AI Agent Clients"]
        A1["Google Antigravity<br/>(agy CLI & IDE)"]
        A2["Claude Code · Cursor<br/>VS Code · Windsurf · Codex"]
    end

    Code -->|"make agent-surfaces"| S1
    R1 & R2 & R3 -->|"Auto-discovered via .agents/ or MCP"| Clients
```

---

## Directory Inventory

The table below lists every hand-authored and auto-generated file in `skills/` and its role in progressive context disclosure and Model Context Protocol (MCP) tooling:

| File | Generation Mode | Responsibility |
| :--- | :--- | :--- |
| [`README.md`](./README.md) | Hand-authored | Directory architecture map, progressive-disclosure flow diagram, and file inventory. |
| [`scale-forecasting/SKILL.md`](./scale-forecasting/SKILL.md) | Hand-authored | Main portable skill entry point with YAML frontmatter (`name: scale-forecasting`) and the 4-step workflow: Environment Probe, `RunConfig` Authoring, Pre-Flight & Execution, and Review & Repair. |
| [`scale-forecasting/references/config_reference.md`](./scale-forecasting/references/config_reference.md) | Auto-generated (`agent_surfaces.py`) | Field-by-field reference for all 15 `RunConfig` sections, cross-field validation rules, GPU-to-VM compatibility, and `run_id` digest exclusions. |
| [`scale-forecasting/references/catalog_reference.md`](./scale-forecasting/references/catalog_reference.md) | Auto-generated (`agent_surfaces.py`) | Complete catalogs for all **37 models**, **21 metrics**, **7 compute runtimes**, **4 GPU types**, **13 dependency extras**, **11 BigQuery analytical SQL views**, and **63 shipped configs** (21 demo + 42 smoke). |
| [`scale-forecasting/references/execution_paths_and_ops.md`](./scale-forecasting/references/execution_paths_and_ops.md) | Auto-generated (`agent_surfaces.py`) | CLI and Python SDK playbooks for environment probing, all 5 execution paths, pre-flight checks (`--dry-run`, `--feasibility`, `--quota`), and post-run review or repair. |

---

## Keeping References Synchronized

Whenever you modify `RunConfig`, models, metrics, runtimes, GPUs, views, dependency extras, or shipped `configs/*.json` files, regenerate the reference files before committing:

```bash
make agent-surfaces
# Equivalent to:
python -m scale_forecasting.agent_surfaces --write
```

Verify zero drift at any time with:

```bash
python -m scale_forecasting.agent_surfaces --check
```
