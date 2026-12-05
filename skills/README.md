# `skills/` — Portable AI Agent Skills & Drift-Locked Reference Surfaces

This directory contains the portable `SKILL.md` package for `scale-forecasting` following the open [Agent Skills specification](https://agentskills.io). Any compatible AI coding assistant (Google Antigravity `agy` CLI & IDE, Claude Code, Cursor, VS Code GitHub Copilot, Windsurf, OpenAI Codex CLI) can load [`scale-forecasting/SKILL.md`](./scale-forecasting/SKILL.md) (auto-discovered via [`.agents/skills.json`](../.agents/skills.json) and `.agents/skills/scale-forecasting`) to configure, validate, dry-run, execute, review, and repair enterprise forecasting pipelines across all 7 runtimes and 5 launch surfaces.

To guarantee that the skill's documentation never drifts from the Python implementation, the three companion files under [`scale-forecasting/references/`](./scale-forecasting/references/) are generated deterministically from [`src/scale_forecasting/agent_surfaces.py`](../src/scale_forecasting/agent_surfaces.py) (`make agent-surfaces`) and verified in `.githooks/pre-commit` and CI by [`tests/unit/test_agent_surfaces.py`](../tests/unit/test_agent_surfaces.py).

---

## Architecture & Progressive Disclosure Flow

```mermaid
flowchart LR
    subgraph Code["Canonical Python Sources"]
        direction TB
        C1["config.py (RunConfig)"]
        C2["models/* (37 Models) · metrics/* (21 Metrics)"]
        C3["resources/catalog.py · registry/views.py"]
        C4["agent_surfaces.py · mcp.py"]
    end

    subgraph Skill["Portable Agent Skill (skills/scale-forecasting/)"]
        direction TB
        S1["SKILL.md<br/>(4-Step Workflow: Probe → Configure → Run → Review)"]
        R1["references/config_reference.md<br/>(All 15 RunConfig Sections &amp; Validation Rules)"]
        R2["references/catalog_reference.md<br/>(37 Models · 21 Metrics · 7 Runtimes · 11 Views · 63 Configs)"]
        R3["references/execution_paths_and_ops.md<br/>(5 Execution Paths · Pre-Flight · Review & Surgical Repair)"]
    end

    subgraph Clients["AI Agent Clients"]
        direction TB
        A1["Google Antigravity (agy CLI & IDE)"]
        A2["Claude Code · Cursor · VS Code · Windsurf"]
    end

    Code -->|"python -m scale_forecasting.agent_surfaces --write"| Skill
    S1 -->|"On-demand context"| R1 & R2 & R3
    Skill -->|"Auto-discovered via .agents/ or MCP"| Clients
```

---

## Directory Inventory

| File | Generation Mode | Responsibility |
| :--- | :--- | :--- |
| [`README.md`](./README.md) | Hand-authored | Directory architecture map, progressive-disclosure flow diagram, and file inventory. |
| [`scale-forecasting/SKILL.md`](./scale-forecasting/SKILL.md) | Hand-authored | Main portable skill entry point with YAML frontmatter (`name: scale-forecasting`) and the mandatory 4-step workflow (Step 0 Environment Probe → Step 1 `RunConfig` Authoring → Step 2 Pre-Flight & Execution → Step 3 Review & Repair). |
| [`scale-forecasting/references/config_reference.md`](./scale-forecasting/references/config_reference.md) | Auto-generated (`agent_surfaces.py`) | Exhaustive field-by-field reference for all 15 `RunConfig` sections, cross-field validation rules, GPU-to-VM compatibility, and `run_id` digest exclusions. |
| [`scale-forecasting/references/catalog_reference.md`](./scale-forecasting/references/catalog_reference.md) | Auto-generated (`agent_surfaces.py`) | Complete tables for all 37 models, 21 metrics, 7 compute runtimes, 4 GPU types, 13 dependency extras, 11 BigQuery analytical SQL views, and all 63 shipped configs (21 root demo configs and 42 smoke configs `01`–`42`). |
| [`scale-forecasting/references/execution_paths_and_ops.md`](./scale-forecasting/references/execution_paths_and_ops.md) | Auto-generated (`agent_surfaces.py`) | Commands and Python SDK snippets for environment probing, all 5 execution paths, pre-flight verification (`--dry-run`, `--feasibility`, `--quota`), and post-run review/repair (`review_run`, `calibration_report`, `retry_run`, `registry.ops`). |

---

## Keeping References Synchronized

Whenever you modify `RunConfig`, models, metrics, runtimes, GPUs, views, dependency extras, or shipped `configs/*.json` files, regenerate the reference surfaces before committing:

```bash
make agent-surfaces
# Equivalent to:
python -m scale_forecasting.agent_surfaces --write
```

Verify zero drift at any time with:

```bash
python -m scale_forecasting.agent_surfaces --check
```
