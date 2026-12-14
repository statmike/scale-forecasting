# `report` (`src/scale_forecasting/report/`)

Self-contained executive HTML and JSON forecast report generator.

```mermaid
flowchart TD
    subgraph In["Data Extraction & Payload"]
        E1["extractors.py"]
        E2["payload.py"]
        E1 --> E2
    end
    subgraph Render["Charts & HTML Assembly"]
        R1["svg_charts.py"]
        R2["html_renderer.py"]
        R1 --> R2
    end
    subgraph Entry["Export & CLI Entrypoints"]
        X1["exporter.py"]
        X2["cli.py · __main__.py"]
        X3["__init__.py (Public Facade)"]
        X1 --> X2
        X1 --> X3
    end
    In --> Render --> Entry
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade re-exporting `build_report_payload`, `render_html_report`, `export_report`, and lazy `main`. |
| [`__main__.py`](./__main__.py) | Module CLI entrypoint (`python -m scale_forecasting.report`). |
| [`cli.py`](./cli.py) | Standalone CLI demo runner isolated above `playground`. |
| [`exporter.py`](./exporter.py) | Single-pass HTML and optional JSON report exporter. |
| [`extractors.py`](./extractors.py) | Target frame extraction, JSON sanitization, and explorer series builders. |
| [`html_renderer.py`](./html_renderer.py) | Script-safe JSON injection, HTML table builders, CSS/JS templates, and report page assembly. |
| [`payload.py`](./payload.py) | Executive report payload, diagnostic rollups, and KPI summarization. |
| [`svg_charts.py`](./svg_charts.py) | Standalone inline SVG renderers for FVA waterfalls and horizon decay curves. |
