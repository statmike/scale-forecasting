# `report` (`src/scale_forecasting/report/`)

This subpackage builds self-contained interactive HTML and JSON forecast reports (`export_report` and `python -m scale_forecasting.report`). Reports bundle inline SVG charts, diagnostic tables, and an embedded series explorer with zero external CDN dependencies so stakeholders can open them offline in any browser.

```mermaid
flowchart TD
    subgraph In["1. Data Extraction & Payload"]
        E1["extractors.py"]
        E2["payload.py"]
        E1 --> E2
    end
    subgraph Render["2. Charts & HTML Assembly"]
        R1["svg_charts.py"]
        R2["html_renderer.py"]
        R1 --> R2
    end
    subgraph Entry["3. Export & CLI Entrypoints"]
        X1["exporter.py"]
        X2["cli.py · __main__.py"]
        X3["__init__.py (Public Facade)"]
        X1 --> X2
        X1 --> X3
    end
    E2 --> R1
    R2 --> X1
```

## Modules in This Subpackage

These eight modules separate frame extraction and metric summarization from SVG rendering, HTML assembly, and CLI export:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting `build_report_payload`, `render_html_report`, `export_report`, and lazy `main`. |
| [`__main__.py`](./__main__.py) | Package launcher delegating `python -m scale_forecasting.report` to `cli.py`. |
| [`cli.py`](./cli.py) | Standalone CLI demo runner generating sample reports without cloud dependencies. |
| [`exporter.py`](./exporter.py) | Writes self-contained HTML reports and optional JSON payloads in a single pass. |
| [`extractors.py`](./extractors.py) | Extracts tidy forecast frames, sanitizes JSON payloads, and builds per-series explorer datasets. |
| [`html_renderer.py`](./html_renderer.py) | Handles script-safe JSON injection, HTML tables, inline CSS/JS templates, and full page assembly. |
| [`payload.py`](./payload.py) | Aggregates executive report summaries, diagnostic rollups, and Key Performance Indicator (KPI) cards. |
| [`svg_charts.py`](./svg_charts.py) | Renders dependency-free inline SVG Forecast Value Added (FVA) waterfalls and horizon decay curves. |
