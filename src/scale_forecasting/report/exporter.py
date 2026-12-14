"""Single-pass HTML + optional JSON sidecar report exporter.

Fixes P1-G6-23: calls ``build_report_payload`` once and passes the prebuilt
payload directly to ``render_html_report`` and optional JSON sidecar output,
eliminating up to 3x redundant BigQuery queries and ML recomputation.

Has zero imports from ``playground`` or ``workbench``, permanently severing
SCC #8.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .extractors import clean_json_val
from .html_renderer import render_html_report
from .payload import build_report_payload


def export_report(
    target: Any,
    out_path: str | Path,
    *,
    title: str | None = None,
    metric: str | None = None,
    promo_elasticity_df: pd.DataFrame | None = None,
    scenarios_df: pd.DataFrame | None = None,
    goal_seek_df: pd.DataFrame | None = None,
    aci_df: pd.DataFrame | None = None,
    tail_risk_df: pd.DataFrame | None = None,
    cold_start_df: pd.DataFrame | None = None,
    inventory_opt_df: pd.DataFrame | None = None,
    scenario_opt_df: pd.DataFrame | None = None,
    similarity_df: pd.DataFrame | None = None,
    similarity_clusters_df: pd.DataFrame | None = None,
    substitutes_df: pd.DataFrame | None = None,
    emerging_trends_df: pd.DataFrame | None = None,
    write_json: bool = False,
    include_json_sidecar: bool = False,
) -> Path:
    """Export a self-contained ``.html`` report (and optional ``.json`` sidecar)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Single-pass payload construction shared between HTML rendering and JSON sidecar.
    if isinstance(target, dict) and "kpis" in target and "leaderboard" in target:
        payload = dict(target)
        if title:
            payload["title"] = title
    else:
        payload = build_report_payload(
            target,
            title=title or "Scale-Forecasting Executive Workbench Report",
            metric=metric or "wape",
            promo_elasticity_df=promo_elasticity_df,
            scenarios_df=scenarios_df,
            goal_seek_df=goal_seek_df,
            aci_df=aci_df,
            tail_risk_df=tail_risk_df,
            cold_start_df=cold_start_df,
            inventory_opt_df=inventory_opt_df,
            scenario_opt_df=scenario_opt_df,
            similarity_df=similarity_df,
            similarity_clusters_df=similarity_clusters_df,
            substitutes_df=substitutes_df,
            emerging_trends_df=emerging_trends_df,
        )

    html_str = render_html_report(payload)
    out.write_text(html_str, encoding="utf-8")

    if write_json or include_json_sidecar:
        json_path = out.with_suffix(".json")
        json_path.write_text(
            json.dumps(clean_json_val(payload), indent=2, allow_nan=False),
            encoding="utf-8",
        )

    return out
