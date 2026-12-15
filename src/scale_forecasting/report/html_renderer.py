"""HTML/CSS/JS renderer for the standalone interactive Forecaster Workbench report."""

from __future__ import annotations

import html
import json
from typing import Any

import pandas as pd

from .payload import build_report_payload
from .svg_charts import render_decay_svg, render_fva_svg


def _script_safe_json(obj: Any) -> str:
    """`json.dumps` whose output can sit inside an inline ``<script>`` block.

    ``<``, ``>``, and ``&`` are emitted as ``\\u003c`` / ``\\u003e`` / ``\\u0026`` — still valid
    JSON, but a ``ts_id`` or label that contains ``</script>`` can no longer close the block early.
    Paired with ``escHtml`` on the JavaScript side, which handles the same strings when they are
    written back into the DOM through ``innerHTML``.
    """
    return json.dumps(obj).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def _html_table(records: list[dict[str, Any]], *, table_id: str = "", empty_msg: str = "") -> str:
    """Render a clean HTML table from a list of flat dictionaries."""
    if not records:
        return f'<p class="muted">{html.escape(empty_msg or "No rows available.")}</p>'
    cols = list(records[0].keys())
    id_attr = f' id="{html.escape(table_id)}"' if table_id else ""
    thead = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    tbody_rows: list[str] = []
    for r in records:
        flags = html.escape(str(r.get("exception_flags", "")))
        tr_attr = f' data-flags="{flags}"' if flags else ""
        cells: list[str] = []
        for c in cols:
            v = r.get(c)
            if v is None:
                txt = "—"
            elif isinstance(v, float):
                txt = f"{v:.4f}"
            else:
                txt = html.escape(str(v))
            cells.append(f"<td>{txt}</td>")
        tbody_rows.append(f"<tr{tr_attr}>{''.join(cells)}</tr>")
    return (
        f'<div class="table-wrap"><table class="data-table"{id_attr}>'
        f"<thead><tr>{thead}</tr></thead><tbody>{''.join(tbody_rows)}</tbody></table></div>"
    )


def render_html_report(
    target: Any = None,
    *,
    title: str = "Scale-Forecasting Executive Workbench Report",
    run_id: str = "local-workbench",
    leaderboard_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    predictions_df: pd.DataFrame | None = None,
    history_df: pd.DataFrame | None = None,
    fva_df: pd.DataFrame | None = None,
    horizon_decay_df: pd.DataFrame | None = None,
    bias_df: pd.DataFrame | None = None,
    exceptions_df: pd.DataFrame | None = None,
    realized_df: pd.DataFrame | None = None,
    stability_df: pd.DataFrame | None = None,
    inventory_policy_df: pd.DataFrame | None = None,
    autofocus_ledger_df: pd.DataFrame | None = None,
    blueprint_rationale_df: pd.DataFrame | None = None,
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
    metric: str = "wape",
) -> str:
    """Render a complete, self-contained single-file interactive HTML report."""
    payload = build_report_payload(
        target,
        title=title,
        run_id=run_id,
        leaderboard_df=leaderboard_df,
        oof_df=oof_df,
        predictions_df=predictions_df,
        history_df=history_df,
        fva_df=fva_df,
        horizon_decay_df=horizon_decay_df,
        bias_df=bias_df,
        exceptions_df=exceptions_df,
        realized_df=realized_df,
        stability_df=stability_df,
        inventory_policy_df=inventory_policy_df,
        autofocus_ledger_df=autofocus_ledger_df,
        blueprint_rationale_df=blueprint_rationale_df,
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
        metric=metric,
    )
    title = str(payload.get("title", title))
    run_id = str(payload.get("run_id", run_id))
    metric = str(payload.get("metric", metric))
    kpis = payload["kpis"]
    fva_svg = render_fva_svg(payload["fva"])
    decay_svg = render_decay_svg(payload["horizon_decay"])
    lb_html = _html_table(
        payload["leaderboard"] or payload["fva"],
        empty_msg="No leaderboard rows available.",
    )
    fva_html = _html_table(payload["fva"], empty_msg="No backtest OOF rows available for FVA.")
    exc_html = _html_table(
        payload["exceptions"],
        table_id="exceptions-table",
        empty_msg="Zero exceptions flagged — all series passed operational checks.",
    )
    decay_html = _html_table(payload["horizon_decay"], empty_msg="No horizon decay rows.")
    bias_html = _html_table(payload["bias_report"], empty_msg="No bias report rows.")
    inv_html = _html_table(
        payload["inventory_policy"],
        empty_msg="No forward predictions available for inventory policy translation.",
    )
    promo_html = _html_table(
        payload.get("promo_elasticity", []),
        empty_msg="No promotional or price elasticity decomposition rows.",
    )
    scen_html = _html_table(
        payload.get("scenarios", []),
        empty_msg="No counterfactual scenario simulation rows.",
    )
    gs_html = _html_table(
        payload.get("goal_seek", []),
        empty_msg="No top-down goal-seek target allocation rows.",
    )
    aci_html = _html_table(
        payload.get("aci", []),
        empty_msg="No Adaptive Conformal Inference (ACI) rows.",
    )
    tail_risk_html = _html_table(
        payload.get("tail_risk", []),
        empty_msg="No joint copula VaR / CVaR tail-risk rows.",
    )
    cold_start_html = _html_table(
        payload.get("cold_start", []),
        empty_msg="No cold-start / NPI donor-transfer rows.",
    )
    inv_opt_html = _html_table(
        payload.get("inventory_optimization", []),
        empty_msg="No portfolio-constrained inventory optimization rows.",
    )
    scen_opt_html = _html_table(
        payload.get("scenario_optimization", []),
        empty_msg="No prescriptive scenario optimization rows.",
    )
    sim_html = _html_table(
        payload.get("similarity", [])[:50],
        empty_msg="No pairwise time-series similarity edges computed.",
    )
    sim_clusters_html = _html_table(
        payload.get("similarity_clusters", []),
        empty_msg="No similarity behavioral cluster assignments computed.",
    )
    subs_html = _html_table(
        payload.get("substitutes", [])[:50],
        empty_msg="No retail assortment substitution recommendations computed.",
    )
    trends_html = _html_table(
        payload.get("emerging_trends", []),
        empty_msg="No emerging trend breakout rows computed.",
    )
    af_html = _html_table(
        payload["autofocus_ledger"],
        empty_msg="Single-pass run (no closed-loop autofocus ledger recorded).",
    )
    bp_html = _html_table(
        payload["blueprint_rationale"],
        empty_msg="Manual RunConfig (no auto-compiler rationale table attached).",
    )

    fva_kpi_str = f"{kpis['best_fva_pct']:+.1f}%" if kpis["best_fva_pct"] is not None else "n/a"
    explorer_json = _script_safe_json(payload["explorer"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)} — {html.escape(run_id)}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --text: #0f172a;
    --muted: #64748b;
    --border: #e2e8f0;
    --primary: #2563eb;
    --success: #16a34a;
    --warn: #d97706;
    --danger: #dc2626;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px 32px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  header {{
    display: flex; justify-content: space-between; align-items: baseline;
    border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 1.45rem; }}
  .badge-run {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    background: #e0e7ff; color: #1e40af; padding: 4px 10px; border-radius: 6px; font-size: 0.85rem;
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }}
  .kpi-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }}
  .kpi-label {{ font-size: 0.78rem; text-transform: uppercase; color: var(--muted); }}
  .kpi-val {{ font-size: 1.35rem; font-weight: 700; margin-top: 4px; }}
  .tabs {{
    display: flex; gap: 8px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
    flex-wrap: wrap;
  }}
  .tab-btn {{
    background: none; border: none; border-bottom: 3px solid transparent;
    padding: 10px 16px; cursor: pointer; font-weight: 600; color: var(--muted);
    font-size: 0.92rem;
  }}
  .tab-btn.active {{ color: var(--primary); border-bottom-color: var(--primary); }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 18px 20px; margin-bottom: 20px;
  }}
  .card h2 {{ margin-top: 0; font-size: 1.1rem; }}
  .table-wrap {{ overflow-x: auto; }}
  table.data-table {{
    width: 100%; border-collapse: collapse; font-size: 0.85rem;
  }}
  table.data-table th, table.data-table td {{
    padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left;
  }}
  table.data-table th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  .chart-svg {{ width: 100%; max-width: 820px; height: auto; display: block; margin: 8px 0; }}
  .svg-label {{ font-size: 12px; fill: #1e293b; }}
  .svg-val {{ font-size: 11px; font-weight: 600; fill: #0f172a; }}
  .svg-axis {{ font-size: 12px; fill: #475569; font-weight: 600; }}
  .filter-bar {{ display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }}
  .pill {{
    border: 1px solid var(--border); background: #f8fafc; border-radius: 999px;
    padding: 4px 12px; font-size: 0.8rem; cursor: pointer;
  }}
  .pill.active {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
  .controls {{
    display: flex; gap: 14px; align-items: center; margin-bottom: 14px; flex-wrap: wrap;
  }}
  select {{
    padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border); font-size: 0.9rem;
  }}
  .muted {{ color: var(--muted); font-style: italic; }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <span class="badge-run">run_id: {html.escape(run_id)}</span>
</header>

<section class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">Series Evaluated</div>
    <div class="kpi-val">{html.escape(str(kpis["n_series"]))}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Models &amp; Ensembles</div>
    <div class="kpi-val">{html.escape(str(kpis["n_models"]))}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Champion Model ({html.escape(metric.upper())})</div>
    <div class="kpi-val">{html.escape(str(kpis["champion_model"]))}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Headline FVA vs. Baseline</div>
    <div class="kpi-val">{fva_kpi_str}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Flagged Exceptions</div>
    <div class="kpi-val">{html.escape(str(kpis["n_exceptions"]))}</div>
  </div>
</section>

<nav class="tabs">
  <button class="tab-btn active" onclick="switchTab('tab-fva', this)">
    Leaderboard &amp; FVA
  </button>
  <button class="tab-btn" onclick="switchTab('tab-exceptions', this)">
    Exception Triage ({html.escape(str(kpis["n_exceptions"]))})
  </button>
  <button class="tab-btn" onclick="switchTab('tab-decay', this)">
    Horizon Decay &amp; Bias
  </button>
  <button class="tab-btn" onclick="switchTab('tab-inventory', this)">
    Inventory Policy (ROP / SS)
  </button>
  <button class="tab-btn" onclick="switchTab('tab-explorer', this)">
    Interactive Series &amp; Fan Explorer
  </button>
  <button class="tab-btn" onclick="switchTab('tab-autofocus', this)">
    Autofocus &amp; Blueprint
  </button>
</nav>

<section id="tab-fva" class="tab-panel active">
  <div class="card">
    <h2>Forecast Value Added (FVA) Waterfall &amp; Significance</h2>
    {fva_svg}
    {fva_html}
  </div>
  <div class="card">
    <h2>Model Leaderboard</h2>
    {lb_html}
  </div>
</section>

<section id="tab-exceptions" class="tab-panel">
  <div class="card">
    <h2>Top-N Exception Triage Queue</h2>
    <div class="filter-bar">
      <button class="pill active" onclick="filterExceptions('all', this)">All</button>
      <button class="pill" onclick="filterExceptions('worse_than_naive', this)">
        Worse Than Naive
      </button>
      <button class="pill" onclick="filterExceptions('chronic_bias', this)">
        Chronic Bias
      </button>
      <button class="pill" onclick="filterExceptions('realized_drift', this)">
        Realized Drift
      </button>
      <button class="pill" onclick="filterExceptions('whipsaw_jump', this)">
        Whipsaw Jump
      </button>
      <button class="pill" onclick="filterExceptions('capacity_ceiling_hit', this)">
        Capacity Hit
      </button>
    </div>
    {exc_html}
  </div>
</section>

<section id="tab-decay" class="tab-panel">
  <div class="card">
    <h2>Lead-Time Horizon Accuracy Decay</h2>
    {decay_svg}
    {decay_html}
  </div>
  <div class="card">
    <h2>Directional Bias &amp; Trigg Tracking Signal Audit</h2>
    {bias_html}
  </div>
  <div class="card">
    <h2>Adaptive Conformal Inference (ACI) Online Calibration</h2>
    {aci_html}
  </div>
  <div class="card">
    <h2>Joint Copula Portfolio VaR / CVaR Tail Risk</h2>
    {tail_risk_html}
  </div>
  <div class="card">
    <h2>Cold-Start &amp; NPI Analog Donor Transfer</h2>
    {cold_start_html}
  </div>
  <div class="card">
    <h2>Time-Series Similarity &amp; Dynamical Archetypes</h2>
    {sim_clusters_html}
    {sim_html}
    <h3>Emerging Trends &amp; Breakout Detection</h3>
    {trends_html}
    <h3>SKU Substitute &amp; Cannibalization Recommendations</h3>
    {subs_html}
  </div>
</section>

<section id="tab-inventory" class="tab-panel">
  <div class="card">
    <h2>Inventory &amp; Replenishment Policy (ROP / Safety Stock / Order-Up-To)</h2>
    {inv_html}
  </div>
  <div class="card">
    <h2>Portfolio-Constrained Multi-SKU Inventory Optimization</h2>
    {inv_opt_html}
  </div>
  <div class="card">
    <h2>Promo &amp; Price Elasticity Decomposition (Double-ML)</h2>
    {promo_html}
  </div>
  <div class="card">
    <h2>Counterfactual Scenario &amp; Gross-Margin Simulation</h2>
    {scen_html}
  </div>
  <div class="card">
    <h2>Prescriptive Price &amp; Promo Scenario Optimization</h2>
    {scen_opt_html}
  </div>
  <div class="card">
    <h2>Top-Down Goal-Seek Target Allocation (<code>allocate_target</code>)</h2>
    {gs_html}
  </div>
</section>

<section id="tab-explorer" class="tab-panel">
  <div class="card">
    <h2>Interactive Series &amp; Multi-Quantile Fan Explorer</h2>
    <div class="controls">
      <label>Series (<code>ts_id</code>):
        <select id="sel-ts" onchange="renderFanChart()"></select>
      </label>
      <label>Model (<code>model_type</code>):
        <select id="sel-model" onchange="renderFanChart()"></select>
      </label>
    </div>
    <div id="fan-chart-container"></div>
  </div>
</section>

<section id="tab-autofocus" class="tab-panel">
  <div class="card">
    <h2>Closed-Loop Autofocus Pass Ledger</h2>
    {af_html}
  </div>
  <div class="card">
    <h2>Glass-Box Compiler Rationale Table</h2>
    {bp_html}
  </div>
</section>

<script>
const EXPLORER_DATA = {explorer_json};

function escHtml(s) {{
  return String(s ?? '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}}

function switchTab(panelId, btn) {{
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(panelId).classList.add('active');
  btn.classList.add('active');
}}

function filterExceptions(flag, btn) {{
  document.querySelectorAll('.filter-bar .pill').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  const tbl = document.getElementById('exceptions-table');
  if (!tbl) return;
  tbl.querySelectorAll('tbody tr').forEach(tr => {{
    const flags = tr.getAttribute('data-flags') || '';
    tr.style.display = (flag === 'all' || flags.indexOf(flag) !== -1) ? '' : 'none';
  }});
}}

function initExplorer() {{
  const tsSel = document.getElementById('sel-ts');
  const modSel = document.getElementById('sel-model');
  if (!tsSel || !modSel) return;
  (EXPLORER_DATA.ts_ids || []).forEach(t => {{
    const o = document.createElement('option');
    o.value = t; o.textContent = t; tsSel.appendChild(o);
  }});
  (EXPLORER_DATA.models || []).forEach(m => {{
    const o = document.createElement('option');
    o.value = m; o.textContent = m; modSel.appendChild(o);
  }});
  renderFanChart();
}}

function renderFanChart() {{
  const box = document.getElementById('fan-chart-container');
  const tsSel = document.getElementById('sel-ts');
  const modSel = document.getElementById('sel-model');
  if (!box || !tsSel || !modSel) return;
  const tid = tsSel.value;
  const mtype = modSel.value;
  const sObj = (EXPLORER_DATA.series || {{}})[tid];
  if (!sObj || !sObj.models || !sObj.models[mtype]) {{
    box.innerHTML = '<p class="muted">No forecast trajectory available for this selection.</p>';
    return;
  }}
  const hist = sObj.history || [];
  const fc = sObj.models[mtype] || [];
  const allY = [];
  hist.forEach(p => {{ if (p.y !== null && p.y !== undefined) allY.push(p.y); }});
  fc.forEach(p => {{
    if (p.yhat !== null) allY.push(p.yhat);
    if (p.lower !== null) allY.push(p.lower);
    if (p.upper !== null) allY.push(p.upper);
    const q = p.quantiles || {{}};
    if (q.p10 !== undefined && q.p10 !== null) allY.push(q.p10);
    if (q.p90 !== undefined && q.p90 !== null) allY.push(q.p90);
    if (q.p95 !== undefined && q.p95 !== null) allY.push(q.p95);
  }});
  if (!allY.length) {{
    box.innerHTML = '<p class="muted">Empty series coordinates.</p>';
    return;
  }}
  const W = 780, H = 310, LP = 58, RP = 30, TP = 22, BP = 38;
  const PW = W - LP - RP, PH = H - TP - BP;
  const totalN = hist.length + fc.length;
  const minY = Math.min(...allY), maxY = Math.max(...allY);
  const spanY = (maxY - minY) || 1.0;
  const sx = i => LP + (totalN <= 1 ? PW * 0.5 : (i / (totalN - 1)) * PW);
  const sy = v => TP + PH - ((v - minY) / spanY) * PH;

  let polyBand = '';
  const bandTop = [], bandBot = [];
  fc.forEach((p, idx) => {{
    const x = sx(hist.length + idx);
    const lo = (p.lower !== null && p.lower !== undefined) ? p.lower : p.yhat;
    const hi = (p.upper !== null && p.upper !== undefined) ? p.upper : p.yhat;
    bandTop.push(`${{x.toFixed(1)}},${{sy(hi).toFixed(1)}}`);
    bandBot.unshift(`${{x.toFixed(1)}},${{sy(lo).toFixed(1)}}`);
  }});
  if (bandTop.length) {{
    const pts = bandTop.concat(bandBot).join(' ');
    polyBand = `<polygon points="${{pts}}" fill="#3b82f6" opacity="0.20" />`;
  }}

  const histPts = hist.map((p, idx) => `${{sx(idx).toFixed(1)}},${{sy(p.y).toFixed(1)}}`).join(' ');
  const fcPts = fc.map(
    (p, idx) => `${{sx(hist.length + idx).toFixed(1)}},${{sy(p.yhat).toFixed(1)}}`
  ).join(' ');
  const splitX = sx(Math.max(0, hist.length - 1));
  const sxStr = splitX.toFixed(1);
  const histLine = histPts
    ? `<polyline fill="none" stroke="#0f172a" stroke-width="2" points="${{histPts}}" />`
    : '';
  const fcLine = fcPts
    ? `<polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="${{fcPts}}" />`
    : '';
  const lblRange = `min=${{minY.toFixed(1)}}, max=${{maxY.toFixed(1)}}`;
  const lblTxt = escHtml(`${{tid}} · ${{mtype}} (${{lblRange}})`);

  box.innerHTML = `
    <svg viewBox="0 0 ${{W}} ${{H}}" class="chart-svg">
      <rect x="${{LP}}" y="${{TP}}" width="${{PW}}" height="${{PH}}"
        fill="#f8fafc" stroke="#cbd5e1" />
      <line x1="${{sxStr}}" y1="${{TP}}" x2="${{sxStr}}" y2="${{TP + PH}}"
        stroke="#94a3b8" stroke-dasharray="4,3" />
      ${{polyBand}}
      ${{histLine}}
      ${{fcLine}}
      <text x="${{LP + 8}}" y="${{TP + 16}}" class="svg-label">${{lblTxt}}</text>
    </svg>`;
}}
window.addEventListener('DOMContentLoaded', initExplorer);
</script>
</body>
</html>
"""


script_safe_json = _script_safe_json
html_table = _html_table
