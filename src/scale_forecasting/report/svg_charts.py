"""Standalone inline SVG chart renderers for HTML workbench reports."""

from __future__ import annotations

import html
import math
from typing import Any


def _render_fva_svg(fva_records: list[dict[str, Any]]) -> str:
    """Render a crisp, standalone inline SVG horizontal bar chart for the FVA ladder."""
    if not fva_records:
        return '<p class="muted">No backtest out-of-fold rows available to compute FVA.</p>'

    width = 760
    row_h = 34
    top_pad = 30
    bot_pad = 36
    left_pad = 210
    right_pad = 90
    n = len(fva_records)
    height = top_pad + n * row_h + bot_pad
    plot_w = width - left_pad - right_pad

    pcts = [float(r.get("fva_pct") or 0.0) * 100.0 for r in fva_records]
    max_abs = max([abs(p) for p in pcts] + [10.0]) * 1.15
    zero_x = left_pad + plot_w * 0.5

    lines = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" '
        'aria-label="Forecast Value Added Waterfall">',
        f'<line x1="{zero_x:.1f}" y1="{top_pad - 8}" x2="{zero_x:.1f}" '
        f'y2="{height - bot_pad + 6}" stroke="#475569" stroke-width="1.5" '
        'stroke-dasharray="4,3" />',
    ]
    for idx, rec in enumerate(fva_records):
        y = top_pad + idx * row_h
        pct = float(rec.get("fva_pct") or 0.0) * 100.0
        sig = bool(rec.get("significant_at_05"))
        mtype = html.escape(str(rec.get("model_type", "")))
        stage = html.escape(str(rec.get("fva_stage", "")))
        label = f"{mtype} ({stage})" + (" *" if sig else "")

        bar_w = abs(pct) / max_abs * (plot_w * 0.5)
        bar_x = zero_x if pct >= 0 else zero_x - bar_w
        color = "#16a34a" if pct > 0 else ("#64748b" if pct == 0 else "#dc2626")

        lines.append(
            f'<text x="{left_pad - 10}" y="{y + 18}" text-anchor="end" '
            f'class="svg-label">{label}</text>'
        )
        lines.append(
            f'<rect x="{bar_x:.1f}" y="{y + 5}" width="{max(bar_w, 2.0):.1f}" '
            f'height="{row_h - 12}" rx="3" fill="{color}" opacity="0.88" />'
        )
        val_txt = f"{pct:+.1f}%"
        txt_x = (bar_x + bar_w + 6) if pct >= 0 else (bar_x - 6)
        anchor = "start" if pct >= 0 else "end"
        lines.append(
            f'<text x="{txt_x:.1f}" y="{y + 18}" text-anchor="{anchor}" '
            f'class="svg-val">{val_txt}</text>'
        )

    lines.append(
        f'<text x="{zero_x:.1f}" y="{height - 10}" text-anchor="middle" class="svg-axis">'
        "FVA % Accuracy Gain vs. Baseline (* p &lt; 0.05 HLN Diebold-Mariano)</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _render_decay_svg(decay_records: list[dict[str, Any]]) -> str:
    """Render an inline SVG multi-line chart for Lead-Time Horizon Accuracy Decay."""
    if not decay_records:
        return '<p class="muted">No horizon step data available.</p>'

    width, height = 760, 290
    left_pad, right_pad, top_pad, bot_pad = 64, 150, 24, 42
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bot_pad

    by_model: dict[str, list[tuple[int, float]]] = {}
    all_steps: list[int] = []
    all_vals: list[float] = []
    metric_name = str(decay_records[0].get("metric", "wape")).upper()

    for r in decay_records:
        m = str(r.get("model_type", "model"))
        s = int(r.get("horizon_step") or 1)
        v = r.get("metric_value")
        if v is None:
            continue
        vf = float(v)
        if not math.isfinite(vf):
            continue
        by_model.setdefault(m, []).append((s, vf))
        all_steps.append(s)
        all_vals.append(vf)

    if not all_vals:
        return '<p class="muted">No finite horizon step metrics available.</p>'

    min_s, max_s = min(all_steps), max(all_steps)
    raw_min, raw_max = min(all_vals), max(all_vals)
    min_v = min(0.0, raw_min * 1.08) if raw_min < 0.0 else 0.0
    max_v = max(raw_max * 1.12, min_v + 1e-6) if raw_max > min_v else (min_v + 1.0)
    palette = ["#2563eb", "#16a34a", "#d97706", "#9333ea", "#dc2626", "#0891b2", "#4f46e5"]

    def _sx(s: int) -> float:
        if max_s <= min_s:
            return left_pad + plot_w * 0.5
        return left_pad + (s - min_s) / (max_s - min_s) * plot_w

    def _sy(v: float) -> float:
        return top_pad + plot_h - (v - min_v) / (max_v - min_v) * plot_h

    lines = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" '
        'aria-label="Horizon Accuracy Decay">',
        f'<rect x="{left_pad}" y="{top_pad}" width="{plot_w}" height="{plot_h}" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />',
    ]
    for idx, (mtype, pts) in enumerate(by_model.items()):
        pts_sorted = sorted(pts, key=lambda x: x[0])
        color = palette[idx % len(palette)]
        poly = " ".join(f"{_sx(s):.1f},{_sy(v):.1f}" for s, v in pts_sorted)
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly}" />'
        )
        for s, v in pts_sorted:
            lines.append(f'<circle cx="{_sx(s):.1f}" cy="{_sy(v):.1f}" r="3" fill="{color}" />')
        leg_y = top_pad + 16 + idx * 20
        lines.append(
            f'<line x1="{left_pad + plot_w + 14}" y1="{leg_y - 4}" '
            f'x2="{left_pad + plot_w + 30}" y2="{leg_y - 4}" stroke="{color}" stroke-width="2.5"/>'
            f'<text x="{left_pad + plot_w + 36}" y="{leg_y}" class="svg-label">'
            f"{html.escape(mtype)}</text>"
        )

    lines.append(
        f'<text x="{left_pad + plot_w * 0.5:.1f}" y="{height - 10}" text-anchor="middle" '
        f'class="svg-axis">Forecast Step h ({min_s} .. {max_s}) — {html.escape(metric_name)}</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


render_fva_svg = _render_fva_svg
render_decay_svg = _render_decay_svg
