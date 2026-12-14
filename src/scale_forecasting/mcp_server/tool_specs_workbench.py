"""Declarative MCP JSON Schema definitions for playground, review, and clearance tools."""

from __future__ import annotations

from typing import Any


def build_workbench_tool_specs() -> dict[str, dict[str, Any]]:
    """Return declarative MCP tool specifications keyed by tool name."""
    specs: list[dict[str, Any]] = [
        {
            "name": "run_playground",
            "description": (
                "Run a real forecasting model offline on deterministic synthetic time-series "
                "panel data (`worker.run_cell`), optionally with expanding-window backtesting, "
                "and return per-series evaluation metrics and sample forecast rows."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "default": "holtwinters",
                        "description": (
                            "Registered Python model name "
                            "(e.g., 'holtwinters', 'theta', 'naive_seasonal')."
                        ),
                    },
                    "models": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional list of model names for playground or bake-off runs."
                        ),
                    },
                    "horizon": {
                        "type": "integer",
                        "default": 14,
                    },
                    "n_series": {
                        "type": "integer",
                        "default": 3,
                    },
                    "backtest": {
                        "type": "boolean",
                        "default": True,
                    },
                    "n_folds": {
                        "type": "integer",
                        "default": 3,
                    },
                    "include_fva": {
                        "type": "boolean",
                        "default": False,
                        "description": "When true, include Forecast Value Added (FVA) summary.",
                    },
                    "scenarios": {
                        "type": "object",
                        "description": (
                            "Optional counterfactual covariate shock map "
                            "(e.g., {'promo_week': {'price_index': '*0.85'}})."
                        ),
                    },
                    "price_col": {
                        "type": "string",
                        "description": (
                            "Optional price column name for revenue impact simulation."
                        ),
                    },
                    "unit_cost": {
                        "type": ["number", "string"],
                        "description": (
                            "Optional unit cost (COGS) scalar or column name for gross-margin "
                            "counterfactual simulation."
                        ),
                    },
                    "include_inventory_impact": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute operational inventory policy shifts "
                            "(delta_reorder_point, delta_safety_stock, delta_order_qty) for "
                            "each scenario."
                        ),
                    },
                    "include_promo_elasticity": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute cross-fitted Double-ML promo & price "
                            "elasticity decomposition on the series."
                        ),
                    },
                    "include_inventory_policy": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute operational (s, S) / (R, S) inventory & "
                            "replenishment policy (ROP, safety_stock, order_up_to_level, "
                            "recommended_order_qty, Newsvendor cost) from the forward "
                            "forecast and backtest residuals."
                        ),
                    },
                    "inventory_params": {
                        "type": "object",
                        "description": (
                            "Optional keyword overrides for compute_inventory_policy "
                            "(lead_time, lead_time_std, review_period, service_level, "
                            "fill_rate, on_hand, on_order, backorders, holding_cost, "
                            "stockout_cost, min_order_qty, order_multiple)."
                        ),
                    },
                    "include_goal_seek": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, solve top-down constrained QP goal-seek target "
                            "allocation on the forward forecast."
                        ),
                    },
                    "target_total": {
                        "description": (
                            "Optional executive top-down target total (scalar or date map) "
                            "for goal-seek allocation."
                        ),
                    },
                    "reconcile_temporal": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, apply THieF temporal hierarchy reconciliation across "
                            "aggregated calendar horizons."
                        ),
                    },
                    "temporal_reconciliation_method": {
                        "type": "string",
                        "enum": [
                            "ols",
                            "wls_struct",
                            "wls_var",
                            "mint_shrink",
                            "mint_nonneg",
                            "cross_temporal_mint",
                        ],
                        "default": "wls_struct",
                        "description": (
                            "Temporal reconciliation estimator when reconcile_temporal=True."
                        ),
                    },
                    "include_cold_start": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute cold-start & NPI analog donor shrinkage or "
                            "Bass/Gompertz diffusion forecast."
                        ),
                    },
                    "cold_start_archetype": {
                        "type": "string",
                        "enum": [
                            "auto",
                            "analog_transfer",
                            "bass_diffusion",
                            "weibull_lifecycle",
                            "arps_decline",
                        ],
                        "default": "auto",
                        "description": "Cold-start NPI launch archetype.",
                    },
                    "include_aci": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute online Adaptive Conformal Inference (ACI) "
                            "intervals and rolling empirical coverage tracking."
                        ),
                    },
                    "include_trajectories": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, simulate joint multi-horizon copula sample trajectories."
                        ),
                    },
                    "include_tail_risk": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute portfolio Value-at-Risk (VaR) and Expected "
                            "Shortfall (CVaR) from joint copula trajectories."
                        ),
                    },
                    "copula_type": {
                        "type": "string",
                        "enum": [
                            "auto",
                            "gaussian",
                            "student_t",
                            "iman_conover",
                            "empirical",
                        ],
                        "default": "gaussian",
                        "description": "Copula family for joint trajectory sampling.",
                    },
                    "n_trajectories": {
                        "type": "integer",
                        "default": 50,
                        "description": "Number of joint copula trajectories to draw.",
                    },
                    "optimize_inventory_params": {
                        "type": "object",
                        "description": (
                            "Optional keyword arguments for portfolio-constrained inventory "
                            "optimization (max_budget, max_volume, max_total_units, "
                            "target_portfolio_fill_rate, vendor_moq, uncertainty_source)."
                        ),
                    },
                    "optimize_scenario_params": {
                        "type": "object",
                        "description": (
                            "Optional keyword arguments for prescriptive price & promo "
                            "calendar optimization (objective, price_bounds, "
                            "price_grid_steps, max_promo_periods, min_margin_pct)."
                        ),
                    },
                    "export_report_path": {
                        "type": "string",
                        "description": (
                            "Optional file path (.html) to export a self-contained "
                            "interactive HTML report."
                        ),
                    },
                    "include_similarity": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute pairwise time-series similarity, digital-twin "
                            "pairs, and behavioral clusters across the playground panel."
                        ),
                    },
                    "similarity_method": {
                        "type": "string",
                        "default": "hybrid",
                        "description": "Similarity kernel lens when include_similarity=true.",
                    },
                    "include_substitutes": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute inventory-aware SKU substitute / "
                            "cannibalization recommendations (recommend_substitutes_df)."
                        ),
                    },
                    "include_emerging_trends": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute breakout velocity, acceleration, and "
                            "bellwether merchandising actions (detect_emerging_trends_df)."
                        ),
                    },
                    "text_cols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional text columns for multi-modal similarity.",
                    },
                    "attribute_cols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional attribute columns for multi-modal similarity.",
                    },
                    "hierarchy_cols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional hierarchy columns for multi-modal similarity.",
                    },
                    "within_hierarchy_level": {
                        "type": "string",
                        "description": ("Optional hierarchy column restricting substitute search."),
                    },
                    "inventory_records": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": ("Optional inventory records for recommend_substitutes_df."),
                    },
                    "include_clearance": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, solve lifecycle markdown & perishable clearance MILP "
                            "(optimize_clearance_df)."
                        ),
                    },
                    "optimize_clearance_params": {
                        "type": "object",
                        "description": (
                            "Optional keyword arguments for optimize_clearance "
                            "(initial_inventory, expiry_step, target_space_freed, "
                            "reclaim_by_step, salvage_value, target_sell_through_pct, "
                            "covariate_cols, hierarchy_cols)."
                        ),
                    },
                    "include_contract_volume": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, solve vendor contract volume & tiered rebate / "
                            "Take-or-Pay MILP (optimize_contract_volume_df)."
                        ),
                    },
                    "optimize_contract_volume_params": {
                        "type": "object",
                        "description": (
                            "Optional keyword arguments for optimize_contract_volume "
                            "(contract_tiers, min_contract_volume, shortfall_penalty_per_unit, "
                            "risk_aversion_lambda, cvar_alpha, covariate_cols, hierarchy_cols)."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "review_run",
            "description": (
                "Read-only data-science evaluation of a completed or partial run in BigQuery "
                "(`review.review_run` + `review.calibration_report`): best model overall and "
                "per family, ensemble lift over best base model, leaderboard metrics, and "
                "point-forecast arm / prediction interval coverage calibration."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "description": "Content-addressed run_id (<slug>-<12hex>) to review.",
                    },
                    "include_calibration": {
                        "type": "boolean",
                        "default": True,
                    },
                    "include_leaderboard": {
                        "type": "boolean",
                        "default": True,
                    },
                    "include_fva": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, include Forecast Value Added (FVA) & Diebold-Mariano "
                            "statistical significance table."
                        ),
                    },
                    "include_horizon_decay": {
                        "type": "boolean",
                        "default": False,
                        "description": "When true, include lead-time horizon accuracy decay.",
                    },
                    "include_bias_report": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, include directional bias & Tracking Signal audit."
                        ),
                    },
                    "include_exceptions": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, include Top-N operational exception triage queue."
                        ),
                    },
                    "include_promo_elasticity": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, include Double-ML promotional & price elasticity "
                            "decomposition."
                        ),
                    },
                    "include_inventory_policy": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, include operational (s, S) / (R, S) inventory & "
                            "replenishment policy table (ROP, safety_stock, "
                            "order_up_to_level, recommended_order_qty, Newsvendor cost)."
                        ),
                    },
                    "inventory_params": {
                        "type": "object",
                        "description": (
                            "Optional keyword overrides for compute_inventory_policy "
                            "(lead_time, lead_time_std, review_period, service_level, "
                            "fill_rate, on_hand, on_order, backorders, holding_cost, "
                            "stockout_cost, min_order_qty, order_multiple, model_type)."
                        ),
                    },
                    "include_goal_seek": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, solve top-down constrained QP goal-seek target "
                            "allocation on the run's forward predictions."
                        ),
                    },
                    "target_total": {
                        "description": (
                            "Optional executive top-down target total (scalar or date map) "
                            "for goal-seek allocation."
                        ),
                    },
                    "reconcile_temporal": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, apply THieF temporal hierarchy reconciliation across "
                            "the run's forward predictions."
                        ),
                    },
                    "temporal_reconciliation_method": {
                        "type": "string",
                        "enum": [
                            "ols",
                            "wls_struct",
                            "wls_var",
                            "mint_shrink",
                            "mint_nonneg",
                            "cross_temporal_mint",
                        ],
                        "default": "wls_struct",
                        "description": (
                            "Temporal reconciliation estimator when reconcile_temporal=True."
                        ),
                    },
                    "include_cold_start": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, include cold-start NPI donor transfer / diffusion forecast."
                        ),
                    },
                    "include_aci": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute online Adaptive Conformal Inference (ACI) "
                            "intervals and rolling empirical coverage tracking."
                        ),
                    },
                    "include_trajectories": {
                        "type": "boolean",
                        "default": False,
                        "description": ("When true, include joint copula trajectory sample paths."),
                    },
                    "include_tail_risk": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute portfolio Value-at-Risk (VaR) and Expected "
                            "Shortfall (CVaR) from joint copula trajectories."
                        ),
                    },
                    "copula_type": {
                        "type": "string",
                        "enum": [
                            "auto",
                            "gaussian",
                            "student_t",
                            "iman_conover",
                            "empirical",
                        ],
                        "default": "gaussian",
                        "description": "Copula family for joint trajectory sampling.",
                    },
                    "optimize_inventory_params": {
                        "type": "object",
                        "description": (
                            "Optional keyword arguments for portfolio-constrained inventory "
                            "optimization (max_budget, max_volume, max_total_units, "
                            "target_portfolio_fill_rate, vendor_moq, uncertainty_source)."
                        ),
                    },
                    "optimize_scenario_params": {
                        "type": "object",
                        "description": (
                            "Optional keyword arguments for prescriptive price & promo "
                            "calendar optimization."
                        ),
                    },
                    "export_report_path": {
                        "type": "string",
                        "description": (
                            "Optional file path (.html) to export a self-contained "
                            "interactive HTML report."
                        ),
                    },
                    "include_similarity": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute pairwise time-series similarity and behavioral "
                            "clusters across the run's series."
                        ),
                    },
                    "similarity_method": {
                        "type": "string",
                        "default": "hybrid",
                        "description": "Similarity kernel lens when include_similarity=true.",
                    },
                    "include_substitutes": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute inventory-aware SKU substitute recommendations "
                            "(recommend_substitutes_df)."
                        ),
                    },
                    "include_emerging_trends": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute breakout velocity, acceleration, and "
                            "bellwether merchandising actions (detect_emerging_trends_df)."
                        ),
                    },
                    "text_cols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional text columns for multi-modal similarity.",
                    },
                    "attribute_cols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional attribute columns for multi-modal similarity.",
                    },
                    "hierarchy_cols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional hierarchy columns for multi-modal similarity.",
                    },
                    "within_hierarchy_level": {
                        "type": "string",
                        "description": ("Optional hierarchy column restricting substitute search."),
                    },
                    "inventory_records": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": ("Optional inventory records for recommend_substitutes_df."),
                    },
                    "include_clearance": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, solve lifecycle markdown & perishable clearance MILP "
                            "(optimize_clearance_df)."
                        ),
                    },
                    "optimize_clearance_params": {
                        "type": "object",
                        "description": (
                            "Optional keyword arguments for optimize_clearance "
                            "(initial_inventory, expiry_step, target_space_freed, "
                            "reclaim_by_step, salvage_value, target_sell_through_pct, "
                            "covariate_cols, hierarchy_cols)."
                        ),
                    },
                    "include_contract_volume": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, solve vendor contract volume & tiered rebate / "
                            "Take-or-Pay MILP (optimize_contract_volume_df)."
                        ),
                    },
                    "optimize_contract_volume_params": {
                        "type": "object",
                        "description": (
                            "Optional keyword arguments for optimize_contract_volume "
                            "(contract_tiers, min_contract_volume, shortfall_penalty_per_unit, "
                            "risk_aversion_lambda, cvar_alpha, covariate_cols, hierarchy_cols)."
                        ),
                    },
                },
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "optimize_inventory_clearance",
            "description": (
                "Solve lifecycle markdown & perishable expiry clearance MILP "
                "(`mode='clearance'`, `clearance_optimizer.optimize_clearance`), warehouse & "
                "shelf space reclamation (`target_space_freed`, `unit_volume`, "
                "`reclaim_by_step`), multi-SKU vendor contract volume & tiered rebate / "
                "Take-or-Pay commitment optimization (`mode='contract_volume'`, "
                "`clearance_optimizer.optimize_contract_volume`), assortment rationalization "
                "& delisting demand transference (`mode='assortment'`, "
                "`clearance_optimizer.optimize_assortment`), simplex size-curve & integer "
                "pre-pack allocation (`mode='prepacks'`, "
                "`inventory_optimizer.optimize_prepacks`), or lateral store-to-store / depot "
                "rebalancing LP (`mode='rebalancing'`, "
                "`inventory_optimizer.optimize_rebalancing`)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": [
                            "clearance",
                            "contract_volume",
                            "assortment",
                            "prepacks",
                            "rebalancing",
                        ],
                        "default": "clearance",
                        "description": (
                            "'clearance' for lifecycle markdown & space reclamation MILP; "
                            "'contract_volume' for vendor tiered rebate / Take-or-Pay MILP; "
                            "'assortment' for assortment rationalization & delisting "
                            "walk_rate; 'prepacks' for simplex size-curve & integer pre-packs; "
                            "'rebalancing' for lateral store-to-store transshipment LP."
                        ),
                    },
                    "records": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "Optional forecast or historical panel rows "
                            "(ts_id, ds, yhat or y). "
                            "When omitted, runs offline on sample playground data."
                        ),
                    },
                    "predictions": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "Alias for `records` (forecast rows with ts_id, ds/forecast_date, "
                            "yhat)."
                        ),
                    },
                    "history": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "Optional historical panel rows for own-price elasticity and "
                            "digital-twin similarity estimation."
                        ),
                    },
                    "initial_inventory": {
                        "description": (
                            "Starting on-hand inventory (scalar float or {ts_id: units} map)."
                        ),
                    },
                    "expiry_step": {
                        "description": (
                            "Perishable shelf-life or end-of-season deadline step (int or "
                            "{ts_id: step} map)."
                        ),
                    },
                    "discount_ladder": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": (
                            "Allowed markdown discount rungs in [0, 0.95], e.g. "
                            "[0.0, 0.10, 0.20, 0.30, 0.50]."
                        ),
                    },
                    "monotone_markdown": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Enforce non-decreasing markdowns over time (d_{i,t} <= d_{i,t+1})."
                        ),
                    },
                    "base_price": {
                        "description": "Baseline unit selling price (float or {ts_id: price}).",
                    },
                    "unit_cost": {
                        "description": "Unit cost of goods sold (float or {ts_id: cost}).",
                    },
                    "salvage_value": {
                        "description": "Terminal salvage value per unsold unit at expiry.",
                    },
                    "spoilage_cost": {
                        "description": "Terminal disposal/spoilage cost per unsold unit.",
                    },
                    "target_sell_through_pct": {
                        "description": (
                            "Optional minimum sell-through fraction in [0, 1] by expiry_step."
                        ),
                    },
                    "unit_volume": {
                        "description": ("Cubic volume / pallet / shelf-facing footprint per unit."),
                    },
                    "target_space_freed": {
                        "type": "number",
                        "description": (
                            "Minimum total warehouse/shelf space to free by reclaim_by_step."
                        ),
                    },
                    "reclaim_by_step": {
                        "type": "integer",
                        "description": (
                            "Horizon step by which target_space_freed must be reclaimed."
                        ),
                    },
                    "contract_tiers": {
                        "description": (
                            "For mode='contract_volume': array of [target_units, rebate_usd] "
                            "pairs or {target_units: rebate_usd} map."
                        ),
                    },
                    "min_contract_volume": {
                        "type": "number",
                        "description": (
                            "For mode='contract_volume': minimum Take-or-Pay portfolio volume."
                        ),
                    },
                    "shortfall_penalty_per_unit": {
                        "type": "number",
                        "default": 5.0,
                        "description": (
                            "Per-unit penalty for shortfall below min_contract_volume."
                        ),
                    },
                    "price_elasticity": {
                        "description": (
                            "Optional explicit own-price elasticity (float or {ts_id: float})."
                        ),
                    },
                    "use_digital_twin_elasticity": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Borrow deep-discount price elasticity from Track P digital-twin "
                            "neighbors when a SKU lacks markdown history."
                        ),
                    },
                    "cannibalization_penalty": {
                        "type": "number",
                        "default": 0.15,
                        "description": "Cross-SKU substitute cannibalization penalty weight.",
                    },
                    "oof": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "Optional out-of-fold backtest rows (ts_id, y_true, yhat, "
                            "model_type) for per-SKU OOF champion selection and empirical "
                            "CVaR shortfall."
                        ),
                    },
                    "trajectories": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "Optional joint copula trajectory rows (ts_id, trajectory_id, "
                            "yhat_traj) for mode='contract_volume' CVaR shortfall."
                        ),
                    },
                    "covariate_cols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional exogenous covariate columns (e.g. promo_flag, holiday, "
                            "temperature) to partial out via Frisch-Waugh-Lovell (FWL) when "
                            "estimating own-price elasticity."
                        ),
                    },
                    "elasticity_records": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": ("Optional precomputed Double-ML promo_elasticity_df rows."),
                    },
                    "model_type": {
                        "type": "string",
                        "description": "Optional model_type filter when records spans models.",
                    },
                    "reconciliation_method": {
                        "type": "string",
                        "description": ("Optional spatial/temporal reconciliation_method filter."),
                    },
                    "prefer_reconciled": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "When true, prefer reconciled leaf forecasts over base forecasts."
                        ),
                    },
                    "hierarchy_cols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional hierarchy columns (e.g. ['category', 'store']) for "
                            "bottom-up hierarchy_rollup aggregation."
                        ),
                    },
                    "risk_aversion_lambda": {
                        "type": "number",
                        "default": 0.25,
                        "description": (
                            "For mode='contract_volume': weight in [0, 1] blending expected "
                            "shortfall and CVaR tail shortfall."
                        ),
                    },
                    "cvar_alpha": {
                        "type": "number",
                        "default": 0.90,
                        "description": (
                            "For mode='contract_volume': tail confidence level in (0.5, 0.999) "
                            "for CVaR volume shortfall."
                        ),
                    },
                    "horizon": {
                        "type": "integer",
                        "default": 14,
                    },
                    "n_series": {
                        "type": "integer",
                        "default": 3,
                    },
                    "max_skus": {
                        "type": "integer",
                        "description": (
                            "For mode='assortment': maximum retained SKUs after delisting."
                        ),
                    },
                    "max_shelf_space": {
                        "type": "number",
                        "description": "For mode='assortment': maximum shelf space / facings.",
                    },
                    "walk_rate": {
                        "description": (
                            "For mode='assortment': optional explicit shopper walk-away rate."
                        ),
                    },
                    "prepacks": {
                        "type": "object",
                        "description": (
                            "For mode='prepacks': map of {pack_id: {size_id: units}} bundles."
                        ),
                    },
                    "allow_eaches": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "For mode='prepacks': allow single-unit open-stock top-up eaches."
                        ),
                    },
                    "transfer_cost": {
                        "description": (
                            "For mode='rebalancing': unit lateral transfer cost between nodes."
                        ),
                    },
                    "max_transfer_lead_time": {
                        "type": "number",
                        "default": 5.0,
                        "description": (
                            "For mode='rebalancing': maximum eligible transfer transit time."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        },
    ]
    return {str(spec["name"]): spec for spec in specs}
