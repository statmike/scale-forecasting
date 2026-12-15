"""3-Gate Anti-Overfitting Walk-Forward Evaluator orchestrating inner CV & Lockdown Fold."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..autoforecast.autofocus_loop import run_auto_session
from ..errors import ConfigError, get_logger
from ..models.base_model import BaseModel
from ..reconciliation import HierarchySpec, build_hierarchy
from .ensemble_blending import (
    blend_frame_with_series_weights as _blend_frame_with_series_weights,
)
from .oof_pooling import (
    extract_run_artifacts as _extract_run_artifacts,
)
from .oof_pooling import verify_oof_pool_compatibility
from .policy_weights import AutoPolicyWeights
from .ratchet_metrics import (
    CandidateEvaluation,
    split_inner_and_lockdown_panel,
)
from .ratchet_metrics import compute_ratchet_stats as _compute_ratchet_stats
from .sandbox import (
    execute_in_sandbox,
    validate_candidate_ast,
    verify_candidate_in_sandbox,
)
from .target_scorers import (
    compute_policy_oof_weights,
    materialize_ensemble_predictions,
    score_ensemble_weights_inner,
    score_ensemble_weights_lockdown,
    score_features_ridge,
    score_model_class,
    score_naive_baseline_inner,
    score_naive_baseline_lockdown,
    score_similarity_kernel,
)
from .targets import get_target_seed

_log = get_logger(__name__)

__all__ = [
    "CandidateEvaluation",
    "EvolutionEvaluator",
    "_blend_frame_with_series_weights",
    "_extract_run_artifacts",
    "split_inner_and_lockdown_panel",
    "verify_oof_pool_compatibility",
]

_MAX_BASELINE_CACHE_ENTRIES = 16
_baseline_session_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_baseline_session_cache_lock = threading.Lock()


class EvolutionEvaluator:
    """Evaluates candidate `# EVOLVE-BLOCK` programs on top of `Forecaster.auto()` or prior runs."""

    def __init__(
        self,
        data_df: pd.DataFrame | Any = None,
        *,
        from_runs: Sequence[Any] | None = None,
        from_run_ids: Sequence[str] | None = None,
        dataset_id: str = "scale_forecasting",
        project_id: str | None = None,
        region: str = "us-central1",
        target: str = "features",
        backend: str = "alphaevolve",
        tier: str = "first_light",
        where: str = "local",
        horizon: int | None = None,
        significance_alpha: float = 0.10,
        worst_decile_floor: float = -0.02,
        timeout_seconds: float = 20.0,
        ts_id_col: str = "ts_id",
        date_col: str = "ds",
        target_col: str = "y",
        freq: str | None = None,
    ) -> None:
        self.target = get_target_seed(target).target
        self.backend = backend
        self.tier = tier
        self.where = where
        self.significance_alpha = significance_alpha
        self.worst_decile_floor = worst_decile_floor
        self.timeout_seconds = timeout_seconds
        self.lockdown_oof_df: pd.DataFrame = pd.DataFrame()
        self.pool_diagnostics: dict[str, Any] = {}
        self.reigning_champion_model: str = ""

        # Detect whether we are running in post-run pool mode (zero base-model refitting)
        runs_list: list[Any] = []
        if from_runs is not None:
            runs_list.extend(from_runs)
        if from_run_ids is not None:
            runs_list.extend(from_run_ids)
        if data_df is not None and not isinstance(data_df, pd.DataFrame):
            runs_list.insert(0, data_df)

        if runs_list:
            self.mode = "post_run_pool"
            self.ts_id_col = "ts_id"
            self.date_col = "ds"
            self.target_col = "y"
            pool_bundle = verify_oof_pool_compatibility(
                runs_list,
                project_id=project_id,
                dataset_id=dataset_id,
                region=region,
                horizon=horizon,
            )
            self.oof_df = pool_bundle["inner_oof_df"].copy()
            self.lockdown_oof_df = pool_bundle["lockdown_oof_df"].copy()
            self.raw_predictions_df = pool_bundle["pooled_predictions_df"].copy()
            self.reigning_champion_model = str(pool_bundle["reigning_champion_model"])
            self.pool_diagnostics = dict(pool_bundle["pool_diagnostics"])
            self.forecaster = pool_bundle.get("primary_forecaster")
            self.session = getattr(self.forecaster, "auto_session", None)
            self.profile = getattr(self.session, "profile", None)
            self.profile_dict: dict[str, Any] = (
                self.profile.to_dict()
                if self.profile is not None and hasattr(self.profile, "to_dict")
                else {
                    "n_series": int(self.oof_df["ts_id"].nunique()),
                    "models_pooled": self.pool_diagnostics.get("models_pooled", []),
                    "reigning_champion_model": self.reigning_champion_model,
                }
            )
            self.horizon = int(
                horizon
                if horizon is not None
                else max(1, int(self.pool_diagnostics.get("lockdown_oof_timestamps", 7)))
            )
            # Reconstruct a lightweight inner_df from inner_oof_df for feature/model fallback
            self.inner_df = (
                self.oof_df.groupby(["ts_id", "ds"], as_index=False)
                .agg({"y_true": "first"})
                .rename(columns={"y_true": "y"})
            )
            self.lockdown_truth_df = (
                self.lockdown_oof_df.groupby(["ts_id", "ds"], as_index=False)
                .agg({"y_true": "first"})
                .rename(columns={"y_true": "y"})
            )
            self.lockdown_future_exog_df = self.lockdown_truth_df[["ts_id", "ds"]].copy()
        else:
            self.mode = "raw_panel"
            if not isinstance(data_df, pd.DataFrame):
                raise ConfigError(
                    "EvolutionEvaluator requires a pandas DataFrame or from_runs/from_run_ids."
                )
            self.ts_id_col = ts_id_col if ts_id_col in data_df.columns else "ts_id"
            self.date_col = date_col if date_col in data_df.columns else "ds"
            self.target_col = target_col if target_col in data_df.columns else "y"

            work = data_df.copy()
            if self.ts_id_col not in work.columns:
                work[self.ts_id_col] = "series_0"
            counts = work.groupby(self.ts_id_col)[self.target_col].count()
            min_obs = int(counts.min()) if not counts.empty else 28
            self.horizon = int(horizon) if horizon is not None else max(3, min(7, min_obs // 5))

            (
                self.inner_df,
                self.lockdown_truth_df,
                self.lockdown_future_exog_df,
            ) = split_inner_and_lockdown_panel(
                work,
                self.horizon,
                ts_id_col=self.ts_id_col,
                date_col=self.date_col,
                target_col=self.target_col,
            )

            if self.target in ("features", "model", "similarity_kernel"):
                from ..policy.panel_profiler import inspect_panel_for_auto

                self.profile = inspect_panel_for_auto(
                    self.inner_df,
                    ts_id_col=self.ts_id_col,
                    date_col=self.date_col,
                    target_col=self.target_col,
                    freq=freq,
                    horizon=self.horizon,
                )
                self.session = None
                self.config = None
                self.forecaster = None
                self.profile_dict = self.profile.to_dict()
                self.oof_df = pd.DataFrame()
                self.raw_predictions_df = pd.DataFrame()
            else:
                # Run run_auto_session() on the Inner Evolution Panel with full-content LRU cache
                panel_digest = hashlib.sha256(
                    pd.util.hash_pandas_object(self.inner_df, index=True).to_numpy().tobytes()
                ).hexdigest()[:16]
                cache_key = (
                    panel_digest,
                    tuple(self.inner_df.columns),
                    self.ts_id_col,
                    self.date_col,
                    self.target_col,
                    self.horizon,
                    freq,
                    self.tier,
                    self.where,
                )
                with _baseline_session_cache_lock:
                    cached_session = _baseline_session_cache.get(cache_key)
                    if cached_session is not None:
                        _baseline_session_cache.move_to_end(cache_key)
                if cached_session is None:
                    fast_models = ["naive_seasonal", "naive_drift", "holtwinters"]
                    exog_only_cols = [
                        c
                        for c in self.lockdown_future_exog_df.columns
                        if c not in (self.ts_id_col, self.date_col, self.target_col)
                        and pd.api.types.is_numeric_dtype(self.lockdown_future_exog_df[c])
                    ]
                    fut_exog_arg = (
                        self.lockdown_future_exog_df[
                            [self.ts_id_col, self.date_col, *exog_only_cols]
                        ]
                        if exog_only_cols
                        else None
                    )
                    cached_session = run_auto_session(
                        self.inner_df,
                        future_df=fut_exog_arg,
                        tier=self.tier,
                        where=self.where,
                        models=fast_models,
                        baselines=["naive_seasonal"],
                        hpo=False,
                        calibration=False,
                        explainability=False,
                        n_folds=1,
                        autofocus=False,
                        horizon=self.horizon,
                        ts_id_col=self.ts_id_col,
                        date_col=self.date_col,
                        target_col=self.target_col,
                        freq=freq,
                    )
                    with _baseline_session_cache_lock:
                        _baseline_session_cache[cache_key] = cached_session
                        _baseline_session_cache.move_to_end(cache_key)
                        while len(_baseline_session_cache) > _MAX_BASELINE_CACHE_ENTRIES:
                            _baseline_session_cache.popitem(last=False)
                self.session = cached_session
                champ_rec = self.session.champion_record()
                self.config = (
                    champ_rec.config if champ_rec is not None else self.session.blueprint.config
                )
                self.forecaster = None
                self.profile = self.session.profile
                self.profile_dict = self.profile.to_dict()
                self.oof_df = self.session.oof_df.copy()
                self.raw_predictions_df = self.session.raw_predictions_df.copy()

        self.simplex_sum: float | None = self._resolve_evaluator_simplex_sum()
        self.hierarchy_spec: HierarchySpec | None = self._resolve_evaluator_hierarchy_spec()
        if (
            self.mode == "raw_panel"
            and self.hierarchy_spec is not None
            and not self.lockdown_truth_df.empty
            and "__total__" not in set(self.lockdown_truth_df[self.ts_id_col].astype(str))
        ):
            f_cfg = getattr(self, "config", None) or getattr(self.forecaster, "config", None)
            if (
                f_cfg is not None
                and getattr(f_cfg, "hierarchy", None) is not None
                and f_cfg.hierarchy.enabled
                and f_cfg.hierarchy.levels
                and all(
                    c in self.lockdown_truth_df.columns
                    for lvl in f_cfg.hierarchy.levels
                    for c in (lvl if isinstance(lvl, (list, tuple)) else [lvl])
                )
            ):
                try:
                    self.lockdown_truth_df, _ = build_hierarchy(self.lockdown_truth_df, f_cfg)
                except Exception as exc:  # noqa: BLE001 - best-effort lockdown hierarchy expansion
                    _log.debug("Lockdown hierarchy expansion skipped: %r", exc)

        # Precompute baseline inner CV losses and held-out lockdown fold losses for the target
        (
            self.baseline_score,
            self.series_losses_base,
            self.point_losses_base,
            self.lockdown_baseline_score,
        ) = self._compute_target_baselines()

    def _resolve_evaluator_simplex_sum(self) -> float | None:
        """Resolve compositional simplex constant sum `S` when active on the panel or config."""
        f_cfg = getattr(self.forecaster, "config", None) or getattr(
            self.forecaster, "_config", None
        )
        if f_cfg is not None and getattr(f_cfg, "features", None) is not None:
            if f_cfg.features.simplex_sum is not None:
                return float(f_cfg.features.simplex_sum)
            if getattr(f_cfg.features, "transform", "none") in ("clr", "ilr"):
                return float(self.profile_dict.get("simplex_total") or 1.0)
        if bool(self.profile_dict.get("is_compositional_simplex", False)):
            st = self.profile_dict.get("simplex_total")
            return float(st) if st is not None else 1.0
        if not self.oof_df.empty and "model_type" in self.oof_df.columns:
            m_types = [str(m).lower() for m in self.oof_df["model_type"].unique()]
            if any("@transform_clr" in m or "@transform_ilr" in m for m in m_types):
                st = self.profile_dict.get("simplex_total")
                return float(st) if st is not None else 1.0
            if (
                {"ts_id", "y_true"}.issubset(self.oof_df.columns)
                and self.oof_df["ts_id"].nunique() >= 2
                and "__total__" not in set(self.oof_df["ts_id"].astype(str))
            ):
                d_col = "ds" if "ds" in self.oof_df.columns else "forecast_date"
                if d_col in self.oof_df.columns:
                    first_m = self.oof_df["model_type"].iloc[0]
                    sub_m = self.oof_df[self.oof_df["model_type"] == first_m]
                    y_vals = pd.to_numeric(sub_m["y_true"], errors="coerce").to_numpy(dtype=float)
                    if len(y_vals) > 0 and np.all(y_vals[np.isfinite(y_vals)] >= -1e-9):
                        sums = sub_m.groupby(d_col)["y_true"].sum().to_numpy(dtype=float)
                        if len(sums) >= 2:
                            if np.all(np.abs(sums - 1.0) <= 1e-3):
                                return 1.0
                            if np.all(np.abs(sums - 100.0) <= 1e-2):
                                return 100.0
        return None

    def _resolve_evaluator_hierarchy_spec(self) -> HierarchySpec | None:
        """Resolve `HierarchySpec` when hierarchical reconciliation is active on the panel."""
        if self.session is not None:
            champ_out = getattr(self.session, "champion_outputs", None)
            if isinstance(champ_out, Mapping) and isinstance(
                champ_out.get("hierarchy_spec"), HierarchySpec
            ):
                return champ_out["hierarchy_spec"]
        f_cfg = getattr(self.forecaster, "config", None) or getattr(
            self.forecaster, "_config", None
        )
        if (
            f_cfg is not None
            and getattr(f_cfg, "hierarchy", None) is not None
            and f_cfg.hierarchy.enabled
            and f_cfg.hierarchy.levels
            and isinstance(self.inner_df, pd.DataFrame)
            and not self.inner_df.empty
            and all(
                c in self.inner_df.columns
                for lvl in f_cfg.hierarchy.levels
                for c in (lvl if isinstance(lvl, (list, tuple)) else [lvl])
            )
        ):
            try:
                base_inner = self.inner_df[
                    ~self.inner_df[self.ts_id_col].astype(str).str.contains("=|__total__")
                ]
                if not base_inner.empty:
                    _, spec = build_hierarchy(base_inner, f_cfg)
                    return spec
            except Exception as exc:  # noqa: BLE001 - fallback to OOF structure inspection
                _log.debug("Evolve hierarchy spec build fell back to OOF inspection: %s", exc)
        if not self.oof_df.empty and "ts_id" in self.oof_df.columns:
            all_ids = sorted(self.oof_df["ts_id"].astype(str).unique())
            if "__total__" in all_ids:
                bottom_ids = tuple(sorted(t for t in all_ids if t != "__total__" and "=" not in t))
                mid_ids = tuple(sorted(t for t in all_ids if t != "__total__" and "=" in t))
                if len(bottom_ids) >= 2:
                    node_ids = ("__total__", *mid_ids, *bottom_ids)
                    n_b = len(bottom_ids)
                    s_rows: list[np.ndarray] = [np.ones(n_b, dtype=float)]
                    d_col = "ds" if "ds" in self.oof_df.columns else "forecast_date"
                    piv = (
                        self.oof_df.groupby([d_col, "ts_id"], as_index=False)["y_true"]
                        .first()
                        .pivot(index=d_col, columns="ts_id", values="y_true")
                    )
                    b_mat = piv[list(bottom_ids)].to_numpy(dtype=float)
                    from scipy.optimize import nnls

                    for mid_id in mid_ids:
                        y_m = piv[mid_id].to_numpy(dtype=float)
                        valid_rows = np.all(np.isfinite(b_mat), axis=1) & np.isfinite(y_m)
                        matched_row: np.ndarray | None = None
                        if np.any(valid_rows):
                            b_valid = b_mat[valid_rows]
                            y_valid = y_m[valid_rows]
                            try:
                                nnls_sol, _ = nnls(b_valid, y_valid)
                                cand_row = np.asarray(
                                    np.clip(np.round(nnls_sol), 0.0, 1.0), dtype=float
                                )
                                if np.allclose(b_valid @ cand_row, y_valid, atol=1e-3, rtol=1e-3):
                                    matched_row = cand_row
                            except (ValueError, RuntimeError):
                                matched_row = None
                            if matched_row is None:
                                ls_sol, _, _, _ = np.linalg.lstsq(b_valid, y_valid, rcond=None)
                                matched_row = np.asarray(
                                    np.clip(np.round(ls_sol), 0.0, 1.0), dtype=float
                                )
                        if matched_row is None:
                            matched_row = np.zeros(n_b, dtype=float)
                        s_rows.append(matched_row)
                    for idx_b in range(n_b):
                        e_row = np.zeros(n_b, dtype=float)
                        e_row[idx_b] = 1.0
                        s_rows.append(e_row)
                    s_mat = np.vstack(s_rows)
                    level_nodes: dict[str, tuple[str, ...]] = {
                        "__total__": ("__total__",),
                        "__bottom__": bottom_ids,
                    }
                    if mid_ids:
                        level_nodes["hierarchy"] = mid_ids
                    return HierarchySpec(
                        node_ids=node_ids,
                        bottom_ids=bottom_ids,
                        level_nodes=level_nodes,
                        summing_matrix=s_mat,
                    )
        return None

    def _compute_target_baselines(
        self,
    ) -> tuple[float, list[float], list[float], float]:
        """Compute inner-CV and held-out lockdown baseline scores for ``self.target``."""
        if self.target == "features":
            s_base, p_base = self._eval_features_ridge(
                self.inner_df, feature_fn=None, is_lockdown=False
            )
            lock_s, _ = self._eval_features_ridge(
                self.inner_df,
                feature_fn=None,
                is_lockdown=True,
                lockdown_truth_df=self.lockdown_truth_df,
            )
            return float(np.mean(s_base)), s_base, p_base, float(np.mean(lock_s))

        if self.target == "ensemble":
            all_models = sorted(self.oof_df["model_type"].astype(str).unique())
            base_models = [m for m in all_models if not m.startswith("ensemble_")]
            candidates_by_name: dict[str, tuple[list[float], list[float], float]] = {}
            for m_name in all_models:
                s_m, p_m = self._score_ensemble_weights_inner({m_name: 1.0})
                l_m = self._score_ensemble_weights_lockdown({m_name: 1.0})
                candidates_by_name[m_name] = (s_m, p_m, l_m)
            if base_models and "ensemble_mean" not in candidates_by_name:
                w_eq = {m: 1.0 / len(base_models) for m in base_models}
                s_eq, p_eq = self._score_ensemble_weights_inner(w_eq)
                l_eq = self._score_ensemble_weights_lockdown(w_eq)
                candidates_by_name["ensemble_mean"] = (s_eq, p_eq, l_eq)

            # Identify the reigning #1 champion across all base models and built-in ensemble_* rows
            ranked_models = sorted(
                candidates_by_name.keys(),
                key=lambda m: float(np.mean(candidates_by_name[m][0])),
            )
            best_overall = ranked_models[0] if ranked_models else "ensemble_mean"
            self.reigning_champion_model = best_overall
            self.pool_diagnostics.setdefault("reigning_champion_model", best_overall)
            self.pool_diagnostics.setdefault("models_pooled", all_models)

            if self.mode == "post_run_pool":
                s_b, p_b, l_b = candidates_by_name[best_overall]
                return float(np.mean(s_b)), s_b, p_b, l_b

            # P0-5: Never peek at Held-Out Lockdown Fold outcomes when choosing the benchmark.
            # In raw_panel mode, always benchmark against the fixed pre-declared ensemble_mean.
            base_name = "ensemble_mean" if "ensemble_mean" in candidates_by_name else best_overall
            self.reigning_champion_model = base_name
            self.pool_diagnostics["reigning_champion_model"] = base_name
            s_m, p_m, l_m = candidates_by_name[base_name]
            return float(np.mean(s_m)), s_m, p_m, l_m

        if self.target == "model":
            s_base, p_base = self._eval_naive_baseline_inner()
            lock_score = self._eval_naive_baseline_lockdown()
            return float(np.mean(s_base)), s_base, p_base, lock_score

        if self.target == "similarity_kernel":
            s_base, p_base = self._eval_similarity_kernel(
                self.inner_df, kernel_fn=None, is_lockdown=False
            )
            lock_s, _ = self._eval_similarity_kernel(
                self.inner_df,
                kernel_fn=None,
                is_lockdown=True,
                lockdown_truth_df=self.lockdown_truth_df,
            )
            return float(np.mean(s_base)), s_base, p_base, float(np.mean(lock_s))

        # target == "policy"
        base_models = sorted(
            m
            for m in self.oof_df["model_type"].astype(str).unique()
            if not m.startswith("ensemble_")
        )
        if not base_models:
            base_models = sorted(self.oof_df["model_type"].astype(str).unique())
        w_base = {m: 1.0 / max(1, len(base_models)) for m in base_models}
        s_base, p_base = self._score_ensemble_weights_inner(w_base)
        lock_score = self._score_ensemble_weights_lockdown(w_base)
        return float(np.mean(s_base)), s_base, p_base, lock_score

    def _eval_features_ridge(
        self,
        panel_df: pd.DataFrame,
        feature_fn: Any | None,
        *,
        is_lockdown: bool,
        lockdown_truth_df: pd.DataFrame | None = None,
        candidate_code: str | None = None,
        entrypoint: str | None = None,
    ) -> tuple[list[float], list[float]]:
        return score_features_ridge(
            self,
            panel_df,
            feature_fn,
            is_lockdown=is_lockdown,
            lockdown_truth_df=lockdown_truth_df,
            candidate_code=candidate_code,
            entrypoint=entrypoint,
            timeout_seconds=self.timeout_seconds,
        )

    def _score_ensemble_weights_inner(self, weights: Any) -> tuple[list[float], list[float]]:
        return score_ensemble_weights_inner(self, weights)

    def _score_ensemble_weights_lockdown(self, weights: Any) -> float:
        return score_ensemble_weights_lockdown(self, weights)

    def materialize_ensemble_predictions(
        self, weights: Any, *, model_label: str = "ensemble_evolved"
    ) -> pd.DataFrame | None:
        return materialize_ensemble_predictions(self, weights, model_label=model_label)

    def _eval_naive_baseline_inner(self) -> tuple[list[float], list[float]]:
        return score_naive_baseline_inner(self)

    def _eval_naive_baseline_lockdown(self) -> float:
        return score_naive_baseline_lockdown(self)

    def _eval_model_class(
        self,
        model_cls: type[BaseModel] | None,
        *,
        is_lockdown: bool,
        candidate_code: str | None = None,
        entrypoint: str | None = None,
    ) -> tuple[list[float], list[float]]:
        return score_model_class(
            self,
            model_cls,
            is_lockdown=is_lockdown,
            candidate_code=candidate_code,
            entrypoint=entrypoint,
            timeout_seconds=self.timeout_seconds,
        )

    def _eval_similarity_kernel(
        self,
        panel_df: pd.DataFrame,
        kernel_fn: Any | None,
        *,
        is_lockdown: bool,
        lockdown_truth_df: pd.DataFrame | None = None,
        candidate_code: str | None = None,
        entrypoint: str | None = None,
    ) -> tuple[list[float], list[float]]:
        return score_similarity_kernel(
            self,
            panel_df,
            kernel_fn,
            is_lockdown=is_lockdown,
            lockdown_truth_df=lockdown_truth_df,
            candidate_code=candidate_code,
            entrypoint=entrypoint,
            timeout_seconds=self.timeout_seconds,
        )

    def evaluate_candidate_inner(
        self,
        code: str,
        *,
        generation: int = 1,
    ) -> CandidateEvaluation:
        """Evaluate ``code`` through Pre-Gate (AST + Causality), Gate 1, and Gate 2."""
        t0 = time.monotonic()
        cand_id = f"cand_{self.target}_g{generation:02d}"
        spec = get_target_seed(self.target)

        # Pre-Gate 1: AST Security Sandbox
        ast_res = validate_candidate_ast(code)
        if not ast_res.valid:
            return CandidateEvaluation(
                candidate_id=cand_id,
                generation=generation,
                target=self.target,
                backend=self.backend,
                code=code,
                ast_valid=False,
                causal_valid=False,
                inner_cv_score=float("inf"),
                baseline_score=self.baseline_score,
                inner_fva_pct=0.0,
                dm_stat=0.0,
                dm_pvalue=1.0,
                worst_decile_fva_pct=-1.0,
                gate1_passed=False,
                gate2_passed=False,
                lockdown_baseline_score=self.lockdown_baseline_score,
                lockdown_candidate_score=float("inf"),
                gate3_passed=False,
                promoted=False,
                status="rejected_ast",
                rejection_reason=f"Pre-Gate AST Sandbox Violation: {ast_res.reason}",
                wall_seconds=time.monotonic() - t0,
            )

        # Pre-Gate 2: Isolated Subprocess Compilation + Temporal Causality Verification (P0-07)
        try:
            verify_status, verify_payload = verify_candidate_in_sandbox(
                code,
                spec.entrypoint,
                self.target,
                self.inner_df,
                target_col=self.target_col,
                time_col=self.date_col,
                id_col=self.ts_id_col,
                horizon=self.horizon,
                freq=str(self.profile_dict.get("freq", "D")),
                timeout_seconds=self.timeout_seconds,
            )
        except TimeoutError as exc:
            _log.debug("Candidate %s (gen %d) sandbox timeout: %r", cand_id, generation, exc)
            return CandidateEvaluation(
                candidate_id=cand_id,
                generation=generation,
                target=self.target,
                backend=self.backend,
                code=code,
                ast_valid=True,
                causal_valid=False,
                inner_cv_score=float("inf"),
                baseline_score=self.baseline_score,
                inner_fva_pct=0.0,
                dm_stat=0.0,
                dm_pvalue=1.0,
                worst_decile_fva_pct=-1.0,
                gate1_passed=False,
                gate2_passed=False,
                lockdown_baseline_score=self.lockdown_baseline_score,
                lockdown_candidate_score=float("inf"),
                gate3_passed=False,
                promoted=False,
                status="rejected_runtime",
                rejection_reason=f"Candidate sandbox timeout: {exc}",
                wall_seconds=time.monotonic() - t0,
            )
        except Exception as exc:  # noqa: BLE001 - compilation/sandbox failure rejected cleanly
            _log.debug("Candidate %s (gen %d) compilation failed: %r", cand_id, generation, exc)
            return CandidateEvaluation(
                candidate_id=cand_id,
                generation=generation,
                target=self.target,
                backend=self.backend,
                code=code,
                ast_valid=True,
                causal_valid=False,
                inner_cv_score=float("inf"),
                baseline_score=self.baseline_score,
                inner_fva_pct=0.0,
                dm_stat=0.0,
                dm_pvalue=1.0,
                worst_decile_fva_pct=-1.0,
                gate1_passed=False,
                gate2_passed=False,
                lockdown_baseline_score=self.lockdown_baseline_score,
                lockdown_candidate_score=float("inf"),
                gate3_passed=False,
                promoted=False,
                status="rejected_compile",
                rejection_reason=f"Candidate compilation error: {exc}",
                wall_seconds=time.monotonic() - t0,
            )

        if verify_status == "COMPILE_ERR":
            return CandidateEvaluation(
                candidate_id=cand_id,
                generation=generation,
                target=self.target,
                backend=self.backend,
                code=code,
                ast_valid=True,
                causal_valid=False,
                inner_cv_score=float("inf"),
                baseline_score=self.baseline_score,
                inner_fva_pct=0.0,
                dm_stat=0.0,
                dm_pvalue=1.0,
                worst_decile_fva_pct=-1.0,
                gate1_passed=False,
                gate2_passed=False,
                lockdown_baseline_score=self.lockdown_baseline_score,
                lockdown_candidate_score=float("inf"),
                gate3_passed=False,
                promoted=False,
                status="rejected_compile",
                rejection_reason=f"Candidate compilation error: {verify_payload}",
                wall_seconds=time.monotonic() - t0,
            )

        causal_ok = bool(verify_payload)
        if not causal_ok:
            return CandidateEvaluation(
                candidate_id=cand_id,
                generation=generation,
                target=self.target,
                backend=self.backend,
                code=code,
                ast_valid=True,
                causal_valid=False,
                inner_cv_score=float("inf"),
                baseline_score=self.baseline_score,
                inner_fva_pct=0.0,
                dm_stat=0.0,
                dm_pvalue=1.0,
                worst_decile_fva_pct=-1.0,
                gate1_passed=False,
                gate2_passed=False,
                lockdown_baseline_score=self.lockdown_baseline_score,
                lockdown_candidate_score=float("inf"),
                gate3_passed=False,
                promoted=False,
                status="rejected_leakage",
                rejection_reason=(
                    "Pre-Gate Temporal Causality Violation: candidate failed "
                    "verify_no_future_leakage() (perturbing y[T-H:] += 1e6 "
                    "altered earlier timestamps)."
                ),
                wall_seconds=time.monotonic() - t0,
            )

        # Inner Walk-Forward CV Evaluation (every target executes in isolated killable subprocess)
        try:
            if self.target == "features":
                s_cand, p_cand = self._eval_features_ridge(
                    self.inner_df,
                    feature_fn=None,
                    is_lockdown=False,
                    candidate_code=code,
                    entrypoint=spec.entrypoint,
                )
            elif self.target == "ensemble":
                w_cand = execute_in_sandbox(
                    code,
                    spec.entrypoint,
                    self.oof_df.copy(),
                    self.profile_dict,
                    timeout_seconds=self.timeout_seconds,
                )
                if (
                    not isinstance(w_cand, (Mapping, pd.DataFrame))
                    or (isinstance(w_cand, Mapping) and not w_cand)
                    or (isinstance(w_cand, pd.DataFrame) and w_cand.empty)
                ):
                    raise ValueError(
                        "compute_evolved_weights returned empty or unsupported weights."
                    )
                s_cand, p_cand = self._score_ensemble_weights_inner(w_cand)
            elif self.target == "model":
                s_cand, p_cand = self._eval_model_class(
                    None,
                    is_lockdown=False,
                    candidate_code=code,
                    entrypoint=spec.entrypoint,
                )
            elif self.target == "similarity_kernel":
                s_cand, p_cand = self._eval_similarity_kernel(
                    self.inner_df,
                    kernel_fn=None,
                    is_lockdown=False,
                    candidate_code=code,
                    entrypoint=spec.entrypoint,
                )
            else:
                # target == "policy"
                base_w = AutoPolicyWeights.from_defaults()
                evolved_w = execute_in_sandbox(
                    code,
                    spec.entrypoint,
                    base_w,
                    timeout_seconds=self.timeout_seconds,
                )
                if isinstance(evolved_w, Mapping):
                    evolved_w = AutoPolicyWeights.from_dict(evolved_w)
                if not isinstance(evolved_w, AutoPolicyWeights):
                    raise ValueError("evolve_policy_weights must return AutoPolicyWeights.")
                w_pol = compute_policy_oof_weights(self.oof_df, evolved_w)
                s_cand, p_cand = self._score_ensemble_weights_inner(w_pol)
        except Exception as exc:  # noqa: BLE001 - runtime exception inside candidate
            _log.debug("Candidate %s (gen %d) inner CV failed: %r", cand_id, generation, exc)
            return CandidateEvaluation(
                candidate_id=cand_id,
                generation=generation,
                target=self.target,
                backend=self.backend,
                code=code,
                ast_valid=True,
                causal_valid=True,
                inner_cv_score=float("inf"),
                baseline_score=self.baseline_score,
                inner_fva_pct=0.0,
                dm_stat=0.0,
                dm_pvalue=1.0,
                worst_decile_fva_pct=-1.0,
                gate1_passed=False,
                gate2_passed=False,
                lockdown_baseline_score=self.lockdown_baseline_score,
                lockdown_candidate_score=float("inf"),
                gate3_passed=False,
                promoted=False,
                status="rejected_runtime",
                rejection_reason=f"Candidate execution failed on Inner CV: {exc}",
                wall_seconds=time.monotonic() - t0,
            )

        stats = _compute_ratchet_stats(
            s_cand,
            self.series_losses_base,
            p_cand,
            self.point_losses_base,
            significance_alpha=self.significance_alpha,
            worst_decile_floor=self.worst_decile_floor,
            horizon=self.horizon,
        )
        status = (
            "passed_inner_gates"
            if (stats["gate1_passed"] and stats["gate2_passed"])
            else ("rejected_gate1" if not stats["gate1_passed"] else "rejected_gate2")
        )
        return CandidateEvaluation(
            candidate_id=cand_id,
            generation=generation,
            target=self.target,
            backend=self.backend,
            code=code,
            ast_valid=True,
            causal_valid=True,
            inner_cv_score=float(stats["inner_cv_score"]),
            baseline_score=self.baseline_score,
            inner_fva_pct=float(stats["inner_fva_pct"]),
            dm_stat=float(stats["dm_stat"]),
            dm_pvalue=float(stats["dm_pvalue"]),
            worst_decile_fva_pct=float(stats["worst_decile_fva_pct"]),
            gate1_passed=bool(stats["gate1_passed"]),
            gate2_passed=bool(stats["gate2_passed"]),
            lockdown_baseline_score=self.lockdown_baseline_score,
            lockdown_candidate_score=float("nan"),
            gate3_passed=False,
            promoted=False,
            status=status,
            rejection_reason=stats["rejection_reason"],
            wall_seconds=time.monotonic() - t0,
            series_losses_candidate=tuple(s_cand),
            series_losses_baseline=tuple(self.series_losses_base),
            point_losses_candidate=tuple(p_cand),
            point_losses_baseline=tuple(self.point_losses_base),
        )

    def evaluate_lockdown_gate3(
        self,
        cand_eval: CandidateEvaluation,
    ) -> CandidateEvaluation:
        """Evaluate the winning inner-CV candidate **once** on the Held-Out Lockdown Fold."""
        if not cand_eval.ast_valid or not cand_eval.causal_valid:
            return cand_eval
        t0 = time.monotonic()
        spec = get_target_seed(self.target)
        try:
            if self.target == "features":
                s_lock, _ = self._eval_features_ridge(
                    self.inner_df,
                    feature_fn=None,
                    is_lockdown=True,
                    lockdown_truth_df=self.lockdown_truth_df,
                    candidate_code=cand_eval.code,
                    entrypoint=spec.entrypoint,
                )
                lock_cand_score = float(np.mean(s_lock)) if s_lock else float("inf")
            elif self.target == "ensemble":
                w_cand = execute_in_sandbox(
                    cand_eval.code,
                    spec.entrypoint,
                    self.oof_df.copy(),
                    self.profile_dict,
                    timeout_seconds=self.timeout_seconds,
                )
                lock_cand_score = self._score_ensemble_weights_lockdown(w_cand)
            elif self.target == "model":
                s_lock, _ = self._eval_model_class(
                    None,
                    is_lockdown=True,
                    candidate_code=cand_eval.code,
                    entrypoint=spec.entrypoint,
                )
                lock_cand_score = float(np.mean(s_lock)) if s_lock else float("inf")
            elif self.target == "similarity_kernel":
                s_lock, _ = self._eval_similarity_kernel(
                    self.inner_df,
                    kernel_fn=None,
                    is_lockdown=True,
                    lockdown_truth_df=self.lockdown_truth_df,
                    candidate_code=cand_eval.code,
                    entrypoint=spec.entrypoint,
                )
                lock_cand_score = float(np.mean(s_lock)) if s_lock else float("inf")
            else:
                base_w = AutoPolicyWeights.from_defaults()
                evolved_w = execute_in_sandbox(
                    cand_eval.code,
                    spec.entrypoint,
                    base_w,
                    timeout_seconds=self.timeout_seconds,
                )
                if isinstance(evolved_w, Mapping):
                    evolved_w = AutoPolicyWeights.from_dict(evolved_w)
                w_pol = compute_policy_oof_weights(self.oof_df, evolved_w)
                lock_cand_score = self._score_ensemble_weights_lockdown(w_pol)
        except Exception as exc:  # noqa: BLE001 - lockdown runtime failure rejects at Gate 3
            _log.debug("Candidate %s lockdown Gate 3 failed: %r", cand_eval.candidate_id, exc)
            return CandidateEvaluation(
                **{
                    **cand_eval.__dict__,
                    "lockdown_candidate_score": float("inf"),
                    "gate3_passed": False,
                    "promoted": False,
                    "status": "rejected_gate3",
                    "rejection_reason": (
                        "Gate 3 (Held-Out Lockdown Fold): "
                        f"execution failed on lockdown fold ({exc})."
                    ),
                    "wall_seconds": cand_eval.wall_seconds + (time.monotonic() - t0),
                }
            )

        gate3_passed = bool(
            math.isfinite(lock_cand_score) and lock_cand_score < self.lockdown_baseline_score - 1e-9
        )
        promoted = bool(cand_eval.gate1_passed and cand_eval.gate2_passed and gate3_passed)
        if promoted:
            status = "promoted_champion"
            rejection_reason = None
        elif not cand_eval.gate1_passed or not cand_eval.gate2_passed:
            status = cand_eval.status
            rejection_reason = cand_eval.rejection_reason
        else:
            status = "rejected_gate3"
            rejection_reason = (
                f"Gate 3 (Held-Out Lockdown Fold): candidate improved inner CV "
                f"({cand_eval.inner_cv_score:.4f} < {cand_eval.baseline_score:.4f}) "
                f"but degraded or failed to beat baseline on the unseen lockdown fold "
                f"({lock_cand_score:.4f} >= {self.lockdown_baseline_score:.4f}). "
                f"Ratcheted back to Forecaster.auto() baseline."
            )

        return CandidateEvaluation(
            **{
                **cand_eval.__dict__,
                "lockdown_candidate_score": lock_cand_score,
                "gate3_passed": gate3_passed,
                "promoted": promoted,
                "status": status,
                "rejection_reason": rejection_reason,
                "wall_seconds": cand_eval.wall_seconds + (time.monotonic() - t0),
            }
        )
