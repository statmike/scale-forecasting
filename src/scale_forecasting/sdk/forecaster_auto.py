"""Forecaster initialization, config loaders, Auto-Forecaster, Autofocus, and Evolve methods."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from ..config import RunConfig, load_config
from ..errors import get_logger
from ..registry.ids import make_run_id

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pandas as pd

    from ..settings import Settings
from .contracts import class_or_instance_method as _class_or_instance_method

_log = get_logger(__name__)


class ForecasterAutoMixin:
    """Initialization, Auto-Forecaster, Autofocus, and Evolve methods for Forecaster."""

    if TYPE_CHECKING:

        def run(self, *args: Any, **kwargs: Any) -> Any: ...
        def leaderboard_df(
            self, run_id: str | None = None, *, all_metrics: bool = False
        ) -> pd.DataFrame: ...
        def fva_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def horizon_decay_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def bias_report_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def attributions_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def _effective_config_for_run(self, run_id: str) -> RunConfig: ...

    def __init__(
        self,
        config: RunConfig | Mapping[str, Any],
        *,
        settings: Settings | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        predictions_df: pd.DataFrame | None = None,
    ) -> None:
        self._config = RunConfig.model_validate(config) if isinstance(config, Mapping) else config
        self._settings = settings
        self._auto_session: Any = None
        self._data: pd.DataFrame | None = data
        self._oof_df: pd.DataFrame | None = oof_df
        self._predictions_df: pd.DataFrame | None = predictions_df

    @property
    def auto_session(self) -> Any:
        """Return the attached :class:`~scale_forecasting.auto.AutoForecastSession` instance."""
        return self._auto_session

    @classmethod
    def profile_data(
        cls,
        data: Any,
        *,
        horizon: int | None = None,
        ts_id_col: str | None = None,
        date_col: str | None = None,
        target_col: str | None = None,
        freq: str | None = None,
        settings: Settings | None = None,
    ) -> pd.DataFrame:
        """Run a fast Step 0 Data Profile & Readiness scan on ``data`` (DataFrame or BigQuery table)
        and return the 7-row readiness ``DataFrame`` without launching any models.
        """
        from ..policy.panel_profiler import inspect_panel_for_auto

        prof = inspect_panel_for_auto(
            data,
            horizon=horizon,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            freq=freq,
            settings=settings,
        )
        return prof.to_df()

    @classmethod
    def build_config(
        cls,
        data: Any,
        *,
        tier: str = "wide_field",
        where: str = "auto",
        goal: str = "accuracy",
        allowed_families: Sequence[str] | None = None,
        base_config: RunConfig | Mapping[str, Any] | str | Path | None = None,
        overrides: Mapping[str, Any] | None = None,
        models: Sequence[str] | None = None,
        include_models: Sequence[str] | None = None,
        exclude_models: Sequence[str] | None = None,
        baselines: str | Sequence[str] | None = "auto",
        holidays: Sequence[str] | str | None = None,
        decision_metric: str | None = None,
        n_folds: int | None = None,
        hpo: bool | Mapping[str, Any] | None = None,
        ensemble: bool | Sequence[str] | Mapping[str, Any] | None = None,
        explainability: bool = True,
        calibration: Any = None,
        max_minutes: float | None = None,
        max_wall_clock_minutes: float | None = None,
        max_usd: float | None = None,
        only_available_models: bool = True,
        future_df: pd.DataFrame | None = None,
        ts_id_col: str | None = None,
        date_col: str | None = None,
        target_col: str | None = None,
        freq: str | None = None,
        horizon: int | None = None,
        run_name: str | None = None,
        settings: Settings | None = None,
    ) -> Any:
        """Compile a Glass-Box :class:`~scale_forecasting.auto.ConfigBlueprint` from ``data``."""
        from ..autoforecast.blueprint import build_config

        return build_config(
            data,
            tier=tier,
            where=where,
            goal=goal,
            allowed_families=allowed_families,
            base_config=base_config,
            overrides=overrides,
            models=models,
            include_models=include_models,
            exclude_models=exclude_models,
            baselines=baselines,
            holidays=holidays,
            decision_metric=decision_metric,
            n_folds=n_folds,
            hpo=hpo,
            ensemble=ensemble,
            explainability=explainability,
            calibration=calibration,
            max_minutes=max_minutes,
            max_wall_clock_minutes=max_wall_clock_minutes,
            max_usd=max_usd,
            only_available_models=only_available_models,
            future_df=future_df,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            freq=freq,
            horizon=horizon,
            run_name=run_name,
            settings=settings,
        )

    @classmethod
    def auto(
        cls,
        data: Any,
        *,
        tier: str = "wide_field",
        where: str = "auto",
        goal: str = "accuracy",
        allowed_families: Sequence[str] | None = None,
        base_config: RunConfig | Mapping[str, Any] | str | Path | None = None,
        overrides: Mapping[str, Any] | None = None,
        models: Sequence[str] | None = None,
        include_models: Sequence[str] | None = None,
        exclude_models: Sequence[str] | None = None,
        baselines: str | Sequence[str] | None = "auto",
        holidays: Sequence[str] | str | None = None,
        decision_metric: str | None = None,
        n_folds: int | None = None,
        hpo: bool | Mapping[str, Any] | None = None,
        ensemble: bool | Sequence[str] | Mapping[str, Any] | None = None,
        explainability: bool = True,
        calibration: Any = None,
        autofocus: bool = True,
        autofocus_mode: str = "dag",
        max_passes: int | None = None,
        max_autofocus_passes: int | None = None,
        max_minutes: float | None = None,
        max_wall_clock_minutes: float | None = None,
        max_usd: float | None = None,
        min_confidence: float = 0.35,
        step_by_step: bool = False,
        execute: bool = True,
        future_df: pd.DataFrame | None = None,
        ts_id_col: str | None = None,
        date_col: str | None = None,
        target_col: str | None = None,
        freq: str | None = None,
        horizon: int | None = None,
        run_name: str | None = None,
        settings: Settings | None = None,
    ) -> Self:
        """Run the Glass-Box Auto-Forecaster with optional closed-loop ``autofocus`` refinement."""
        from ..autoforecast.autofocus_loop import run_auto_session

        def _cloud_pass_runner(
            cfg: RunConfig, *, settings: Settings | None = None
        ) -> dict[str, Any]:
            from ..registry.reads import read_oof

            f_cloud = cls(cfg, settings=settings)
            f_cloud.run()
            oof_rows = read_oof(f_cloud.run_id, limit=None, settings=settings)
            return {
                "run_id": f_cloud.run_id,
                "leaderboard_df": f_cloud.leaderboard_df(),
                "fva_df": f_cloud.fva_df(),
                "horizon_decay_df": f_cloud.horizon_decay_df(),
                "bias_df": f_cloud.bias_report_df(),
                "attributions_df": f_cloud.attributions_df(),
                "oof_df": pd.DataFrame.from_records(oof_rows) if oof_rows else pd.DataFrame(),
            }

        session = run_auto_session(
            data,
            tier=tier,
            where=where,
            goal=goal,
            allowed_families=allowed_families,
            base_config=base_config,
            overrides=overrides,
            models=models,
            include_models=include_models,
            exclude_models=exclude_models,
            baselines=baselines,
            holidays=holidays,
            decision_metric=decision_metric,
            n_folds=n_folds,
            hpo=hpo,
            ensemble=ensemble,
            explainability=explainability,
            calibration=calibration,
            autofocus=autofocus,
            autofocus_mode=autofocus_mode,
            max_passes=max_passes,
            max_autofocus_passes=max_autofocus_passes,
            max_minutes=max_minutes,
            max_wall_clock_minutes=max_wall_clock_minutes,
            max_usd=max_usd,
            min_confidence=min_confidence,
            step_by_step=step_by_step,
            execute=execute,
            future_df=future_df,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            freq=freq,
            horizon=horizon,
            run_name=run_name,
            settings=settings,
            cloud_runner=_cloud_pass_runner,
        )
        champ = session.champion_record()
        final_cfg = champ.config if champ is not None else session.blueprint.config
        f = cls(final_cfg, settings=settings)
        f._auto_session = session
        return f

    @_class_or_instance_method
    def evolve(
        cls_or_self: Any,
        data: Any = None,
        *,
        from_runs: Sequence[Any] | None = None,
        from_run_ids: Sequence[str] | None = None,
        dataset_id: str = "scale_forecasting",
        target: str | None = None,
        backend: str = "alphaevolve",
        tier: str = "deep_sky",
        where: str = "local",
        horizon: int | None = None,
        max_evaluations: int = 10,
        significance_alpha: float = 0.10,
        project_id: str | None = None,
        location: str = "global",
        region: str = "us-central1",
        model_name: str = "gemini-3.8-flash",
        export_path: str | Path | None = None,
        random_seed: int = 42,
        config: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Run opt-in evolutionary code discovery (`scale_forecasting.evolve`).

        Works both as a classmethod (``Forecaster.evolve(data=..., from_run_ids=[...],
        from_runs=[...], model_name="gemini-3.8-flash")``) and as an instance method on an
        existing ``Forecaster`` instance (``f.evolve(target="ensemble", ...)``, which
        automatically passes ``from_runs=[self]`` without re-fitting base models). Pass
        ``model_name`` (default ``"gemini-3.8-flash"``) to select any Gemini / Vertex AI model.
        """
        from ..evolve import EvolveConfig, run_evolution

        is_instance = not isinstance(cls_or_self, type)
        eff_target = target
        if is_instance:
            if isinstance(data, str) and data in (
                "features",
                "ensemble",
                "model",
                "policy",
                "similarity_kernel",
            ):
                eff_target = data
                data = cls_or_self
            elif data is None:
                data = cls_or_self
            if from_runs is None and from_run_ids is None:
                from_runs = [cls_or_self]
                if eff_target is None and getattr(cls_or_self, "_auto_session", None) is None:
                    eff_target = "ensemble"
            inst_settings = getattr(cls_or_self, "_settings", None)
            if project_id is None and inst_settings is not None:
                project_id = inst_settings.project_id
            if (
                dataset_id == "scale_forecasting"
                and inst_settings is not None
                and inst_settings.dataset_id
            ):
                dataset_id = inst_settings.dataset_id

        if eff_target is None:
            eff_target = "features"

        cls_target = type(cls_or_self) if is_instance else cls_or_self
        if config is not None:
            res = run_evolution(
                data,
                config,
                from_runs=from_runs,
                from_run_ids=from_run_ids,
                dataset_id=dataset_id,
                **kwargs,
            )
        else:
            evolve_cfg = EvolveConfig(
                target=eff_target,
                backend=backend,
                tier=tier,
                where=where,
                horizon=horizon,
                max_evaluations=max_evaluations,
                significance_alpha=significance_alpha,
                project_id=project_id,
                location=location,
                region=region,
                model_name=model_name,
                export_path=str(export_path) if export_path is not None else None,
                random_seed=random_seed,
            )
            res = run_evolution(
                data,
                evolve_cfg,
                from_runs=from_runs,
                from_run_ids=from_run_ids,
                dataset_id=dataset_id,
                **kwargs,
            )
        if res.forecaster is None and getattr(res, "session", None) is not None:
            sess = res.session
            champ = sess.champion_record()
            sess_cfg = champ.config if champ is not None else sess.blueprint.config
            f_wrap = cls_target(sess_cfg)
            f_wrap._auto_session = sess
            res.forecaster = f_wrap
        elif res.forecaster is None and data is not None:
            import pandas as pd

            if isinstance(data, pd.DataFrame):
                from ..autoforecast.blueprint import build_config

                bp = build_config(
                    data,
                    horizon=horizon,
                    tier=tier,
                    where=where,
                    only_available_models=True,
                )
                f_wrap = cls_target(bp.config)
                f_wrap._data = data.copy()
                res.forecaster = f_wrap
        return res

    @classmethod
    def from_file(cls, path: str | Path, *, settings: Settings | None = None) -> Self:
        """Build from a JSON config file (delegates to
        `load_config`, which raises
        `ConfigError` on a bad file)."""
        return cls(load_config(path), settings=settings)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, settings: Settings | None = None) -> Self:
        """Build from an already-parsed config dict (validates via `RunConfig`, raising
        `ConfigError` on a schema violation)."""
        try:
            cfg = RunConfig.model_validate(data)
        except Exception as exc:  # pydantic ValidationError → the package's ConfigError
            from ..errors import ConfigError

            raise ConfigError(f"invalid config: {exc}") from exc
        return cls(cfg, settings=settings)

    @classmethod
    def from_run_id(
        cls,
        run_id: str,
        *,
        project_id: str | None = None,
        dataset_id: str | None = None,
        region: str | None = None,
        settings: Settings | None = None,
    ) -> Self:
        """Build from a run that already happened, by reading its config back out of the registry.

        The third way in, for the operator who inherits a broken run: they have its id, from a
        pager or a dashboard or a ledger row, and not its config file. The run's header carries the
        config it landed under, so this recovers a `Forecaster` identical to the one that launched
        it — and every method here then works as usual, `retry` included.

        Delegates to `retry_run.config_for_run`, which **refuses loudly rather than returning
        something plausible**: no stored config, a config that no longer validates, or a config
        whose own digest is not ``run_id`` each raise `errors.ConfigError` naming the id. That
        matters most for `retry`, where every one of those failures has a wrong answer available
        that looks like a small repair.

        This is why `retry` still takes no ``run_id`` of its own. A repair is planned from a config;
        what an id buys you is the config, not a second way to plan.
        """
        from ..retry_run import config_for_run

        if settings is None and (
            project_id is not None or dataset_id is not None or region is not None
        ):
            import os

            from ..settings import Settings

            eff_proj = (
                project_id
                or os.environ.get("SF_PROJECT_ID")
                or os.environ.get("GOOGLE_CLOUD_PROJECT")
                or ""
            )
            eff_region = region or os.environ.get("SF_REGION") or "us-central1"
            eff_ds = dataset_id or os.environ.get("SF_DATASET_ID") or "scale_forecasting"
            if eff_proj:
                settings = Settings(
                    project_id=eff_proj,
                    connection=(
                        os.environ.get("SF_CONNECTION")
                        or f"{eff_proj}.{eff_region}.iceberg-connection"
                    ),
                    warehouse_uri=(
                        os.environ.get("SF_WAREHOUSE_URI")
                        or f"gs://{eff_proj}-forecasting/warehouse"
                    ),
                    dataset_id=eff_ds,
                    region=eff_region,
                )

        return cls(config_for_run(run_id, settings=settings), settings=settings)

    @property
    def config(self) -> RunConfig:
        """The validated run configuration this forecaster will execute."""
        return self._config

    @property
    def run_id(self) -> str:
        """The deterministic run_id for this config (pure hash; no GCP call)."""
        return make_run_id(self._config)

    @property
    def blueprint(self) -> Any:
        """The :class:`~scale_forecasting.auto.ConfigBlueprint` when created via :meth:`auto`."""
        return None if self._auto_session is None else self._auto_session.blueprint

    @property
    def best_model(self) -> str:
        """The winning model or ensemble strategy when created via :meth:`auto`."""
        return "" if self._auto_session is None else self._auto_session.best_model

    @property
    def best_metric(self) -> float:
        """The best backtest score on ``decision_metric`` when created via :meth:`auto`."""
        return float("nan") if self._auto_session is None else self._auto_session.best_metric

    @property
    def decision_metric(self) -> str:
        """The primary evaluation metric used to select the champion in :meth:`auto`."""
        if self._auto_session is not None:
            return self._auto_session.decision_metric
        return str(self._config.backtest.decision_metric)

    def predict_duration(
        self,
        *,
        n_series: int | None = None,
        median_n_obs: float | None = None,
        where: str | None = None,
        borrowed_models: Sequence[str] | None = None,
        calibration: Any = None,
        bq_dry_run_bytes: int | None = None,
    ) -> Any:
        """Predict end-to-end wall-clock duration (`p50`/`p90`) and cloud cost for this config."""
        from ..profiling.duration import predict_run_duration

        return predict_run_duration(
            self._config,
            n_series=n_series,
            median_n_obs=median_n_obs,
            where=where,
            borrowed_models=borrowed_models,
            calibration=calibration,
            bq_dry_run_bytes=bq_dry_run_bytes,
        )

    def autofocus_ledger_df(self) -> pd.DataFrame:
        """Return the pass-by-pass `autofocus` audit ledger ``DataFrame`` from :meth:`auto`."""
        import pandas as pd

        if self._auto_session is None:
            return pd.DataFrame()
        return self._auto_session.ledger_df()

    def autofocus_history_df(self) -> pd.DataFrame:
        """Alias for :meth:`autofocus_ledger_df` returning the pass-by-pass `autofocus` ledger."""
        return self.autofocus_ledger_df()

    def autofocus_diff_df(self) -> pd.DataFrame:
        """Return a parameter-by-parameter and score diff DataFrame across `autofocus` passes."""
        import pandas as pd

        if self._auto_session is None:
            return pd.DataFrame()
        return self._auto_session.diff_df()

    def explain_auto_decisions_df(self) -> pd.DataFrame:
        """Return a unified Glass-Box audit ``DataFrame`` combining Pass 1 blueprint rationales
        (including ``[PINNED]`` user constraints) with every executed `autofocus` mutation and its
        realized accuracy lift.
        """
        import pandas as pd

        if self._auto_session is None:
            return pd.DataFrame()
        return self._auto_session.explain_decisions_df()

    def baseline_value_df(self) -> pd.DataFrame:
        """Return the multi-anchor Baseline Value Ladder ``DataFrame`` from :meth:`auto`.

        Compares the session champion against every configured baseline anchor (such as
        ``naive_seasonal``, best plain univariate ``theta``/``holtwinters``, and zero-shot
        foundation baseline ``chronos_bolt``), reporting ``value_added_pct``, Diebold–Mariano
        ``dm_p_value``, and ``covariate_lift_pct``. When a plain univariate or univariate
        foundation model wins as the session champion, also appends ``beaten_complex_challenger``
        rows showing which complex/multivariate/global models and decoy covariates it beat.
        """
        import pandas as pd

        if self._auto_session is None:
            return pd.DataFrame()
        return self._auto_session.baseline_value_df()

    def hierarchy_value_df(self) -> pd.DataFrame:
        """Return per-level (Root / Intermediate / Leaf) accuracy and reconciliation lift from
        :meth:`auto`.
        """
        import pandas as pd

        if self._auto_session is None:
            return pd.DataFrame()
        return self._auto_session.hierarchy_value_df()

    def profile_df(self) -> pd.DataFrame:
        """Return the 7-row Step 0 Data Profile & Readiness ``DataFrame`` for this forecaster."""
        import pandas as pd

        if self._auto_session is not None:
            return self._auto_session.profile_df()
        return pd.DataFrame()

    def compare_models(
        self,
        model_a: str | None = None,
        model_b: str | None = None,
    ) -> pd.DataFrame:
        """Head-to-head model comparison answering *'Is Model A better than Model B?'*.

        Reports score delta, FVA lift %, series-by-series win rate %, and Diebold–Mariano
        $p$-value (`dm_pvalue`). When ``model_a`` is ``None``, defaults to the session/run
        champion; when ``model_b`` is ``None``, compares ``model_a`` against every other model
        evaluated in the run.
        """
        import pandas as pd

        if self._auto_session is not None:
            return self._auto_session.compare_models(model_a, model_b)
        return pd.DataFrame()

    def practitioner_assessment_df(self) -> pd.DataFrame:
        """Return a 7-row Practitioner Trust & Evidence ``DataFrame`` answering the 7 core
        forecasting questions (model vs. baseline, ensemble lift, covariate value vs. overfitting,
        global vs. local pooling, hierarchy reconciliation coherence, horizon stability, and
        production forecast trust).
        """
        import pandas as pd

        if self._auto_session is not None:
            return self._auto_session.practitioner_assessment_df()
        return pd.DataFrame()

    def assess(self) -> pd.DataFrame:
        """Return the 7-Question Practitioner Assessment ``DataFrame`` with ``.report_text``."""
        import pandas as pd

        if self._auto_session is not None:
            return self._auto_session.assess()
        return pd.DataFrame()

    def assess_text(self) -> str:
        """Return a formatted text report combining the Step 0 Data Profile and the 7-Question
        Practitioner Trust & Evidence Assessment.
        """
        if self._auto_session is not None:
            return self._auto_session.assess_text()
        return ""

    def preview_next_loop(self) -> Any:
        """Preview the next `autofocus` pass ($k+1$) without executing it."""
        if self._auto_session is None:
            from ..errors import ConfigError

            raise ConfigError(
                "preview_next_loop() requires a Forecaster created via Forecaster.auto()."
            )
        from ..autoforecast.autofocus_loop import build_next_loop_preview

        return build_next_loop_preview(self._auto_session)

    def continue_autofocus(
        self,
        *,
        passes: int = 1,
        steps: int | None = None,
        force: bool = False,
    ) -> Self:
        """Execute ``passes`` (or ``steps``) additional `autofocus` passes on this session."""
        if self._auto_session is None:
            from ..errors import ConfigError

            raise ConfigError(
                "continue_autofocus() requires a Forecaster created via Forecaster.auto()."
            )
        from ..autoforecast.autofocus_loop import build_next_loop_preview, execute_session_pass

        def _cloud_pass_runner(
            cfg: RunConfig, *, settings: Settings | None = None
        ) -> dict[str, Any]:
            from ..registry.reads import read_oof

            f_cloud = type(self)(cfg, settings=settings)
            f_cloud.run()
            oof_rows = read_oof(f_cloud.run_id, limit=None, settings=settings)
            return {
                "run_id": f_cloud.run_id,
                "leaderboard_df": f_cloud.leaderboard_df(),
                "fva_df": f_cloud.fva_df(),
                "horizon_decay_df": f_cloud.horizon_decay_df(),
                "bias_df": f_cloud.bias_report_df(),
                "attributions_df": f_cloud.attributions_df(),
                "oof_df": pd.DataFrame.from_records(oof_rows) if oof_rows else pd.DataFrame(),
            }

        eff_passes = max(1, int(steps if steps is not None else passes))
        session = self._auto_session
        session.max_passes = max(session.max_passes, len(session.passes) + eff_passes)
        for _ in range(eff_passes):
            preview = build_next_loop_preview(session)
            if not force and not preview.should_continue:
                break
            mut_records = preview.mutations_df.to_dict(orient="records")
            mut_names = (
                tuple(str(r["action"]) for r in mut_records)
                if mut_records
                else ("manual_continue",)
            )
            execute_session_pass(
                session,
                preview.proposed_config,
                pass_index=preview.next_pass_index,
                mutations_applied=mut_names,
                mutations_detail=[{str(k): str(v) for k, v in r.items()} for r in mut_records],
                settings=self._settings,
                cloud_runner=_cloud_pass_runner,
            )
            champ = session.champion_record()
            if champ is not None:
                self._config = champ.config
        return self

    def step(
        self,
        *,
        passes: int = 1,
        steps: int | None = None,
        force: bool = False,
    ) -> Self:
        """Execute ``steps`` (default 1) interactive `autofocus` pass(es) on this session (alias for
        ``continue_autofocus(passes=passes, steps=steps, force=force)``).
        """
        return self.continue_autofocus(passes=passes, steps=steps, force=force)
