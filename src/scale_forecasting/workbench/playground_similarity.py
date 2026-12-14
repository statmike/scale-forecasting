"""Similarity, clustering, analog search, and substitute workbench methods for Playground."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ..config import RunConfig
from ..registry.tables import bigquery_client

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from ..settings import Settings

_log = logging.getLogger(__name__)


class PlaygroundSimilarityMixin:
    """Shared similarity & prescriptive plotting surface across `Forecaster`, `PlaygroundRun`, and
    `BakeOff`.
    """

    _config: RunConfig
    _data: pd.DataFrame | None = None
    _auto_session: Any = None
    _settings: Settings | None = None

    def _wb_default_ts_id(self) -> str | None:
        return None

    def _resolve_similarity_panel(
        self,
        data: pd.DataFrame | None = None,
        run_id: str | None = None,
    ) -> pd.DataFrame:
        """Resolve a panel DataFrame for similarity analysis from explicit ``data``, in-memory
        ``self._data``, ``self._auto_session.data_df``, BigQuery source/history, or synthetic data.
        """
        from ..data_gen.samples import sample_data

        panel = data
        if panel is None and self._data is not None:
            panel = self._data
        if (
            panel is None
            and self._auto_session is not None
            and self._auto_session.data_df is not None
        ):
            panel = self._auto_session.data_df
        if panel is None and run_id is not None:
            from ..engines.bigquery_names import source_ref
            from ..engines.bigquery_sql import series_filter
            from ..errors import RegistryError
            from ..registry.tables import resolve_settings

            resolved = resolve_settings(self._settings)
            source = source_ref(self._config, resolved.dataset_ref)
            idc, datec = self._config.data.ts_id_col, self._config.data.date_col
            sfilter = series_filter(self._config, source, idc)
            where_clause = f" WHERE {sfilter}" if sfilter else ""
            sql = f"SELECT * FROM `{source}`{where_clause} ORDER BY `{idc}`, `{datec}`"
            try:
                client = bigquery_client(resolved.project_id)
                df = client.query(sql).to_dataframe()
            except Exception as exc:
                raise RegistryError(
                    f"Failed to read source table `{source}` for run_id={run_id!r} during "
                    f"similarity analysis: {exc}"
                ) from exc
            if df.empty:
                raise RegistryError(
                    f"Source table `{source}` returned 0 rows for run_id={run_id!r}; pass "
                    "explicit `data=` to run offline."
                )
            panel = df
        if panel is None or panel.empty:
            panel = sample_data(
                n_series=min(self._config.data.series_limit or 4, 6),
                freq=self._config.data.freq,
                with_exog=True,
            )
        return panel

    def similarity_df(
        self,
        data: pd.DataFrame | None = None,
        *,
        method: str | None = None,
        top_k: int | None = None,
        max_lag: int | None = None,
        text_cols: Sequence[str] | str | None = None,
        attribute_cols: Sequence[str] | None = None,
        hierarchy_cols: Sequence[str] | None = None,
        within_hierarchy_level: str | Sequence[str] | None = None,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Compute tidy pairwise trajectory similarity, lead-lag cross-correlation, and decomposed
        distance metrics across the panel (`similarity.compute_similarity_matrix`).
        """
        from ..similarity import compute_similarity_matrix

        panel = self._resolve_similarity_panel(data=data, run_id=run_id)
        eff_method = method or self._config.features.similarity_method
        res = compute_similarity_matrix(
            panel,
            cfg=self._config,
            method=eff_method,
            max_lag=int(max_lag) if max_lag is not None else 0,
            top_k=int(top_k) if top_k is not None else 10,
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            hierarchy_cols=hierarchy_cols,
            within_hierarchy_level=within_hierarchy_level,
            ts_id_col=self._config.data.ts_id_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            freq=self._config.data.freq,
            **kwargs,
        )
        return res.pairs_df

    def similarity_matrix_df(
        self,
        data: pd.DataFrame | None = None,
        *,
        method: str | None = None,
        max_lag: int | None = None,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Compute the symmetric $(N, N)$ trajectory similarity matrix DataFrame indexed and
        columned by ``ts_id`` (`similarity.compute_similarity_matrix`).
        """
        from ..similarity import compute_similarity_matrix

        panel = self._resolve_similarity_panel(data=data, run_id=run_id)
        eff_method = method or self._config.features.similarity_method
        res = compute_similarity_matrix(
            panel,
            cfg=self._config,
            method=eff_method,
            max_lag=int(max_lag) if max_lag is not None else 0,
            ts_id_col=self._config.data.ts_id_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            freq=self._config.data.freq,
            **kwargs,
        )
        return res.matrix_df

    def similarity_clusters_df(
        self,
        data: pd.DataFrame | None = None,
        *,
        n_clusters: int | str = "auto",
        method: str | None = None,
        min_cluster_size: int = 2,
        max_clusters: int = 8,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Partition series into behavioral similarity clusters with medoid exemplars and dynamical
        archetype labels (`similarity.cluster_by_similarity_df`).
        """
        from ..similarity import cluster_by_similarity_df

        panel = self._resolve_similarity_panel(data=data, run_id=run_id)
        eff_method = method or self._config.features.similarity_method
        eff_k = (
            self._config.features.similarity_n_clusters
            if n_clusters == "auto" and self._config.features.similarity_n_clusters != "auto"
            else n_clusters
        )
        return cluster_by_similarity_df(
            panel,
            cfg=self._config,
            n_clusters=eff_k,  # type: ignore[arg-type]
            method=eff_method,
            min_cluster_size=min_cluster_size,
            max_clusters=max_clusters,
            ts_id_col=self._config.data.ts_id_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            freq=self._config.data.freq,
            **kwargs,
        )

    cluster_by_similarity_df = similarity_clusters_df

    def similarity_embeddings_df(
        self,
        data: pd.DataFrame | None = None,
        *,
        method: str | None = None,
        n_components: int = 2,
        include_foundation: bool = False,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Extract per-series physical & econometric invariants and 2D phase-space coordinates
        (`similarity.embed_series_df`).
        """
        from ..similarity import embed_series_df

        panel = self._resolve_similarity_panel(data=data, run_id=run_id)
        eff_method = (
            "foundation_latent"
            if include_foundation and (method is None or method == "hybrid")
            else (method or self._config.features.similarity_method)
        )
        return embed_series_df(
            panel,
            cfg=self._config,
            method=eff_method,
            n_components=n_components,
            ts_id_col=self._config.data.ts_id_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            freq=self._config.data.freq,
            **kwargs,
        )

    embed_series_df = similarity_embeddings_df

    def find_similar_series_df(
        self,
        query_ts_id_or_data: str | pd.DataFrame | None = None,
        *,
        query_ts_id: str | None = None,
        data: pd.DataFrame | None = None,
        top_k: int = 5,
        mode: str = "full_history",
        method: str | None = None,
        prefix_len: int | None = None,
        max_lag: int = 0,
        text_cols: Sequence[str] | str | None = None,
        attribute_cols: Sequence[str] | None = None,
        hierarchy_cols: Sequence[str] | None = None,
        within_hierarchy_level: str | Sequence[str] | None = None,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Retrieve the Top-$K$ most similar peer series for ``query_ts_id`` across full history,
        early launch prefix, or recent window (`similarity.find_similar_series_df`).
        """
        from ..similarity import find_similar_series_df as _find_similar_series_df

        eff_data = data
        eff_query = query_ts_id
        if isinstance(query_ts_id_or_data, str):
            if eff_query is None:
                eff_query = query_ts_id_or_data
        elif query_ts_id_or_data is not None:
            eff_data = query_ts_id_or_data

        panel = self._resolve_similarity_panel(data=eff_data, run_id=run_id)
        ts_col = self._config.data.ts_id_col
        if eff_query is None:
            eff_query = self._wb_default_ts_id()
        if eff_query is None:
            eff_query = (
                str(panel[ts_col].iloc[0])
                if not panel.empty and ts_col in panel.columns
                else "series_0"
            )
        eff_method = method or self._config.features.similarity_method
        return _find_similar_series_df(
            panel,
            query_ts_id=eff_query,
            cfg=self._config,
            top_k=top_k,
            mode=mode,
            method=eff_method,
            prefix_len=prefix_len,
            max_lag=max_lag,
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            hierarchy_cols=hierarchy_cols,
            within_hierarchy_level=within_hierarchy_level,
            ts_id_col=ts_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            freq=self._config.data.freq,
            **kwargs,
        )

    def plot_similarity_map(
        self,
        sim_or_clusters_or_panel: Any = None,
        *,
        similarity_or_clusters_df: Any = None,
        data: pd.DataFrame | None = None,
        query_ts_id: str | None = None,
        n_clusters: int | str = "auto",
        method: str | None = None,
        ax: Any = None,
        title: str | None = None,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Render the 2-panel trajectory similarity heatmap & 2D MDS cluster map
        (`similarity.plot_similarity_map`).
        """
        from ..similarity import plot_similarity_map as _plot_similarity_map

        eff_arg = (
            sim_or_clusters_or_panel
            if sim_or_clusters_or_panel is not None
            else similarity_or_clusters_df
        )
        target = (
            eff_arg
            if eff_arg is not None
            else self._resolve_similarity_panel(data=data, run_id=run_id)
        )
        eff_method = method or self._config.features.similarity_method
        return _plot_similarity_map(
            target,
            cfg=self._config,
            query_ts_id=query_ts_id or self._wb_default_ts_id(),
            n_clusters=n_clusters,  # type: ignore[arg-type]
            method=eff_method,
            ax=ax,
            title=title,
            **kwargs,
        )

    def recommend_substitutes_df(
        self,
        query_ts_id_or_data: pd.DataFrame | str | None = None,
        inventory_df: pd.DataFrame | None = None,
        *,
        query_ts_id: str | Sequence[str] | None = None,
        data: pd.DataFrame | None = None,
        top_k: int = 5,
        text_cols: Sequence[str] | str | None = None,
        attribute_cols: Sequence[str] | None = None,
        hierarchy_cols: Sequence[str] | None = None,
        within_hierarchy_level: str | Sequence[str] | None = None,
        require_in_stock: bool = True,
        on_hand_col: str = "on_hand",
        safety_stock_col: str = "safety_stock",
        method: str | None = None,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Recommend stockout-aware assortment substitutes for one or all series
        (`similarity.recommend_substitutes_df`).
        """
        from ..similarity import recommend_substitutes_df as _recommend_substitutes_df

        eff_data: pd.DataFrame | None = data
        eff_query = query_ts_id
        if isinstance(query_ts_id_or_data, str):
            if eff_query is None:
                eff_query = query_ts_id_or_data
        elif query_ts_id_or_data is not None:
            eff_data = query_ts_id_or_data
        panel = self._resolve_similarity_panel(data=eff_data, run_id=run_id)
        eff_method = method or self._config.features.similarity_method
        return _recommend_substitutes_df(
            panel,
            inventory_df=inventory_df,
            query_ts_id=eff_query,
            top_k=top_k,
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            hierarchy_cols=hierarchy_cols,
            within_hierarchy_level=within_hierarchy_level,
            require_in_stock=require_in_stock,
            on_hand_col=on_hand_col,
            safety_stock_col=safety_stock_col,
            method=eff_method,
            cfg=self._config,
            ts_id_col=self._config.data.ts_id_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            freq=self._config.data.freq,
            **kwargs,
        )

    def emerging_trends_df(
        self,
        data: pd.DataFrame | None = None,
        *,
        window: int = 14,
        top_k_related: int = 3,
        text_cols: Sequence[str] | str | None = None,
        attribute_cols: Sequence[str] | None = None,
        hierarchy_cols: Sequence[str] | None = None,
        max_lag: int = 7,
        method: str | None = None,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Detect emerging trends, regime acceleration, and lead-lag propagation across the panel
        (`similarity.detect_emerging_trends_df`).
        """
        from ..similarity import detect_emerging_trends_df as _detect_emerging_trends_df

        panel = self._resolve_similarity_panel(data=data, run_id=run_id)
        eff_method = method or self._config.features.similarity_method
        return _detect_emerging_trends_df(
            panel,
            window=window,
            top_k_related=top_k_related,
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            hierarchy_cols=hierarchy_cols,
            max_lag=max_lag,
            method=eff_method,
            cfg=self._config,
            ts_id_col=self._config.data.ts_id_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            freq=self._config.data.freq,
            **kwargs,
        )

    detect_emerging_trends_df = emerging_trends_df

    def plot_goal_seek(
        self,
        goal_seek_df: Any,
        *,
        ts_id: str | None = None,
        top_n: int = 10,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot baseline vs. goal-seek allocated forecasts (`goal_seek.plot_goal_seek`)."""
        from ..goal_seek import plot_goal_seek as _plot_goal_seek

        return _plot_goal_seek(
            goal_seek_df,
            ts_id=ts_id or self._wb_default_ts_id(),
            top_n=top_n,
            ax=ax,
            title=title,
        )

    def plot_cold_start_transfer(
        self,
        transfer_df: Any = None,
        *,
        data: pd.DataFrame | None = None,
        history_df: pd.DataFrame | None = None,
        ts_id: str | None = None,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot cold-start transferred forecast vs. donor trajectories
        (`cold_start.plot_cold_start_transfer`).
        """
        from ..cold_start import plot_cold_start_transfer as _plot_cold_start_transfer

        _ = title
        eff_hist = (
            history_df
            if history_df is not None
            else (
                data
                if data is not None
                else (
                    getattr(self, "series", None)
                    if getattr(self, "series", None) is not None
                    else (
                        self._data
                        if self._data is not None
                        else (
                            self._auto_session.data_df if self._auto_session is not None else None
                        )
                    )
                )
            )
        )
        eff_df = (
            transfer_df
            if transfer_df is not None
            else (
                self.cold_start_transfer_df(data=eff_hist)  # type: ignore[attr-defined]
                if hasattr(self, "_predictions_df")
                else self.cold_start_transfer_df()  # type: ignore[attr-defined]
            )
        )
        return _plot_cold_start_transfer(
            eff_df,
            panel_df=eff_hist,
            ts_id=ts_id or self._wb_default_ts_id(),
            ax=ax,
        )

    def plot_aci(
        self,
        aci_df: Any = None,
        *,
        ts_id: str | None = None,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot ACI rolling empirical coverage and adaptive miscoverage rate (`aci.plot_aci`)."""
        from ..aci import plot_aci as _plot_aci

        _ = title
        eff_df = aci_df if aci_df is not None else self.aci_df()  # type: ignore[attr-defined]
        return _plot_aci(eff_df, ts_id=ts_id or self._wb_default_ts_id(), ax=ax)
