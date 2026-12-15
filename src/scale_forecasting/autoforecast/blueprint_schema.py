"""ConfigBlueprint dataclass and tier/metric normalization constants."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..config_schema import RunConfig
from ..errors import ConfigError
from ..policy.constants import EXPOSURE_TIERS
from ..policy.panel_profiler import PanelAutoProfile
from ..profiling.duration import DurationEstimate
from ..registry.ids import make_run_id

if TYPE_CHECKING:
    pass


_DEFAULT_HORIZON_BY_FREQ: Mapping[str, int] = MappingProxyType(
    {
        "D": 14,
        "B": 14,
        "W": 13,
        "W-SUN": 13,
        "W-MON": 13,
        "MS": 12,
        "ME": 12,
        "M": 12,
        "QS": 8,
        "QE": 8,
        "Q": 8,
        "YS": 5,
        "YE": 5,
        "h": 24,
        "H": 24,
    }
)


_TIER_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "glimpse": "first_light",
        "starlight": "wide_field",
        "survey": "deep_sky",
    }
)

_METRIC_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "pinball_loss": "pinball",
        "wis": "interval_score",
    }
)


def _normalize_tier(tier: str) -> str:
    norm = _TIER_ALIASES.get(tier.strip().lower(), tier.strip().lower())
    if norm not in EXPOSURE_TIERS:
        valid_tiers = ", ".join(EXPOSURE_TIERS)
        raise ConfigError(f"Unknown exposure tier '{tier}'. Valid tiers: {valid_tiers}")
    return norm


def _normalize_decision_metric(metric: str) -> str:
    m = metric.strip()
    return _METRIC_ALIASES.get(m.lower(), m.lower() if m != "ND" else "ND")


def _deep_merge_dict(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``updates`` into a copy of ``base``."""
    out = dict(base)
    for k, v in updates.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge_dict(dict(out[k]), v)
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class ConfigBlueprint:
    """Glass-Box compilation output: a standard `RunConfig` plus every empirical rationale."""

    config: RunConfig
    profile: PanelAutoProfile
    tier: str
    where: str
    goal: str
    rationale_df: pd.DataFrame
    duration_estimate: DurationEstimate
    cost_estimate_usd: float
    baselines: tuple[dict[str, str], ...] = ()
    _user_pins: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}), repr=False)
    _compiler: Any = field(default=None, repr=False)

    @property
    def run_id(self) -> str:
        """Deterministic content-addressed `run_id` for the compiled `RunConfig`."""
        return make_run_id(self.config)

    @property
    def estimated_minutes_p50(self) -> float:
        """Predicted P50 wall-clock duration in minutes."""
        return self.duration_estimate.total_p50_minutes

    @property
    def estimated_minutes_p90(self) -> float:
        """Predicted P90 wall-clock duration in minutes."""
        return self.duration_estimate.total_p90_minutes

    @property
    def rationale(self) -> dict[str, str]:
        """Dictionary mapping `parameter` -> `rationale` for every synthesized decision."""
        if self.rationale_df.empty:
            return {}
        return {
            str(r["parameter"]): f"{r['value']} — {r['rationale']} ({r['evidence']})"
            for _, r in self.rationale_df.iterrows()
        }

    def profile_df(self) -> pd.DataFrame:
        """Return the 7-row Step 0 Data Profile & Readiness ``DataFrame`` for this panel."""
        return self.profile.to_df()

    def with_overrides(self, **kwargs: Any) -> ConfigBlueprint:
        """Return a new :class:`ConfigBlueprint` with user constraint overrides applied.

        Re-uses ``self.profile`` (zero re-profiling cost) and accepts any :func:`build_config`
        keyword argument (`tier`, `where`, `goal`, `allowed_families`, `models`, `include_models`,
        `exclude_models`, `baselines`, `holidays`, `decision_metric`, `n_folds`, `hpo`, `ensemble`,
        `explainability`, `max_minutes`, `max_usd`, `overrides`, etc.).
        """
        # Re-compile from explicit caller pins rather than feeding the compiled RunConfig back as
        # base_config, so changing tier/where/goal actually re-runs tier compilation (P0-13).
        call_kwargs: dict[str, Any] = dict(self._user_pins)
        call_kwargs["tier"] = kwargs.pop("tier", self.tier)
        call_kwargs["where"] = kwargs.pop("where", self.where)
        call_kwargs["goal"] = kwargs.pop("goal", self.goal)
        if "base_config" in kwargs:
            call_kwargs["base_config"] = kwargs.pop("base_config")
        valid_build_keys = {
            "allowed_families",
            "overrides",
            "models",
            "include_models",
            "exclude_models",
            "baselines",
            "holidays",
            "decision_metric",
            "n_folds",
            "hpo",
            "ensemble",
            "explainability",
            "calibration",
            "max_minutes",
            "max_wall_clock_minutes",
            "max_usd",
            "future_df",
            "ts_id_col",
            "date_col",
            "target_col",
            "freq",
            "horizon",
            "run_name",
            "only_available_models",
            "settings",
        }
        extra_overrides = dict(kwargs.pop("overrides", {}) or {})
        for k in list(kwargs.keys()):
            if k not in valid_build_keys:
                extra_overrides[k] = kwargs.pop(k)
        if extra_overrides:
            call_kwargs["overrides"] = extra_overrides
        call_kwargs.update(kwargs)
        if self._compiler is None:
            raise ConfigError("ConfigBlueprint was constructed without a compiler callback")
        return self._compiler(self.profile, **call_kwargs)

    def explain(self) -> str:
        """Return a human-readable summary plus the field-by-field rationale table."""
        table_str = (
            self.rationale_df.to_string(index=False)
            if not self.rationale_df.empty
            else "(no rationale entries)"
        )
        return f"{self.summary()}\n\n{table_str}"

    def to_file(self, path: str | Any, *, indent: int = 2) -> Any:
        """Write the compiled `RunConfig` JSON to ``path`` and return its ``Path``."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return out_path

    def to_dict(self) -> dict[str, Any]:
        """Serialize blueprint to a plain JSON-friendly dictionary."""
        return {
            "run_id": self.run_id,
            "tier": self.tier,
            "where": self.where,
            "goal": self.goal,
            "scale_regime": self.profile.scale_regime,
            "baselines": [dict(b) for b in self.baselines],
            "cost_estimate_usd": round(self.cost_estimate_usd, 4),
            "duration_estimate": self.duration_estimate.to_dict(),
            "profile": self.profile.to_dict(),
            "rationale": self.rationale_df.to_dict(orient="records"),
            "config": self.config.model_dump(mode="json"),
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the compiled `RunConfig` to a formatted JSON string."""
        return json.dumps(self.config.model_dump(mode="json"), indent=indent)

    def summary(self) -> str:
        """Human-readable summary of the compiled Glass-Box blueprint."""
        tier_title = EXPOSURE_TIERS.get(self.tier, {}).get("title", self.tier)
        baseline_str = (
            ", ".join(f"{b['model_type']} ({b['baseline_role']})" for b in self.baselines)
            if self.baselines
            else "naive_seasonal"
        )
        lines = [
            f"Glass-Box Blueprint : {self.config.run_name} ({self.run_id})",
            f"Exposure Tier       : {self.tier} ({tier_title})",
            (
                f"Sandbox Envelope    : where='{self.where}' | goal='{self.goal}' | "
                f"scale='{self.profile.scale_regime}'"
            ),
            (
                f"Panel Profile       : {self.profile.n_series} series | "
                f"freq='{self.profile.freq}' | median_T={self.profile.median_n_obs} | "
                f"H={self.profile.horizon} | regime='{self.profile.dominant_regime}'"
            ),
            f"Baseline Ladder     : {baseline_str}",
            f"Selected Models ({len(self.config.models)}) : {', '.join(self.config.models)}",
            f"Predicted Duration  : {self.duration_estimate.summary()}",
        ]
        return "\n".join(lines)

    def emit_airflow_dag(
        self,
        config_uri: str | Path | None = None,
        *,
        out_path: str | Path | None = None,
        autofocus: bool = False,
        autofocus_mode: str = "dag",
        max_passes: int = 3,
        with_retry: bool = False,
        dag_id: str | None = None,
    ) -> str:
        """Render this blueprint as a standalone Cloud Composer 3 / Airflow DAG Python string.

        When ``autofocus=False`` (default), renders the standard per-family parallel execution DAG
        (`emit_airflow_dag`). When ``autofocus=True``, renders the multi-pass `autofocus` tournament
        DAG (`emit_autofocus_airflow_dag`: `autofocus_pass_1 >> [branch_2a, branch_2b, branch_2c]
        >> autofocus_pass_3_synthesis`). If ``out_path`` is supplied, writes the rendered source to
        disk as well.
        """
        from ..airflow_emit import emit_airflow_dag, emit_autofocus_airflow_dag

        uri = str(config_uri or f"auto_{self.run_id}.json")
        if autofocus:
            source = emit_autofocus_airflow_dag(
                self.config,
                uri,
                tier=self.tier,
                where=self.where,
                goal=self.goal,
                autofocus_mode=autofocus_mode,
                max_passes=max_passes,
                dag_id=dag_id,
            )
        else:
            source = emit_airflow_dag(
                self.config,
                uri,
                dag_id=dag_id,
                with_retry=with_retry,
            )
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(source, encoding="utf-8")
        return source


DEFAULT_HORIZON_BY_FREQ = _DEFAULT_HORIZON_BY_FREQ
TIER_ALIASES = _TIER_ALIASES
METRIC_ALIASES = _METRIC_ALIASES
normalize_tier = _normalize_tier
normalize_decision_metric = _normalize_decision_metric
deep_merge_dict = _deep_merge_dict
