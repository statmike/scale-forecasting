"""AutoPolicyWeights schema for evolving Auto-Forecaster policy thresholds (Layer-1)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from ..policy.thresholds import evolved_policy_thresholds


def _default_action_weights() -> dict[str, tuple[float, float]]:
    raw = evolved_policy_thresholds().get("action_weights", {})
    out: dict[str, tuple[float, float]] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if isinstance(v, (tuple, list)) and len(v) == 2:
                out[str(k)] = (float(v[0]), float(v[1]))
    return out


@dataclass(frozen=True)
class AutoPolicyWeights:
    """Typed container of evolutionary thresholds for :mod:`scale_forecasting.auto_policy`."""

    intermittent_share_min: float = 0.165
    log1p_level_vol_corr_min: float = 0.635
    log1p_growth_ratio_min: float = 1.336
    resid_hetero_min: float = 0.30
    structural_break_share_min: float = 0.251
    outlier_spike_share_min: float = 0.195
    direct_horizon_decay_ratio_min: float = 1.323
    resid_acf1_escalate_min: float = 0.309
    fva_escalate_min_pct: float = 3.077
    white_noise_growth_tol: float = 0.179
    white_noise_acf_season_max: float = 0.17
    require_white_noise_stop: bool = True
    pass_decay_factor: float = 0.70
    first_light_include_regression_lags: bool = True
    first_light_selection_rule: str = "best_single"
    tree_n_estimators_fast: int = 60
    enable_similarity_global: bool = True
    similarity_silhouette_threshold: float = 0.30
    action_weights: dict[str, tuple[float, float]] = field(default_factory=_default_action_weights)

    @classmethod
    def from_defaults(cls) -> AutoPolicyWeights:
        """Construct :class:`AutoPolicyWeights` from ``auto_policy.evolved_policy_thresholds()``."""
        return cls.from_dict(evolved_policy_thresholds())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AutoPolicyWeights:
        """Construct :class:`AutoPolicyWeights` from a plain threshold dictionary."""
        valid_fields = set(cls.__dataclass_fields__)
        filtered: dict[str, Any] = {}
        for k, v in data.items():
            if k not in valid_fields:
                continue
            if k == "action_weights" and isinstance(v, Mapping):
                filtered[k] = {
                    str(ak): (float(av[0]), float(av[1]))
                    for ak, av in v.items()
                    if isinstance(av, (tuple, list)) and len(av) == 2
                }
            else:
                filtered[k] = v
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy weights to a dictionary compatible with ``auto_policy``."""
        out = asdict(self)
        out["first_light_ensemble_strategies"] = ["inverse_error", "mean"]
        return out

    def with_updates(self, **kwargs: Any) -> AutoPolicyWeights:
        """Return a copy of ``self`` with updated field values."""
        return replace(self, **kwargs)
