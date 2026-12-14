"""Similarity method aliases, constants, and SimilarityMatrixResult dataclass."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

from ..config_literals import SIMILARITY_METHODS, SimilarityMethod

if TYPE_CHECKING:
    pass
from types import MappingProxyType

from ..errors import get_logger

_log = get_logger(__name__)


VALID_SIMILARITY_METHODS: frozenset[str] = frozenset(SIMILARITY_METHODS)

_METHOD_ALIASES: Mapping[str, SimilarityMethod] = MappingProxyType(
    {
        "hybrid": "hybrid",
        "physics_attractor": "physics_attractor",
        "physics": "physics_attractor",
        "attractor": "physics_attractor",
        "takens": "physics_attractor",
        "spectral_phase": "spectral_phase",
        "spectral": "spectral_phase",
        "kuramoto": "spectral_phase",
        "elastic_dtw": "elastic_dtw",
        "shape_dtw": "elastic_dtw",
        "dtw": "elastic_dtw",
        "twed": "elastic_dtw",
        "minirocket": "minirocket",
        "rocket": "minirocket",
        "structural_signature": "structural_signature",
        "profile": "structural_signature",
        "econometric": "structural_signature",
        "structural": "structural_signature",
        "foundation_latent": "foundation_latent",
        "foundation": "foundation_latent",
        "chronos": "foundation_latent",
    }
)

SimilarityMatchingMode = Literal["full_history", "launch_prefix", "recent_window"]
_MODE_ALIASES: Mapping[str, SimilarityMatchingMode] = MappingProxyType(
    {
        "full_history": "full_history",
        "full": "full_history",
        "launch_prefix": "launch_prefix",
        "partial_prefix": "launch_prefix",
        "prefix": "launch_prefix",
        "cold_start": "launch_prefix",
        "recent_window": "recent_window",
        "recent": "recent_window",
        "window": "recent_window",
    }
)

# Precomputed 84 deterministic ternary kernels of length 9: three +2 weights and six -1 weights.
_MINIROCKET_WEIGHT_INDICES: tuple[tuple[int, int, int], ...] = tuple(
    itertools.combinations(range(9), 3)
)
_MINIROCKET_DILATIONS: tuple[int, ...] = (1, 2, 4, 8)


def _resolve_similarity_method(method: str | None) -> SimilarityMethod:
    """Normalize a similarity method name or alias into a canonical ``SimilarityMethod``."""
    if method is None:
        return "hybrid"
    key = str(method).strip().lower()
    if key in _METHOD_ALIASES:
        return _METHOD_ALIASES[key]
    raise ValueError(
        f"Unknown similarity method {method!r}. Expected one of {sorted(VALID_SIMILARITY_METHODS)}."
    )


def _resolve_matching_mode(mode: str | None) -> SimilarityMatchingMode:
    """Normalize a digital-twin search mode or alias into a canonical mode."""
    if mode is None:
        return "full_history"
    key = str(mode).strip().lower()
    if key in _MODE_ALIASES:
        return _MODE_ALIASES[key]
    raise ValueError(
        f"Unknown similarity matching mode {mode!r}. "
        "Expected one of ('full_history', 'launch_prefix', 'recent_window')."
    )


@dataclass(frozen=True)
class SimilarityMatrixResult:
    """Result container returned by :func:`compute_similarity_matrix`.

    Attributes:
        matrix_df: Symmetric positive-semidefinite :math:`(N \\times N)` DataFrame in :math:`[0, 1]`
            with unit diagonal (:math:`S_{i,i} = 1.0`), indexed and columned by ``ts_id``.
        pairs_df: Ranked top-:math:`K` neighbor pairs DataFrame with per-lens similarity
            attributions (``physics_sim``, ``spectral_sim``, ``shape_sim``, ``structural_sim``) and
            lead-lag diagnostics (``optimal_lag``, ``lag_correlation``).
        embeddings_df: Per-series physical and econometric invariants plus 2D embedding coordinates.
        method: Canonical similarity method used.
        diagnostics: Summary diagnostics dictionary (mean similarity, PSD minimum eigenvalue,
            embedding backend used, series count).
    """

    matrix_df: pd.DataFrame
    pairs_df: pd.DataFrame
    embeddings_df: pd.DataFrame
    method: str = "hybrid"
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def dataframe(self) -> pd.DataFrame:
        """Primary tabular view (``pairs_df``) for ergonomic DataFrame chaining."""
        return self.pairs_df

    def to_dict(self) -> dict[str, Any]:
        """Serialize the similarity result into a JSON-compatible dictionary."""
        return {
            "n_series": len(self.matrix_df),
            "method": self.method,
            "matrix": self.matrix_df.to_dict(orient="index"),
            "pairs": self.pairs_df.to_dict(orient="records"),
            "embeddings": self.embeddings_df.to_dict(orient="records"),
            "diagnostics": dict(self.diagnostics),
        }

    def __len__(self) -> int:
        return len(self.matrix_df)

    def __getitem__(self, key: Any) -> Any:
        if (
            isinstance(key, str)
            and key in self.pairs_df.columns
            and key not in self.matrix_df.columns
        ):
            return self.pairs_df[key]
        return self.matrix_df[key]


METHOD_ALIASES = _METHOD_ALIASES
MODE_ALIASES = _MODE_ALIASES
MINIROCKET_WEIGHT_INDICES = _MINIROCKET_WEIGHT_INDICES
MINIROCKET_DILATIONS = _MINIROCKET_DILATIONS
resolve_similarity_method = _resolve_similarity_method
resolve_matching_mode = _resolve_matching_mode
