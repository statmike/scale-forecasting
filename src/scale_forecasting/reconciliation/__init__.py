"""Hierarchical spatial, temporal (THieF), and cross-temporal reconciliation subpackage."""

from __future__ import annotations

from .dispatch import reconcile_cells, reconcile_forecasts, reconcile_oof, reconcile_run
from .hierarchy import (
    TOTAL_NODE_ID,
    HierarchySpec,
    build_hierarchy,
    ensure_hierarchy_nodes_present,
    materialize_similarity_hierarchy,
)
from .shrinkage import (
    regularize_spd,
    residual_matrix,
    schafer_strimmer_shrinkage,
    solve_mint_projection,
)
from .spatial import (
    RECONCILIATION_METHODS,
    reconcile_matrix,
    verify_coherence,
)
from .spatial import (
    historical_proportions as _historical_proportions,  # noqa: F401
)
from .spatial import (
    mint_whitener as _mint_whitener,  # noqa: F401
)
from .spatial import (
    project_slice as _project_slice,  # noqa: F401
)
from .spatial import (
    solve_nonneg_projection as _solve_nonneg_projection,  # noqa: F401
)

_residual_matrix = residual_matrix

__all__ = [
    "RECONCILIATION_METHODS",
    "TOTAL_NODE_ID",
    "HierarchySpec",
    "build_hierarchy",
    "ensure_hierarchy_nodes_present",
    "materialize_similarity_hierarchy",
    "reconcile_cells",
    "reconcile_forecasts",
    "reconcile_matrix",
    "reconcile_oof",
    "reconcile_run",
    "regularize_spd",
    "residual_matrix",
    "schafer_strimmer_shrinkage",
    "solve_mint_projection",
    "verify_coherence",
]
