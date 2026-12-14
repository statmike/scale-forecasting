"""Evolvable target specifications and seed implementations — backward-compatible facade."""

from __future__ import annotations

from .block_markers import (
    EVOLVE_BLOCK_END,
    EVOLVE_BLOCK_START,
    EVOLVE_TARGETS,
    TargetSpec,
    extract_evolve_block,
    inject_evolve_block,
)
from .mock_candidates import OVERFIT_LOCKDOWN_CANDIDATES, deterministic_mock_candidates
from .policy_weights import AutoPolicyWeights
from .seed_implementations import TARGET_SPECS as _TARGET_SPECS
from .seed_implementations import (
    EvolvedForecaster,
    build_mutation_prompt,
    compute_evolved_similarity_kernel,
    compute_evolved_weights,
    evolve_policy_weights,
    get_target_seed,
    synthesize_evolved_features,
)

__all__ = [
    "EVOLVE_BLOCK_END",
    "EVOLVE_BLOCK_START",
    "EVOLVE_TARGETS",
    "OVERFIT_LOCKDOWN_CANDIDATES",
    "_TARGET_SPECS",
    "AutoPolicyWeights",
    "EvolvedForecaster",
    "TargetSpec",
    "build_mutation_prompt",
    "compute_evolved_similarity_kernel",
    "compute_evolved_weights",
    "deterministic_mock_candidates",
    "evolve_policy_weights",
    "extract_evolve_block",
    "get_target_seed",
    "inject_evolve_block",
    "synthesize_evolved_features",
]
