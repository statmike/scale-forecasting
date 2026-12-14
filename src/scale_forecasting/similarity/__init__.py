"""Multi-modal 7-lens time-series similarity, clustering, analog search, substitutes, and trend
detection.
"""

from __future__ import annotations

from .clustering_and_search import (
    cluster_by_similarity_df,
    find_similar_series_df,
    plot_similarity_map,
)
from .clustering_and_search import compute_silhouette_scores as _compute_silhouette_scores
from .clustering_and_search import describe_cluster_archetype as _describe_cluster_archetype
from .clustering_and_search import (
    kinematic_velocity_acceleration_sim as _kinematic_velocity_acceleration_sim,
)
from .clustering_and_search import merge_small_clusters as _merge_small_clusters
from .contracts import METHOD_ALIASES as _METHOD_ALIASES
from .contracts import MINIROCKET_DILATIONS as _MINIROCKET_DILATIONS
from .contracts import MINIROCKET_WEIGHT_INDICES as _MINIROCKET_WEIGHT_INDICES
from .contracts import MODE_ALIASES as _MODE_ALIASES
from .contracts import VALID_SIMILARITY_METHODS, SimilarityMatchingMode, SimilarityMatrixResult
from .contracts import resolve_matching_mode as _resolve_matching_mode
from .contracts import resolve_similarity_method as _resolve_similarity_method
from .kernels import clean_series_values as _clean_series_values
from .kernels import distances_to_rbf_similarity as _distances_to_rbf_similarity
from .kernels import extract_panel_series as _extract_panel_series
from .kernels import project_to_psd_similarity as _project_to_psd_similarity
from .kernels import resolve_cols as _resolve_cols
from .kernels import zscore as _zscore
from .lenses_trajectory import compute_elastic_dtw_matrix as _compute_elastic_dtw_matrix
from .lenses_trajectory import compute_hurst_exponent as _compute_hurst_exponent
from .lenses_trajectory import compute_lyapunov_exponent as _compute_lyapunov_exponent
from .lenses_trajectory import (
    compute_minirocket_embeddings_and_matrix as _compute_minirocket_embeddings_and_matrix,
)
from .lenses_trajectory import compute_optimal_lead_lag as _compute_optimal_lead_lag
from .lenses_trajectory import compute_ou_damping_rate as _compute_ou_damping_rate
from .lenses_trajectory import compute_permutation_entropy as _compute_permutation_entropy
from .lenses_trajectory import compute_physics_attractor_matrix as _compute_physics_attractor_matrix
from .lenses_trajectory import compute_sample_entropy as _compute_sample_entropy
from .lenses_trajectory import compute_spectral_phase_matrix as _compute_spectral_phase_matrix
from .lenses_trajectory import (
    compute_structural_signature_matrix as _compute_structural_signature_matrix,
)
from .lenses_trajectory import elastic_dtw_distance as _elastic_dtw_distance
from .lenses_trajectory import estimate_takens_delay as _estimate_takens_delay
from .lenses_trajectory import extract_foundation_embeddings
from .lenses_trajectory import minirocket_embed_single as _minirocket_embed_single
from .lenses_trajectory import physics_phase_cloud_quantiles as _physics_phase_cloud_quantiles
from .lenses_trajectory import spectral_profile as _spectral_profile
from .lenses_trajectory import structural_signature_single as _structural_signature_single
from .multimodal import DEFAULT_ATTR_CANDIDATE_COLS as _DEFAULT_ATTR_CANDIDATE_COLS
from .multimodal import DEFAULT_HIER_CANDIDATE_COLS as _DEFAULT_HIER_CANDIDATE_COLS
from .multimodal import DEFAULT_TEXT_CANDIDATE_COLS as _DEFAULT_TEXT_CANDIDATE_COLS
from .multimodal import WORD_TOKEN_PATTERN as _WORD_TOKEN_PATTERN
from .multimodal import compute_attribute_gower_similarity as _compute_attribute_gower_similarity
from .multimodal import compute_embedding_col_similarity as _compute_embedding_col_similarity
from .multimodal import compute_hierarchy_lca_matrix as _compute_hierarchy_lca_matrix
from .multimodal import compute_semantic_similarity_matrix as _compute_semantic_similarity_matrix
from .multimodal import compute_text_ngram_lsa_similarity as _compute_text_ngram_lsa_similarity
from .multimodal import count_valid_panel_obs as _count_valid_panel_obs
from .multimodal import extract_series_metadata as _extract_series_metadata
from .multimodal import normalize_col_list as _normalize_col_list
from .pairwise_matrix import compute_canopy_similarity_matrix as _compute_canopy_similarity_matrix
from .pairwise_matrix import compute_similarity_matrix, embed_series_df
from .pairwise_matrix import spectral_2d_coords as _spectral_2d_coords
from .substitutes_and_trends import detect_emerging_trends_df, recommend_substitutes_df
from .substitutes_and_trends import extract_inventory_snapshot as _extract_inventory_snapshot

__all__ = [
    "VALID_SIMILARITY_METHODS",
    "_DEFAULT_ATTR_CANDIDATE_COLS",
    "_DEFAULT_HIER_CANDIDATE_COLS",
    "_DEFAULT_TEXT_CANDIDATE_COLS",
    "_METHOD_ALIASES",
    "_MINIROCKET_DILATIONS",
    "_MINIROCKET_WEIGHT_INDICES",
    "_MODE_ALIASES",
    "_WORD_TOKEN_PATTERN",
    "SimilarityMatchingMode",
    "SimilarityMatrixResult",
    "_clean_series_values",
    "_compute_attribute_gower_similarity",
    "_compute_canopy_similarity_matrix",
    "_compute_elastic_dtw_matrix",
    "_compute_embedding_col_similarity",
    "_compute_hierarchy_lca_matrix",
    "_compute_hurst_exponent",
    "_compute_lyapunov_exponent",
    "_compute_minirocket_embeddings_and_matrix",
    "_compute_optimal_lead_lag",
    "_compute_ou_damping_rate",
    "_compute_permutation_entropy",
    "_compute_physics_attractor_matrix",
    "_compute_sample_entropy",
    "_compute_semantic_similarity_matrix",
    "_compute_silhouette_scores",
    "_compute_spectral_phase_matrix",
    "_compute_structural_signature_matrix",
    "_compute_text_ngram_lsa_similarity",
    "_count_valid_panel_obs",
    "_describe_cluster_archetype",
    "_distances_to_rbf_similarity",
    "_elastic_dtw_distance",
    "_estimate_takens_delay",
    "_extract_inventory_snapshot",
    "_extract_panel_series",
    "_extract_series_metadata",
    "_kinematic_velocity_acceleration_sim",
    "_merge_small_clusters",
    "_minirocket_embed_single",
    "_normalize_col_list",
    "_physics_phase_cloud_quantiles",
    "_project_to_psd_similarity",
    "_resolve_cols",
    "_resolve_matching_mode",
    "_resolve_similarity_method",
    "_spectral_2d_coords",
    "_spectral_profile",
    "_structural_signature_single",
    "_zscore",
    "cluster_by_similarity_df",
    "compute_similarity_matrix",
    "detect_emerging_trends_df",
    "embed_series_df",
    "extract_foundation_embeddings",
    "find_similar_series_df",
    "plot_similarity_map",
    "recommend_substitutes_df",
]

from ..config_literals import SIMILARITY_METHODS, SimilarityMethod

emerging_trends_df = detect_emerging_trends_df
__all__ = [
    *__all__,
    "SIMILARITY_METHODS",
    "SimilarityMatchingMode",
    "SimilarityMethod",
    "emerging_trends_df",
]
