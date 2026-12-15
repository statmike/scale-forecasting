# `similarity` (`src/scale_forecasting/similarity/`)

This subpackage computes multi-modal 7-lens time-series similarity (`hybrid`, `physics_attractor`, `spectral_phase`, `elastic_dtw`, `minirocket`, `structural_signature`, and `foundation_latent`) over forecasting panels. Its similarity matrices power analog clustering, cold-start launch matching, Stock Keeping Unit (SKU) substitute recommendations, emerging trend detection, and similarity-pooled global models (`@similarity_global`).

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["clustering_and_search.py"]
    M1["contracts.py"]
    M2["kernels.py"]
    M3["lenses_trajectory.py"]
    M4["multimodal.py"]
    M5["pairwise_matrix.py"]
    M6["substitutes_and_trends.py"]
    M0 --> M6
    M1 --> M0
    M1 --> M3
    M1 --> M5
    M2 --> M0
    M2 --> M3
    M2 --> M4
    M2 --> M5
    M2 --> M6
    M3 --> M5
    M3 --> M6
    M4 --> M0
    M4 --> M5
    M4 --> M6
    M5 --> M0
    M5 --> M6
    M6 --> INIT
```

## Modules in This Subpackage

Each module below handles one stage of kernel math, trajectory or metadata lenses, scalable matrix assembly, or downstream search:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting similarity matrix builders, clustering, analog search, substitutes, and trend detectors. |
| [`clustering_and_search.py`](./clustering_and_search.py) | Runs spectral clustering, silhouette selection, kinematic analog search, and 2D similarity map plots. |
| [`contracts.py`](./contracts.py) | Defines lens aliases, similarity constants, and the `SimilarityMatrixResult` dataclass. |
| [`kernels.py`](./kernels.py) | Extracts normalized panel arrays, projects Positive Semi-Definite (PSD) matrices, and computes Radial Basis Function (RBF) kernels. |
| [`lenses_trajectory.py`](./lenses_trajectory.py) | Implements physics attractor, spectral phase, elastic Dynamic Time Warping (DTW), MiniROCKET, structural, and foundation lenses. |
| [`multimodal.py`](./multimodal.py) | Computes text $n$-gram Latent Semantic Analysis (LSA), external embedding, Gower attribute, and hierarchy Lowest Common Ancestor (LCA) similarity. |
| [`pairwise_matrix.py`](./pairwise_matrix.py) | Builds multi-lens pairwise similarity matrices with canopy Nyström approximation and 2D spectral embeddings. |
| [`substitutes_and_trends.py`](./substitutes_and_trends.py) | Recommends inventory-aware stockout substitutes (`recommend_substitutes_df`) and detects lead-lag emerging trends. |
