# `similarity` (`src/scale_forecasting/similarity/`)

Multi-modal 7-lens time-series similarity, clustering, analog search, substitutes, and trend detection.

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

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Multi-modal 7-lens time-series similarity, clustering, analog search, substitutes, and trend detection. |
| [`clustering_and_search.py`](./clustering_and_search.py) | Similarity clustering, silhouette scoring, kinematic analog search, and 2D similarity plots. |
| [`contracts.py`](./contracts.py) | Similarity method aliases, constants, and SimilarityMatrixResult dataclass. |
| [`kernels.py`](./kernels.py) | Panel series extraction, z-score normalization, PSD projection, and RBF kernels. |
| [`lenses_trajectory.py`](./lenses_trajectory.py) | Physics attractor, spectral phase, elastic DTW, MiniROCKET, structural, and foundation lenses. |
| [`multimodal.py`](./multimodal.py) | Multimodal text n-gram LSA, external embedding, Gower attribute, and hierarchy LCA similarity. |
| [`pairwise_matrix.py`](./pairwise_matrix.py) | Spectral 2D embedding, canopy Nystrom approximation, and multi-lens similarity matrix engine. |
| [`substitutes_and_trends.py`](./substitutes_and_trends.py) | Inventory-aware stockout substitute recommendation and lead-lag emerging trend detection. |
