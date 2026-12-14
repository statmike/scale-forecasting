"""Deterministic synthetic sample panels shared across playground and workbench.

Extracted from ``playground.py`` into ``data_gen/`` so ``workbench`` never
imports ``playground``, severing all ``workbench -> playground`` edges in SCC #8.
"""

from __future__ import annotations

import pandas as pd

from .generator import GenConfig, generate_panel

# Fixed seed so sample panels stay reproducible run-to-run.
SAMPLE_SEED = 20260726


def sample_data(
    *,
    n_series: int = 3,
    history: int = 730,
    freq: str = "D",
    with_exog: bool = False,
    with_hierarchy: bool = False,
    seed: int = SAMPLE_SEED,
) -> pd.DataFrame:
    """Generate a deterministic sample panel via the real synthetic generator.

    Matches the shipped 100k dataset generator so local examples exercise the
    same columns and distributions as large cloud runs.
    """
    cfg = GenConfig(
        history=history,
        freq=freq,
        with_exog=with_exog,
        with_hierarchy=with_hierarchy,
    )
    return generate_panel(n_series, cfg, seed)
