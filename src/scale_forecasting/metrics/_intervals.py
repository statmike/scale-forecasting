"""The prediction-interval convention the interval metrics score against.

Shared by `pinball` and `interval_score`, which are the two metrics whose *value* depends on which
quantiles the bounds represent — a pinball loss computed at the wrong q is a different number, not
a wrong one, so nothing downstream would notice. Kept in one file so the two can never disagree.

These mirror `models.base_model.DEFAULT_QUANTILES`, which is where a model that builds its band
from residual quantiles gets the bounds it writes. If that changes, this changes with it.
"""

from __future__ import annotations

from collections.abc import Sequence

# Lower bound at the 0.1 quantile, upper at the 0.9.
LOWER_Q = 0.1
UPPER_Q = 0.9

# The nominal miss rate of the [0.1, 0.9] interval — the α the Winkler interval score penalises
# with. Derived from the bounds above so the two can never drift apart.
INTERVAL_ALPHA = 2.0 * LOWER_Q


def resolve_interval_quantiles(
    *,
    alpha: float | None = None,
    quantiles: Sequence[float] | None = None,
) -> tuple[float, float, float]:
    """Resolve ``(lower_q, upper_q, alpha)`` from explicit ``alpha`` or ``quantiles``.

    Defaults to ``(0.1, 0.9, 0.2)`` when neither is supplied so existing 80% PI callers are
    unchanged.
    """
    if quantiles is not None:
        clean = sorted(float(q) for q in quantiles if 0.0 < float(q) < 1.0)
        if len(clean) >= 2:
            lo_q = clean[0]
            hi_q = clean[-1]
            eff_alpha = (
                float(alpha)
                if (alpha is not None and 0.0 < float(alpha) < 1.0)
                else max(1e-6, min(1.0 - 1e-6, 1.0 - (hi_q - lo_q)))
            )
            return lo_q, hi_q, eff_alpha
    if alpha is not None:
        eff_alpha = float(alpha)
        if not (0.0 < eff_alpha < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1); got {alpha!r}")
        half = eff_alpha / 2.0
        return half, 1.0 - half, eff_alpha
    return LOWER_Q, UPPER_Q, INTERVAL_ALPHA
