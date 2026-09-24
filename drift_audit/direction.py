"""Diagnostic de direction après un test de Richter bilatéral.

Δ = mean_cur − mean_ref. Un Δ négatif signifie que le courant est plus bas
que la référence (pire si le score est une adéquation clinique).
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_N_BOOT = 1000
DEFAULT_SEED = 0
DEFAULT_ALPHA = 0.05


def direction_stats(
    scores_ref: list[float],
    scores_cur: list[float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Moyennes, Δ, et IC bootstrap apparié à 95 %."""
    if len(scores_ref) != len(scores_cur):
        raise ValueError(
            f"scores_ref ({len(scores_ref)}) et scores_cur ({len(scores_cur)}) "
            "doivent avoir la même longueur"
        )
    if not scores_ref:
        raise ValueError("direction_stats exige au moins un id aligné")

    ref = np.asarray(scores_ref, dtype=float)
    cur = np.asarray(scores_cur, dtype=float)
    mean_ref = float(ref.mean())
    mean_cur = float(cur.mean())
    delta = mean_cur - mean_ref

    rng = np.random.default_rng(seed)
    n = len(ref)
    boots = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        draw = rng.integers(0, n, size=n)
        boots[index] = cur[draw].mean() - ref[draw].mean()
    lower, upper = np.percentile(
        boots, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )
    return {
        "n": n,
        "mean_ref": mean_ref,
        "mean_cur": mean_cur,
        "delta": delta,
        "ci95": [float(lower), float(upper)],
        "n_boot": n_boot,
        "seed": seed,
    }
