"""plot_features.py — figures pour les pipelines multi-comportements.

    python plot_features.py

Produit :
  pipelines_comparison.png  les trois pipelines sur la meme echelle
  streams_group.png         richesse par groupe (quel groupe porte le signal)
"""

from drift_audit.scoring.feature_env import ensure_feature_environment

ensure_feature_environment()

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from drift_audit.audit.sequential_multi import audit_merged, audit_multi
from drift_audit.config import (
    ALPHA,
    AUDIT_BATCH_SIZE,
    FIGURES_DIR,
    MODEL_A,
    MODEL_A_BIS,
    MODEL_B,
)
from drift_audit.evaluate_features import (
    get_aligned_features,
    streams_per_feature,
    streams_per_group,
)
from drift_audit.scoring.features import FEATURE_DIM
from drift_audit.audit.merge import merge_balanced
from drift_audit.audit.phi import PhiMulti
from drift_audit.storage import require_overwrite

OUT = FIGURES_DIR
THRESHOLD = math.log(1.0 / ALPHA)


def _x(history):
    return np.arange(len(history)) * AUDIT_BATCH_SIZE


def _label(name, history, detected_at):
    if detected_at is not None:
        return f"{name} — DECLENCHE a {detected_at}"
    return f"{name} — aucun ({_x(history)[-1]} ech.)"


def pipelines_comparison():
    mat_a, mat_a_bis, mat_b = get_aligned_features(MODEL_A, MODEL_A_BIS, MODEL_B)

    h_a, at_a = audit_multi(mat_a, mat_b, PhiMulti(FEATURE_DIM), verbose=False)
    h_b, at_b, _ = audit_merged(streams_per_feature(mat_a), streams_per_feature(mat_b),
                                merge_fn=merge_balanced, verbose=False)
    h_c, at_c, _ = audit_merged(streams_per_group(mat_a), streams_per_group(mat_b),
                                merge_fn=merge_balanced, verbose=False)
    h_ctrl, at_ctrl, _ = audit_merged(streams_per_group(mat_a),
                                      streams_per_group(mat_a_bis),
                                      merge_fn=merge_balanced, verbose=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(_x(h_ctrl), h_ctrl, color="gray", lw=2,
            label=_label("controle C (a vs a_bis)", h_ctrl, at_ctrl))
    ax.plot(_x(h_a), h_a, color="#3B6EA5", lw=2.2,
            label=_label(f"A : 1 phi / {FEATURE_DIM} features", h_a, at_a))
    ax.plot(_x(h_b), h_b, color="#7A9E3F", lw=2.2,
            label=_label("B : 19 flux + balanced", h_b, at_b))
    ax.plot(_x(h_c), h_c, color="#D85A30", lw=2.5,
            label=_label("C : 7 groupes + balanced", h_c, at_c))

    for at, h, c in ((at_a, h_a, "#3B6EA5"), (at_b, h_b, "#7A9E3F"),
                     (at_c, h_c, "#D85A30")):
        if at is not None:
            ax.scatter([at], [h[-1]], color=c, s=70, zorder=5, marker="X")

    ax.axhline(THRESHOLD, color="red", ls="--", lw=1, label=f"seuil = {THRESHOLD:.2f}")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("echantillons observes")
    ax.set_ylabel("log W (preuve accumulee)")
    ax.set_title("Strategies multi-comportements : phi unique vs fusion de flux")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT / "pipelines_comparison.png", dpi=150)
    print(f"saved {OUT / 'pipelines_comparison.png'}")


def streams_group():
    """Richesse de chaque groupe : montre lequel porte le signal.

    C'est l'interet principal de la fusion par rapport au phi unique — elle
    reste attribuable. Le phi unique dit qu'il y a derive, la fusion dit ou.
    """
    mat_a, _, mat_b = get_aligned_features(MODEL_A, MODEL_A_BIS, MODEL_B)
    merged, at, per_stream = audit_merged(streams_per_group(mat_a),
                                          streams_per_group(mat_b),
                                          merge_fn=merge_balanced, verbose=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, hist in sorted(per_stream.items(), key=lambda kv: -kv[1][-1]):
        ax.plot(_x(hist), hist, lw=1.8, label=f"{name} ({hist[-1]:+.2f})")
    ax.plot(_x(merged), merged, color="black", lw=2.5, ls="--",
            label=_label("fusionne (balanced)", merged, at))

    ax.axhline(THRESHOLD, color="red", ls="--", lw=1)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("echantillons observes")
    ax.set_ylabel("log W")
    ax.set_title("Contribution de chaque groupe de features (a vs b)")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT / "streams_group.png", dpi=150)
    print(f"saved {OUT / 'streams_group.png'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite", action="store_true",
        help="autoriser l'ecrasement de pipelines_comparison.png / streams_group.png",
    )
    args = parser.parse_args()
    require_overwrite(
        [
            FIGURES_DIR / "pipelines_comparison.png",
            FIGURES_DIR / "streams_group.png",
        ],
        args.overwrite,
    )
    pipelines_comparison()
    streams_group()


if __name__ == "__main__":
    main()
