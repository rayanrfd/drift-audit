# plot_results.py
import argparse
import math

import matplotlib.pyplot as plt
import numpy as np

from drift_audit.audit.sequential import audit_testing
from drift_audit.config import (
    ALPHA,
    AUDIT_BATCH_SIZE,
    FIGURES_DIR,
    MODEL_A,
    MODEL_A_BIS,
    MODEL_B,
)
from drift_audit.evaluate import get_aligned_scores
from drift_audit.audit.phi import Phi
from drift_audit.storage import require_overwrite


def status_label(name, x, detected_at):
    if detected_at is not None:
        return f"{name} — DECLENCHE a {detected_at} echantillons"
    return f"{name} — pas de declenchement ({x[-1]} echantillons testes)"


def wealth_curves():
    scores_a, scores_a_bis, scores_b = get_aligned_scores(MODEL_A, MODEL_A_BIS, MODEL_B)

    h0, at_h0 = audit_testing(scores_a, scores_a_bis, Phi(), verbose=False)
    h1, at_h1 = audit_testing(scores_a, scores_b, Phi(), verbose=False)

    threshold = math.log(1 / ALPHA)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x0 = np.arange(len(h0)) * AUDIT_BATCH_SIZE
    x1 = np.arange(len(h1)) * AUDIT_BATCH_SIZE

    ax.plot(x0, h0, color="gray", lw=2, label=status_label("a vs a_bis", x0, at_h0))
    ax.plot(x1, h1, color="#D85A30", lw=2.5, label=status_label("a vs b", x1, at_h1))

    if at_h0 is not None:
        ax.scatter([at_h0], [h0[-1]], color="gray", s=80, zorder=5, marker="X")
    if at_h1 is not None:
        ax.scatter([at_h1], [h1[-1]], color="#D85A30", s=80, zorder=5, marker="X")

    ax.axhline(threshold, color="red", ls="--", lw=1, label=f"seuil = {threshold:.2f}")
    ax.axhline(0, color="gray", lw=0.5)

    ax.set_xlabel("echantillons observes")
    ax.set_ylabel("log W (preuve accumulee)")
    ax.set_title("Detection de derive comportementale — informalite")
    ax.legend(loc="upper left")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "wealth_curves.png"
    plt.savefig(out, dpi=150)
    print(f"saved {out}")


def plot_score_pair(scores_x, scores_y, name_x, name_y, filename):
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 1, 50)
    ax.hist(scores_x, bins=bins, alpha=0.5, label=f"{name_x} (moy. {np.mean(scores_x):.3f})")
    ax.hist(scores_y, bins=bins, alpha=0.5, label=f"{name_y} (moy. {np.mean(scores_y):.3f})")
    ax.set_xlabel("score d'informalite")
    ax.set_ylabel("effectif")
    ax.set_title(f"Distributions — {name_x} vs {name_y}")
    ax.legend()
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / f"{filename}.png"
    plt.savefig(out, dpi=150)
    print(f"saved {out}")


def score_distributions():
    scores_a, scores_a_bis, scores_b = get_aligned_scores(MODEL_A, MODEL_A_BIS, MODEL_B)
    plot_score_pair(scores_a, scores_a_bis, "a", "a_bis", "score_dist_control")
    plot_score_pair(scores_a, scores_b, "a", "b", "score_dist_detection")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite", action="store_true",
        help="autoriser l'ecrasement des figures Test 1 (wealth_curves, score_dist_*)",
    )
    args = parser.parse_args()
    require_overwrite(
        [
            FIGURES_DIR / "wealth_curves.png",
            FIGURES_DIR / "score_dist_control.png",
            FIGURES_DIR / "score_dist_detection.png",
        ],
        args.overwrite,
    )
    wealth_curves()
    score_distributions()


if __name__ == "__main__":
    main()