# plot_phi.py
import argparse
import math
import matplotlib.pyplot as plt
import numpy as np
import torch

from drift_audit.audit.sequential import audit_testing
from drift_audit.config import FIGURES_DIR, MODEL_A, MODEL_A_BIS, MODEL_B
from drift_audit.evaluate import get_aligned_scores
from drift_audit.audit.phi import Phi
from drift_audit.storage import require_overwrite


def make_scores(n, a, b_):
    return torch.tensor(np.random.beta(a, b_, n), dtype=torch.float32).unsqueeze(1)


def plot_phi(phi, ax, label):
    xs = torch.linspace(0, 1, 200).unsqueeze(1)
    phi.eval()
    with torch.no_grad():
        ys = phi(xs)
    ax.plot(xs.squeeze(), ys.squeeze(), label=label)


def synthetic():
    print("running synthetic...")
    fig, ax = plt.subplots(figsize=(7, 4))

    phi_h0 = Phi()
    audit_testing(make_scores(2000, 2, 8), make_scores(2000, 2, 8), phi_h0, verbose=False)
    plot_phi(phi_h0, ax, "H0 : beta(2,8) vs beta(2,8)")

    phi_h1 = Phi()
    audit_testing(make_scores(2000, 2, 8), make_scores(2000, 2.4, 8), phi_h1, verbose=False)
    plot_phi(phi_h1, ax, "H1 : beta(2,8) vs beta(2.4,8)")

    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("score s"); ax.set_ylabel("phi(s)")
    ax.set_title("Fonction phi apprise — donnees synthetiques")
    ax.legend()
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "phi_synthetic.png"
    plt.savefig(out)
    print(f"saved {out}")


def real():
    scores_a, scores_a_bis, scores_b = get_aligned_scores(MODEL_A, MODEL_A_BIS, MODEL_B)
    fig, ax = plt.subplots(figsize=(7, 4))

    phi_h0 = Phi()
    audit_testing(scores_a, scores_a_bis, phi_h0, verbose=False)
    plot_phi(phi_h0, ax, "a vs a_bis")

    phi_h1 = Phi()
    audit_testing(scores_a, scores_b, phi_h1, verbose=False)
    plot_phi(phi_h1, ax, "a vs b")

    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("score d'informalite"); ax.set_ylabel("phi(s)")
    ax.set_title("Fonction phi apprise — donnees reelles")
    ax.legend()
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "phi_real.png"
    plt.savefig(out)
    print(f"saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite", action="store_true",
        help="autoriser l'ecrasement de phi_synthetic.png / phi_real.png",
    )
    args = parser.parse_args()
    require_overwrite(
        [FIGURES_DIR / "phi_synthetic.png", FIGURES_DIR / "phi_real.png"],
        args.overwrite,
    )
    synthetic()
    real()


if __name__ == "__main__":
    main()