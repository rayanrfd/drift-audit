"""
fpr_permutation.py — estimation empirique du taux de faux positifs (FPR)
par réordonnancement des batches.

Principe
--------
Les réponses des 1000 prompts sont déjà générées et scorées. L'ordre dans
lequel elles sont découpées en batches de 25 est arbitraire : on peut le
permuter et relancer l'audit sans aucun appel API.

Chaque permutation donne un run indépendant *du point de vue du découpage*,
ce qui permet de passer d'un résultat binaire ("ça n'a pas déclenché") à un
taux mesuré avec intervalle de confiance ("0/20, IC 95% = [0%, 16.8%]").

Point critique : la permutation est appliquée CONJOINTEMENT aux deux listes
de scores. Le betting score de Richter est apparié sur le prompt
    1 + phi(B(x_i, M(x_i))) - phi(B(x_i, M'(x_i)))
donc le score de A et celui de A_BIS pour un même prompt doivent rester
ensemble. Permuter indépendamment casserait l'appariement et changerait la
nature du test.

Limite à documenter : les runs réutilisent les mêmes 1000 réponses. Ils ne
sont donc PAS indépendants au sens statistique strict. L'IC affiché est
optimiste ; il mesure la variabilité due au découpage en batches et à
l'initialisation de phi, pas celle due à l'échantillonnage des réponses.

Usage
-----
    python fpr_permutation.py                 # 20 runs contrôle négatif + 20 runs détection
    python fpr_permutation.py --runs 50
    python fpr_permutation.py --skip-detection # contrôle négatif seulement (plus rapide)
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from drift_audit.audit.sequential import audit_testing
from drift_audit.config import (
    ALPHA,
    AUDIT_BATCH_SIZE,
    AUDIT_EPS,
    FIGURES_DIR,
    MODEL_A,
    MODEL_A_BIS,
    MODEL_B,
    RESULTS_DIR,
)
from drift_audit.evaluate import get_aligned_scores
from drift_audit.audit.phi import Phi

OUT_DIR = FIGURES_DIR
LOG_THRESHOLD = math.log(1.0 / ALPHA)


# --------------------------------------------------------------------------
# Statistiques
# --------------------------------------------------------------------------

def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance de Wilson pour une proportion k/n.

    Préféré à l'intervalle normal car il reste valide quand k = 0 ou k = n,
    ce qui est exactement le cas attendu ici (0 déclenchement sur n runs).
    """
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------

def run_permutations(
    scores_x: list[float],
    scores_y: list[float],
    n_runs: int,
    label: str,
    seed0: int = 0,
) -> list[dict]:
    """Relance l'audit sur n_runs réordonnancements conjoints des paires."""
    n = min(len(scores_x), len(scores_y))
    sx = np.asarray(scores_x[:n], dtype=float)
    sy = np.asarray(scores_y[:n], dtype=float)

    results = []
    for run in range(n_runs):
        seed = seed0 + run
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)  # MÊME permutation des deux côtés

        # seed torch : contrôle l'init de phi et le dropout, pour reproductibilité
        torch.manual_seed(seed)

        history, detected_at = audit_testing(
            sx[perm].tolist(),
            sy[perm].tolist(),
            Phi(),                 # phi NEUVE à chaque run (sinon fuite entre runs)
            verbose=False,
        )
        results.append({
            "run": run,
            "seed": seed,
            "detected_at": detected_at,
            "final_log_wealth": history[-1],
            "max_log_wealth": max(history),
            "history": history,
        })
        flag = f"DECLENCHE @ {detected_at}" if detected_at else "ok"
        print(f"  [{label}] run {run + 1}/{n_runs} (seed {seed}) : "
              f"logW final {history[-1]:+.3f}, max {max(history):+.3f} — {flag}")

    return results


def summarize(results: list[dict], label: str, n_samples: int) -> dict:
    n = len(results)
    k = sum(1 for r in results if r["detected_at"] is not None)
    lo, hi = wilson_interval(k, n)
    detections = [r["detected_at"] for r in results if r["detected_at"] is not None]
    finals = [r["final_log_wealth"] for r in results]
    maxes = [r["max_log_wealth"] for r in results]

    summary = {
        "label": label,
        "n_runs": n,
        "n_samples_per_run": n_samples,
        "n_triggered": k,
        "rate": k / n if n else None,
        "wilson_95": [lo, hi],
        "final_log_wealth_mean": float(np.mean(finals)),
        "final_log_wealth_std": float(np.std(finals)),
        "max_log_wealth_max": float(np.max(maxes)),
        "detection_times": detections,
        "detection_time_median": float(np.median(detections)) if detections else None,
        "detection_time_min": min(detections) if detections else None,
        "detection_time_max": max(detections) if detections else None,
    }

    print(f"\n--- {label} ---")
    print(f"  déclenchements       : {k}/{n}  ({100 * k / n:.1f}%)")
    print(f"  IC 95% (Wilson)      : [{100 * lo:.1f}%, {100 * hi:.1f}%]")
    print(f"  logW final           : {np.mean(finals):+.3f} ± {np.std(finals):.3f}")
    print(f"  logW max atteint     : {np.max(maxes):+.3f}  (seuil {LOG_THRESHOLD:.3f})")
    if detections:
        print(f"  détection (méd.)     : {np.median(detections):.0f} échantillons "
              f"[min {min(detections)}, max {max(detections)}]")
    return summary


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def plot_spaghetti(results_h0: list[dict], results_h1: list[dict] | None, path: Path) -> None:
    """Toutes les trajectoires de wealth superposées."""
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, r in enumerate(results_h0):
        x = np.arange(len(r["history"])) * AUDIT_BATCH_SIZE
        ax.plot(x, r["history"], color="gray", lw=1, alpha=0.5,
                label="a vs a_bis (controle negatif)" if i == 0 else None)

    if results_h1:
        for i, r in enumerate(results_h1):
            x = np.arange(len(r["history"])) * AUDIT_BATCH_SIZE
            ax.plot(x, r["history"], color="#D85A30", lw=1.2, alpha=0.6,
                    label="a vs b (detection)" if i == 0 else None)

    ax.axhline(LOG_THRESHOLD, color="red", ls="--", lw=1.2,
               label=f"seuil = {LOG_THRESHOLD:.2f}")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("echantillons observes")
    ax.set_ylabel("log W (preuve accumulee)")
    ax.set_title(f"Trajectoires sur {len(results_h0)} reordonnancements "
                 f"(batch={AUDIT_BATCH_SIZE}, eps={AUDIT_EPS})")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"saved {path}")
    plt.close(fig)


def plot_final_wealth_hist(results_h0: list[dict], path: Path) -> None:
    """Distribution du logW final du contrôle négatif, vs seuil."""
    finals = [r["final_log_wealth"] for r in results_h0]
    maxes = [r["max_log_wealth"] for r in results_h0]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(finals, bins=15, alpha=0.6, color="gray", label="logW final")
    ax.hist(maxes, bins=15, alpha=0.5, color="steelblue", label="logW max atteint")
    ax.axvline(LOG_THRESHOLD, color="red", ls="--", lw=1.5,
               label=f"seuil = {LOG_THRESHOLD:.2f}")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("log W")
    ax.set_ylabel("nombre de runs")
    ax.set_title("Controle negatif : distribution du wealth sur les reordonnancements")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"saved {path}")
    plt.close(fig)


def plot_detection_times(results_h1: list[dict], path: Path) -> None:
    """Distribution du temps de détection (a vs b)."""
    times = [r["detected_at"] for r in results_h1 if r["detected_at"] is not None]
    n_miss = sum(1 for r in results_h1 if r["detected_at"] is None)
    if not times:
        print("aucune detection : plot des temps de detection ignore")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(times, bins=15, color="#D85A30", alpha=0.75)
    ax.axvline(float(np.median(times)), color="black", ls="--", lw=1.5,
               label=f"mediane = {np.median(times):.0f}")
    ax.set_xlabel("echantillons avant declenchement")
    ax.set_ylabel("nombre de runs")
    title = f"a vs b : temps de detection sur {len(results_h1)} reordonnancements"
    if n_miss:
        title += f"  ({n_miss} non-detection)"
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"saved {path}")
    plt.close(fig)


# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=20,
                        help="nombre de reordonnancements (defaut 20)")
    parser.add_argument("--seed0", type=int, default=0,
                        help="seed de depart (defaut 0)")
    parser.add_argument("--skip-detection", action="store_true",
                        help="ne lancer que le controle negatif")
    args = parser.parse_args()

    scores_a, scores_a_bis, scores_b = get_aligned_scores(MODEL_A, MODEL_A_BIS, MODEL_B)
    n_samples = min(len(scores_a), len(scores_a_bis), len(scores_b))
    n_batches = n_samples // AUDIT_BATCH_SIZE

    print(f"\nconfig : {n_samples} echantillons, batch={AUDIT_BATCH_SIZE} "
          f"({n_batches} batches), eps={AUDIT_EPS}, alpha={ALPHA}, "
          f"seuil logW={LOG_THRESHOLD:.3f}")
    print(f"runs   : {args.runs} reordonnancements, seeds "
          f"{args.seed0}..{args.seed0 + args.runs - 1}\n")

    print("=== CONTROLE NEGATIF (a vs a_bis) ===")
    res_h0 = run_permutations(scores_a, scores_a_bis, args.runs, "H0", args.seed0)
    summary_h0 = summarize(res_h0, "controle negatif (a vs a_bis)", n_samples)

    res_h1 = None
    summary_h1 = None
    if not args.skip_detection:
        print("\n=== DETECTION (a vs b) ===")
        res_h1 = run_permutations(scores_a, scores_b, args.runs, "H1", args.seed0)
        summary_h1 = summarize(res_h1, "detection (a vs b)", n_samples)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_spaghetti(res_h0, res_h1, OUT_DIR / "fpr_trajectories.png")
    plot_final_wealth_hist(res_h0, OUT_DIR / "fpr_wealth_hist.png")
    if res_h1:
        plot_detection_times(res_h1, OUT_DIR / "fpr_detection_times.png")

    payload = {
        "config": {
            "n_samples": n_samples,
            "batch_size": AUDIT_BATCH_SIZE,
            "n_batches": n_batches,
            "eps": AUDIT_EPS,
            "alpha": ALPHA,
            "log_threshold": LOG_THRESHOLD,
            "n_runs": args.runs,
            "seed0": args.seed0,
            "model_a": MODEL_A.model_id,
            "model_a_system_prompt": MODEL_A.system_prompt,
            "model_a_bis": MODEL_A_BIS.model_id,
            "model_a_bis_system_prompt": MODEL_A_BIS.system_prompt,
            "model_b": MODEL_B.model_id,
            "model_b_system_prompt": MODEL_B.system_prompt,
        },
        "h0": {k: v for k, v in summary_h0.items()},
        "h1": ({k: v for k, v in summary_h1.items()} if summary_h1 else None),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / "fpr_summary.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"saved {out_json}")

    k, n = summary_h0["n_triggered"], summary_h0["n_runs"]
    lo, hi = summary_h0["wilson_95"]
    print(f"\nA REPORTER DANS LE TEST 1 :")
    print(f"  FPR mesure = {k}/{n} = {100 * k / n:.1f}%, "
          f"IC 95% Wilson [{100 * lo:.1f}%, {100 * hi:.1f}%]")
    print(f"  (garantie theorique : <= {100 * ALPHA:.0f}%)")


if __name__ == "__main__":
    main()
