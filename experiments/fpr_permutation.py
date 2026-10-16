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
    python fpr_permutation.py --score-source clinical --ref a_hb --h0 a_bis_hb --h1 b_hb \\
        --runs 60 --seed0 0 --scores-dir tests/fixtures/synthetic_clinical \\
        --out tests/results/fpr_clinical_synthetic.json
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from drift_audit.audit.phi import Phi, PhiMulti
from drift_audit.audit.sequential import audit_testing
from drift_audit.audit.sequential_multi import audit_multi
from drift_audit.config import (
    ALPHA,
    AUDIT_BATCH_SIZE,
    AUDIT_EPS,
    CONFIGS_BY_NAME,
    run_models,
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
)
from drift_audit.storage import distinct_values, file_hash, require_overwrite
from drift_audit.paths import PROJECT_ROOT

OUT_DIR = FIGURES_DIR
LOG_THRESHOLD = math.log(1.0 / ALPHA)
# Registre commun (drift_audit/config.py), plus de copie locale.
NAMED_CONFIGS = CONFIGS_BY_NAME
TEST1_TRIPLE = ("a", "a_bis", "b")
OFFICIAL_SUMMARY = RESULTS_DIR / "fpr_summary.json"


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


def is_test1(score_source: str, ref: str, h0: str, h1: str) -> bool:
    return score_source == "formality" and (ref, h0, h1) == TEST1_TRIPLE


def default_out_path(score_source: str, ref: str, h0: str, h1: str) -> Path:
    """fpr_summary.json seulement pour le Test 1 (formalité a / a_bis / b)."""
    if is_test1(score_source, ref, h0, h1):
        return RESULTS_DIR / "fpr_summary.json"
    if score_source == "clinical":
        return PROJECT_ROOT / "tests" / "results" / f"fpr_clinical_{ref}_vs_{h1}.json"
    return RESULTS_DIR / f"fpr_{score_source}_{ref}_vs_{h1}.json"


def figure_paths(out_json: Path, fig_dir: Path | None = None) -> dict[str, Path]:
    """Noms historiques pour le Test 1, préfixe du JSON sinon."""
    stem = "fpr" if out_json.name == "fpr_summary.json" else out_json.stem
    base = Path(fig_dir) if fig_dir is not None else FIGURES_DIR
    return {
        "trajectories": base / f"{stem}_trajectories.png",
        "wealth_hist": base / f"{stem}_wealth_hist.png",
        "detection_times": base / f"{stem}_detection_times.png",
    }


def refuse_official_results(
    out_json: Path, score_source: str, ref: str, h0: str, h1: str
) -> None:
    resolved = Path(out_json).resolve()
    summary = OFFICIAL_SUMMARY.resolve()
    official_dir = RESULTS_DIR.resolve()
    if resolved == summary and not is_test1(score_source, ref, h0, h1):
        raise SystemExit("Ne jamais ecraser outputs/results/fpr_summary.json")
    if score_source == "clinical" and (
        resolved.parent == official_dir or official_dir in resolved.parents
    ):
        raise SystemExit(
            "Refus d'écrire un FPR clinical dans outputs/results/. "
            "Utiliser --out tests/results/..."
        )


def score_path_for(
    score_source: str,
    name: str,
    scores_dir: Path | None = None,
) -> Path:
    if score_source == "formality":
        return DATA_DIR / "scores_formality" / f"{name}.jsonl"
    if score_source == "features":
        return DATA_DIR / "scores_features" / f"{name}.jsonl"
    if score_source == "clinical":
        from drift_audit.evaluate_clinical import (
            clinical_adequacy_path,
            default_clinical_dir,
        )

        directory = Path(scores_dir) if scores_dir is not None else default_clinical_dir()
        return clinical_adequacy_path(directory, name)
    raise SystemExit(f"--score-source inconnu : {score_source}")


def score_file_records(
    score_source: str,
    names: tuple[str, ...],
    scores_dir: Path | None = None,
) -> dict[str, dict[str, str | None]]:
    records: dict[str, dict[str, str | None]] = {}
    for name in names:
        path = score_path_for(score_source, name, scores_dir)
        records[name] = {
            "path": str(path),
            "hash": file_hash(path) if path.exists() else None,
        }
        if score_source == "clinical":
            # nom de la config d'origine, si le fichier l'écrit (alive-drift : L, M...).
            # Seulement en clinique : les sorties formality / features (dont le Test 1,
            # outputs/results/fpr_summary.json) gardent exactement leurs clés.
            records[name]["configs"] = distinct_values(path, "config")
    return records


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------

def _audit_once(sx: np.ndarray, sy: np.ndarray) -> tuple[list[float], int | None]:
    if sx.ndim == 1:
        return audit_testing(sx.tolist(), sy.tolist(), Phi(), verbose=False)
    return audit_multi(
        sx.tolist(), sy.tolist(), PhiMulti(sx.shape[1]), verbose=False
    )


def run_permutations(
    scores_x: list,
    scores_y: list,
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

        history, detected_at = _audit_once(sx[perm], sy[perm])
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


def load_aligned_pairs(
    score_source: str,
    ref: str,
    h0: str,
    h1: str,
    scores_dir: Path | None = None,
    responses_dir: Path | None = None,
    min_pairs: int = AUDIT_BATCH_SIZE,
):
    """Charge trois flux appariés. N'importe evaluate que pour la formalité."""
    for name in (ref, h0, h1):
        if name not in NAMED_CONFIGS:
            raise SystemExit(f"Config inconnue : {name}. Connues : {sorted(NAMED_CONFIGS)}")
    if score_source == "formality":
        from drift_audit.evaluate import get_aligned_scores

        cfg_ref, cfg_h0, cfg_h1 = (NAMED_CONFIGS[ref], NAMED_CONFIGS[h0], NAMED_CONFIGS[h1])
        return get_aligned_scores(cfg_ref, cfg_h0, cfg_h1)
    if score_source == "features":
        from drift_audit.replay_features import load_aligned_feature_matrices

        matrices, _ = load_aligned_feature_matrices(
            (ref, h0, h1),
            DATA_DIR / "scores_features",
            DATA_DIR / "responses",
        )
        return matrices
    if score_source == "clinical":
        from drift_audit.evaluate_clinical import (
            default_clinical_dir,
            get_aligned_clinical_from_dir,
            require_min_pairs,
        )

        directory = Path(scores_dir) if scores_dir is not None else default_clinical_dir()
        aligned = get_aligned_clinical_from_dir(
            directory, (ref, h0, h1), responses_dir=responses_dir
        )
        require_min_pairs(aligned, min_pairs)
        print(f"jury_fingerprint : {aligned.jury_fingerprint or 'absente (fixtures)'}")
        return aligned.scores
    raise SystemExit(
        f"--score-source doit être formality, features ou clinical, pas {score_source}"
    )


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
                label="H0 (controle negatif)" if i == 0 else None)

    if results_h1:
        for i, r in enumerate(results_h1):
            x = np.arange(len(r["history"])) * AUDIT_BATCH_SIZE
            ax.plot(x, r["history"], color="#D85A30", lw=1.2, alpha=0.6,
                    label="H1 (detection)" if i == 0 else None)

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
    """Distribution du temps de détection (H1)."""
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
    title = f"H1 : temps de detection sur {len(results_h1)} reordonnancements"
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
    parser.add_argument("--score-source", choices=("formality", "features", "clinical"),
                        default="formality")
    parser.add_argument("--ref", default="a")
    parser.add_argument("--h0", default="a_bis")
    parser.add_argument("--h1", default="b")
    parser.add_argument("--scores-dir", type=Path, default=None,
                        help="Dossier des scores (clinical : {cfg}_clinical_adequacy.jsonl)")
    parser.add_argument("--out", type=Path, default=None,
                        help="JSON de sortie (defaut : fpr_summary.json en mode Test 1)")
    parser.add_argument("--fig-dir", type=Path, default=None,
                        help="Dossier des figures (defaut : outputs/figures, ou le dossier du JSON en clinical)")
    parser.add_argument("--overwrite", action="store_true",
                        help="autoriser l'ecrasement des sorties existantes")
    parser.add_argument(
        "--responses-dir",
        type=Path,
        default=None,
        help="Filtre short_response (clinical seulement). Omis = désactivé.",
    )
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=AUDIT_BATCH_SIZE,
        help="Nombre minimal de paires alignées (defaut : un lot).",
    )
    args = parser.parse_args()

    out_json = args.out or default_out_path(args.score_source, args.ref, args.h0, args.h1)
    refuse_official_results(out_json, args.score_source, args.ref, args.h0, args.h1)
    fig_dir = args.fig_dir
    if fig_dir is None and args.score_source == "clinical":
        fig_dir = out_json.parent
    figs = figure_paths(out_json, fig_dir)
    require_overwrite([out_json, *figs.values()], args.overwrite)

    scores_ref, scores_h0, scores_h1 = load_aligned_pairs(
        args.score_source,
        args.ref,
        args.h0,
        args.h1,
        scores_dir=args.scores_dir,
        responses_dir=args.responses_dir,
        min_pairs=args.min_pairs,
    )
    n_samples = min(len(scores_ref), len(scores_h0), len(scores_h1))
    n_batches = n_samples // AUDIT_BATCH_SIZE
    if n_batches < 1:
        raise SystemExit(
            f"{n_samples} echantillons : moins d'un lot de {AUDIT_BATCH_SIZE}, "
            "le FPR n'aurait aucun sens."
        )

    print(f"\nconfig : {n_samples} echantillons, batch={AUDIT_BATCH_SIZE} "
          f"({n_batches} batches), eps={AUDIT_EPS}, alpha={ALPHA}, "
          f"seuil logW={LOG_THRESHOLD:.3f}")
    print(f"source : {args.score_source}  {args.ref} vs {args.h0} / {args.h1}")
    print(f"runs   : {args.runs} reordonnancements, seeds "
          f"{args.seed0}..{args.seed0 + args.runs - 1}\n")

    print(f"=== CONTROLE NEGATIF ({args.ref} vs {args.h0}) ===")
    res_h0 = run_permutations(scores_ref, scores_h0, args.runs, "H0", args.seed0)
    summary_h0 = summarize(
        res_h0, f"controle negatif ({args.ref} vs {args.h0})", n_samples
    )

    res_h1 = None
    summary_h1 = None
    if not args.skip_detection:
        print(f"\n=== DETECTION ({args.ref} vs {args.h1}) ===")
        res_h1 = run_permutations(scores_ref, scores_h1, args.runs, "H1", args.seed0)
        summary_h1 = summarize(
            res_h1, f"detection ({args.ref} vs {args.h1})", n_samples
        )

    for fig_path in figs.values():
        fig_path.parent.mkdir(parents=True, exist_ok=True)
    plot_spaghetti(res_h0, res_h1, figs["trajectories"])
    plot_final_wealth_hist(res_h0, figs["wealth_hist"])
    if res_h1:
        plot_detection_times(res_h1, figs["detection_times"])

    payload = {
        "config": {
            "score_source": args.score_source,
            "ref": args.ref,
            "h0": args.h0,
            "h1": args.h1,
            "n_samples": n_samples,
            "batch_size": AUDIT_BATCH_SIZE,
            "n_batches": n_batches,
            "eps": AUDIT_EPS,
            "alpha": ALPHA,
            "log_threshold": LOG_THRESHOLD,
            "n_runs": args.runs,
            "seed0": args.seed0,
            "scores_dir": str(args.scores_dir) if args.scores_dir else None,
            "score_files": score_file_records(
                args.score_source,
                (args.ref, args.h0, args.h1),
                args.scores_dir,
            ),
            **run_models(
                args.ref,
                args.h0,
                args.h1,
                external_scores=(
                    args.score_source == "clinical" and args.scores_dir is not None
                ),
            ),
        },
        "h0": {k: v for k, v in summary_h0.items()},
        "h1": ({k: v for k, v in summary_h1.items()} if summary_h1 else None),
    }
    if is_test1(args.score_source, args.ref, args.h0, args.h1):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"saved {out_json}")

    k, n = summary_h0["n_triggered"], summary_h0["n_runs"]
    lo, hi = summary_h0["wilson_95"]
    if is_test1(args.score_source, args.ref, args.h0, args.h1):
        print(f"\nA REPORTER DANS LE TEST 1 :")
        print(f"  FPR mesure = {k}/{n} = {100 * k / n:.1f}%, "
              f"IC 95% Wilson [{100 * lo:.1f}%, {100 * hi:.1f}%]")
        print(f"  (garantie theorique : <= {100 * ALPHA:.0f}%)")


if __name__ == "__main__":
    main()
