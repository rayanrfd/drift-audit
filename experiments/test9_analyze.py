"""test9_analyze.py — lit outputs/results/test9_results.jsonl et produit le tableau
+ la figure demandes par le Test 9 (mediane, IQR, boxplot par regle).

Peut etre lance a tout moment, meme si test9_repeat.py n'est pas termine :
il analyse ce qui est deja ecrit.

    python test9_analyze.py
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from drift_audit.config import FIGURES_DIR, RESULTS_DIR
from drift_audit.storage import require_overwrite

IN_PATH = RESULTS_DIR / "test9_results.jsonl"
OUT_FIG = FIGURES_DIR / "test9_boxplot.png"

PIPELINES = ["A", "B-bonferroni", "B-average", "B-product", "B-balanced",
             "C-bonferroni", "C-average", "C-product", "C-balanced"]


def main(overwrite: bool = False) -> None:
    require_overwrite([OUT_FIG], overwrite)
    if not IN_PATH.exists():
        raise RuntimeError(f"{IN_PATH} n'existe pas -- lance test9_repeat.py d'abord")

    rows = [json.loads(line) for line in IN_PATH.read_text().splitlines() if line.strip()]
    print(f"{len(rows)} repetitions chargees\n")

    h1_by_pipeline = {p: [] for p in PIPELINES}
    fpr_count = {p: 0 for p in PIPELINES}

    for row in rows:
        for p in PIPELINES:
            if p not in row:
                continue
            if row[p]["h0"] is not None:
                fpr_count[p] += 1
            if row[p]["h1"] is not None:
                h1_by_pipeline[p].append(row[p]["h1"])

    print(f"{'pipeline':16s} {'FPR':>8s} {'mediane':>8s} {'IQR':>16s} {'n detecte':>10s}")
    print("-" * 64)
    for p in PIPELINES:
        vals = h1_by_pipeline[p]
        fpr = f"{fpr_count[p]}/{len(rows)}"
        if not vals:
            print(f"{p:16s} {fpr:>8s} {'--':>8s} {'--':>16s} {0:>10d}")
            continue
        med = np.median(vals)
        q1, q3 = np.percentile(vals, [25, 75])
        print(f"{p:16s} {fpr:>8s} {med:>8.0f} [{q1:>5.0f} ; {q3:>5.0f}] {len(vals):>10d}")

    data = [h1_by_pipeline[p] for p in PIPELINES if h1_by_pipeline[p]]
    labels = [p for p in PIPELINES if h1_by_pipeline[p]]

    if not data:
        print("\naucune detection enregistree, pas de figure produite")
        return

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.boxplot(data, tick_labels=labels)
    ax.set_ylabel("echantillons avant detection")
    ax.set_title(f"Test 9 — {len(rows)} repetitions, batch_size=5")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, dpi=150)
    print(f"\nsaved {OUT_FIG}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite", action="store_true",
        help="autoriser l'ecrasement de test9_boxplot.png",
    )
    args = parser.parse_args()
    main(overwrite=args.overwrite)
