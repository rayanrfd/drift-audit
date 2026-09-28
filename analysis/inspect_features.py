"""
inspect_features.py — applique la batterie de features aux reponses deja
collectees et diagnostique lesquelles portent du signal.

A lancer AVANT de brancher quoi que ce soit dans phi. Aucun appel API.

Deux verdicts par feature :
  1. VARIANCE  — la feature bouge-t-elle du tout ? Une feature constante
     viole la condition de l'Annexe C.5 de Richter (chaque comportement doit
     se manifester avec proba non nulle) et doit etre retiree.
  2. SEPARATION — la feature distingue-t-elle A de B ? Mesuree par la
     statistique de Kolmogorov-Smirnov et par l'AUC. Ces deux mesures sont
     DESCRIPTIVES : elles servent a choisir les features, jamais a decider
     s'il y a derive (cf. inflation d'erreur de type I, Richter Annexe C.3).

Le controle negatif (a vs a_bis) sert de reference de bruit : une feature
dont la separation A/B n'excede pas la separation A/A_BIS n'apporte rien.

Usage :
    python inspect_features.py
"""

import argparse
import json
from pathlib import Path

from drift_audit.scoring.feature_env import ensure_feature_environment

ensure_feature_environment()

import numpy as np

from drift_audit.config import MODEL_A, MODEL_A_BIS, MODEL_B, RESULTS_DIR
from drift_audit.evaluate import responses_path, valid_ids
from drift_audit.scoring.features import FEATURE_NAMES, feature_matrix
from drift_audit.storage import read_jsonl, require_overwrite


def load_aligned_responses(*cfgs) -> tuple[list[int], dict[str, list[str]]]:
    """Reponses appariees, restreintes aux ids valides dans TOUTES les configs."""
    keep = set.intersection(*(valid_ids(c) for c in cfgs))
    ids = sorted(keep)
    out = {}
    for c in cfgs:
        by_id = {r["id"]: r["response"] for r in read_jsonl(responses_path(c))}
        out[c.name] = [by_id[i] for i in ids]
    print(f"aligned on {len(ids)} valid prompts")
    return ids, out


def compute_matrix(responses: list[str]) -> np.ndarray:
    """(n, d) — une ligne par reponse, une colonne par feature.

    Passe par feature_matrix(), qui utilise nlp.pipe() : nettement plus rapide
    que d'appeler les pipelines spaCy une fois par reponse.
    """
    return np.array(feature_matrix(responses))


def ks_statistic(x: np.ndarray, y: np.ndarray) -> float:
    """Statistique de KS a deux echantillons, sans scipy. Descriptif uniquement."""
    grid = np.sort(np.concatenate([x, y]))
    cx = np.searchsorted(np.sort(x), grid, side="right") / len(x)
    cy = np.searchsorted(np.sort(y), grid, side="right") / len(y)
    return float(np.max(np.abs(cx - cy)))


def auc(x: np.ndarray, y: np.ndarray) -> float:
    """AUC via la statistique de Mann-Whitney, gestion des ex aequo incluse.

    0.5 = aucune separation. On renvoie max(auc, 1-auc) pour que la valeur
    mesure la separation quel que soit le sens de l'effet.
    """
    both = np.concatenate([x, y])
    order = np.argsort(both, kind="mergesort")
    ranks = np.empty(len(both), dtype=float)
    sorted_vals = both[order]
    i = 0
    while i < len(both):
        j = i
        while j + 1 < len(both) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg = (i + j) / 2 + 1
        ranks[order[i:j + 1]] = avg
        i = j + 1
    n1, n2 = len(x), len(y)
    r1 = ranks[:n1].sum()
    a = (r1 - n1 * (n1 + 1) / 2) / (n1 * n2)
    return float(max(a, 1 - a))


def main(overwrite: bool = False) -> None:
    out = RESULTS_DIR / "feature_diagnostic.json"
    npz = RESULTS_DIR / "feature_matrices.npz"
    require_overwrite([out, npz], overwrite)

    _, resp = load_aligned_responses(MODEL_A, MODEL_A_BIS, MODEL_B)

    print("calcul des features...")
    mats = {name: compute_matrix(r) for name, r in resp.items()}
    A, A_BIS, B = mats["a"], mats["a_bis"], mats["b"]

    rows = []
    for j, name in enumerate(FEATURE_NAMES):
        a, ab, b = A[:, j], A_BIS[:, j], B[:, j]
        rows.append({
            "feature": name,
            "mean_a": float(a.mean()),
            "mean_b": float(b.mean()),
            "std_a": float(a.std()),
            "spread_a": float(a.max() - a.min()),
            "ks_control": ks_statistic(a, ab),
            "ks_detect": ks_statistic(a, b),
            "auc_control": auc(a, ab),
            "auc_detect": auc(a, b),
        })

    print("\n" + "=" * 104)
    print(f"{'feature':22} {'moy A':>7} {'moy B':>7} {'etendue':>8} "
          f"{'KS ctrl':>8} {'KS A/B':>8} {'AUC ctrl':>9} {'AUC A/B':>8}  verdict")
    print("=" * 104)

    keep, drop, weak = [], [], []
    for r in rows:
        if r["spread_a"] < 1e-9:
            verdict, bucket = "CONSTANTE -> retirer", drop
        elif r["auc_detect"] <= r["auc_control"] + 0.01:
            verdict, bucket = "pas mieux que le bruit", drop
        elif r["auc_detect"] >= 0.60:
            verdict, bucket = "FORTE -> garder", keep
        elif r["auc_detect"] >= 0.55:
            verdict, bucket = "faible -> garder", weak
        else:
            verdict, bucket = "marginale", weak
        bucket.append(r["feature"])
        print(f"{r['feature']:22} {r['mean_a']:7.3f} {r['mean_b']:7.3f} "
              f"{r['spread_a']:8.3f} {r['ks_control']:8.3f} {r['ks_detect']:8.3f} "
              f"{r['auc_control']:9.3f} {r['auc_detect']:8.3f}  {verdict}")

    print("=" * 104)
    print(f"\nA GARDER   ({len(keep):2}) : {', '.join(keep) or '-'}")
    print(f"FAIBLES    ({len(weak):2}) : {', '.join(weak) or '-'}")
    print(f"A RETIRER  ({len(drop):2}) : {', '.join(drop) or '-'}")
    print(f"\ndimension retenue si on garde fortes + faibles : "
          f"d = {len(keep) + len(weak)}")
    print("\nRappel : KS et AUC sont DESCRIPTIFS. Ils servent a choisir les")
    print("features, pas a decider s'il y a derive — c'est le role du test")
    print("sequentiel, seul a controler le taux de faux positifs.")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"rows": rows, "keep": keep, "weak": weak, "drop": drop},
        indent=2, ensure_ascii=False))
    print(f"\nsaved {out}")

    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, a=A, a_bis=A_BIS, b=B, names=np.array(FEATURE_NAMES))
    print(f"saved {npz}  (matrices pretes pour phi)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite", action="store_true",
        help="autoriser l'ecrasement de feature_diagnostic.json / feature_matrices.npz",
    )
    args = parser.parse_args()
    main(overwrite=args.overwrite)