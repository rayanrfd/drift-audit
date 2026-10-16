"""EXPÉRIENCE (branche exp-criteres, non relue, non testée, à ne pas fusionner telle quelle).

Richter critère par critère, sur les scores du jury d'alive-drift (aucun appel API).

Deux questions, deux familles de tests, pour H0 (A contre A_bis) et H1 (A contre B ou C) :

1. QUEL critère a dérivé ? Un test de Richter par critère (Φ scalaire), chacun au
   seuil α/K (Bonferroni, K = 8 critères : mise ×160 au lieu de ×20). Garantie :
   probabilité de désigner à tort AU MOINS UN critère ≤ α, quelle que soit la
   dépendance entre critères (Ville + borne de l'union). Pour chaque critère on
   ne garde que les questions où le jury a une valeur des deux côtés.

2. Y A-T-IL une dérive quelque part ? (au seuil α)
   - score : la note moyenne actuelle (référence, comme phase3_clinical) ;
   - phi_multi : un Φ sur le vecteur des K critères (Richter, annexe C.5) ;
   - fusion_average / fusion_balanced : K flux fusionnés (Bharti et al., merge.py).
   Ces tests veulent des flux alignés sur les mêmes questions : une valeur absente
   (tous les juges N/A) est remplacée par 0.5, des deux côtés, ce qui garde la
   validité sous H0 (même règle déterministe pour A et A_bis).

Chaque test : un run dans l'ordre des ids, puis `--runs` permutations conjointes
(graines seed0..seed0+runs-1), comme fpr_permutation.

    uv run python experiments/exp_criteres.py \\
        --scores-dir ../alive-drift/outputs/scores/jury3 --h1 B --runs 20 \\
        --out /tmp/exp_criteres_B.json

    Autre référence : --ref L --h0 L_bis --h1 M.

Lit directement les JSONL de alive-drift (outputs/scores/<run>/<config>.jsonl) :
aucun import entre dépôts. N'écrit jamais dans outputs/results/.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from drift_audit.audit.merge import MERGE_RULES
from drift_audit.audit.phi import Phi, PhiMulti
from drift_audit.audit.sequential import audit_testing
from drift_audit.audit.sequential_multi import audit_merged, audit_multi
from drift_audit.config import ALPHA, AUDIT_BATCH_SIZE
from drift_audit.paths import PROJECT_ROOT

FILL = 0.5  # valeur mise à la place d'un critère sans valeur (tout N/A), pour les tests alignés


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return [max(0.0, c - m), min(1.0, c + m)]


def load(scores_dir: Path, config: str) -> dict[int, dict]:
    rows = {}
    with open(scores_dir / f"{config}.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["config"] != config:
                raise SystemExit(f"{config}.jsonl : ligne de la config {row['config']}")
            qid = int(row["question_id"])
            if qid in rows:
                raise SystemExit(f"{config}.jsonl : question {qid} en double")
            rows[qid] = row
    return rows


def run_scalar(x: np.ndarray, y: np.ndarray, alpha: float, seed: int, perm: bool):
    order = np.random.default_rng(seed).permutation(len(x)) if perm else np.arange(len(x))
    torch.manual_seed(seed)
    _, at = audit_testing(x[order].tolist(), y[order].tolist(), Phi(), alpha=alpha, verbose=False)
    return at


def run_multi(x: np.ndarray, y: np.ndarray, seed: int, perm: bool):
    order = np.random.default_rng(seed).permutation(len(x)) if perm else np.arange(len(x))
    torch.manual_seed(seed)
    _, at = audit_multi(x[order].tolist(), y[order].tolist(), PhiMulti(x.shape[1]),
                        alpha=ALPHA, verbose=False)
    return at


def run_merged(x: np.ndarray, y: np.ndarray, names: list[str], rule: str, seed: int, perm: bool):
    order = np.random.default_rng(seed).permutation(len(x)) if perm else np.arange(len(x))
    torch.manual_seed(seed)
    sx = {n: x[order][:, [k]].tolist() for k, n in enumerate(names)}
    sy = {n: y[order][:, [k]].tolist() for k, n in enumerate(names)}
    _, at, _ = audit_merged(sx, sy, merge_fn=MERGE_RULES[rule], alpha=ALPHA, verbose=False)
    return at


def summarize(at_id, ats: list) -> dict:
    hits = [a for a in ats if a is not None]
    return {"order_id_detected_at": at_id, "n_runs": len(ats), "n_triggered": len(hits),
            "wilson_95": wilson(len(hits), len(ats)),
            "median_time": float(np.median(hits)) if hits else None,
            "min_time": min(hits) if hits else None, "max_time": max(hits) if hits else None,
            "detected_at": ats}


def hypothesis(ref: dict, cur: dict, ids: list[int], names: list[str], runs: int, seed0: int,
               methods: set[str]) -> dict:
    k = len(names)
    result = {"per_criterion": {}, "global": {}}
    seeds = [seed0 + r for r in range(runs)]
    # 1. Un test par critère, au seuil α/K.
    per_run_any = [False] * runs
    for name in names:
        pairs = [(ref[q]["criteria"][name], cur[q]["criteria"][name]) for q in ids
                 if ref[q]["criteria"][name] is not None and cur[q]["criteria"][name] is not None]
        x = np.array([p[0] for p in pairs], dtype=float)
        y = np.array([p[1] for p in pairs], dtype=float)
        at_id = run_scalar(x, y, ALPHA / k, seed0, perm=False)
        ats = [run_scalar(x, y, ALPHA / k, s, perm=True) for s in seeds]
        for r, a in enumerate(ats):
            per_run_any[r] |= a is not None
        result["per_criterion"][name] = {"n_pairs": len(pairs),
                                         "mean_ref": float(x.mean()), "mean_cur": float(y.mean()),
                                         "delta": float(y.mean() - x.mean()), **summarize(at_id, ats)}
        print(f"    {name[:50]:50} n={len(pairs):4} Δ={y.mean() - x.mean():+.3f} "
              f"ordre id: {at_id} ; permutations : {sum(a is not None for a in ats)}/{runs}", flush=True)
    result["any_criterion_runs"] = {"n_runs": runs, "n_with_any": sum(per_run_any),
                                    "wilson_95": wilson(sum(per_run_any), runs)}
    # 2. Tests globaux, alignés sur toutes les questions (N/A -> 0.5).
    X = np.array([[FILL if ref[q]["criteria"][n] is None else ref[q]["criteria"][n] for n in names]
                  for q in ids], dtype=float)
    Y = np.array([[FILL if cur[q]["criteria"][n] is None else cur[q]["criteria"][n] for n in names]
                  for q in ids], dtype=float)
    if "score" in methods:
        xs = np.array([ref[q]["score"] for q in ids], dtype=float)
        ys = np.array([cur[q]["score"] for q in ids], dtype=float)
        result["global"]["score"] = summarize(run_scalar(xs, ys, ALPHA, seed0, False),
                                              [run_scalar(xs, ys, ALPHA, s, True) for s in seeds])
    if "phi_multi" in methods:
        result["global"]["phi_multi"] = summarize(run_multi(X, Y, seed0, False),
                                                  [run_multi(X, Y, s, True) for s in seeds])
    for rule in ("average", "balanced"):
        if f"fusion_{rule}" in methods:
            result["global"][f"fusion_{rule}"] = summarize(
                run_merged(X, Y, names, rule, seed0, False),
                [run_merged(X, Y, names, rule, s, True) for s in seeds])
    for method, s in result["global"].items():
        print(f"    {method:18} ordre id: {s['order_id_detected_at']} ; permutations : "
              f"{s['n_triggered']}/{s['n_runs']} ; médiane {s['median_time']}", flush=True)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores-dir", type=Path, required=True)
    p.add_argument("--h1", default="B")
    p.add_argument("--ref", default="A", help="la référence (défaut A)")
    p.add_argument("--h0", default="A_bis", help="la copie de contrôle de la référence (défaut A_bis)")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--methods", nargs="+",
                   default=["score", "phi_multi", "fusion_average", "fusion_balanced"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    official = (PROJECT_ROOT / "outputs" / "results").resolve()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"{out} existe déjà")
    if out == official or official in out.parents:
        raise SystemExit("Refus d'écrire dans outputs/results/")
    ref, h0 = args.ref, args.h0
    if len({ref, h0, args.h1}) != 3:
        raise SystemExit(f"--ref, --h0 et --h1 doivent être trois configs différentes : {ref}, {h0}, {args.h1}")
    rows = {c: load(args.scores_dir, c) for c in (ref, h0, args.h1)}
    ids = sorted(set(rows[ref]) & set(rows[h0]) & set(rows[args.h1]))
    names = list(rows[ref][ids[0]]["criteria"])
    juries = {(tuple(r["judges"]), r["grid"]) for c in rows.values() for r in c.values()}
    if len(juries) != 1:
        raise SystemExit(f"pas le même jury partout : {juries}")
    print(f"{len(ids)} questions alignées, {len(names)} critères, seuil par critère "
          f"log({len(names)}/{ALPHA}) = {math.log(len(names) / ALPHA):.2f}, lots de {AUDIT_BATCH_SIZE}")
    started = time.time()
    doc = {"scores_dir": str(args.scores_dir), "ref": ref, "h0": h0, "h1": args.h1, "runs": args.runs, "seed0": args.seed0,
           "alpha": ALPHA, "k": len(names), "fill": FILL, "n_aligned": len(ids),
           "jury": [list(j[0]) + [j[1]] for j in juries]}
    for label, cur in (("H0", h0), ("H1", args.h1)):
        print(f"\n== {label} : {ref} contre {cur}")
        doc[label] = hypothesis(rows[ref], rows[cur], ids, names, args.runs, args.seed0,
                                set(args.methods))
        doc[label]["cur"] = cur
    doc["duration_s"] = round(time.time() - started, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    h0 = doc["H0"]["any_criterion_runs"]
    print(f"\nH0 : au moins un critère désigné à tort dans {h0['n_with_any']}/{h0['n_runs']} permutations")
    print(f"durée {doc['duration_s']} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
