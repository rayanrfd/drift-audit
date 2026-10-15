"""EXPÉRIENCE (branche exp-criteres, non relue, non testée, à ne pas fusionner telle quelle).

Dérive graduée sans aucun appel API : on mélange dans A_bis une part p des réponses
de l'agent dérivé (B ou C), question par question, puis on teste A contre ce mélange.

    courant(p) = pour chaque question : la note de X si la question est tirée (part p),
                 sinon la note de A_bis

p = 0 donne A contre A_bis (fausses alarmes), p = 1 donne A contre X. Pour une même
graine, les questions remplacées sont emboîtées (celles de p = 0.1 sont parmi celles de
p = 0.2...). Chaque run tire aussi un ordre de présentation des questions.

Deux tests au seuil α : la note moyenne (Φ scalaire, comme le résultat officiel) et
Φ multi sur les K critères (N/A -> 0.5 des deux côtés).

    uv run python experiments/exp_dose.py --scores-dir ../alive-drift/outputs/scores/jury2_sans_glm \\
        --h1 B --runs 20 --out ../pipeline/results/exp_dose/B_sans_glm.json

Lit directement les JSONL d'alive-drift ; n'écrit jamais dans outputs/results/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from drift_audit.audit.phi import Phi, PhiMulti
from drift_audit.audit.sequential import audit_testing
from drift_audit.audit.sequential_multi import audit_multi
from drift_audit.config import ALPHA
from drift_audit.paths import PROJECT_ROOT

FILL = 0.5
DEFAULT_PROPS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]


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


def vector(row: dict, names: list[str]) -> list[float]:
    return [FILL if row["criteria"][n] is None else row["criteria"][n] for n in names]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores-dir", type=Path, required=True)
    p.add_argument("--h1", default="B")
    p.add_argument("--props", type=float, nargs="+", default=DEFAULT_PROPS)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=["score", "phi_multi"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    official = (PROJECT_ROOT / "outputs" / "results").resolve()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"{out} existe déjà")
    if out == official or official in out.parents:
        raise SystemExit("Refus d'écrire dans outputs/results/")

    rows = {c: load(args.scores_dir, c) for c in ("A", "A_bis", args.h1)}
    ids = sorted(set(rows["A"]) & set(rows["A_bis"]) & set(rows[args.h1]))
    juries = {(tuple(r["judges"]), r["grid"]) for c in rows.values() for r in c.values()}
    if len(juries) != 1:
        raise SystemExit(f"pas le même jury partout : {juries}")
    names = list(rows["A"][ids[0]]["criteria"])
    n = len(ids)
    ref_s = np.array([rows["A"][q]["score"] for q in ids], dtype=float)
    bis_s = np.array([rows["A_bis"][q]["score"] for q in ids], dtype=float)
    x_s = np.array([rows[args.h1][q]["score"] for q in ids], dtype=float)
    ref_v = np.array([vector(rows["A"][q], names) for q in ids], dtype=float)
    bis_v = np.array([vector(rows["A_bis"][q], names) for q in ids], dtype=float)
    x_v = np.array([vector(rows[args.h1][q], names) for q in ids], dtype=float)
    print(f"{n} questions, dérive {args.h1}, jury {list(next(iter(juries))[0])}, "
          f"{args.runs} runs par dose, α = {ALPHA}", flush=True)

    started = time.time()
    results = {m: {} for m in args.methods}
    for prop in args.props:
        k = int(round(prop * n))
        found = {m: [] for m in args.methods}
        deltas = []
        for r in range(args.runs):
            seed = args.seed0 + r
            rng = np.random.default_rng(seed)
            mixed = np.zeros(n, dtype=bool)
            mixed[rng.permutation(n)[:k]] = True          # emboîté : même tirage pour toutes les doses
            order = np.random.default_rng(10_000 + seed).permutation(n)
            cur_s = np.where(mixed, x_s, bis_s)
            deltas.append(float(cur_s.mean() - ref_s.mean()))
            if "score" in args.methods:
                torch.manual_seed(seed)
                _, at = audit_testing(ref_s[order].tolist(), cur_s[order].tolist(), Phi(),
                                      alpha=ALPHA, verbose=False)
                found["score"].append(at)
            if "phi_multi" in args.methods:
                cur_v = np.where(mixed[:, None], x_v, bis_v)
                torch.manual_seed(seed)
                _, at = audit_multi(ref_v[order].tolist(), cur_v[order].tolist(),
                                    PhiMulti(len(names)), alpha=ALPHA, verbose=False)
                found["phi_multi"].append(at)
        line = f"p = {prop:4.2f}  Δ moyen {np.mean(deltas):+.3f}"
        for m in args.methods:
            hits = [a for a in found[m] if a is not None]
            results[m][str(prop)] = {"n_runs": args.runs, "n_triggered": len(hits),
                                     "median_time": float(np.median(hits)) if hits else None,
                                     "detected_at": found[m], "mean_delta": float(np.mean(deltas))}
            med = f"{np.median(hits):5.0f}" if hits else "    –"
            line += f"   {m}: {len(hits):2d}/{args.runs} médiane {med}"
        print(line, flush=True)

    doc = {"scores_dir": str(args.scores_dir), "h1": args.h1, "props": args.props,
           "runs": args.runs, "seed0": args.seed0, "alpha": ALPHA, "n": n,
           "jury": list(next(iter(juries))[0]), "results": results,
           "duration_s": round(time.time() - started, 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"durée {doc['duration_s']} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
