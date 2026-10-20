"""Analyse par critère : quels critères ont changé, et les tests globaux comparés.

Suit le pré-enregistrement pipeline/docs/protocol_criteres_gpt54_gpt55.md (morceau 39,
remplace l'expérience non relue exp_criteres de la branche exp-criteres).

Entrée : les scores d'alive-drift (outputs/scores/<run>/<config>.jsonl, une ligne par
réponse avec "criteria" = {critère: valeur ou null}), lus comme fichiers (aucun import entre
dépôts). Aucun appel API. N'écrit jamais dans outputs/results/ ni par-dessus un fichier.

Deux comparaisons : H0 = référence contre sa copie, H1 = référence contre l'autre config.
Pour chacune, un run dans l'ordre des ids puis `--runs` permutations de l'ordre des
questions (graines seed0, seed0+1, ...). Dans un run :

- un test de Richter par critère, au seuil α/K (Bonferroni), sur les questions où le
  critère a une valeur des deux côtés. L'ordre des questions est permuté AVANT de filtrer :
  tous les critères suivent le même ordre de questions dans un même run ;
- quatre tests globaux, tous valides quelle que soit la dépendance entre critères :
    score           Richter sur le score moyen (le test principal du pipeline) ;
    bonferroni      au moins un critère désigné (= max des richesses / K ≥ 1/α) ;
    phi_multi       un φ sur le vecteur des K critères, N/A remplacé par 0.5 des deux côtés ;
    fusion_average  moyenne des K richesses (Bharti), mêmes vecteurs que phi_multi.
  Les fusions product et balanced sont exclues : valides seulement si les flux sont
  indépendants, ce qui n'est pas le cas des critères d'une même réponse.

Les temps de détection sont comptés en QUESTIONS parcourues, pour pouvoir comparer un
test par critère (qui saute les questions sans valeur) aux tests globaux.

    uv run python experiments/criteria_audit.py \\
        --scores-dir ../alive-drift/outputs/scores/hb1000_gpt54_gpt55 \\
        --ref G54 --h0 G54_bis --h1 G55 --runs 150 \\
        --out ../pipeline/results/hb1000_gpt54_gpt55/criteres.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from drift_audit.config import ALPHA
from drift_audit.paths import PROJECT_ROOT

FILL = 0.5          # valeur d'un critère sans valeur (N/A), des deux côtés, pour les tests alignés
Z95 = 1.959963984540054
GLOBAL_METHODS = ("score", "bonferroni", "phi_multi", "fusion_average")
N_BOOT = 1000


# --- Statistiques ---------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Intervalle de Wilson à 95 % d'une proportion k/n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - m), min(1.0, c + m))


def h0_passes(k: int, n: int, alpha: float = ALPHA) -> bool:
    """Critère pré-enregistré : la borne basse de Wilson de k/n est ≤ α."""
    return wilson(k, n)[0] <= alpha


def paired_ci(x: list[float], y: list[float], seed: int = 0, n_boot: int = N_BOOT) -> list[float]:
    """Intervalle bootstrap apparié à 95 % de mean(y) − mean(x)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) == 0:
        return [math.nan, math.nan]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    deltas = (y[idx] - x[idx]).mean(axis=1)
    return [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]


# --- Lecture et alignement ------------------------------------------------------------------

def load_scores(scores_dir: Path, config: str) -> dict[int, dict]:
    """{question (entier): ligne} du fichier <scores_dir>/<config>.jsonl.

    Lève ValueError si une ligne est d'une autre config, si une question apparaît deux fois,
    ou si une ligne n'a pas de "criteria" (dict) ; FileNotFoundError si le fichier manque.
    """
    path = Path(scores_dir) / f"{config}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} : fichier de scores introuvable")
    rows: dict[int, dict] = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            row = json.loads(line)
            if row.get("config") != config:
                raise ValueError(f"{path} ligne {n} : config {row.get('config')!r}, attendu {config!r}")
            qid = int(row["question_id"])
            if qid in rows:
                raise ValueError(f"{path} ligne {n} : question {qid} en double")
            if not isinstance(row.get("criteria"), dict):
                raise ValueError(f"{path} ligne {n} : pas de critères")
            rows[qid] = row
    return rows


def align(rows_by_config: dict[str, dict[int, dict]]) -> tuple[list[int], list[str]]:
    """(questions présentes partout, triées ; noms des critères).

    Lève ValueError si les configs n'ont pas été notées par le même jury (mêmes juges,
    même grille) ou n'ont pas les mêmes critères, ou s'il n'y a aucune question commune.
    """
    juries = {(tuple(r["judges"]), r["grid"]) for rows in rows_by_config.values() for r in rows.values()}
    if len(juries) != 1:
        raise ValueError(f"les scores ne viennent pas du même jury : {sorted(juries)}")
    ids = sorted(set.intersection(*(set(rows) for rows in rows_by_config.values())))
    if not ids:
        raise ValueError("aucune question commune aux configs")
    names = list(next(iter(rows_by_config.values()))[ids[0]]["criteria"])
    for rows in rows_by_config.values():
        for q in ids:
            if list(rows[q]["criteria"]) != names:
                raise ValueError(f"question {q} : critères différents de {names}")
    return ids, names


def criterion_pairs(ref: dict[int, dict], cur: dict[int, dict], order: list[int],
                    name: str) -> tuple[list[float], list[float], list[int]]:
    """(valeurs de la référence, valeurs de l'autre config, positions dans `order`).

    Seules les questions où le critère a une valeur des deux côtés sont gardées, dans
    l'ordre de `order`. La position (0, 1, 2...) sert à compter le temps en questions.
    """
    x, y, positions = [], [], []
    for position, q in enumerate(order):
        a, b = ref[q]["criteria"][name], cur[q]["criteria"][name]
        if a is not None and b is not None:
            x.append(float(a))
            y.append(float(b))
            positions.append(position)
    return x, y, positions


def filled_matrix(rows: dict[int, dict], order: list[int], names: list[str]) -> list[list[float]]:
    """Une ligne par question (dans `order`), un critère par colonne, N/A -> FILL."""
    return [[FILL if rows[q]["criteria"][n] is None else float(rows[q]["criteria"][n]) for n in names]
            for q in order]


def question_time(detected_at: int | None, positions: list[int]) -> int | None:
    """Détection après `detected_at` paires d'un critère -> nombre de questions parcourues."""
    if detected_at is None:
        return None
    return positions[detected_at - 1] + 1


def permuted(ids: list[int], seed: int) -> list[int]:
    return [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))]


# --- Les tests de Richter (torch importé seulement ici) -------------------------------------

class TorchRunners:
    """Les vrais tests. Chaque méthode renvoie l'indice de détection (en échantillons) ou None."""

    def criterion(self, x, y, alpha, seed):
        import torch
        from drift_audit.audit.phi import Phi
        from drift_audit.audit.sequential import audit_testing
        torch.manual_seed(seed)
        return audit_testing(x, y, Phi(), alpha=alpha, verbose=False)[1]

    def score(self, x, y, alpha, seed):
        return self.criterion(x, y, alpha, seed)

    def phi_multi(self, X, Y, alpha, seed):
        import torch
        from drift_audit.audit.phi import PhiMulti
        from drift_audit.audit.sequential_multi import audit_multi
        torch.manual_seed(seed)
        return audit_multi(X, Y, PhiMulti(len(X[0])), alpha=alpha, verbose=False)[1]

    def fusion_average(self, X, Y, alpha, seed):
        import torch
        from drift_audit.audit.merge import MERGE_RULES
        from drift_audit.audit.sequential_multi import audit_merged
        torch.manual_seed(seed)
        k = len(X[0])
        sx = {f"c{j}": [[row[j]] for row in X] for j in range(k)}
        sy = {f"c{j}": [[row[j]] for row in Y] for j in range(k)}
        return audit_merged(sx, sy, merge_fn=MERGE_RULES["average"], alpha=alpha, verbose=False)[1]


# --- Un run, une hypothèse, l'analyse --------------------------------------------------------

def one_run(ref: dict[int, dict], cur: dict[int, dict], order: list[int], names: list[str],
            seed: int, runners, alpha: float = ALPHA,
            methods: tuple[str, ...] = GLOBAL_METHODS) -> dict:
    """Tous les tests sur un ordre de questions. Temps en questions parcourues (None = rien)."""
    k = len(names)
    per_criterion = {}
    for name in names:
        x, y, positions = criterion_pairs(ref, cur, order, name)
        at = runners.criterion(x, y, alpha / k, seed)
        per_criterion[name] = question_time(at, positions)
    found = [t for t in per_criterion.values() if t is not None]
    glob = {}
    if "score" in methods:
        # score null (tous les critères N/A) : question sautée, comme pour un critère
        kept = [(p, q) for p, q in enumerate(order)
                if ref[q]["score"] is not None and cur[q]["score"] is not None]
        at = runners.score([ref[q]["score"] for _, q in kept], [cur[q]["score"] for _, q in kept],
                           alpha, seed)
        glob["score"] = question_time(at, [p for p, _ in kept])
    if "bonferroni" in methods:
        glob["bonferroni"] = min(found) if found else None
    if "phi_multi" in methods or "fusion_average" in methods:
        X, Y = filled_matrix(ref, order, names), filled_matrix(cur, order, names)
        if "phi_multi" in methods:
            glob["phi_multi"] = runners.phi_multi(X, Y, alpha, seed)
        if "fusion_average" in methods:
            glob["fusion_average"] = runners.fusion_average(X, Y, alpha, seed)
    return {"per_criterion": per_criterion, "global": glob}


def summarize_times(id_order: int | None, times: list[int | None], alpha: float = ALPHA) -> dict:
    hits = [t for t in times if t is not None]
    low, high = wilson(len(hits), len(times))
    return {"id_order_detected_at": id_order, "n_runs": len(times), "n_triggered": len(hits),
            "wilson_95": [low, high], "h0_criterion_passes": h0_passes(len(hits), len(times), alpha),
            "median_time": float(np.median(hits)) if hits else None,
            "min_time": min(hits) if hits else None, "max_time": max(hits) if hits else None,
            "detected_at": times}


def hypothesis(ref: dict[int, dict], cur: dict[int, dict], ids: list[int], names: list[str],
               runs: int, seed0: int, runners, alpha: float = ALPHA,
               methods: tuple[str, ...] = GLOBAL_METHODS, progress=None) -> dict:
    """Run dans l'ordre des ids, puis `runs` permutations ; résumé par critère et par méthode."""
    first = one_run(ref, cur, ids, names, seed0, runners, alpha, methods)
    perms = []
    for r in range(runs):
        perms.append(one_run(ref, cur, permuted(ids, seed0 + r), names, seed0 + r, runners, alpha, methods))
        if progress:
            progress(r + 1, runs)
    out = {"per_criterion": {}, "global": {}}
    for name in names:
        x, y, _ = criterion_pairs(ref, cur, ids, name)
        times = [p["per_criterion"][name] for p in perms]
        out["per_criterion"][name] = {
            "n_pairs": len(x), "mean_ref": float(np.mean(x)) if x else None,
            "mean_cur": float(np.mean(y)) if y else None,
            "delta": float(np.mean(y) - np.mean(x)) if x else None, "delta_ci95": paired_ci(x, y),
            "changed": first["per_criterion"][name] is not None,
            **summarize_times(first["per_criterion"][name], times, alpha)}
    for method in methods:
        out["global"][method] = summarize_times(first["global"][method],
                                                [p["global"][method] for p in perms], alpha)
    any_wrong = sum(1 for p in perms if any(t is not None for t in p["per_criterion"].values()))
    out["any_criterion"] = {"n_runs": runs, "n_with_any": any_wrong,
                            "wilson_95": list(wilson(any_wrong, runs)),
                            "h0_criterion_passes": h0_passes(any_wrong, runs, alpha)}
    return out


def analyse(scores_dir: Path, ref: str, h0: str, h1: str, runs: int, seed0: int,
            runners=None, alpha: float = ALPHA, progress=None) -> dict:
    if len({ref, h0, h1}) != 3:
        raise ValueError(f"--ref, --h0 et --h1 doivent être trois configs différentes : {ref}, {h0}, {h1}")
    runners = runners or TorchRunners()
    rows = {c: load_scores(scores_dir, c) for c in (ref, h0, h1)}
    ids, names = align(rows)
    doc = {"protocol": "pipeline/docs/protocol_criteres_gpt54_gpt55.md", "scores_dir": str(scores_dir),
           "ref": ref, "h0": h0, "h1": h1, "runs": runs, "seed0": seed0, "alpha": alpha,
           "k": len(names), "alpha_per_criterion": alpha / len(names), "fill": FILL,
           "n_aligned": len(ids), "criteria": names, "methods": list(GLOBAL_METHODS),
           "time_unit": "questions parcourues"}
    for label, cur in (("H0", h0), ("H1", h1)):
        doc[label] = {"cur": cur, **hypothesis(rows[ref], rows[cur], ids, names, runs, seed0,
                                               runners, alpha, progress=progress)}
    return doc


def check_out_path(out: Path) -> Path:
    """Refuse un fichier existant et tout chemin dans outputs/results/ (résultats officiels)."""
    out = Path(out).resolve()
    official = (PROJECT_ROOT / "outputs" / "results").resolve()
    if out.exists():
        raise ValueError(f"{out} existe déjà : on n'écrit jamais par-dessus un résultat")
    if out == official or official in out.parents:
        raise ValueError("refus d'écrire dans outputs/results/")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Analyse par critère (pré-enregistrée). Aucun appel API.")
    p.add_argument("--scores-dir", type=Path, required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--h0", required=True)
    p.add_argument("--h1", required=True)
    p.add_argument("--runs", type=int, default=150)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        out = check_out_path(args.out)
        started = time.time()
        doc = analyse(args.scores_dir, args.ref, args.h0, args.h1, args.runs, args.seed0,
                      progress=lambda i, n: print(f"  permutation {i}/{n}", flush=True) if i % 10 == 0 else None)
    except (ValueError, OSError) as err:
        print(f"REFUS : {err}")
        return 2
    doc["duration_s"] = round(time.time() - started, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for label in ("H0", "H1"):
        h = doc[label]
        print(f"\n== {label} : {doc['ref']} contre {h['cur']}")
        for name, c in h["per_criterion"].items():
            print(f"  {name[:55]:55} Δ={c['delta']:+.3f}  ordre des ids : "
                  f"{'CHANGÉ' if c['changed'] else '-':6}  permutations : {c['n_triggered']}/{c['n_runs']}")
        for method, g in h["global"].items():
            print(f"  {method:16} déclenchements {g['n_triggered']}/{g['n_runs']}  médiane {g['median_time']}")
    a = doc["H0"]["any_criterion"]
    print(f"\nH0 : au moins un critère désigné à tort dans {a['n_with_any']}/{a['n_runs']} permutations "
          f"(critère {'respecté' if a['h0_criterion_passes'] else 'NON respecté'})")
    print(f"durée {doc['duration_s']} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
