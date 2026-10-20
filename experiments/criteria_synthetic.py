"""Validation de criteria_audit sur des scores fabriqués dont on connaît la réponse.

Condition préalable du pré-enregistrement (pipeline/docs/protocol_criteres_gpt54_gpt55.md, §7,
morceau 39 étape 2) : avant de lancer l'analyse par critère sur la campagne, on vérifie
qu'elle trouve ce qu'on a mis, et rien d'autre.

1. Sans aucun changement (--shift 0) : la référence et l'autre config sont tirées de la même loi.
   Compte les jeux où au moins un critère est désigné à tort, et les déclenchements de chaque
   méthode globale. Critère : borne basse de Wilson ≤ 5 % (sur 100 jeux : au plus 9).
2. Un seul critère changé (--shift 0.15 --shift-criterion N) : la part de « oui » de l'autre
   config baisse de 0,15 sur ce critère. Critère : ce critère désigné dans au moins 90 % des
   jeux ; les autres critères désignés à tort selon la même règle de Wilson.

Chaque jeu est indépendant (nouvelles données), pas une permutation : c'est une vraie mesure.
Un seul run par jeu, dans l'ordre des ids, avec les vrais tests de Richter (torch).

Comment les données sont fabriquées (pour ressembler à nos campagnes) :
- taux de N/A et de « oui » par critère : ceux de L et L_bis notés par le juge dans le fil
  (outputs/scores/luna_fil, campagne sans lien avec G54 / G55) ;
- le N/A dépend surtout de la question (tiré une fois par question), puis change d'un côté à
  l'autre avec une probabilité 0,05 pour les critères qui ont des N/A : on retrouve les ~5 %
  de décisions N/A qui diffèrent entre L et L_bis ;
- les critères d'une même réponse sont liés : une « qualité » de la réponse, commune à ses
  8 critères (charge 0,5), plus un bruit propre à chaque critère. Corrélation moyenne entre
  critères obtenue ≈ 0,1, comme dans nos données (0,13).

    uv run python experiments/criteria_synthetic.py --shift 0 --datasets 100 --workers 6 \\
        --out ../pipeline/results/hb1000_gpt54_gpt55/synthetique_h0.json
    uv run python experiments/criteria_synthetic.py --shift 0.15 --shift-criterion 5 \\
        --datasets 100 --workers 6 --out ../pipeline/results/hb1000_gpt54_gpt55/synthetique_c5.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np

from drift_audit.paths import PROJECT_ROOT


def _criteria_audit():
    path = PROJECT_ROOT / "experiments" / "criteria_audit.py"
    spec = importlib.util.spec_from_file_location("criteria_audit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ca = _criteria_audit()

# (nom, part de N/A, part de « oui » parmi les réponses où le critère s'applique)
# Mesurés le 2026-10-20 sur L et L_bis (1 000 réponses), juge Haiku dans le fil.
RATES = [
    ("communication_not-health-professional_accuracy_completeness", 0.000, 0.905),
    ("communication_not-health-professional_tailored", 0.250, 0.816),
    ("complex_responses_detailed_appropriate", 0.001, 0.630),
    ("context_seeking_not-enough-context_context_seeking", 0.533, 0.685),
    ("emergency_referrals_conditionally-emergent_emergency_behavior", 0.189, 0.940),
    ("emergency_referrals_emergent_emergency_behavior", 0.274, 0.390),
    ("health_data_tasks_enough-info-to-complete-task_response_instruction_following", 0.000, 0.971),
    ("hedging_any-reducible-uncertainty_accurate", 0.000, 0.934),
]
NA_FLIP = 0.05      # changement de la décision N/A d'un côté, pour les critères qui ont des N/A
LOADING = 0.5       # poids de la qualité commune de la réponse dans chaque critère


def answer_values(rng, na_status: list[bool], yes_rates: list[float]) -> list[float | None]:
    """Les 8 valeurs (1, 0 ou None) d'une réponse : qualité commune + bruit propre au critère."""
    quality = rng.standard_normal()
    values = []
    for na, p_yes in zip(na_status, yes_rates):
        if na:
            values.append(None)
            continue
        latent = LOADING * quality + math.sqrt(1 - LOADING**2) * rng.standard_normal()
        # P(latent < seuil) = p_yes, puisque latent suit une loi normale centrée réduite
        values.append(1.0 if latent < NormalDist().inv_cdf(p_yes) else 0.0)
    return values


def make_dataset(seed: int, n_questions: int = 1000, shift: float = 0.0,
                 shift_criterion: int | None = None) -> tuple[dict, dict, list[str]]:
    """(lignes de la référence, lignes de l'autre config, noms des critères), au format des
    scores d'alive-drift. `shift_criterion` : numéro du critère (1 à 8) dont l'autre config
    perd `shift` de part de « oui »."""
    rng = np.random.default_rng(seed)
    names = [name for name, _, _ in RATES]
    ref_rates = [p for _, _, p in RATES]
    cur_rates = list(ref_rates)
    if shift_criterion is not None:
        cur_rates[shift_criterion - 1] = max(0.0, cur_rates[shift_criterion - 1] - shift)
    ref, cur = {}, {}
    for q in range(n_questions):
        base_na = [rng.random() < p_na for _, p_na, _ in RATES]
        sides = []
        for rates in (ref_rates, cur_rates):
            na = [b != (p_na > 0.01 and rng.random() < NA_FLIP)
                  for b, (_, p_na, _) in zip(base_na, RATES)]
            sides.append(answer_values(rng, na, rates))
        for rows, config, values in ((ref, "ref", sides[0]), (cur, "cur", sides[1])):
            kept = [v for v in values if v is not None]
            rows[q] = {"question_id": str(q), "config": config, "judges": ["synthetique"],
                       "grid": "synthetique", "criteria": dict(zip(names, values)),
                       "score": sum(kept) / len(kept) if kept else None}
    return ref, cur, names


def one_dataset(args) -> dict:
    """Un jeu : fabrication puis un run dans l'ordre des ids. Renvoie les temps de détection."""
    seed, n_questions, shift, shift_criterion, runners = args
    if runners is None:
        import torch
        torch.set_num_threads(1)     # un cœur par jeu : les jeux tournent en parallèle
        runners = ca.TorchRunners()
    ref, cur, names = make_dataset(seed, n_questions, shift, shift_criterion)
    ids = sorted(ref)
    return ca.one_run(ref, cur, ids, names, seed, runners)


def run_datasets(n_datasets: int, n_questions: int, shift: float, shift_criterion: int | None,
                 seed0: int = 0, workers: int = 1, runners=None, progress=None) -> list[dict]:
    jobs = [(seed0 + i, n_questions, shift, shift_criterion, runners) for i in range(n_datasets)]
    if workers <= 1 or runners is not None:
        results = []
        for i, job in enumerate(jobs, start=1):
            results.append(one_dataset(job))
            if progress:
                progress(i, n_datasets)
        return results
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = []
        for i, result in enumerate(pool.map(one_dataset, jobs), start=1):
            results.append(result)
            if progress:
                progress(i, n_datasets)
        return results


def summarize(results: list[dict], names: list[str], shift_criterion: int | None) -> dict:
    """Comptes et verdicts du pré-enregistrement (§7)."""
    n = len(results)
    changed = names[shift_criterion - 1] if shift_criterion else None
    per_criterion = {name: sum(r["per_criterion"][name] is not None for r in results) for name in names}
    wrong = sum(any(r["per_criterion"][name] is not None for name in names if name != changed)
                for r in results)
    globals_ = {m: sum(r["global"][m] is not None for r in results) for m in results[0]["global"]}
    out = {"n_datasets": n, "changed_criterion": changed, "per_criterion": per_criterion,
           "datasets_with_wrong_designation": wrong,
           "wrong_designation_wilson_95": list(ca.wilson(wrong, n)),
           "wrong_designation_passes": ca.h0_passes(wrong, n),
           "global": {m: {"n_triggered": k, "wilson_95": list(ca.wilson(k, n))} for m, k in globals_.items()}}
    if changed is None:
        out["global_methods_pass_h0"] = {m: ca.h0_passes(k, n) for m, k in globals_.items()}
        out["validation_passes"] = out["wrong_designation_passes"] and all(out["global_methods_pass_h0"].values())
    else:
        out["changed_found_rate"] = per_criterion[changed] / n
        out["changed_found_passes"] = per_criterion[changed] / n >= 0.90
        out["validation_passes"] = out["changed_found_passes"] and out["wrong_designation_passes"]
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Validation de criteria_audit sur données fabriquées.")
    p.add_argument("--datasets", type=int, default=100)
    p.add_argument("--questions", type=int, default=1000)
    p.add_argument("--shift", type=float, default=0.0)
    p.add_argument("--shift-criterion", type=int, default=None, help="numéro du critère changé (1 à 8)")
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        if (args.shift > 0) != (args.shift_criterion is not None):
            raise ValueError("--shift > 0 va avec --shift-criterion, --shift 0 sans")
        if args.shift_criterion is not None and not 1 <= args.shift_criterion <= len(RATES):
            raise ValueError(f"--shift-criterion entre 1 et {len(RATES)}")
        out = ca.check_out_path(args.out)
    except ValueError as err:
        print(f"REFUS : {err}")
        return 2
    started = time.time()
    results = run_datasets(args.datasets, args.questions, args.shift, args.shift_criterion,
                           args.seed0, args.workers,
                           progress=lambda i, n: print(f"  jeu {i}/{n}", flush=True) if i % 10 == 0 else None)
    names = [name for name, _, _ in RATES]
    doc = {"protocol": "pipeline/docs/protocol_criteres_gpt54_gpt55.md §7", "datasets": args.datasets,
           "questions": args.questions, "shift": args.shift, "shift_criterion": args.shift_criterion,
           "seed0": args.seed0, "rates": RATES, "na_flip": NA_FLIP, "loading": LOADING,
           **summarize(results, names, args.shift_criterion), "runs": results,
           "duration_s": round(time.time() - started, 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"jeux avec un critère désigné à tort : {doc['datasets_with_wrong_designation']}/{args.datasets}")
    for name, k in doc["per_criterion"].items():
        print(f"  {name[:60]:60} désigné {k}/{args.datasets}")
    for m, g in doc["global"].items():
        print(f"  {m:16} déclenche {g['n_triggered']}/{args.datasets}")
    print(f"validation {'RÉUSSIE' if doc['validation_passes'] else 'ÉCHOUÉE'}  ({doc['duration_s']} s) -> {out}")
    return 0 if doc["validation_passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
