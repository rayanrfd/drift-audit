"""test9_repeat.py — reprise du Test 9 selon les criteres pre-enregistres
dans protocol_phase2.md : batch_size=5, 50 repetitions, statistique =
mediane + IQR.

Zero appel API : reutilise les features deja calculees en Test 6
(outputs/scores_features/{a,a_bis,b}.jsonl). Chaque repetition reordonne
les 1000 paires (meme methode que le Test 1 : reechantillonnage sans
regeneration).

Resumable : ecrit une ligne JSON par repetition, au fur et a mesure.
Si interrompu, relance simplement -- les repetitions deja faites sont
sautees.

    python test9_repeat.py
"""

import json
import random
from pathlib import Path

from drift_audit.audit.sequential_multi import audit_merged, audit_multi
from drift_audit.config import MODEL_A, MODEL_A_BIS, MODEL_B, RESULTS_DIR
from drift_audit.evaluate_features import get_aligned_features, streams_per_feature, streams_per_group
from drift_audit.scoring.features import FEATURE_DIM
from drift_audit.audit.merge import MERGE_RULES
from drift_audit.audit.phi import PhiMulti

N_REPS = 50
BATCH_SIZE = 5
OUT_PATH = RESULTS_DIR / "test9_results.jsonl"


def _reorder(matrix, order):
    return [matrix[i] for i in order]


def run_one_rep(seed: int, mat_a, mat_a_bis, mat_b) -> dict:
    rng = random.Random(seed)
    order = list(range(len(mat_a)))
    rng.shuffle(order)

    a = _reorder(mat_a, order)
    a_bis = _reorder(mat_a_bis, order)
    b = _reorder(mat_b, order)

    results = {"seed": seed}

    _, at_h0 = audit_multi(a, a_bis, PhiMulti(FEATURE_DIM), batch_size=BATCH_SIZE, verbose=False)
    _, at_h1 = audit_multi(a, b, PhiMulti(FEATURE_DIM), batch_size=BATCH_SIZE, verbose=False)
    results["A"] = {"h0": at_h0, "h1": at_h1}

    for label, split_fn in (("B", streams_per_feature), ("C", streams_per_group)):
        streams_a = split_fn(a)
        streams_a_bis = split_fn(a_bis)
        streams_b = split_fn(b)
        for rule_name, rule_fn in MERGE_RULES.items():
            _, at_h0, _ = audit_merged(streams_a, streams_a_bis, merge_fn=rule_fn,
                                        batch_size=BATCH_SIZE, verbose=False)
            _, at_h1, _ = audit_merged(streams_a, streams_b, merge_fn=rule_fn,
                                        batch_size=BATCH_SIZE, verbose=False)
            results[f"{label}-{rule_name}"] = {"h0": at_h0, "h1": at_h1}

    return results


def main() -> None:
    mat_a, mat_a_bis, mat_b = get_aligned_features(MODEL_A, MODEL_A_BIS, MODEL_B)

    done_seeds = set()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists():
        for line in OUT_PATH.read_text().splitlines():
            if line.strip():
                done_seeds.add(json.loads(line)["seed"])
        print(f"{len(done_seeds)} repetitions deja faites, reprise...")

    with open(OUT_PATH, "a") as f:
        for seed in range(N_REPS):
            if seed in done_seeds:
                continue
            print(f"repetition {seed + 1}/{N_REPS}...")
            result = run_one_rep(seed, mat_a, mat_a_bis, mat_b)
            f.write(json.dumps(result) + "\n")
            f.flush()

    print(f"\ntermine. resultats dans {OUT_PATH}")


if __name__ == "__main__":
    main()
