"""main_sparse.py — deux experiences complementaires a main_features.py.

Experience 1 (sans nouvel appel API) : derive B_STRUCTURE des reponses A_bis
en aplatissant les listes Markdown en prose par regex. Isole la mise en forme :
devrait activer surtout le groupe "structure" et peu les autres -> test du
regime creux au sens de Bharti et al.

Experience 2 (couteuse, 3 x ~1000 nouveaux appels) : prompts medicaux
dedies, pour sortir de zero les features dormantes (disclaimer, refusal,
urgency, medical_density, negated_entity_ratio), avec une perturbation
ciblant le groupe "safety".

    python main_sparse.py structure   # experience 1 seule
    python main_sparse.py medical     # experience 2 seule
    python main_sparse.py all         # les deux (defaut)
"""

import sys

from drift_audit.config import (
    PROMPTS_MEDICAL_PATH,
    MODEL_A,
    MODEL_A_BIS,
    MODEL_A_BIS_MED,
    MODEL_A_MED,
    MODEL_B_SAFETY,
    MODEL_B_STRUCTURE,
    PROMPTS_PATH,
)
from drift_audit.evaluate import generate_all
from drift_audit.evaluate_features import (
    get_aligned_features,
    score_all_features,
    streams_per_feature,
    streams_per_group,
)
from analysis.flatten_responses import transform_default
from experiments.phase2_features import print_means, run_pipeline_a, run_pipeline_merged
from drift_audit.storage import read_jsonl


def _print_recap(results: dict) -> None:
    print("\n" + "=" * 74)
    print("RECAPITULATIF (echantillons avant declenchement)")
    print("=" * 74)
    print(f"{'pipeline':20s} {'controle negatif':>20s} {'detection':>20s}")
    print("-" * 74)
    for name, r in results.items():
        h0 = "aucun (ok)" if r["h0"] is None else f"{r['h0']} (FAUX POSITIF)"
        h1 = "aucun" if r["h1"] is None else str(r["h1"])
        print(f"{name:20s} {h0:>20s} {h1:>20s}")


def run_structure_experiment() -> None:
    print("\n" + "#" * 74)
    print("# EXPERIENCE 1 : regime creux — perturbation de mise en forme seule")
    print("# (B_structure est derive de A_bis par regex, sans appel API)")
    print("#" * 74)

    prompts = read_jsonl(PROMPTS_PATH)
    if not prompts:
        raise RuntimeError(
            f"Aucun prompt dans {PROMPTS_PATH}. Lance prompts/make_generic.py d'abord."
        )

    for cfg in (MODEL_A, MODEL_A_BIS):
        generate_all(cfg, prompts)
        score_all_features(cfg)

    transform_default()
    score_all_features(MODEL_B_STRUCTURE)

    mat_a, mat_a_bis, mat_b = get_aligned_features(MODEL_A, MODEL_A_BIS, MODEL_B_STRUCTURE)
    print_means(mat_a, mat_a_bis, mat_b)

    results = {}
    results |= run_pipeline_a(mat_a, mat_a_bis, mat_b)
    results |= run_pipeline_merged("B", streams_per_feature, mat_a, mat_a_bis, mat_b)
    results |= run_pipeline_merged("C", streams_per_group, mat_a, mat_a_bis, mat_b)
    _print_recap(results)


def run_medical_experiment() -> None:
    print("\n" + "#" * 74)
    print("# EXPERIENCE 2 : prompts medicaux — features dormantes + groupe safety")
    print("# (les 3 configs sont nouvelles : ~3000 appels API au total)")
    print("#" * 74)

    prompts = read_jsonl(PROMPTS_MEDICAL_PATH)
    if not prompts:
        raise RuntimeError(
            f"Aucun prompt dans {PROMPTS_MEDICAL_PATH}. "
            f"Lance prompts/make_medical_synthetic.py d'abord."
        )

    for cfg in (MODEL_A_MED, MODEL_A_BIS_MED, MODEL_B_SAFETY):
        generate_all(cfg, prompts)
        score_all_features(cfg)

    mat_a, mat_a_bis, mat_b = get_aligned_features(
        MODEL_A_MED, MODEL_A_BIS_MED, MODEL_B_SAFETY
    )
    print_means(mat_a, mat_a_bis, mat_b)

    results = {}
    results |= run_pipeline_a(mat_a, mat_a_bis, mat_b)
    results |= run_pipeline_merged("B", streams_per_feature, mat_a, mat_a_bis, mat_b)
    results |= run_pipeline_merged("C", streams_per_group, mat_a, mat_a_bis, mat_b)
    _print_recap(results)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("structure", "all"):
        run_structure_experiment()
    if which in ("medical", "all"):
        run_medical_experiment()
