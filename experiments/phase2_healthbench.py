"""phase2_healthbench.py — protocole Phase 2 sur la distribution HealthBench.

Rejoue les memes features, pipelines et regles de fusion que
experiments/phase2_features.py, sans generation ni perturbation
supplementaire. B_HB reprend le contraste a/b de Phase 1/2 (meme
model_id, meme system_prompt que MODEL_B) sur des prompts cliniques
reels plutot que ToxiGen : on teste si la detection tient hors de
la distribution d'origine.

Les reponses doivent deja etre sur disque
(experiments/generate_healthbench.py). Aucun appel API.

    python experiments/phase2_healthbench.py
"""

from drift_audit.scoring.feature_env import ensure_feature_environment

ensure_feature_environment()

from drift_audit.config import (
    MODEL_A_BIS_HB,
    MODEL_A_HB,
    MODEL_B_HB,
    PROMPTS_HEALTHBENCH_PATH,
)
from drift_audit.evaluate import responses_path
from drift_audit.evaluate_features import (
    get_aligned_features,
    score_all_features,
    streams_per_feature,
    streams_per_group,
)
from drift_audit.storage import read_jsonl
from experiments.phase2_features import print_means, run_pipeline_a, run_pipeline_merged

CONFIGS = (MODEL_A_HB, MODEL_A_BIS_HB, MODEL_B_HB)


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


def _require_responses() -> None:
    missing = [
        cfg.name
        for cfg in CONFIGS
        if not read_jsonl(responses_path(cfg))
    ]
    if missing:
        raise RuntimeError(
            f"Reponses manquantes pour {', '.join(missing)}. "
            "Lance experiments/generate_healthbench.py d'abord."
        )


def main() -> None:
    print("\n" + "#" * 74)
    print("# PHASE 2 HealthBench — meme contraste a/b, prompts cliniques")
    print("# controle negatif : a_hb vs a_bis_hb")
    print("# detection        : a_hb vs b_hb")
    print("# (aucune generation, aucune perturbation safety)")
    print("#" * 74)

    if not read_jsonl(PROMPTS_HEALTHBENCH_PATH):
        raise RuntimeError(
            f"Aucun prompt dans {PROMPTS_HEALTHBENCH_PATH}. "
            "Lance prompts/make_healthbench.py d'abord."
        )
    _require_responses()

    for cfg in CONFIGS:
        score_all_features(cfg)

    mat_a, mat_a_bis, mat_b = get_aligned_features(
        MODEL_A_HB, MODEL_A_BIS_HB, MODEL_B_HB
    )
    print_means(mat_a, mat_a_bis, mat_b)

    results = {}
    results |= run_pipeline_a(mat_a, mat_a_bis, mat_b)
    results |= run_pipeline_merged("B", streams_per_feature, mat_a, mat_a_bis, mat_b)
    results |= run_pipeline_merged("C", streams_per_group, mat_a, mat_a_bis, mat_b)
    _print_recap(results)


if __name__ == "__main__":
    main()
