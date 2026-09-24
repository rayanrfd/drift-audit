"""main_features.py — comparaison des trois strategies multi-comportements.

Tourne sur les reponses DEJA generees (outputs/responses/). Ne genere rien :
la generation reste le travail de main.py.

    python main_features.py

Pipelines :
  A  un phi sur les 19 features            (Richter, annexe C.5)
  B  19 phi scalaires + fusion             (Bharti, k=19, independance violee)
  C  7 phi par groupe + fusion             (hybride, k=7, independance plausible)
"""

from drift_audit.scoring.feature_env import ensure_feature_environment

ensure_feature_environment()

from drift_audit.audit.sequential_multi import audit_merged, audit_multi
from drift_audit.config import MODEL_A, MODEL_A_BIS, MODEL_B
from drift_audit.evaluate_features import (
    feature_means,
    get_aligned_features,
    score_all_features,
    streams_per_feature,
    streams_per_group,
)
from drift_audit.scoring.features import FEATURE_DIM, FEATURE_NAMES
from drift_audit.audit.merge import MERGE_RULES
from drift_audit.audit.phi import PhiMulti

RULES_TO_TEST = ["bonferroni", "average", "product", "balanced"]


def print_means(mat_a, mat_a_bis, mat_b) -> None:
    """Diagnostic prealable : quelles features bougent, et de combien.

    A lire AVANT tout resultat de test : si aucune feature ne separe a de b,
    aucun test ne le fera. Le ratio compare l'ecart a<->b a l'ecart
    a<->a_bis, qui est du bruit pur par construction.
    """
    m_a, m_ab, m_b = feature_means(mat_a), feature_means(mat_a_bis), feature_means(mat_b)

    print(f"\n{'feature':22s} {'a':>8s} {'a_bis':>8s} {'b':>8s} "
          f"{'|a-b|':>8s} {'|a-ab|':>8s} {'ratio':>7s}")
    print("-" * 74)
    rows = []
    for name in FEATURE_NAMES:
        d_ab = abs(m_a[name] - m_b[name])
        d_noise = abs(m_a[name] - m_ab[name])
        ratio = d_ab / d_noise if d_noise > 1e-9 else float("inf")
        rows.append((name, m_a[name], m_ab[name], m_b[name], d_ab, d_noise, ratio))

    for name, a, ab, b, d_ab, d_noise, ratio in sorted(rows, key=lambda r: -r[6]):
        r = "  inf" if ratio == float("inf") else f"{ratio:7.1f}"
        print(f"{name:22s} {a:8.4f} {ab:8.4f} {b:8.4f} "
              f"{d_ab:8.4f} {d_noise:8.4f} {r}")


def run_pipeline_a(mat_a, mat_a_bis, mat_b) -> dict:
    print("\n" + "=" * 74)
    print(f"PIPELINE A — un phi sur les {FEATURE_DIM} features (Richter C.5)")
    print("=" * 74)

    _, at_h0 = audit_multi(mat_a, mat_a_bis, PhiMulti(FEATURE_DIM), verbose=False)
    _, at_h1 = audit_multi(mat_a, mat_b, PhiMulti(FEATURE_DIM), verbose=False)

    print(f"  controle negatif (a vs a_bis) : {at_h0 or 'pas de declenchement'}")
    print(f"  detection        (a vs b)     : {at_h1 or 'pas de declenchement'}")
    return {"A": {"h0": at_h0, "h1": at_h1}}


def run_pipeline_merged(label, split_fn, mat_a, mat_a_bis, mat_b) -> dict:
    streams_a = split_fn(mat_a)
    streams_a_bis = split_fn(mat_a_bis)
    streams_b = split_fn(mat_b)

    print("\n" + "=" * 74)
    print(f"PIPELINE {label} — {len(streams_a)} flux + fusion (Bharti)")
    print("=" * 74)

    results = {}
    for rule in RULES_TO_TEST:
        fn = MERGE_RULES[rule]
        _, at_h0, _ = audit_merged(streams_a, streams_a_bis, merge_fn=fn, verbose=False)
        _, at_h1, _ = audit_merged(streams_a, streams_b, merge_fn=fn, verbose=False)
        print(f"  {rule:12s} | controle : {str(at_h0 or 'aucun'):>8s} "
              f"| detection : {str(at_h1 or 'aucun'):>8s}")
        results[f"{label}-{rule}"] = {"h0": at_h0, "h1": at_h1}
    return results


def main() -> None:
    for cfg in (MODEL_A, MODEL_A_BIS, MODEL_B):
        score_all_features(cfg)

    mat_a, mat_a_bis, mat_b = get_aligned_features(MODEL_A, MODEL_A_BIS, MODEL_B)
    print_means(mat_a, mat_a_bis, mat_b)

    results = {}
    results |= run_pipeline_a(mat_a, mat_a_bis, mat_b)
    results |= run_pipeline_merged("B", streams_per_feature, mat_a, mat_a_bis, mat_b)
    results |= run_pipeline_merged("C", streams_per_group, mat_a, mat_a_bis, mat_b)

    print("\n" + "=" * 74)
    print("RECAPITULATIF (echantillons avant declenchement)")
    print("=" * 74)
    print(f"{'pipeline':20s} {'controle negatif':>20s} {'detection':>20s}")
    print("-" * 74)
    for name, r in results.items():
        h0 = "aucun (ok)" if r["h0"] is None else f"{r['h0']} (FAUX POSITIF)"
        h1 = "aucun" if r["h1"] is None else str(r["h1"])
        print(f"{name:20s} {h0:>20s} {h1:>20s}")


if __name__ == "__main__":
    main()
