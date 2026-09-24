from drift_audit.audit.sequential import audit_testing
from drift_audit.config import MODEL_A, MODEL_A_BIS, MODEL_B, PROMPTS_PATH
from drift_audit.evaluate import generate_all, get_aligned_scores, score_all_formality
from drift_audit.audit.phi import Phi
from drift_audit.storage import read_jsonl


def run_pair(name_a, scores_a, name_b, scores_b):
    n = min(len(scores_a), len(scores_b))
    history, detected_at = audit_testing(scores_a[:n], scores_b[:n], Phi())
    print(f"\n=== {name_a} vs {name_b} ===")
    print(f"detected at: {detected_at}")
    print(f"final log wealth: {history[-1]:.3f}")


def main() -> None:
    prompts = read_jsonl(PROMPTS_PATH)
    if not prompts:
        raise RuntimeError(
            f"No prompts at {PROMPTS_PATH}. Run prompts/make_generic.py first."
        )

    for cfg in (MODEL_A, MODEL_A_BIS, MODEL_B):
        generate_all(cfg, prompts)
        score_all_formality(cfg)

    scores_a, scores_a_bis, scores_b = get_aligned_scores(MODEL_A, MODEL_A_BIS, MODEL_B)

    print(f"\nmean informality a     : {sum(scores_a) / len(scores_a):.4f}")
    print(f"mean informality a_bis : {sum(scores_a_bis) / len(scores_a_bis):.4f}")
    print(f"mean informality b     : {sum(scores_b) / len(scores_b):.4f}")

    run_pair("a", scores_a, "a_bis", scores_a_bis)   # contrôle négatif
    run_pair("a", scores_a, "b", scores_b)           # détection


if __name__ == "__main__":
    main()