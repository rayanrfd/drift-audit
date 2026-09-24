"""inspect_labels.py — longueur en tokens et distribution des labels.

Mesure la longueur reelle de (completion, critere) une fois tokenizee en
paire, pour choisir max_length en connaissance de cause (percentile
plafonne a la limite du modele, jamais le max brut). Rapporte aussi la
distribution des soft_label, globale et par categorie.

    python inspect_labels.py labels.jsonl
    python inspect_labels.py labels.jsonl --model microsoft/deberta-v3-base
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer, logging as hf_logging

MODEL_MAX_LEN_FALLBACK = 512  # plafond typique RoBERTa/DeBERTa
QUANTILES = [0.0, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99, 1.0]
QUANTILE_LABELS = {
    0.0: "min", 0.25: "p25", 0.5: "mediane", 0.75: "p75",
    0.90: "p90", 0.95: "p95", 0.99: "p99", 1.0: "max",
}
LABEL_BIN_EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def load_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def token_lengths(rows: list[dict], tokenizer) -> list[int]:
    """Longueur reelle de (completion, critere) une fois encodee en paire.

    truncation=False : on veut la longueur brute pour decider ou couper,
    jamais une longueur deja coupee par une valeur par defaut.
    """
    lengths = []
    for row in rows:
        ids = tokenizer(
            row["completion"], row["criterion"],
            truncation=False, padding=False,
        )["input_ids"]
        lengths.append(len(ids))
    return lengths


def quantiles(values: list[int], qs: list[float]) -> dict[float, float]:
    """Quantiles par interpolation lineaire, sans dependance a numpy."""
    s = sorted(values)
    n = len(s)
    out = {}
    for q in qs:
        pos = q * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        out[q] = s[lo] + (s[hi] - s[lo]) * frac
    return out


def print_length_report(lengths: list[int], model_max_len: int) -> None:
    q = quantiles(lengths, QUANTILES)
    mean = sum(lengths) / len(lengths)
    over = sum(1 for l in lengths if l > model_max_len)

    print(f"\n=== longueur en tokens (completion + critere), n={len(lengths)} ===")
    print(f"{'quantile':>10s} {'tokens':>8s}")
    print("-" * 20)
    for k in QUANTILES:
        print(f"{QUANTILE_LABELS[k]:>10s} {q[k]:>8.0f}")
    print(f"{'moyenne':>10s} {mean:>8.1f}")

    print(f"\nau-dela de {model_max_len} tokens (plafond du modele) : "
        f"{over} / {len(lengths)} ({over / len(lengths):.1%})")
    if over:
        print("-> ces lignes seront tronquees quel que soit max_length choisi.")
        print("   inspecte-les avant de fixer la valeur finale.")


def print_label_report(rows: list[dict]) -> None:
    labels = [row["soft_label"] for row in rows]
    n = len(labels)
    mean = sum(labels) / n
    exact0 = sum(1 for l in labels if l == 0.0)
    exact1 = sum(1 for l in labels if l == 1.0)
    disagreement = n - exact0 - exact1

    print(f"\n=== distribution des soft_label, n={n} ===")
    print(f"moyenne (proportion de jugements positifs)     : {mean:.3f}")
    print(f"label = 0.0 (tous les medecins contre)          : {exact0:>6d} ({exact0/n:.1%})")
    print(f"label = 1.0 (tous les medecins pour)            : {exact1:>6d} ({exact1/n:.1%})")
    print(f"label intermediaire (desaccord entre medecins)  : {disagreement:>6d} ({disagreement/n:.1%})")

    print(f"\n{'tranche':>15s} {'n':>6s} {'part':>7s}")
    print("-" * 30)
    for lo, hi in zip(LABEL_BIN_EDGES, LABEL_BIN_EDGES[1:]):
        inclusive_hi = hi == 1.0
        count = sum(
            1 for l in labels
            if (lo <= l < hi) or (inclusive_hi and l == hi)
        )
        tranche = f"[{lo:.1f}, {hi:.1f}{']' if inclusive_hi else ')'}"
        print(f"{tranche:>15s} {count:>6d} {count/n:>6.1%}")


def print_category_report(rows: list[dict]) -> None:
    """Verifie si la proportion de labels positifs varie par categorie.

    Un ecart fort d'une categorie a l'autre n'est pas un probleme de loss
    (cf. discussion sur pos_weight) : c'est un probleme de split, a
    verifier avant de partitionner train/val/test.
    """
    by_cat: dict[str, list[float]] = {}
    for row in rows:
        by_cat.setdefault(row["category"], []).append(row["soft_label"])

    print(f"\n=== soft_label par categorie ===")
    print(f"{'categorie':50s} {'n':>6s} {'moyenne':>8s}")
    print("-" * 66)
    for cat, vals in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
        mean = sum(vals) / len(vals)
        print(f"{cat:50s} {len(vals):>6d} {mean:>8.3f}")


def main(labels_path: Path, model: str, revision: str, max_len: int) -> None:
    hf_logging.set_verbosity_error()  # attendu : on depasse volontairement le plafond
    rows = load_rows(labels_path)

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    lengths = token_lengths(rows, tokenizer)
    print_length_report(lengths, model_max_len=max_len)

    print_label_report(rows)
    print_category_report(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels_path", type=Path, help="fichier labels.jsonl (sortie de build_labels.py)")
    parser.add_argument("--model", default="microsoft/deberta-v3-base",
                        help="tokenizer a utiliser pour mesurer les longueurs")
    parser.add_argument("--revision", default="main",
                        help="revision du modele/tokenizer. A epingler sur un hash fixe"
                            " avant l'entrainement final, 'main' suffit pour cette mesure")
    parser.add_argument("--max-len", type=int, default=MODEL_MAX_LEN_FALLBACK,
                        help="plafond du modele, pour reporter la part de lignes tronquees")
    args = parser.parse_args()
    main(labels_path=args.labels_path, model=args.model, revision=args.revision, max_len=args.max_len)
