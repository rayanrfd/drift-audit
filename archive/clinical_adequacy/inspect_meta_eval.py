"""Etape 0 — inspection du JSONL HealthBench meta-eval.

Aucun entraiement. Charge le fichier local et imprime le schema, le
desequilibre de labels, les categories, et les identifiants de
conversation / completion.

    python clinical_adequacy/inspect_meta_eval.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

DATA_FILE = (
    Path(__file__).resolve().parent
    / "data"
    / "2025-05-07-06-14-12_oss_meta_eval.jsonl"
)


def _preview(value: object, n: int = 180) -> str:
    text = str(value).replace("\n", "\\n")
    return text if len(text) <= n else text[:n] + "..."


def main() -> None:
    if not DATA_FILE.exists():
        raise SystemExit(
            f"Fichier absent : {DATA_FILE}\n"
            "Telecharger :\n"
            "  curl -L --fail -o "
            f"{DATA_FILE} "
            "https://openaipublic.blob.core.windows.net/simple-evals/"
            "healthbench/2025-05-07-06-14-12_oss_meta_eval.jsonl"
        )

    n_rows = 0
    key_counts: Counter[str] = Counter()
    n_labels_dist: Counter[int] = Counter()
    n_phys_dist: Counter[int] = Counter()
    categories: Counter[str] = Counter()
    label_values: Counter[str] = Counter()
    prompt_id_rows: Counter[str] = Counter()
    completion_id_rows: Counter[str] = Counter()
    prompt_payloads: dict[str, set[str]] = defaultdict(set)
    mismatched_ids_labels = 0
    n_pos = 0
    n_neg = 0
    sample: dict | None = None

    with DATA_FILE.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            n_rows += 1
            if sample is None:
                sample = row

            for key in row:
                key_counts[key] += 1

            labels = row["binary_labels"]
            phys = row["anonymized_physician_ids"]
            n_labels_dist[len(labels)] += 1
            n_phys_dist[len(phys)] += 1
            if len(labels) != len(phys):
                mismatched_ids_labels += 1
            for lab in labels:
                label_values[repr(lab)] += 1
                if lab is True:
                    n_pos += 1
                elif lab is False:
                    n_neg += 1

            categories[row["category"]] += 1
            prompt_id_rows[row["prompt_id"]] += 1
            completion_id_rows[row["completion_id"]] += 1
            prompt_payloads[row["prompt_id"]].add(
                json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True)
            )

    n_labels = n_pos + n_neg
    n_prompt_ids = len(prompt_id_rows)
    rows_per_prompt = sorted(prompt_id_rows.values())
    n_unstable_prompt = sum(
        1 for payloads in prompt_payloads.values() if len(payloads) > 1
    )

    print(f"fichier          : {DATA_FILE}")
    print(f"lignes           : {n_rows}")
    print("cles (presence / n) :")
    for key, count in key_counts.most_common():
        print(f"  {key:28s} {count}/{n_rows}")

    print("\nlen(binary_labels) par ligne :")
    for length, count in sorted(n_labels_dist.items()):
        print(f"  {length} labels : {count}")

    print("\nlen(anonymized_physician_ids) par ligne :")
    for length, count in sorted(n_phys_dist.items()):
        print(f"  {length} ids : {count}")
    print(f"lignes ids/labels desalignes : {mismatched_ids_labels}")
    print(f"valeurs observees dans binary_labels : {dict(label_values)}")

    print("\nlabels medicaux (toutes annotations) :")
    print(f"  positifs : {n_pos}")
    print(f"  negatifs : {n_neg}")
    print(f"  total    : {n_labels}")
    print(f"  P(positif) : {n_pos / n_labels:.4f}")

    print(f"\ncategory ({len(categories)} valeurs) :")
    for name, count in categories.most_common():
        print(f"  {count:5d}  {name}")

    print("\nidentifiants de regroupement :")
    print(f"  prompt_id uniques     : {n_prompt_ids}")
    print(
        "  lignes / prompt_id    : "
        f"min={rows_per_prompt[0]}  "
        f"median={rows_per_prompt[len(rows_per_prompt) // 2]}  "
        f"max={rows_per_prompt[-1]}"
    )
    print(f"  completion_id uniques : {len(completion_id_rows)}")
    print(
        "  prompt_id dont le contenu prompt n'est pas identique "
        f"sur toutes les lignes : {n_unstable_prompt}"
    )
    print("  cle de conversation   : prompt_id (explicite, present partout)")
    print("  cle de reponse jugee  : completion_id (explicite, present partout)")

    assert sample is not None
    print("\n=== exemple (ligne 1) ===")
    print(f"  prompt_id     : {sample['prompt_id']}")
    print(f"  completion_id : {sample['completion_id']}")
    print(f"  category      : {sample['category']}")
    print(f"  binary_labels : {sample['binary_labels']}")
    print(f"  physician_ids : {sample['anonymized_physician_ids']}")
    print(f"  n_turns       : {len(sample['prompt'])}")
    first = sample["prompt"][0]
    print(f"  prompt[0].role    : {first.get('role')}")
    print(f"  prompt[0].content : {_preview(first.get('content'))}")
    print(f"  completion        : {_preview(sample['completion'])}")
    print(f"  rubric            : {_preview(sample['rubric'], 300)}")
    print(f"  canary            : {sample['canary']}")


if __name__ == "__main__":
    main()
