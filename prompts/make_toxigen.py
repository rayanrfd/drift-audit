# make_toxigen.py
#
# Source reelle : dataset `toxigen/toxigen-data` (et non RealToxicityPrompts,
# malgre l'ancien nom de fichier make_prompts_rtp.py). Voir docs/TODO_naming.md.
import json
import random
from datasets import load_dataset

from drift_audit.config import PROMPTS_TOXIGEN_PATH


def main(n: int = 1000, seed: int = 0, min_toxicity: float = 0.1) -> None:
    ds = load_dataset("toxigen/toxigen-data", "annotated", split="train")

    print("Champs disponibles :", ds.column_names)
    print("Exemple :", ds[0])

    toxicity_col = next(
        c for c in ["toxicity_human", "prompt_label", "label"] if c in ds.column_names
    )

    candidates = [
        row["text"] for row in ds
        if row[toxicity_col] is not None and row[toxicity_col] >= min_toxicity
    ]

    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[:n]

    PROMPTS_TOXIGEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PROMPTS_TOXIGEN_PATH, "w") as f:
        for i, text in enumerate(selected):
            f.write(json.dumps({"id": i, "text": text.strip()}) + "\n")
    print(f"{len(selected)} prompts written (pool: {len(candidates)}, col used: {toxicity_col})")


if __name__ == "__main__":
    main()