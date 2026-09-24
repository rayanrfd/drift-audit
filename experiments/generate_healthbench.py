"""Genere les reponses A / A_BIS / B sur la distribution HealthBench.

Usage :
    python experiments/generate_healthbench.py            # les 1000
    python experiments/generate_healthbench.py --limit 50  # pilote
"""

import argparse

from drift_audit.config import (
    MODEL_A_HB,
    MODEL_A_BIS_HB,
    MODEL_B_HB,
    PROMPTS_HEALTHBENCH_PATH,
)
from drift_audit.evaluate import generate_all
from drift_audit.storage import read_jsonl


def main(limit: int | None) -> None:
    prompts = read_jsonl(PROMPTS_HEALTHBENCH_PATH)
    if not prompts:
        raise RuntimeError(
            f"No prompts at {PROMPTS_HEALTHBENCH_PATH}. "
            "Run prompts/make_healthbench.py first."
        )
    if limit is not None:
        prompts = prompts[:limit]

    for cfg in (MODEL_A_HB, MODEL_A_BIS_HB, MODEL_B_HB):
        print(f"[{cfg.name}] generating {len(prompts)} responses...")
        generate_all(cfg, prompts, prompts_path=PROMPTS_HEALTHBENCH_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Nombre de prompts a utiliser (pilote). Omis = tous.",
    )
    args = parser.parse_args()
    main(args.limit)
