"""CLI : relance H0/H1 features HealthBench vers --out, sans écraser outputs/results/."""

from __future__ import annotations

import argparse
from pathlib import Path

from drift_audit.replay_features import replay_healthbench_features, write_replay
from drift_audit.storage import require_overwrite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scores-dir", type=Path, default=None)
    parser.add_argument("--responses-dir", type=Path, default=None)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="autoriser l'ecrasement du fichier --out",
    )
    args = parser.parse_args()
    require_overwrite([args.out], args.overwrite)
    result = replay_healthbench_features(
        scores_dir=args.scores_dir,
        responses_dir=args.responses_dir,
        seed=args.seed,
    )
    write_replay(result, args.out)
    print(f"écrit {args.out}")


if __name__ == "__main__":
    main()
