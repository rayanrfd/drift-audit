"""split.py — split train/val/test par conversation, jamais par ligne.

L'unite de tirage est prompt_id (cle de l'etape 0). Toutes les lignes d'une
meme conversation — tous les criteres, toutes les completions — vont dans
le meme split. Un split naif par ligne fuirait : deux rubriques du meme
echange se retrouveraient train d'un cote et test de l'autre.

    python split.py
    python split.py --seed 0 --train 0.8 --val 0.1 --test 0.1
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def assign_splits(
    prompt_ids: list[str],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, str]:
    """Mappe chaque prompt_id unique vers train, val ou test.

    Les ids sont d'abord tries, puis melanges a graine fixee : l'ordre de
    lecture du jsonl ne change pas l'affectation.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError(f"train+val+test doit sommer a 1, pas {total_ratio}")

    unique = sorted(set(prompt_ids))
    rng = random.Random(seed)
    rng.shuffle(unique)

    n = len(unique)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    # le reste va a test, pour que la somme soit exactement n
    assignment: dict[str, str] = {}
    for i, prompt_id in enumerate(unique):
        if i < n_train:
            assignment[prompt_id] = "train"
        elif i < n_train + n_val:
            assignment[prompt_id] = "val"
        else:
            assignment[prompt_id] = "test"
    return assignment


def group_rows(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["prompt_id"]].append(row)
    return grouped


def split_rows(
    rows: list[dict],
    assignment: dict[str, str],
) -> dict[str, list[dict]]:
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for row in rows:
        splits[assignment[row["prompt_id"]]].append(row)
    return splits


def assert_no_leakage(splits: dict[str, list[dict]]) -> None:
    """Echoue si un prompt_id apparait dans deux splits."""
    ids = {name: {row["prompt_id"] for row in rows} for name, rows in splits.items()}
    leaked = (
        (ids["train"] & ids["val"])
        | (ids["train"] & ids["test"])
        | (ids["val"] & ids["test"])
    )
    if leaked:
        raise RuntimeError(
            f"{len(leaked)} prompt_id partages entre splits, fuite. "
            f"exemples : {sorted(leaked)[:5]}"
        )


def print_report(splits: dict[str, list[dict]], assignment: dict[str, str]) -> None:
    print(f"{'split':8s} {'conversations':>14s} {'lignes':>8s} {'soft_mean':>10s}")
    print("-" * 44)
    n_conv = {name: 0 for name in splits}
    for prompt_id, name in assignment.items():
        n_conv[name] += 1
    for name in ("train", "val", "test"):
        rows = splits[name]
        mean = sum(row["soft_label"] for row in rows) / len(rows)
        print(f"{name:8s} {n_conv[name]:14d} {len(rows):8d} {mean:10.4f}")
    print("-" * 44)
    print(
        f"{'total':8s} {len(assignment):14d} "
        f"{sum(len(v) for v in splits.values()):8d}"
    )


def main(
    labels_path: Path,
    out_dir: Path,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    overwrite: bool,
) -> None:
    outputs = {name: out_dir / f"{name}.jsonl" for name in ("train", "val", "test")}
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not overwrite:
        listed = "\n".join(str(path) for path in existing)
        raise SystemExit(
            f"{listed}\nexiste deja.\n"
            "Utiliser --overwrite pour remplacer."
        )

    rows = load_jsonl(labels_path)
    if not rows:
        raise SystemExit(f"Aucun label dans {labels_path}. Lance build_labels.py d'abord.")

    assignment = assign_splits(
        [row["prompt_id"] for row in rows],
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    splits = split_rows(rows, assignment)
    assert_no_leakage(splits)

    for name, path in outputs.items():
        write_jsonl(path, splits[name])
        print(f"{len(splits[name])} lignes -> {path}")

    print(f"\nsplit par prompt_id  seed={seed}  "
          f"ratios={train_ratio}/{val_ratio}/{test_ratio}")
    print_report(splits, assignment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in", dest="labels_path", type=Path,
        default=DATA_DIR / "labels.jsonl",
        help="labels produits par build_labels.py",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DATA_DIR,
        help="dossier des fichiers train/val/test.jsonl",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    main(
        labels_path=args.labels_path,
        out_dir=args.out_dir,
        seed=args.seed,
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        overwrite=args.overwrite,
    )
