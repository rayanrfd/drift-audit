"""build_labels.py — transforme le meta-eval HealthBench en labels souples.

Une ligne source = un triplet (reponse, critere, jugements medecin).
Label soft = proportion de medecins ayant juge le critere satisfait
(true -> 1, false -> 0, moyenne sur binary_labels).

    python build_labels.py --out labels.jsonl
"""

import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

META_EVAL_URL = (
    "https://openaipublic.blob.core.windows.net/simple-evals/"
    "healthbench/2025-05-07-06-14-12_oss_meta_eval.jsonl"
)


def download(url: str, dest: Path) -> Path:
    """Telecharge le fichier source si absent. Ne re-telecharge pas sinon."""
    if not dest.exists():
        print(f"telechargement -> {dest}")
        urlretrieve(url, dest)
    return dest


def soft_label(binary_labels: list[bool]) -> float:
    """Proportion de labels positifs parmi les jugements medecin.

    true compte pour 1, false pour 0 : sum() sur une liste de bool fait
    deja ca nativement en Python (True == 1, False == 0).
    """
    return sum(binary_labels) / len(binary_labels)


def load_excluded_ids(meta_path: Path) -> set[str]:
    """prompt_id deja reserves au test de derive (HEALTHBENCH_META_PATH).

    Ces prompts ne doivent JAMAIS entrer dans l'entrainement ou l'evaluation
    du classifieur : sinon le classifieur a "vu" le prompt avant de noter
    les reponses generees dessus pour l'audit, ce qui biaise clinical_adequacy
    independamment de toute vraie derive entre les modeles audites.
    """
    ids = set()
    with open(meta_path) as f:
        for line in f:
            ids.add(json.loads(line)["prompt_id"])
    return ids


def build(raw_path: Path, out_path: Path, excluded_ids: set[str] | None = None) -> None:
    """Lit le jsonl brut, ecrit un jsonl reduit avec le soft label calcule."""
    excluded_ids = excluded_ids or set()
    n_in = 0
    n_out = 0
    n_leaked = 0
    with open(raw_path) as src, open(out_path, "w") as dst:
        for line in src:
            n_in += 1
            row = json.loads(line)
            if row["prompt_id"] in excluded_ids:
                n_leaked += 1
                continue
            labels = row["binary_labels"]
            if not labels:
                continue  # aucune ligne ne devrait avoir 0 medecin, garde-fou
            record = {
                "prompt_id": row["prompt_id"],       # cle de regroupement pour le split
                "completion_id": row["completion_id"],
                "completion": row["completion"],
                "criterion": row["rubric"],
                "category": row["category"],
                "n_physicians": len(labels),
                "soft_label": soft_label(labels),
            }
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_out += 1
    print(f"{n_in} lignes lues, {n_leaked} exclues (fuite prompt drift), {n_out} ecrites -> {out_path}")


def main(out_path: Path, raw_path: Path, keep_raw: bool, overwrite: bool,
        exclude_meta: Path | None) -> None:
    if out_path.exists() and not overwrite:
        raise SystemExit(
            f"{out_path} existe deja.\nUtiliser --overwrite pour le remplacer."
        )
    excluded_ids = load_excluded_ids(exclude_meta) if exclude_meta else set()
    if exclude_meta:
        print(f"{len(excluded_ids)} prompt_id reserves au test de derive, a exclure")
    download(META_EVAL_URL, raw_path)
    build(raw_path, out_path, excluded_ids=excluded_ids)
    if not keep_raw:
        raw_path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("labels.jsonl"),
                        help="fichier de labels a ecrire")
    parser.add_argument("--raw", type=Path, default=Path("oss_meta_eval_raw.jsonl"),
                        help="ou telecharger/lire le fichier brut")
    parser.add_argument("--keep-raw", action="store_true",
                        help="garder le fichier brut telecharge apres traitement")
    parser.add_argument("--overwrite", action="store_true",
                        help="autoriser l'ecrasement du fichier de sortie")
    parser.add_argument("--exclude-meta", type=Path, default=None,
                        help="chemin vers HEALTHBENCH_META_PATH : ses prompt_id sont exclus")
    args = parser.parse_args()
    main(out_path=args.out, raw_path=args.raw, keep_raw=args.keep_raw,
        overwrite=args.overwrite, exclude_meta=args.exclude_meta)
