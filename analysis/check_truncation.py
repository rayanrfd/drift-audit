"""check_truncation.py — taux de troncature des reponses generees.

Une reponse dont `finish_reason` vaut "length" a ete coupee par max_tokens.
Lecture seule, aucun fichier produit, aucun appel API.

    python analysis/check_truncation.py a_hb a_bis_hb b_hb
"""

import argparse
from pathlib import Path

from drift_audit.config import DATA_DIR
from drift_audit.storage import read_jsonl

LENGTH_REASON = "length"
MISSING = object()


def truncation_stats(rows: list[dict]) -> dict:
    """Compte les reponses tronquees dans des lignes deja chargees.

    `n_missing` isole les lignes sans cle `finish_reason` : les anciens runs
    n'en ont pas, les compter comme non tronquees fausserait le taux. Le taux
    est donc calcule sur les seules lignes renseignees.
    """
    total = len(rows)
    n_missing = sum(1 for row in rows if row.get("finish_reason", MISSING) is MISSING)
    n_length = sum(1 for row in rows if row.get("finish_reason") == LENGTH_REASON)
    known = total - n_missing
    return {
        "total": total,
        "n_length": n_length,
        "rate": n_length / known if known else 0.0,
        "n_missing": n_missing,
    }


def responses_path_for(name: str) -> Path:
    """Meme convention que evaluate.responses_path, a partir du seul nom."""
    return DATA_DIR / "responses" / f"{name}.jsonl"


def print_report(stats_by_name: dict[str, dict]) -> None:
    print(f"{'config':16s} {'total':>8s} {'tronquees':>10s} {'taux':>8s} {'sans info':>10s}")
    print("-" * 56)
    for name, stats in stats_by_name.items():
        print(
            f"{name:16s} {stats['total']:>8d} {stats['n_length']:>10d} "
            f"{stats['rate']:>7.1%} {stats['n_missing']:>10d}"
        )

    incomplete = {n: s for n, s in stats_by_name.items() if s["n_missing"]}
    if incomplete:
        print(
            "\nAttention : certaines lignes n'ont pas de champ 'finish_reason' "
            "(runs anterieurs a son enregistrement).\n"
            "Elles sont exclues du taux, pas comptees comme non tronquees :"
        )
        for name, stats in incomplete.items():
            print(f"  {name} : {stats['n_missing']}/{stats['total']} lignes sans info")


def main(names: list[str]) -> None:
    stats_by_name = {}
    for name in names:
        path = responses_path_for(name)
        if not path.exists():
            print(f"{name:16s} (absent : {path})")
            continue
        stats_by_name[name] = truncation_stats(read_jsonl(path))

    if stats_by_name:
        print_report(stats_by_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", help="noms de config, ex. a_hb a_bis_hb b_hb")
    args = parser.parse_args()
    main(args.names)
