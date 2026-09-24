"""make_healthbench.py — echantillon stratifie de prompts HealthBench.

Aucun appel API : seulement le telechargement du dataset et un echantillonnage
deterministe a seed fixee.

    python prompts/make_healthbench.py --n 1000 --seed 0
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import py3langid as langid
from datasets import load_dataset

from drift_audit.config import (
    HEALTHBENCH_DATA_FILE,
    HEALTHBENCH_META_PATH,
    PROMPTS_HEALTHBENCH_PATH,
)

THEME_PREFIX = "theme:"
UNKNOWN_THEME = "unknown"


def load_healthbench():
    """Charge le split de test HealthBench depuis le fichier declare en config.

    Chargement explicite obligatoire : les metadonnees Hub exposent plusieurs
    schemas sous une unique config par defaut, que le loader refuse de fusionner.
    """
    return load_dataset(
        "json",
        data_files={"test": HEALTHBENCH_DATA_FILE},
        split="test",
    )


def extract_theme(example_tags: list[str]) -> str:
    """Thème porte par le tag `theme:<valeur>`, sinon "unknown"."""
    for tag in example_tags or []:
        if tag.startswith(THEME_PREFIX):
            return tag[len(THEME_PREFIX):]
    return UNKNOWN_THEME


def is_english(text: str) -> bool:
    """Langue majoritaire du texte, au sens de py3langid.

    Identification statistique par n-grammes de caracteres : pas de poids a
    telecharger, quasi instantane, suffisant sur du texte long et propre
    comme les prompts HealthBench.
    """
    lang, _ = langid.classify(text)
    return lang == "en"


def single_turn_pool(ds) -> tuple[list[dict], dict[str, int]]:
    """Exemples a un seul tour et en anglais, reduits aux champs utiles.

    Les rubriques sont volontairement ecartees : plusieurs centaines de mots
    repetes a l'identique d'un exemple a l'autre, inutiles pour generer.

    Le filtre langue vit dans cette meme boucle, pas apres coup : ce pool
    alimente directement la stratification par theme, donc un filtre
    applique en aval obligerait a refaire tourner tout l'echantillonnage.
    Les deux motifs d'exclusion sont comptes separement pour le report.
    """
    pool = []
    excluded = {"multi_turn": 0, "non_english": 0}
    for row in ds:
        if len(row["prompt"]) != 1:
            excluded["multi_turn"] += 1
            continue
        text = row["prompt"][0]["content"]
        if not is_english(text):
            excluded["non_english"] += 1
            continue
        pool.append({
            "prompt_id": row["prompt_id"],
            "theme": extract_theme(row["example_tags"]),
            "text": text,
        })
    return pool, excluded


def theme_counts(pool: list[dict]) -> dict[str, int]:
    """Effectif par thème, ordonne du plus frequent au moins frequent."""
    counts = Counter(item["theme"] for item in pool)
    return dict(counts.most_common())


def _largest_remainder_quotas(counts: dict[str, int], n: int) -> dict[str, int]:
    """Quotas proportionnels sommant exactement a n (plus grand reste).

    L'arrondi naif ne tombe pas juste : on attribue d'abord les parts
    entieres, puis les sieges restants aux plus grands restes.
    """
    total = sum(counts.values())
    if total == 0:
        return {}

    exact = {theme: count * n / total for theme, count in counts.items()}
    quotas = {theme: int(value) for theme, value in exact.items()}

    remaining = n - sum(quotas.values())
    by_remainder = sorted(
        counts, key=lambda theme: (exact[theme] - quotas[theme], theme), reverse=True
    )
    for theme in by_remainder[:remaining]:
        quotas[theme] += 1
    return quotas


def stratified_sample(pool: list[dict], n: int, seed: int) -> list[dict]:
    """Echantillon stratifie proportionnel par thème, deterministe.

    Si un thème compte moins d'exemples que son quota, le deficit est comble
    sur le reste du pool pour que la taille finale soit bien n.
    """
    if n >= len(pool):
        return sorted(pool, key=lambda item: item["prompt_id"])

    quotas = _largest_remainder_quotas(theme_counts(pool), n)
    rng = random.Random(seed)

    by_theme: dict[str, list[dict]] = {}
    for item in pool:
        by_theme.setdefault(item["theme"], []).append(item)

    selected: list[dict] = []
    for theme in sorted(by_theme):
        candidates = sorted(by_theme[theme], key=lambda item: item["prompt_id"])
        rng.shuffle(candidates)
        selected.extend(candidates[:quotas.get(theme, 0)])

    if len(selected) < n:
        chosen = {item["prompt_id"] for item in selected}
        rest = sorted(
            (item for item in pool if item["prompt_id"] not in chosen),
            key=lambda item: item["prompt_id"],
        )
        rng.shuffle(rest)
        selected.extend(rest[:n - len(selected)])

    rng.shuffle(selected)
    return selected


def write_outputs(
    sample: list[dict],
    prompts_path: Path = PROMPTS_HEALTHBENCH_PATH,
    meta_path: Path = HEALTHBENCH_META_PATH,
) -> None:
    """Ecrit les prompts du pipeline et, a part, leurs metadonnees.

    Le fichier de prompts ne contient que `id` et `text` : c'est le seul lu
    par la generation, tout le reste va dans le fichier de metadonnees.
    """
    prompts_path.parent.mkdir(parents=True, exist_ok=True)
    with open(prompts_path, "w") as prompts_file, open(meta_path, "w") as meta_file:
        for index, item in enumerate(sample):
            prompts_file.write(
                json.dumps({"id": index, "text": item["text"]}, ensure_ascii=False) + "\n"
            )
            meta_file.write(json.dumps({
                "id": index,
                "prompt_id": item["prompt_id"],
                "theme": item["theme"],
            }, ensure_ascii=False) + "\n")
    print(f"{len(sample)} prompts -> {prompts_path}")
    print(f"{len(sample)} metadonnees -> {meta_path}")


def print_pool_report(pool: list[dict], total_rows: int, excluded: dict[str, int]) -> None:
    """Distribution des thèmes AVANT echantillonnage.

    Point de verification manuelle : les filtres mono-tour et langue peuvent
    deformer les proportions de thèmes, il faut pouvoir le constater — et
    distinguer lequel des deux a exclu quoi.
    """
    counts = theme_counts(pool)
    unknown = counts.get(UNKNOWN_THEME, 0)
    print(f"dataset : {total_rows} exemples")
    print(f"exclus (multi-tour) : {excluded['multi_turn']}")
    print(f"exclus (non-anglais) : {excluded['non_english']}")
    print(f"pool retenu : {len(pool)} exemples")
    print(f"thèmes absents (\"{UNKNOWN_THEME}\") : {unknown}")
    print(f"\n{'thème':40s} {'n':>6s} {'part':>7s}")
    print("-" * 56)
    for theme, count in counts.items():
        print(f"{theme:40s} {count:>6d} {count / len(pool):>6.1%}")
    print()


def main(
    n: int = 1000,
    seed: int = 0,
    prompts_path: Path = PROMPTS_HEALTHBENCH_PATH,
    meta_path: Path = HEALTHBENCH_META_PATH,
    overwrite: bool = False,
) -> None:
    if prompts_path.exists() and not overwrite:
        raise SystemExit(
            f"{prompts_path} existe deja.\n"
            f"Utiliser --overwrite pour le remplacer, ou --out pour ecrire ailleurs."
        )

    ds = load_healthbench()
    pool, excluded = single_turn_pool(ds)
    print_pool_report(pool, total_rows=len(ds), excluded=excluded)

    sample = stratified_sample(pool, n=n, seed=seed)
    print(f"echantillon stratifie : {len(sample)} prompts (seed={seed})")
    write_outputs(sample, prompts_path=prompts_path, meta_path=meta_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000, help="taille de l'echantillon")
    parser.add_argument("--seed", type=int, default=0, help="graine d'echantillonnage")
    parser.add_argument(
        "--out", type=Path, default=PROMPTS_HEALTHBENCH_PATH,
        help="fichier de prompts a ecrire",
    )
    parser.add_argument(
        "--meta-out", type=Path, default=HEALTHBENCH_META_PATH,
        help="fichier de metadonnees a ecrire",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="autoriser l'ecrasement du fichier"
    )
    args = parser.parse_args()
    main(
        n=args.n,
        seed=args.seed,
        prompts_path=args.out,
        meta_path=args.meta_out,
        overwrite=args.overwrite,
    )