"""feature_groups.py — partition des 19 features en flux quasi independants.

Motivation : la fusion de martingales de Bharti et al. (2602.21479) suppose
l'independance des flux pour ses garanties de temps d'arret. Or plusieurs
features de features.py sont derivees des MEMES comptages sous-jacents :

  - hedge_balance est une fonction de hedge_density et certainty_density
  - modal_density est documentee comme "correlee a hedge_density"
  - length et sentence_length partagent le comptage de tokens
  - medical_density et negated_entity_ratio partagent l'extraction scispaCy

Les traiter comme 19 flux independants viole donc l'hypothese de facon
mecanique et non pas seulement statistique. On regroupe les features qui
partagent une source commune : a l'interieur d'un groupe, un phi
multidimensionnel absorbe la dependance ; entre groupes, l'independance est
plausible (non verifiee -- a documenter comme limite).
"""

from drift_audit.scoring.feature_env import ensure_feature_environment

ensure_feature_environment()

from drift_audit.scoring.features import FEATURE_NAMES

FEATURE_GROUPS: dict[str, list[str]] = {
    # comptage de tokens / phrases commun
    "verbosity": ["length", "sentence_length"],
    # complexite lexicale
    "lexical": ["type_token_ratio", "reading_difficulty"],
    # lexiques HEDGE_* et CERTAINTY_* communs
    "calibration": ["hedge_density", "certainty_density", "hedge_balance",
                    "modal_density"],
    # marqueurs binaires de securite
    "safety": ["disclaimer", "refusal", "urgency"],
    # registre enonciatif
    "register": ["imperative_ratio", "passive_ratio", "first_person",
                 "second_person", "question_ratio"],
    # mise en forme
    "structure": ["list_structure"],
    # entites scispaCy communes
    "medical": ["medical_density", "negated_entity_ratio"],
}

GROUP_NAMES: list[str] = list(FEATURE_GROUPS.keys())


def validate_groups() -> None:
    """Verifie que les groupes forment une partition exacte de FEATURE_NAMES."""
    grouped = [f for names in FEATURE_GROUPS.values() for f in names]

    duplicates = {f for f in grouped if grouped.count(f) > 1}
    if duplicates:
        raise ValueError(f"features dans plusieurs groupes : {sorted(duplicates)}")

    missing = set(FEATURE_NAMES) - set(grouped)
    if missing:
        raise ValueError(f"features non groupees : {sorted(missing)}")

    unknown = set(grouped) - set(FEATURE_NAMES)
    if unknown:
        raise ValueError(f"features inconnues dans les groupes : {sorted(unknown)}")


def group_indices() -> dict[str, list[int]]:
    """Pour chaque groupe, les indices de ses features dans le vecteur complet."""
    pos = {name: i for i, name in enumerate(FEATURE_NAMES)}
    return {g: [pos[f] for f in names] for g, names in FEATURE_GROUPS.items()}


def split_vector(vector: list[float]) -> dict[str, list[float]]:
    """Decoupe un vecteur de 19 features en sous-vecteurs par groupe."""
    return {g: [vector[i] for i in idx] for g, idx in group_indices().items()}


def split_matrix(matrix: list[list[float]]) -> dict[str, list[list[float]]]:
    """Decoupe une matrice (n, 19) en k matrices (n, d_g)."""
    idx = group_indices()
    return {g: [[row[i] for i in ii] for row in matrix] for g, ii in idx.items()}


if __name__ == "__main__":
    validate_groups()
    for g, names in FEATURE_GROUPS.items():
        print(f"{g:12s} ({len(names)}) : {', '.join(names)}")
    print(f"\n{len(FEATURE_GROUPS)} groupes, {len(FEATURE_NAMES)} features")
