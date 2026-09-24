"""evaluate_features.py — scoring par vecteur de features.

Se branche sur les reponses DEJA generees par evaluate.generate_all : aucun
appel API. Ecrit dans outputs/scores_features/, dossier distinct de
scores_formality/, donc les anciens resultats restent intacts et
reproductibles.
"""

from pathlib import Path

from drift_audit.scoring.feature_env import ensure_feature_environment

ensure_feature_environment()

from drift_audit.config import DATA_DIR, ModelConfig
from drift_audit.evaluate import responses_path, valid_ids
from drift_audit.scoring.feature_groups import FEATURE_GROUPS, split_matrix, validate_groups
from drift_audit.scoring.features import FEATURE_DIM, FEATURE_NAMES, feature_matrix
from drift_audit.storage import append_jsonl, done_ids, read_jsonl


def feature_scores_path(cfg: ModelConfig) -> Path:
    return DATA_DIR / "scores_features" / f"{cfg.name}.jsonl"


def score_all_features(cfg: ModelConfig, batch_size: int = 64) -> None:
    """Calcule le vecteur de features pour chaque reponse, avec reprise."""
    out = feature_scores_path(cfg)
    already = done_ids(out)
    rows = [r for r in read_jsonl(responses_path(cfg)) if r["id"] not in already]
    if not rows:
        print(f"[{cfg.name}] features deja calculees")
        return

    print(f"[{cfg.name}] scoring {len(rows)} reponses ({FEATURE_DIM} features)...")
    matrix = feature_matrix([r["response"] for r in rows], batch_size=batch_size)

    for r, vec in zip(rows, matrix):
        append_jsonl(out, {"id": r["id"], "features": vec})
    print(f"[{cfg.name}] scored {len(rows)} (features)")


def get_aligned_features(*cfgs: ModelConfig) -> list[list[list[float]]]:
    """Matrices (N, 19) appariees, restreintes aux ids valides dans TOUTES
    les configs. Meme logique que evaluate.get_aligned_scores."""
    keep = set.intersection(*(valid_ids(c) for c in cfgs))
    out = []
    for c in cfgs:
        rows = sorted(
            (r for r in read_jsonl(feature_scores_path(c)) if r["id"] in keep),
            key=lambda r: r["id"],
        )
        out.append([r["features"] for r in rows])
    print(f"aligned on {len(keep)} valid prompts")
    return out


def streams_per_feature(matrix: list[list[float]]) -> dict[str, list[list[float]]]:
    """Pipeline B : 19 flux scalaires, un par feature.

    Chaque flux est une matrice (N, 1) et non un vecteur plat, pour que
    PhiMulti(n_features=1) recoive la bonne forme.
    """
    return {
        name: [[row[i]] for row in matrix]
        for i, name in enumerate(FEATURE_NAMES)
    }


def streams_per_group(matrix: list[list[float]]) -> dict[str, list[list[float]]]:
    """Pipeline C : 7 flux groupes, chacun de dimension |groupe|."""
    validate_groups()
    return split_matrix(matrix)


def feature_means(matrix: list[list[float]]) -> dict[str, float]:
    """Moyenne de chaque feature, pour diagnostic avant tout test."""
    n = len(matrix)
    return {
        name: sum(row[i] for row in matrix) / n
        for i, name in enumerate(FEATURE_NAMES)
    }
