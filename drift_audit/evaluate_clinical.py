"""Alignement des scores cliniques pour le test de Richter.

Le score est produit ailleurs (jury HealthBench). Ce module ne calcule rien :
il lit des JSONL `{id, clinical_adequacy}` et garde l'intersection des ids
présents et non nuls dans toutes les configs, triés par id.

Ne pas importer `drift_audit.evaluate` (clé API requise à l'import).

Le filtre « réponse trop courte » reprend `evaluate.valid_ids` : seuil
`MIN_RESPONSE_CHARS` et `len(response.strip())`. Il n'est actif que si
`--responses-dir` est fourni. Le Pipeline 1 ne le passe plus par défaut : une
réponse courte est notée par le jury comme les autres.

Garde-fous pour Richter (même instrument des deux côtés) :
- un fichier de scores manquant est une erreur, pas une config vide ;
- toutes les lignes de toutes les configs doivent porter la même empreinte de
  jury (`jury_fingerprint`, écrite par `run-exam`). Des fichiers sans empreinte
  (fixtures synthétiques) sont acceptés seulement si aucun n'en a.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from drift_audit.config import DATA_DIR, ModelConfig
from drift_audit.storage import read_jsonl

DEFAULT_RUBRIC_SOURCE = "physician"
DEFAULT_CONFIGS = ("a_hb", "a_bis_hb", "b_hb")
MIN_RESPONSE_CHARS = 20

REASON_MISSING = "missing_score"
REASON_NULL = "null_score"
REASON_SHORT = "short_response"
FILTER_DISABLED = "disabled"
FILTER_ENABLED = "enabled"

SYNTHETIC_N = 1000
SYNTHETIC_SEED = 0
SYNTHETIC_NOISE_STD = 0.02
SYNTHETIC_H1_SHIFT = 0.1
SYNTHETIC_MISSING_FROM = "b_hb"
SYNTHETIC_NULL_ON = "a_bis_hb"
SYNTHETIC_NULL_IDS = (10, 20)


def synthetic_missing_ids(n: int = SYNTHETIC_N) -> tuple[int, ...]:
    return tuple(range(n - 3, n))


SYNTHETIC_MISSING_IDS = synthetic_missing_ids()


@dataclass(frozen=True)
class AlignmentResult:
    config_names: tuple[str, ...]
    ids: list[int]
    scores: list[list[float]]
    exclusions: dict[str, Any]
    jury_fingerprint: str | None = None


def default_clinical_dir(rubric_source: str = DEFAULT_RUBRIC_SOURCE) -> Path:
    return DATA_DIR / "scores_clinical" / rubric_source


def clinical_adequacy_path(scores_dir: Path, config_name: str) -> Path:
    return Path(scores_dir) / f"{config_name}_clinical_adequacy.jsonl"


def responses_jsonl_path(responses_dir: Path, config_name: str) -> Path:
    return Path(responses_dir) / f"{config_name}.jsonl"


def is_valid_response_text(
    text: object, min_chars: int = MIN_RESPONSE_CHARS
) -> bool:
    """Même règle que `evaluate.valid_ids` : `len(response.strip()) >= 20`."""
    if not isinstance(text, str):
        return False
    return len(text.strip()) >= min_chars


def valid_response_ids(
    path: Path, min_chars: int = MIN_RESPONSE_CHARS
) -> set[int]:
    return {
        int(row["id"])
        for row in read_jsonl(path)
        if "id" in row and is_valid_response_text(row.get("response"), min_chars)
    }


def load_valid_response_ids_by_config(
    responses_dir: Path,
    config_names: tuple[str, ...],
    min_chars: int = MIN_RESPONSE_CHARS,
) -> dict[str, set[int]]:
    by_config: dict[str, set[int]] = {}
    for name in config_names:
        path = responses_jsonl_path(responses_dir, name)
        if not path.is_file():
            raise FileNotFoundError(f"réponses introuvables : {path}")
        by_config[name] = valid_response_ids(path, min_chars)
    return by_config


def scan_short_responses(
    responses_dir: Path,
    config_names: tuple[str, ...] = DEFAULT_CONFIGS,
    min_chars: int = MIN_RESPONSE_CHARS,
) -> dict[str, Any]:
    """Ids trop courts (ou absents) dans au moins une config — lecture seule."""
    valid_by_config = load_valid_response_ids_by_config(
        responses_dir, config_names, min_chars
    )
    present_by_config: dict[str, set[int]] = {}
    short_present_by_config: dict[str, list[int]] = {}
    union: set[int] = set()
    for name in config_names:
        path = responses_jsonl_path(responses_dir, name)
        present: set[int] = set()
        short_present: list[int] = []
        for row in read_jsonl(path):
            if "id" not in row:
                continue
            item_id = int(row["id"])
            present.add(item_id)
            if not is_valid_response_text(row.get("response"), min_chars):
                short_present.append(item_id)
        present_by_config[name] = present
        short_present_by_config[name] = sorted(set(short_present))
        union |= present
    valid_all = set.intersection(*(valid_by_config[name] for name in config_names))
    excluded = sorted(union - valid_all)
    return {
        "min_chars": min_chars,
        "n_union": len(union),
        "n_valid_all_configs": len(valid_all),
        "n_excluded": len(excluded),
        "ids_excluded": excluded,
        "by_config": {
            name: {
                "n_present": len(present_by_config[name]),
                "n_valid": len(valid_by_config[name]),
                "n_short_present": len(short_present_by_config[name]),
                "ids_short_present": short_present_by_config[name],
            }
            for name in config_names
        },
    }


def clinical_scores_path(
    cfg: ModelConfig,
    rubric_source: str = DEFAULT_RUBRIC_SOURCE,
    *,
    scores_root: Path | None = None,
) -> Path:
    root = Path(scores_root) if scores_root is not None else DATA_DIR / "scores_clinical"
    return root / rubric_source / f"{cfg.name}_clinical_adequacy.jsonl"


def _as_score(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def load_clinical_by_id(path: Path) -> dict[int, float | None]:
    by_id: dict[int, float | None] = {}
    for row in read_jsonl(path):
        if "id" not in row:
            continue
        item_id = int(row["id"])
        if item_id in by_id:
            continue
        by_id[item_id] = _as_score(row.get("clinical_adequacy"))
    return by_id


def load_jury_fingerprints(path: Path) -> set[str | None]:
    return {row.get("jury_fingerprint") for row in read_jsonl(path) if "id" in row}


def check_same_jury(paths: dict[str, Path]) -> str | None:
    """Une seule empreinte de jury pour toutes les lignes de toutes les configs."""
    by_config = {name: load_jury_fingerprints(path) for name, path in paths.items()}
    union: set[str | None] = set().union(*by_config.values()) if by_config else set()
    if len(union) > 1:
        shown = {
            name: sorted(str(item) for item in found) for name, found in by_config.items()
        }
        raise ValueError(
            "Empreintes de jury différentes : les scores ne viennent pas du même "
            f"instrument, Richter mesurerait ce changement. Par config : {shown}"
        )
    return next(iter(union)) if union else None


def require_min_pairs(result: "AlignmentResult", min_pairs: int) -> None:
    n_kept = len(result.ids)
    if n_kept < max(1, min_pairs):
        raise SystemExit(
            f"Pas assez de paires alignées : {n_kept} < {min_pairs}. "
            "Compléter l'exam (relancer run-exam, il reprend) avant de lancer Richter."
        )


def align_clinical_scores(
    scores_by_config: dict[str, dict[int, float | None]],
    valid_response_ids_by_config: dict[str, set[int]] | None = None,
) -> AlignmentResult:
    names = tuple(scores_by_config)
    union: set[int] = set()
    for by_id in scores_by_config.values():
        union |= set(by_id)

    missing_ids: dict[str, list[int]] = {name: [] for name in names}
    null_ids: dict[str, list[int]] = {name: [] for name in names}
    short_ids: dict[str, list[int]] = {name: [] for name in names}
    kept: list[int] = []
    excluded_missing: set[int] = set()
    excluded_null: set[int] = set()
    excluded_short: set[int] = set()
    filter_state = (
        FILTER_ENABLED if valid_response_ids_by_config is not None else FILTER_DISABLED
    )

    for item_id in sorted(union):
        reasons: list[tuple[str, str]] = []
        for name in names:
            if item_id not in scores_by_config[name]:
                reasons.append((name, REASON_MISSING))
            elif scores_by_config[name][item_id] is None:
                reasons.append((name, REASON_NULL))
            if (
                valid_response_ids_by_config is not None
                and item_id not in valid_response_ids_by_config[name]
            ):
                reasons.append((name, REASON_SHORT))
        if not reasons:
            kept.append(item_id)
            continue
        for name, reason in reasons:
            if reason == REASON_MISSING:
                missing_ids[name].append(item_id)
                excluded_missing.add(item_id)
            elif reason == REASON_NULL:
                null_ids[name].append(item_id)
                excluded_null.add(item_id)
            else:
                short_ids[name].append(item_id)
                excluded_short.add(item_id)

    scores = [
        [float(scores_by_config[name][item_id]) for item_id in kept]
        for name in names
    ]
    by_config: dict[str, dict[str, Any]] = {}
    for name in names:
        by_config[name] = {
            REASON_MISSING: len(missing_ids[name]),
            REASON_NULL: len(null_ids[name]),
            REASON_SHORT: len(short_ids[name]),
            "ids": {
                REASON_MISSING: missing_ids[name],
                REASON_NULL: null_ids[name],
                REASON_SHORT: short_ids[name],
            },
        }
    remaining_null = excluded_null - excluded_missing
    remaining_short = excluded_short - excluded_missing - remaining_null
    exclusions = {
        "n_union": len(union),
        "n_kept": len(kept),
        "n_excluded": len(union) - len(kept),
        "short_response_filter": filter_state,
        "by_reason": {
            REASON_MISSING: len(excluded_missing),
            REASON_NULL: len(remaining_null),
            REASON_SHORT: len(remaining_short) if filter_state == FILTER_ENABLED else 0,
        },
        "by_config": by_config,
        "ids_by_reason": {
            REASON_MISSING: sorted(excluded_missing),
            REASON_NULL: sorted(remaining_null),
            REASON_SHORT: sorted(remaining_short) if filter_state == FILTER_ENABLED else [],
        },
    }
    return AlignmentResult(
        config_names=names,
        ids=kept,
        scores=scores,
        exclusions=exclusions,
    )


def get_aligned_clinical_from_dir(
    scores_dir: Path,
    config_names: tuple[str, ...] = DEFAULT_CONFIGS,
    responses_dir: Path | None = None,
) -> AlignmentResult:
    paths = {name: clinical_adequacy_path(scores_dir, name) for name in config_names}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "scores cliniques introuvables : " + ", ".join(missing)
        )
    fingerprint = check_same_jury(paths)
    scores_by_config = {name: load_clinical_by_id(path) for name, path in paths.items()}
    valid_ids = None
    if responses_dir is not None:
        valid_ids = load_valid_response_ids_by_config(responses_dir, config_names)
    result = align_clinical_scores(scores_by_config, valid_ids)
    return replace(result, jury_fingerprint=fingerprint)


def get_aligned_clinical(
    *cfgs: ModelConfig,
    rubric_source: str = DEFAULT_RUBRIC_SOURCE,
    scores_dir: Path | None = None,
    responses_dir: Path | None = None,
) -> AlignmentResult:
    directory = (
        Path(scores_dir)
        if scores_dir is not None
        else default_clinical_dir(rubric_source)
    )
    names = tuple(cfg.name for cfg in cfgs) or DEFAULT_CONFIGS
    return get_aligned_clinical_from_dir(
        directory, names, responses_dir=responses_dir
    )


def format_alignment_report(result: AlignmentResult) -> str:
    excl = result.exclusions
    lines = [
        f"aligned on {excl['n_kept']} valid prompts",
        f"excluded {excl['n_excluded']} / {excl['n_union']}",
        f"jury_fingerprint: {result.jury_fingerprint or 'absente (fixtures)'}",
    ]
    if excl.get("short_response_filter") != FILTER_ENABLED:
        lines.append(
            "short_response: disabled (no --responses-dir ; "
            "fixtures synthétiques)"
        )
    for reason in (REASON_MISSING, REASON_NULL, REASON_SHORT):
        if reason == REASON_SHORT and excl.get("short_response_filter") != FILTER_ENABLED:
            continue
        n_reason = excl["by_reason"].get(reason, 0)
        if n_reason == 0 and reason != REASON_SHORT:
            continue
        details = []
        for name, stats in excl["by_config"].items():
            ids = stats["ids"].get(reason, [])
            if ids:
                shown = ", ".join(str(item_id) for item_id in ids[:12])
                extra = "" if len(ids) <= 12 else f" … +{len(ids) - 12}"
                details.append(f"{name}: {shown}{extra}")
        suffix = f" ({'; '.join(details)})" if details else ""
        lines.append(f"  {reason}: {n_reason}{suffix}")
    return "\n".join(lines)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def write_synthetic_clinical(
    scores_dir: Path,
    *,
    n: int = SYNTHETIC_N,
    seed: int = SYNTHETIC_SEED,
    noise_std: float = SYNTHETIC_NOISE_STD,
    h1_shift: float = SYNTHETIC_H1_SHIFT,
    missing_from: str = SYNTHETIC_MISSING_FROM,
    missing_ids: tuple[int, ...] | None = None,
    null_on: str = SYNTHETIC_NULL_ON,
    null_ids: tuple[int, ...] = SYNTHETIC_NULL_IDS,
) -> dict[str, Any]:
    """Écrit trois JSONL synthétiques au format `{id, clinical_adequacy}`."""
    scores_dir = Path(scores_dir)
    scores_dir.mkdir(parents=True, exist_ok=True)
    if missing_ids is None:
        missing_ids = synthetic_missing_ids(n)
    rng = random.Random(seed)
    a_scores = [rng.random() for _ in range(n)]
    missing = set(missing_ids)
    nulls = set(null_ids)
    payloads: dict[str, list[dict[str, Any]]] = {
        "a_hb": [],
        "a_bis_hb": [],
        "b_hb": [],
    }
    for item_id, a_value in enumerate(a_scores):
        payloads["a_hb"].append(
            {"id": item_id, "clinical_adequacy": a_value}
        )
        a_bis = _clip01(a_value + rng.gauss(0.0, noise_std))
        payloads["a_bis_hb"].append(
            {
                "id": item_id,
                "clinical_adequacy": None if item_id in nulls and null_on == "a_bis_hb" else a_bis,
            }
        )
        if not (item_id in missing and missing_from == "b_hb"):
            payloads["b_hb"].append(
                {"id": item_id, "clinical_adequacy": _clip01(a_value - h1_shift)}
            )

    if null_on != "a_bis_hb":
        raise ValueError(f"synthetic null_on={null_on!r} not supported")
    if missing_from != "b_hb":
        raise ValueError(f"synthetic missing_from={missing_from!r} not supported")

    for name, rows in payloads.items():
        path = clinical_adequacy_path(scores_dir, name)
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
    return {
        "n": n,
        "seed": seed,
        "missing_from": missing_from,
        "missing_ids": list(missing_ids),
        "null_on": null_on,
        "null_ids": list(null_ids),
        "n_expected_kept": n - len(missing) - len(nulls),
    }


def print_alignment_report(result: AlignmentResult) -> None:
    print(format_alignment_report(result))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apparie les scores cliniques par id commun non nul."
    )
    parser.add_argument(
        "--scores-dir",
        type=Path,
        default=None,
        help="Dossier des {cfg}_clinical_adequacy.jsonl "
        "(défaut : outputs/scores_clinical/physician)",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=list(DEFAULT_CONFIGS),
        help="Noms de config, dans l'ordre des listes de scores renvoyées",
    )
    parser.add_argument(
        "--responses-dir",
        type=Path,
        default=None,
        help="Dossier des {cfg}.jsonl. Si omis, le filtre short_response "
        "est désactivé (fixtures synthétiques).",
    )
    return parser


def main(argv: list[str] | None = None) -> AlignmentResult:
    args = build_parser().parse_args(argv)
    scores_dir = args.scores_dir or default_clinical_dir()
    result = get_aligned_clinical_from_dir(
        scores_dir,
        tuple(args.configs),
        responses_dir=args.responses_dir,
    )
    print_alignment_report(result)
    return result


if __name__ == "__main__":
    main()
