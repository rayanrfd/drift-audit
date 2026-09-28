"""Relance l'audit features HealthBench depuis des scores déjà écrits.

Aucun appel API, n'importe pas `drift_audit.evaluate` (clé OpenRouter).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from drift_audit.audit.phi import PhiMulti
from drift_audit.audit.sequential_multi import audit_multi
from drift_audit.config import AUDIT_BATCH_SIZE, DATA_DIR
from drift_audit.storage import read_jsonl

MIN_RESPONSE_CHARS = 20
DEFAULT_REF = "a_hb"
DEFAULT_H0 = "a_bis_hb"
DEFAULT_H1 = "b_hb"


def _score_path(scores_dir: Path, name: str) -> Path:
    return scores_dir / f"{name}.jsonl"


def _response_path(responses_dir: Path, name: str) -> Path:
    return responses_dir / f"{name}.jsonl"


def valid_ids_from_responses(path: Path, min_chars: int = MIN_RESPONSE_CHARS) -> set[int]:
    """Ids dont la réponse a au moins `min_chars` caractères (même seuil que evaluate)."""
    return {
        row["id"]
        for row in read_jsonl(path)
        if len(row.get("response") or "") >= min_chars
    }


def load_aligned_feature_matrices(
    names: tuple[str, ...],
    scores_dir: Path,
    responses_dir: Path | None = None,
    min_chars: int = MIN_RESPONSE_CHARS,
) -> tuple[list[list[list[float]]], list[int]]:
    """Matrices (N, d) appariées, triées par id, intersection des ids valides."""
    keep: set[int] | None = None
    for name in names:
        score_ids = {row["id"] for row in read_jsonl(_score_path(scores_dir, name))}
        if responses_dir is not None:
            response_file = _response_path(responses_dir, name)
            if response_file.exists():
                score_ids &= valid_ids_from_responses(response_file, min_chars)
        keep = score_ids if keep is None else keep & score_ids
    if not keep:
        raise RuntimeError(
            f"Aucun id commun pour {', '.join(names)} dans {scores_dir}"
        )

    ordered_ids = sorted(keep)
    matrices: list[list[list[float]]] = []
    for name in names:
        by_id = {
            row["id"]: row["features"]
            for row in read_jsonl(_score_path(scores_dir, name))
            if row["id"] in keep
        }
        missing = [i for i in ordered_ids if i not in by_id]
        if missing:
            raise RuntimeError(f"{name}: ids alignés absents des scores ({missing[:5]}…)")
        matrices.append([by_id[i] for i in ordered_ids])
    return matrices, ordered_ids


def _lot(detected_at: int | None, batch_size: int) -> int | None:
    if detected_at is None:
        return None
    return detected_at // batch_size


def run_pipeline_a(
    mat_ref: list[list[float]],
    mat_other: list[list[float]],
    seed: int,
    batch_size: int = AUDIT_BATCH_SIZE,
) -> dict:
    """Pipeline A (un φ sur d features). Seed torch avant l'init de φ."""
    torch.manual_seed(seed)
    n_features = len(mat_ref[0])
    _, detected_at = audit_multi(
        mat_ref,
        mat_other,
        PhiMulti(n_features),
        batch_size=batch_size,
        verbose=False,
    )
    return {
        "detected_at": detected_at,
        "lot": _lot(detected_at, batch_size),
        "n": min(len(mat_ref), len(mat_other)),
        "seed": seed,
        "batch_size": batch_size,
    }


def replay_healthbench_features(
    scores_dir: Path | None = None,
    responses_dir: Path | None = None,
    seed: int = 0,
    batch_size: int = AUDIT_BATCH_SIZE,
    ref: str = DEFAULT_REF,
    h0: str = DEFAULT_H0,
    h1: str = DEFAULT_H1,
) -> dict:
    scores_dir = scores_dir or (DATA_DIR / "scores_features")
    responses_dir = responses_dir or (DATA_DIR / "responses")
    names = (ref, h0, h1)
    matrices, ids = load_aligned_feature_matrices(names, scores_dir, responses_dir)
    mat_ref, mat_h0, mat_h1 = matrices
    control = run_pipeline_a(mat_ref, mat_h0, seed=seed, batch_size=batch_size)
    detection = run_pipeline_a(mat_ref, mat_h1, seed=seed, batch_size=batch_size)
    return {
        "pipeline": "A",
        "seed": seed,
        "batch_size": batch_size,
        "n_aligned": len(ids),
        "h0": {"pair": [ref, h0], **control},
        "h1": {"pair": [ref, h1], **detection},
    }


def write_replay(result: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
