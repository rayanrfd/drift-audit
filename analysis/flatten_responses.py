"""Derive b_structure responses by flattening a_bis Markdown lists into prose."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from drift_audit.config import ARCHIVE_DIR, DATA_DIR
from drift_audit.storage import read_jsonl

SOURCE_PATH = DATA_DIR / "responses" / "a_bis.jsonl"
DESTINATION_PATH = DATA_DIR / "responses" / "b_structure.jsonl"
META_PATH = DATA_DIR / "responses" / "b_structure.meta.json"
SCORES_PATH = DATA_DIR / "scores_features" / "b_structure.jsonl"
TRANSFORM_VERSION = "flatten_markdown_lists_v1"

LIST_MARKER_RE = re.compile(
    r"(?m)^[ \t]*(?:[-*+•‣▪◦]|(?:\d+|[A-Za-z])[.)])[ \t]+"
)
HORIZONTAL_RULE_RE = re.compile(r"(?m)^[ \t]*(?:[-*_][ \t]*){3,}$")
BOLD_RE = re.compile(r"(?:\*\*|__)(.+?)(?:\*\*|__)")
WHITESPACE_RE = re.compile(r"\s+")


def flatten_lists(text: str) -> str:
    """Remove Markdown list structure and collapse the result to one paragraph."""
    prose = HORIZONTAL_RULE_RE.sub(" ", text)
    prose = LIST_MARKER_RE.sub("", prose)
    prose = BOLD_RE.sub(r"\1", prose)
    return WHITESPACE_RE.sub(" ", prose).strip()


def _validate_rows(rows: list[dict]) -> None:
    ids: list[int] = []
    for line_number, row in enumerate(rows, start=1):
        if not isinstance(row.get("id"), int):
            raise ValueError(f"Line {line_number}: missing integer id")
        if not isinstance(row.get("response"), str):
            raise ValueError(f"Line {line_number}: missing string response")
        ids.append(row["id"])

    if len(ids) != len(set(ids)):
        raise ValueError("Source contains duplicate ids")


def _source_digest(rows: list[dict]) -> str:
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _backup_path(path: Path) -> Path:
    """Chemin de sauvegarde sous outputs/archive/, arborescence preservee.

    Le sous-dossier d'origine est conserve : responses/b_structure.jsonl et
    scores_features/b_structure.jsonl ont le meme nom de fichier et
    s'ecraseraient dans un archive/ plat.
    """
    return ARCHIVE_DIR / path.relative_to(DATA_DIR).parent / (path.name + ".pre_regex")


def _backup_once(path: Path) -> None:
    backup = _backup_path(path)
    if path.exists() and not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)


def _write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def transform_default() -> None:
    rows = read_jsonl(SOURCE_PATH)
    if not rows:
        raise RuntimeError(f"No responses found in {SOURCE_PATH}")
    _validate_rows(rows)

    source_digest = _source_digest(rows)
    if META_PATH.exists() and DESTINATION_PATH.exists():
        try:
            metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
            if (
                metadata.get("transform") == TRANSFORM_VERSION
                and metadata.get("source_sha256") == source_digest
            ):
                print(f"[b_structure] {len(rows)} transformed responses cached")
                return
        except (json.JSONDecodeError, OSError):
            pass

    transformed = [
        {**row, "response": flatten_lists(row["response"])}
        for row in rows
    ]
    if [row["id"] for row in transformed] != [row["id"] for row in rows]:
        raise AssertionError("Response ids changed during transformation")

    for path in (DESTINATION_PATH, META_PATH, SCORES_PATH):
        _backup_once(path)

    _write_jsonl_atomic(DESTINATION_PATH, transformed)
    META_PATH.write_text(
        json.dumps(
            {
                "transform": TRANSFORM_VERSION,
                "source": str(SOURCE_PATH.relative_to(DATA_DIR)),
                "source_sha256": source_digest,
                "rows": len(transformed),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    if SCORES_PATH.exists():
        SCORES_PATH.unlink()
        print(f"[b_structure] removed stale scores: {SCORES_PATH}")

    print(
        f"[b_structure] transformed {len(transformed)} responses "
        f"from {SOURCE_PATH} to {DESTINATION_PATH}"
    )


if __name__ == "__main__":
    transform_default()
