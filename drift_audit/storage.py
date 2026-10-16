import json
from pathlib import Path
import hashlib


def require_overwrite(paths: list[Path], overwrite: bool) -> None:
    """Refuse d'écraser des sorties existantes, sauf `--overwrite` explicite."""
    existing = [Path(path) for path in paths if Path(path).exists()]
    if existing and not overwrite:
        listed = "\n".join(f"  {path}" for path in existing)
        raise SystemExit(
            f"Fichier(s) existant(s) :\n{listed}\n"
            "Utiliser --overwrite pour remplacer, ou --out pour ecrire ailleurs."
        )


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def done_ids(path: Path) -> set[int]:
    return {row["id"] for row in read_jsonl(path)}


def load_scores_sorted(path: Path) -> list[float]:
    rows = sorted(read_jsonl(path), key=lambda r: r["id"])
    return [r["score"] for r in rows]


def distinct_values(path: Path, field: str) -> list[str]:
    """Valeurs distinctes (triees) d'un champ texte dans un JSONL.

    Les lignes sans ce champ, ou dont la valeur n'est pas un texte, sont
    ignorees. Fichier absent : liste vide.
    """
    path = Path(path)
    if not path.exists():
        return []
    values = {row.get(field) for row in read_jsonl(path)}
    return sorted(v for v in values if isinstance(v, str))


def file_hash(path: Path) -> str:
    """sha256 tronque du contenu binaire, meme format que config_hash."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def generation_metadata(cfg, prompts_path: Path | None) -> dict:
    """Parametres de generation a tracer a cote de la config du modele.

    Fonction pure : n'ecrit rien. Le fichier de prompts n'est lu que pour
    calculer son empreinte, et seulement s'il est fourni et present.
    """
    metadata: dict = {"max_tokens": cfg.max_tokens}
    if prompts_path is not None:
        prompts_path = Path(prompts_path)
        metadata["prompts_file"] = prompts_path.name
        if prompts_path.exists():
            metadata["prompts_hash"] = file_hash(prompts_path)
    return metadata


def _responses_path_for(meta_path: Path) -> Path:
    """Fichier de reponses associe a un meta : meme dossier, meme souche."""
    return meta_path.with_name(meta_path.name.replace(".meta.json", ".jsonl"))


def _generation_mismatch_error(meta_path: Path, cfg, differences: list[str]) -> RuntimeError:
    """Erreur nommant les chemins exacts a supprimer pour tout regenerer."""
    detail = "\n".join(f"  {line}" for line in differences)
    return RuntimeError(
        f"Generation parameters changed for '{cfg.name}':\n"
        f"{detail}\n\n"
        f"Existing responses were generated with different parameters and would be\n"
        f"silently kept (done_ids skips them).\n\n"
        f"To regenerate from scratch, delete:\n"
        f"  {_responses_path_for(meta_path)}\n"
        f"  {meta_path}"
    )


def config_hash(cfg) -> str:
    payload = json.dumps({
        "model_id": cfg.model_id,
        "system_prompt": cfg.system_prompt,
        "temperature": cfg.temperature,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def check_config(meta_path: Path, cfg, prompts_path: Path | None = None) -> None:
    """Vérifie que le fichier existant vient bien de cette config.

    Verifie aussi les parametres de generation, mais uniquement pour les cles
    deja presentes dans le meta : les runs anterieurs ne les ont pas, ils
    restent valides et leur fichier n'est pas reecrit.
    """
    current = config_hash(cfg)
    meta_path = Path(meta_path)
    generation = generation_metadata(cfg, prompts_path)

    if not meta_path.exists():
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps({
            "config_hash": current,
            "model_id": cfg.model_id,
            "system_prompt": cfg.system_prompt,
            "temperature": cfg.temperature,
            **generation,
        }, indent=2, ensure_ascii=False))
        return

    stored_meta = json.loads(meta_path.read_text())
    stored = stored_meta["config_hash"]
    if stored != current:
        raise RuntimeError(
            f"Config changed for '{cfg.name}' (stored {stored}, current {current}).\n"
            f"Delete outputs for this config, or rename it in config.py."
        )

    differences = [
        f"{key}: stored {stored_meta[key]}, current {value}"
        for key, value in generation.items()
        if key in stored_meta and stored_meta[key] != value
    ]
    if differences:
        raise _generation_mismatch_error(meta_path, cfg, differences)