"""Resolution de la racine du projet.

Remonte l'arborescence depuis ce fichier jusqu'au premier dossier contenant
`pyproject.toml`. Tout module du package peut ainsi construire des chemins
absolus sans dependre de son propre niveau dans l'arborescence ni du
repertoire courant.
"""

from pathlib import Path

MARKER = "pyproject.toml"


def find_project_root(start: Path | None = None) -> Path:
    """Premier dossier ancetre contenant `pyproject.toml`."""
    origin = (start or Path(__file__)).resolve()
    for candidate in [origin, *origin.parents]:
        if candidate.is_dir() and (candidate / MARKER).is_file():
            return candidate
    raise RuntimeError(
        f"Racine du projet introuvable : aucun {MARKER} au-dessus de {origin}"
    )


PROJECT_ROOT = find_project_root()
