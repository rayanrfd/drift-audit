import os
import subprocess
import sys
from pathlib import Path

from drift_audit.paths import PROJECT_ROOT

FEATURE_ENV = PROJECT_ROOT / "scispacy_env" / ".venv"
FEATURE_PYTHON = FEATURE_ENV / "bin" / "python"


def ensure_feature_environment() -> None:
    """Run the current script with the dedicated feature environment."""
    if Path(sys.prefix).resolve() == FEATURE_ENV.resolve():
        return

    if not FEATURE_PYTHON.exists():
        raise RuntimeError(
            "The feature environment is missing. Run: "
            "uv sync --project scispacy_env"
        )

    # sys.argv[0] est relatif au repertoire courant de l'appelant, alors que le
    # sous-processus demarre dans PROJECT_ROOT : il faut le resoudre avant.
    script, *arguments = sys.argv
    script_path = Path(script)
    if script_path.exists():
        script = str(script_path.resolve())

    environment = os.environ.copy()
    environment.pop("VIRTUAL_ENV", None)
    # Le package n'est pas installe dans l'environnement scispaCy (ses pins
    # sont incompatibles) : on expose la racine du projet au sous-processus.
    existing = environment.get("PYTHONPATH")
    root = str(PROJECT_ROOT)
    environment["PYTHONPATH"] = f"{root}{os.pathsep}{existing}" if existing else root
    result = subprocess.run(
        [str(FEATURE_PYTHON), script, *arguments],
        cwd=PROJECT_ROOT,
        env=environment,
        check=False,
    )
    raise SystemExit(result.returncode)
