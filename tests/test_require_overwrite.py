"""Exécute le garde-fou d'écrasement (aucun appel API)."""

from pathlib import Path

import pytest

from drift_audit.storage import require_overwrite


def test_require_overwrite_blocks_existing(tmp_path: Path) -> None:
    target = tmp_path / "fpr_summary.json"
    target.write_text("{}")
    with pytest.raises(SystemExit, match="--overwrite"):
        require_overwrite([target], overwrite=False)


def test_require_overwrite_allows_flag(tmp_path: Path) -> None:
    target = tmp_path / "fpr_summary.json"
    target.write_text("{}")
    require_overwrite([target], overwrite=True)


def test_require_overwrite_skips_missing(tmp_path: Path) -> None:
    require_overwrite([tmp_path / "absent.json"], overwrite=False)
